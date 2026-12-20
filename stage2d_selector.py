"""阶段 2d：为 FFN 概念卡片学一个「重要性选择器」（L13 单层原型）。

监督：oracle 重要性 I_j = |act_j| * ||down_j||。
模型：score_j(x) = MLP(x) · K_j + b_j
  - MLP: 1536 -> 256 -> Gelu -> r(=128)
  - K: [N=8960, r] 可学；b: per-neuron bias（初始化为每神经元平均 log 重要性）
训练：MSE 回归 log 重要性（标准化），训练语料避开评估片段 [6000,6784)。
评估：
  1) 与 oracle top-f 的重合率 / 重要性质量捕获
  2) L13 FFN 输出误差 vs cos 基线 / oracle
  3) 端到端（只把 L13 的 FFN 换成选择器 top-50%，其余 27 层保持教师）acc@1 / PPL
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF
from stage0_ffn_diag import rms_norm, rope_cache, apply_rope, lin
from stage2b_attention_e2e import lm_head_stats


def load_layer(m: QwenGGUF, l: int) -> dict:
    return {
        "n1": m.tensor(f"blk.{l}.attn_norm.weight"),
        "wq": m.tensor(f"blk.{l}.attn_q.weight"), "bq": m.tensor(f"blk.{l}.attn_q.bias"),
        "wk": m.tensor(f"blk.{l}.attn_k.weight"), "bk": m.tensor(f"blk.{l}.attn_k.bias"),
        "wv": m.tensor(f"blk.{l}.attn_v.weight"), "bv": m.tensor(f"blk.{l}.attn_v.bias"),
        "wo": m.tensor(f"blk.{l}.attn_output.weight"),
        "n2": m.tensor(f"blk.{l}.ffn_norm.weight"),
        "wg": m.tensor(f"blk.{l}.ffn_gate.weight"),
        "wu": m.tensor(f"blk.{l}.ffn_up.weight"),
        "wd": m.tensor(f"blk.{l}.ffn_down.weight"),
    }


def attn_block(m: QwenGGUF, H: torch.Tensor, w: dict, cos_t, sin_t, causal):
    B, T, D = H.shape
    nh, nkv, hd = m.n_heads, m.n_kv_heads, m.head_dim
    scale = 1.0 / math.sqrt(hd)
    x = rms_norm(H, w["n1"], m.eps)
    q = lin(x, w["wq"], w["bq"]).view(B, T, nh, hd).transpose(1, 2)
    k = lin(x, w["wk"], w["bk"]).view(B, T, nkv, hd).transpose(1, 2)
    v = lin(x, w["wv"], w["bv"]).view(B, T, nkv, hd).transpose(1, 2)
    q = apply_rope(q, cos_t, sin_t)
    k = apply_rope(k, cos_t, sin_t)
    if nkv != nh:
        rep = nh // nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = (q @ k.transpose(-1, -2)) * scale
    scores = scores.masked_fill(causal[None, None], float("-inf"))
    att = torch.softmax(scores, dim=-1)
    o = (att @ v).transpose(1, 2).reshape(B, T, D)
    return H + lin(o, w["wo"])


def run_to_layer_ffn_input(m: QwenGGUF, H: torch.Tensor, L: int, cos_t, sin_t, causal):
    """Run blocks 0..L-1 fully, then layer L attention; return X(ffn input), act, wd, wu."""
    B, T, D = H.shape
    for l in range(L):
        w = load_layer(m, l)
        H = attn_block(m, H, w, cos_t, sin_t, causal)
        X = rms_norm(H, w["n2"], m.eps).reshape(B * T, D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(B, T, D)
        del w, X, act
    w = load_layer(m, L)
    H = attn_block(m, H, w, cos_t, sin_t, causal)
    X = rms_norm(H, w["n2"], m.eps).reshape(B * T, D)
    act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
    return X, act, w["wd"], w["wu"]


def embed_tokens(m: QwenGGUF, tids: torch.Tensor, B: int, T: int) -> torch.Tensor:
    uniq, inv = torch.unique(tids, return_inverse=True)
    er = m.rows("token_embd.weight", uniq.numpy())
    return er[inv].view(B, T, m.d).contiguous()


class Selector(nn.Module):
    def __init__(self, d: int, N: int, r: int = 128, h: int = 256, bias_init: torch.Tensor | None = None):
        super().__init__()
        self.f1 = nn.Linear(d, h)
        self.f2 = nn.Linear(h, r)
        self.key = nn.Parameter(torch.randn(N, r) * 0.02)
        self.bias = nn.Parameter(torch.zeros(N) if bias_init is None else bias_init.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.f2(F.gelu(self.f1(x)))
        return q @ self.key.T + self.bias


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--eval-start", type=int, default=6000)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--eval-T", type=int, default=768)
    ap.add_argument("--train-start", type=int, default=7084)
    ap.add_argument("--train-seqs", type=int, default=32)
    ap.add_argument("--train-len", type=int, default=128)
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage2d_selector_L13.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    t0 = time.time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    m = QwenGGUF(args.model)
    L = args.layer
    D = m.d
    N = m.d_ff

    # ---------- data: train & eval FFN input/activation at layer L
    print("[data] collecting train activations ...", flush=True)
    Btr, Ttr = args.train_seqs, args.train_len
    tr_ids = torch.tensor(ids[args.train_start: args.train_start + Btr * Ttr], dtype=torch.long)
    Htr = embed_tokens(m, tr_ids, Btr, Ttr)
    cos_tr, sin_tr = rope_cache(Ttr, m.head_dim, m.rope_theta)
    causal_tr = torch.triu(torch.ones(Ttr, Ttr, dtype=torch.bool), diagonal=1)
    Xtr, act_tr, wd, wu = run_to_layer_ffn_input(m, Htr, L, cos_tr, sin_tr, causal_tr)
    del Htr
    gc.collect()
    print(f"  train X={tuple(Xtr.shape)} act={tuple(act_tr.shape)} ({time.time()-t0:.1f}s)", flush=True)

    print("[data] collecting eval activations ...", flush=True)
    T_ev = args.W + args.eval_T
    ev_ids = torch.tensor(ids[args.eval_start: args.eval_start + T_ev], dtype=torch.long)
    Hev = embed_tokens(m, ev_ids, 1, T_ev)
    cos_ev, sin_ev = rope_cache(T_ev, m.head_dim, m.rope_theta)
    causal_ev = torch.triu(torch.ones(T_ev, T_ev, dtype=torch.bool), diagonal=1)
    Xev_all, act_ev_all, _, _ = run_to_layer_ffn_input(m, Hev, L, cos_ev, sin_ev, causal_ev)
    eval_pos = torch.arange(args.W, T_ev - 1)
    Xev = Xev_all[eval_pos]
    act_ev = act_ev_all[eval_pos]
    Yev = act_ev @ wd.T
    del Hev, Xev_all, act_ev_all
    gc.collect()
    print(f"  eval tokens={len(eval_pos)} ({time.time()-t0:.1f}s)", flush=True)

    dn = wd.norm(dim=0)  # [N]
    I_tr = act_tr.abs() * dn[None, :]  # [M_tr, N]
    I_ev = act_ev.abs() * dn[None, :]  # [M_ev, N]

    ytr = torch.log(I_tr + 1e-8)
    mu, sd = ytr.mean(), ytr.std()
    ytr_n = (ytr - mu) / sd
    bias_init = ytr_n.mean(0)
    del ytr
    gc.collect()

    sel = Selector(D, N, r=args.rank, h=args.hidden, bias_init=bias_init)
    opt = torch.optim.Adam(sel.parameters(), lr=args.lr)
    Mtr = Xtr.shape[0]
    t1 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, Mtr, (args.batch,))
        opt.zero_grad(set_to_none=True)
        sc = sel(Xtr[idx])
        loss = F.mse_loss(sc, ytr_n[idx])
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                # quick recall on a fixed train subset
                Ssub = sel(Xtr[:512])
                for f in (0.5,):
                    kk = int(round(f * N))
                    a = torch.topk(Ssub, kk, dim=1).indices
                    b = torch.topk(I_tr[:512], kk, dim=1).indices
                    ma = torch.zeros_like(Ssub, dtype=torch.bool).scatter_(1, a, True)
                    mb = torch.zeros_like(Ssub, dtype=torch.bool).scatter_(1, b, True)
                    rec = (ma & mb).sum(1).float().mean().item() / kk
            print(f"[train] step {step:3d} mse={loss.item():.4f} train_recall@0.5={rec:.3f} ({time.time()-t1:.1f}s)", flush=True)

    # ---------- eval selector
    with torch.no_grad():
        S_ev = sel(Xev)
    res = {"config": vars(args), "train_mse_final": float(loss.item()), "fracs": {}}
    for f in (0.5, 0.25, 0.13):
        kk = max(1, int(round(f * N)))
        with torch.no_grad():
            # selector
            idx_s = torch.topk(S_ev, kk, dim=1).indices
            ms = torch.zeros_like(S_ev, dtype=torch.bool).scatter_(1, idx_s, True)
            # oracle
            idx_o = torch.topk(I_ev, kk, dim=1).indices
            mo = torch.zeros_like(S_ev, dtype=torch.bool).scatter_(1, idx_o, True)
            # cos baseline
            S_cos = F.normalize(Xev, dim=-1) @ F.normalize(wu, dim=-1).T
            idx_c = torch.topk(S_cos, kk, dim=1).indices
            mc = torch.zeros_like(S_ev, dtype=torch.bool).scatter_(1, idx_c, True)

            def local(mask):
                yc = (act_ev * mask.float()) @ wd.T
                rel = ((yc - Yev).norm(dim=-1) / Yev.norm(dim=-1).clamp_min(1e-9)).mean().item()
                cos = F.cosine_similarity(yc, Yev, dim=-1).mean().item()
                return rel, cos

            rec = ((ms & mo).sum(1).float() / kk).mean().item()
            mass = ((I_ev * ms).sum(1) / I_ev.sum(1).clamp_min(1e-12)).mean().item()
            rel_s, cos_s = local(ms)
            rel_c, cos_c = local(mc)
            rel_o, cos_o = local(mo)
            res["fracs"][str(f)] = {
                "oracle_recall": rec, "importance_mass_captured": mass,
                "selector_rel": rel_s, "selector_cos": cos_s,
                "cos_rel": rel_c, "cos_cos": cos_c,
                "oracle_rel": rel_o, "oracle_cos": cos_o,
            }
            print(f"[eval f={f}] oracle_recall={rec:.3f} mass={mass:.3f} | "
                  f"local rel: selector={rel_s:.3f} cos={rel_c:.3f} oracle={rel_o:.3f}", flush=True)

    # ---------- e2e: only layer L FFN converted (selector f=0.5), others true
    def e2e_with_layer_selector(f: float):
        kk = max(1, int(round(f * N)))
        H = embed_tokens(m, ev_ids, 1, T_ev)
        for l in range(m.n_layers):
            w = load_layer(m, l)
            H = attn_block(m, H, w, cos_ev, sin_ev, causal_ev)
            X = rms_norm(H, w["n2"], m.eps).reshape(T_ev, D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            if l == L:
                with torch.no_grad():
                    S = sel(X)
                idx = torch.topk(S, kk, dim=1).indices
                mask = torch.zeros_like(S, dtype=torch.bool).scatter_(1, idx, True)
                act = act * mask.float()
            H = H + (act @ w["wd"].T).view(1, T_ev, D)
            del w, X, act
        outn = m.tensor("output_norm.weight")
        h = rms_norm(H, outn, m.eps).view(T_ev, D)
        return lm_head_stats(m, h, ids[args.eval_start: args.eval_start + T_ev], eval_pos)

    st = e2e_with_layer_selector(0.5)
    res["e2e_layer_only_selector_f0.5"] = st
    print(f"[e2e L{L} only, selector f=0.5] acc@1={st['acc@1']*100:.1f}% top5={st['top5']*100:.1f}% "
          f"NLL={st['nll']:.3f} PPL={st['ppl']:.2f}", flush=True)
    print("teacher baseline: acc@1=39.8% top5=64.0% NLL=3.210 PPL=24.77")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}  total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
