"""阶段 0c：CLIP 式「学习对齐」能否补上 FFN→卡片的检索差距？

背景：阶段 0b 的 oracle 上界显示，即使每个 token 按真实贡献挑 top-f 神经元，
f=0.5 时 rel≈0.11、f=0.13 时 rel≈0.40 —— 这是任何「选神经元」方法的硬天花板。
本实验在中间层（默认 L13）上给 query/key 学一个低秩余弦度量（CLIP 式可学习对齐）：
  q(x) = normalize(x @ A),  k_j = normalize(K_j),  score = q·k
用 top-f 硬掩码 + STE 训练，比较：
  baseline（原始 up 行余弦）  <  learned（学到的对齐）  <=  oracle（真实贡献上界）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF
from stage0_ffn_diag import rms_norm, rope_cache, apply_rope, lin


def load_layer(m: QwenGGUF, l: int):
    d = {}
    d["n1"] = m.tensor(f"blk.{l}.attn_norm.weight")
    d["wq"] = m.tensor(f"blk.{l}.attn_q.weight"); d["bq"] = m.tensor(f"blk.{l}.attn_q.bias")
    d["wk"] = m.tensor(f"blk.{l}.attn_k.weight"); d["bk"] = m.tensor(f"blk.{l}.attn_k.bias")
    d["wv"] = m.tensor(f"blk.{l}.attn_v.weight"); d["bv"] = m.tensor(f"blk.{l}.attn_v.bias")
    d["wo"] = m.tensor(f"blk.{l}.attn_output.weight")
    d["n2"] = m.tensor(f"blk.{l}.ffn_norm.weight")
    d["wg"] = m.tensor(f"blk.{l}.ffn_gate.weight")
    d["wu"] = m.tensor(f"blk.{l}.ffn_up.weight")
    d["wd"] = m.tensor(f"blk.{l}.ffn_down.weight")
    return d


def forward_to_ffn_input(m: QwenGGUF, H: torch.Tensor, upto: int, cos_t, sin_t, causal):
    """Run full blocks 0..upto-1, then layer `upto` attention; return X=ffn_norm(h), act, Y, wd, wu."""
    B, T, D = H.shape
    nh, nkv, hd = m.n_heads, m.n_kv_heads, m.head_dim
    scale = 1.0 / math.sqrt(hd)
    for l in range(upto + 1):
        w = load_layer(m, l)
        x = rms_norm(H, w["n1"], m.eps)
        q = lin(x, w["wq"], w["bq"]).view(B, T, nh, hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(B, T, nkv, hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(B, T, nkv, hd).transpose(1, 2)
        q = apply_rope(q, cos_t, sin_t); k = apply_rope(k, cos_t, sin_t)
        if nkv != nh:
            rep = nh // nkv
            k = k.repeat_interleave(rep, dim=1); v = v.repeat_interleave(rep, dim=1)
        att = (q @ k.transpose(-1, -2)) * scale
        att = att.masked_fill(causal[None, None], float("-inf"))
        att = torch.softmax(att, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, D)
        H = H + lin(o, w["wo"])
        if l == upto:
            X = rms_norm(H, w["n2"], m.eps).reshape(-1, D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            Y = act @ w["wd"].T
            return X, act, Y, w["wd"], w["wu"]
        # full FFN block for earlier layers
        Xf = rms_norm(H, w["n2"], m.eps).reshape(-1, D)
        act = F.silu(Xf @ w["wg"].T) * (Xf @ w["wu"].T)
        H = (H + (act @ w["wd"].T).view(B, T, D)).contiguous()
        del w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--train-seqs", type=int, default=8)
    ap.add_argument("--eval-seqs", type=int, default=4)
    ap.add_argument("--train-skip", type=int, default=0)
    ap.add_argument("--eval-skip", type=int, default=4096)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--temp", type=float, default=0.01)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage0c_clip_metric.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    t0 = time.time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids_all = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    T = args.seq_len
    tr_ids = torch.tensor(ids_all[args.train_skip: args.train_skip + args.train_seqs * T], dtype=torch.long)
    ev_ids = torch.tensor(ids_all[args.eval_skip: args.eval_skip + args.eval_seqs * T], dtype=torch.long)

    m = QwenGGUF(args.model)
    cos_t, sin_t = rope_cache(T, m.head_dim, m.rope_theta)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

    def embed(tids, B):
        uniq, inv = torch.unique(tids, return_inverse=True)
        er = m.rows("token_embd.weight", uniq.numpy())
        return er[inv].view(B, T, m.d).contiguous()

    Xtr, act_tr, Ytr, wd, wu = forward_to_ffn_input(
        m, embed(tr_ids, args.train_seqs), args.layer, cos_t, sin_t, causal)
    Xev, act_ev, Yev, _, _ = forward_to_ffn_input(
        m, embed(ev_ids, args.eval_seqs), args.layer, cos_t, sin_t, causal)
    dn = wd.norm(dim=0)
    print(f"[data] layer={args.layer} train M={Xtr.shape[0]} eval M={Xev.shape[0]} d={m.d} N={m.d_ff} ({time.time()-t0:.1f}s)", flush=True)

    # ---- helper metrics (per-token top-f selection)
    def metrics(S, X_act, Y, mode, f, extra_mask_weights=None):
        kk = max(1, int(round(f * S.shape[1])))
        if f >= 1.0:
            mask = torch.ones_like(S)
        else:
            thr = torch.topk(S, kk, dim=-1).values[:, -1:]
            mask = (S >= thr).float()
        yc = (X_act * mask) @ wd.T if extra_mask_weights is None else (X_act * mask * extra_mask_weights) @ wd.T
        rel = (yc - Y).norm(dim=-1) / Y.norm(dim=-1).clamp_min(1e-9)
        cos = F.cosine_similarity(yc, Y, dim=-1)
        return float(rel.mean()), float(cos.mean())

    def baseline_S(X):
        return F.normalize(X, dim=-1) @ F.normalize(wu, dim=-1).T

    def oracle_mask_scores(act):
        return act.abs() * dn[None, :]

    N = m.d_ff
    # raw cosine baseline numbers on eval
    S0_ev = baseline_S(Xev)
    oracle_S = oracle_mask_scores(act_ev)

    res = {"config": vars(args), "baseline": {}, "oracle": {}, "learned": {}}
    eval_fracs = [1.0, 0.5, 0.25, 0.13, 0.05]
    for f in eval_fracs:
        r0, c0 = metrics(S0_ev, act_ev, Yev, "base", f)
        res["baseline"][str(f)] = {"rel_err": r0, "cos": c0}
        if f < 1.0:
            ro, co = metrics(oracle_S, act_ev, Yev, "oracle", f)
            res["oracle"][str(f)] = {"rel_err": ro, "cos": co}

    # ---- CLIP-style learnable metric: q = normalize(X @ A), k = normalize(K)
    r = args.rank
    A_init = torch.linalg.qr(torch.randn(m.d, r))[0]  # orthonormal columns
    K_init = F.normalize(F.normalize(wu, dim=-1) @ A_init)  # [N, r]
    A = nn.Parameter(A_init.clone())
    K = nn.Parameter(K_init.clone())
    opt = torch.optim.Adam([A, K], lr=args.lr)

    def scores(X):
        return F.normalize(X @ A, dim=-1) @ F.normalize(K, dim=-1).T

    f_train = args.train_frac
    kk_tr = max(1, int(round(f_train * N)))
    y_norm2 = (Ytr ** 2).sum()
    t1 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        S = scores(Xtr)
        thr = torch.topk(S, kk_tr, dim=-1).values[:, -1:].detach()
        hard = (S >= thr).float()
        soft = torch.sigmoid((S - thr) / args.temp)
        mask = hard + soft - soft.detach()
        yc = (act_tr * mask) @ wd.T
        loss = ((yc - Ytr) ** 2).sum() / y_norm2
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == 1:
            with torch.no_grad():
                rel_tr = ((yc - Ytr).norm(dim=-1) / Ytr.norm(dim=-1).clamp_min(1e-9)).mean().item()
            print(f"[train] step {step:3d}/{args.steps} loss={loss.item():.4f} rel_tr={rel_tr:.4f} ({time.time()-t1:.1f}s)", flush=True)

    with torch.no_grad():
        S_ev = scores(Xev)
        for f in eval_fracs:
            rl, cl = metrics(S_ev, act_ev, Yev, "learned", f)
            res["learned"][str(f)] = {"rel_err": rl, "cos": cl}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== eval (layer %d, per-token top-f) ===" % args.layer)
    print(f"{'frac':>6} {'baseline rel':>13} {'oracle rel':>11} {'learned rel':>12} | {'base cos':>8} {'oracle cos':>10} {'learned cos':>11}")
    for f in eval_fracs:
        k = str(f)
        b = res["baseline"][k]; o = res["oracle"].get(k, {"rel_err": float("nan"), "cos": float("nan")}); le = res["learned"][k]
        print(f"{f:6.3f} {b['rel_err']:13.4f} {o['rel_err']:11.4f} {le['rel_err']:12.4f} | {b['cos']:8.4f} {o['cos']:10.4f} {le['cos']:11.4f}")
    print(f"[saved] {args.out} total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
