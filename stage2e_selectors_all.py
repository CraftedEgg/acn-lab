"""阶段 2e：28 层全部训练 FFN 重要性选择器，整机把每层 FFN 换成卡片 top-f 检索。

训练：逐层（forward 到该层时就地训练 selector，用该层 X/act，标签 log(|act|*||down||)）。
评估：完整 28 层前向，每层 FFN 输出 = 只保留 selector 选中的 top-f 神经元（f=0.5 / 0.25），
      其余部分（attention、norm、embedding、LM head）保持教师原样。
教师基线：acc@1 39.8% top5 64.0% NLL 3.210 PPL 24.77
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
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF
from stage0_ffn_diag import rms_norm, rope_cache
from stage2b_attention_e2e import lm_head_stats
from stage2d_selector import Selector, load_layer, attn_block, embed_tokens


def train_selector(X, act, dn, steps, batch, lr, rank, hidden, seed=0):
    torch.manual_seed(seed)
    D = X.shape[1]
    N = act.shape[1]
    I = act.abs() * dn[None, :]
    Y = torch.log(I + 1e-8)
    mu, sd = Y.mean(), Y.std()
    Yn = (Y - mu) / sd
    sel = Selector(D, N, r=rank, h=hidden, bias_init=Yn.mean(0))
    opt = torch.optim.Adam(sel.parameters(), lr=lr)
    M = X.shape[0]
    last = 0.0
    for step in range(1, steps + 1):
        idx = torch.randint(0, M, (batch,))
        opt.zero_grad(set_to_none=True)
        sc = sel(X[idx])
        loss = F.mse_loss(sc, Yn[idx])
        loss.backward()
        opt.step()
        last = loss.item()
    # train recall@0.5
    with torch.no_grad():
        sub = X[: min(512, M)]
        Ssub = sel(sub)
        kk = int(round(0.5 * N))
        a = torch.topk(Ssub, kk, dim=1).indices
        b = torch.topk(I[: sub.shape[0]], kk, dim=1).indices
        ma = torch.zeros_like(Ssub, dtype=torch.bool).scatter_(1, a, True)
        mb = torch.zeros_like(Ssub, dtype=torch.bool).scatter_(1, b, True)
        rec = ((ma & mb).sum(1).float().mean() / kk).item()
    del I, Y, Yn, opt
    return sel, last, rec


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
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fracs", default="0.5,0.25")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage2e_selectors_all.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    m = QwenGGUF(args.model)
    D, N = m.d, m.d_ff
    t0 = time.time()

    # ---------------- train one selector per layer during the training-text forward
    Btr, Ttr = args.train_seqs, args.train_len
    tr_ids = torch.tensor(ids[args.train_start: args.train_start + Btr * Ttr], dtype=torch.long)
    H = embed_tokens(m, tr_ids, Btr, Ttr)
    cos_tr, sin_tr = rope_cache(Ttr, m.head_dim, m.rope_theta)
    causal_tr = torch.triu(torch.ones(Ttr, Ttr, dtype=torch.bool), diagonal=1)

    selectors = []
    layer_logs = {}
    for l in range(m.n_layers):
        tl = time.time()
        w = load_layer(m, l)
        with torch.no_grad():
            H = attn_block(m, H, w, cos_tr, sin_tr, causal_tr)
            X = rms_norm(H, w["n2"], m.eps).reshape(Btr * Ttr, D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            dn = w["wd"].norm(dim=0)
        sel, loss, rec = train_selector(X, act, dn, args.steps, args.batch, args.lr, args.rank, args.hidden, seed=l)
        selectors.append(sel)
        layer_logs[str(l)] = {"mse": loss, "train_recall@0.5": rec}
        print(f"[train L{l:02d}] mse={loss:.4f} recall@0.5={rec:.3f} ({time.time()-tl:.1f}s, total {time.time()-t0:.1f}s)", flush=True)
        with torch.no_grad():
            H = H + (act @ w["wd"].T).view(Btr, Ttr, D)
        del w, X, act, dn
        gc.collect()
    del H, cos_tr, sin_tr, causal_tr, tr_ids
    gc.collect()

    # ---------------- e2e converted model on eval slice
    T_ev = args.W + args.eval_T
    ev_ids = torch.tensor(ids[args.eval_start: args.eval_start + T_ev], dtype=torch.long)
    eval_pos = torch.arange(args.W, T_ev - 1)
    cos_ev, sin_ev = rope_cache(T_ev, m.head_dim, m.rope_theta)
    causal_ev = torch.triu(torch.ones(T_ev, T_ev, dtype=torch.bool), diagonal=1)
    H0 = embed_tokens(m, ev_ids, 1, T_ev)

    res = {"config": vars(args), "layer_train": layer_logs,
           "teacher": {"acc@1": 0.3977, "top5": 0.6402, "nll": 3.2098, "ppl": 24.7739},
           "e2e": {}}

    for f in [float(x) for x in args.fracs.split(",")]:
        kk = max(1, int(round(f * N)))
        H = H0.clone()
        recs, masses = [], []
        for l in range(m.n_layers):
            w = load_layer(m, l)
            H = attn_block(m, H, w, cos_ev, sin_ev, causal_ev)
            X = rms_norm(H, w["n2"], m.eps).reshape(T_ev, D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            with torch.no_grad():
                S = selectors[l](X)
                idx = torch.topk(S, kk, dim=1).indices
                mask = torch.zeros_like(S, dtype=torch.bool).scatter_(1, idx, True)
                # per-layer eval recall vs oracle (same positions as eval)
                sl = slice(args.W, T_ev - 1)
                I_ev = act[sl].abs() * w["wd"].norm(dim=0)[None, :]
                idx_o = torch.topk(I_ev, kk, dim=1).indices
                mo = torch.zeros_like(S[sl], dtype=torch.bool).scatter_(1, idx_o, True)
                recs.append(float((mask[sl] & mo).sum(1).float().mean() / kk))
                masses.append(float((I_ev * mask[sl]).sum(1).div(I_ev.sum(1).clamp_min(1e-12)).mean()))
            act = act * mask.float()
            H = H + (act @ w["wd"].T).view(1, T_ev, D)
            del w, X, act, S, idx, mask
        outn = m.tensor("output_norm.weight")
        h = rms_norm(H, outn, m.eps).view(T_ev, D)
        st = lm_head_stats(m, h, ids[args.eval_start: args.eval_start + T_ev], eval_pos)
        st["eval_recall_mean"] = sum(recs) / len(recs)
        st["eval_mass_mean"] = sum(masses) / len(masses)
        st["per_layer_recall"] = recs
        st["per_layer_mass"] = masses
        res["e2e"][str(f)] = st
        print(f"\n[e2e ALL 28 layers, selector f={f}] acc@1={st['acc@1']*100:.1f}% top5={st['top5']*100:.1f}% "
              f"NLL={st['nll']:.3f} PPL={st['ppl']:.2f} | recall_mean={st['eval_recall_mean']:.3f} "
              f"mass={st['eval_mass_mean']:.3f}", flush=True)
        del H, h, outn
        gc.collect()

    print("teacher baseline: acc@1=39.8% top5=64.0% NLL=3.210 PPL=24.77")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out} total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
