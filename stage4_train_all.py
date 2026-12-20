"""阶段 4：全 28 层逐层训练神经元选择器，并保存权重供端到端使用。

流程：一次前向走完 28 层；每层拿到 (X, imp) 后立刻训一个小 MLP 预测重要性，
评估 recall@50%，把 state_dict 存到 runs/sel/L{l}.pt，然后丢掉 imp 继续前向。
"""
from __future__ import annotations

import argparse, gc, json, math, os, time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF
from stage0_ffn_diag import rms_norm, rope_cache, apply_rope, lin


class Sel(nn.Module):
    def __init__(self, d, h, dff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, dff))

    def forward(self, x):
        return self.net(x)


def recall_at(imp, score, k):
    idx_t = torch.topk(imp, k, dim=-1).indices
    idx_p = torch.topk(score, k, dim=-1).indices
    mt = torch.zeros(imp.shape, dtype=torch.bool).scatter_(1, idx_t, True)
    mp = torch.zeros(imp.shape, dtype=torch.bool).scatter_(1, idx_p, True)
    rec = ((mt & mp).sum(-1).float() / k).mean().item()
    del mt, mp
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--tokens", type=int, default=1536)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss", default="mse", choices=["mse","bce"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rank-f", type=float, default=0.5, help="选择器训练的目标稀疏度")
    ap.add_argument("--sel-dir", default="runs/sel")
    ap.add_argument("--out", default="runs/stage4_all_layers.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    t0 = time.time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids[:args.tokens]
    Bn = len(ids) // args.T
    seq = torch.tensor(ids[:Bn * args.T], dtype=torch.long)

    m = QwenGGUF(args.model)
    D, dff, L = m.d, m.d_ff, m.n_layers
    print(f"[cfg] L={L} d={D} d_ff={dff} tokens={Bn*args.T}", flush=True)

    sel_dir = Path(args.sel_dir); sel_dir.mkdir(parents=True, exist_ok=True)

    uniq, inv = torch.unique(seq, return_inverse=True)
    er = m.rows("token_embd.weight", uniq.numpy())
    H = er[inv].view(Bn, args.T, D).contiguous()
    del er, uniq, inv
    gc.collect()

    cos_t, sin_t = rope_cache(args.T, m.head_dim, m.rope_theta)
    causal = torch.triu(torch.ones(args.T, args.T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(m.head_dim)
    nh, nkv, hd = m.n_heads, m.n_kv_heads, m.head_dim
    kk = int(round(0.5 * dff))

    res = {"config": vars(args), "layers": {}}
    for l in range(L):
        tl = time.time()
        n1 = m.tensor(f"blk.{l}.attn_norm.weight")
        wq = m.tensor(f"blk.{l}.attn_q.weight"); bq = m.tensor(f"blk.{l}.attn_q.bias")
        wk = m.tensor(f"blk.{l}.attn_k.weight"); bk = m.tensor(f"blk.{l}.attn_k.bias")
        wv = m.tensor(f"blk.{l}.attn_v.weight"); bv = m.tensor(f"blk.{l}.attn_v.bias")
        wo = m.tensor(f"blk.{l}.attn_output.weight")
        n2 = m.tensor(f"blk.{l}.ffn_norm.weight")
        wg = m.tensor(f"blk.{l}.ffn_gate.weight"); wu = m.tensor(f"blk.{l}.ffn_up.weight")
        wd = m.tensor(f"blk.{l}.ffn_down.weight")

        x = rms_norm(H, n1, m.eps)
        q = lin(x, wq, bq).view(Bn, args.T, nh, hd).transpose(1, 2)
        k_ = lin(x, wk, bk).view(Bn, args.T, nkv, hd).transpose(1, 2)
        v = lin(x, wv, bv).view(Bn, args.T, nkv, hd).transpose(1, 2)
        q = apply_rope(q, cos_t, sin_t); k_ = apply_rope(k_, cos_t, sin_t)
        if nkv != nh:
            rep = nh // nkv
            k_ = k_.repeat_interleave(rep, dim=1); v = v.repeat_interleave(rep, dim=1)
        s = (q @ k_.transpose(-1, -2)) * scale
        s = s.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(Bn, args.T, D)
        H = H + lin(o, wo)

        X = rms_norm(H, n2, m.eps).reshape(-1, D)
        act = F.silu(X @ wg.T) * (X @ wu.T)
        imp = act.abs() * wd.norm(dim=0)[None, :]
        H = H + (act @ wd.T).view(Bn, args.T, D)
        del n1, wq, bq, wk, bk, wv, bv, wo, n2, wg, wu, wd, x, q, k_, v, s, o, act
        gc.collect()

        # ---- 训选择器 ----
        N = X.shape[0]
        y = torch.log(imp + 1e-6)
        yz = (y - y.mean()) / (y.std() + 1e-8)
        ktr = int(round(args.rank_f * dff))
        pos = torch.zeros(N, dff, dtype=torch.bool).scatter_(
            1, torch.topk(imp, ktr, dim=-1).indices, True)
        model = Sel(D, args.hidden, dff)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        for ep in range(args.epochs):
            perm = torch.randperm(N)
            for i in range(0, N, 256):
                b = perm[i:i + 256]
                if args.loss == "mse":
                    loss = F.mse_loss(model(X[b]), yz[b])
                else:
                    loss = F.binary_cross_entropy_with_logits(model(X[b]), pos[b].float())
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        with torch.no_grad():
            pred = model(X) * y.std() + y.mean() if args.loss == "mse" else model(X)
        rec = recall_at(imp, pred, kk)
        torch.save({"sd": model.state_dict(), "hidden": args.hidden, "d": D, "dff": dff},
                   sel_dir / f"L{l}.pt")
        res["layers"][str(l)] = {"recall50": rec, "sec": time.time() - tl}
        print(f"[L{l:02d}] recall@50%={rec:.3f}  ({time.time()-tl:.1f}s, total {time.time()-t0:.0f}s)",
              flush=True)
        del X, imp, y, yz, pred, model, opt
        gc.collect()

    recs = [v["recall50"] for v in res["layers"].values()]
    res["mean_recall"] = sum(recs) / len(recs)
    res["elapsed_s"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] mean recall={res['mean_recall']:.3f}  总耗时 {res['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
