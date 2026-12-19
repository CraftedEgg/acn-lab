"""阶段 0b：oracle 稀疏上界控制实验。

问题：阶段 0 的失败（f=0.5 时 rel≈0.66）是「cos 选错了神经元」还是「FFN 神经元本身不稀疏」？
做法：每个 token 直接按真实贡献挑 top-f 神经元（不看 cos，属于 oracle 上界）：
  - mode "abs": 按 |act_j| 排序
  - mode "imp": 按 |act_j| * ||down_j|| 排序（贡献向量的模长估计）
若 oracle 在 f=0.13 仍然误差很大，则 key 形式再聪明也救不了 FFN 神经元稀疏化。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF
from stage0_ffn_diag import rms_norm, rope_cache, apply_rope, lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--seqs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--skip-tokens", type=int, default=0)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--fracs", default="1.0,0.5,0.25,0.13,0.05,0.01,0.005")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage0b_oracle.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    tok = Tokenizer.from_file(args.tokenizer)
    text = Path(args.text).read_text(encoding="utf-8")
    ids_all = tok.encode(text).ids
    T, B = args.seq_len, args.seqs
    need = B * T
    ids = ids_all[args.skip_tokens: args.skip_tokens + need]
    token_ids = torch.tensor(ids, dtype=torch.long)

    m = QwenGGUF(args.model)
    layers = list(range(m.n_layers)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    fracs = [float(x) for x in args.fracs.split(",")]
    print(f"[cfg] L={m.n_layers} d={m.d} d_ff={m.d_ff}  B={B} T={T} M={B*T}  layers={layers}", flush=True)

    uniq, inv = torch.unique(token_ids, return_inverse=True)
    erows = m.rows("token_embd.weight", uniq.numpy())
    H = erows[inv].view(B, T, m.d).contiguous()

    cos_t, sin_t = rope_cache(T, m.head_dim, m.rope_theta)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(m.head_dim)
    hd, nh, nkv = m.head_dim, m.n_heads, m.n_kv_heads

    results = {"config": vars(args), "layers": {}}
    t0 = time.time()
    for l in range(m.n_layers):
        tl = time.time()
        n1 = m.tensor(f"blk.{l}.attn_norm.weight")
        wq = m.tensor(f"blk.{l}.attn_q.weight"); bq = m.tensor(f"blk.{l}.attn_q.bias")
        wk = m.tensor(f"blk.{l}.attn_k.weight"); bk = m.tensor(f"blk.{l}.attn_k.bias")
        wv = m.tensor(f"blk.{l}.attn_v.weight"); bv = m.tensor(f"blk.{l}.attn_v.bias")
        wo = m.tensor(f"blk.{l}.attn_output.weight")
        n2 = m.tensor(f"blk.{l}.ffn_norm.weight")
        wg = m.tensor(f"blk.{l}.ffn_gate.weight")
        wu = m.tensor(f"blk.{l}.ffn_up.weight")
        wd = m.tensor(f"blk.{l}.ffn_down.weight")

        x = rms_norm(H, n1, m.eps)
        q = lin(x, wq, bq).view(B, T, nh, hd).transpose(1, 2)
        k = lin(x, wk, bk).view(B, T, nkv, hd).transpose(1, 2)
        v = lin(x, wv, bv).view(B, T, nkv, hd).transpose(1, 2)
        q = apply_rope(q, cos_t, sin_t)
        k = apply_rope(k, cos_t, sin_t)
        if nkv != nh:
            rep = nh // nkv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        att = (q @ k.transpose(-1, -2)) * scale
        att = att.masked_fill(causal[None, None], float("-inf"))
        att = torch.softmax(att, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, m.d)
        H = H + lin(o, wo)

        X = rms_norm(H, n2, m.eps)
        Xf = X.reshape(-1, m.d)
        pre_up = Xf @ wu.T
        pre_gate = Xf @ wg.T
        act = F.silu(pre_gate) * pre_up  # [M, d_ff]
        Yf = act @ wd.T
        H = (H + Yf.view(B, T, m.d)).contiguous()

        if l in layers:
            dn = wd.norm(dim=0)  # [d_ff]
            y_norm = Yf.norm(dim=-1).clamp_min(1e-9)
            res = {"layer": l, "fracs": {}}
            for mode in ("abs", "imp"):
                score = act.abs() if mode == "abs" else act.abs() * dn[None, :]
                for f in fracs:
                    if f >= 1.0:
                        y_c = Yf
                    else:
                        kk = max(1, int(round(f * act.shape[1])))
                        thr = torch.topk(score, kk, dim=-1).values[:, -1:]
                        mask = score >= thr
                        y_c = (act * mask) @ wd.T
                    rel = (y_c - Yf).norm(dim=-1) / y_norm
                    cos = F.cosine_similarity(y_c, Yf, dim=-1)
                    res["fracs"][f"{mode}:{f}"] = {
                        "rel_err_mean": float(rel.mean().item()),
                        "rel_err_p50": float(rel.median().item()),
                        "cos_mean": float(cos.mean().item()),
                    }
            results["layers"][str(l)] = res
            line = " | ".join(
                f"{mode} f={f}: rel={res['fracs'][f'{mode}:{f}']['rel_err_mean']:.3f} cos={res['fracs'][f'{mode}:{f}']['cos_mean']:.3f}"
                for mode in ("abs", "imp") for f in fracs if f < 1.0
            )
            print(f"[L{l:02d}] {line}", flush=True)

        del (n1, wq, bq, wk, bk, wv, bv, wo, n2, wg, wu, wd, x, q, k, v, att, o, X, Xf, pre_up, pre_gate, act, Yf)
        print(f"  layer {l:02d} done in {time.time() - tl:.1f}s (total {time.time() - t0:.1f}s)", flush=True)

    agg = {}
    for mode in ("abs", "imp"):
        for f in fracs:
            if f >= 1.0:
                continue
            key = f"{mode}:{f}"
            rels = [results["layers"][str(l)]["fracs"][key]["rel_err_mean"] for l in layers]
            coss = [results["layers"][str(l)]["fracs"][key]["cos_mean"] for l in layers]
            agg[key] = {"rel_err_mean": float(sum(rels) / len(rels)), "cos_mean": float(sum(coss) / len(coss))}
    results["aggregate"] = agg
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== oracle aggregate (per-token top-f by true contribution) ===")
    print(f"{'mode':>5} {'frac':>6} {'rel_err':>9} {'cos_mean':>9}")
    for mode in ("abs", "imp"):
        for f in fracs:
            if f >= 1.0:
                continue
            a = agg[f"{mode}:{f}"]
            print(f"{mode:>5} {f:6.3f} {a['rel_err_mean']:9.4f} {a['cos_mean']:9.4f}")
    print(f"[saved] {out} total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
