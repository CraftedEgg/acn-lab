"""阶段 0 诊断：Transformer FFN → 内容寻址卡片 的可分性/稀疏度测试。

对每一层、每个 token 的 FFN 输入 x（ffn_norm 之后）：
  score_j = cos(x, up_j)                         # up_j = ffn_up 第 j 行
  theta_f = 使 ({token} x {neuron}) 中得分最高的 f 比例保留的阈值
  act_c = silu(x·gate) * (x·up) * 1[score > theta_f]
  y_c   = act_c @ down^T
与真实 FFN 输出 y = act @ down^T 比较：每 token 的 cosine / 相对 L2 误差。
f=1.0 必须给出 rel≈0（自检）。

无任何训练；只读 GGUF，逐层反量化，逐层释放。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF


# ---------------------------------------------------------------- ops

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_cache(seq_len: int, head_dim: int, theta: float):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv)  # [T, hd/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [T, hd]  (HF rotate_half 风格)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, hd]; cos/sin: [T, hd]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos[None, None] + rot * sin[None, None]


def lin(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    y = x @ w.T  # w: [out, in]
    return y + b if b is not None else y


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--seqs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--skip-tokens", type=int, default=0)
    ap.add_argument("--layers", default="all", help="all 或逗号分隔层号，如 0,13,27")
    ap.add_argument("--fracs", default="1.0,0.5,0.25,0.13,0.05,0.01,0.005")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage0_ffn_diag.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    tok = Tokenizer.from_file(args.tokenizer)
    text = Path(args.text).read_text(encoding="utf-8")
    ids_all = tok.encode(text).ids
    T, B = args.seq_len, args.seqs
    need = B * T
    ids = ids_all[args.skip_tokens: args.skip_tokens + need]
    if len(ids) < need:
        raise SystemExit(f"text too short: need {need} tokens, got {len(ids)}")
    token_ids = torch.tensor(ids, dtype=torch.long)

    m = QwenGGUF(args.model)
    print(f"[cfg] {m.arch} L={m.n_layers} d={m.d} d_ff={m.d_ff} heads={m.n_heads} kv_heads={m.n_kv_heads} "
          f"eps={m.eps:g} theta={m.rope_theta:g}", flush=True)
    print(f"[data] text tokens={len(ids_all)} use B={B} x T={T} = {need} token positions", flush=True)

    layers = list(range(m.n_layers)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    fracs = [float(x) for x in args.fracs.split(",")]

    # embeddings: dequantize only the unique token rows
    uniq, inv = torch.unique(token_ids, return_inverse=True)
    erows = m.rows("token_embd.weight", uniq.numpy())
    H = erows[inv].view(B, T, m.d).contiguous()
    assert H.shape == (B, T, m.d)

    cos_t, sin_t = rope_cache(T, m.head_dim, m.rope_theta)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(m.head_dim)
    hd = m.head_dim
    nh, nkv = m.n_heads, m.n_kv_heads

    results = {"config": vars(args) | {"torch": torch.__version__, "threads": torch.get_num_threads()},
               "layers": {}}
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

        # ---- attention block (Qwen2: q/k/v bias, GQA, RoPE rotate_half, causal)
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

        # ---- FFN
        X = rms_norm(H, n2, m.eps)
        Xf = X.reshape(-1, m.d)
        pre_up = Xf @ wu.T
        pre_gate = Xf @ wg.T
        act = F.silu(pre_gate) * pre_up
        Yf = act @ wd.T
        H = (H + Yf.view(B, T, m.d)).contiguous()

        do_metrics = (l in layers)
        if do_metrics:
            xn = F.normalize(Xf, dim=-1, eps=1e-8)
            un = F.normalize(wu, dim=-1, eps=1e-8)
            S = xn @ un.T  # [M, d_ff] cosine similarity
            y_true = Yf
            y_norm = y_true.norm(dim=-1).clamp_min(1e-9)
            flat = S.reshape(-1)
            layer_res = {"layer": l, "M": Xf.shape[0], "fracs": {}}
            for f in fracs:
                if f >= 1.0:
                    theta = None
                    act_c = act
                else:
                    theta = float(torch.quantile(flat, 1.0 - f).item())
                    act_c = act * (S > theta)
                y_c = act_c @ wd.T
                rel = ((y_c - y_true).norm(dim=-1) / y_norm)
                cos = F.cosine_similarity(y_c, y_true, dim=-1)
                layer_res["fracs"][str(f)] = {
                    "theta": theta,
                    "active_frac": float((S > theta).float().mean().item()) if theta is not None else 1.0,
                    "rel_err_mean": float(rel.mean().item()),
                    "rel_err_p50": float(rel.median().item()),
                    "cos_mean": float(cos.mean().item()),
                    "cos_p05": float(cos.quantile(0.05).item()),
                }
            results["layers"][str(l)] = layer_res
            line = f"[L{l:02d}] " + " ".join(
                f"f={f}:rel={layer_res['fracs'][str(f)]['rel_err_mean']:.3f}/cos={layer_res['fracs'][str(f)]['cos_mean']:.3f}"
                for f in fracs
            )
            print(line, flush=True)

        del (n1, wq, bq, wk, bk, wv, bv, wo, n2, wg, wu, wd, x, q, k, v, att, o, X, Xf, pre_up, pre_gate, act, Yf)
        print(f"  layer {l:02d} done in {time.time() - tl:.1f}s (total {time.time() - t0:.1f}s)", flush=True)

    # ---- aggregate
    agg = {}
    for f in fracs:
        key = str(f)
        vals_cos = [results["layers"][str(l)]["fracs"][key]["cos_mean"] for l in layers]
        vals_rel = [results["layers"][str(l)]["fracs"][key]["rel_err_mean"] for l in layers if str(l) in results["layers"]]
        vals_th = [results["layers"][str(l)]["fracs"][key]["theta"] for l in layers if str(l) in results["layers"] and results["layers"][str(l)]["fracs"][key]["theta"] is not None]
        agg[key] = {
            "cos_mean": float(np.mean(vals_cos)),
            "rel_err_mean": float(np.mean(vals_rel)),
            "theta_mean": float(np.mean(vals_th)) if vals_th else None,
            "theta_min": float(np.min(vals_th)) if vals_th else None,
            "theta_max": float(np.max(vals_th)) if vals_th else None,
        }
    results["aggregate"] = agg
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== aggregate over selected layers ===")
    print(f"{'frac':>7} {'theta_avg':>10} {'theta_range':>18} {'rel_err':>9} {'cos_mean':>9}")
    for f in fracs:
        a = agg[str(f)]
        tr = f"{a['theta_min']:.4f}..{a['theta_max']:.4f}" if a["theta_min"] is not None else "-"
        print(f"{f:7.3f} {('-' if a['theta_mean'] is None else f'{a['theta_mean']:.4f}'):>10} {tr:>18} {a['rel_err_mean']:9.4f} {a['cos_mean']:9.4f}")
    print(f"[saved] {out}  total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
