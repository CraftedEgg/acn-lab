"""阶段 2a：attention 权重 -> 上下文卡片检索（去 softmax，top-f 阈值）诊断。

对每一层每一头的真实注意力：
  score_{t,s} = q_t · k_s / sqrt(d)   （s <= t，来自 W_q / W_k 权重）
  true:        a = softmax(score); out = a @ v; 再乘 W_o
  card-renorm: 保留每 token 得分前 f 的上下文位置，其余置 -inf 后再 softmax（纯截尾误差）
  card-relu:   只保留前 f，权重 = max(0, score - theta_f)，不归一化（ACN 无 softmax 形态）
两种 card 形态都经 W_o 投影后与 true 的输出比较（cos / rel_err）。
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
from stage0_ffn_diag import rms_norm, rope_cache, apply_rope, lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--T", type=int, default=768)
    ap.add_argument("--fracs", default="0.5,0.25,0.13,0.05")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage2a_attention_diag.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    t0 = time.time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    seq_ids = ids[args.start: args.start + args.W + args.T]
    Ls = len(seq_ids)
    T = Ls
    m = QwenGGUF(args.model)
    D = m.d
    nh, nkv, hd = m.n_heads, m.n_kv_heads, m.head_dim
    scale = 1.0 / math.sqrt(hd)
    fracs = [float(x) for x in args.fracs.split(",")]
    fmax = max(fracs)

    seq = torch.tensor(seq_ids, dtype=torch.long)
    uniq, inv = torch.unique(seq, return_inverse=True)
    er = m.rows("token_embd.weight", uniq.numpy())
    H = er[inv].view(1, T, D).contiguous()
    del er

    cos_t, sin_t = rope_cache(T, hd, m.rope_theta)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    counts = torch.arange(1, T + 1, dtype=torch.float32)  # causal 可见位置数
    # 每个 f 的 k_t（每 token 保留的上下文位置数，至少 1）
    kt = {f: torch.clamp((counts * f).floor().long(), min=1) for f in fracs}
    kmax = int(kt[fmax].max().item())

    res = {"config": vars(args), "fracs": fracs,
           "per_layer": {}, "aggregate": {}}

    for l in range(m.n_layers):
        tl = time.time()
        n1 = m.tensor(f"blk.{l}.attn_norm.weight")
        wq = m.tensor(f"blk.{l}.attn_q.weight"); bq = m.tensor(f"blk.{l}.attn_q.bias")
        wk = m.tensor(f"blk.{l}.attn_k.weight"); bk = m.tensor(f"blk.{l}.attn_k.bias")
        wv = m.tensor(f"blk.{l}.attn_v.weight"); bv = m.tensor(f"blk.{l}.attn_v.bias")
        wo = m.tensor(f"blk.{l}.attn_output.weight")
        n2 = m.tensor(f"blk.{l}.ffn_norm.weight")
        wg = m.tensor(f"blk.{l}.ffn_gate.weight"); wu = m.tensor(f"blk.{l}.ffn_up.weight"); wd = m.tensor(f"blk.{l}.ffn_down.weight")

        x = rms_norm(H, n1, m.eps)
        q = lin(x, wq, bq).view(1, T, nh, hd).transpose(1, 2)
        k = lin(x, wk, bk).view(1, T, nkv, hd).transpose(1, 2)
        v = lin(x, wv, bv).view(1, T, nkv, hd).transpose(1, 2)
        q = apply_rope(q, cos_t, sin_t)
        k = apply_rope(k, cos_t, sin_t)
        if nkv != nh:
            rep = nh // nkv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = (q @ k.transpose(-1, -2)) * scale  # [1,nh,T,T]
        scores = scores.masked_fill(causal[None, None], float("-inf"))
        a_true = torch.softmax(scores, dim=-1)
        o_true = a_true @ v
        attn_true = lin(o_true.transpose(1, 2).reshape(1, T, D), wo).view(T, D)

        # top-k 排序值（一次算好，供所有 f 取阈值）
        sv, _ = scores.topk(kmax, dim=-1)  # [1,nh,T,kmax]

        layer_res = {"sink_mass_true": float(a_true[..., 0].mean().item()), "fracs": {}}
        yn = attn_true.norm(dim=-1).clamp_min(1e-9)
        for f in fracs:
            k_t = kt[f]
            # 对第 t 个位置取它自己的第 k_t 大得分作为阈值（对角线 gather，不能直接 sv[..., k_t-1]）
            gidx = (k_t - 1).view(1, 1, T, 1).expand(1, nh, T, 1)
            thr = torch.gather(sv, -1, gidx)  # [1,nh,T,1]
            sel = scores >= thr  # [1,nh,T,T] bool
            mass = float((a_true * sel).sum(-1).mean().item())

            # (1) renorm: 截尾后重新 softmax
            a_r = torch.softmax(scores.masked_fill(~sel, float("-inf")), dim=-1)
            o_r = a_r @ v
            attn_r = lin(o_r.transpose(1, 2).reshape(1, T, D), wo).view(T, D)
            diff_r = attn_r - attn_true
            rel_r = diff_r.norm(dim=-1) / yn
            cos_r = F.cosine_similarity(attn_r, attn_true, dim=-1)
            # 从 token W 起算（跳过 W 个预热位置）
            sl = slice(args.W, T)
            glob_r = float(diff_r[sl].norm() / attn_true[sl].norm())

            # (2) relu: 不归一化，w = max(0, score - thr)
            w = (scores - thr).clamp_min(0.0)
            o_u = w @ v
            attn_u = lin(o_u.transpose(1, 2).reshape(1, T, D), wo).view(T, D)
            diff_u = attn_u - attn_true
            rel_u = diff_u.norm(dim=-1) / yn
            # 单个标量 alpha 校准（最小二乘，oracle 尺度，仅诊断）
            denom = (attn_u[sl] ** 2).sum().clamp_min(1e-12)
            alpha = float((attn_u[sl] * attn_true[sl]).sum() / denom)
            diff_us = alpha * attn_u - attn_true
            glob_us = float(diff_us[sl].norm() / attn_true[sl].norm())
            cos_us = F.cosine_similarity(alpha * attn_u, attn_true, dim=-1)

            layer_res["fracs"][str(f)] = {
                "mass_captured": mass,
                "renorm_global_rel": glob_r,
                "renorm_card_frac": float(sel.float().mean().item()),
                "renorm_rel_mean": float(rel_r[sl].mean().item()),
                "renorm_cos_mean": float(cos_r[sl].mean().item()),
                "relu_global_rel_raw": float(diff_u[sl].norm() / attn_true[sl].norm()),
                "relu_alpha": alpha,
                "relu_global_rel_calibrated": glob_us,
                "relu_cos_mean_calibrated": float(cos_us[sl].mean().item()),
            }
        res["per_layer"][str(l)] = layer_res

        # 用真实 attention 继续前向（诊断看真实分布）
        H = H + attn_true.view(1, T, D)
        X = rms_norm(H, n2, m.eps).reshape(T, D)
        act = F.silu(X @ wg.T) * (X @ wu.T)
        H = H + (act @ wd.T).view(1, T, D)

        f0 = fracs[0]
        print(f"[L{l:02d}] sink_mass={layer_res['sink_mass_true']:.3f} | "
              + " | ".join(
                  f"f={f}: mass={layer_res['fracs'][str(f)]['mass_captured']:.2f} "
                  f"renorm={layer_res['fracs'][str(f)]['renorm_global_rel']:.3f} "
                  f"cos={layer_res['fracs'][str(f)]['renorm_cos_mean']:.3f} "
                  f"reluCal={layer_res['fracs'][str(f)]['relu_global_rel_calibrated']:.3f}"
                  for f in fracs)
              + f" ({time.time()-tl:.1f}s)", flush=True)

        del n1, wq, bq, wk, bk, wv, bv, wo, n2, wg, wu, wd, x, q, k, v, scores, a_true, o_true, attn_true, sv
        del a_r, o_r, attn_r, w, o_u, attn_u
        gc.collect()

    # aggregate
    agg = {}
    for f in fracs:
        keys = ["mass_captured", "renorm_global_rel", "renorm_rel_mean", "renorm_cos_mean",
                "relu_global_rel_raw", "relu_global_rel_calibrated", "relu_cos_mean_calibrated"]
        agg[str(f)] = {kk: float(sum(res["per_layer"][str(l)]["fracs"][str(f)][kk] for l in range(m.n_layers)) / m.n_layers)
                       for kk in keys}
    res["aggregate"] = agg
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== aggregate over 28 layers (eval from token %d) ===" % args.W)
    print(f"{'f':>6} {'mass':>6} {'renorm_rel':>10} {'renorm_cos':>10} {'relu_raw':>9} {'relu_cal':>9} {'relu_cos':>8}")
    for f in fracs:
        a = agg[str(f)]
        print(f"{f:6.2f} {a['mass_captured']:6.3f} {a['renorm_global_rel']:10.4f} {a['renorm_cos_mean']:10.4f} "
              f"{a['relu_global_rel_raw']:9.4f} {a['relu_global_rel_calibrated']:9.4f} {a['relu_cos_mean_calibrated']:8.4f}")
    print(f"[saved] {out}  total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
