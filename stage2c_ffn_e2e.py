"""阶段 2c：端到端把 FFN 权重转成概念卡片（top-f 神经元），attention 保持教师原样。

对比三种选择方式（都只保留 f 比例神经元）：
  - cos    : 阶段 0 的原始方案，按 cos(x, ffn_up_j) 每 token top-f
  - oracle : 每 token 按真实贡献 |act_j|*||down_j|| top-f（任何选择器的天花板上界）
教师基线：acc@1=39.8% top5=64.0% NLL=3.210 PPL=24.77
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
from stage4_train_all import Sel
from stage0_ffn_diag import rms_norm, rope_cache, apply_rope, lin
from stage2b_attention_e2e import lm_head_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--T", type=int, default=768)
    ap.add_argument("--settings", default="cos:0.5,cos:0.13,oracle:0.5,oracle:0.13")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage2c_ffn_e2e.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    seq_ids = ids[args.start: args.start + args.W + args.T]
    Ls = len(seq_ids)
    T = Ls
    m = QwenGGUF(args.model)
    D = m.d
    nh, nkv, hd = m.n_heads, m.n_kv_heads, m.head_dim
    scale = 1.0 / math.sqrt(hd)

    tids = torch.tensor(seq_ids, dtype=torch.long)
    uniq, inv = torch.unique(tids, return_inverse=True)
    er = m.rows("token_embd.weight", uniq.numpy())
    H0 = er[inv].view(1, T, D).contiguous()
    del er
    cos_t, sin_t = rope_cache(T, hd, m.rope_theta)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    eval_pos = torch.arange(args.W, T - 1)

    settings = []
    for s in args.settings.split(","):
        parts = s.split(":")
        mode, fs = parts[0], parts[1]
        sig = float(parts[2]) if len(parts) > 2 else 0.0
        settings.append((mode, float(fs), sig))

    sels = {}
    if any(md == "mlp" for md, _, _ in settings):
        for l in range(m.n_layers):
            ck = torch.load(f"{os.environ.get('SEL_DIR','runs/sel')}/L{l}.pt", map_location="cpu")
            net = Sel(ck["d"], ck["hidden"], ck["dff"]); net.load_state_dict(ck["sd"]); net.eval()
            sels[l] = net
        print(f"[mlp] loaded {len(sels)} selectors", flush=True)

    out_res = {"config": vars(args),
               "teacher": {},   # 由 none:1.0 实测填充
               "settings": {}}

    for mode, f, sig in settings:
        name = f"{mode}:{f}" + (f":s{sig}" if mode == "noisy" else "")
        ts = time.time()
        H = H0.clone()
        for l in range(m.n_layers):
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
            q = apply_rope(q, cos_t, sin_t); k = apply_rope(k, cos_t, sin_t)
            if nkv != nh:
                rep = nh // nkv
                k = k.repeat_interleave(rep, dim=1); v = v.repeat_interleave(rep, dim=1)
            scores = (q @ k.transpose(-1, -2)) * scale
            scores = scores.masked_fill(causal[None, None], float("-inf"))
            att = torch.softmax(scores, dim=-1)
            o = (att @ v).transpose(1, 2).reshape(1, T, D)
            H = H + lin(o, wo)

            X = rms_norm(H, n2, m.eps).reshape(T, D)
            pre_up = X @ wu.T
            pre_gate = X @ wg.T
            act = F.silu(pre_gate) * pre_up
            kk = max(1, int(round(f * m.d_ff)))
            if mode == "cos":
                S = F.normalize(X, dim=-1) @ F.normalize(wu, dim=-1).T
                thr = torch.topk(S, kk, dim=-1).values[:, -1:]
                mask = S >= thr
            elif mode == "oracle":
                imp = act.abs() * wd.norm(dim=0)[None, :]
                thr = torch.topk(imp, kk, dim=-1).values[:, -1:]
                mask = imp >= thr
            elif mode == "wanda":         # 静态重要性：只看 ||down_j||，与输入无关
                imp = wd.norm(dim=0)[None, :].expand(T, -1)
                thr = torch.topk(imp, kk, dim=-1).values[:, -1:]
                mask = imp >= thr
            elif mode == "mlp":           # 学到的选择器
                with torch.no_grad():
                    score = sels[l](X)
                thr = torch.topk(score, kk, dim=-1).values[:, -1:]
                mask = score >= thr
            elif mode == "noisy":         # oracle 掺噪声：模拟 recall 下降
                imp = act.abs() * wd.norm(dim=0)[None, :]
                imp = imp * torch.exp(sig * torch.randn_like(imp))
                thr = torch.topk(imp, kk, dim=-1).values[:, -1:]
                mask = imp >= thr
            elif mode == "none":          # 教师原样（mask 全开）→ 真实基线
                mask = torch.ones_like(act, dtype=torch.bool)
            else:
                raise ValueError(mode)
            act_c = act * mask
            H = H + (act_c @ wd.T).view(1, T, D)

            del n1, wq, bq, wk, bk, wv, bv, wo, n2, wg, wu, wd, x, q, k, v, scores, att, o, X, pre_up, pre_gate, act, mask, act_c
            if mode == "cos":
                del S, thr
            elif mode in ("oracle", "wanda", "noisy"):
                del imp, thr
            elif mode == "mlp":
                del score, thr

        outn = m.tensor("output_norm.weight")
        h = rms_norm(H, outn, m.eps).view(T, D)
        st = lm_head_stats(m, h, seq_ids, eval_pos)
        out_res["settings"][name] = st
        print(f"[{name}] acc@1={st['acc@1']*100:.1f}% top5={st['top5']*100:.1f}% "
              f"NLL={st['nll']:.3f} PPL={st['ppl']:.2f}  ({time.time()-ts:.1f}s)", flush=True)
        del H, h, outn
        gc.collect()

    if "none:1.0" in out_res["settings"]:
        out_res["teacher"] = out_res["settings"]["none:1.0"]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")
    t = out_res.get("teacher") or {}
    if t:
        print("teacher baseline(实测): acc@1=%.1f%% top5=%.1f%% NLL=%.3f PPL=%.2f"
              % (t["acc@1"] * 100, t["top5"] * 100, t["nll"], t["ppl"]))


if __name__ == "__main__":
    main()
