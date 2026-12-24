"""GGUF Q4_K_M fp32-dequant 全量 attention 前向（用来隔离 int8 二次量化的影响）。"""
from __future__ import annotations

import argparse
import json
import math
import time

import psutil
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF

GGUF = r"C:\Users\Student\Desktop\acn-artifacts\models\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
TOK = r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json"
TEXT = r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt"

NAMES = {"n1": "attn_norm.weight", "wq": "attn_q.weight", "bq": "attn_q.bias",
         "wk": "attn_k.weight", "bk": "attn_k.bias", "wv": "attn_v.weight",
         "bv": "attn_v.bias", "wo": "attn_output.weight", "n2": "ffn_norm.weight",
         "wg": "ffn_gate.weight", "wu": "ffn_up.weight", "wd": "ffn_down.weight"}


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, pos, hd, theta):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    freqs = torch.outer(pos.float(), inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos(), emb.sin()
    half = hd // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos[None, None] + rot * sin[None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="512,1024")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=r"C:\Users\Student\Desktop\acn-selector\runs\gguf_fp32_eval.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = Tokenizer.from_file(TOK)
    ids = tok.encode(open(TEXT, encoding="utf-8").read()).ids
    m = QwenGGUF(GGUF)
    emb = m.tensor("token_embd.weight")
    print("embed", emb.shape, flush=True)
    res = {"model": "GGUF Q4_K_M fp32-dequant full-attn (no int8)", "runs": {}}

    for T in [int(x) for x in args.lengths.split(",")]:
        tids = torch.tensor(ids[:T], dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad():
            H = emb[tids].unsqueeze(0)
            pos = torch.arange(T)
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
            for l in range(m.n_layers):
                w = {k: m.tensor(f"blk.{l}.{nm}") for k, nm in NAMES.items()}
                nh, nkv, hd = m.n_heads, m.n_kv_heads, m.head_dim
                x = rms(H, w["n1"], m.eps)
                q = (x @ w["wq"].T + w["bq"]).view(1, T, nh, hd).transpose(1, 2)
                k = (x @ w["wk"].T + w["bk"]).view(1, T, nkv, hd).transpose(1, 2)
                v = (x @ w["wv"].T + w["bv"]).view(1, T, nkv, hd).transpose(1, 2)
                q, k = rope(q, pos, hd, m.rope_theta), rope(k, pos, hd, m.rope_theta)
                if nkv != nh:
                    rep = nh // nkv
                    k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
                s = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
                s = s.masked_fill(causal[None, None], float("-inf"))
                o = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(1, T, m.d)
                H = H + o @ w["wo"].T
                X = rms(H, w["n2"], m.eps).reshape(T, m.d)
                act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
                H = H + (act @ w["wd"].T).view(1, T, m.d)
                del w, x, q, k, v, s, o, X, act
            outn = m.tensor("output_norm.weight")
            h = rms(H, outn, m.eps).reshape(T, m.d)
            logits = h @ emb.T
            ep = torch.arange(16, T - 1)
            nll = F.cross_entropy(logits[ep].float(), tids[ep + 1]).item()
            acc = (logits[ep].float().argmax(-1) == tids[ep + 1]).float().mean().item()
        dt = time.perf_counter() - t0
        peak = getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e6
        res["runs"][str(T)] = {"ppl": math.exp(nll), "acc": acc, "sec": dt, "peak_mb": peak}
        print(f"[GGUF fp32 T={T}] PPL={math.exp(nll):.4f} acc={acc*100:.2f}% {dt:.1f}s peak={peak:.0f}MB", flush=True)
        del logits, h, H
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
