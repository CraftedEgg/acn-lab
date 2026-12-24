"""Quantization error analysis: cards int8 (dequantized) vs GGUF Q4_K_M fp32 dequant."""
from __future__ import annotations

import json

import numpy as np
import torch

from gguf_qwen import QwenGGUF

GGUF = r"C:\Users\Student\Desktop\acn-artifacts\models\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
CARDS = r"C:\Users\Student\Desktop\acn-selector\cards15b_int8"

NAMES = {"n1": "attn_norm.weight", "wq": "attn_q.weight", "bq": "attn_q.bias",
         "wk": "attn_k.weight", "bk": "attn_k.bias", "wv": "attn_v.weight",
         "bv": "attn_v.bias", "wo": "attn_output.weight", "n2": "ffn_norm.weight",
         "wg": "ffn_gate.weight", "wu": "ffn_up.weight", "wd": "ffn_down.weight"}


def relerr(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main():
    m = QwenGGUF(GGUF)
    print("loaded gguf meta", m.n_layers, m.d, m.d_ff, flush=True)
    out = {}
    for l in (0, 13, 27):
        z = np.load(f"{CARDS}\\L{l:02d}.npz")
        row = {}
        for k, nm in NAMES.items():
            w = z[k]
            if w.dtype == np.int8:
                s = z[f"{k}_scale"] if f"{k}_scale" in z.files else z["scale"]
                wq = w.astype(np.float32) * s.astype(np.float32)
            else:
                wq = w.astype(np.float32)
            wg = m.tensor(f"blk.{l}.{nm}").numpy()
            row[k] = relerr(wq, wg)
        out[str(l)] = row
        print("L", l, {k: round(v, 5) for k, v in row.items()}, flush=True)

    # embedding sample rows
    z = np.load(CARDS + r"\embed.npy", mmap_mode="r")
    s = np.load(CARDS + r"\embed_scale.npz")["scale"].astype(np.float32)
    idx = np.arange(0, 4096)
    we = z[idx].astype(np.float32) * s[idx]
    wg = m.rows("token_embd.weight", idx).numpy()
    out["embed_sample_4096"] = relerr(we, wg)
    print("embed relerr", out["embed_sample_4096"], flush=True)

    json.dump(out, open(r"C:\Users\Student\Desktop\acn-selector\runs\int8_vs_gguf_weights.json", "w"), indent=2)


if __name__ == "__main__":
    main()
