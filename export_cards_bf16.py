"""从官方 Qwen2.5-1.5B-Instruct bf16 safetensors 直接导出 int8 卡片库（绕开 Q4_K_M）。

输出格式与 export_cards.py 的 cards15b_int8 完全一致：
  meta.json, embed.npy + embed_scale.npz, L00..L27.npz, out_norm.npy
量化：逐输出行对称 int8（max_abs/127 作 scale，float16 存）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

OFFICIAL = r"C:\Users\Student\Desktop\acn-artifacts\models\Qwen2.5-1.5B-Instruct-official\model.safetensors"

MAP = {"n1": "input_layernorm.weight",
       "wq": "self_attn.q_proj.weight", "bq": "self_attn.q_proj.bias",
       "wk": "self_attn.k_proj.weight", "bk": "self_attn.k_proj.bias",
       "wv": "self_attn.v_proj.weight", "bv": "self_attn.v_proj.bias",
       "wo": "self_attn.o_proj.weight",
       "n2": "post_attention_layernorm.weight",
       "wg": "mlp.gate_proj.weight", "wu": "mlp.up_proj.weight", "wd": "mlp.down_proj.weight"}


def q_int8(a: np.ndarray):
    m = np.abs(a).max(axis=-1, keepdims=True)
    m = np.where(m == 0, 1e-8, m)
    scale = (m / 127.0).astype(np.float16)
    q = np.clip(np.rint(a / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", default=OFFICIAL)
    ap.add_argument("--out", default=r"C:\Users\Student\Desktop\acn-selector\cards15b_int8_official")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with safe_open(args.safetensors, framework="pt") as f:
        keys = list(f.keys())
        assert "model.embed_tokens.weight" in keys
        emb = f.get_tensor("model.embed_tokens.weight").to(torch.float32).numpy()
        print("embed", emb.shape, time.time() - t0, flush=True)
        q, s = q_int8(emb)
        np.save(out / "embed.npy", q)
        np.savez(out / "embed_scale.npz", scale=s)
        del emb, q, s

        meta = {
            "arch": "qwen2", "n_layers": 28, "d": 1536, "d_ff": 8960,
            "n_heads": 12, "n_kv_heads": 2, "head_dim": 128,
            "eps": 1e-6, "rope_theta": 1000000.0, "context_length": 32768,
            "dtype": "int8", "source": "Qwen/Qwen2.5-1.5B-Instruct official bf16 safetensors",
            "vocab": 151936,
            "tied_embeddings": True, "out_norm": "model.norm.weight",
        }
        for l in range(28):
            blob, scales = {}, {}
            for k, nm in MAP.items():
                a = f.get_tensor(f"model.layers.{l}.{nm}").to(torch.float32).numpy()
                q, s = q_int8(a)
                blob[k] = q
                scales[f"{k}_scale"] = s
            blob.update(scales)
            np.savez(out / f"L{l:02d}.npz", **blob)
            if l % 4 == 0:
                print(f"[L{l:02d}] saved {time.time()-t0:.0f}s", flush=True)
        on = f.get_tensor("model.norm.weight").to(torch.float32).numpy().astype(np.float16)
        np.save(out / "out_norm.npy", on)

    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.glob("*"))
    print(f"[done] {out} {size/1e9:.2f} GB {time.time()-t0:.0f}s", flush=True)

    # quick int8 quantization error on one layer
    with safe_open(args.safetensors, framework="pt") as f:
        z = np.load(out / "L00.npz")
        for k in ["wq", "wg", "wu", "wd"]:
            nm = MAP[k]
            w = f.get_tensor(f"model.layers.0.{nm}").to(torch.float32).numpy()
            wq = z[k].astype(np.float32) * z[f"{k}_scale"].astype(np.float32)
            rel = np.linalg.norm(wq - w) / np.linalg.norm(w)
            print(f"L00 {k} int8 rel err vs bf16->fp32: {rel:.5f}")


if __name__ == "__main__":
    main()
