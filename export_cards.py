"""把 GGUF 权重导出成卡片库（每层一个文件），供 acn_infer.py 加载。

产物目录结构：
    cards/
      meta.json          架构参数
      embed.npy          token 嵌入 [V, D]
      head.npy           LM head   [V, D]（若与嵌入共享则不写）
      L00.npz ... L27.npz  每层：n1,wq,bq,wk,bk,wv,bv,wo,n2,wg,wu,wd

dtype:
    fp16  直接转半精度（7B 约 14 GB，1.5B 约 3 GB）
    int8  每输出行对称量化，附带 scale（7B 约 7 GB，1.5B 约 1.5 GB）

用法：
    python export_cards.py --model models/qwen2.5-1.5b-q4_k_m.gguf --out cards/ --dtype int8
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np
import torch

from gguf_qwen import QwenGGUF


def q_int8(a: np.ndarray):
    """按输出行做对称量化：返回 int8 数组 + 每行 scale。"""
    m = np.abs(a).max(axis=-1, keepdims=True)
    m[m == 0] = 1e-8
    scale = (m / 127.0).astype(np.float16)
    q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
    return q, scale


def dump(a: torch.Tensor, dtype: str):
    """torch fp32 -> (数组, 额外字典)"""
    x = a.detach().cpu().numpy().astype(np.float32)
    if dtype == "int8":
        q, s = q_int8(x)
        return q, {"scale": s}
    return x.astype(np.float16), {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "int8"])
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = QwenGGUF(args.model)
    meta = {
        "arch": m.arch, "n_layers": m.n_layers, "d": m.d, "d_ff": m.d_ff,
        "n_heads": m.n_heads, "n_kv_heads": m.n_kv_heads, "head_dim": m.head_dim,
        "eps": m.eps, "rope_theta": m.rope_theta, "context_length": m.context_length,
        "dtype": args.dtype, "source": Path(args.model).name,
    }

    # 嵌入
    emb = m.tensor("token_embd.weight")
    meta["vocab"] = int(emb.shape[0])
    arr, extra = dump(emb, args.dtype)
    np.save(out / "embed.npy", arr)
    if extra:
        np.savez(out / "embed_scale.npz", **extra)
    del emb, arr
    print(f"[embed] {meta['vocab']} x {meta['d']} ({time.time()-t0:.0f}s)", flush=True)

    # LM head（Qwen2.5 大模型不共享，小模型共享）
    tied = not m.has("output.weight")
    meta["tied_embeddings"] = tied
    if not tied:
        head = m.tensor("output.weight")
        arr, extra = dump(head, args.dtype)
        np.save(out / "head.npy", arr)
        if extra:
            np.savez(out / "head_scale.npz", **extra)
        del head, arr
        print(f"[head] done ({time.time()-t0:.0f}s)", flush=True)

    names = {"n1": "attn_norm.weight", "wq": "attn_q.weight", "bq": "attn_q.bias",
             "wk": "attn_k.weight", "bk": "attn_k.bias", "wv": "attn_v.weight",
             "bv": "attn_v.bias", "wo": "attn_output.weight", "n2": "ffn_norm.weight",
             "wg": "ffn_gate.weight", "wu": "ffn_up.weight", "wd": "ffn_down.weight"}
    for l in range(m.n_layers):
        blob, scales = {}, {}
        for k, name in names.items():
            a = m.tensor(f"blk.{l}.{name}")
            arr, extra = dump(a, args.dtype)
            blob[k] = arr
            for sk, sv in extra.items():
                scales[f"{k}_{sk}"] = sv
            del a
        blob.update(scales)
        np.savez(out / f"L{l:02d}.npz", **blob)
        print(f"[L{l:02d}] saved ({time.time()-t0:.0f}s)", flush=True)

    meta["out_norm"] = "output_norm.weight"
    np.save(out / "out_norm.npy", m.tensor("output_norm.weight").cpu().numpy().astype(np.float16))
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.glob("*"))
    print(f"[done] {out}  {size/1e9:.2f} GB  {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
