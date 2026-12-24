"""VSA 超维记忆 与 转化后 Qwen（int8 卡片库）的接入实验代码。

流程：
  1) 用转化后模型的 token embedding（去均值）随机投影成 ±1 超向量，得到词表码本
  2) 把一段上下文 token 序列用循环移位 role 绑定写入单个超向量：
         S = Σ_i ρ^i(code[token_i])
  3) 从 S 逐位解绑 + 最近邻重建 token 序列
  4) 把重建的 token 序列输入转化后的 Qwen（acn_infer_v2.forward）做前向 / 计算 PPL

对比：
  - 原版 Qwen 基线：同样的转化权重，但用完整的原始上下文（full attention）
  - VSA 接入：只用单个超向量存储的（有损重建的）上下文
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from hd_memory import project_embeddings

CARDS = r"C:\Users\Student\Desktop\acn-selector\cards15b_int8"
TOK = r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json"
TEXT = r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt"


def load_corpus():
    tok = Tokenizer.from_file(TOK)
    ids = tok.encode(Path(TEXT).read_text(encoding="utf-8")).ids
    uniq = sorted(set(ids))
    remap = {t: i for i, t in enumerate(uniq)}
    return tok, ids, uniq, remap


def build_codebook(uniq, D, cache_dir=r"C:\Users\Student\Desktop\acn-selector\runs\vsa_cache"):
    """中心化 embedding → 随机投影 → ±1 超向量 [V, D]。带磁盘缓存。"""
    import os
    os.makedirs(cache_dir, exist_ok=True)
    cp = Path(cache_dir) / f"hv_D{D}.npy"
    if cp.exists():
        return np.load(cp)
    arr = np.load(CARDS + r"\embed.npy", mmap_mode="r")
    sc = np.load(CARDS + r"\embed_scale.npz")["scale"].astype(np.float32)
    idx = np.array(uniq)
    emb = arr[idx].astype(np.float32) * sc[idx]
    emb = emb - emb.mean(0, keepdims=True)
    hv = project_embeddings(emb, D, seed=0)
    np.save(cp, hv)
    return hv


def encode_sequence(codebook: np.ndarray, seq_idx: np.ndarray) -> np.ndarray:
    """S = Σ_i ρ^i(code[t_i]), ρ = np.roll(x, 1)."""
    D = codebook.shape[1]
    S = np.zeros(D, dtype=np.int32)
    for i, t in enumerate(seq_idx):
        S += np.roll(codebook[t].astype(np.int32), i)
    return S


def decode_sequence(S: np.ndarray, n: int, codebook: np.ndarray, bs: int = 64) -> np.ndarray:
    """ρ^{-i}(S) → 最近邻 token 索引。返回 [n] 码本下标。"""
    D = S.shape[0]
    cbT = codebook.astype(np.float32).T
    out = np.empty(n, dtype=np.int64)
    for st in range(0, n, bs):
        en = min(st + bs, n)
        U = np.empty((en - st, D), dtype=np.float32)
        for k, i in enumerate(range(st, en)):
            U[k] = np.roll(S, -i)
        sc = U @ cbT
        out[st:en] = sc.argmax(1)
    return out


def ppl_of(logits, tids, W=16):
    T = len(tids)
    ep = torch.arange(W, T - 1)
    tgt = tids[ep + 1]
    nll = F.cross_entropy(logits[ep].float(), tgt).item()
    acc = (logits[ep].float().argmax(-1) == tgt).float().mean().item()
    return math.exp(nll), acc


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="512,1024")
    ap.add_argument("--D", type=int, default=32768)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=r"C:\Users\Student\Desktop\acn-selector\runs\bench_vsa_qwen.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok, ids, uniq, remap = load_corpus()
    seq_idx_all = np.array([remap[t] for t in ids], dtype=np.int64)
    print(f"[data] tokens={len(ids)} vocab={len(uniq)} D={args.D}", flush=True)

    codebook = build_codebook(uniq, args.D)
    print("[codebook]", codebook.shape, codebook.dtype, flush=True)
    cards = Cards(CARDS, device="cpu")

    res = {"D": args.D, "runs": {}}
    for T in [int(x) for x in args.lengths.split(",")]:
        tids = torch.tensor(ids[:T], dtype=torch.long)
        seq_idx = seq_idx_all[:T]
        rec = {}
        # 1) VSA encode/decode
        t0 = time.perf_counter()
        S = encode_sequence(codebook, seq_idx)
        t_enc = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred_idx = decode_sequence(S, T, codebook)
        t_dec = time.perf_counter() - t0
        recon_tok_ids = torch.tensor([uniq[i] for i in pred_idx], dtype=torch.long)
        token_acc = float((recon_tok_ids == tids).float().mean())
        rec.update(vsa_encode_s=t_enc, vsa_decode_s=t_dec, token_acc=token_acc,
                   memory_bytes=int(S.nbytes))
        print(f"[VSA] T={T} token_acc={token_acc*100:.2f}% enc={t_enc:.2f}s dec={t_dec:.2f}s "
              f"mem={S.nbytes} bytes", flush=True)

        # 2) Original baseline: full original context
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = forward(tids, cards, None, 1.0, 1.0)
        t_base = time.perf_counter() - t0
        ppl, acc = ppl_of(logits, tids)
        rec.update(orig_ppl=ppl, orig_acc=acc, orig_sec=t_base)
        print(f"[original Qwen full-attn T={T}] PPL={ppl:.3f} acc={acc*100:.1f}% {t_base:.1f}s", flush=True)
        del logits

        # 3) VSA-reconstructed context (converted Qwen int8 cards)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = forward(recon_tok_ids, cards, None, 1.0, 1.0)
        t_vsa = time.perf_counter() - t0
        ppl2, acc2 = ppl_of(logits, recon_tok_ids)   # 目标也是重建序列的 next token（自洽）
        rec.update(vsa_ppl=ppl2, vsa_acc=acc2, vsa_forward_sec=t_vsa)
        print(f"[VSA-Qwen T={T}] PPL={ppl2:.3f} acc={acc2*100:.1f}% {t_vsa:.1f}s", flush=True)
        del logits

        # 4) control: recent-window only (keep last 64 tokens, zero out rest? we simply evaluate on reconstructed prefix only)
        res["runs"][str(T)] = rec

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[saved]", out)


if __name__ == "__main__":
    main()
