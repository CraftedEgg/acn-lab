"""VSA/HDC 记忆原型基准：容量、序列、噪声鲁棒性、耗时。

用法：py -3.14 bench_hd_memory.py
"""
from __future__ import annotations

import json
import time
import numpy as np
import torch
from tokenizers import Tokenizer

from hd_memory import random_hypervectors, project_embeddings, hamming_scores, encode_sequence, decode_sequence

CARDS = r"C:\Users\Student\Desktop\acn-selector\cards15b_int8"
TOK = r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json"
TEXT = r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt"


def load_corpus_vocab():
    tok = Tokenizer.from_file(TOK)
    ids = tok.encode(open(TEXT, encoding="utf-8").read()).ids
    uniq = sorted(set(ids))
    remap = {t: i for i, t in enumerate(uniq)}
    return ids, uniq, remap


def load_embeddings(uniq):
    arr = np.load(CARDS + r"\embed.npy", mmap_mode="r")
    sc = np.load(CARDS + r"\embed_scale.npz")["scale"].astype(np.float32)
    idx = np.array(uniq)
    emb = arr[idx].astype(np.float32) * sc[idx]
    return emb


def top1_acc(u: np.ndarray, codebook: np.ndarray, target: np.ndarray) -> float:
    """u [n,D] real/int -> argmax over all vocab. Chunked to bound memory."""
    n = u.shape[0]
    cb = codebook.astype(np.float32).T
    correct = 0
    bs = 256
    for i in range(0, n, bs):
        sc = u[i:i + bs].astype(np.float32) @ cb
        correct += int((sc.argmax(1) == target[i:i + bs]).sum())
    return correct / n


def exp_capacity(codebook, seed=0):
    V, Dmax = codebook.shape
    rng = np.random.default_rng(seed)
    out = {}
    for D in [2048, 4096, 8192]:
        cb = codebook[:, :D]
        row = {}
        for N in [64, 128, 256, 512, 1024]:
            if N > V:
                continue
            keys = rng.choice(V, size=N, replace=False)
            vals = rng.integers(0, V, size=N)
            t0 = time.perf_counter()
            M = np.zeros(D, dtype=np.int32)
            for i in range(0, N, 256):
                M += (cb[keys[i:i + 256]].astype(np.int32) * cb[vals[i:i + 256]].astype(np.int32)).sum(0)
            tw = time.perf_counter() - t0
            t0 = time.perf_counter()
            u = cb[keys].astype(np.int32) * M[None, :]
            acc = top1_acc(u, cb, vals)
            tr = time.perf_counter() - t0
            row[str(N)] = {"acc": acc, "write_s": tw, "read_s": tr}
            print(f"[cap] D={D:5d} N={N:4d} acc={acc*100:5.1f}% write={tw*1000:.1f}ms read={tr*1000:.1f}ms", flush=True)
        out[str(D)] = row
    return out


def exp_sequence(codebook, ids, remap, seed=0):
    out = {}
    seq_all = np.array([remap[t] for t in ids])
    for D in [2048, 4096, 8192]:
        cb = codebook[:, :D]
        row = {}
        for n in [64, 256, 512, 1024]:
            seq = seq_all[2000:2000 + n]
            t0 = time.perf_counter()
            S = encode_sequence(cb[seq])
            tw = time.perf_counter() - t0
            t0 = time.perf_counter()
            u = decode_sequence(S, n)
            # sample 128 positions for scoring
            pos = np.linspace(0, n - 1, min(128, n)).astype(int)
            acc = top1_acc(u[pos], cb, seq[pos])
            tr = time.perf_counter() - t0
            row[str(n)] = {"acc": acc, "encode_s": tw, "decode_s": tr}
            print(f"[seq] D={D:5d} n={n:4d} acc={acc*100:5.1f}% encode={tw:.2f}s decode={tr:.2f}s", flush=True)
        out[str(D)] = row
    return out


def exp_noise(codebook, seed=0):
    V, _ = codebook.shape
    rng = np.random.default_rng(seed)
    D = 8192
    cb = codebook[:, :D]
    N = 512
    keys = rng.choice(V, size=N, replace=False)
    vals = rng.integers(0, V, size=N)
    M = (cb[keys].astype(np.int32) * cb[vals].astype(np.int32)).sum(0)
    out = {}
    for q in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]:
        flip = np.ones((N, D), dtype=np.int32)
        if q > 0:
            mask = rng.random((N, D)) < q
            flip[mask] = -1
        cue = (cb[keys].astype(np.int32) * flip).astype(np.int32)
        u = cue * M[None, :]
        acc = top1_acc(u, cb, vals)
        out[str(q)] = acc
        print(f"[noise] D=8192 N=512 flip={q:.2f} acc={acc*100:5.1f}%", flush=True)
    return out


def main():
    ids, uniq, remap = load_corpus_vocab()
    print("vocab", len(uniq), "corpus tokens", len(ids))
    emb = load_embeddings(uniq)
    torch.set_num_threads(12)
    t0 = time.perf_counter()

    # 设定：用全部 1617 个语料 token 的 embedding 投影成 8192 维 ±1 超向量
    hv_all = project_embeddings(emb, 8192)
    print("projection time", time.perf_counter() - t0, "shape", hv_all.shape)

    res = {}
    res["capacity"] = exp_capacity(hv_all)
    res["sequence"] = exp_sequence(hv_all, ids, remap)
    res["noise"] = exp_noise(hv_all)

    # 随机码对照：同一容量表，随机 ±1（无语义）
    rnd = random_hypervectors(hv_all.shape[0], 8192, seed=1)
    res["capacity_random"] = exp_capacity(rnd)

    # 语义相关性统计
    sub = hv_all[:300].astype(np.float32)
    g = sub @ sub.T / 8192
    off = g[~np.eye(300, dtype=bool)]
    res["embed_hv_corr"] = {"mean": float(off.mean()), "max": float(off.max())}

    with open(r"C:\Users\Student\Desktop\acn-selector\runs\bench_hd_memory.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved")


if __name__ == "__main__":
    main()
