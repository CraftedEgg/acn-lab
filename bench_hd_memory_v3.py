"""Final consolidated HD/VSA benchmarks with centered (whitened) embeddings."""
from __future__ import annotations

import json
import time
import numpy as np
from tokenizers import Tokenizer

from hd_memory import random_hypervectors, project_embeddings, encode_sequence, decode_sequence


def top1_acc(u, codebook, target, bs=256):
    cb = codebook.astype(np.float32).T
    c = 0
    for i in range(0, u.shape[0], bs):
        sc = u[i:i + bs].astype(np.float32) @ cb
        c += int((sc.argmax(1) == target[i:i + bs]).sum())
    return c / u.shape[0]


def capacity(item_hv, D, Ns, seed=0):
    V = item_hv.shape[0]
    rng = np.random.default_rng(seed)
    r_v = random_hypervectors(1, D, seed=999)[0].astype(np.int32)
    cb = item_hv[:, :D]
    vcb = (cb.astype(np.int32) * r_v[None, :]).astype(np.int8)
    out = {}
    for N in Ns:
        keys = rng.choice(V, size=N, replace=False)
        vals = rng.integers(0, V, size=N)
        t0 = time.perf_counter()
        M = (cb[keys].astype(np.int32) * vcb[vals].astype(np.int32)).sum(0)
        tw = time.perf_counter() - t0
        t0 = time.perf_counter()
        u = cb[keys].astype(np.int32) * M[None, :]
        acc = top1_acc(u, vcb, vals)
        tr = time.perf_counter() - t0
        out[str(N)] = {"acc": acc, "write_ms": tw * 1000, "read_ms": tr * 1000}
        print(f"D={D} N={N:4d} acc={acc*100:5.1f}% write={tw*1000:.1f}ms read={tr*1000:.1f}ms", flush=True)
    return out


def sequence(codebook, seq_ids, D, ns):
    cb = codebook[:, :D]
    out = {}
    for n in ns:
        seq = seq_ids[2000:2000 + n]
        t0 = time.perf_counter()
        S = encode_sequence(cb[seq])
        tw = time.perf_counter() - t0
        t0 = time.perf_counter()
        u = decode_sequence(S, n)
        pos = np.linspace(0, n - 1, min(128, n)).astype(int)
        acc = top1_acc(u[pos], cb, seq[pos])
        tr = time.perf_counter() - t0
        out[str(n)] = {"acc": acc, "encode_s": tw, "decode_s": tr}
        print(f"seq D={D} n={n:4d} acc={acc*100:5.1f}% enc={tw:.3f}s dec={tr:.3f}s", flush=True)
    return out


def main():
    tok = Tokenizer.from_file(r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    all_ids = tok.encode(open(r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt", encoding="utf-8").read()).ids
    uniq = sorted(set(all_ids)); remap = {t: i for i, t in enumerate(uniq)}
    seq_ids = np.array([remap[t] for t in all_ids])
    arr = np.load(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8\embed.npy", mmap_mode="r")
    sc = np.load(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8\embed_scale.npz")["scale"].astype(np.float32)
    idx = np.array(uniq)
    emb = arr[idx].astype(np.float32) * sc[idx]
    xc = emb - emb.mean(0, keepdims=True)

    res = {"capacity_centered": {}, "sequence_centered": {}, "sequence_random": {}}
    for D in [2048, 4096, 8192]:
        hv = project_embeddings(xc, D, seed=0)
        res["capacity_centered"][str(D)] = capacity(hv, D, [64, 128, 256, 512, 1024])

    hv8 = project_embeddings(xc, 8192, seed=0)
    res["sequence_centered"]["8192"] = sequence(hv8, seq_ids, 8192, [64, 256, 512, 1024])
    rnd = random_hypervectors(len(uniq), 8192, seed=1)
    res["sequence_random"]["8192"] = sequence(rnd, seq_ids, 8192, [64, 256, 512, 1024])

    json.dump(res, open(r"C:\Users\Student\Desktop\acn-selector\runs\bench_hd_memory_v3.json", "w"), indent=2)
    print("saved")


if __name__ == "__main__":
    main()
