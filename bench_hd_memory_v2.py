"""VSA capacity re-test with role-separated key/value codebooks.

Finding from bench_hd_memory.py: using the SAME codebook for keys and values causes
self-referential collisions (value_i == key_j) that dominate the noise at N>=128.
Fix: bind every value with a shared random "value role" hypervector r_v:
    val_code(i) = item(i) ⊙ r_v
The query key is item(key). Read: (key ⊙ M) ⊙ r_v -> recovered value hypervector.
"""
from __future__ import annotations

import json
import time

import numpy as np
from tokenizers import Tokenizer

from hd_memory import random_hypervectors, project_embeddings, hamming_scores


def top1_acc(u, codebook, target, bs=256):
    cb = codebook.astype(np.float32).T
    correct = 0
    for i in range(0, u.shape[0], bs):
        sc = u[i:i + bs].astype(np.float32) @ cb
        correct += int((sc.argmax(1) == target[i:i + bs]).sum())
    return correct / u.shape[0]


def capacity(item_hv, D, Ns, seed=0, role=True):
    V = item_hv.shape[0]
    rng = np.random.default_rng(seed)
    r_v = random_hypervectors(1, D, seed=999)[0].astype(np.int32) if role else np.ones(D, np.int32)
    cb = item_hv[:, :D]
    vcb = cb.astype(np.int32) * r_v[None, :]
    out = {}
    for N in Ns:
        keys = rng.choice(V, size=N, replace=False)
        vals = rng.integers(0, V, size=N)
        M = np.zeros(D, dtype=np.int64)
        for i in range(0, N, 256):
            M += (cb[keys[i:i+256]].astype(np.int32) * vcb[vals[i:i+256]]).sum(0)
        u = cb[keys].astype(np.int32) * M[None, :]
        acc = top1_acc(u, vcb.astype(np.int8), vals)
        out[str(N)] = acc
        print(f"  role={role} D={D} N={N:4d} acc={acc*100:5.1f}%", flush=True)
    return out


def main():
    tok = Tokenizer.from_file(r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ids = tok.encode(open(r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt", encoding="utf-8").read()).ids
    uniq = sorted(set(ids)); V = len(uniq)
    arr = np.load(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8\embed.npy", mmap_mode="r")
    sc = np.load(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8\embed_scale.npz")["scale"].astype(np.float32)
    idx = np.array(uniq)
    emb = arr[idx].astype(np.float32) * sc[idx]

    D = 8192
    hv_emb = project_embeddings(emb, D)
    hv_rnd = random_hypervectors(V, D, seed=1)
    res = {}
    Ns = [64, 128, 256, 512, 1024]
    print("== embedding-projected, role-separated ==")
    res["embed_role"] = capacity(hv_emb, D, Ns)
    print("== random codes, role-separated ==")
    res["random_role"] = capacity(hv_rnd, D, Ns)
    print("== embedding, no role (same codebook collision) ==")
    res["embed_norole"] = capacity(hv_emb, D, Ns, role=False)

    # noise robustness with role-separated random codes, N=256
    rng = np.random.default_rng(0)
    N = 256
    r_v = random_hypervectors(1, D, seed=999)[0].astype(np.int32)
    vcb = (hv_rnd.astype(np.int32) * r_v[None, :]).astype(np.int8)
    keys = rng.choice(V, size=N, replace=False); vals = rng.integers(0, V, size=N)
    M = (hv_rnd[keys].astype(np.int32) * vcb[vals].astype(np.int32)).sum(0)
    noise = {}
    for q in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]:
        flip = np.ones((N, D), np.int32)
        if q > 0:
            flip[rng.random((N, D)) < q] = -1
        cue = hv_rnd[keys].astype(np.int32) * flip
        u = cue * M[None, :]
        acc = top1_acc(u, vcb, vals)
        noise[str(q)] = acc
        print(f"noise flip={q} acc={acc*100:.1f}%", flush=True)
    res["noise_random_role_N256"] = noise
    json.dump(res, open(r"C:\Users\Student\Desktop\acn-selector\runs\bench_hd_memory_v2.json", "w"), indent=2)
    print("saved")


if __name__ == "__main__":
    main()
