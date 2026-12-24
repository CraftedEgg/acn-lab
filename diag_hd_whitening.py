"""Try whitening embeddings before hypervector projection to reduce mutual coherence."""
from __future__ import annotations

import json
import numpy as np
from tokenizers import Tokenizer

from hd_memory import project_embeddings, random_hypervectors


def top1_acc(u, codebook, target, bs=256):
    cb = codebook.astype(np.float32).T
    c = 0
    for i in range(0, u.shape[0], bs):
        sc = u[i:i + bs].astype(np.float32) @ cb
        c += int((sc.argmax(1) == target[i:i + bs]).sum())
    return c / u.shape[0]


def cap(item_hv, D, Ns=(128, 256, 512), seed=0):
    V = item_hv.shape[0]
    rng = np.random.default_rng(seed)
    r_v = random_hypervectors(1, D, seed=999)[0].astype(np.int32)
    cb = item_hv[:, :D]
    vcb = (cb.astype(np.int32) * r_v[None, :]).astype(np.int8)
    out = {}
    for N in Ns:
        keys = rng.choice(V, size=N, replace=False)
        vals = rng.integers(0, V, size=N)
        M = (cb[keys].astype(np.int32) * vcb[vals].astype(np.int32)).sum(0)
        u = cb[keys].astype(np.int32) * M[None, :]
        out[N] = top1_acc(u, vcb, vals)
    return out


def coh(hv):
    x = hv[:300].astype(np.float32)
    g = x @ x.T / hv.shape[1]
    off = g[~np.eye(300, dtype=bool)]
    return float(off.mean()), float(np.abs(off).mean()), float(off.max())


def main():
    tok = Tokenizer.from_file(r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ids = tok.encode(open(r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt", encoding="utf-8").read()).ids
    uniq = sorted(set(ids))
    arr = np.load(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8\embed.npy", mmap_mode="r")
    sc = np.load(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8\embed_scale.npz")["scale"].astype(np.float32)
    idx = np.array(uniq)
    emb = arr[idx].astype(np.float32) * sc[idx]
    D = 8192
    res = {}

    variants = {}
    variants["raw"] = emb
    variants["centered"] = emb - emb.mean(0, keepdims=True)
    xc = variants["centered"]
    # PCA whitening with shrinkage
    u_, s_, vt_ = np.linalg.svd(xc, full_matrices=False)
    for eps in [0.1, 1.0, 10.0]:
        z = xc @ vt_.T / np.sqrt((s_ ** 2) / len(xc) + eps)
        variants[f"whiten_eps{eps}"] = z.astype(np.float32)
    for name, x in variants.items():
        hv = project_embeddings(x, D, seed=0)
        c = coh(hv)
        a = cap(hv, D)
        res[name] = {"coherence": c, "capacity": a}
        print(f"{name:16s} corr mean={c[0]:+.4f} |mean|={c[1]:.4f} max={c[2]:.3f} cap={ {k: round(v*100,1) for k,v in a.items()} }", flush=True)

    hv_rnd = random_hypervectors(len(uniq), D, seed=1)
    print("random", coh(hv_rnd), cap(hv_rnd, D))
    res["random"] = {"coherence": coh(hv_rnd), "capacity": cap(hv_rnd, D)}
    json.dump(res, open(r"C:\Users\Student\Desktop\acn-selector\runs\hd_whitening_diag.json", "w"), indent=2)


if __name__ == "__main__":
    main()
