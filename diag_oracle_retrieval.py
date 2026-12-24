"""Oracle diagnostics for learned retrieval.

For selected layers/heads and a long query slice, measure:
  - attention mass captured by dot-product top-K over candidate cards
  - attention mass captured by oracle top-K (true full-attention weights)
  - output relative error for: dot top-K, oracle top-K, oracle block-mean (B=4)
This tells us whether a better scorer can improve quality, and whether block compression is
information-limited (oracle block-mean error large => scorer cannot rescue mean-V cards).
"""
from __future__ import annotations

import json
import math
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\Student\Desktop\acn-selector")
from acn_infer_v2 import Cards


def main():
    torch.set_num_threads(12)
    torch.manual_seed(0)
    T = 1024
    RECENT = 32
    cards = Cards(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8", device="cpu")
    tok = __import__("tokenizers").Tokenizer.from_file(
        r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ids = tok.encode(open(r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt", encoding="utf-8").read()).ids[:T]
    tids = torch.tensor(ids, dtype=torch.long)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

    H = cards.embed[tids].unsqueeze(0)
    out = {}
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        rep = cards.nh // cards.nkv
        k = k.repeat_interleave(rep, 1)
        v = v.repeat_interleave(rep, 1)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(cards.hd)
        s = s.masked_fill(causal[None, None], float("-inf"))
        p = torch.softmax(s, dim=-1)          # [1, nh, T, T]
        o_full = p @ v                        # [1, nh, T, hd]

        # candidates: for query i, tokens j <= i - RECENT (older than recent window)
        qpos = torch.arange(T)
        cand_mask = pos[None, :] <= (qpos[:, None] - RECENT)   # [T, T]

        res = {}
        for K in (16, 64):
            logits = s / 1.0  # s already scaled
            masked = logits.masked_fill(~cand_mask[None, None], float("-inf"))
            # dot top-K per head/query
            idx_dot = masked.topk(K, dim=-1).indices
            # oracle top-K by p
            pm = p.masked_fill(~cand_mask[None, None], 0.0)
            idx_or = pm.topk(K, dim=-1).indices

            def coverage(idx):
                mass = torch.gather(pm, -1, idx).sum(-1)        # [1,nh,T]
                denom = pm.sum(-1).clamp_min(1e-12)
                return (mass / denom).mean().item()

            def out_err(idx, all_weights):
                wsel = torch.gather(all_weights, -1, idx)       # [1,nh,T,K]
                # renormalize selected weights only (restricted attention)
                wsel = wsel / wsel.sum(-1, keepdim=True).clamp_min(1e-12)
                vv = v.unsqueeze(-3).expand(1, cards.nh, T, T, cards.hd)
                sel = torch.gather(vv, -2, idx.unsqueeze(-1).expand(-1, -1, -1, -1, cards.hd))
                o = (wsel.unsqueeze(-1) * sel).sum(-2)
                rel = ((o - o_full).norm(dim=-1) / o_full.norm(dim=-1).clamp_min(1e-9)).mean().item()
                return rel

            res[K] = {
                "dot_mass": coverage(idx_dot),
                "oracle_mass": coverage(idx_or),
                "dot_rel": out_err(idx_dot, p),
                "oracle_rel": out_err(idx_or, p),
            }

        # oracle block-mean (B=4) upper bound: weights = sum p in block, values = mean v per block
        B = 4
        pb = p.view(1, cards.nh, T, T // B, B).sum(-1)
        vb = v.view(1, cards.nh, T // B, B, cards.hd).mean(-2)
        o_blk = pb @ vb
        rel_blk = ((o_blk - o_full).norm(dim=-1) / o_full.norm(dim=-1).clamp_min(1e-9)).mean().item()
        res["blockmean_oracle_rel"] = rel_blk

        out[str(l)] = res
        print(f"L{l:02d} K16 dot mass={res[16]['dot_mass']:.3f} oracle mass={res[16]['oracle_mass']:.3f} "
              f"rel dot={res[16]['dot_rel']:.3f} oracle={res[16]['oracle_rel']:.3f} | "
              f"K64 mass dot={res[64]['dot_mass']:.3f} oracle={res[64]['oracle_mass']:.3f} "
              f"rel {res[64]['dot_rel']:.3f}/{res[64]['oracle_rel']:.3f} | block-mean oracle rel={rel_blk:.3f}",
              flush=True)

        # advance full forward with true attention
        H = H + (o_full.transpose(1, 2).reshape(1, T, cards.D)) @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)

    with open(r"C:\Users\Student\Desktop\acn-selector\runs\oracle_retrieval_diag.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
