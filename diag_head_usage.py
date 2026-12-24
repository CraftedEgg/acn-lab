"""Per-head attention usage diagnostic: how much mass is on candidates beyond the recent window?

If many heads are 'streaming' (near-zero candidate mass), a DuoAttention-style learned
head gate can save retrieval budget on them.
"""
from __future__ import annotations

import json
import math
import sys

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
    rows = []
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
        p = torch.softmax(s, dim=-1)
        o_full = p @ v

        qpos = torch.arange(T)
        cand = pos[None, :] <= (qpos[:, None] - RECENT)  # [T,T]
        eval_q = qpos >= RECENT + 1
        pm = p[0][:, eval_q, :].masked_fill(~cand[eval_q][None], 0.0)
        mass = pm.sum(-1).mean(-1)     # [nh]
        # top-64 coverage of candidate mass
        cov = []
        for h in range(cards.nh):
            pmh = pm[h]
            top = pmh.topk(64, dim=-1).values.sum(-1)
            cov.append((top / pmh.sum(-1).clamp_min(1e-12)).mean().item())
        for h in range(cards.nh):
            rows.append({"layer": l, "head": h, "cand_mass": mass[h].item(), "top64_cov": cov[h]})

        H = H + (o_full.transpose(1, 2).reshape(1, T, cards.D)) @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)

    import statistics
    ms = [r["cand_mass"] for r in rows]
    print(f"cand_mass: min={min(ms):.4f} p25={statistics.quantiles(ms,n=4)[0]:.4f} median={statistics.median(ms):.4f} "
          f"p75={statistics.quantiles(ms,n=4)[2]:.4f} max={max(ms):.4f}")
    print("heads with cand_mass < 0.05:", sum(m < 0.05 for m in ms), "of", len(ms))
    print("heads with cand_mass < 0.10:", sum(m < 0.10 for m in ms), "of", len(ms))
    print("heads with cand_mass > 0.30:", sum(m > 0.30 for m in ms), "of", len(ms))
    # per layer summary
    for l in range(cards.L):
        lm = [r["cand_mass"] for r in rows if r["layer"] == l]
        print(f"L{l:02d} cand_mass min/mean/max = {min(lm):.3f}/{sum(lm)/len(lm):.3f}/{max(lm):.3f}")

    with open(r"C:\Users\Student\Desktop\acn-selector\runs\head_usage_diag.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
