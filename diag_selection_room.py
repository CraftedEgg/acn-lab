"""Is there room for a *value-aware* learned selector beyond dot top-K?

For sampled layers and query positions, on the candidate set C = {j <= i - recent}:
 target = attention output restricted to C (renormalized)
 compare output relative error of:
   - dot top-K (== p top-K)
   - top-K by p_j * ||v_j||  (contribution magnitude)
   - greedy subset selection minimizing ||target - sum_{j in S} w_j v_j||^2,
     with weights renormalized over S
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
    causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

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
        s = s.masked_fill(causal_mask[None, None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        o_full = p @ v

        if l in (0, 5, 13, 20, 27):
            # candidate set: j <= i - RECENT
            qpos = torch.arange(T)
            cand = pos[None, :] <= (qpos[:, None] - RECENT)  # [T,T]
            pm = p.masked_fill(~cand[None, None], 0.0)
            denom = pm.sum(-1, keepdim=True).clamp_min(1e-12)
            pn = pm / denom
            target = pn @ v  # [1,nh,T,hd]

            def err_of(idx):
                wsel = torch.gather(pn, -1, idx)
                wsel = wsel / wsel.sum(-1, keepdim=True).clamp_min(1e-12)
                vv = v.unsqueeze(-3).expand(1, cards.nh, T, T, cards.hd)
                sel = torch.gather(vv, -2, idx.unsqueeze(-1).expand(-1, -1, -1, -1, cards.hd))
                o = (wsel.unsqueeze(-1) * sel).sum(-2)
                rel = ((o - target).norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-9)).mean().item()
                cos = F.cosine_similarity(o, target, dim=-1).mean().item()
                return rel, cos

            for K in (16, 64):
                idx_dot = pm.topk(K, dim=-1).indices
                rel, cos = err_of(idx_dot)
                # value-aware ranking: p * ||v||
                vnorm = v.norm(dim=-1)  # [1,nh,T]
                imp = pm * vnorm[..., None, :] if False else pm * vnorm.unsqueeze(2)
                idx_v = imp.topk(K, dim=-1).indices
                rel_v, cos_v = err_of(idx_v)
                # rank by p * (v · target_unit)
                proj = torch.einsum("bhkd,bhqd->bhqk", v, target)  # [1,nh,Tq,Tk]
                imp2 = pm * proj.clamp_min(0)
                idx_p = imp2.topk(K, dim=-1).indices
                rel_p, cos_p = err_of(idx_p)
                out[f"{l}_{K}"] = {"dot_rel": rel, "dot_cos": cos, "pnorm_rel": rel_v, "pnorm_cos": cos_v,
                                   "pproj_rel": rel_p, "pproj_cos": cos_p}
                print(f"L{l:02d} K{K:2d}: dot rel={rel:.3f} | p*||v|| rel={rel_v:.3f} | p*proj rel={rel_p:.3f}", flush=True)

        H = H + (o_full.transpose(1, 2).reshape(1, T, cards.D)) @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)

    with open(r"C:\Users\Student\Desktop\acn-selector\runs\selection_room_diag.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved")


if __name__ == "__main__":
    main()
