"""Oracle heavy-hitter budget v2: per-query allowed = own recent window R + sink + global HH set.

Importance from full attention (oracle, global). Budget M = |HH| + R + sink ~= 1024.
Compare FIFO window M=1024: PPL 21.22 at T=2048.
"""
from __future__ import annotations

import json
import math
import time

import torch
import torch.nn.functional as F

from acn_infer_v2 import Cards
from tokenizers import Tokenizer

CARDS = r"C:\Users\Student\Desktop\acn-selector\cards15b_int8"
TOK = r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json"
TEXT = r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt"


def compute_importance(cards, tids):
    T = tids.shape[0]
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    imps = []
    with torch.no_grad():
        for l in range(cards.L):
            w = cards.layer(l)
            x = cards.rms(H, w["n1"])
            q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
            k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            q, k = cards.rope(q, pos), cards.rope(k, pos)
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
            s = (q @ k.transpose(-1, -2)) / math.sqrt(cards.hd)
            s = s.masked_fill(causal[None, None], float("-inf"))
            p = torch.softmax(s, dim=-1)
            imps.append(p.sum(dim=(0, 1, 2)))
            o = p @ v
            H = H + o.transpose(1, 2).reshape(1, T, cards.D) @ w["wo"].T
            X = cards.rms(H, w["n2"]).reshape(T, cards.D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            H = H + (act @ w["wd"].T).view(1, T, cards.D)
            cards.free_layer(l)
            del v, p, o, X, act, x, q, k, s
    return imps


def forward_masks(cards, tids, masks):
    """masks: list of [T,T] bool (allowed attention entries) per layer or None."""
    T = tids.shape[0]
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    with torch.no_grad():
        for l in range(cards.L):
            w = cards.layer(l)
            x = cards.rms(H, w["n1"])
            q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
            k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            q, k = cards.rope(q, pos), cards.rope(k, pos)
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
            s = (q @ k.transpose(-1, -2)) / math.sqrt(cards.hd)
            s = s.masked_fill(causal[None, None], float("-inf"))
            if masks is not None:
                s = s.masked_fill(~masks[l][None, None], float("-inf"))
            p = torch.softmax(s, dim=-1)
            o = p @ v
            H = H + o.transpose(1, 2).reshape(1, T, cards.D) @ w["wo"].T
            X = cards.rms(H, w["n2"]).reshape(T, cards.D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            H = H + (act @ w["wd"].T).view(1, T, cards.D)
            cards.free_layer(l)
            del v, p, o, X, act, x, q, k, s
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    return h @ cards.head.T


def main():
    torch.set_num_threads(12)
    T = 2048
    tok = Tokenizer.from_file(TOK)
    ids = tok.encode(open(TEXT, encoding="utf-8").read()).ids[:T]
    tids = torch.tensor(ids, dtype=torch.long)
    cards = Cards(CARDS, device="cpu")
    t0 = time.time()
    imps = compute_importance(cards, tids)
    print("importance done", round(time.time() - t0, 1), flush=True)
    pos = torch.arange(T)
    ep = torch.arange(16, T - 1); tgt = tids[ep + 1]
    res = {}

    for R in [32, 64, 128, 256]:
        hh_n = 1024 - R - 4
        masks = []
        for l in range(cards.L):
            hh = torch.zeros(T, dtype=torch.bool)
            hh[imps[l].topk(hh_n).indices] = True
            hh[:4] = True
            recent = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - R)
            m = recent | hh[None, :]
            masks.append(m)
        t0 = time.time()
        lg = forward_masks(cards, tids, masks)
        nll = F.cross_entropy(lg[ep].float(), tgt).item()
        res[f"HH+R{R}"] = {"ppl": math.exp(nll), "sec": time.time() - t0}
        print(f"HH+recent R={R}: PPL={math.exp(nll):.3f} ({time.time()-t0:.1f}s)", flush=True)
        del lg, masks

    json.dump(res, open(r"C:\Users\Student\Desktop\acn-selector\runs\hh_oracle_budget_v2.json", "w"), indent=2)
    print("saved")


if __name__ == "__main__":
    main()
