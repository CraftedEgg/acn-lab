"""Oracle heavy-hitter budget diagnostic (H2O-style importance, global) at T=2048.

Step 1: run full attention, accumulate per-layer per-token importance = sum of attention received.
Step 2: keep top-M tokens per layer (M=1024) by importance (+ sink), restrict attention to them,
        recompute full forward, measure PPL.
Compare: full 19.01, FIFO sliding-window M=1024: 21.22.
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
            # importance: sum of attention received from queries (sum over batch, heads, query)
            imps.append(p.sum(dim=(0, 1, 2)))
            o = p @ v
            H = H + o.transpose(1, 2).reshape(1, T, cards.D) @ w["wo"].T
            X = cards.rms(H, w["n2"]).reshape(T, cards.D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            H = H + (act @ w["wd"].T).view(1, T, cards.D)
            cards.free_layer(l)
            del v, p, o, X, act, x, q, k, s
    return imps


def forward_allowed(cards, tids, allowed):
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
            if allowed is not None:
                s = s.masked_fill(~allowed[l][None, None, None, :], float("-inf"))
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
    M = 1024
    tok = Tokenizer.from_file(TOK)
    ids = tok.encode(open(TEXT, encoding="utf-8").read()).ids[:T]
    tids = torch.tensor(ids, dtype=torch.long)
    cards = Cards(CARDS, device="cpu")
    t0 = time.time()
    imps = compute_importance(cards, tids)
    print("importance done", round(time.time() - t0, 1), flush=True)

    res = {}
    # variant A: top-M by sum of attention
    for name, fn in [("topM_sum", lambda imp: imp), ]:
        allowed = []
        for l in range(cards.L):
            a = torch.zeros(T, dtype=torch.bool)
            idx = imps[l].topk(M).indices
            a[idx] = True
            # always keep sink 0..3
            a[:4] = True
            allowed.append(a)
        t0 = time.time()
        lg = forward_allowed(cards, tids, allowed)
        ep = torch.arange(16, T - 1); tgt = tids[ep + 1]
        nll = F.cross_entropy(lg[ep].float(), tgt).item()
        res[name] = {"ppl": math.exp(nll), "sec": time.time() - t0}
        print(name, "PPL", round(math.exp(nll), 3), "sec", round(time.time() - t0, 1), flush=True)
        del lg
    json.dump(res, open(r"C:\Users\Student\Desktop\acn-selector\runs\hh_oracle_budget_diag.json", "w"), indent=2)


if __name__ == "__main__":
    main()
