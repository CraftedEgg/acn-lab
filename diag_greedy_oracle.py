"""Greedy value-aware oracle: how much output error could a perfect selector remove vs dot top-K?"""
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
    layers = [5, 13, 20, 27]
    # sample queries
    QS = torch.linspace(RECENT + 32, T - 1, 32).long()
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

        if l in layers:
            h = cards.nh
            # candidates for sampled queries
            cand = pos[None, :] <= (QS[:, None] - RECENT)  # [Q,T]
            pm = p[0][:, QS, :].masked_fill(~cand[None], 0.0)  # [nh,Q,T]
            pm = pm.permute(1, 0, 2).contiguous()  # [Q,nh,T]
            vv = v[0].contiguous()  # [nh,T,hd]
            full_o = o_full[0][:, QS, :].permute(1, 0, 2).contiguous()  # [Q,nh,hd]
            M = pm.sum(-1, keepdim=True).clamp_min(1e-12)       # [Q,nh,1]
            target = (pm.unsqueeze(-1) * vv.unsqueeze(0)).sum(-2) / M  # [Q,nh,hd]
            base_err = (target - full_o).norm(dim=-1)

            for K in (16, 64):
                # dot top-K: p top-K (weights from pm renormalized)
                idx = pm.topk(K, dim=-1).indices
                wsel = torch.gather(pm, -1, idx)
                wsel = wsel / wsel.sum(-1, keepdim=True).clamp_min(1e-12)
                osel = (wsel.unsqueeze(-1) * torch.gather(vv.unsqueeze(0).expand(len(QS), -1, -1, -1), -2,
                                                           idx.unsqueeze(-1).expand(-1, -1, -1, cards.hd))).sum(-2)
                dot_err = (osel - target).norm(dim=-1)

                # greedy
                sel = torch.zeros(len(QS), h, T, dtype=torch.bool)
                avail = cand.unsqueeze(1).expand(-1, h, -1).clone()
                cur = torch.zeros(len(QS), h, cards.hd)
                curM = torch.zeros(len(QS), h)
                for step in range(K):
                    den = curM.unsqueeze(-1) + pm                      # [Q,nh,T]
                    o_new = (cur.unsqueeze(-2) * curM[..., None, None] + pm.unsqueeze(-1) * vv.unsqueeze(0)) / \
                            den.unsqueeze(-1).clamp_min(1e-12)
                    err = (o_new - target.unsqueeze(-2)).norm(dim=-1)     # [Q,nh,T]
                    err = err.masked_fill(~avail, float("inf"))
                    j = err.argmin(-1)                                   # [Q,nh]
                    take = F.one_hot(j, T).bool()
                    pj = (pm * take).sum(-1)
                    vj = torch.gather(vv.unsqueeze(0).expand(len(QS), -1, -1, -1), -2,
                                      j.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, cards.hd)).squeeze(-2)
                    cur = (cur * curM.unsqueeze(-1) + pj.unsqueeze(-1) * vj) / (curM + pj).clamp_min(1e-12).unsqueeze(-1)
                    curM = curM + pj
                    avail = avail & ~take
                    sel = sel | take
                greedy_err = (cur - target).norm(dim=-1)

                r = {
                    "dot_rel_error": (dot_err / base_err.clamp_min(1e-12)).mean().item(),
                    "greedy_rel_error": (greedy_err / base_err.clamp_min(1e-12)).mean().item(),
                    "dot_abs_err": dot_err.mean().item(),
                    "greedy_abs_err": greedy_err.mean().item(),
                    "base_abs_err": base_err.mean().item(),
                }
                out[f"{l}_{K}"] = r
                print(f"L{l:02d} K{K:2d} dot rel={r['dot_rel_error']:.3f} greedy rel={r['greedy_rel_error']:.3f} "
                      f"abs dot={r['dot_abs_err']:.3f} greedy={r['greedy_abs_err']:.3f} base={r['base_abs_err']:.3f}",
                      flush=True)

        H = H + (o_full.transpose(1, 2).reshape(1, T, cards.D)) @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)

    with open(r"C:\Users\Student\Desktop\acn-selector\runs\greedy_oracle_diag.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved")


if __name__ == "__main__":
    main()
