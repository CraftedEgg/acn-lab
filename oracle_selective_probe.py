# -*- coding: utf-8 -*-
"""选择性层低秩 oracle 探针（复现报告的自选层压缩诊断，并扩展到更多切片/量化因子）。

用法:
  py -3.12 oracle_selective_probe.py --text data/corpus.txt --start 0 --rank 8 --layers 0,1,9,11,12,18,21,27
  py -3.12 oracle_selective_probe.py --text data/corpus_ext.txt --start 3072 --rank 8 --layers safe8
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch

from acn_infer_v2 import Cards
from summary_card_all_layers_probe import ppl_acc

SAFE8 = [0, 1, 9, 11, 12, 18, 21, 27]
SAFE12 = [0, 1, 2, 9, 10, 11, 12, 15, 18, 21, 24, 27]


def parse_layers(s: str, L: int):
    s = (s or "").strip()
    if s in ("", "none"):
        return []
    if s == "all":
        return list(range(L))
    if s == "safe8":
        return SAFE8
    if s == "safe12":
        return SAFE12
    return [int(x) for x in s.split(",") if x.strip() != ""]


@torch.no_grad()
def forward_oracle(ids, cards, layers, rank, G=16, quant_bits=0):
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    idx = torch.arange(T, device=H.device)
    causal = idx[None, :] <= idx[:, None]
    qb = idx // G
    same = (qb[:, None] == qb[None, :])
    old = (qb[None, :] < qb[:, None]) & causal
    same_mask = same & causal
    scale = 1.0 / math.sqrt(cards.hd)
    layers = set(layers) if layers else set()

    def lowrank_block(t):
        # t: [1, nkv, T, hd] (rotated) -> [1, nkv, T, hd]
        nb = T // G
        tb = t[0].view(cards.nkv, nb, G, cards.hd)
        U, S, Vh = torch.linalg.svd(tb.float(), full_matrices=False)
        r = min(rank, G)
        Ur = U[..., :r]
        Sr = S[..., :r]
        Vhr = Vh[..., :r, :]
        if quant_bits and quant_bits > 0:
            # 量化因子：U*S 与 Vh 分别按行/列对称 int 量化（可存储的近似）
            qmax = float(2 ** (quant_bits - 1) - 1)
            u = (Ur * Sr[..., None, :]).reshape(cards.nkv, nb, G, r)
            sc = u.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
            u = torch.round(u / sc).clamp(-qmax, qmax) * sc
            Uh = u.reshape(cards.nkv, nb, G, r)
            sc2 = Vhr.abs().amax(dim=-2, keepdim=True).clamp_min(1e-12) / qmax
            Vq = torch.round(Vhr / sc2).clamp(-qmax, qmax) * sc2
            tr = torch.matmul(Uh, Vq)
        else:
            tr = torch.matmul(Ur * Sr[..., None, :], Vhr)
        return tr.reshape(cards.nkv, T, cards.hd).unsqueeze(0).to(t.dtype)

    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k_rep = k.repeat_interleave(rep, 1)
            v_rep = v.repeat_interleave(rep, 1)
        else:
            k_rep, v_rep = k, v

        if l not in layers or rank is None or rank <= 0:
            s = (q @ k_rep.transpose(-1, -2)) * scale
            s = s.masked_fill(~causal[None, None], float("-inf"))
            o = torch.softmax(s, dim=-1) @ v_rep
        else:
            kh = lowrank_block(k)
            vh = lowrank_block(v)
            if cards.nkv != cards.nh:
                kh = kh.repeat_interleave(rep, 1)
                vh = vh.repeat_interleave(rep, 1)
            s_true = (q @ k_rep.transpose(-1, -2)) * scale
            s_hat = (q @ kh.transpose(-1, -2)) * scale
            s = torch.where(old[None, None], s_hat, torch.where(same_mask[None, None], s_true,
                                                              torch.full_like(s_true, float("-inf"))))
            p = torch.softmax(s, dim=-1)
            o = (p * old[None, None].to(p.dtype)) @ vh + (p * same_mask[None, None].to(p.dtype)) @ v_rep
        o = o.transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = torch.nn.functional.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    return h @ cards.head.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--quant-bits", type=int, default=0, help="对低秩因子做对称 int 量化（0=不量化）")
    ap.add_argument("--layers", default="none")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    ids_all = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    ids = torch.tensor(ids_all[args.start:args.start + args.T], dtype=torch.long)
    cards = Cards(args.cards, device="cpu", dtype=torch.float32)
    layers = parse_layers(args.layers, cards.L)
    t0 = time.perf_counter()
    logits = forward_oracle(ids, cards, layers, args.rank, quant_bits=args.quant_bits)
    ppl, acc, _ = ppl_acc(logits, ids)
    dt = time.perf_counter() - t0
    res = {"text": args.text, "start": args.start, "T": args.T, "rank": args.rank, "quant_bits": args.quant_bits,
           "layers": layers, "ppl": ppl, "acc": acc, "sec": dt}
    print(json.dumps(res, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
