# -*- coding: utf-8 -*-
"""纯量化同字节对照探针：直接对真实 layer-0 K/V 做 int 量化（per-token/per-head 行对称），
测“只量化、不重建”的下游 PPL —— 重建式记忆在相同存储字节下要打败的对手。

用法：
    py -3.12 kv_quant_probe.py --bits 32,8,4,3,2 --threads 8 --out runs/kv_quant_baseline.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from reconstruction_memory_probe import forward_subset_recon
from reconstruction_memory_v2_tokenlm import FixedMem, l0_kv
from summary_card_all_layers_probe import ppl_acc


def quant_sym(x: torch.Tensor, bits: int, group: int = 0) -> torch.Tensor:
    """对称 int 量化再反量化。x: [..., hd]；group=0 → 整行（每 token 每头一个 scale），否则每 group 个元素一个 scale。"""
    if bits >= 32:
        return x
    qmax = float(2 ** (bits - 1) - 1)
    if group and group > 0:
        xr = x.reshape(*x.shape[:-1], -1, group)
        scale = xr.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
        q = torch.round(xr / scale).clamp(-qmax, qmax)
        return (q * scale).reshape(x.shape)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
    q = torch.round(x / scale).clamp(-qmax, qmax)
    return q * scale


def quant_chan(x: torch.Tensor, bits: int) -> torch.Tensor:
    """per-channel：沿 token 维取 amax（x: [nkv, T, hd]）。KIVI 风格对 K 做法。"""
    if bits >= 32:
        return x
    qmax = float(2 ** (bits - 1) - 1)
    scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    q = torch.round(x / scale).clamp(-qmax, qmax)
    return q * scale


def quant_pair(k, v, bits, scheme):
    if scheme == "row":
        return quant_sym(k, bits, 0), quant_sym(v, bits, 0)
    if scheme == "kivi":                     # K per-channel, V per-token/row
        return quant_chan(k, bits), quant_sym(v, bits, 0)
    if scheme == "chan":
        return quant_chan(k, bits), quant_chan(v, bits)
    if scheme == "g32":
        return quant_sym(k, bits, 32), quant_sym(v, bits, 32)
    if scheme == "g64":
        return quant_sym(k, bits, 64), quant_sym(v, bits, 64)
    raise SystemExit(f"unknown scheme {scheme}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--bits", default="32,8,4,3,2")
    ap.add_argument("--scheme", default="row", choices=["row", "kivi", "chan", "g32", "g64"],
                    help="row=每 token 每头一个 scale；kivi=K 每 channel + V 每 token；chan=都每 channel；g32/g64=每 32/64 维一组")
    ap.add_argument("--group", type=int, default=0, help="0=每行(128 维)一个 scale；32/64=每 group 一个 scale")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="runs/kv_quant_baseline.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tids = torch.tensor(ids[:args.T], dtype=torch.long)
    cards = Cards(args.cards, device="cpu", dtype=torch.float32)
    w0 = cards.layer(0)
    _, k, v = l0_kv(cards, w0, tids)
    nkv, hd = k.shape[0], k.shape[-1]

    with torch.no_grad():
        t0 = time.perf_counter()
        lg_full = forward(tids, cards, None, 1.0, 1.0)
        ppl_f, acc_f, _ = ppl_acc(lg_full, tids)
        t_full = time.perf_counter() - t0
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    values_per_block = args.G * nkv * hd * 2          # 16 token × nkv × hd × (K+V)
    res = {"config": vars(args), "full": {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}, "results": []}
    for bits in [int(x) for x in args.bits.split(",")]:
        qk, qv = quant_pair(k, v, bits, args.scheme)
        with torch.no_grad():
            t0 = time.perf_counter()
            lg = forward_subset_recon(cards, tids, FixedMem(qk, qv), args.G, 0)
            ppl, acc, _ = ppl_acc(lg, tids)
            dt = time.perf_counter() - t0
        item = {"bits": bits, "scheme": args.scheme, "group": args.group,
                "bytes_per_block": values_per_block * bits / 8.0,
                "vs_fp32": 32.0 / bits,
                "ppl": ppl, "acc": acc,
                "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0, "fwd_s": dt}
        res["results"].append(item)
        print("[quant]", json.dumps(item, ensure_ascii=False), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
