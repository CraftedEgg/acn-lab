"""One isolated-process worker for VSA vs baseline performance measurement.

Prints a single JSON line with timings and memory. Run by bench_vsa_perf.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import psutil

PROC = psutil.Process(os.getpid())


def mem():
    mi = PROC.memory_info()
    return {"rss_mb": round(mi.rss / 1e6, 1), "peak_mb": round(getattr(mi, "peak_wset", mi.rss) / 1e6, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "vsa"], required=True)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--D", type=int, default=65536)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    t_start = time.perf_counter()
    import torch
    import numpy as np
    from tokenizers import Tokenizer
    from acn_infer_v2 import Cards, forward
    from vsa_qwen import (load_corpus, build_codebook, encode_sequence,
                          decode_sequence, ppl_of)

    torch.set_num_threads(args.threads)
    stages = {}
    t0 = time.perf_counter()
    tok, ids, uniq, remap = load_corpus()
    stages["tokenize_s"] = round(time.perf_counter() - t0, 3)
    tids = torch.tensor(ids[:args.T], dtype=torch.long)
    m_after_data = mem()

    t0 = time.perf_counter()
    cards = Cards(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8", device="cpu")
    stages["load_cards_s"] = round(time.perf_counter() - t0, 3)
    m_after_cards = mem()

    rec = {"mode": args.mode, "T": args.T, "D": args.D if args.mode == "vsa" else None,
           "mem_after_data": m_after_data, "mem_after_cards": m_after_cards, "stages": stages}

    if args.mode == "vsa":
        t0 = time.perf_counter()
        codebook = build_codebook(uniq, args.D)
        stages["codebook_s"] = round(time.perf_counter() - t0, 3)
        rec["mem_after_codebook"] = mem()
        rec["codebook_bytes"] = int(codebook.nbytes)

        seq_idx = np.array([remap[t] for t in ids[:args.T]], dtype=np.int64)
        t0 = time.perf_counter()
        S = encode_sequence(codebook, seq_idx)
        stages["encode_s"] = round(time.perf_counter() - t0, 3)
        rec["mem_after_encode"] = mem()
        rec["memory_bytes_int32"] = int(S.nbytes)

        t0 = time.perf_counter()
        pred = decode_sequence(S, args.T, codebook)
        stages["decode_s"] = round(time.perf_counter() - t0, 3)
        rec["mem_after_decode"] = mem()
        recon_ids = torch.tensor([uniq[i] for i in pred], dtype=torch.long)
        rec["token_acc"] = float((recon_ids == tids).float().mean())
        eval_ids = recon_ids
    else:
        eval_ids = tids

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = forward(eval_ids, cards, None, 1.0, 1.0)
    stages["forward_s"] = round(time.perf_counter() - t0, 3)
    rec["mem_after_forward"] = mem()

    ppl, acc = ppl_of(logits, eval_ids)
    rec["ppl"] = ppl
    rec["acc"] = acc
    rec["total_s"] = round(time.perf_counter() - t_start, 2)
    # tiny per-stream profile of what dominates
    print("JSON:" + json.dumps(rec))


if __name__ == "__main__":
    main()
