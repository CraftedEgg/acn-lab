"""Repeated in-process latency benchmark: baseline forward vs VSA encode+decode+forward."""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from acn_infer_v2 import Cards, forward
from vsa_qwen import load_corpus, build_codebook, encode_sequence, decode_sequence, ppl_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--D", type=int, default=65536)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=r"C:\Users\Student\Desktop\acn-selector\runs\bench_vsa_latency.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok, ids, uniq, remap = load_corpus()
    T = args.T
    tids = torch.tensor(ids[:T], dtype=torch.long)
    seq_idx = [remap[t] for t in ids[:T]]
    codebook = build_codebook(uniq, args.D)
    S = encode_sequence(codebook, seq_idx)
    pred = decode_sequence(S, T, codebook)
    recon = torch.tensor([uniq[i] for i in pred], dtype=torch.long)
    acc = float((recon == tids).float().mean())
    print(f"token_acc={acc*100:.2f}%", flush=True)
    cards = Cards(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8", device="cpu")

    def timed(fn):
        t0 = time.perf_counter(); out = fn(); return time.perf_counter() - t0, out

    with torch.no_grad():
        # warmup
        timed(lambda: forward(tids, cards, None, 1.0, 1.0))
        fwd_orig, fwd_recon, enc_t, dec_t = [], [], [], []
        for r in range(args.reps):
            dt, lg = timed(lambda: forward(tids, cards, None, 1.0, 1.0)); fwd_orig.append(dt); del lg
            dt, lg = timed(lambda: forward(recon, cards, None, 1.0, 1.0)); fwd_recon.append(dt); del lg
            dt, _ = timed(lambda: encode_sequence(codebook, seq_idx)); enc_t.append(dt)
            dt, _ = timed(lambda: decode_sequence(S, T, codebook)); dec_t.append(dt)

    res = {
        "T": T, "D": args.D, "reps": args.reps, "token_acc": acc,
        "forward_orig_s": fwd_orig, "forward_recon_s": fwd_recon,
        "encode_s": enc_t, "decode_s": dec_t,
        "median_forward_orig_s": statistics.median(fwd_orig),
        "median_forward_recon_s": statistics.median(fwd_recon),
        "median_encode_s": statistics.median(enc_t),
        "median_decode_s": statistics.median(dec_t),
        "median_total_orig_s": statistics.median(fwd_orig),
        "median_total_vsa_s": statistics.median(fwd_recon) + statistics.median(enc_t) + statistics.median(dec_t),
    }
    res["overhead_vs_orig_pct"] = (res["median_total_vsa_s"] / res["median_total_orig_s"] - 1) * 100
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
