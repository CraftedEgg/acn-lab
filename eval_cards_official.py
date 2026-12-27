"""Fresh-process evaluation for a cards directory (default: official-bf16-derived int8)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tids = torch.tensor(ids[:args.T], dtype=torch.long, device=args.device)
    cards = Cards(args.cards, device=args.device, dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        lg = forward(tids, cards, None, 1.0, 1.0)
    dt = time.perf_counter() - t0
    ep = torch.arange(16, args.T - 1, device=args.device)
    tgt = tids[ep + 1]
    l = lg[ep].float()
    nll = F.cross_entropy(l, tgt).item()
    acc = (l.argmax(-1) == tgt).float().mean().item()
    peak = getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e6
    res = {"cards": args.cards, "T": args.T, "device": args.device,
           "ppl": math.exp(nll), "acc": acc, "sec": dt, "peak_mb": peak}
    print(json.dumps(res, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
