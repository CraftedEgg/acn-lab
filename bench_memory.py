"""Context-card memory benchmark: compare full attention vs block-card top-k retrieval.

Usage:
    py -3.14 bench_memory.py --lengths 256,512,1024 --configs B2_K8,B4_K16,B8_K16
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from acn_memory import MemConfig, memory_attention_forward


def parse_cfg(s: str, max_cards: int, key_mode: str, score_mode: str) -> MemConfig:
    parts = dict(p.split("=") for p in s.split("_") if "=" in p)
    return MemConfig(
        block=int(parts.get("B", 4)),
        recent=int(parts.get("R", 32)),
        top_k=int(parts.get("K", 16)),
        max_cards=int(parts.get("M", max_cards)),
        score_mode=score_mode,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default=r"C:\Users\Student\Desktop\acn-selector\cards15b_int8")
    ap.add_argument("--tokenizer", default=r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt")
    ap.add_argument("--lengths", default="256,512,1024,2048")
    ap.add_argument("--configs", default="B4_R32_K16,B8_R32_K16,B4_R64_K32")
    ap.add_argument("--max-cards", type=int, default=256)
    ap.add_argument("--key-mode", default="qproj")
    ap.add_argument("--score-mode", default="dot")
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=r"C:\Users\Student\Desktop\acn-selector\runs\bench_memory.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    max_len = max(int(x) for x in args.lengths.split(","))
    print(f"[data] {len(ids)} tokens, max_len={max_len}", flush=True)
    cards = Cards(args.cards, device="cpu")
    cfgs = [c for c in args.configs.split(",") if c]
    res = {"config": vars(args), "full": {}, "memory": {}}

    for L in [int(x) for x in args.lengths.split(",")]:
        if L > len(ids):
            continue
        tids = torch.tensor(ids[:L], dtype=torch.long)
        eval_pos = torch.arange(args.W, L - 1)
        tgt = tids[eval_pos + 1]

        t0 = time.time()
        with torch.no_grad():
            logits = forward(tids, cards, None, 1.0, 1.0)
        dt = time.time() - t0
        lg = logits[eval_pos].float()
        nll = F.cross_entropy(lg, tgt).item()
        st = {"ppl": float(torch.exp(torch.tensor(nll))), "nll": nll,
              "acc1": (lg.argmax(-1) == tgt).float().mean().item(),
              "sec": dt, "tok_s": L / dt}
        res["full"][str(L)] = st
        print(f"[full L={L:4d}] PPL={st['ppl']:8.2f} acc={st['acc1']*100:5.1f}% {dt:6.2f}s ({st['tok_s']:.1f} tok/s)", flush=True)
        del logits, lg
        gc.collect()

        for cname in cfgs:
            cfg = parse_cfg(cname, args.max_cards, args.key_mode, args.score_mode)
            t0 = time.time()
            with torch.no_grad():
                logits, gap = memory_attention_forward(tids, cards, mem=cfg, return_gap=True)
            dt = time.time() - t0
            lg = logits[eval_pos].float()
            nll = F.cross_entropy(lg, tgt).item()
            st = {"ppl": float(torch.exp(torch.tensor(nll))), "nll": nll,
                  "acc1": (lg.argmax(-1) == tgt).float().mean().item(),
                  "gap": gap, "sec": dt, "tok_s": L / dt,
                  "n_cards": (L + cfg.block - 1) // cfg.block}
            res["memory"].setdefault(cname, {})[str(L)] = st
            print(f"[{cname:10s} L={L:4d}] PPL={st['ppl']:8.2f} acc={st['acc1']*100:5.1f}% "
                  f"gap={gap:.3f} {dt:6.2f}s ({st['tok_s']:.1f} tok/s)", flush=True)
            del logits, lg
            gc.collect()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
