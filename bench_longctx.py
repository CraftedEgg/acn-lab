"""长上下文基线评测：用 acn_infer_v2.forward 测不同长度下的 PPL / 延迟 / 峰值内存。

用法：
    py -3.14 bench_longctx.py --text <长文本> --lengths 256,512,1024,2048 --threads 12
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward


def peak_mb() -> float:
    try:
        return torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8")
    ap.add_argument("--tokenizer", default=r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt")
    ap.add_argument("--lengths", default="256,512,1024,2048")
    ap.add_argument("--attn-f", type=float, default=1.0)
    ap.add_argument("--sparsity", type=float, default=1.0)
    ap.add_argument("--sel-dir", default="")
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/bench_longctx.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    max_len = max(int(x) for x in args.lengths.split(","))
    print(f"[data] tokenizer has {len(ids)} tokens, max_len={max_len}", flush=True)
    cards = Cards(args.cards, device="cpu")
    print(f"[cards] D={cards.D} L={cards.L} dtype={cards.dtype}", flush=True)

    sels = None
    if args.sel_dir and args.sparsity < 1.0:
        from acn_infer_v2 import load_selectors
        sels = load_selectors(args.sel_dir, cards.device, cards.dtype)

    res = {"config": vars(args), "runs": {}}
    for L in [int(x) for x in args.lengths.split(",")]:
        if L > len(ids):
            print(f"[skip] L={L} > corpus {len(ids)}", flush=True)
            continue
        tids = torch.tensor(ids[:L], dtype=torch.long)
        eval_pos = torch.arange(args.W, L - 1)
        tgt = tids[eval_pos + 1]
        t0 = time.time()
        with torch.no_grad():
            logits = forward(tids, cards, sels, args.sparsity, args.attn_f)
        dt = time.time() - t0
        # logits [T,V], keep only float32 eval slice for scoring
        lg = logits[eval_pos].float()
        nll = F.cross_entropy(lg, tgt).item()
        top1 = (lg.argmax(-1) == tgt).float().mean().item()
        top5 = (lg.topk(5, dim=-1).indices == tgt[:, None]).any(1).float().mean().item()
        st = {"T": L, "positions": len(eval_pos), "nll": nll,
              "ppl": float(torch.exp(torch.tensor(nll))), "acc1": top1, "top5": top5,
              "sec": dt, "tok_per_s": L / dt}
        res["runs"][str(L)] = st
        print(f"[L={L:4d}] PPL={st['ppl']:8.2f} acc@1={top1*100:5.1f}% "
              f"top5={top5*100:5.1f}%  {dt:6.2f}s ({st['tok_per_s']:.1f} tok/s)", flush=True)
        del logits, lg
        gc.collect()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
