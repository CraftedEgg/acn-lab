""" Long-context quality/compute benchmark for context-card memory attention.

Compares exact full attention vs top-k exact-card retrieval at increasing T and
with a hard card budget (max_cards), measuring PPL, time, tokens/s, and attention
score-space size per token.
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from acn_memory import MemConfig, memory_attention_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default=r"C:\Users\Student\Desktop\acn-selector\cards15b_int8")
    ap.add_argument("--tokenizer", default=r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt")
    ap.add_argument("--lengths", default="512,1024,2048")
    ap.add_argument("--configs", default="R32_K64_M1024,R32_K128_M1024,R64_K64_M512")
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=r"C:\Users\Student\Desktop\acn-selector\runs\bench_longctx_memory.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    print(f"[data] {len(ids)} tokens", flush=True)
    cards = Cards(args.cards, device="cpu")
    cfgs = [c for c in args.configs.split(",") if c]
    res = {"config": vars(args), "full": {}, "memory": {}}

    for L in [int(x) for x in args.lengths.split(",")]:
        if L > len(ids):
            print(f"[skip] L={L} > corpus {len(ids)}", flush=True)
            continue
        tids = torch.tensor(ids[:L], dtype=torch.long)
        ep = torch.arange(args.W, L - 1)
        tgt = tids[ep + 1]
        def score(lg):
            nll = F.cross_entropy(lg[ep].float(), tgt).item()
            return {"ppl": math.exp(nll), "nll": nll,
                    "acc1": (lg[ep].float().argmax(-1) == tgt).float().mean().item()}

        t0 = time.time()
        with torch.no_grad():
            lg = forward(tids, cards, None, 1.0, 1.0)
        dt = time.time() - t0
        st = score(lg); st.update(sec=dt, tok_s=L / dt)
        res["full"][str(L)] = st
        print(f"[full        L={L:4d}] PPL={st['ppl']:8.2f} acc={st['acc1']*100:5.1f}% {dt:6.2f}s ({st['tok_s']:.1f} tok/s)", flush=True)
        del lg

        for cname in cfgs:
            p = dict(x.split("=") for x in cname.split("_") if "=" in x)
            cfg = MemConfig(block=1, recent=int(p.get("R", 32)), top_k=int(p.get("K", 64)),
                            max_cards=int(p.get("M", 1024)), exact_cards=True, sink=4,
                            value_mode="last", score_mode="dot")
            t0 = time.time()
            with torch.no_grad():
                lg, gap = memory_attention_forward(tids, cards, mem=cfg, return_gap=True)
            dt = time.time() - t0
            st = score(lg); st.update(sec=dt, tok_s=L / dt, gap=gap,
                                      effective_ctx=cfg.recent + cfg.top_k + cfg.sink)
            res["memory"].setdefault(cname, {})[str(L)] = st
            print(f"[{cname:12s} L={L:4d}] PPL={st['ppl']:8.2f} acc={st['acc1']*100:5.1f}% "
                  f"gap={gap:.2f} eff={st['effective_ctx']} {dt:6.2f}s ({st['tok_s']:.1f} tok/s)", flush=True)
            del lg

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
