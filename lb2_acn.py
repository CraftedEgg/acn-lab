# -*- coding: utf-8 -*-
"""LongBench v2 单文档 QA —— ACN 检索+重读路径。

配置与 v57（128k 双过）一致：
  第一遍：流式 prefill（yarn_factor 由样本长度决定：≤64k 用 2），拿各层 final_sel；
  并集：层优先级 [0, nL-1, 13, 其余] + 词面 top-60 通道（问题末尾 80 token 稀有词与块重叠）；
  重建：prefix + 选中块 + 原 prompt 末尾 1024 token（含问题与选项），≤30k；
  第二遍：全注意力 prefill（topk=1024）+ 贪心 1 token（decode_topk=1024）。
打分：第一遍重建后的 prefill logits 上取 A/B/C/D 字母 logprob（与官方基线同口径）。
"""
import argparse
import json
import time

import torch
from tokenizers import Tokenizer

from acn_infer_v3 import Cards
from acn_v23_cached_retrieval import Engine
from lb2_common import LETTER_IDS, build_prompt, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cards", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yarn", type=float, default=2.0)
    ap.add_argument("--max-context", type=int, default=200000)
    args = ap.parse_args()

    items = json.load(open(args.data, encoding="utf-8"))
    cards = Cards(args.cards, device="cuda", dtype=torch.float32)
    tok = Tokenizer.from_file(args.tokenizer)
    cfg = dict(chunk=1024, sink=16, cardG=64, topk=128, rank=4, exact=True,
               sel_mode="global", final_union=True, decode_compress="int8",
               pos_scale=1.0, ntk_scale=1.0, final_only_retr=False,
               yarn_factor=args.yarn, debug_block=-1, yarn_mscale=None,
               prefill_rebase=False)
    eng = Engine(cards, tok, cfg, max_context=args.max_context, max_new=1, decode_topk=48,
                 yarn_factor=args.yarn, reread=True, reread_suffix=1024)
    print("[acn] ready yarn=%s items=%d" % (args.yarn, len(items)), flush=True)

    rows = []
    for i, it in enumerate(items):
        prompt = build_prompt(it)
        msgs = [{"role": "user", "content": prompt}]
        t0 = time.time()
        cprobs = None
        info = None
        for kind, payload in eng.generate(msgs, max_tokens=1, temperature=0.0,
                                          choices=LETTER_IDS):
            if kind == "choice_probs":
                cprobs = payload
            elif kind == "finish":
                info = payload
        if cprobs is None:
            print("[acn] %d no choice_probs!" % i, flush=True)
            continue
        pred, ok, margin = summarize(cprobs, it["answer"])
        row = {"id": it["_id"], "gold": it["answer"], "pred": pred, "ok": bool(ok),
               "margin": round(margin, 3),
               "probs": {k: round(v, 3) for k, v in cprobs.items()},
               "prompt_tokens": info["prompt_tokens"] if info else None,
               "sec": round(time.time() - t0, 1),
               "prefill_s": info.get("prefill_s") if info else None}
        rows.append(row)
        print("[acn] %d/%d %s gold=%s pred=%s ok=%s margin=%.2f new_prompt=%s %.1fs"
              % (i + 1, len(items), it["_id"], it["answer"], pred, ok, margin,
                 row["prompt_tokens"], row["sec"]), flush=True)
        json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    acc = sum(r["ok"] for r in rows) / max(1, len(rows))
    mm = sum(r["margin"] for r in rows) / max(1, len(rows))
    print("[acn] DONE acc=%.3f (%d/%d) mean_margin=%.3f"
          % (acc, sum(r["ok"] for r in rows), len(rows), mm), flush=True)


if __name__ == "__main__":
    main()
