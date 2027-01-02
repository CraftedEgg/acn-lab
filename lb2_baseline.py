# -*- coding: utf-8 -*-
"""LongBench v2 单文档 QA —— 官方 Qwen2.5-1.5B-Instruct 全注意力基线（transformers）。

按官方 pred.py 的超窗约定：token 数超过窗口时取 head 一半 + tail 一半。
窗口 32768（模型官方 max_position_embeddings）。
只算最后一个位置的 logits（避免 [1,T,V] 的 10GB logits 张量）。
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lb2_common import build_prompt, letter_logprobs, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()

    items = json.load(open(args.data, encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.model)
    dt = torch.float16 if args.dtype == "float16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dt,
                                                 device_map=args.device)
    model.eval()
    print("[baseline] loaded, items=%d" % len(items), flush=True)

    rows = []
    for i, it in enumerate(items):
        prompt = build_prompt(it)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False).input_ids
        n0 = len(ids)
        if n0 > args.max_len:
            h = args.max_len // 2
            ids = ids[:h] + ids[-(args.max_len - h):]
        t0 = time.time()
        with torch.no_grad():
            ids_t = torch.tensor([ids], device=args.device)
            past = None
            logits = None
            for st in range(0, len(ids), args.chunk):
                part = ids_t[:, st:st + args.chunk]
                out = model(input_ids=part, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[0, -1].float().cpu()
            del past
        probs = letter_logprobs(logits)
        pred, ok, margin = summarize(probs, it["answer"])
        row = {"id": it["_id"], "gold": it["answer"], "pred": pred, "ok": bool(ok),
               "margin": round(margin, 3), "probs": {k: round(v, 3) for k, v in probs.items()},
               "prompt_tokens": n0, "used_tokens": len(ids),
               "sec": round(time.time() - t0, 1)}
        rows.append(row)
        print("[baseline] %d/%d %s gold=%s pred=%s ok=%s margin=%.2f tok=%d->%d %.1fs"
              % (i + 1, len(items), it["_id"], it["answer"], pred, ok, margin, n0, len(ids),
                 row["sec"]), flush=True)
        json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    acc = sum(r["ok"] for r in rows) / max(1, len(rows))
    mm = sum(r["margin"] for r in rows) / max(1, len(rows))
    print("[baseline] DONE acc=%.3f (%d/%d) mean_margin=%.3f"
          % (acc, sum(r["ok"] for r in rows), len(rows), mm), flush=True)


if __name__ == "__main__":
    main()
