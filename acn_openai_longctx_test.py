# -*- coding: utf-8 -*-
"""用 OpenAI Python 库向 ACN 长上下文服务提问：needle 召回测试。

用法：
  py -3.12 acn_openai_longctx_test.py --base-url http://127.0.0.1:8091/v1 --lengths 32768,65536 --depths 0.1,0.5,0.9
"""
import argparse
import json
import time
from pathlib import Path

import httpx
from openai import OpenAI


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8091/v1")
    ap.add_argument("--model", default="acn-1.5b")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--haystack",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-recon-local\v14\acn-selector\data\corpus_wiki2m.txt")
    ap.add_argument("--lengths", default="8192")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--needle", default="特殊暗号是739104。")
    ap.add_argument("--question", default="上文中的特殊暗号是多少？只回答数字。")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    hay_ids = tok.encode(Path(args.haystack).read_text(encoding="utf-8")).ids
    print(f"[haystack] {len(hay_ids)} tokens", flush=True)

    client = OpenAI(base_url=args.base_url, api_key="local",
                    http_client=httpx.Client(trust_env=False, timeout=3600))
    out = {"base_url": args.base_url, "model": args.model, "results": []}

    for L in [int(x) for x in args.lengths.split(",")]:
        if L > len(hay_ids):
            print(f"[skip] L={L} > haystack {len(hay_ids)}", flush=True)
            continue
        for d in [float(x) for x in args.depths.split(",")]:
            # 在 L token 的干草堆里，按 depth 插入 needle
            cut = max(1, int(L * d))
            hay = tok.decode(hay_ids[:cut]) + args.needle + tok.decode(hay_ids[cut:L])
            content = hay + "\n\n" + args.question
            msgs = [{"role": "user", "content": content}]
            t0 = time.time()
            try:
                r = client.chat.completions.create(model=args.model, messages=msgs,
                                                   max_tokens=args.max_tokens, temperature=0)
                ans = r.choices[0].message.content or ""
                ok = "739104" in ans
                usage = getattr(r, "usage", None)
                pt = getattr(usage, "prompt_tokens", None) if usage else None
                rec = {"L": L, "depth": d, "answer": ans, "ok": ok, "prompt_tokens": pt,
                       "sec": round(time.time() - t0, 1)}
                try:
                    base = args.base_url.rsplit("/v1", 1)[0]
                    h = httpx.get(base + "/health", timeout=5).json()
                    if "recon" in h:
                        rec["recon_health"] = h["recon"]
                except Exception:
                    pass
            except Exception as e:
                rec = {"L": L, "depth": d, "answer": "", "ok": False, "error": str(e)[:300],
                       "sec": round(time.time() - t0, 1)}
            out["results"].append(rec)
            print(f"[L={L} d={d}] ok={rec['ok']} pt={rec.get('prompt_tokens')} sec={rec['sec']} "
                  f"recon={rec.get('recon_health')} ans={rec['answer'][:60]!r}", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
