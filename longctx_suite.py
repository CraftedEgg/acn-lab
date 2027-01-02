# -*- coding: utf-8 -*-
"""统一 needle 套件：固定种子生成 N 条单针样本，向任意 OpenAI 兼容服务提问并记录。

同一 seed 生成完全相同的 (depth, code, prompt)，供 full+YaRN 与 ACN 用同一组样本对比。
用法：
  py -3.12 longctx_suite.py --base-url http://127.0.0.1:8200/v1 --method full_yarn \
      --tokenizer ... --haystack ... --length 131072 --n 20 --seed 42 --out runs/x.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import httpx
from openai import OpenAI
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--method", default="")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--haystack", required=True)
    ap.add_argument("--length", type=int, default=131072)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    hay_ids = tok.encode(Path(args.haystack).read_text(encoding="utf-8")).ids
    if args.length > len(hay_ids):
        raise SystemExit("length %d > haystack %d" % (args.length, len(hay_ids)))

    rng = random.Random(args.seed)
    client = OpenAI(base_url=args.base_url, api_key="local",
                    http_client=httpx.Client(trust_env=False, timeout=3600))
    rows = []
    for i in range(args.n):
        depth = round(0.05 + 0.9 * (i + rng.random()) / args.n, 3)
        code = str(rng.randint(100000, 999999))
        cut = max(1, int(args.length * depth))
        prompt = (tok.decode(hay_ids[:cut]) + "特殊暗号是%s。" % code
                  + tok.decode(hay_ids[cut:args.length])
                  + "\n\n上文中的特殊暗号是多少？只回答数字。")
        t0 = time.time()
        try:
            r = client.chat.completions.create(
                model="m", messages=[{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens, temperature=0)
            ans = r.choices[0].message.content or ""
            ok = code in ans
            rec = {"i": i, "depth": depth, "code": code, "answer": ans, "ok": bool(ok),
                   "sec": round(time.time() - t0, 1)}
        except Exception as e:
            rec = {"i": i, "depth": depth, "code": code, "answer": "", "ok": False,
                   "error": str(e)[:300], "sec": round(time.time() - t0, 1)}
        rows.append(rec)
        print("[%s] %d/%d d=%s code=%s ok=%s ans=%r %.1fs"
              % (args.method, i + 1, args.n, depth, code, rec["ok"], rec["answer"][:40],
                 rec["sec"]), flush=True)
        json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    acc = sum(r["ok"] for r in rows) / max(1, len(rows))
    print("[%s] DONE acc=%.3f (%d/%d)" % (args.method, acc, sum(r["ok"] for r in rows),
                                          len(rows)), flush=True)


if __name__ == "__main__":
    main()
