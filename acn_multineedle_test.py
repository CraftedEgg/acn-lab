# -*- coding: utf-8 -*-
"""多针召回测试：在 L token 干草堆里按 depths 插入多个不同暗号，一次性问全部（或指定几个）。

用法：
  py -3.12 acn_multineedle_test.py --base-url http://127.0.0.1:8093/v1 --lengths 65536 --depths 0.1,0.5,0.9

v61 新增：
  --subsplit   合并提问时同时发 question/subqueries（引擎为每个子问题各跑一遍第一遍检索并集选择）
  --dump PATH  引擎 --reread-dump 写出的 JSON；每次请求后读它，算 needle-in-selection
               （每根针的原文句是否真的进了重建 prompt —— 分离"检索丢针"与"回答崩"）
"""
import argparse
import json
import time
from pathlib import Path

import httpx
from openai import OpenAI


def needle_sentence(label, code):
    return "特殊暗号%s是%s。" % (label, code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8093/v1")
    ap.add_argument("--model", default="acn-1.5b")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--haystack",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-recon-local\v14\acn-selector\data\corpus_wiki2m.txt")
    ap.add_argument("--lengths", default="65536")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--needles", default="甲=739104,乙=582913,丙=146827")
    ap.add_argument("--ask", default="", help="要问的标签（逗号分隔）；空=问全部")
    ap.add_argument("--question", default="")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--subsplit", action="store_true",
                    help="问多针时发子问题拆分检索（引擎需支持 question/subqueries 请求字段）")
    ap.add_argument("--dump", default="", help="引擎 --reread-dump 的 JSON 路径（请求后读，算 needle-in-selection）")
    ap.add_argument("--dry-run", action="store_true", help="只打印构造的 prompt 头尾，不发请求")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    hay_ids = tok.encode(Path(args.haystack).read_text(encoding="utf-8")).ids
    print(f"[haystack] {len(hay_ids)} tokens", flush=True)

    pairs = [x.split("=") for x in args.needles.split(",")]
    labels = [p[0] for p in pairs]
    codes = [p[1] for p in pairs]
    depths = [float(x) for x in args.depths.split(",")]
    assert len(depths) == len(pairs), "depths 与 needles 数量必须一致"

    ask_labels = [x for x in args.ask.split(",") if x] or labels
    ask_codes = [codes[labels.index(l)] for l in ask_labels]
    question = args.question or (
        "上文中的特殊暗号（%s）分别是多少？按 %s 的顺序只回答数字，用逗号分隔。"
        % ("、".join(ask_labels), "、".join(ask_labels)))

    client = OpenAI(base_url=args.base_url, api_key="local",
                    http_client=httpx.Client(trust_env=False, timeout=3600))
    out = {"base_url": args.base_url, "model": args.model, "needles": pairs,
           "depths": depths, "ask": ask_labels, "subsplit": bool(args.subsplit), "results": []}

    def read_dump():
        if not args.dump:
            return None
        try:
            return json.loads(Path(args.dump).read_text(encoding="utf-8"))
        except Exception as e:
            print("[dump] read failed:", e, flush=True)
            return None

    for L in [int(x) for x in args.lengths.split(",")]:
        if L > len(hay_ids):
            print(f"[skip] L={L} > haystack {len(hay_ids)}", flush=True)
            continue
        # 按深度从浅到深切段插入（先算好 cut，避免文本拼接后位置漂移）
        cuts = sorted((max(1, min(L - 1, int(L * d))), i) for i, d in enumerate(depths))
        hay = ""
        prev = 0
        for cut, i in cuts:
            hay += tok.decode(hay_ids[prev:cut])
            hay += needle_sentence(labels[i], codes[i])
            prev = cut
        hay += tok.decode(hay_ids[prev:L])
        content = hay + "\n\n" + question
        if args.dry_run:
            print("[dry] L=%d chars=%d question=%r" % (L, len(content), question), flush=True)
            print("[dry] needles in text:", [(l, c, needle_sentence(l, c) in content)
                                              for l, c in pairs], flush=True)
            print("[dry] tail=%r" % content[-160:], flush=True)
            continue
        extra = {}
        if args.subsplit:
            subs = ["上文中的特殊暗号（%s）是多少？只回答数字。" % l for l in labels]
            extra = {"question": question, "subqueries": subs}
        msgs = [{"role": "user", "content": content}]
        t0 = time.time()
        try:
            r = client.chat.completions.create(model=args.model, messages=msgs,
                                                max_tokens=args.max_tokens, temperature=0,
                                                extra_body=extra)
            ans = r.choices[0].message.content or ""
            found = [c for c in ask_codes if c in ans]
            ok = len(found) == len(ask_codes)
            usage = getattr(r, "usage", None)
            pt = getattr(usage, "prompt_tokens", None) if usage else None
            d = read_dump() or {}
            ptext = d.get("prompt_text", "")
            sel_in = [l for l, c in pairs if needle_sentence(l, c) in ptext]
            code_in = [l for l, c in pairs if c in ptext]
            sel = d.get("sel")
            npass = d.get("n_first_pass")
            rec = {"L": L, "ask": ask_labels, "answer": ans, "ok": ok,
                   "found": found, "need": ask_codes, "prompt_tokens": pt,
                   "sel_blocks": len(sel) if isinstance(sel, list) else None,
                   "n_first_pass": npass,
                   "needles_in_selection": sel_in,
                   "codes_in_selection": code_in,
                   "subsplit": bool(args.subsplit),
                   "sec": round(time.time() - t0, 1)}
        except Exception as e:
            rec = {"L": L, "ask": ask_labels, "answer": "", "ok": False, "error": str(e)[:300],
                   "sec": round(time.time() - t0, 1)}
        out["results"].append(rec)
        print("[L=%s ask=%s] ok=%s found=%s need=%s sel_in=%s codes_in=%s pt=%s "
              f"sec={rec['sec']} ans={rec.get('answer','')[:80]!r}" % (
                  L, ",".join(ask_labels), rec["ok"], rec.get("found"), rec.get("need"),
                  rec.get("needles_in_selection"), rec.get("codes_in_selection"),
                  rec.get("prompt_tokens")), flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
