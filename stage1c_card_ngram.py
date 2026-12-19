"""阶段 1c：卡片序列记忆（n-gram + 回退）预测 next-token，与教师/1b 同评估位置对比。

模型（无训练、纯计数）：
  记忆 = 训练段（去掉评估片段后的全部 RECORD 文本）里的 4/3/2-gram 转移计数；
  预测 = 取最长可匹配 n-gram 的 next-token 众数，按 4→3→2→1（unigram）回退；
  gap  = 众数票数 − 次高票数（0 = 平票，即文档 §18.2 的「串了」信号）。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--T", type=int, default=768)
    ap.add_argument("--orders", default="4,3,2")
    ap.add_argument("--out", default="runs/stage1c_card_ngram.json")
    args = ap.parse_args()

    orders = sorted([int(x) for x in args.orders.split(",")], reverse=True)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    Ls = args.W + args.T
    seg_eval = ids[args.start: args.start + Ls]
    segs_train = [ids[: args.start], ids[args.start + Ls:]]

    ngram = {n: defaultdict(Counter) for n in orders}
    uni = Counter()
    for seg in segs_train:
        uni.update(seg)
        for i in range(len(seg)):
            ctx_seed = tuple(seg[max(0, i - max(orders) + 1): i + 1])
            for n in orders:
                if i + 1 < len(seg) and len(ctx_seed) >= n:
                    ngram[n][ctx_seed[-n:]][seg[i + 1]] += 1
    uni_top = 0
    if uni:
        uni_counts = uni.most_common(2)
        uni_top = uni_counts[0][0]
        uni_gap = uni_counts[0][1] - (uni_counts[1][1] if len(uni_counts) > 1 else 0)

    # sanity: full-order hash
    print(f"[mem] orders={orders} unigram_vocab={len(uni)} "
          f"entries=" + ",".join(f"{n}:{len(ngram[n])}" for n in orders), flush=True)

    samples = []
    for i in range(args.start + args.W, args.start + Ls - 1):
        target = ids[i + 1]
        best_n, best_counts = None, None
        for n in orders:
            ctx = tuple(ids[i - n + 1: i + 1])
            c = ngram[n].get(ctx)
            if c:
                best_n, best_counts = n, c
                break
        if best_counts is None:
            pred, gap = uni_top, 0
            n_used = 1
        else:
            # deterministic tie-break: count desc, unigram freq desc, token id asc
            ranked = sorted(best_counts.items(), key=lambda kv: (-kv[1], -uni.get(kv[0], 0), kv[0]))
            pred = ranked[0][0]
            gap = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0)
            n_used = best_n
        samples.append({"pos": i, "target": target, "pred": pred, "gap": gap, "order": n_used,
                        "correct": int(pred == target)})

    n = len(samples)
    corr = [s["correct"] for s in samples]
    acc = sum(corr) / n
    answered = [s for s in samples if s["gap"] > 0]
    acc_ans = sum(s["correct"] for s in answered) / max(1, len(answered))
    wrong = [s for s in samples if not s["correct"]]
    wrong_gap0 = sum(1 for s in wrong if s["gap"] == 0) / max(1, len(wrong))

    res = {
        "config": vars(args),
        "n": n,
        "acc@1": acc,
        "gap>0_coverage": len(answered) / n,
        "acc@1_when_gap>0": acc_ans,
        "wrong_share_with_gap0": wrong_gap0,
        "order_distribution": {},
        "gap_buckets": [],
    }

    # order breakdown
    for od in [4, 3, 2, 1]:
        rows = [s for s in samples if s["order"] == od]
        if not rows:
            continue
        res["order_distribution"][str(od)] = {
            "share": len(rows) / n,
            "acc@1": sum(s["correct"] for s in rows) / len(rows),
            "gap_mean": sum(s["gap"] for s in rows) / len(rows),
        }

    # gap buckets
    def bucket(g):
        if g == 0:
            return "0"
        if g == 1:
            return "1"
        if g == 2:
            return "2"
        if g <= 5:
            return "3-5"
        if g <= 10:
            return "6-10"
        return "11+"

    from collections import OrderedDict
    bk = OrderedDict((k, [0, 0]) for k in ["0", "1", "2", "3-5", "6-10", "11+"])
    for s in samples:
        b = bk[bucket(s["gap"])]
        b[0] += 1
        b[1] += s["correct"]
    for k, (cnt, hit) in bk.items():
        if cnt:
            res["gap_buckets"].append({"gap": k, "n": cnt, "acc": hit / cnt})

    # selective by gap threshold
    sel = {}
    for gmin in (0, 1, 2, 3, 6):
        rows = [s for s in samples if s["gap"] >= gmin]
        if rows:
            sel[str(gmin)] = {"n": len(rows), "coverage": len(rows) / n,
                              "acc": sum(s["correct"] for s in rows) / len(rows)}
    res["selective_by_gap_threshold"] = sel

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[result] n={n} acc@1={acc*100:.1f}%  gap>0 coverage={len(answered)/n*100:.1f}% acc={acc_ans*100:.1f}%  "
          f"wrong&gap0={wrong_gap0*100:.1f}%", flush=True)
    print("[orders] " + " | ".join(f"n={k}: share={v['share']*100:.1f}% acc={v['acc@1']*100:.1f}% gap={v['gap_mean']:.2f}"
                                    for k, v in res["order_distribution"].items()))
    print("[gap buckets] " + " | ".join(f"gap={b['gap']}: n={b['n']} acc={b['acc']*100:.1f}%" for b in res["gap_buckets"]))
    print("[selective] " + " | ".join(f"gap>={k}: cov={v['coverage']*100:.1f}% acc={v['acc']*100:.1f}%"
                                       for k, v in sel.items()))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
