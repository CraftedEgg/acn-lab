"""演示：卡片系统在真实文本上到底输出了什么（逐 token 输出表）。

对 ids[start .. start+T-1] 每个位置，预测下一个 token，并同时打印：
  - 真值
  - 教师 Qwen2.5-1.5B 的 top1（参照）
  - 卡片序列记忆（n-gram 4→3→2→1 回退）：命中阶、gap、三档动作、输出
  - 词卡片上下文（bag8）：top1 卡、gap、三档动作、输出
三档动作：SILENT（不吐词）/ SCALAR（只报把握数）/ TOKEN（吐出预测词）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF
from stage1b_next_token import teacher_forward, build_vocab_cards


def show(tok: Tokenizer, tid: int) -> str:
    s = tok.decode([tid])
    s = s.replace("\n", "⏎").replace(" ", "␣")
    return s if len(s) <= 12 else s[:11] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6500)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--teacher-ctx", type=int, default=128)
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--gap-lo", type=float, default=0.017)   # bag8 的 40% 分位
    ap.add_argument("--gap-hi", type=float, default=0.031)   # bag8 的 60% 分位
    ap.add_argument("--out", default="runs/demo_output.json")
    args = ap.parse_args()
    torch.set_num_threads(12)
    torch.manual_seed(0)

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    start, T = args.start, args.T
    m = QwenGGUF(args.model)

    # ---- teacher on [start-teacher_ctx, start+T+1)
    seq = ids[start - args.teacher_ctx: start + T + 1]
    print(f"[demo] tokens[{start}:{start+T}] 预测 tokens[{start+1}:{start+T+1}]", flush=True)
    tfr = teacher_forward(m, seq)
    off = args.teacher_ctx
    teacher_top1 = []
    teacher_gap = []
    for j in range(T):
        p = off + j
        teacher_top1.append(int(tfr["topi"][p, 0]))
        teacher_gap.append(float(tfr["topv"][p, 0] - tfr["topv"][p, 1]))
    del tfr

    # ---- n-gram card sequence memory (train on text outside demo window)
    orders = [4, 3, 2]
    ngram = {n: defaultdict(Counter) for n in orders}
    uni = Counter()
    for seg in (ids[: start - 8], ids[start + T + 2:]):
        uni.update(seg)
        for i in range(len(seg) - 1):
            for n in orders:
                if i + 1 >= n:
                    ctx = tuple(seg[i - n + 1: i + 1])
                    ngram[n][ctx][seg[i + 1]] += 1
    uni_top = uni.most_common(1)[0][0]

    # ---- word-card bag8 predictor (full-vocab bank)
    P = torch.randn(args.dim, m.d) / (m.d ** 0.5)
    cards = build_vocab_cards(m, P)
    window = 8
    win_idx = torch.tensor([[ids[i - window + 1 + k] for k in range(window)] for i in range(start, start + T)],
                           dtype=torch.long)
    q = F.normalize(cards[win_idx].sum(1), dim=-1)
    sc = q @ cards.T
    sc[torch.arange(T)[:, None], win_idx] = -1e9
    v2, i2 = sc.topk(2, dim=1)
    card_top1 = i2[:, 0].tolist()
    card_gap = (v2[:, 0] - v2[:, 1]).tolist()
    card_s1 = v2[:, 0].tolist()

    rows = []
    for j in range(T):
        i = start + j
        target = ids[i + 1]
        # n-gram
        pred, gap, used = None, 0, 1
        for n in orders:
            c = ngram[n].get(tuple(ids[i - n + 1: i + 1]))
            if c:
                ranked = sorted(c.items(), key=lambda kv: (-kv[1], -uni.get(kv[0], 0), kv[0]))
                pred = ranked[0][0]
                gap = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0)
                used = n
                break
        if pred is None:
            pred = uni_top
            gap = 0
        if gap == 0:
            ng_act = "SILENT"
        elif gap == 1:
            ng_act = "SCALAR"
        else:
            ng_act = "TOKEN"

        cg = card_gap[j]
        c_act = "SILENT" if cg < args.gap_lo else ("SCALAR" if cg < args.gap_hi else "TOKEN")

        ctx_text = tok.decode(ids[max(0, i - 5): i + 1]).replace("\n", "⏎")
        rows.append({
            "pos": i, "ctx": ctx_text[-16:],
            "gold": show(tok, target), "gold_id": int(target),
            "teacher_top1": show(tok, teacher_top1[j]), "teacher_gap": teacher_gap[j],
            "teacher_hit": int(teacher_top1[j] == target),
            "ngram_order": used, "ngram_pred": show(tok, pred), "ngram_pred_id": int(pred),
            "ngram_gap": float(gap), "ngram_act": ng_act, "ngram_hit": int(pred == target),
            "card_pred": show(tok, card_top1[j]), "card_pred_id": int(card_top1[j]),
            "card_gap": float(cg), "card_s1": float(card_s1[j]), "card_act": c_act,
            "card_hit": int(card_top1[j] == target),
        })

    # ---- print table
    print()
    print(f"{'#':>2} {'上文尾':<14} {'真值':<8} {'教师':<8} | {'记忆 阶/gap/动作→词':<26} | {'卡袋 gap/动作→词':<22}")
    for j, r in enumerate(rows):
        ng = f"n{r['ngram_order']} g{r['ngram_gap']:.0f} {r['ngram_act']}→{r['ngram_pred']}" if r['ngram_act'] != 'SILENT' else f"n{r['ngram_order']} g0 SILENT"
        cd = f"g{r['card_gap']:.3f} {r['card_act']}→{r['card_pred']}" if r['card_act'] != 'SILENT' else f"g{r['card_gap']:.3f} SILENT"
        print(f"{j:2d} {r['ctx']:<14} {r['gold']:<8} {r['teacher_top1']:<8} | {ng:<26} | {cd:<22}")

    # ---- summary
    def summ(prefix):
        acts = Counter(r[f"{prefix}_act"] for r in rows)
        toks = [r for r in rows if r[f"{prefix}_act"] == "TOKEN"]
        hit = sum(r[f"{prefix}_hit"] for r in rows)
        hit_tok = sum(r[f"{prefix}_hit"] for r in toks)
        said = "".join(r[f"{prefix}_pred"] for r in toks)
        return {
            "acts": dict(acts),
            "top1_hits": hit,
            "token_steps": len(toks),
            "token_hits": hit_tok,
            "said": said,
        }

    res = {
        "config": vars(args),
        "rows": rows,
        "summary": {
            "teacher_hits": sum(r["teacher_hit"] for r in rows),
            "n": T,
            "ngram": summ("ngram"),
            "card": summ("card"),
        },
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    s = res["summary"]
    print("\n=== 汇总 ===")
    print(f"教师 top1 命中: {s['teacher_hits']}/{T}")
    print(f"序列记忆: {s['ngram']}")
    print(f"词卡袋  : {s['card']}")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
