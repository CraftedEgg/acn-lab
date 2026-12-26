# -*- coding: utf-8 -*-
"""ACN-0 长上下文 + 固定记忆预算探针（T=2048，官方 int8 卡片）。

对比（同一 T、同一评估口径）：
  - full            : 全量 attention，KV/算力随 T 线性/二次增长
  - window_M<M>     : 固定记忆预算 M（sink+最近 M 张精确卡+recent 窗口），**不筛**（全部 attend）
  - acn_topk<K>_M<M>: 同预算 M，但每 query 只取 top-K 张精确卡 + recent 窗口（卡片检索）
  - acn_topk<K>_M4096: 不设预算（所有历史卡可被检索），看检索本身的上限

记忆预算含义（MemConfig, exact_cards=True, budget_window=True）：
  每层对位置 qpos 的 query，可见旧卡 = [qpos-M, split) 的精确卡 + sink 卡；recent 窗口始终精确。

指标：PPL / acc@1（位置 16..T-2，目标 i+1）、前向时间、峰值 RSS、CPU、墙钟。
对照：官方 bf16 T=1024 PPL 18.7471/44.19%；int8 full T=1024 18.7460/43.99%。
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from acn_memory import MemConfig, memory_attention_forward


def ppl_acc(logits, tids, W=16):
    T = tids.shape[0]
    ep = torch.arange(W, T - 1)
    lg = logits[ep].float(); tgt = tids[ep + 1]
    nll = F.cross_entropy(lg, tgt).item()
    acc = (lg.argmax(-1) == tgt).float().mean().item()
    return float(nll), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--recent", type=int, default=32)
    ap.add_argument("--sink", type=int, default=4)
    ap.add_argument("--M", default="256,1024")
    ap.add_argument("--topks", default="64,128")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids[:args.T]
    tids = torch.tensor(ids, dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    Ms = [int(x) for x in args.M.split(",") if x.strip()]
    topks = [int(x) for x in args.topks.split(",") if x.strip()]
    out = args.out or f"runs/acn_longctx_budget_T{args.T}.json"
    res = {"config": vars(args), "test": {}}
    print(f"[setup] T={args.T} recent={args.recent} sink={args.sink} Ms={Ms} topks={topks}", flush=True)

    def run(name, cfg):
        t0 = time.perf_counter()
        if cfg is None:
            with torch.no_grad():
                lg = forward(tids, cards, None, 1.0, 1.0)
        else:
            with torch.no_grad():
                lg = memory_attention_forward(tids, cards, mem=cfg)
        dt = time.perf_counter() - t0
        nll, acc = ppl_acc(lg, tids)
        ppl = float(torch.exp(torch.tensor(nll)))
        item = {"ppl": ppl, "acc": acc, "fwd_s": dt}
        if cfg is not None:
            item["mem_cfg"] = dict(vars(cfg))
            # 每 query 可见卡数上限 & 选中卡数上限（预算含义）
            item["visible_cards_max"] = cfg.max_cards + cfg.sink
            item["selected_cards_max"] = cfg.top_k + cfg.recent + cfg.sink
        res["test"][name] = item
        print(f"[{name:22s}] PPL={ppl:8.4f} acc={acc:.4f} fwd={dt:6.1f}s", flush=True)

    run("full", None)

    # 不设预算（所有历史精确卡可检索）——检索本身的上限
    run(f"acn_topk{topks[0]}_Mfull", MemConfig(block=1, recent=args.recent, top_k=topks[0],
                                              exact_cards=True, sink=args.sink, max_cards=10**9,
                                              budget_window=True))

    for M in Ms:
        run(f"window_M{M}", MemConfig(block=1, recent=args.recent, top_k=10**9,
                                      exact_cards=True, sink=args.sink, max_cards=M,
                                      budget_window=True))
        for k in topks:
            run(f"acn_topk{k}_M{M}", MemConfig(block=1, recent=args.recent, top_k=k,
                                               exact_cards=True, sink=args.sink, max_cards=M,
                                               budget_window=True))

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads}
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    print("[baseline] official bf16 T=1024 18.7471/44.19%; int8 full T=1024 18.7460/43.99%", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
