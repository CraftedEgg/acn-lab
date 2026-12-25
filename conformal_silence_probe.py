"""提案 D：用 split conformal / 保形风险控制给「沉默出口」定阈值（带统计保证）。

数据：官方 Qwen2.5-1.5B-Instruct（cards15b_int8_official）在 data/corpus.txt 两段
T=1024 前缀上的逐位置 (gap = logit_top1 - logit_top2, top1_correct)。
方法（在 calibration 一半上选阈值，test 一半上验证；多次随机对半划分）：
  1) naive   : 校准集上「被输出的 token 里错误率 ≤ α」的最小阈值（手调阈值风格）
  2) cp95    : 阈值使校准集选择性错误率的 95% Clopper-Pearson 上界 ≤ α
  3) rcps    : 保形风险控制（Angelopoulos et al.）：(k+1)/(n+1) ≤ α，控制 P(输出且错) ≤ α
对照：官方全量 top1 准确率、gap 分桶、oracle（test 上同样错误率能达到的最大覆盖率）。
资源：peak RSS（psutil peak_wset）、CPU 时间、墙钟时间（加载 / 前向 / 校准）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(os.sys.stdout, "reconfigure"):
    os.sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward


def cp_upper(k: int, n: int, conf: float = 0.95) -> float:
    """Clopper-Pearson one-sided upper bound on p given k errors of n."""
    if n <= 0:
        return 1.0
    try:
        from torch.distributions import Beta
        a, b = k + 1.0, n - k
        if b <= 0:
            return 1.0
        return float(Beta(torch.tensor(a), torch.tensor(b)).icdf(torch.tensor(conf)))
    except Exception:
        # Wilson-style fallback
        z = 1.6449 if conf <= 0.95 else 2.3263
        ph = k / n
        den = 1 + z * z / n
        centre = ph + z * z / (2 * n)
        rad = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
        return min(1.0, (centre + rad) / den)


def gap_arrays(gaps: torch.Tensor, correct: torch.Tensor, alpha: float, conf: float, n_min: int):
    """对给定 split 计算各方法的阈值（在 calibration 上），返回选出的阈值与校准统计。"""
    order = torch.argsort(gaps, descending=True)
    g = gaps[order]
    c = correct[order]  # 1 correct, 0 wrong
    wrong = (c == 0).float()
    n = g.numel()
    cum_wrong = torch.cumsum(wrong, 0)
    ns = torch.arange(1, n + 1, dtype=torch.float32)
    sel_err = cum_wrong / ns
    # candidate thresholds: 取每个位置覆盖的 gap 值（用 g 本身）；最小阈值即“覆盖前 n_emit 个”
    def take(cond):
        idx = torch.nonzero(cond, as_tuple=False).flatten()
        if idx.numel() == 0:
            return None
        # 取「最后一个」可行位置 = 最低可行阈值 = 最大覆盖率
        i = int(idx[-1].item())  # g 降序，i 越大覆盖率越高
        return float(g[i].item()), int(i + 1), float(cum_wrong[i].item())

    # naive: 选择性错误率 ≤ α（至少 n_min 个输出，避免取 1 个样本）
    cond_naive = (sel_err <= alpha) & (ns >= n_min)
    naive = take(cond_naive)

    # cp95: 上界 ≤ α（至少 n_min）
    cp_ok = torch.zeros(n, dtype=torch.bool)
    # 只在候选点上算 CP（性能：全算 1000 次 Beta icdf 也很快）
    for i in range(n):
        if ns[i] >= n_min:
            cp_ok[i] = cp_upper(int(cum_wrong[i].item()), int(ns[i].item()), conf) <= alpha
    cpv = take(cp_ok)

    # rcps: (k+1)/(n+1) ≤ alpha
    cond_rcps = ((cum_wrong + 1) / (ns + 1) <= alpha)
    rcps = take(cond_rcps)

    return {"naive": naive, "cp95": cpv, "rcps": rcps}


def eval_threshold(t: float | None, gaps: torch.Tensor, correct: torch.Tensor):
    if t is None:
        return {"coverage": 0.0, "sel_err": None, "per_token_err": 0.0}
    mask = gaps >= t
    n = int(mask.sum().item())
    if n == 0:
        return {"coverage": 0.0, "sel_err": None, "per_token_err": 0.0}
    k = int((correct[mask] == 0).sum().item())
    return {"coverage": n / gaps.numel(), "sel_err": k / n, "per_token_err": k / gaps.numel(),
            "n_emit": n, "n_err": k}


def oracle_threshold(gaps: torch.Tensor, correct: torch.Tensor, alpha: float):
    """test 上：选择性错误率 ≤ α 时能达到的最大覆盖率（上界参照）。"""
    order = torch.argsort(gaps, descending=True)
    c = correct[order].float()
    wrong = 1 - c
    cum = torch.cumsum(wrong, 0)
    ns = torch.arange(1, gaps.numel() + 1, dtype=torch.float32)
    ok = (cum / ns) <= alpha
    if not ok.any():
        return 0.0
    return float(ns[ok].max().item() / gaps.numel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--lengths", default="1024,1024")
    ap.add_argument("--starts", default="0,1024")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--conf", type=float, default=0.95)
    ap.add_argument("--n-min", type=int, default=20)
    ap.add_argument("--splits", type=int, default=50)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/conformal_silence_probe.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    p = psutil.Process()
    t_start = time.perf_counter()

    tok = Tokenizer.from_file(args.tokenizer)
    all_text = Path(args.text).read_text(encoding="utf-8")
    ids_all = tok.encode(all_text).ids
    t_load0 = time.perf_counter()
    cards = Cards(args.cards, device="cpu")
    t_load = time.perf_counter() - t_load0

    gaps_list, corr_list, ppls, accs, t_fw = [], [], [], [], []
    for T, st in zip([int(x) for x in args.lengths.split(",")], [int(x) for x in args.starts.split(",")]):
        tids = torch.tensor(ids_all[st: st + T], dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = forward(tids, cards, None, 1.0, 1.0)
        t_fw.append(time.perf_counter() - t0)
        ep = torch.arange(16, T - 1)
        lg = logits[ep].float()
        tgt = tids[ep + 1]
        top2v, top2i = lg.topk(2, dim=-1)
        gap = (top2v[:, 0] - top2v[:, 1])
        corr = (top2i[:, 0] == tgt).float()
        gaps_list.append(gap); corr_list.append(corr)
        ppls.append(float(torch.exp(F.cross_entropy(lg, tgt))))
        accs.append(float(corr.mean()))
        print(f"[slice start={st} T={T}] PPL={ppls[-1]:.4f} acc@1={accs[-1]:.4f} "
              f"gap mean={gap.mean():.3f} med={gap.median():.3f}  fwd={t_fw[-1]:.1f}s", flush=True)
    gaps = torch.cat(gaps_list); corr = torch.cat(corr_list)
    N = gaps.numel()
    # gap 分桶（五分位）
    order = torch.argsort(gaps)
    qs = []
    for i in range(5):
        idx = order[i * N // 5:(i + 1) * N // 5]
        qs.append({"gap_min": float(gaps[idx].min()), "gap_max": float(gaps[idx].max()),
                   "acc": float(corr[idx].mean()), "n": int(idx.numel())})
    print("[gap quintiles] " + " | ".join(f"{q['gap_min']:.3f}..{q['gap_max']:.3f}->{q['acc']*100:.1f}%" for q in qs), flush=True)

    # splits
    g = torch.Generator().manual_seed(0)
    res_splits = {"naive": [], "cp95": [], "rcps": [], "oracle": []}
    t_cal0 = time.perf_counter()
    for s in range(args.splits):
        perm = torch.randperm(N, generator=g)
        half = N // 2
        cal_idx, test_idx = perm[:half], perm[half:]
        thr = gap_arrays(gaps[cal_idx], corr[cal_idx], args.alpha, args.conf, args.n_min)
        for name in ("naive", "cp95", "rcps"):
            t = None if thr[name] is None else thr[name][0]
            te = eval_threshold(t, gaps[test_idx], corr[test_idx])
            ev = eval_threshold(t, gaps[cal_idx], corr[cal_idx])
            res_splits[name].append({"t": t, "cal_cov": ev["coverage"], "cal_sel_err": ev["sel_err"],
                                     "test_cov": te["coverage"], "test_sel_err": te["sel_err"],
                                     "test_per_token_err": te["per_token_err"]})
        res_splits["oracle"].append(oracle_threshold(gaps[test_idx], corr[test_idx], args.alpha))
    t_cal = time.perf_counter() - t_cal0

    def summ(key):
        arr = res_splits[key]
        covs = [a["test_cov"] for a in arr]
        sels = [a["test_sel_err"] for a in arr if a["test_sel_err"] is not None]
        per = [a["test_per_token_err"] for a in arr]
        return {"coverage_mean": sum(covs) / len(covs), "coverage_min": min(covs),
                "sel_err_mean": (sum(sels) / len(sels)) if sels else None,
                "sel_err_max": max(sels) if sels else None,
                "per_token_err_mean": sum(per) / len(per),
                "n_zero_cov": sum(1 for c in covs if c == 0)}

    summary = {k: summ(k) for k in ("naive", "cp95", "rcps")}
    oracle_cov = sum(res_splits["oracle"]) / len(res_splits["oracle"])
    peak = getattr(p.memory_info(), "peak_wset", p.memory_info().rss) / 1e6
    cpu = time.process_time()
    wall = time.perf_counter() - t_start
    print("\n=== summary (alpha=%.2f, N=%d, splits=%d) ===" % (args.alpha, N, args.splits))
    for k in ("naive", "cp95", "rcps"):
        v = summary[k]
        print(f"[{k:5s}] coverage(mean)={v['coverage_mean']*100:.1f}%  test selective_err(mean)="
              f"{(v['sel_err_mean']*100 if v['sel_err_mean'] is not None else float('nan')):.2f}%  "
              f"max={((v['sel_err_max']*100) if v['sel_err_max'] is not None else float('nan')):.2f}%  "
              f"per_token_err={v['per_token_err_mean']*100:.2f}%  zero_cov_splits={v['n_zero_cov']}")
    print(f"[oracle on test] coverage at sel_err<=alpha: {oracle_cov*100:.1f}%")
    print(f"[resource] peak RSS={peak:.0f} MB  cpu_time={cpu:.1f}s  wall={wall:.1f}s  "
          f"(load {t_load:.1f}s, fwd {sum(t_fw):.1f}s, calib {t_cal:.2f}s) threads={args.threads}")
    print("[baseline official Qwen2.5-1.5B-Instruct bf16 (doc) T=1024: PPL 18.7471 acc 44.19% (from OFFICIAL_QWEN_COMPARISON.md)]")

    res = {"config": vars(args), "slices": {"ppl": ppls, "acc": accs, "fwd_s": t_fw},
           "summary": summary, "oracle_test_coverage": oracle_cov, "gap_quintiles": qs,
           "resource": {"peak_rss_mb": peak, "cpu_time_s": cpu, "wall_s": wall,
                        "load_s": t_load, "fwd_s": sum(t_fw), "calib_s": t_cal, "threads": args.threads}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
