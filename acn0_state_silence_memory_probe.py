"""ACN-0 主线原型：把 记忆接口 + 沉默接口 + 状态接口 接在一起（官方 int8 卡片，T=1024）。

接口：
  1) 记忆：acn_memory.memory_attention_forward（recent=32, top_k=64, sink=4, exact_cards=True, max_cards=4096）
  2) 沉默：gap = logit_top1 - logit_top2；保形阈值 t*（校准集 CP95 上界≤α=0.05）
  3) 状态：常驻标量 s_t = α s_{t-1} + (1-α) tanh(z_t)，z_t 为标准化 gap；用 λ_t = t*·(1+β s_t) 调制阈值
输出三档：
  gap >= λ_t        -> TOKEN（吐词）
  λ_t/2 <= gap < λ_t -> SCALAR（只报置信标量）
  gap < λ_t/2       -> SILENT
对照：官方 Qwen bf16 T=1024 PPL 18.7471/acc 44.19%；官方 int8 卡片 full PPL 18.7460/acc 43.99%。
"""
from __future__ import annotations

import argparse, json, os, time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(os.sys.stdout, "reconfigure"):
    os.sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from acn_memory import MemConfig, memory_attention_forward
from conformal_silence_probe import gap_arrays, cp_upper


def ppl_acc(logits, tids, W=16):
    T = tids.shape[0]
    ep = torch.arange(W, T - 1)
    lg = logits[ep].float(); tgt = tids[ep + 1]
    nll = F.cross_entropy(lg, tgt).item()
    acc = (lg.argmax(-1) == tgt).float().mean().item()
    return nll, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/acn0_state_silence_memory.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids[:args.T]
    tids = torch.tensor(ids, dtype=torch.long)
    t0 = time.perf_counter(); cards = Cards(args.cards, device="cpu"); t_load = time.perf_counter() - t0

    # ---- 1) 原版 full（官方 int8 卡片）基线
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(tids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    nll_full, acc_full = ppl_acc(lg_full, tids)
    print(f"[full] PPL={torch.exp(torch.tensor(nll_full)):.4f} acc={acc_full:.4f} fwd={t_full:.1f}s", flush=True)

    # ---- 2) 记忆接口：上下文卡 top-k
    cfg = MemConfig(block=1, recent=32, top_k=64, exact_cards=True, sink=4, max_cards=4096)
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_mem, gap_mem_scalar = memory_attention_forward(tids, cards, mem=cfg, return_gap=True)
    t_mem = time.perf_counter() - t0
    nll_mem, acc_mem = ppl_acc(lg_mem, tids)
    print(f"[memory topk64] PPL={torch.exp(torch.tensor(nll_mem)):.4f} acc={acc_mem:.4f} fwd={t_mem:.1f}s gap_scalar={gap_mem_scalar:.4f}", flush=True)

    # ---- 3) gap / 正确率（同 full 前向的 logits，位置 16..T-2）
    ep = torch.arange(16, args.T - 1)
    lg = lg_full[ep].float(); tgt = tids[ep + 1]
    top2v, top2i = lg.topk(2, dim=-1)
    gap = (top2v[:, 0] - top2v[:, 1])
    corr = (top2i[:, 0] == tgt).float()
    n = gap.numel()

    # 校准/测试对半划分（固定种子的随机划分，与提案 D 同协议）
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    cal, tst = perm[:n // 2], perm[n // 2:]
    thr = gap_arrays(gap[cal], corr[cal], args.alpha, 0.95, 20)
    t_star = None if thr["cp95"] is None else thr["cp95"][0]
    if t_star is None:
        t_star = float(gap.max().item())
    print(f"[silence] cp95 threshold t*={t_star:.3f} (alpha={args.alpha})", flush=True)

    def eval_mask(mask, idx):
        nsel = int(mask.sum().item())
        if nsel == 0:
            return {"coverage": 0.0, "sel_err": None, "per_token_err": 0.0, "n_emit": 0}
        err = int((corr[idx][mask] == 0).sum().item())
        return {"coverage": nsel / len(idx), "sel_err": err / nsel, "per_token_err": err / len(idx), "n_emit": nsel}

    # 静态阈值（无状态调制）
    static_test = eval_mask(gap[tst] >= t_star, tst)
    print(f"[silence static] test coverage={static_test['coverage']*100:.1f}% "
          f"sel_err={None if static_test['sel_err'] is None else static_test['sel_err']*100:.2f}%", flush=True)

    # ---- 4) 状态接口：泄漏积分标量 s_t（只用过去与当前 gap，因果）
    mu = float(gap[cal].mean()); sd = float(gap[cal].std() + 1e-8)
    z = ((gap - mu) / sd).clamp(-3, 3)
    s = torch.empty(n)
    prev = 0.0
    for i in range(n):
        prev = 0.95 * prev + 0.05 * float(torch.tanh(z[i]))
        s[i] = prev
    print(f"[state] s mean={s.mean():.3f} std={s.std():.3f} min={s.min():.3f} max={s.max():.3f} "
          f"autocorr1={float(torch.corrcoef(torch.stack([s[:-1], s[1:]]))[0,1]):.3f}", flush=True)

    betas = [-0.3, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5]
    state_res = {}
    for beta in betas:
        lam = t_star * (1.0 + beta * s)
        mask = gap >= lam
        ev = eval_mask(mask[tst], tst)
        state_res[str(beta)] = ev
        print(f"[state beta={beta:+.1f}] test coverage={ev['coverage']*100:5.1f}% "
              f"sel_err={(ev['sel_err']*100 if ev['sel_err'] is not None else float('nan')):5.2f}% "
              f"per_token_err={ev['per_token_err']*100:.2f}%", flush=True)

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c0
    wall = time.perf_counter() - t_all

    res = {"config": vars(args),
           "full": {"ppl": float(torch.exp(torch.tensor(nll_full))), "acc": acc_full, "fwd_s": t_full},
           "memory_topk64": {"ppl": float(torch.exp(torch.tensor(nll_mem))), "acc": acc_mem, "fwd_s": t_mem,
                             "gap_scalar": gap_mem_scalar, "mem_cfg": cfg.__dict__},
           "silence": {"t_star": t_star, "static_test": static_test},
           "state": {"mean": float(s.mean()), "std": float(s.std()), "beta_results": state_res},
           "resource": {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "load_s": t_load,
                        "threads": args.threads}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[resource] peak RSS={peak:.0f} MB  cpu={cpu:.1f}s  wall={wall:.1f}s  load={t_load:.1f}s")
    print("[baseline] official bf16 T=1024 PPL 18.7471 acc 44.19%")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
