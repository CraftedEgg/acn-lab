"""微基准：真正只算选中神经元的 FFN（gather）vs 原版 Qwen 全量 dense FFN vs 当前「算完再 mask」。

在 L13、T=64 个真实 token 的 FFN 输入上测：
  A. 原版 Qwen dense FFN（100% 神经元，无选择器）
  B. 当前转换实现：dense 全算 + 选择器 mask（acn_infer_v3 的做法）
  C. 真稀疏：逐 token 只 gather 选择器选中的神经元权重来算（f=0.5）
同时记录 selector+topk 开销、选中集合的并集覆盖率（batch 内能否共享）。
"""
from __future__ import annotations

import argparse, json, math, os, time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v3 import Cards, load_selectors, mask_attn_top_frac_seq


def get_ffn_input(cards: Cards, ids: torch.Tensor, layer: int):
    """跑 0..layer-1 完整层 + layer 的 attention 子层，返回 X=rms(H, n2) [T, D]。"""
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    with torch.no_grad():
        for l in range(layer):
            w = cards.layer(l)
            x = cards.rms(H, w["n1"])
            q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
            k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            q, k = cards.rope(q, pos), cards.rope(k, pos)
            k2, v2 = k, v
            if cards.nkv != cards.nh:
                rep = cards.nh // cards.nkv
                k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
            s = (q @ k2.transpose(-1, -2)) * scale
            s = s.masked_fill(causal[None, None], float("-inf"))
            o = (torch.softmax(s, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
            H = H + o @ w["wo"].T
            X = cards.rms(H, w["n2"]).reshape(T, cards.D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            H = H + (act @ w["wd"].T).view(1, T, cards.D)
        w = cards.layer(layer)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
        s = (q @ k2.transpose(-1, -2)) * scale
        s = s.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(s, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
    return X, w


def timeit(fn, repeat=3, warmup=1):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return min(ts), sum(ts) / len(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8")
    ap.add_argument("--sel-dir", default="runs/sel_chat_0.5")
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/sparse_ffn_bench.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tids = torch.tensor(ids[args.start: args.start + args.T], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    sels = load_selectors(args.sel_dir, "cpu", cards.dtype)
    X, w = get_ffn_input(cards, tids, args.layer)
    wg, wu, wd = w["wg"], w["wu"], w["wd"]  # [N,D], [N,D], [D,N]
    N, D = wg.shape
    kk = max(1, int(round(args.frac * N)))
    T = X.shape[0]
    print(f"[cfg] layer={args.layer} T={T} N={N} D={D} frac={args.frac} kk={kk} threads={args.threads}", flush=True)

    sel = sels[args.layer]
    with torch.no_grad():
        S = sel(X)  # [T,N]
        v, idx = S.topk(kk, dim=-1)

    # ---------- A: 原版 Qwen dense FFN（100%，无选择器）
    def dense_full():
        act = F.silu(X @ wg.T) * (X @ wu.T)
        return act @ wd.T
    ta_min, ta_avg = timeit(dense_full)
    print(f"[A] 原版 Qwen dense 100%      : {ta_min*1000:8.1f} ms (min)  {ta_avg*1000:8.1f} ms (avg)", flush=True)

    # ---------- B: 当前转换实现（dense + selector mask）
    def dense_masked():
        act = F.silu(X @ wg.T) * (X @ wu.T)
        s = sel(X)
        th = torch.topk(s, kk, dim=-1).values[:, -1:]
        act = act * (s >= th)
        return act @ wd.T
    tb_min, tb_avg = timeit(dense_masked)
    print(f"[B] 转换版 dense+selector mask: {tb_min*1000:8.1f} ms (min)  {tb_avg*1000:8.1f} ms (avg)", flush=True)

    # ---------- C: 真稀疏 gather（逐 token 只算选中的神经元）
    wd_t = wd  # [D, N]
    def sparse_gather():
        outs = []
        Xl = X
        for t in range(T):
            ids_t = idx[t]
            xg = wg[ids_t]   # [kk, D]
            xu = wu[ids_t]
            a = F.silu(Xl[t] @ xg.T) * (Xl[t] @ xu.T)   # [kk]
            outs.append(a @ wd_t[:, ids_t].T)           # [D]
        return torch.stack(outs)
    tc_min, tc_avg = timeit(sparse_gather, repeat=2, warmup=1)
    print(f"[C] 真稀疏 gather f={args.frac}      : {tc_min*1000:8.1f} ms (min)  {tc_avg*1000:8.1f} ms (avg)", flush=True)

    # 输出校验：C vs B 的数值一致性
    with torch.no_grad():
        yb = dense_masked(); yc = sparse_gather()
    rel = float((yb - yc).norm() / yb.norm().clamp_min(1e-9))

    # selector 单独开销
    def sel_only():
        s = sel(X); torch.topk(s, kk, dim=-1)
    ts_min, ts_avg = timeit(sel_only)
    print(f"[sel] selector+topk 单独耗时  : {ts_min*1000:8.1f} ms (min)  {ts_avg*1000:8.1f} ms (avg)", flush=True)

    # 并集覆盖率：T 个 token 的 top-k 集合的并集占 N 的比例
    union_fracs = {}
    for B in (1, 2, 4, 8, 16, 32, 64):
        B = min(B, T)
        u = torch.zeros(N, dtype=torch.bool)
        for t in range(B):
            u[idx[t]] = True
        union_fracs[str(B)] = float(u.float().mean())
    print("[union] top-k 并集覆盖率:", {k: round(v, 3) for k, v in union_fracs.items()}, flush=True)

    flops_full = T * N * D * 2 * 3
    flops_sparse = T * kk * D * 2 * 3
    flops_sel = T * (D * 256 + 256 * N) * 2
    res = {
        "config": vars(args),
        "times_ms": {"dense_full_min": ta_min * 1000, "dense_full_avg": ta_avg * 1000,
                     "dense_masked_min": tb_min * 1000, "dense_masked_avg": tb_avg * 1000,
                     "sparse_gather_min": tc_min * 1000, "sparse_gather_avg": tc_avg * 1000,
                     "selector_min": ts_min * 1000, "selector_avg": ts_avg * 1000},
        "speed_vs_original": {"dense_masked_over_dense_full": tb_min / ta_min,
                              "sparse_gather_over_dense_full": tc_min / ta_min},
        "flops": {"dense_full": flops_full, "sparse_compute": flops_sparse, "selector": flops_sel,
                  "theory_saving_with_selector": flops_full / (flops_sparse + flops_sel)},
        "gather_vs_mask_rel_err": rel,
        "union_coverage": union_fracs,
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gather vs mask rel_err={rel:.2e}; theory FLOP saving with selector={res['flops']['theory_saving_with_selector']:.2f}x")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
