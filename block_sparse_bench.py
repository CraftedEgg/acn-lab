"""块级 / 组共享稀疏 FFN 可行性实验（对照原版 Qwen 全量 dense FFN）。

思路：逐 token 选不同神经元 → 只能逐 token gather，CPU 上 42× 慢（见 sparse_ffn_bench.py）。
改为：
  - 神经元分块（块大小 B = 64/128/256，N=8960）
  - 每 G 个 token 共用一套「选中的块」（块重要性 = 组内 token 的 |act|*||down|| 重要性之和/均值）
  - 选中块内的神经元组成一个连续子集，整组 token 与它做 GEMM（能利用 BLAS）
测：
  - 捕获的重要性质量占比、输出相对误差（vs 原版 Qwen 的完整 FFN 输出）
  - 真实耗时（vs 原版 dense FFN 时间），f=0.5
"""
from __future__ import annotations

import argparse, json, math, os, time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v3 import Cards
from sparse_ffn_bench import get_ffn_input, timeit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8")
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--blocks", default="64,128,256")
    ap.add_argument("--groups", default="1,2,4,8,16,32,64")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/block_sparse_bench.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tids = torch.tensor(ids[args.start: args.start + args.T], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    X, w = get_ffn_input(cards, tids, args.layer)
    wg, wu, wd = w["wg"], w["wu"], w["wd"]
    N, D = wg.shape
    T = X.shape[0]
    f = args.frac

    # 原版 Qwen dense FFN（100%）：基线与耗时
    def dense_ffn(x):
        a = F.silu(x @ wg.T) * (x @ wu.T)
        return a @ wd.T

    with torch.no_grad():
        Y = dense_ffn(X)
        ta_min, _ = timeit(lambda: dense_ffn(X))
    dn = wd.norm(dim=0)  # per-neuron down 列范数
    with torch.no_grad():
        act = F.silu(X @ wg.T) * (X @ wu.T)
        I = act.abs() * dn[None, :]  # 每 token 每神经元重要性

    # 神经元级 oracle top-f（上限参照，f=0.5）
    kk = int(round(f * N))
    with torch.no_grad():
        thr = torch.topk(I, kk, dim=-1).values[:, -1:]
        m_n = I >= thr
        Y_n = (act * m_n) @ wd.T
        rel_n = ((Y_n - Y).norm(dim=-1) / Y.norm(dim=-1).clamp_min(1e-9)).mean().item()
    print(f"[baseline] 原版 Qwen dense: {ta_min*1000:.1f} ms, rel=0; neuron-oracle top50% rel={rel_n:.3f}", flush=True)

    res = {"config": vars(args), "original_dense_ms": ta_min * 1000, "neuron_oracle_rel": rel_n,
           "grid": {}}
    for B in [int(x) for x in args.blocks.split(",")]:
        nb = N // B
        assert nb * B == N
        kblk = max(1, int(round(f * nb)))
        # per-token block importance [T, nb]
        bi = I.reshape(T, nb, B).sum(-1)

        # --- metrics per group size
        for G in [int(x) for x in args.groups.split(",")]:
            G = min(G, T)
            if T % G:
                continue
            ng = T // G
            # group 层面的块重要性 = 组内 token 的块重要性均值
            bg = bi.reshape(ng, G, nb).mean(1)  # [ng, nb]
            thr = torch.topk(bg, kblk, dim=-1).values[:, -1:]
            sel_blk = bg >= thr  # [ng, nb]
            # expand to per-token neuron mask
            mask = sel_blk[:, None, :].expand(ng, G, nb).reshape(T, nb)
            mask = mask[..., None].expand(T, nb, B).reshape(T, N)
            with torch.no_grad():
                Yb = (act * mask.float()) @ wd.T
                rel = ((Yb - Y).norm(dim=-1) / Y.norm(dim=-1).clamp_min(1e-9))
                mass = (I * mask.float()).sum(dim=-1) / I.sum(dim=-1).clamp_min(1e-12)
            res["grid"][f"B{B}_G{G}"] = {"rel_mean": float(rel.mean()), "rel_p50": float(rel.median()),
                                         "mass_mean": float(mass.mean())}

        # --- timing：组共享块 GEMM（B=当前块大小；取几个 G 做计时）
        for G in sorted({min(g, T) for g in [1, 8, 16, 32, 64] if g <= T}):
            if T % G:
                continue
            ng = T // G
            bg = bi.reshape(ng, G, nb).mean(1)
            thr = torch.topk(bg, kblk, dim=-1).values[:, -1:]
            sel_blk = bg >= thr  # [ng, nb]
            block_idx = torch.nonzero(sel_blk, as_tuple=False)  # [nsel_total, 2] (group, block)
            # 预计算每组选中的神经元下标
            sel_ids = []
            for g in range(ng):
                bl = torch.nonzero(sel_blk[g]).flatten()
                idx = (bl[:, None] * B + torch.arange(B)[None, :]).reshape(-1)  # [kblk*B]
                sel_ids.append(idx)

            def grouped_ffn():
                outs = []
                for g in range(ng):
                    idx = sel_ids[g]
                    xg = X[g * G:(g + 1) * G]
                    wgl, wul = wg[idx], wu[idx]
                    a = F.silu(xg @ wgl.T) * (xg @ wul.T)
                    outs.append(a @ wd[:, idx].T)
                return torch.cat(outs, 0)

            tg_min, tg_avg = timeit(grouped_ffn, repeat=2, warmup=1)
            res["grid"][f"B{B}_G{G}"]["time_ms"] = tg_min * 1000
            res["grid"][f"B{B}_G{G}"]["speed_vs_original"] = tg_min / ta_min
            res["grid"][f"B{B}_G{G}"]["speed_vs_original"] = tg_min / ta_min
            print(f"  [B={B:3d} G={G:2d}] blk_sel={kblk}/{nb}  rel={res['grid'][f'B{B}_G{G}']['rel_mean']:.3f} "
                  f"mass={res['grid'][f'B{B}_G{G}']['mass_mean']:.3f}  time={tg_min*1000:7.1f} ms "
                  f"({tg_min/ta_min:.2f}x vs original)", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
