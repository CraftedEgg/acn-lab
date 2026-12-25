"""B1 部分层压缩扫描：哪些层能换可学习 summary 卡、误差如何随层数叠加。

流程：
  1) 在训练切片（tokens[1024:1536], T=512）上捕获 28 层 q/k/v 与全量 attention 输出，
     每层独立训练 SummaryEncoder（c=2, G=16, 当前块 16 token 精确），并保存 encoder 参数；
  2) 在评估切片（tokens[0:1024], T=1024）上，用同一批 encoder 只替换指定层集合：
       - single: 每个单层 l（共 28 次）→ 逐层敏感度
       - prefix: 前 k 层替换
       - suffix: 第 k 层及以后替换
       - strided: 偶数层 / 每 4 层 / 偏移每 4 层 / 每 8 层
     其余层保持精确 attention；
  3) 记录每次 PPL / acc / 前向耗时，以及整轮峰值 RSS / CPU / 墙钟。
对照：官方 Qwen bf16 T=1024 PPL 18.7471 acc 44.19%（doc）；本机官方 int8 卡片 full 18.7460 / 43.99%。
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_all_layers_probe import capture_layer_data, train_encoders, ppl_acc
from summary_card_l13_probe import compressed_attn, lin


@torch.no_grad()
def forward_subset(cards: Cards, tids: torch.Tensor, encs, G: int, subset):
    """28 层前向；subset 内的层用 encoder 压缩 attention，其余精确 attention。"""
    T = tids.shape[0]
    D = cards.D
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    subset = set(subset)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if l in subset:
            o = compressed_attn(q[0], k[0], v[0], cards.nkv, cards.nh, G, enc=encs[l])
            o = o.transpose(0, 1).reshape(T, D)
        else:
            if cards.nkv != cards.nh:
                rep = cards.nh // cards.nkv
                k = k.repeat_interleave(rep, 1)
                v = v.repeat_interleave(rep, 1)
            s = (q @ k.transpose(-1, -2)) * scale
            s = s.masked_fill(causal[None, None], float("-inf"))
            o = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(T, D)
        H = H + (o @ w["wo"].T).view(1, T, D)
        X = cards.rms(H, w["n2"]).reshape(T, D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, D)
        cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, D)
    return h @ cards.head.T


def build_subsets(L: int):
    scans = [("single", l, [l]) for l in range(L)]
    for k in (3, 7, 11, 15, 19, 23, 27):
        scans.append(("prefix", k + 1, list(range(k + 1))))
    for k in (2, 6, 10, 14, 18, 22, 26, 27):
        scans.append(("suffix", L - k, list(range(k, L))))
    scans.append(("strided", "even", list(range(0, L, 2))))
    scans.append(("strided", "k4_0", list(range(0, L, 4))))
    scans.append(("strided", "k4_3", list(range(3, L, 4))))
    scans.append(("strided", "k8_0", list(range(0, L, 8))))
    seen, uniq = set(), []
    for kind, tag, sub in scans:
        key = tuple(sub)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((kind, tag, sub))
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--train-start", type=int, default=1024)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--c", type=int, default=2)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/summary_card_partial_scan.json")
    ap.add_argument("--enc-out", default="runs/summary_card_partial_encs_c2.pt")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter()
    c_t0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tr_ids = torch.tensor(ids[args.train_start: args.train_start + args.T_train], dtype=torch.long)
    te_ids = torch.tensor(ids[:args.T_test], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    print(f"[setup] train T={args.T_train} @ {args.train_start}; test T={args.T_test} @ 0; G={args.G} c={args.c}", flush=True)

    t0 = time.perf_counter()
    data = capture_layer_data(cards, tr_ids, args.G)
    print(f"[capture] layer data ready {time.perf_counter()-t0:.1f}s", flush=True)

    t0 = time.perf_counter()
    encs, per_layer_mse, train_s = train_encoders(cards, data, args.c, args.G, args.steps, args.lr)
    del data
    print(f"[train] c={args.c} mean_mse={sum(per_layer_mse)/len(per_layer_mse):.4f} time={train_s:.1f}s", flush=True)
    Path(args.enc_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"c": args.c, "G": args.G, "Q": [e.Q.detach().clone() for e in encs]}, args.enc_out)

    res = {"config": vars(args), "train": {"per_layer_mse": per_layer_mse, "mean_mse": sum(per_layer_mse)/len(per_layer_mse), "train_s": train_s}, "test": {}}

    # baseline full + empty-subset sanity check
    t0 = time.perf_counter()
    lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    ppl_f, acc_f, ep = ppl_acc(lg_full, te_ids)
    res["test"]["full"] = {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}
    print(f"[test full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    t0 = time.perf_counter()
    lg0 = forward_subset(cards, te_ids, encs, args.G, [])
    d0 = float((lg0 - lg_full).abs().max())
    ppl0, acc0, _ = ppl_acc(lg0, te_ids)
    res["test"]["empty_subset_check"] = {"max_abs_logit_diff": d0, "ppl": ppl0, "acc": acc0, "fwd_s": time.perf_counter() - t0}
    print(f"[check empty subset] max|dlogit|={d0:.3e} PPL={ppl0:.4f} acc={acc0:.4f}", flush=True)

    scans = []
    for kind, tag, sub in build_subsets(cards.L):
        t0 = time.perf_counter()
        lg = forward_subset(cards, te_ids, encs, args.G, sub)
        dt = time.perf_counter() - t0
        ppl, acc, _ = ppl_acc(lg, te_ids)
        item = {"kind": kind, "tag": tag, "n_layers": len(sub), "subset": sub,
                "ppl": ppl, "acc": acc, "delta_ppl_pct": (ppl / ppl_f - 1.0) * 100.0, "fwd_s": dt}
        scans.append(item)
        print(f"[scan {kind}:{tag}] n={len(sub):2d} PPL={ppl:9.4f} (+{item['delta_ppl_pct']:7.2f}%) acc={acc:.4f} fwd={dt:.1f}s", flush=True)
    res["test"]["scans"] = scans

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c_t0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads}
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    print("[baseline] official Qwen bf16 T=1024 PPL 18.7471 acc 44.19% (doc); 本机官方 int8 cards full 18.7460 / 43.99%", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
