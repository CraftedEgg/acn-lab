# -*- coding: utf-8 -*-
"""B1 容量–压缩边界扫描：单层 summary 卡数量 c ∈ {2,4,8,16} 对 PPL 的影响。

固定块大小 G=16（c 张 summary 卡/块 ⇒ c=2:8×, 4:4×, 8:2×, 16:1× 的块内 token→卡压缩）。
对 --layers 指定的每层、每个 c：
  1) 在训练切片 tokens[1024:1536]（T=512）上捕获该层 q/k/v 与全量 attention 输出（pre-wo），
     仅训练该层 SummaryEncoder（MSE 蒸馏，--steps 步）；
  2) 在评估切片 tokens[0:1024]（T=1024）上测：
       - 该层 attention 输出(pre-wo→post-wo)的相对误差 / 余弦
       - 只替换该层为压缩 attention 时的整机 PPL / acc（其余 27 层精确）
  3) 记录 PPL 相对 full 的 delta。

对照：官方 bf16 18.7471 / 44.19%（doc）；官方 int8 cards full 18.7460 / 43.99%。
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import SummaryEncoder, compressed_attn, forward_to_layer, layer_qkv, full_attn_out
from summary_card_all_layers_probe import capture_layer_data, ppl_acc
from summary_card_partial_scan import forward_subset


def train_one(q, k, v, target, nkv, c, hd, G, steps, lr, seed):
    torch.manual_seed(seed)
    enc = SummaryEncoder(nkv, c, hd)
    opt = torch.optim.Adam([enc.Q], lr=lr)
    loss = None
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        oc = compressed_attn(q, k, v, nkv, nh=nkv * (q.shape[0] // nkv), G=G, enc=enc)
        loss = F.mse_loss(oc, target)
        loss.backward()
        opt.step()
    return enc, float(loss.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--train-start", type=int, default=1024)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--layers", default="13,18")
    ap.add_argument("--cs", default="2,4,8,16")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/summary_card_capacity_scan.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tr_ids = torch.tensor(ids[args.train_start: args.train_start + args.T_train], dtype=torch.long)
    te_ids = torch.tensor(ids[:args.T_test], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    layers = [int(x) for x in args.layers.split(",")]
    cs = [int(x) for x in args.cs.split(",")]
    G = args.G
    print(f"[setup] layers={layers} cs={cs} G={G} train T={args.T_train}@{args.train_start} test T={args.T_test} steps={args.steps}", flush=True)

    t0 = time.perf_counter()
    data = capture_layer_data(cards, tr_ids, G)
    print(f"[capture] done {time.perf_counter()-t0:.1f}s", flush=True)

    # 全量基线
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    ppl_f, acc_f, _ = ppl_acc(lg_full, te_ids)
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    # 测试切片上每层精确 attention 参考（pre/post-wo）
    test_ref = {}
    for l in layers:
        t0 = time.perf_counter()
        Hte = forward_to_layer(cards, te_ids, l)
        qte, kte, vte, w = layer_qkv(cards, Hte, l)
        Ote = full_attn_out(cards, qte, kte, vte, w)       # post-wo [T,D]
        test_ref[l] = (qte, kte, vte, w, Ote)
        cards.free_layer(l)
        print(f"[test ref] L{l:02d} ready {time.perf_counter()-t0:.1f}s", flush=True)

    res = {"config": vars(args), "test": {"full": {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}}, "results": []}
    for l in layers:
        q, k, v, target = data[l]
        nkv = cards.nkv
        nh = cards.nh
        qte, kte, vte, w, Ote = test_ref[l]
        for c in cs:
            t0 = time.perf_counter()
            enc, train_mse = train_one(q, k, v, target, nkv, c, cards.hd, G, args.steps, args.lr, seed=2000 + 10 * l + c)
            train_s = time.perf_counter() - t0

            with torch.no_grad():
                # attention 输出误差（post-wo）
                oc = compressed_attn(qte, kte, vte, nkv, nh, G, enc=enc)       # pre-wo [nh,T,hd]
                out_c = oc.transpose(0, 1).reshape(args.T_test, cards.D) @ w["wo"].T
                rel = float((out_c - Ote).norm() / Ote.norm())
                cos = float(F.cosine_similarity(out_c, Ote, dim=-1).mean())
                # 单层替换后的整机 PPL
                encs = [None] * cards.L
                encs[l] = enc
                t10 = time.perf_counter()
                lg = forward_subset(cards, te_ids, encs, G, [l])
                fwd_s = time.perf_counter() - t10
            ppl, acc, _ = ppl_acc(lg, te_ids)
            item = {"layer": l, "c": c, "compression": G / c, "train_mse": train_mse, "train_s": train_s,
                    "attn_rel_err": rel, "attn_cos": cos, "ppl": ppl, "acc": acc,
                    "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0, "fwd_s": fwd_s}
            res["results"].append(item)
            print(f"[L{l:02d} c={c:2d} comp={G/c:4.1f}x] mse={train_mse:.4f} rel_err={rel:.4f} cos={cos:.4f} "
                  f"PPL={ppl:.4f} ({item['delta_ppl_pct']:+.2f}%) acc={acc:.4f} train={train_s:.1f}s fwd={fwd_s:.1f}s", flush=True)

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads}
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    print("[baseline] official Qwen bf16 T=1024 PPL 18.7471 acc 44.19% (doc); 官方 int8 cards full 18.7460 / 43.99%", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
