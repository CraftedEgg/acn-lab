# -*- coding: utf-8 -*-
"""B1 多切片训练探针：用多个 512-token 切片（而非单个切片）训练单层 SummaryEncoder，看 test rel_err / PPL 是否改善。

之前 capacity scan 里 train 只用 tokens[1024:1536]（512 token），c=16 时 train MSE 0.0005 而 test rel err 仍 0.216 ⇒ 过拟合。
本脚本在 tokens[1024:...] 取多个不重叠 512-token 切片，每步随机抽一个切片算 MSE，其余设置同 capacity scan。
"""
from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import SummaryEncoder, compressed_attn, forward_to_layer, layer_qkv, full_attn_out
from summary_card_all_layers_probe import capture_layer_data
from summary_card_partial_scan import forward_subset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--cs", default="4,16")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--T-slice", type=int, default=512)
    ap.add_argument("--offsets", default="1024,2048,3072,4096,5120,6144,7168,8192")
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/summary_card_more_data.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    L = args.layer
    G = args.G
    cards = Cards(args.cards, device="cpu")
    te_ids = torch.tensor(ids[:args.T_test], dtype=torch.long)
    offsets = [int(x) for x in args.offsets.split(",") if x.strip()]
    cs = [int(x) for x in args.cs.split(",")]
    print(f"[setup] L{L} cs={cs} steps={args.steps} slices={len(offsets)}x{args.T_slice} lr={args.lr}", flush=True)

    t0 = time.perf_counter()
    slices = []
    for off in offsets:
        if off + args.T_slice > len(ids):
            continue
        tr = torch.tensor(ids[off: off + args.T_slice], dtype=torch.long)
        d = capture_layer_data(cards, tr, G)
        slices.append(d[L])
        del d
    print(f"[capture] {len(slices)} slices at layer {L} done {time.perf_counter()-t0:.1f}s", flush=True)

    # 全量基线 + 测试层参考
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    from summary_card_all_layers_probe import ppl_acc
    ppl_f, acc_f, _ = ppl_acc(lg_full, te_ids)
    t_full = time.perf_counter() - t0
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    Hte = forward_to_layer(cards, te_ids, L)
    qte, kte, vte, w = layer_qkv(cards, Hte, L)
    Ote = full_attn_out(cards, qte, kte, vte, w)
    cards.free_layer(L)
    res = {"config": vars(args), "test": {"full": {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}}, "results": []}

    for c in cs:
        random.seed(args.seed + c)
        torch.manual_seed(3000 + c)
        enc = SummaryEncoder(cards.nkv, c, cards.hd)
        opt = torch.optim.Adam([enc.Q], lr=args.lr)
        t1 = time.perf_counter()
        losses = []
        for step in range(args.steps):
            q, k, v, target = slices[random.randrange(len(slices))]
            opt.zero_grad(set_to_none=True)
            oc = compressed_attn(q, k, v, cards.nkv, cards.nh, G, enc=enc)
            loss = F.mse_loss(oc, target)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == args.steps - 1:
                losses.append(float(loss.item()))
        train_s = time.perf_counter() - t1
        with torch.no_grad():
            oc = compressed_attn(qte, kte, vte, cards.nkv, cards.nh, G, enc=enc)
            out_c = oc.transpose(0, 1).reshape(args.T_test, cards.D) @ w["wo"].T
            rel = float((out_c - Ote).norm() / Ote.norm())
            cos = float(F.cosine_similarity(out_c, Ote, dim=-1).mean())
        encs = [None] * cards.L
        encs[L] = enc
        t0 = time.perf_counter()
        lg = forward_subset(cards, te_ids, encs, G, [L])
        fwd_s = time.perf_counter() - t0
        ppl, acc, _ = ppl_acc(lg, te_ids)
        item = {"layer": L, "c": c, "compression": G / c, "train_loss_last": losses[-1], "train_s": train_s,
                "attn_rel_err": rel, "attn_cos": cos, "ppl": ppl, "acc": acc,
                "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0, "fwd_s": fwd_s}
        res["results"].append(item)
        print(f"[L{L:02d} c={c:2d} comp={G/c:4.1f}x] loss_last={losses[-1]:.4f} rel_err={rel:.4f} cos={cos:.4f} "
              f"PPL={ppl:.4f} ({item['delta_ppl_pct']:+.2f}%) acc={acc:.4f} train={train_s:.1f}s fwd={fwd_s:.1f}s", flush=True)

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads}
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    print("[baseline] official bf16 18.7471/44.19% (doc); int8 cards full 18.7460/43.99%", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
