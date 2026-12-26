# -*- coding: utf-8 -*-
"""窗口/摘要混合扫描（T=1024 官方评估切片，官方 int8 卡片）。

问题：全层 summary 卡（每 16 token 块 -> 2 卡，当前块 16 token 精确）的复合误差太大（PPL 320.7）。
假设：近期 token 的注意力权重最大，被摘要掉才导致误差；若把“最近 W 个 token”保持精确，
      只对更早的块用 summary 卡，误差是否大幅下降？

测三组（全部 28 层前向，对比官方 int8 full 18.7460）：
  1) window-only：所有层只用最近 W 个 token 做精确 attention（更早的直接丢弃，无卡）；
       W = 32,64,128,256,512 → 看长程上下文到底值多少 PPL。
  2) hybrid：所有层 = 最近 W 个 token 精确 + 更早的每个 16-token 块 2 张 summary 卡（用已训练好的 encoder）；
       W = 16(现有基线), 32, 64, 128。
  3) hybrid single：只替换最宽容的单层 L18（用它的 encoder），W = 16, 32, 64。
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import SummaryEncoder, lin
from summary_card_all_layers_probe import ppl_acc


@torch.no_grad()
def attn_window(q, k, v, nkv, nh, G, Wb, enc=None, use_cards=False):
    """q [nh,T,hd], k/v [nkv,T,hd]; 最近 Wb 个块精确，更早的块用 enc 的 c 张卡 (若 use_cards)。返回 [nh,T,hd]。"""
    T, hd = q.shape[1], q.shape[2]
    nb = T // G
    rep = nh // nkv
    outs = torch.empty(nh, T, hd, dtype=q.dtype, device=q.device)
    ks_list, vs_list = [], []
    if use_cards:
        for b in range(nb):
            kb = k[:, b * G:(b + 1) * G, :]
            vb = v[:, b * G:(b + 1) * G, :]
            ks, vs = enc(kb, vb)
            ks_list.append(ks)
            vs_list.append(vs)
    for b in range(nb):
        qb = q[:, b * G:(b + 1) * G, :]
        s0 = max(0, b - Wb + 1)          # 之前 s0 个块被卡片/丢弃覆盖
        L0 = s0 * G
        kex = k[:, L0:(b + 1) * G, :]    # [nkv, L, hd]
        vex = v[:, L0:(b + 1) * G, :]
        kex2 = kex.repeat_interleave(rep, 0) if rep > 1 else kex
        vex2 = vex.repeat_interleave(rep, 0) if rep > 1 else vex
        s_raw = (qb @ kex2.transpose(-1, -2)) / math.sqrt(hd)   # [nh, G, L]
        idx = torch.arange(L0, (b + 1) * G, device=q.device)
        rowpos = torch.arange(b * G, (b + 1) * G, device=q.device)
        allow = idx[None, :] <= rowpos[:, None]                  # [G, L]
        s_raw = s_raw.masked_fill(~allow[None], float("-inf"))
        if use_cards and s0 > 0:
            kc = torch.cat(ks_list[:s0], dim=1)
            vc = torch.cat(vs_list[:s0], dim=1)
            kc2 = kc.repeat_interleave(rep, 0) if rep > 1 else kc
            vc2 = vc.repeat_interleave(rep, 0) if rep > 1 else vc
            s_c = (qb @ kc2.transpose(-1, -2)) / math.sqrt(hd)
            scores = torch.cat([s_c, s_raw], dim=-1)
            vals = torch.cat([vc2, vex2], dim=1)
        else:
            scores, vals = s_raw, vex2
        a = torch.softmax(scores, dim=-1)
        outs[:, b * G:(b + 1) * G, :] = a @ vals
    return outs


@torch.no_grad()
def forward_windowed(cards: Cards, tids: torch.Tensor, G: int, Wb: int,
                     encs=None, replace_layers=None, use_cards=False):
    """28 层前向；replace_layers 指定的层用窗口(可选+摘要卡)attention，其余层精确 attention。"""
    T = tids.shape[0]
    D = cards.D
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    rep_layers = set(range(cards.L)) if replace_layers is None else set(replace_layers)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if l in rep_layers:
            o = attn_window(q[0], k[0], v[0], cards.nkv, cards.nh, G, Wb,
                            enc=encs[l] if use_cards else None, use_cards=use_cards)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--encs", default="runs/summary_card_partial_encs_c2.pt")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/window_summary_scan.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    te_ids = torch.tensor(ids[:args.T_test], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    G = args.G
    res = {"config": vars(args), "test": {}}

    t0 = time.perf_counter()
    lg = forward(te_ids, cards, None, 1.0, 1.0)
    ppl_f, acc_f, _ = ppl_acc(lg, te_ids)
    res["test"]["full"] = {"ppl": ppl_f, "acc": acc_f, "fwd_s": time.perf_counter() - t0}
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} t={res['test']['full']['fwd_s']:.1f}s", flush=True)

    # 已训练的 c=2 encoder（逐层蒸馏的同一批）
    d = torch.load(args.encs, map_location="cpu")
    encs = []
    for l in range(cards.L):
        e = SummaryEncoder(cards.nkv, d["c"], cards.hd)
        with torch.no_grad():
            e.Q.copy_(d["Q"][l])
        encs.append(e)

    def run(name, Wb, use_cards, replace_layers=None):
        t0 = time.perf_counter()
        lg = forward_windowed(cards, te_ids, G, Wb, encs=encs, replace_layers=replace_layers, use_cards=use_cards)
        ppl, acc, _ = ppl_acc(lg, te_ids)
        item = {"window": Wb * G, "Wb": Wb, "use_cards": use_cards, "n_layers": cards.L if replace_layers is None else len(replace_layers),
                "ppl": ppl, "acc": acc, "delta_pct": (ppl / ppl_f - 1) * 100, "fwd_s": time.perf_counter() - t0}
        res["test"][name] = item
        print(f"[{name}] W={Wb*G:4d} cards={use_cards} n_layers={item['n_layers']:2d} PPL={ppl:8.3f} ({item['delta_pct']:+7.2f}%) acc={acc:.4f} fwd={item['fwd_s']:.1f}s", flush=True)

    for W in (32, 64, 128, 256, 512):
        run(f"window_only_W{W}", W // G, use_cards=False)
    for W in (16, 32, 64, 128):
        run(f"hybrid_all_W{W}", W // G, use_cards=True)
    for W in (16, 32, 64):
        run(f"hybrid_L18_W{W}", W // G, use_cards=True, replace_layers=[18])

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads}
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
