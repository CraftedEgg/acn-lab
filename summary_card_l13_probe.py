"""B1 原型：L13 单层可学习 summary 卡（learnable summary cards）蒸馏全量 attention。

设定（官方 int8 卡片，Qwen2.5-1.5B）：
  - 序列 T=512（train=tokens[0:512], test=tokens[512:1024]）。
  - 层 13 注意力：块大小 G=16；每个已完成块用 c 张 summary 卡（c=2/4）表示，
    当前查询所在的块用精确 K/V；summary 卡由可学习 query 的 cross-attention 池化得到：
        S = softmax(Q_c · K_blk^T / sqrt(d)) ;  Ks = S @ K_blk ;  Vs = S @ V_blk
    （Q 每个 kv-head 各自可学；c 个 summary 槽）。
  - 训练：仅训练 Q（每个 kv head 的 c×hd 参数），损失 = attention 输出 MSE 对齐全量 attention（tokens[0:512]）。
  - 评估（test tokens[512:1024]）：attention 输出相对误差/余弦 + 端到端 PPL（把 L13 的输出替换后续走完 28 层）。
  对照：
    official bf16 文档基线 T=1024 PPL 18.7471（我们用同口径 T=512 测试段）；
    full attention（test 段自己）；块均值 summary（无学习，c=1）。
"""
from __future__ import annotations

import argparse, json, math, os, time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards


def lin(x, w, b=None):
    y = x @ w.T
    return y + b if b is not None else y


@torch.no_grad()
def forward_to_layer(cards: Cards, tids: torch.Tensor, stop: int):
    """run full blocks 0..stop-1, return H [1,T,D] entering layer stop."""
    T = tids.shape[0]
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(stop):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
        sc = (q @ k.transpose(-1, -2)) * scale
        sc = sc.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(sc, dim=-1) @ v).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)
    return H


@torch.no_grad()
def layer_qkv(cards: Cards, H: torch.Tensor, layer: int):
    T = H.shape[1]; D = cards.D
    w = cards.layer(layer)
    x = cards.rms(H, w["n1"])
    pos = torch.arange(T)
    q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
    k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
    v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
    q, k = cards.rope(q, pos), cards.rope(k, pos)
    return q[0], k[0], v[0], w  # q [nh,T,hd], k,v [nkv,T,hd]


def full_attn_out(cards: Cards, q, k, v, w):
    """returns attention output after wo: [T,D]"""
    T, nh, hd, nkv = q.shape[1], cards.nh, cards.hd, cards.nkv
    k2 = k.repeat_interleave(nh // nkv, 0) if nkv != nh else k
    v2 = v.repeat_interleave(nh // nkv, 0) if nkv != nh else v
    sc = (q @ k2.transpose(-1, -2)) / math.sqrt(hd)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    sc = sc.masked_fill(causal[None], float("-inf"))
    o = torch.softmax(sc, dim=-1) @ v2
    return o.transpose(0, 1).reshape(T, cards.D) @ w["wo"].T


class SummaryEncoder(nn.Module):
    def __init__(self, nkv, c, hd):
        super().__init__()
        self.Q = nn.Parameter(torch.randn(nkv, c, hd) * (1.0 / math.sqrt(hd)))

    def forward(self, kb, vb):
        # kb,vb: [nkv,G,hd] -> ks,vs [nkv,c,hd]
        sc = torch.einsum("hcd,hgd->hcg", self.Q, kb) / math.sqrt(kb.shape[-1])
        w = torch.softmax(sc, dim=-1)
        ks = torch.einsum("hcg,hgd->hcd", w, kb)
        vs = torch.einsum("hcg,hgd->hcd", w, vb)
        return ks, vs


def compressed_attn(q, k, v, nkv, nh, G, enc=None, mean_pool=False):
    """returns O [nh,T,hd]."""
    T, hd = q.shape[1], q.shape[2]
    nb = T // G
    rep = nh // nkv
    outs = torch.empty(nh, T, hd, dtype=q.dtype, device=q.device)
    # precompute summaries per block
    ks_list, vs_list = [], []
    for b in range(nb):
        kb = k[:, b * G:(b + 1) * G, :]
        vb = v[:, b * G:(b + 1) * G, :]
        if mean_pool:
            ks_list.append(kb.mean(1, keepdim=True)); vs_list.append(vb.mean(1, keepdim=True))
        else:
            with torch.set_grad_enabled(torch.is_grad_enabled() and enc is not None):
                ks, vs = enc(kb, vb)
            ks_list.append(ks); vs_list.append(vs)
    causal_g = torch.tril(torch.ones(G, G, dtype=torch.bool))
    for b in range(nb):
        qb = q[:, b * G:(b + 1) * G, :]
        kb = k[:, b * G:(b + 1) * G, :]
        vb = v[:, b * G:(b + 1) * G, :]
        k_raw = kb.repeat_interleave(rep, 0) if rep > 1 else kb
        v_raw = vb.repeat_interleave(rep, 0) if rep > 1 else vb
        s_raw = (qb @ k_raw.transpose(-1, -2)) / math.sqrt(hd)  # [nh,G,G]
        s_raw = s_raw.masked_fill(~causal_g[None], float("-inf"))
        if b > 0:
            ks_all = torch.cat(ks_list[:b], dim=1)  # [nkv,b*c,hd]
            vs_all = torch.cat(vs_list[:b], dim=1)
            k_sum = ks_all.repeat_interleave(rep, 0) if rep > 1 else ks_all
            v_sum = vs_all.repeat_interleave(rep, 0) if rep > 1 else vs_all
            s_sum = (qb @ k_sum.transpose(-1, -2)) / math.sqrt(hd)
            scores = torch.cat([s_sum, s_raw], dim=-1)
            vals = torch.cat([v_sum, v_raw], dim=1)
        else:
            scores, vals = s_raw, v_raw
        a = torch.softmax(scores, dim=-1)
        outs[:, b * G:(b + 1) * G, :] = a @ vals
    return outs


@torch.no_grad()
def ppl_from_attn_out(cards: Cards, H_before13, attn_out, tids):
    T = tids.shape[0]
    H = H_before13 + attn_out.view(1, T, cards.D)
    w = cards.layer(13)
    X = cards.rms(H, w["n2"]).reshape(T, cards.D)
    act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
    H = H + (act @ w["wd"].T).view(1, T, cards.D)
    cards.free_layer(13)
    for l in range(14, cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        pos = torch.arange(T)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scale = 1.0 / math.sqrt(cards.hd)
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
        sc = (q @ k.transpose(-1, -2)) * scale
        sc = sc.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(sc, dim=-1) @ v).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)
    hn = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    logits = hn @ cards.head.T
    ep = torch.arange(16, T - 1)
    nll = F.cross_entropy(logits[ep].float(), tids[ep + 1]).item()
    acc = (logits[ep].argmax(-1) == tids[ep + 1]).float().mean().item()
    return math.exp(nll), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--cs", default="2,4")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/summary_card_l13.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tr_ids = torch.tensor(ids[:args.T], dtype=torch.long)
    te_ids = torch.tensor(ids[args.T:2 * args.T], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    print(f"[setup] T={args.T} G={args.G} tokens train[0:{args.T}] test[{args.T}:{2*args.T}]", flush=True)

    t0 = time.perf_counter()
    Htr = forward_to_layer(cards, tr_ids, 13)
    Hte = forward_to_layer(cards, te_ids, 13)
    print(f"[prep] H before L13 done {time.perf_counter()-t0:.1f}s", flush=True)

    res = {"config": vars(args), "train": {}, "test": {}}

    # ---------- train per c and mean-pool baseline
    qtr, ktr, vtr, w13 = layer_qkv(cards, Htr, 13)
    Otr = full_attn_out(cards, qtr, ktr, vtr, w13)  # [T,D] post-wo target
    # mean pool reference (no training) on train (for loss/grad-free)
    o_mean_tr = compressed_attn(qtr, ktr, vtr, cards.nkv, cards.nh, args.G, mean_pool=True)
    attn_mean_tr = o_mean_tr.transpose(0, 1).reshape(args.T, cards.D) @ w13["wo"].T
    res["train"]["mean_pool_mse"] = float(F.mse_loss(attn_mean_tr, Otr))

    encs = {}
    for c in [int(x) for x in args.cs.split(",")]:
        torch.manual_seed(0 if c == 2 else 1)
        enc = SummaryEncoder(cards.nkv, c, cards.hd)
        opt = torch.optim.Adam([enc.Q], lr=args.lr)
        t1 = time.perf_counter()
        for step in range(args.steps):
            opt.zero_grad()
            oc = compressed_attn(qtr, ktr, vtr, cards.nkv, cards.nh, args.G, enc=enc, mean_pool=False)
            out = oc.transpose(0, 1).reshape(args.T, cards.D) @ w13["wo"].T
            loss = F.mse_loss(out, Otr)
            loss.backward()
            opt.step()
        res["train"][f"c{c}"] = {"mse": float(loss.item()), "train_s": time.perf_counter() - t1}
        encs[c] = enc
        print(f"[train c={c}] mse={loss.item():.4f} time={time.perf_counter()-t1:.1f}s", flush=True)

    # ---------- test evaluation
    qte, kte, vte, w13t = layer_qkv(cards, Hte, 13)
    Ote = full_attn_out(cards, qte, kte, vte, w13t)
    # full PPL and attn output reference
    t0 = time.perf_counter()
    ppl_full, acc_full = ppl_from_attn_out(cards, Hte, Ote, te_ids)
    t_full = time.perf_counter() - t0
    res["test"]["full"] = {"ppl": ppl_full, "acc": acc_full, "ppl_time_s": t_full}
    print(f"[test full] PPL={ppl_full:.4f} acc={acc_full:.4f} ({t_full:.1f}s)", flush=True)

    def eval_variant(name, attn_pred):
        diff = attn_pred - Ote
        rel = float(diff.norm() / Ote.norm())
        cos = F.cosine_similarity(attn_pred, Ote, dim=-1).mean().item()
        ppl, acc = ppl_from_attn_out(cards, Hte, attn_pred, te_ids)
        res["test"][name] = {"rel_err": rel, "cos": cos, "ppl": ppl, "acc": acc}
        print(f"[test {name}] attn rel_err={rel:.4f} cos={cos:.4f} | PPL={ppl:.4f} acc={acc:.4f}", flush=True)

    # mean pool baseline
    o_mean = compressed_attn(qte, kte, vte, cards.nkv, cards.nh, args.G, mean_pool=True)
    eval_variant("mean_pool", o_mean.transpose(0, 1).reshape(args.T, cards.D) @ w13t["wo"].T)
    for c, enc in encs.items():
        with torch.no_grad():
            oc = compressed_attn(qte, kte, vte, cards.nkv, cards.nh, args.G, enc=enc, mean_pool=False)
        eval_variant(f"learned_c{c}", oc.transpose(0, 1).reshape(args.T, cards.D) @ w13t["wo"].T)

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads}
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
