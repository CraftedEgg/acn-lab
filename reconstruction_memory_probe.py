# -*- coding: utf-8 -*-
"""ACN-R v0：重建式记忆单层探针（L13，与 B1 summary 卡同预算对比）。

思想（RECORD §14-15）：
  - 存「可重建的骨架」，不存原文 KV；
  - 回忆时「重新算出来」：解码器从骨架重建该块 16 个 token 的 K̂/V̂，再走标准 attention。

结构（每 kv head）：
  encoder : 骨架卡 ks,vs ∈ R^{c×hd}（学到的 Q 对块内 K,V 做 softmax 池化，同 B1）
  decoder : 位置查询 RK/RV ∈ R^{G×hd} 对骨架 c 张卡做 softmax 加权 → K̂,V̂ ∈ R^{G×hd}
            （内容相关的重建：权重由位置查询·骨架卡的相似度决定）
  attention: 对 query 所在块 b：旧块用重建 K̂/V̂（每块 G 行），当前块用原始 k/v（块内因果）
             → 与全量 attention 同构（键数仍为 T），只是旧块内容被重建过。

训练：训练切片 tokens[1024:1536]（T=512），端到端 MSE 对齐全量 attention 输出（pre-wo）。
对比：
  - recon : 上述重建（Q + RK + RV 可学）
  - summary: 同 c 的 B1（只用 Q，手里只有 c 张卡当 K/V）——同一批数据/步数/种子
评测：评估切片 tokens[0:1024] 单层替换后的 PPL/acc + 测试集 attention 输出 rel_err/cos。
基线：官方 bf16 18.7471/44.19%；官方 int8 cards full 18.7460/43.99%。
"""
from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import SummaryEncoder, compressed_attn, forward_to_layer, layer_qkv, full_attn_out, lin
from summary_card_all_layers_probe import capture_layer_data, ppl_acc
from summary_card_partial_scan import forward_subset


class ReconMem(nn.Module):
    """骨架 pooling encoder + 位置化重建 decoder（从骨架重建块内 G 个 token 的 K/V）。"""

    def __init__(self, nkv, c, G, hd):
        super().__init__()
        self.nkv, self.c, self.G, self.hd = nkv, c, G, hd
        s = 1.0 / math.sqrt(hd)
        self.Q = nn.Parameter(torch.randn(nkv, c, hd) * s)      # 骨架查询
        self.RK = nn.Parameter(torch.randn(nkv, G, hd) * s)     # 重建位置查询（K）
        self.RV = nn.Parameter(torch.randn(nkv, G, hd) * s)     # 重建位置查询（V）

    def reconstruct(self, k, v):
        # k,v [nkv,T,hd] -> khat,vhat [nkv,T,hd]
        nkv, hd, G = self.nkv, self.hd, self.G
        T = k.shape[1]
        nb = T // G
        kb = k.reshape(nkv, nb, G, hd)
        vb = v.reshape(nkv, nb, G, hd)
        # --- encode: Q 对每个块做 softmax 池化 -> [nkv, nb, c, hd]
        sc = torch.einsum("hcd,hbgd->hbcg", self.Q, kb) / math.sqrt(hd)
        w = torch.softmax(sc, dim=-1)
        ks = torch.einsum("hbcg,hbgd->hbcd", w, kb)
        vs = torch.einsum("hbcg,hbgd->hbcd", w, vb)
        # --- decode: 位置查询对 c 张卡 softmax 加权 -> [nkv, nb, G, hd]
        aK = torch.softmax(torch.einsum("hgd,hbcd->hbgc", self.RK, ks) / math.sqrt(hd), dim=-1)
        khat = torch.einsum("hbgc,hbcd->hbgd", aK, ks)
        aV = torch.softmax(torch.einsum("hgd,hbcd->hbgc", self.RV, vs) / math.sqrt(hd), dim=-1)
        vhat = torch.einsum("hbgc,hbcd->hbgd", aV, vs)
        return khat.reshape(nkv, T, hd), vhat.reshape(nkv, T, hd)


def recon_attn(q, k, v, mem: ReconMem, nkv, nh, G):
    """q [nh,T,hd], k/v [nkv,T,hd] -> [nh,T,hd]。旧块用重建 K/V，当前块用原始 k/v（块内因果）。"""
    T, hd = q.shape[1], q.shape[2]
    nb = T // G
    rep = nh // nkv
    khat, vhat = mem.reconstruct(k, v)
    outs = torch.empty(nh, T, hd, dtype=q.dtype, device=q.device)
    causal_g = torch.tril(torch.ones(G, G, dtype=torch.bool, device=q.device))
    for b in range(nb):
        qb = q[:, b * G:(b + 1) * G, :]
        kcur = k[:, b * G:(b + 1) * G, :]
        vcur = v[:, b * G:(b + 1) * G, :]
        if rep > 1:
            kcur2 = kcur.repeat_interleave(rep, 0)
            vcur2 = vcur.repeat_interleave(rep, 0)
        else:
            kcur2, vcur2 = kcur, vcur
        if b > 0:
            kold = khat[:, :b * G, :]
            vold = vhat[:, :b * G, :]
            if rep > 1:
                kold = kold.repeat_interleave(rep, 0)
                vold = vold.repeat_interleave(rep, 0)
            kk = torch.cat([kold, kcur2], dim=1)
            vv = torch.cat([vold, vcur2], dim=1)
            sc = (qb @ kk.transpose(-1, -2)) / math.sqrt(hd)
            mask = torch.ones(G, sc.shape[-1], dtype=torch.bool, device=q.device)
            mask[:, -G:] = causal_g
            sc = sc.masked_fill(~mask[None], float("-inf"))
        else:
            sc = (qb @ kcur2.transpose(-1, -2)) / math.sqrt(hd)
            sc = sc.masked_fill(~causal_g[None], float("-inf"))
            vv = vcur2
        outs[:, b * G:(b + 1) * G, :] = torch.softmax(sc, dim=-1) @ vv
    return outs


@torch.no_grad()
def forward_subset_recon(cards: Cards, tids: torch.Tensor, mem: ReconMem, G: int, layer: int):
    """28 层前向；layer 层用重建式记忆 attention，其余精确 attention。device 跟随 cards（CPU/CUDA 均可）。"""
    T = tids.shape[0]
    D = cards.D
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=H.device), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if l == layer:
            o = recon_attn(q[0], k[0], v[0], mem, cards.nkv, cards.nh, G).transpose(0, 1).reshape(T, D)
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
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--cs", default="2,4")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--train-start", type=int, default=1024)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--modes", default="recon,summary")
    ap.add_argument("--offsets", default="", help="逗号分隔的训练切片起点；给了就多切片随机采样训练")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/reconstruction_memory_L13.json")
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
    L = args.layer
    G = args.G
    cs = [int(x) for x in args.cs.split(",")]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    print(f"[setup] L{L} cs={cs} modes={modes} steps={args.steps} lr={args.lr} G={G} T_train={args.T_train}@{args.train_start} T_test={args.T_test}", flush=True)

    t0 = time.perf_counter()
    if args.offsets.strip():
        slices = []
        for off in [int(x) for x in args.offsets.split(",") if x.strip()]:
            tr = torch.tensor(ids[off: off + args.T_train], dtype=torch.long)
            d = capture_layer_data(cards, tr, G)
            slices.append(d[L])
            del d
        print(f"[capture] {len(slices)} slices train layer data ready {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        data = capture_layer_data(cards, tr_ids, G)
        slices = [data[L]]
        del data
        print(f"[capture] train layer data ready {time.perf_counter()-t0:.1f}s", flush=True)

    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    ppl_f, acc_f, _ = ppl_acc(lg_full, te_ids)
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    # 测试层参考（pre/post-wo）
    Hte = forward_to_layer(cards, te_ids, L)
    qte, kte, vte, w = layer_qkv(cards, Hte, L)
    Ote = full_attn_out(cards, qte, kte, vte, w)
    cards.free_layer(L)

    res = {"config": vars(args), "test": {"full": {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}}, "results": []}

    for mode in modes:
        for c in cs:
            torch.manual_seed(4000 + 10 * c + (0 if mode == "recon" else 1))
            if mode == "recon":
                mem = ReconMem(cards.nkv, c, G, cards.hd)
                opt = torch.optim.Adam(mem.parameters(), lr=args.lr)
                params_n = sum(p.numel() for p in mem.parameters())
            else:
                mem = SummaryEncoder(cards.nkv, c, cards.hd)
                opt = torch.optim.Adam([mem.Q], lr=args.lr)
                params_n = mem.Q.numel()
            random.seed(4000 + 10 * c)
            t1 = time.perf_counter()
            loss = None
            for step in range(args.steps):
                q_tr, k_tr, v_tr, o_tr = slices[random.randrange(len(slices))] if len(slices) > 1 else slices[0]
                opt.zero_grad(set_to_none=True)
                if mode == "recon":
                    oc = recon_attn(q_tr, k_tr, v_tr, mem, cards.nkv, cards.nh, G)
                else:
                    oc = compressed_attn(q_tr, k_tr, v_tr, cards.nkv, cards.nh, G, enc=mem)
                loss = F.mse_loss(oc, o_tr)
                loss.backward()
                opt.step()
                if step % 200 == 0:
                    print(f"  [{mode} c={c} step {step}] mse={loss.item():.4f} elapsed={time.perf_counter()-t1:.1f}s", flush=True)
            train_s = time.perf_counter() - t1

            with torch.no_grad():
                if mode == "recon":
                    oc = recon_attn(qte, kte, vte, mem, cards.nkv, cards.nh, G)
                else:
                    oc = compressed_attn(qte, kte, vte, cards.nkv, cards.nh, G, enc=mem)
                out_c = oc.transpose(0, 1).reshape(args.T_test, cards.D) @ w["wo"].T
                rel = float((out_c - Ote).norm() / Ote.norm())
                cos = float(F.cosine_similarity(out_c, Ote, dim=-1).mean())
                t0 = time.perf_counter()
                if mode == "recon":
                    lg = forward_subset_recon(cards, te_ids, mem, G, L)
                else:
                    encs = [None] * cards.L
                    encs[L] = mem
                    lg = forward_subset(cards, te_ids, encs, G, [L])
                fwd_s = time.perf_counter() - t0
            ppl, acc, _ = ppl_acc(lg, te_ids)
            item = {"mode": mode, "layer": L, "c": c, "compression": G / c, "params": params_n,
                    "train_mse_last": float(loss.item()), "train_s": train_s,
                    "attn_rel_err": rel, "attn_cos": cos, "ppl": ppl, "acc": acc,
                    "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0, "fwd_s": fwd_s}
            res["results"].append(item)
            print(f"[{mode:6s} L{L} c={c} comp={G/c:4.1f}x] mse={loss.item():.4f} rel_err={rel:.4f} cos={cos:.4f} "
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
