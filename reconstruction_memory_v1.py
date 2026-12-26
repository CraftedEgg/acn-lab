# -*- coding: utf-8 -*-
"""ACN-R v1：用“训练出来的小模型”做重建生成器（替代 v0 的写死凸组合解码器）。

思路（用户的直觉 + RECORD §14-15）：
  - 记忆里存的是「骨架」：每块（G=16 token）由 pooling encoder 得到 c 张骨架卡（ks, vs）；
  - 重建细节不写死算法，而是训一个小 Transformer 解码器：给定骨架卡，它自回归地为块内
    G 个位置生成 K̂[g], V̂[g]（输出可以超出骨架卡张成的子空间，可“记错”）；
  - 回忆时：旧块用重建的 K̂/V̂，当前块用原始 k/v（块内因果），标准 attention；
  - 训练：阶段 A 先用 K/V 重建 MSE 预训练（encoder+decoder）；阶段 B 端到端用全量
    attention 输出 MSE 微调。
  - 对比：同 c 的 B1（summary 直接当 K/V）与 ACN-R v0（写死的位置查询凸组合）。

小解码器（跨 kv-head 共享权重，head_dim=hd，内部 d 维）：
  memory = proj([ks; vs])  (2c 个 token)
  queries = 学到的 G 个位置查询
  layers = TransformerDecoderLayer（因果自注意 + 交叉注意 memory）
  head -> 2*hd（K̂、V̂）
"""
from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import forward_to_layer, layer_qkv, full_attn_out, SummaryEncoder, compressed_attn
from summary_card_all_layers_probe import capture_layer_data, ppl_acc
from summary_card_partial_scan import forward_subset
from reconstruction_memory_probe import recon_attn, forward_subset_recon


class GenMem(nn.Module):
    """骨架 encoder（pooling cards）+ 训练出来的小 Transformer 解码器（骨架 -> K/V 序列）。"""

    def __init__(self, nkv, c, G, hd, d=128, nlayers=2, nheads=4, dropout=0.1):
        super().__init__()
        self.nkv, self.c, self.G, self.hd = nkv, c, G, hd
        self.Q = nn.Parameter(torch.randn(nkv, c, hd) / math.sqrt(hd))
        self.d = d
        self.mem_proj = nn.Linear(hd, d)
        self.pos = nn.Parameter(torch.randn(G, d) * 0.02)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=d, nhead=nheads, dim_feedforward=2 * d,
                                       dropout=dropout, batch_first=True, activation="gelu",
                                       norm_first=True)
            for _ in range(nlayers)
        ])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2 * hd)
        cm = torch.full((G, G), float("-inf"))
        cm = torch.triu(cm, diagonal=1)
        self.register_buffer("causal_mask", cm)

    def encode(self, k, v):
        # k,v [nkv,T,hd] -> ks,vs [nkv,nb,c,hd]
        nkv, T, hd = k.shape
        nb, G = T // self.G, self.G
        kb = k.reshape(nkv, nb, G, hd)
        vb = v.reshape(nkv, nb, G, hd)
        sc = torch.einsum("hcd,hbgd->hbcg", self.Q, kb) / math.sqrt(hd)
        w = torch.softmax(sc, dim=-1)
        ks = torch.einsum("hbcg,hbgd->hbcd", w, kb)
        vs = torch.einsum("hbcg,hbgd->hbcd", w, vb)
        return ks, vs

    def decode(self, ks, vs):
        # ks,vs [nkv,nb,c,hd] -> khat,vhat [nkv, nb*G, hd]
        nkv, nb, c, hd = ks.shape
        G = self.G
        B = nkv * nb
        mem = torch.cat([ks, vs], dim=2).reshape(B, 2 * c, hd)
        mem = self.mem_proj(mem)
        x = self.pos.unsqueeze(0).expand(B, G, self.d)
        for layer in self.layers:
            x = layer(x, mem, tgt_mask=self.causal_mask.to(x.dtype))
        x = self.norm(x)
        out = self.head(x)                       # [B, G, 2hd]
        khat = out[..., :hd].reshape(nkv, nb * G, hd)
        vhat = out[..., hd:].reshape(nkv, nb * G, hd)
        return khat, vhat

    def reconstruct(self, k, v):
        ks, vs = self.encode(k, v)
        return self.decode(ks, vs)


def params_count(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--cs", default="2,4")
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--nlayers", type=int, default=2)
    ap.add_argument("--nheads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--offsets", default="1024,1536,2048,2560,3072,3584,4096,4608,5120,5632,6144,6656")
    ap.add_argument("--steps-kv", type=int, default=500)
    ap.add_argument("--steps-e2e", type=int, default=800)
    ap.add_argument("--lr-kv", type=float, default=3e-3)
    ap.add_argument("--lr-e2e", type=float, default=1e-3)
    ap.add_argument("--mode", default="gen", choices=["gen", "summary"], help="gen=小模型生成器；summary=B1 基线")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/reconstruction_memory_v1.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    te_ids = torch.tensor(ids[:args.T_test], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    L, G = args.layer, args.G
    cs = [int(x) for x in args.cs.split(",")]
    offsets = [int(x) for x in args.offsets.split(",") if x.strip()]
    print(f"[setup] L{L} cs={cs} mode={args.mode} d={args.d} nlayers={args.nlayers} slices={len(offsets)}x{args.T_train} "
          f"steps_kv={args.steps_kv} steps_e2e={args.steps_e2e} lr={args.lr_kv}/{args.lr_e2e}", flush=True)

    t0 = time.perf_counter()
    slices = []
    for off in offsets:
        tr = torch.tensor(ids[off: off + args.T_train], dtype=torch.long)
        d = capture_layer_data(cards, tr, G)
        slices.append(d[L])
        del d
    print(f"[capture] {len(slices)} slices layer data ready {time.perf_counter()-t0:.1f}s", flush=True)

    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    ppl_f, acc_f, _ = ppl_acc(lg_full, te_ids)
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    Hte = forward_to_layer(cards, te_ids, L)
    qte, kte, vte, w = layer_qkv(cards, Hte, L)
    Ote = full_attn_out(cards, qte, kte, vte, w)
    cards.free_layer(L)

    res = {"config": vars(args), "test": {"full": {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}}, "results": []}

    for c in cs:
        mode = args.mode
        torch.manual_seed(7000 + c)
        random.seed(7000 + c)
        if mode == "gen":
            mem = GenMem(cards.nkv, c, G, cards.hd, d=args.d, nlayers=args.nlayers, nheads=args.nheads, dropout=args.dropout)
            opt = torch.optim.Adam(mem.parameters(), lr=args.lr_kv)
            nP = params_count(mem)
        else:
            mem = SummaryEncoder(cards.nkv, c, cards.hd)
            opt = torch.optim.Adam([mem.Q], lr=args.lr_kv)
            nP = mem.Q.numel()

        stats = {"c": c, "params": nP}

        # ---------- 阶段 A：gen 的 K/V 重建预训练（summary 无此阶段，用同一总步数直接 e2e）
        if mode == "gen" and args.steps_kv > 0:
            t1 = time.perf_counter(); last_kv = None
            for step in range(args.steps_kv):
                q_tr, k_tr, v_tr, o_tr = slices[random.randrange(len(slices))]
                opt.zero_grad(set_to_none=True)
                khat, vhat = mem.reconstruct(k_tr, v_tr)
                loss_kv = F.mse_loss(khat, k_tr) + F.mse_loss(vhat, v_tr)
                loss_kv.backward(); opt.step()
                last_kv = float(loss_kv.item())
                if step % 100 == 0:
                    rel_k = float((khat - k_tr).norm() / k_tr.norm())
                    rel_v = float((vhat - v_tr).norm() / v_tr.norm())
                    print(f"  [gen c={c} KV step {step}] loss={loss_kv.item():.4f} relK={rel_k:.3f} relV={rel_v:.3f} elapsed={time.perf_counter()-t1:.1f}s", flush=True)
            stats["stageA_kv_loss_last"] = last_kv
            stats["stageA_time_s"] = time.perf_counter() - t1
            print(f"[gen c={c} stageA] kv_mse={last_kv:.4f} time={stats['stageA_time_s']:.1f}s", flush=True)
            opt = torch.optim.Adam(mem.parameters(), lr=args.lr_e2e)

        # ---------- 阶段 B：端到端 attention 输出 MSE
        t1 = time.perf_counter()
        loss = None
        for step in range(args.steps_e2e):
            q_tr, k_tr, v_tr, o_tr = slices[random.randrange(len(slices))]
            opt.zero_grad(set_to_none=True)
            if mode == "gen":
                oc = recon_attn(q_tr, k_tr, v_tr, mem, cards.nkv, cards.nh, G)
            else:
                oc = compressed_attn(q_tr, k_tr, v_tr, cards.nkv, cards.nh, G, enc=mem)
            loss = F.mse_loss(oc, o_tr)
            loss.backward(); opt.step()
            if step % 100 == 0:
                print(f"  [{mode} c={c} step {step}] mse={loss.item():.4f} elapsed={time.perf_counter()-t1:.1f}s", flush=True)
        train_s = time.perf_counter() - t1
        stats["stageB_time_s"] = train_s
        stats["train_mse_last"] = float(loss.item())

        # ---------- 测试
        with torch.no_grad():
            if mode == "gen":
                oc = recon_attn(qte, kte, vte, mem, cards.nkv, cards.nh, G)
            else:
                oc = compressed_attn(qte, kte, vte, cards.nkv, cards.nh, G, enc=mem)
            out_c = oc.transpose(0, 1).reshape(args.T_test, cards.D) @ w["wo"].T
            rel = float((out_c - Ote).norm() / Ote.norm())
            cos = float(F.cosine_similarity(out_c, Ote, dim=-1).mean())
            t0 = time.perf_counter()
            if mode == "gen":
                lg = forward_subset_recon(cards, te_ids, mem, G, L)
            else:
                encs = [None] * cards.L
                encs[L] = mem
                lg = forward_subset(cards, te_ids, encs, G, [L])
            fwd_s = time.perf_counter() - t0
        ppl, acc, _ = ppl_acc(lg, te_ids)
        item = {"mode": mode, "layer": L, "c": c, "compression": G / c, "params": nP,
                "attn_rel_err": rel, "attn_cos": cos, "ppl": ppl, "acc": acc,
                "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0, "fwd_s": fwd_s, **stats}
        res["results"].append(item)
        print(f"[{mode:7s} L{L} c={c} comp={G/c:4.1f}x] params={nP} rel_err={rel:.4f} cos={cos:.4f} "
              f"PPL={ppl:.4f} ({item['delta_ppl_pct']:+.2f}%) acc={acc:.4f} fwd={fwd_s:.1f}s", flush=True)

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
