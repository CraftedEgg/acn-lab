# -*- coding: utf-8 -*-
"""ACN-R v3：检索 + 按需重建（layer 0 探针）。

组合两个想法（回应“检索引擎 vs 小 LM 重建”）：
  - 记忆里只存骨架卡（每 16-token 块 c 张卡，每 kv-head 各 c 张 K/V）——内存 O(块数×c) 而非 O(T)；
  - 回忆时先用骨架卡做检索（query·ks 相似度取 max over c、mean over heads，top-k 旧块），
    只对召回的 k 个块跑小 token LM 重建 K/V（按需，不是全部旧块）；
  - attention = 召回块的重建 K/V（k*G 个键）+ 最近 W 块原始 K/V + 当前块原始 K/V（块内因果）；
  - 其余 27 层精确 attention。
对照：
  - full（全量 attention）
  - 精确检索：同样 top-k 但用真实 K/V（检索选择的上限，不重建）
  - 无检索：最近 W 块原始 K/V + 当前块（丢旧块）
训练：并行 token LM（同 v2b），c=4，6000 步，800 个训练块。
评测：tokens[0:1024]，T=1024；baseline full 18.7460 / 43.99%（官方 bf16 18.7471 / 44.19%）。
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import lin
from summary_card_all_layers_probe import ppl_acc
from reconstruction_memory_v2_tokenlm import TokenMem, l0_kv


@torch.no_grad()
def retrieve_and_attend(q, k_true, v_true, k_rec, v_rec, ks, G, topk, W, nh, nkv, hd):
    """返回 L0 attention 输出 [nh,T,hd] 和统计信息。"""
    T = q.shape[1]
    nb = T // G
    rep = nh // nkv
    outs = torch.empty(nh, T, hd, dtype=q.dtype, device=q.device)
    ks_exp = ks.repeat_interleave(rep, 1) if rep > 1 else ks       # [nb, nh, c, hd]
    n_sel_total = 0
    union = set()
    for b in range(nb):
        qb = q[:, b * G:(b + 1) * G, :]                             # [nh, G, hd]
        s0 = max(0, b - W) * G
        k_fix = k_true[:, s0:(b + 1) * G, :]                        # [nkv, Lf, hd]
        v_fix = v_true[:, s0:(b + 1) * G, :]
        if rep > 1:
            k_fix = k_fix.repeat_interleave(rep, 0)
            v_fix = v_fix.repeat_interleave(rep, 0)
        Lf = k_fix.shape[1]
        key_pos = torch.arange(s0, (b + 1) * G, device=q.device)
        q_pos = torch.arange(b * G, (b + 1) * G, device=q.device)
        allow_fix = key_pos[None, :] <= q_pos[:, None]              # [G, Lf]
        s_fix = torch.einsum("hgd,hld->hgl", qb, k_fix) / math.sqrt(hd)

        if b - W > 0:
            cand = b - W                                            # 候选块 0..cand-1
            sc = torch.einsum("hgd,bhcd->hgbc", qb, ks_exp[:cand]) / math.sqrt(hd)
            sc = sc.max(dim=-1).values.mean(dim=0)                  # [G, cand]
            kk = min(topk, cand)
            idx = sc.topk(kk, dim=-1).indices                       # [G, kk]
            n_sel_total += int(kk)
            union.update(int(x) for x in idx.reshape(-1).unique().tolist())
            # 按 query token 收集每个块重建的 K/V
            ksel = k_rec[:, idx]                                    # [nkv, G, kk, G, hd]
            vsel = v_rec[:, idx]
            ksel = ksel.reshape(nkv, G, kk * G, hd)
            vsel = vsel.reshape(nkv, G, kk * G, hd)
            if rep > 1:
                ksel = ksel.repeat_interleave(rep, 0)
                vsel = vsel.repeat_interleave(rep, 0)
            s_sel = torch.einsum("hgd,hgkd->hgk", qb, ksel) / math.sqrt(hd)
            scores = torch.cat([s_sel, s_fix], dim=-1)
            v_fix_e = v_fix.unsqueeze(1).expand(nh, G, Lf, hd)
            vals_v = torch.cat([vsel, v_fix_e], dim=2)
            mask = torch.cat([torch.ones(G, kk * G, dtype=torch.bool, device=q.device), allow_fix], dim=-1)
        else:
            scores = s_fix
            vals_v = v_fix.unsqueeze(1).expand(nh, G, Lf, hd)
            mask = allow_fix
        scores = scores.masked_fill(~mask[None], float("-inf"))
        a = torch.softmax(scores, dim=-1)
        outs[:, b * G:(b + 1) * G, :] = torch.einsum("hgl,hgld->hgd", a, vals_v)
    return outs, {"selected_per_query_block_avg": n_sel_total / max(1, nb), "union_blocks": len(union)}


@torch.no_grad()
def forward_l0_retrieval(cards, tids, model, vocab, G, topk, W, exact_retrieval=False, W_only=False):
    T = tids.shape[0]
    D = cards.D
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T)
    w = cards.layer(0)
    x = cards.rms(H, w["n1"])
    q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
    k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
    v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
    q, k = cards.rope(q, pos), cards.rope(k, pos)
    nkv, nh, hd = cards.nkv, cards.nh, cards.hd
    nb = T // G
    kb = k[0].reshape(nkv, nb, G, hd).permute(1, 0, 2, 3)
    vb = v[0].reshape(nkv, nb, G, hd).permute(1, 0, 2, 3)
    ks, vs = model.enc.pool(kb, vb)                              # [nb,nkv,c,hd]
    # 重建（并行 token LM）—— 计算全部块，但只统计被召回的块
    mem = model.mem_tokens(kb, vb)
    gen_loc = model.par_logits(mem).argmax(-1)
    rec_ids = torch.tensor(vocab, dtype=torch.long)[gen_loc.reshape(-1)]
    _, krec, vrec = l0_kv(cards, w, rec_ids)
    k_rec = krec.reshape(nkv, nb, G, hd)
    v_rec = vrec.reshape(nkv, nb, G, hd)
    if exact_retrieval:
        k_rec, v_rec = kb.permute(1, 0, 2, 3), vb.permute(1, 0, 2, 3)
    if W_only:
        o = None
    # attention
    if W_only:
        # 仅最近 W 块 + 当前块
        o = torch.empty(nh, T, hd)
        causal = torch.tril(torch.ones(G, G, dtype=torch.bool))
        for b in range(nb):
            qb = q[0][:, b * G:(b + 1) * G, :]
            s0 = max(0, b - W) * G
            kf = k[0][:, s0:(b + 1) * G, :]
            vf = v[0][:, s0:(b + 1) * G, :]
            if cards.nkv != nh:
                kf = kf.repeat_interleave(nh // nkv, 0)
                vf = vf.repeat_interleave(nh // nkv, 0)
            sc = (qb @ kf.transpose(-1, -2)) / math.sqrt(hd)
            Lf = sc.shape[-1]
            mask = torch.ones(G, Lf, dtype=torch.bool)
            mask[:, -G:] = causal
            sc = sc.masked_fill(~mask[None], float("-inf"))
            o[:, b * G:(b + 1) * G, :] = torch.softmax(sc, dim=-1) @ vf
        stats = {"union_blocks": 0, "selected_per_query_block_avg": 0.0}
    else:
        o, stats = retrieve_and_attend(q[0], k[0], v[0], k_rec, v_rec, ks, G, topk, W, nh, nkv, hd)
    H = H + (o.transpose(0, 1).reshape(1, T, D) @ w["wo"].T)
    X = cards.rms(H, w["n2"]).reshape(T, D)
    act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
    H = H + (act @ w["wd"].T).view(1, T, D)
    cards.free_layer(0)
    # 其余 27 层精确
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(hd)
    for l in range(1, cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1)
            v = v.repeat_interleave(rep, 1)
        s = (q @ k.transpose(-1, -2)) * scale
        s = s.masked_fill(causal[None, None], float("-inf"))
        oo = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(1, T, cards.D)
        H = H + oo @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    return h @ cards.head.T, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--c", type=int, default=4)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--train-start", type=int, default=1024)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--nlayers", type=int, default=2)
    ap.add_argument("--nheads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--configs", default="4:4,2:6,1:8", help="W:topk 列表")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/retrieval_reconstruction_L0.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    vocab = sorted(set(ids))
    id2loc = {t: i for i, t in enumerate(vocab)}
    V = len(vocab)
    G = args.G
    te_ids = torch.tensor(ids[:args.T_test], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    nkv, nh, hd, D = cards.nkv, cards.nh, cards.hd, cards.D
    w0 = cards.layer(0)
    c = args.c
    print(f"[setup] L0 retrieval+recon c={c} G={G} V={V} configs(W:topk)={args.configs} steps={args.steps}", flush=True)

    # 训练块
    t0 = time.perf_counter()
    kb_list, vb_list, tl_list = [], [], []
    n_slices = (len(ids) - args.train_start) // args.T_train
    for si in range(n_slices):
        s = args.train_start + si * args.T_train
        tr = torch.tensor(ids[s:s + args.T_train], dtype=torch.long)
        _, k, v = l0_kv(cards, w0, tr)
        kb_list.append(k.reshape(nkv, args.T_train // G, G, hd).permute(1, 0, 2, 3))
        vb_list.append(v.reshape(nkv, args.T_train // G, G, hd).permute(1, 0, 2, 3))
        locs = torch.tensor([id2loc[t] for t in ids[s:s + args.T_train]], dtype=torch.long)
        tl_list.append(locs.reshape(args.T_train // G, G))
    KB = torch.cat(kb_list); VB = torch.cat(vb_list); TL = torch.cat(tl_list)
    nblocks = TL.shape[0]
    print(f"[data] {n_slices} slices -> {nblocks} blocks ready {time.perf_counter()-t0:.1f}s", flush=True)

    # 基线
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    ppl_f, acc_f, _ = ppl_acc(lg_full, te_ids)
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    # 训练 token LM（并行）
    torch.manual_seed(0)
    model = TokenMem(nkv, c, G, hd, V, d=args.d, nheads=args.nheads, nlayers=args.nlayers, dropout=args.dropout, parallel=True)
    params_n = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t1 = time.perf_counter(); last_ce = None
    for step in range(args.steps):
        idx = torch.randint(0, nblocks, (args.batch,))
        kb, vb, tl = KB[idx], VB[idx], TL[idx]
        opt.zero_grad(set_to_none=True)
        mem = model.mem_tokens(kb, vb)
        logits = model.par_logits(mem)
        loss = F.cross_entropy(logits.reshape(-1, V), tl.reshape(-1))
        loss.backward(); opt.step()
        last_ce = float(loss.item())
        if step % 1000 == 0 or step == args.steps - 1:
            print(f"  [train step {step}] ce={last_ce:.4f} elapsed={time.perf_counter()-t1:.1f}s", flush=True)
    model.eval()
    train_s = time.perf_counter() - t1
    print(f"[train] ce={last_ce:.4f} time={train_s:.1f}s params={params_n}", flush=True)

    res = {"config": vars(args), "train": {"ce_last": last_ce, "time_s": train_s, "params": params_n},
           "test": {"full": {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}}, "results": []}

    # 各配置
    for cfg in args.configs.split(","):
        W, topk = [int(x) for x in cfg.split(":")]
        for name, exact, wonly in [("retrieval_recon", False, False), ("retrieval_exact", True, False), ("window_only", False, True)]:
            t0 = time.perf_counter()
            with torch.no_grad():
                lg, stats = forward_l0_retrieval(cards, te_ids, model, vocab, G, topk, W, exact_retrieval=exact, W_only=wonly)
            dt = time.perf_counter() - t0
            ppl, acc, _ = ppl_acc(lg, te_ids)
            item = {"name": name, "W": W, "topk": topk, "ppl": ppl, "acc": acc,
                    "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0, "fwd_s": dt, **stats}
            res["results"].append(item)
            print(f"[{name:14s} W={W} k={topk}] PPL={ppl:.4f} ({item['delta_ppl_pct']:+.2f}%) acc={acc:.4f} "
                  f"union_blocks={stats.get('union_blocks')} fwd={dt:.1f}s", flush=True)

    # 骨架存储 vs 原始 KV
    nb_te = args.T_test // G
    skeleton_tokens = nb_te * c * 2          # K+V 每块 2*c
    full_tokens = args.T_test * 2
    res["storage"] = {"skeleton_tokens": skeleton_tokens, "full_kv_tokens": full_tokens,
                      "ratio": full_tokens / skeleton_tokens}
    print(f"[storage] skeleton={skeleton_tokens} vs full_kv={full_tokens} -> {full_tokens/skeleton_tokens:.2f}x smaller", flush=True)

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
