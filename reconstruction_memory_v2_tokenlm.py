# -*- coding: utf-8 -*-
"""ACN-R v2：token 级重建记忆（layer 0 探针）。

为什么在 layer 0 做：layer 0 的 K/V 只由 token 的 embedding + 投影 + RoPE 决定，
不需要重算前面的层 —— 可以最便宜地验证“骨架 -> 小 token LM -> 重建 token -> 重算 K/V”整条链。

流程：
  1) 训练切片（tokens[1024:] 的 25 个 512 切片 = 800 块）：
     - 每块真 token 先算出 layer-0 K/V；
     - pooling encoder（同 B1 的 Q）把块 K/V 压成 c 张骨架卡（每 kv-head c 张 K、c 张 V）；
     - 小 token LM（词表=语料 1617 个 token；2 层 TransformerDecoder，交叉注意骨架卡）
       以 teacher forcing 重建该块 16 个 token（CE）。
     端到端训练（encoder Q + LM）。
  2) 评估切片 tokens[0:1024]（64 块）：
     - 用真 K/V 算骨架 -> 小 LM 贪心生成 16 个 token -> 统计 token 重建准确率；
     - 用生成 token 重算 layer-0 K̂/V̂（embedding/rmsnorm/proj/RoPE），
       旧块用重建 K/V、当前块用真 K/V（块内因果），其余 27 层精确 -> PPL/acc。
  对照：full 18.7460 / 43.99%（官方 bf16 18.7471 / 44.19%）；oracle（重建 token=真 token）应等于 full。
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import forward_to_layer, layer_qkv, full_attn_out, lin
from summary_card_all_layers_probe import ppl_acc
from reconstruction_memory_probe import forward_subset_recon


def l0_kv(cards: Cards, w0: dict, tids: torch.Tensor):
    """给定 token ids，返回 layer 0 的 q [nh,T,hd]、k/v [nkv,T,hd]（已做 RoPE，位置=0..T-1）。"""
    T = tids.shape[0]
    H = cards.embed[tids].unsqueeze(0)
    x = cards.rms(H, w0["n1"])
    q = lin(x, w0["wq"], w0["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
    k = lin(x, w0["wk"], w0["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
    v = lin(x, w0["wv"], w0["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
    pos = torch.arange(T, device=tids.device)
    q, k = cards.rope(q, pos), cards.rope(k, pos)
    return q[0], k[0], v[0]


class SkeletonEncoder(nn.Module):
    def __init__(self, nkv, c, hd):
        super().__init__()
        self.Q = nn.Parameter(torch.randn(nkv, c, hd) / math.sqrt(hd))

    def pool(self, kb, vb):
        """kb,vb [B,nkv,G,hd] -> ks,vs [B,nkv,c,hd]"""
        sc = torch.einsum("hcd,bhgd->bhcg", self.Q, kb) / math.sqrt(kb.shape[-1])
        w = torch.softmax(sc, dim=-1)
        ks = torch.einsum("bhcg,bhgd->bhcd", w, kb)
        vs = torch.einsum("bhcg,bhgd->bhcd", w, vb)
        return ks, vs


class TokenMem(nn.Module):
    """骨架 encoder + 小 token LM（骨架卡 -> memory tokens -> 自回归生成块 token）。"""

    def __init__(self, nkv, c, G, hd, V, d=128, nheads=4, nlayers=2, dropout=0.1, parallel=False):
        super().__init__()
        self.nkv, self.c, self.G, self.hd, self.V, self.d = nkv, c, G, hd, V, d
        self.parallel = parallel
        self.enc = SkeletonEncoder(nkv, c, hd)
        self.mem_proj = nn.Linear(hd, d)
        if not parallel:
            self.tok_emb = nn.Embedding(V, d)
            self.bos = nn.Parameter(torch.zeros(d))
        self.pos = nn.Parameter(torch.randn(G, d) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=nheads, dim_feedforward=2 * d, dropout=dropout,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.dec = nn.TransformerDecoder(dec_layer, num_layers=nlayers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)
        cm = torch.full((G, G), float("-inf"))
        self.register_buffer("causal", torch.triu(cm, diagonal=1))

    def par_logits(self, mem):
        """非自回归并行解码：G 个位置查询一次性交叉注意骨架卡 -> [B,G,V]。"""
        B = mem.shape[0]
        x = self.pos[:self.G].unsqueeze(0).expand(B, self.G, self.d).contiguous()
        x = self.dec(x, mem)
        x = self.norm(x)
        return self.head(x)

    def mem_tokens(self, kb, vb):
        ks, vs = self.enc.pool(kb, vb)                       # [B,nkv,c,hd]
        mem = torch.cat([ks, vs], dim=2)                     # [B,nkv,2c,hd]
        B = mem.shape[0]
        mem = mem.reshape(B, self.nkv * 2 * self.c, self.hd)
        return self.mem_proj(mem)                            # [B,S,d]

    def teacher_logits(self, mem, tgt_loc):
        B, G = tgt_loc.shape
        emb = self.tok_emb(tgt_loc[:, :-1])                  # [B,G-1,d]
        bos = self.bos.unsqueeze(0).expand(B, 1, self.d)
        x = torch.cat([bos, emb], dim=1) + self.pos[:G].unsqueeze(0)
        x = self.dec(x, mem, tgt_mask=self.causal.to(x.dtype))
        x = self.norm(x)
        return self.head(x)                                  # [B,G,V]

    @torch.no_grad()
    def generate(self, mem, G):
        B = mem.shape[0]
        seq = torch.empty((B, 0), dtype=torch.long)
        bos = self.bos.unsqueeze(0).expand(B, 1, self.d)
        for g in range(G):
            emb = self.tok_emb(seq) if seq.shape[1] > 0 else None
            x = torch.cat([bos, emb], dim=1) if emb is not None else bos
            x = x + self.pos[:g + 1].unsqueeze(0)
            x = self.dec(x, mem, tgt_mask=self.causal[:g + 1, :g + 1].to(x.dtype))
            logits = self.head(self.norm(x))[:, -1]
            nxt = logits.argmax(-1)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
        return seq


class FixedMem:
    def __init__(self, khat, vhat):
        self.khat, self.vhat = khat, vhat

    def reconstruct(self, k, v):
        return self.khat, self.vhat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--cs", default="2,4")
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--train-start", type=int, default=1024)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--arch", choices=["ar", "par"], default="ar", help="ar=自回归小LM；par=非自回归并行解码")
    ap.add_argument("--nlayers", type=int, default=2)
    ap.add_argument("--nheads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/reconstruction_memory_v2_L0.json")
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
    print(f"[setup] L0 token-LM  c_list={args.cs} vocab={V} G={G} d={args.d} layers={args.nlayers} steps={args.steps}", flush=True)

    # ---- 训练块：25 个 512 切片 -> 800 块，layer-0 真 K/V + 局部 token 标签
    t0 = time.perf_counter()
    kb_list, vb_list, tl_list = [], [], []
    start = args.train_start
    n_slices = (len(ids) - start) // args.T_train
    for si in range(n_slices):
        s = start + si * args.T_train
        tr = torch.tensor(ids[s:s + args.T_train], dtype=torch.long)
        _, k, v = l0_kv(cards, w0, tr)
        kb_list.append(k.reshape(nkv, args.T_train // G, G, hd).permute(1, 0, 2, 3))
        vb_list.append(v.reshape(nkv, args.T_train // G, G, hd).permute(1, 0, 2, 3))
        locs = torch.tensor([id2loc[t] for t in ids[s:s + args.T_train]], dtype=torch.long)
        tl_list.append(locs.reshape(args.T_train // G, G))
    KB = torch.cat(kb_list); VB = torch.cat(vb_list); TL = torch.cat(tl_list)
    nblocks = TL.shape[0]
    print(f"[data] {n_slices} slices -> {nblocks} blocks, layer0 K/V ready {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- 测试切片真 layer-0 K/V（分块）
    _, kte, vte = l0_kv(cards, w0, te_ids)
    nte = args.T_test // G
    kb_te = kte.reshape(nkv, nte, G, hd).permute(1, 0, 2, 3)
    vb_te = vte.reshape(nkv, nte, G, hd).permute(1, 0, 2, 3)
    tl_te = torch.tensor([id2loc[t] for t in ids[:args.T_test]], dtype=torch.long).reshape(nte, G)

    # ---- 基线
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    ppl_f, acc_f, _ = ppl_acc(lg_full, te_ids)
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    res = {"config": vars(args), "test": {"full": {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}}, "results": []}

    # ---- oracle 自检：用真 layer-0 K/V 作为“重建结果”应等价 full
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_o = forward_subset_recon(cards, te_ids, FixedMem(kte, vte), G, 0)
    ppl_o, acc_o, _ = ppl_acc(lg_o, te_ids)
    print(f"[oracle] PPL={ppl_o:.4f} acc={acc_o:.4f} (Δ={100*(ppl_o/ppl_f-1):+.3f}%) fwd={time.perf_counter()-t0:.1f}s", flush=True)
    res["test"]["oracle"] = {"ppl": ppl_o, "acc": acc_o}

    for c in [int(x) for x in args.cs.split(",")]:
        torch.manual_seed(args.seed + c)
        gen = torch.Generator().manual_seed(args.seed + c)
        model = TokenMem(nkv, c, G, hd, V, d=args.d, nheads=args.nheads, nlayers=args.nlayers, dropout=args.dropout,
                         parallel=(args.arch == "par"))
        params_n = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        t1 = time.perf_counter(); losses = []; accs = []
        for step in range(args.steps):
            idx = torch.randint(0, nblocks, (args.batch,), generator=gen)
            kb, vb, tl = KB[idx], VB[idx], TL[idx]
            opt.zero_grad(set_to_none=True)
            mem = model.mem_tokens(kb, vb)
            if args.arch == "par":
                logits = model.par_logits(mem)
            else:
                logits = model.teacher_logits(mem, tl)
            loss = F.cross_entropy(logits.reshape(-1, V), tl.reshape(-1))
            loss.backward(); opt.step()
            if step % 300 == 0 or step == args.steps - 1:
                with torch.no_grad():
                    acc = (logits.argmax(-1) == tl).float().mean().item()
                losses.append(float(loss.item())); accs.append(acc)
                print(f"  [c={c} step {step}] ce={loss.item():.4f} tf_acc={acc:.3f} elapsed={time.perf_counter()-t1:.1f}s", flush=True)
        train_s = time.perf_counter() - t1

        # ---- 测试：骨架 -> 贪心生成 -> token 准确率 -> 重算 K/V -> PPL
        model.eval()
        with torch.no_grad():
            mem_te = model.mem_tokens(kb_te, vb_te)
            t2 = time.perf_counter()
            if args.arch == "par":
                gen_loc = model.par_logits(mem_te).argmax(-1)
            else:
                gen_loc = model.generate(mem_te, G)
            gen_s = time.perf_counter() - t2
            tok_acc = (gen_loc == tl_te).float().mean().item()
            per_pos = (gen_loc == tl_te).float().mean(0).tolist()
            gen_global = torch.tensor(vocab, dtype=torch.long)[gen_loc.reshape(-1)]
            print(f"[c={c}] token_acc={tok_acc:.3f} (first 4 pos: {[round(x,2) for x in per_pos[:4]]}) gen_s={gen_s:.1f}s", flush=True)
            # 用生成 token 重算 layer-0 K/V（位置 = 0..T-1）
            _, khat, vhat = l0_kv(cards, w0, gen_global)
            t3 = time.perf_counter()
            lg = forward_subset_recon(cards, te_ids, FixedMem(khat, vhat), G, 0)
            fwd_s = time.perf_counter() - t3
        ppl, acc, _ = ppl_acc(lg, te_ids)
        item = {"arch": args.arch, "c": c, "compression": G / c, "params": params_n,
                "ce_last": losses[-1], "tf_acc_last": accs[-1], "train_s": train_s,
                "token_acc": tok_acc, "token_acc_per_pos": per_pos, "gen_s": gen_s,
                "ppl": ppl, "acc": acc, "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0, "fwd_s": fwd_s}
        res["results"].append(item)
        print(f"[tokenLM c={c} comp={G/c:4.1f}x] token_acc={tok_acc:.3f} PPL={ppl:.4f} ({item['delta_ppl_pct']:+.2f}%) "
              f"acc={acc:.4f} params={params_n} train={train_s:.1f}s fwd={fwd_s:.1f}s", flush=True)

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
