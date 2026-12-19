"""阶段 1b：词卡片做 next-token 预测 + gap 沉默出口，与教师（Qwen2.5-1.5B）对比。

协议：
  - 语料取 RECORD..md 的连续片段：前 W=16 token 作为上下文预热，之后 T=768 个位置
    在 [W, L-2] 上预测下一个 token（共 T-1 个样本）。
  - 教师：完整 Qwen2.5-1.5B 前向（28 层 + attention + LM head 分块），取 top1/top5 与 NLL。
  - 卡片预测器（无训练）：
      query = 最近 w 张词卡片（等权和 / 近因加权 β^age）求和后归一化
      score = cos(query, 词表全部 151,936 张卡片)
      top1 与 gap = s1 - s2；按 gap 决定「沉默 / 标量 / 吐词」
  - 对比：卡片 top1 准确率、top5、gap 分桶校准、选择性输出、与教师 top1 的一致率。
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF
from stage0_ffn_diag import rms_norm, rope_cache, apply_rope, lin


def build_vocab_cards(m: QwenGGUF, P: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    """全词表 token embeddings -> 归一化卡片 [V, D]（分块反量化，省内存）。"""
    V = int(m._t["token_embd.weight"].data.shape[0])
    D = P.shape[0]
    out = torch.empty(V, D, dtype=torch.float32)
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        emb = m.rows("token_embd.weight", np.arange(s, e, dtype=np.int64))
        rn = F.normalize(emb, dim=-1)
        c = rn @ P.T
        F.normalize(c, dim=-1, out=out[s:e])
        del emb, rn, c
    return out


def teacher_forward(m: QwenGGUF, seq_ids: list[int], topk_out: int = 5):
    """单序列完整教师前向，分块计算 LM head：返回 top-k 值/索引、logZ、最终隐状态。"""
    T = len(seq_ids)
    D = m.d
    nh, nkv, hd = m.n_heads, m.n_kv_heads, m.head_dim
    scale = 1.0 / math.sqrt(hd)
    tids = torch.tensor(seq_ids, dtype=torch.long)
    uniq, inv = torch.unique(tids, return_inverse=True)
    er = m.rows("token_embd.weight", uniq.numpy())
    H = er[inv].view(1, T, D).contiguous()
    del er

    cos_t, sin_t = rope_cache(T, hd, m.rope_theta)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

    for l in range(m.n_layers):
        tl = time.time()
        n1 = m.tensor(f"blk.{l}.attn_norm.weight")
        wq = m.tensor(f"blk.{l}.attn_q.weight"); bq = m.tensor(f"blk.{l}.attn_q.bias")
        wk = m.tensor(f"blk.{l}.attn_k.weight"); bk = m.tensor(f"blk.{l}.attn_k.bias")
        wv = m.tensor(f"blk.{l}.attn_v.weight"); bv = m.tensor(f"blk.{l}.attn_v.bias")
        wo = m.tensor(f"blk.{l}.attn_output.weight")
        n2 = m.tensor(f"blk.{l}.ffn_norm.weight")
        wg = m.tensor(f"blk.{l}.ffn_gate.weight")
        wu = m.tensor(f"blk.{l}.ffn_up.weight")
        wd = m.tensor(f"blk.{l}.ffn_down.weight")

        x = rms_norm(H, n1, m.eps)
        q = lin(x, wq, bq).view(1, T, nh, hd).transpose(1, 2)
        k = lin(x, wk, bk).view(1, T, nkv, hd).transpose(1, 2)
        v = lin(x, wv, bv).view(1, T, nkv, hd).transpose(1, 2)
        q = apply_rope(q, cos_t, sin_t)
        k = apply_rope(k, cos_t, sin_t)
        if nkv != nh:
            rep = nh // nkv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        att = (q @ k.transpose(-1, -2)) * scale
        att = att.masked_fill(causal[None, None], float("-inf"))
        att = torch.softmax(att, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(1, T, D)
        H = H + lin(o, wo)
        X = rms_norm(H, n2, m.eps).reshape(T, D)
        act = F.silu(X @ wg.T) * (X @ wu.T)
        H = H + (act @ wd.T).view(1, T, D)
        del n1, wq, bq, wk, bk, wv, bv, wo, n2, wg, wu, wd, x, q, k, v, att, o, X, act
        print(f"  [teacher] layer {l:02d} {time.time()-tl:.1f}s", flush=True)

    out_norm = m.tensor("output_norm.weight")
    h = rms_norm(H, out_norm, m.eps).view(T, D)

    V = int(m._t["output.weight"].data.shape[0])
    topv = torch.full((T, topk_out), float("-inf"))
    topi = torch.zeros((T, topk_out), dtype=torch.long)
    logZ = torch.full((T,), float("-inf"))
    blk = 16384
    for s in range(0, V, blk):
        e = min(V, s + blk)
        W = m.rows("output.weight", np.arange(s, e, dtype=np.int64))
        lg = h @ W.T  # [T, e-s]
        bv, bi = lg.topk(topk_out, dim=1)
        cand_v = torch.cat([topv, bv], dim=1)
        cand_i = torch.cat([topi, bi + s], dim=1)
        nv, ni = cand_v.topk(topk_out, dim=1)
        topv = nv
        topi = torch.gather(cand_i, 1, ni)
        logZ = torch.logaddexp(logZ, torch.logsumexp(lg, dim=1))
        del W, lg, bv, bi
    # target logits for NLL: 位置 j 的 logits 预测 tids[j+1]，所以用 h[:-1] 对 tids[1:]
    targets = tids[1:]
    uniq_t, inv_t = torch.unique(targets, return_inverse=True)
    Wt = m.rows("output.weight", uniq_t.numpy())  # [u, D]
    tgt_logit = (h[:-1] * Wt[inv_t]).sum(-1)
    nll = logZ[:-1] - tgt_logit
    del Wt, out_norm
    gc.collect()
    return {"topv": topv, "topi": topi, "logZ": logZ, "nll": nll, "h": h}


def card_stats(cards: torch.Tensor, Q: torch.Tensor, targets: torch.Tensor,
               exclude: torch.Tensor | None = None, chunk: int = 256, topk_out: int = 5):
    n = Q.shape[0]
    top1 = torch.empty(n, dtype=torch.long)
    topv5 = torch.empty(n, topk_out)
    topi5 = torch.empty(n, topk_out, dtype=torch.long)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sc = Q[s:e] @ cards.T  # [b, V]
        if exclude is not None:
            rows = torch.arange(e - s)[:, None]
            sc[rows, exclude[s:e]] = -1e9  # 上下文里已经在场的卡不能再被检索（否则永远命中自己）
        v, i = sc.topk(topk_out, dim=1)
        topv5[s:e] = v
        topi5[s:e] = i
        top1[s:e] = i[:, 0]
        del sc, v, i
    s1 = topv5[:, 0]
    gap = topv5[:, 0] - topv5[:, 1]
    correct = (top1 == targets).float()
    top5hit = (topi5 == targets[:, None]).any(1).float()
    return {"top1": top1, "top5": topi5, "s1": s1, "gap": gap,
            "correct": correct, "top5hit": top5hit}


def summarize(name: str, st: dict, teacher_top1: torch.Tensor | None = None):
    corr = st["correct"].numpy().astype(np.float64)
    gap = st["gap"].numpy().astype(np.float64)
    s1 = st["s1"].numpy().astype(np.float64)
    top1 = st["top1"]

    def spearman(x, y):
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        return float(np.corrcoef(rx, ry)[0, 1])

    order = np.argsort(gap)  # ascending
    qrows = []
    for qi in range(5):
        idx = order[qi * len(order) // 5:(qi + 1) * len(order) // 5]
        qrows.append({"gap_min": float(gap[idx].min()), "gap_max": float(gap[idx].max()),
                      "n": int(len(idx)), "acc": float(corr[idx].mean())})
    order_d = np.argsort(-gap)
    sel = {}
    for p in (0.1, 0.2, 0.3, 0.5, 1.0):
        idx = order_d[: max(1, int(len(order_d) * p))]
        sel[str(p)] = {"n": int(len(idx)), "acc": float(corr[idx].mean())}
    out = {
        "name": name,
        "n": int(len(corr)),
        "acc@1": float(corr.mean()),
        "top5": float(st["top5hit"].mean()),
        "gap_mean": float(gap.mean()),
        "s1_mean": float(s1.mean()),
        "spearman_gap_correct": spearman(gap, corr),
        "spearman_s1_correct": spearman(s1, corr),
        "gap_quintiles": qrows,
        "selective_by_gap": sel,
    }
    if teacher_top1 is not None:
        agree = (top1 == teacher_top1).float().mean().item()
        out["agree_with_teacher_top1"] = agree
        # among high-gap half, agreement?
        hi = torch.from_numpy(gap >= np.median(gap))
        out["agree_high_gap"] = float((top1[hi] == teacher_top1[hi]).float().mean())
        out["agree_low_gap"] = float((top1[~hi] == teacher_top1[~hi]).float().mean())
    print(f"[{name}] acc@1={out['acc@1']*100:5.1f}% top5={out['top5']*100:5.1f}% gap={out['gap_mean']:.4f} "
          f"rho(gap,correct)={out['spearman_gap_correct']:+.3f} rho(s1,correct)={out['spearman_s1_correct']:+.3f}"
          + (f" agree_teacher={out['agree_with_teacher_top1']*100:.1f}%" if teacher_top1 is not None else ""), flush=True)
    print("   gap quintiles: " + " | ".join(f"{r['gap_min']:.3f}..{r['gap_max']:.3f}->{r['acc']*100:.1f}%" for r in qrows))
    print("   selective: " + " | ".join(f"{k}:{v['n']}->{v['acc']*100:.1f}%" for k, v in sel.items()), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--T", type=int, default=768)
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage1b_next_token.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    t0 = time.time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids_all = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    seq_ids = ids_all[args.start: args.start + args.W + args.T]
    Ls = len(seq_ids)
    print(f"[data] token total={len(ids_all)} slice start={args.start} len={Ls} (W={args.W} T={args.T})", flush=True)

    m = QwenGGUF(args.model)
    res = {"config": vars(args), "data": {"len": Ls}, "teacher": {}, "cards": {}}

    # ---------------- teacher
    print("[teacher] forward ...", flush=True)
    tfr = teacher_forward(m, seq_ids)
    # eval positions i in [W, Ls-2]; target = seq[i+1]
    pos = torch.arange(args.W, Ls - 1)
    target = torch.tensor([seq_ids[i + 1] for i in pos.tolist()], dtype=torch.long)
    # teacher logits at position i predict token i+1
    tv = tfr["topv"][pos]
    ti = tfr["topi"][pos]
    t_correct = (ti[:, 0] == target).float()
    t_top5 = (ti[:, :5] == target[:, None]).any(1).float()
    nll = tfr["nll"][pos]
    res["teacher"] = {
        "n": int(len(target)), "acc@1": float(t_correct.mean()), "top5": float(t_top5.mean()),
        "nll_mean": float(nll.mean()), "ppl": float(torch.exp(nll.mean())),
    }
    print(f"[teacher] n={len(target)} acc@1={t_correct.mean()*100:.1f}% top5={t_top5.mean()*100:.1f}% "
          f"NLL={nll.mean():.3f} PPL={torch.exp(nll.mean()):.2f} ({time.time()-t0:.1f}s)", flush=True)
    teacher_top1_eval = ti[:, 0].clone()
    del tfr, tv, ti
    gc.collect()

    # ---------------- full-vocab word cards (D=2048 random projection)
    print("[cards] building full-vocab bank ...", flush=True)
    P = torch.randn(args.dim, m.d) / math.sqrt(m.d)
    cards = build_vocab_cards(m, P)
    V = cards.shape[0]
    print(f"[cards] V={V} D={args.dim} mem={cards.numel()*4/1e9:.2f} GB ({time.time()-t0:.1f}s)", flush=True)

    def make_query(window: int, beta: float | None = None):
        # cue tokens ending at position i: seq[i-window+1 .. i]
        idx = pos[:, None] + torch.arange(-window + 1, 1)[None, :]  # [n, window]
        ids = torch.tensor(seq_ids, dtype=torch.long)[idx]  # [n, window]
        vecs = cards[ids]  # [n, window, D]
        if beta is None:
            q = vecs.sum(1)
        else:
            ages = torch.arange(window - 1, -1, -1, dtype=torch.float32)  # oldest..newest
            w = (beta ** ages)[None, :, None]
            q = (vecs * w).sum(1)
        return F.normalize(q, dim=-1), ids

    variants = [("last1", 1, None), ("bag4", 4, None), ("bag8", 8, None),
                ("bag16", 16, None), ("rec16_a0.8", 16, 0.8)]
    out_cards = {}
    for name, w, beta in variants:
        ts = time.time()
        Q, ex = make_query(w, beta)
        st = card_stats(cards, Q, target, exclude=ex)
        summ = summarize(name, st, teacher_top1_eval)
        out_cards[name] = summ
        print(f"  ({name} done {time.time()-ts:.1f}s)", flush=True)
        del Q, ex, st
        gc.collect()
    res["cards"] = out_cards

    # teacher top1 in card top-5 rate
    # (recompute one variant top5 only for bag8 quickly? skip; already in summaries)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}  total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
