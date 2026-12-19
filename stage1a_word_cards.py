"""阶段 1a：真实词表下 ACN「词卡片」几何检验（Qwen2.5-1.5B token embedding）。

把 token embedding 当作卡片内容向量（经固定随机投影 D=2048，L2 归一化），在真实词表抽样
（语料内 token + 随机填充）上测四条操作化性质：
  1) 装配体可形成：近邻装配体内部平均 cos vs 全库随机对平均 cos（门限 3）
  2) 半线索补全：给定装配体的部分卡片，能否检索回缺失的中心词
  3) 语序无关 / 内容相关：打乱线索顺序不变；替换一张线索卡片会改变结果
  4) gap 沉默分桶：top1−top2 的 gap 是否能预测「检索是否正确」（对照 top1 绝对相似度）

注意：原 RECORD 的 11j–12E 代码不在本机，四条的度量在这里重新操作化，含义已标注。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--nbank", type=int, default=8192)
    ap.add_argument("--probes", type=int, default=200)
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--ks", default="8,16,32,64")
    ap.add_argument("--kc", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage1a_word_cards.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    tok = Tokenizer.from_file(args.tokenizer)
    text = Path(args.text).read_text(encoding="utf-8")
    ids_all = tok.encode(text).ids
    cnt = Counter(ids_all)
    corpus_uniq = [t for t, _ in cnt.most_common()]

    m = QwenGGUF(args.model)
    vocab_size = int(m._t["token_embd.weight"].data.shape[0])
    bank_ids = corpus_uniq[: args.nbank]
    n_corpus = len(bank_ids)
    if len(bank_ids) < args.nbank:
        used = set(bank_ids)
        pool = [i for i in range(vocab_size) if i not in used]
        rng.shuffle(pool)
        bank_ids += pool[: args.nbank - len(bank_ids)]
    N = len(bank_ids)
    print(f"[bank] vocab={vocab_size} N={N} (corpus_uniq={n_corpus}, random_fill={N - n_corpus})", flush=True)

    emb = m.rows("token_embd.weight", np.array(bank_ids, dtype=np.int64))  # [N, 1536]
    emb_n = F.normalize(emb, dim=-1)
    gen = torch.Generator().manual_seed(args.seed)
    P = torch.randn(args.dim, m.d, generator=gen) / math.sqrt(m.d)
    cards = F.normalize(emb_n @ P.T, dim=-1)  # [N, D]

    # projection fidelity (random pairs)
    ii = torch.randint(0, N, (5000,), generator=gen)
    jj = torch.randint(0, N, (5000,), generator=gen)
    cos_o = (emb_n[ii] * emb_n[jj]).sum(-1)
    cos_p = (cards[ii] * cards[jj]).sum(-1)
    proj_mae = float((cos_o - cos_p).abs().mean())

    # global pair cosine stats
    a = torch.randint(0, N, (20000,), generator=gen)
    b = torch.randint(0, N, (20000,), generator=gen)
    global_cos = (cards[a] * cards[b]).sum(-1)
    global_mean = float(global_cos.mean())
    global_std = float(global_cos.std())

    # probes: corpus tokens appearing >=2 times (semantic content), spread across frequency ranks
    probe_pool = [i for i, t in enumerate(bank_ids[:n_corpus]) if cnt[t] >= 2]
    Q = min(args.probes, len(probe_pool))
    sel = rng.choice(np.array(probe_pool), size=Q, replace=False)
    probe_idx = torch.tensor(sorted(int(x) for x in sel), dtype=torch.long)

    results = {
        "config": vars(args),
        "bank": {"N": N, "vocab": vocab_size, "corpus_uniq_used": n_corpus,
                 "global_cos_mean": global_mean, "global_cos_std": global_std},
        "projection": {"from_dim": m.d, "to_dim": args.dim, "random_pairs": 5000,
                       "cos_mae": proj_mae},
        "tests": {},
    }
    print(f"[stats] global cos mean={global_mean:+.4f} std={global_std:.4f} | proj cos MAE={proj_mae:.4f}", flush=True)

    # full similarity rows for probes: [Q, N]
    S = cards[probe_idx] @ cards.T
    S[torch.arange(Q), probe_idx] = -1e9  # exclude self

    # ---------------- Test 1: assembly separability
    ks = [int(x) for x in args.ks.split(",")]
    t1 = {}
    for K in ks:
        top = S.topk(K, dim=1).indices
        aset = torch.cat([probe_idx[:, None], top], dim=1)  # [Q, K+1]
        av = cards[aset]  # [Q, K+1, D]
        sumv = av.sum(1)
        n = K + 1
        internal = (sumv.pow(2).sum(-1) - n) / (n * (K))  # mean pairwise cos
        ratio = float(internal.mean()) / global_mean if abs(global_mean) > 1e-9 else float("inf")
        t1[str(K)] = {
            "internal_cos_mean": float(internal.mean()),
            "internal_cos_median": float(internal.median()),
            "internal_cos_min": float(internal.min()),
            "ratio_internal_over_global": ratio,
            "frac_above_3x_global": float((internal > 3 * global_mean).float().mean()),
        }
        print(f"[T1] K={K:3d} internal_cos mean={internal.mean():.4f} median={internal.median():.4f} "
              f"ratio={ratio:.2f} (>3x: {t1[str(K)]['frac_above_3x_global']*100:.1f}%)", flush=True)
    results["tests"]["assembly"] = t1

    # ---------------- Test 2: partial-cue completion
    Kc = args.kc
    topc = S.topk(Kc, dim=1).indices  # [Q, Kc]
    cardsT = cards.T.contiguous()

    def retrieve_with_mask(q, mask_ids):
        """q: [nq, D] normalized; mask_ids: [nq, m] ids to exclude; returns top1, top5, s1, gap, rank."""
        sc = q @ cardsT
        rows = torch.arange(sc.shape[0])[:, None]
        sc[rows, mask_ids] = -1e9
        top5v, top5i = sc.topk(5, dim=1)
        top1 = top5i[:, 0]
        s1 = top5v[:, 0]
        gap = top5v[:, 0] - top5v[:, 1]
        return top1, top5i, s1, gap

    def query_from(cue_ids):
        # 装配体是无序集合：先按 id 排序再求和，消除浮点求和顺序误差（语序无关的工程实现）
        cue_sorted, _ = torch.sort(cue_ids, dim=1)
        return F.normalize(cards[cue_sorted].sum(1), dim=-1)

    t2 = {"per_m": {}, "samples": []}
    for mm in [1, 2, 4, 8, Kc]:
        if mm > Kc:
            continue
        cue = topc[:, :mm]
        q = query_from(cue)
        top1, top5i, s1, gap = retrieve_with_mask(q, cue)
        correct = (top1 == probe_idx).float()
        top5hit = (top5i == probe_idx[:, None]).any(1).float()
        t2["per_m"][str(mm)] = {
            "acc1": float(correct.mean()),
            "top5": float(top5hit.mean()),
            "gap_mean": float(gap.mean()),
            "s1_mean": float(s1.mean()),
        }
        for i in range(Q):
            t2["samples"].append({"m": mm, "gap": float(gap[i]), "s1": float(s1[i]),
                                  "correct": int(correct[i])})
        print(f"[T2] m={mm:2d} acc@1={correct.mean()*100:5.1f}% top5={top5hit.mean()*100:5.1f}% "
              f"gap={gap.mean():.4f} s1={s1.mean():.4f}", flush=True)
    results["tests"]["completion"] = {k: v for k, v in t2.items() if k != "samples"}

    # leave-one-clue-out stability at full cue (m=Kc)
    loo_cues = []
    for pos in range(Kc):
        keep = [j for j in range(Kc) if j != pos]
        loo_cues.append(topc[:, keep])
    full_top1, _, full_s1, _ = retrieve_with_mask(query_from(topc), topc)
    same_pred = []
    still_correct = []
    for pos in range(Kc):
        cue = loo_cues[pos]
        q = query_from(cue)
        p1, _, _, _ = retrieve_with_mask(q, cue)
        same_pred.append(p1 == full_top1)
        still_correct.append(p1 == probe_idx)
    same_rate = float(torch.stack(same_pred).float().mean())
    still_rate = float(torch.stack(still_correct).float().mean())
    all_same_probe = float(torch.stack(same_pred).all(0).float().mean())
    results["tests"]["completion"]["loo"] = {
        "top1_unchanged_rate": same_rate,
        "still_correct_rate": still_rate,
        "per_probe_all_unchanged": all_same_probe,
    }
    print(f"[T2] LOO stability: top1 unchanged={same_rate*100:.1f}% still correct={still_rate*100:.1f}% "
          f"all-16-unchanged={all_same_probe*100:.1f}%", flush=True)

    # ---------------- Test 3: order invariance / content dependence
    m3 = min(8, Kc)
    cue3 = topc[:, :m3]
    base_q = query_from(cue3)
    base_top1, _, base_s1, base_gap = retrieve_with_mask(base_q, cue3)

    # permutations
    perm_same = 0
    perm_total = 0
    perm_max_score_diff = 0.0
    for _ in range(5):
        perm = torch.stack([torch.randperm(m3, generator=gen) for _ in range(Q)])
        cue_p = torch.gather(cue3, 1, perm)
        qp = query_from(cue_p)
        p1, _, s1p, _ = retrieve_with_mask(qp, cue_p)
        perm_same += int((p1 == base_top1).sum())
        perm_total += Q
        perm_max_score_diff = max(perm_max_score_diff, float((s1p - base_s1).abs().max()))

    # content: replace one random clue card with a random bank card (outside cue & probe)
    change_total = 0
    change_pred = 0
    change_gap_delta = []
    for _ in range(5):
        pos = torch.randint(0, m3, (Q,), generator=gen)
        rep = torch.randint(0, N, (Q,), generator=gen)
        bad = (rep == probe_idx)
        rep[bad] = (rep[bad] + 1) % N
        cue_c = cue3.clone()
        cue_c[torch.arange(Q), pos] = rep
        qc = query_from(cue_c)
        p1, _, s1c, gapc = retrieve_with_mask(qc, cue_c)
        change_total += Q
        change_pred += int((p1 != base_top1).sum())
        change_gap_delta.append((gapc - base_gap).abs())
    change_gap_delta = float(torch.cat(change_gap_delta).mean())
    results["tests"]["order_content"] = {
        "m": m3,
        "permutations": 5,
        "perm_top1_unchanged_rate": perm_same / perm_total,
        "perm_max_top1_score_diff": perm_max_score_diff,
        "replace_one_random_clue_top1_changed_rate": change_pred / change_total,
        "replace_one_gap_abs_delta_mean": change_gap_delta,
    }
    print(f"[T3] perm unchanged={perm_same / perm_total * 100:.1f}% (max score diff {perm_max_score_diff:.2e}) | "
          f"replace-1-card changed={change_pred / change_total * 100:.1f}% gapΔ={change_gap_delta:.4f}", flush=True)

    # ---------------- Test 4: gap calibration
    samples = t2["samples"]
    gaps = np.array([s["gap"] for s in samples])
    s1s = np.array([s["s1"] for s in samples])
    corr = np.array([s["correct"] for s in samples], dtype=np.float64)

    def quintile_table(vals, name):
        order = np.argsort(vals)
        rows = []
        for qi in range(5):
            idx = order[qi * len(order) // 5: (qi + 1) * len(order) // 5]
            rows.append({"bin": qi, "value_min": float(vals[idx].min()), "value_max": float(vals[idx].max()),
                         "n": int(len(idx)), "acc": float(corr[idx].mean())})
        return {"name": name, "rows": rows}

    def spearman(x, y):
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        return float(np.corrcoef(rx, ry)[0, 1])

    order = np.argsort(-gaps)
    cover = {}
    for p in (0.1, 0.2, 0.3, 0.5, 1.0):
        idx = order[: max(1, int(len(order) * p))]
        cover[str(p)] = {"n": int(len(idx)), "acc": float(corr[idx].mean())}
    t4 = {
        "n": len(samples),
        "acc_all": float(corr.mean()),
        "spearman_gap_correct": spearman(gaps, corr),
        "spearman_s1_correct": spearman(s1s, corr),
        "gap_quintiles": quintile_table(gaps, "gap"),
        "s1_quintiles": quintile_table(s1s, "s1"),
        "selective_by_gap": cover,
        "gap_mean": float(gaps.mean()), "gap_std": float(gaps.std()),
    }
    results["tests"]["gap"] = t4
    print(f"[T4] n={len(samples)} acc_all={corr.mean()*100:.1f}%  spearman(gap,correct)={t4['spearman_gap_correct']:+.3f} "
          f"spearman(s1,correct)={t4['spearman_s1_correct']:+.3f}", flush=True)
    print("[T4] gap quintiles: " + " | ".join(
        f"{r['value_min']:.4f}..{r['value_max']:.4f}->{r['acc']*100:.1f}%" for r in t4["gap_quintiles"]["rows"]))
    print("[T4] s1  quintiles: " + " | ".join(
        f"{r['value_min']:.4f}..{r['value_max']:.4f}->{r['acc']*100:.1f}%" for r in t4["s1_quintiles"]["rows"]))
    print("[T4] selective coverage: " + " | ".join(
        f"{k}: n={v['n']} acc={v['acc']*100:.1f}%" for k, v in cover.items()), flush=True)

    # ---------------- semantic eyeball preview
    preview = {}
    targets = ["鸡蛋", "大脑", "模型", "注意力", "记忆", "语言", "学习", "架构", "卡片", "状态", "神经元", "苹果"]
    for w in targets:
        tid = None
        for cand in (tok.encode(w, add_special_tokens=False).ids if True else []):
            if cand in bank_ids:
                tid = cand
                break
        if tid is None:
            continue
        bi = bank_ids.index(tid)
        sc = (cards[bi] @ cards.T)
        sc[bi] = -1e9
        top = sc.topk(8).indices.tolist()
        preview[w] = [{"id": bank_ids[j], "tok": tok.decode([bank_ids[j]]).strip(), "cos": float(sc[j])} for j in top]
    results["preview"] = preview
    for w, items in preview.items():
        print(f"[NN] {w}: " + ", ".join(f"{it['tok']}({it['cos']:.3f})" for it in items[:6]), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
