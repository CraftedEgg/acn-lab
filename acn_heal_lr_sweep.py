# -*- coding: utf-8 -*-
"""本地 healing 学习率扫描：确认 KL 蒸馏到底能不能把 ΔPPL 拉下来。

流程：
  1) 训练 v4 L0 c=8（普通线性 AE，2000 步，batch 256）
  2) 固定 8 个训练窗口 (T=64) + 1 个 eval 切片 (T=256)
  3) 对 lr ∈ {0, 1e-5, 5e-5, 2e-4, 5e-4, 2e-3}：克隆模型跑 16 个 heal 步
     （每步用固定窗口循环，loss=KL(p_exact||p_recon)），记录 eval 切片上的 KL 与 ΔPPL

用法：py -3.12 acn_heal_lr_sweep.py --threads 8
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward as full_forward
from reconstruction_memory_probe import forward_subset_recon
from summary_card_all_layers_probe import ppl_acc
from reconstruction_memory_v4_direct import (
    DirectRecon, BlockReconMem, build_l0_region, train_model,
    forward_multilayer_recon_grad, heal_train,
)


def kl_eval(models, cards, tids, G, device):
    """固定切片上的 KL(p_exact || p_recon) 与 ΔPPL。"""
    with torch.no_grad():
        lg_t = full_forward(tids, cards, None, 1.0, 1.0, keep_layers=True)
        p_t = torch.softmax(lg_t.float(), dim=-1)
        lg_r = forward_multilayer_recon_grad(cards, tids, models, G, keep_layers=True)
        kl = F.kl_div(torch.log_softmax(lg_r.float(), dim=-1), p_t, reduction="batchmean").item()
    ppl_t, acc_t, _ = ppl_acc(lg_t, tids)
    ppl_r, acc_r, _ = ppl_acc(lg_r, tids)
    return kl, ppl_t, ppl_r, 100 * (ppl_r / ppl_t - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--train-tokens", type=int, default=10000)
    ap.add_argument("--train-steps", type=int, default=2000)
    ap.add_argument("--eval-T", type=int, default=256)
    ap.add_argument("--heal-T", type=int, default=64)
    ap.add_argument("--heal-steps", type=int, default=16)
    ap.add_argument("--lrs", default="1e-5,5e-5,2e-4,5e-4,2e-3")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(2027)

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    cards = Cards(args.cards, device="cpu", dtype=torch.float32)
    nkv, hd, G = cards.nkv, cards.hd, 16

    ids_t = torch.tensor(ids[0:args.train_tokens], dtype=torch.long)
    KB, VB = build_l0_region(cards, ids_t, G)
    print(f"[data] {KB.shape[0]} blocks, {ids_t.numel()} tokens", flush=True)
    base, info = train_model(KB, VB, nkv, 8, G, hd, args.train_steps, 256, 1e-2, torch.device("cpu"),
                             log_every=500)
    print(f"[base] hold_rel K={info['hold_rel_k']:.4f} V={info['hold_rel_v']:.4f}", flush=True)

    # 固定切片：eval 用前 256 token；heal 窗口用 train_tokens 后段的 8 个固定窗口
    tids_eval = torch.tensor(ids[0:args.eval_T], dtype=torch.long)
    windows = []
    for i in range(8):
        s = 4096 + i * 512
        windows.append(torch.tensor(ids[s:s + args.heal_T], dtype=torch.long))
    # 预热 cache
    for l in range(cards.L):
        cards.layer(l)

    kl0, ppl_t, ppl_r0, d0 = kl_eval({0: base}, cards, tids_eval, G, torch.device("cpu"))
    print(f"[before] kl={kl0:.4f} ppl_full={ppl_t:.4f} ppl_recon={ppl_r0:.4f} delta={d0:+.2f}%", flush=True)

    out = {"base": {"kl": kl0, "ppl_full": ppl_t, "ppl_recon": ppl_r0, "delta_pct": d0,
                    "hold_rel_k": info["hold_rel_k"], "hold_rel_v": info["hold_rel_v"]},
           "sweep": {}}

    for lr in [float(x) for x in args.lrs.split(",")]:
        m = copy.deepcopy(base)
        m.eval()
        opt = torch.optim.Adam(list(m.parameters()), lr=lr)
        t0 = time.time()
        kls = []
        for step in range(args.heal_steps):
            tids = windows[step % len(windows)]
            with torch.no_grad():
                lg_t = full_forward(tids, cards, None, 1.0, 1.0, keep_layers=True)
                p_t = torch.softmax(lg_t.float(), dim=-1)
            lg_r = forward_multilayer_recon_grad(cards, tids, {0: m}, G, keep_layers=True)
            kl = F.kl_div(torch.log_softmax(lg_r.float(), dim=-1), p_t, reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            kl.backward()
            opt.step()
            kls.append(kl.item())
        kl1, ppl_t1, ppl_r1, d1 = kl_eval({0: m}, cards, tids_eval, G, torch.device("cpu"))
        out["sweep"][str(lr)] = {"kl_before": kl0, "kl_after": kl1, "train_kl_first": kls[0],
                                 "train_kl_last": kls[-1], "ppl_recon": ppl_r1, "delta_pct": d1,
                                 "sec": round(time.time() - t0, 1)}
        print(f"[lr={lr:g}] kl {kl0:.4f}->{kl1:.4f} (train {kls[0]:.3f}->{kls[-1]:.3f}) "
              f"ppl_recon={ppl_r1:.4f} delta={d1:+.2f}% ({time.time()-t0:.1f}s)", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
