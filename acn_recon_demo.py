# -*- coding: utf-8 -*-
"""ACN 重建记忆接入演示：本机卡片 Qwen + v11 recon ckpt。

做三件事：
  1. 加载 ReconEngine（PrefixEncoder + 0.5B LoRA + 受限词表 Vc）
  2. 打印一段文本的“原文 vs 重建文本”（直观看到重建器在干什么）
  3. 对比 full attention 与重建记忆（L0 K/V 换成重建版）的 PPL

用法（在 gitee_takeover/acn-selector 目录）：
  py -3.12 acn_recon_demo.py --ckpt <v11_wiki10k_c4_010000.pt> --T 256
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from acn_recon import ReconEngine
from reconstruction_memory_probe import forward_subset_recon
from reconstruction_memory_v2_tokenlm import FixedMem
from summary_card_all_layers_probe import ppl_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--ckpt",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-recon-local\ckpt\runs\checkpoints\v11_wiki10k_c4_010000.pt")
    ap.add_argument("--small-model",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\runs\ms_cache\Qwen\Qwen2___5-0___5B")
    ap.add_argument("--corpus", default="data/corpus_wiki200k.txt")
    ap.add_argument("--text", default="data/corpus_wiki200k.txt")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t_all = time.perf_counter()

    tok = Tokenizer.from_file(args.tokenizer)
    text = Path(args.text).read_text(encoding="utf-8")
    ids = tok.encode(text).ids[args.start:args.start + args.T]
    T = len(ids) // 16 * 16
    ids = ids[:T]
    tids = torch.tensor(ids, dtype=torch.long, device=args.device)
    print(f"[data] T={T} (start={args.start})", flush=True)

    cards = Cards(args.cards, device=args.device, dtype=torch.float32)
    print(f"[cards] loaded {time.perf_counter()-t_all:.1f}s", flush=True)

    t0 = time.perf_counter()
    recon = ReconEngine(cards, tok, args.ckpt, args.small_model, args.corpus, device=args.device)
    print(f"[recon] loaded {time.perf_counter()-t0:.1f}s c={recon.c} G={recon.G} Vc={recon.Vc} arch={recon.arch}", flush=True)

    # 1) 原文 vs 重建文本 + 熵（阀门依据）
    t0 = time.perf_counter()
    rid, ent = recon.reconstruct_ids(tids, return_entropy=True)
    eb = ent.reshape(-1, recon.G).mean(1)
    print(f"[recon] reconstruct {time.perf_counter()-t0:.1f}s | block entropy min={eb.min():.2f} med={eb.median():.2f} max={eb.max():.2f} (nats)", flush=True)
    print("=" * 60)
    print("[原文  ]", tok.decode(ids[:64]))
    print("[重建  ]", tok.decode(rid.tolist())[:120])
    print("=" * 60, flush=True)

    # 2) PPL：full vs recon（L0 K/V 换成重建版）
    with torch.no_grad():
        t0 = time.perf_counter()
        lg_full = forward(tids, cards, None, 1.0, 1.0)
        ppl_f, acc_f, _ = ppl_acc(lg_full, tids)
        t_full = time.perf_counter() - t0
        print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

        t0 = time.perf_counter()
        k_hat, v_hat = recon.reconstruct_kv(tids)
        lg_rec = forward_subset_recon(cards, tids, FixedMem(k_hat, v_hat), 16, 0)
        ppl_r, acc_r, _ = ppl_acc(lg_rec, tids)
        t_rec = time.perf_counter() - t0
        print(f"[recon] PPL={ppl_r:.4f} acc={acc_r:.4f} fwd={t_rec:.1f}s delta={100*(ppl_r/ppl_f-1):+.2f}%", flush=True)

    out = {"T": T, "start": args.start, "ckpt": args.ckpt, "full_ppl": ppl_f, "full_acc": acc_f,
           "recon_ppl": ppl_r, "recon_acc": acc_r, "delta_ppl_pct": 100 * (ppl_r / ppl_f - 1),
           "full_s": t_full, "recon_s": t_rec}
    if args.out:
        import json
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
