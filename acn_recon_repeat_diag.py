# -*- coding: utf-8 -*-
"""重建崩坏诊断：块平均熵 vs 重复度（重复 n-gram / distinct-2 / 最长连续重复）。"""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from acn_recon import ReconEngine
from reconstruction_memory_probe import forward_subset_recon
from reconstruction_memory_v2_tokenlm import FixedMem
from summary_card_all_layers_probe import ppl_acc


def repeat_stats(ids):
    n = len(ids)
    if n < 2:
        return {"distinct2": 1.0, "repeat_ngram": 0.0, "max_run": 1}
    bigr = [tuple(ids[i:i + 2]) for i in range(n - 1)]
    distinct2 = len(set(bigr)) / len(bigr)
    repeat_ngram = 1.0 - distinct2
    max_run = 1
    cur = 1
    for i in range(1, n):
        if ids[i] == ids[i - 1]:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 1
    return {"distinct2": distinct2, "repeat_ngram": repeat_ngram, "max_run": max_run}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--ckpt",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-recon-local\v14\runs\checkpoints\v14_wiki2m_c4.pt")
    ap.add_argument("--small-model",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\runs\ms_cache\Qwen\Qwen2___5-0___5B")
    ap.add_argument("--corpus",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-recon-local\v14\acn-selector\data\corpus_wiki2m.txt")
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = Tokenizer.from_file(args.tokenizer)
    cards = Cards(args.cards, device="cpu", dtype=torch.float32)
    recon = ReconEngine(cards, tok, args.ckpt, args.small_model, args.corpus)
    text = Path(args.corpus).read_text(encoding="utf-8")
    ids = tok.encode(text).ids[:args.T]
    T = len(ids) // 16 * 16
    ids = ids[:T]
    tids = torch.tensor(ids, dtype=torch.long)

    rid, ent = recon.reconstruct_ids(tids, return_entropy=True)
    rid_l = rid.tolist()
    rows = []
    for b in range(T // 16):
        chunk = rid_l[b * 16:(b + 1) * 16]
        rs = repeat_stats(chunk)
        e = float(ent[b * 16:(b + 1) * 16].mean())
        rows.append({"block": b, "entropy": e, "distinct2": rs["distinct2"],
                     "repeat_ngram": rs["repeat_ngram"], "max_run": rs["max_run"],
                     "text": tok.decode(chunk)})
    print("block  entropy  distinct2  repeat  maxrun  text")
    for r in rows:
        print(f"{r['block']:5d}  {r['entropy']:7.2f}  {r['distinct2']:9.2f}  {r['repeat_ngram']:6.2f}  {r['max_run']:6d}  {r['text'][:60]!r}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
