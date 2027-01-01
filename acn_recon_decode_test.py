# -*- coding: utf-8 -*-
"""解码约束测试：argmax vs no_repeat_ngram vs repetition_penalty，对重复度与 ΔPPL 的影响。"""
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

    with torch.no_grad():
        lg_full = forward(tids, cards, None, 1.0, 1.0)
        ppl_f, acc_f, _ = ppl_acc(lg_full, tids)
        print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f}", flush=True)
        res = {}
        configs = [
            ("argmax", dict()),
            ("ngram2", dict(no_repeat_ngram=2)),
            ("ngram3", dict(no_repeat_ngram=3)),
            ("pen1.5", dict(repetition_penalty=1.5)),
            ("pen2.0", dict(repetition_penalty=2.0)),
            ("ngram2_pen1.5", dict(no_repeat_ngram=2, repetition_penalty=1.5)),
        ]
        for name, kw in configs:
            rid = recon.reconstruct_ids(tids, **kw)
            rl = rid.reshape(-1, 16).tolist()
            reps = [recon._repeat_stats(b) for b in rl]
            avg_rep = sum(r[1] for r in reps) / len(reps)
            max_run = max(r[2] for r in reps)
            txt = tok.decode(rid.tolist())
            k_hat, v_hat = recon.reconstruct_kv(tids, **kw)
            lg = forward_subset_recon(cards, tids, FixedMem(k_hat, v_hat), 16, 0)
            ppl, acc, _ = ppl_acc(lg, tids)
            res[name] = {"ppl": ppl, "acc": acc, "delta_pct": 100 * (ppl / ppl_f - 1),
                         "avg_repeat": avg_rep, "max_run": max_run, "text": txt[:100]}
            print(f"[{name:14s}] PPL={ppl:.4f} delta={100*(ppl/ppl_f-1):+.2f}% avg_repeat={avg_rep:.2f} max_run={max_run} | {txt[:70]!r}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"T": T, "full_ppl": ppl_f, "results": res}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
