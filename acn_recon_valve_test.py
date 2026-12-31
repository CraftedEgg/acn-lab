# -*- coding: utf-8 -*-
"""重建阀门（香农熵）测试：看块平均熵分布 + 不同阈值下回退块数与 PPL。"""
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
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-recon-local\ckpt2\runs\checkpoints\v11_wiki10k_mlp_c4.pt")
    ap.add_argument("--small-model",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\runs\ms_cache\Qwen\Qwen2___5-0___5B")
    ap.add_argument("--corpus", default="data/corpus_wiki200k.txt")
    ap.add_argument("--text", default="data/corpus_wiki200k.txt")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--thresholds", default="1.0,2.0,3.0,4.0")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids[args.start:args.start + args.T]
    T = len(ids) // 16 * 16
    ids = ids[:T]
    tids = torch.tensor(ids, dtype=torch.long)

    cards = Cards(args.cards, device="cpu", dtype=torch.float32)
    recon = ReconEngine(cards, tok, args.ckpt, args.small_model, args.corpus)

    # 熵分布
    _, ent = recon.reconstruct_ids(tids, return_entropy=True)
    eb = ent.reshape(-1, 16).mean(1)
    print(f"[entropy] blocks={eb.numel()} min={eb.min():.2f} med={eb.median():.2f} mean={eb.mean():.2f} max={eb.max():.2f}", flush=True)

    with torch.no_grad():
        lg_full = forward(tids, cards, None, 1.0, 1.0)
        ppl_f, acc_f, _ = ppl_acc(lg_full, tids)
        print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f}", flush=True)

    res = {"T": T, "full_ppl": ppl_f, "entropy_blocks": {"min": float(eb.min()), "median": float(eb.median()),
           "mean": float(eb.mean()), "max": float(eb.max())}, "thresholds": {}}

    with torch.no_grad():
        k_hat, v_hat = recon.reconstruct_kv(tids, max_entropy=None)
        lg = forward_subset_recon(cards, tids, FixedMem(k_hat, v_hat), 16, 0)
        ppl, acc, _ = ppl_acc(lg, tids)
        res["thresholds"]["none"] = {"ppl": ppl, "acc": acc, "fallback": recon.last_fallback,
                                     "delta_pct": 100 * (ppl / ppl_f - 1)}
        print(f"[none  ] PPL={ppl:.4f} acc={acc:.4f} fallback={recon.last_fallback} delta={100*(ppl/ppl_f-1):+.2f}%", flush=True)

        for th in [float(x) for x in args.thresholds.split(",")]:
            k_hat, v_hat = recon.reconstruct_kv(tids, max_entropy=th)
            lg = forward_subset_recon(cards, tids, FixedMem(k_hat, v_hat), 16, 0)
            ppl, acc, _ = ppl_acc(lg, tids)
            res["thresholds"][str(th)] = {"ppl": ppl, "acc": acc, "fallback": recon.last_fallback,
                                          "delta_pct": 100 * (ppl / ppl_f - 1)}
            print(f"[th={th:4.1f}] PPL={ppl:.4f} acc={acc:.4f} fallback={recon.last_fallback} delta={100*(ppl/ppl_f-1):+.2f}%", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
