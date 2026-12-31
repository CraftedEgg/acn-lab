# -*- coding: utf-8 -*-
"""重建阀门多切片验证：在多个语料/起点上跑 full vs recon(各阈值) 的 PPL。

用法：py -3.12 acn_recon_valve_multislice.py --T 256 --thresholds 1.0,2.0,3.0
"""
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

SLICES = [
    ("data/corpus_wiki200k.txt", 0),
    ("data/corpus_wiki200k.txt", 1024),
    ("data/corpus_wiki200k.txt", 4096),
    ("data/corpus_wiki200k.txt", 12000),
    ("data/corpus_ext.txt", 0),
    ("data/corpus_ext.txt", 1024),
    ("data/corpus.txt", 0),
]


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
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--thresholds", default="1.0,2.0,3.0")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = Tokenizer.from_file(args.tokenizer)
    cards = Cards(args.cards, device="cpu", dtype=torch.float32)
    recon = ReconEngine(cards, tok, args.ckpt, args.small_model, args.corpus)
    ths = [float(x) for x in args.thresholds.split(",")]
    out = {"T": args.T, "thresholds": ths, "slices": {}}

    for path, start in SLICES:
        text = Path(path).read_text(encoding="utf-8")
        ids = tok.encode(text).ids[start:start + args.T]
        T = len(ids) // 16 * 16
        ids = ids[:T]
        if T < 32:
            continue
        tids = torch.tensor(ids, dtype=torch.long)
        key = f"{Path(path).name}@{start}"
        with torch.no_grad():
            lg_full = forward(tids, cards, None, 1.0, 1.0)
            ppl_f, acc_f, _ = ppl_acc(lg_full, tids)
            item = {"full_ppl": ppl_f, "full_acc": acc_f, "results": {}}
            for th in ths:
                k_hat, v_hat = recon.reconstruct_kv(tids, max_entropy=th)
                lg = forward_subset_recon(cards, tids, FixedMem(k_hat, v_hat), 16, 0)
                ppl, acc, _ = ppl_acc(lg, tids)
                item["results"][str(th)] = {"ppl": ppl, "acc": acc, "fallback": recon.last_fallback,
                                            "delta_pct": 100 * (ppl / ppl_f - 1)}
            out["slices"][key] = item
            print(f"[{key:28s}] full={ppl_f:.4f} " +
                  " ".join(f"th{th}={item['results'][str(th)]['ppl']:.4f}({item['results'][str(th)]['delta_pct']:+.2f}%)" for th in ths),
                  flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
