# -*- coding: utf-8 -*-
"""重复阀门测试：熵 + 重复 bigram 比例 + 最长 run 组合。"""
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
        for name, kw in [
            ("ent2.3", dict(max_entropy=2.3)),
            ("rep0.2", dict(max_repeat=0.2)),
            ("rep0.2_run3", dict(max_repeat=0.2, max_run=3)),
            ("ent2.3_rep0.2_run3", dict(max_entropy=2.3, max_repeat=0.2, max_run=3)),
            ("ent2.3_rep0.3_run4", dict(max_entropy=2.3, max_repeat=0.3, max_run=4)),
        ]:
            k_hat, v_hat = recon.reconstruct_kv(tids, **kw)
            lg = forward_subset_recon(cards, tids, FixedMem(k_hat, v_hat), 16, 0)
            ppl, acc, _ = ppl_acc(lg, tids)
            res[name] = {"ppl": ppl, "acc": acc, "fallback": recon.last_fallback,
                         "delta_pct": 100 * (ppl / ppl_f - 1)}
            print(f"[{name:20s}] PPL={ppl:.4f} acc={acc:.4f} fb={recon.last_fallback} delta={100*(ppl/ppl_f-1):+.2f}%", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"T": T, "full_ppl": ppl_f, "results": res}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
