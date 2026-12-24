"""ACN 统一入口：按 profile 选记忆档位，跑语料前 T 个 token 的前向并报告 PPL/时间/峰值内存。

用法：
    py -3.14 acn_run.py --list
    py -3.14 acn_run.py --profile full   --T 1024
    py -3.14 acn_run.py --profile topk64 --T 1024
    py -3.14 acn_run.py --profile vsa64k --T 1024
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from acn_profiles import PROFILES, get_profile
from vsa_qwen import load_corpus, build_codebook, encode_sequence, decode_sequence, ppl_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list or args.profile is None:
        for k, p in PROFILES.items():
            print(f"[{k}] {p.title}")
            print(f"    {p.description}")
            if p.measured_ppl:
                print(f"    measured PPL: {p.measured_ppl}")
        return
    torch.set_num_threads(args.threads)
    p = get_profile(args.profile)
    t_all = time.perf_counter()

    tok, ids, uniq, remap = load_corpus()
    T = args.T
    tids = torch.tensor(ids[:T], dtype=torch.long)

    from acn_infer_v2 import Cards, forward
    cards = Cards(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8", device="cpu")

    info = {"profile": p.name, "backend": p.backend, "T": T}
    eval_ids = tids
    if p.backend == "full":
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = forward(tids, cards, None, 1.0, 1.0)
        info["forward_s"] = round(time.perf_counter() - t0, 2)
    elif p.backend == "topk":
        from acn_memory import MemConfig, memory_attention_forward
        cfg = MemConfig(block=1, recent=p.params["recent"], top_k=p.params["top_k"],
                        exact_cards=True, sink=p.params["sink"], max_cards=p.params["max_cards"])
        t0 = time.perf_counter()
        with torch.no_grad():
            logits, gap = memory_attention_forward(tids, cards, mem=cfg, return_gap=True)
        info["forward_s"] = round(time.perf_counter() - t0, 2)
        info["gap"] = gap
    elif p.backend == "vsa":
        D = p.params["D"]
        t0 = time.perf_counter()
        cb = build_codebook(uniq, D)
        seq_idx = [remap[t] for t in ids[:T]]
        S = encode_sequence(cb, seq_idx)
        t1 = time.perf_counter()
        pred = decode_sequence(S, T, cb)
        recon = torch.tensor([uniq[i] for i in pred], dtype=torch.long)
        eval_ids = recon
        t2 = time.perf_counter()
        info["token_acc"] = float((recon == tids).float().mean())
        info["encode_s"] = round(t1 - t0, 2)
        info["decode_s"] = round(t2 - t1, 2)
        with torch.no_grad():
            logits = forward(recon, cards, None, 1.0, 1.0)
        info["forward_s"] = round(time.perf_counter() - t2, 2)
    else:
        raise ValueError(p.backend)

    ppl, acc = ppl_of(logits, eval_ids)
    info.update(ppl=ppl, acc=acc, total_s=round(time.perf_counter() - t_all, 2))
    try:
        import psutil
        mi = psutil.Process().memory_info()
        info["peak_rss_mb"] = round(getattr(mi, "peak_wset", mi.rss) / 1e6, 1)
    except Exception:
        pass
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
