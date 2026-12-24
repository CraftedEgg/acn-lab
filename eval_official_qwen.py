"""官方 Qwen2.5-1.5B-Instruct（bf16 safetensors，ModelScope 官方仓库）同切片 PPL 评测。

对比对象：我们转化后的 cards15b_int8 全量 attention（= "full" profile）。
用法：
    py -3.14 eval_official_qwen.py --lengths 512,1024 --dtype float32
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OFFICIAL = r"C:\Users\Student\Desktop\acn-artifacts\models\Qwen2.5-1.5B-Instruct-official"
TEXT = r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="512,1024")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=r"C:\Users\Student\Desktop\acn-selector\runs\official_qwen_eval.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(OFFICIAL)
    text = Path(TEXT).read_text(encoding="utf-8")
    enc = tok(text, return_tensors=None, add_special_tokens=False)
    ids = enc["input_ids"]
    print(f"[tok] ids={len(ids)} first8={ids[:8]}", flush=True)

    dt = torch.float32 if args.dtype == "float32" else torch.bfloat16
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(OFFICIAL, dtype=dt, low_cpu_mem_usage=True)
    model.eval()
    t_load = time.perf_counter() - t0
    print(f"[load] dtype={args.dtype} {t_load:.1f}s", flush=True)

    res = {"model": "Qwen/Qwen2.5-1.5B-Instruct (official bf16 safetensors, ModelScope)",
           "dtype": args.dtype, "load_s": t_load, "runs": {}}

    for T in [int(x) for x in args.lengths.split(",")]:
        tids = torch.tensor(ids[:T], dtype=torch.long).unsqueeze(0)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=tids, use_cache=False)
        dt_fwd = time.perf_counter() - t0
        logits = out.logits[0].float()
        ep = torch.arange(16, T - 1)
        tgt = tids[0][ep + 1]
        nll = F.cross_entropy(logits[ep], tgt).item()
        acc = (logits[ep].argmax(-1) == tgt).float().mean().item()
        ppl = math.exp(nll)
        peak = getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e6
        res["runs"][str(T)] = {"ppl": ppl, "nll": nll, "acc": acc, "fwd_s": dt_fwd, "peak_mb": peak}
        print(f"[official {args.dtype} T={T}] PPL={ppl:.4f} acc={acc*100:.2f}% fwd={dt_fwd:.1f}s peak_rss={peak:.0f}MB", flush=True)
        del out, logits
        torch.cpu.empty_cache() if hasattr(torch.cpu, "empty_cache") else None

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
