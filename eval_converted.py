"""正式评测：int8 卡片库 + 可选 attention top-f 上下文卡片 + FFN 选择器，在留出文本上测 PPL/acc。

评测切片与 acn-lab stage1b 相同：RECORD..md tokens [6000, 6784)，评估位置 16..782（767 个位置）。
教师基线（fp32 反量化 GGUF）：acc@1=39.8% top5=64.0% PPL=24.77
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward, load_selectors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--T", type=int, default=784)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/eval_converted.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(args.tokenizer)
    ids_all = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    ids = torch.tensor(ids_all[args.start: args.start + args.T], dtype=torch.long)
    T = len(ids)
    eval_pos = torch.arange(args.W, T - 1)
    tgt = ids[eval_pos + 1]

    cards = Cards(args.cards, device="cpu")
    print(f"[eval] T={T} positions={len(eval_pos)} vocab={cards.embed.shape[0]}", flush=True)

    configs = [
        ("full", 1.0, 1.0, None),
        ("attn25", 0.25, 1.0, None),
        ("attn13", 0.13, 1.0, None),
        ("ffn_doc50", 1.0, 0.5, "runs/sel_0.5"),
        ("ffn_chat50", 1.0, 0.5, "runs/sel_chat_0.5"),
        ("both_attn25_ffnchat50", 0.25, 0.5, "runs/sel_chat_0.5"),
        ("both_attn13_ffnchat50", 0.13, 0.5, "runs/sel_chat_0.5"),
    ]
    res = {"config": vars(args), "teacher_fp32_reference": {"acc@1": 0.3977, "top5": 0.6402, "ppl": 24.7739},
           "settings": {}}
    for name, af, sp, sel_dir in configs:
        t0 = time.time()
        sels = load_selectors(sel_dir, "cpu", cards.dtype) if sel_dir else None
        with torch.no_grad():
            logits = forward(ids, cards, sels, sp, af)  # [T, V]
        lg = logits[eval_pos].float()
        nll = F.cross_entropy(lg, tgt).item()
        top1 = (lg.argmax(-1) == tgt).float().mean().item()
        top5 = (lg.topk(5, dim=-1).indices == tgt[:, None]).any(1).float().mean().item()
        st = {"attn_f": af, "sparsity": sp, "sel_dir": sel_dir,
              "acc1": top1, "top5": top5, "nll": nll, "ppl": float(torch.exp(torch.tensor(nll)))}
        res["settings"][name] = st
        print(f"[{name}] attn_f={af} sparsity={sp} -> acc@1={top1*100:.1f}% top5={top5*100:.1f}% "
              f"NLL={nll:.3f} PPL={st['ppl']:.2f} ({time.time()-t0:.1f}s)", flush=True)
        del logits, lg, sels

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
