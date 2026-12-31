# -*- coding: utf-8 -*-
"""快速冒烟：acn_serve 的 recon 路径（prefill 用重建 layer-0 K/V）。"""
import time
import torch
from tokenizers import Tokenizer

from acn_infer_v2 import Cards
from acn_recon import ReconEngine
from acn_serve import Engine

CKPT = r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-recon-local\ckpt2\runs\checkpoints\v11_wiki10k_mlp_c4.pt"
SMALL = r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\runs\ms_cache\Qwen\Qwen2___5-0___5B"
TOK = r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json"
CORPUS = "data/corpus_wiki200k.txt"

t0 = time.time()
torch.set_num_threads(8)
tok = Tokenizer.from_file(TOK)
cards = Cards("cards15b_int8_official", device="cpu")
recon = ReconEngine(cards, tok, CKPT, SMALL, CORPUS)
print(f"[load] {time.time()-t0:.1f}s", flush=True)

eng = Engine(cards, tok, max_context=256, max_new=16, recon=recon)
msgs = [{"role": "user", "content": "用一句话介绍昭通机场。"}]
parts = []
for kind, payload in eng.generate(msgs, max_tokens=8, temperature=0.0):
    if kind == "text":
        parts.append(payload)
    else:
        print("[finish]", payload, flush=True)
print("[out]", "".join(parts), flush=True)
print(f"[total] {time.time()-t0:.1f}s", flush=True)
