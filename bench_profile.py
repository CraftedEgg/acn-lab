"""逐层耗时剖析：attention / FFN / 其余各占多少，指导算力优化落点。"""
from __future__ import annotations
import math, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, r"C:\Users\Student\Desktop\acn-selector")
from acn_infer_v2 import Cards

def bench(cards, T, threads=12):
    torch.set_num_threads(threads)
    ids = torch.arange(T, dtype=torch.long)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    t_attn = t_ffn = 0.0
    for l in range(cards.L):
        w = cards.layer(l)
        H = cards.embed[ids].unsqueeze(0)
        x = cards.rms(H, w["n1"])
        t0 = time.perf_counter()
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(cards.hd)
        s = s.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(1, T, cards.D)
        o = o @ w["wo"].T
        t_attn += time.perf_counter() - t0
        X = cards.rms(H + o, w["n2"]).reshape(T, cards.D)
        t0 = time.perf_counter()
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        y = act @ w["wd"].T
        t_ffn += time.perf_counter() - t0
        cards.free_layer(l)
    print(f"T={T}: attn={t_attn:.3f}s  ffn={t_ffn:.3f}s  ffn_share={t_ffn/(t_attn+t_ffn)*100:.1f}%", flush=True)

if __name__ == "__main__":
    cards = Cards(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8", device="cpu")
    for T in [256, 512, 1024]:
        bench(cards, T)
