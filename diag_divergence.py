"""Exact vs memory attention: layer-wise divergence with identical prefix states."""
import sys, torch, math
sys.path.insert(0, r"C:\Users\Student\Desktop\acn-selector")
from acn_infer_v2 import Cards
from acn_memory import MemConfig, build_cards, memory_attention
import torch.nn.functional as F

cards = Cards(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8", device="cpu")
tok = __import__("tokenizers").Tokenizer.from_file(r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
ids = tok.encode(open(r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt", encoding="utf-8").read()).ids[:512]
tids = torch.tensor(ids, dtype=torch.long); T = 512; pos = torch.arange(T)
causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
cfg = MemConfig(block=1, recent=32, top_k=256, exact_cards=True, sink=4, max_cards=1024)
H_exact = cards.embed[tids].unsqueeze(0)
H_mem = H_exact.clone()
for l in range(cards.L):
    w = cards.layer(l)
    def attn_in(H):
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
        return q, k, v
    qe, ke, ve = attn_in(H_exact)
    qm, km, vm = attn_in(H_mem)
    se = (qe @ ke.transpose(-1, -2)) / math.sqrt(cards.hd)
    se = se.masked_fill(causal[None, None], float("-inf"))
    oe = torch.softmax(se, dim=-1) @ ve
    ck, cv, ts, rk, rv, sp = build_cards(km, vm, cfg, T - cfg.recent)
    om, gap = memory_attention(qm, ck, cv, ts, rk, rv, sp, cfg)
    hrel = (H_exact - H_mem).norm(dim=-1).mean().item()
    orel = ((oe - om).norm(dim=-1) / oe.norm(dim=-1).clamp_min(1e-9)).mean().item()
    print(f"L{l:02d} H_rel={hrel:.4f} o_rel={orel:.4f} gap={gap.mean().item():.3f}", flush=True)
    def ffn(H, o):
        H1 = H + o.transpose(1, 2).reshape(1, T, cards.D) @ w["wo"].T
        X = cards.rms(H1, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        return H1 + (act @ w["wd"].T).view(1, T, cards.D)
    H_exact = ffn(H_exact, oe)
    H_mem = ffn(H_mem, om)
    cards.free_layer(l)
