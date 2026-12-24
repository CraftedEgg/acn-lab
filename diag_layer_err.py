"""逐层相对误差：只替换第 l 层 attention，测本层输出与完整 attention 的相对误差。"""
import sys, torch, math
sys.path.insert(0, r"C:\Users\Student\Desktop\acn-selector")
from acn_infer_v2 import Cards
from acn_memory import MemConfig, build_cards, memory_attention

cards = Cards(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8", device="cpu")
tok = __import__("tokenizers").Tokenizer.from_file(r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
ids = tok.encode(open(r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt", encoding="utf-8").read()).ids[:512]
tids = torch.tensor(ids, dtype=torch.long); T = 512; pos = torch.arange(T)
# 用零输入隔离层间依赖：只比较同一 q/k/v 下的 attention 输出
cfg = MemConfig(block=1, recent=32, top_k=16, exact_cards=True, sink=4, max_cards=1024)
causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
for l in [0, 1, 2, 5, 13, 20, 27]:
    w = cards.layer(l)
    H = cards.embed[tids].unsqueeze(0)
    x = cards.rms(H, w["n1"])
    q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
    k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
    v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
    q, k = cards.rope(q, pos), cards.rope(k, pos)
    k = k.repeat_interleave(6, 1); v = v.repeat_interleave(6, 1)
    ck, cv, ts, rk, rv, sp = build_cards(k, v, cfg, T - cfg.recent)
    o, gap = memory_attention(q, ck, cv, ts, rk, rv, sp, cfg)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(cards.hd)
    s = s.masked_fill(causal[None, None], float("-inf"))
    o_full = torch.softmax(s, dim=-1) @ v
    rel = ((o - o_full).norm(dim=-1) / o_full.norm(dim=-1).clamp_min(1e-9)).mean().item()
    cos = torch.nn.functional.cosine_similarity(o, o_full, dim=-1).mean().item()
    print(f"L{l:02d} rel={rel:.3f} cos={cos:.3f} gap={gap.mean().item():.3f}", flush=True)
    cards.free_layer(l)
