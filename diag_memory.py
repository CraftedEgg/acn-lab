"""逐层诊断：把每一层 attention 替换成不同实现，观察 PPL 退化从哪一层开始。"""
from __future__ import annotations
import math, sys
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
sys.path.insert(0, r"C:\Users\Student\Desktop\acn-selector")
from acn_infer_v2 import Cards
from acn_memory import MemConfig, build_cards, memory_attention

def run(ids, cards, mode, target_layer, cfg):
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
        if l != target_layer:
            s = (q @ k.transpose(-1, -2)) / math.sqrt(cards.hd)
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=H.device), diagonal=1)
            s = s.masked_fill(causal[None, None], float("-inf"))
            s = s.masked_fill(~torch.isfinite(s), 0.0)
            o = torch.softmax(s, dim=-1) @ v
        else:
            if mode == "recent_only":
                s = (q @ k.transpose(-1, -2)) / math.sqrt(cards.hd)
                causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=H.device), diagonal=1)
                s = s.masked_fill(causal[None, None], float("-inf"))
                pos_rec = torch.arange(T)
                s = s.masked_fill(pos_rec[None, None, None, :] < T - cfg.recent, float("-inf"))
                s = s.masked_fill(~torch.isfinite(s), 0.0)
                o = torch.softmax(s, dim=-1) @ v
            elif mode == "card_only":
                ck, cv, ts, rk, rv, sp = build_cards(k, v, cfg, T - cfg.recent)
                o, gap = memory_attention(q, ck, cv, ts, rk, rv, sp, cfg)
                # zero out recent path by replacing memory_attention output with card only
                s_card = (q @ ck.transpose(-1, -2)) / math.sqrt(cards.hd)
                s_card = s_card.masked_fill(ts[None, None, None, :] > torch.arange(T)[:, None], float("-inf"))
                valid = s_card.masked_fill(torch.isneginf(s_card), 0.0)
                K = min(cfg.top_k, s_card.shape[-1])
                sv, idx = valid.topk(K, dim=-1)
                sv = s_card.gather(-1, idx)
                sv = sv.masked_fill(torch.isneginf(sv), 0.0)
                w = torch.softmax(sv, dim=-1) * torch.isfinite(sv).to(q.dtype)
                cv_exp = cv.unsqueeze(-3).expand(1, cards.nh, T, cv.shape[-2], cards.hd)
                sel_v = torch.gather(cv_exp, -2, idx.unsqueeze(-1).expand(-1, -1, -1, -1, cards.hd))
                o = (w.unsqueeze(-1) * sel_v).sum(dim=-2)
            elif mode == "two_tier":
                ck, cv, ts, rk, rv, sp = build_cards(k, v, cfg, T - cfg.recent)
                o, gap = memory_attention(q, ck, cv, ts, rk, rv, sp, cfg)
        H = H + o.transpose(1, 2).reshape(1, T, cards.D) @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    return h @ cards.head.T

def main():
    cards = Cards(r"C:\Users\Student\Desktop\acn-selector\cards15b_int8", device="cpu")
    tok = Tokenizer.from_file(r"C:\Users\Student\Desktop\acn-artifacts\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ids = tok.encode(open(r"C:\Users\Student\Desktop\acn-selector\data\corpus.txt", encoding="utf-8").read()).ids[:512]
    tids = torch.tensor(ids, dtype=torch.long)
    eval_pos = torch.arange(16, 511); tgt = tids[eval_pos + 1]
    cfg = MemConfig(block=4, recent=32, top_k=16)
    for l in [0, 1, 2, 5, 13, 27]:
        for mode in ["recent_only", "card_only", "two_tier"]:
            with torch.no_grad():
                logits = run(tids, cards, mode, l, cfg)
            lg = logits[eval_pos].float()
            nll = F.cross_entropy(lg, tgt).item()
            print(f"L{l:02d} {mode:12s} PPL={math.exp(nll):10.2f}", flush=True)
            del logits, lg

if __name__ == "__main__":
    main()
