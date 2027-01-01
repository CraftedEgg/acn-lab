# -*- coding: utf-8 -*-
"""对比 prefill_rebase vs 非 rebase 的数值差异（mock Cards），找 rebase 实现 bug。"""
import sys, math, torch
sys.path.insert(0, r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\gitee_takeover\acn-selector")
torch.manual_seed(0)

from acn_v23_cached_retrieval import prefill_v23

class MockCards:
    def __init__(self, V=1000, D=64, nh=4, nkv=2, hd=16, L=2, theta=10000.0):
        g = torch.Generator().manual_seed(7)
        self.V, self.D, self.nh, self.nkv, self.hd, self.L = V, D, nh, nkv, hd, L
        self.theta = theta
        self.eps = 1e-5
        self.embed = torch.randn(V, D, generator=g)
        self.out_norm = torch.ones(D)
        self.layers = []
        for l in range(L):
            self.layers.append({
                "n1": torch.ones(D), "n2": torch.ones(D),
                "wq": torch.randn(nh*hd, D, generator=g)/math.sqrt(D), "bq": torch.zeros(nh*hd),
                "wk": torch.randn(nkv*hd, D, generator=g)/math.sqrt(D), "bk": torch.zeros(nkv*hd),
                "wv": torch.randn(nkv*hd, D, generator=g)/math.sqrt(D), "bv": torch.zeros(nkv*hd),
                "wo": torch.randn(D, nh*hd, generator=g)/math.sqrt(nh*hd),
                "wg": torch.randn(D, D, generator=g)/math.sqrt(D),
                "wu": torch.randn(D, D, generator=g)/math.sqrt(D),
                "wd": torch.randn(D, D, generator=g)/math.sqrt(D),
            })
        self.head = torch.randn(V, D, generator=g)/math.sqrt(D)
        self._cache = {}
    def layer(self, i): return self.layers[i]
    def rms(self, x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w
    def rope(self, x, pos, ntk_scale=1.0, yarn_factor=1.0, yarn_mscale=None):
        hd = self.hd
        inv = 1.0 / (self.theta ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
        freqs = torch.outer(pos.to(torch.float32), inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        half = hd // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * cos[None, None] + rot * sin[None, None]
    def free_layer(self, i): self._cache.pop(i, None)

cards = MockCards()
ids = torch.randint(0, 1000, (2048,))

# topk=0：无检索，只有 local chunk + sink
a, _ = prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=0, exact=True,
                   sel_mode="global", final_union=False, prefill_rebase=False)
b, _ = prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=0, exact=True,
                   sel_mode="global", final_union=False, prefill_rebase=True)
print("T=2048 topk=0 rebase vs non-rebase max logit diff =", (a - b).abs().max().item())
print("a[:4]", a[0, :4].tolist())
print("b[:4]", b[0, :4].tolist())

# T=1024 单 chunk
ids2 = torch.randint(0, 1000, (1024,))
a2, _ = prefill_v23(ids2, cards, chunk=1024, sink=16, cardG=64, topk=0, exact=True,
                    sel_mode="global", final_union=False, prefill_rebase=False)
b2, _ = prefill_v23(ids2, cards, chunk=1024, sink=16, cardG=64, topk=0, exact=True,
                    sel_mode="global", final_union=False, prefill_rebase=True)
print("T=1024 single-chunk diff =", (a2 - b2).abs().max().item())

# decode 对比：T=1024 单 chunk，topk=0，无检索；rebase decode vs 非 rebase decode
from acn_v23_cached_retrieval import decode_step_v23
ids3 = torch.randint(0, 1000, (1024,))
_, st_a = prefill_v23(ids3, cards, chunk=1024, sink=16, cardG=64, topk=0, exact=True,
                      sel_mode="global", final_union=False, prefill_rebase=False)
_, st_b = prefill_v23(ids3, cards, chunk=1024, sink=16, cardG=64, topk=0, exact=True,
                      sel_mode="global", final_union=False, prefill_rebase=False)
tid = int(ids3[-1])
la = decode_step_v23(tid, 1024, cards, st_a, decode_topk=0, rebase=False)
lb = decode_step_v23(tid, 1024, cards, st_b, decode_topk=0, rebase=True)
print("decode T=1024 topk=0 rebase vs non-rebase max logit diff =", (la - lb).abs().max().item())
print("la[:4]", la[0, :4].tolist())
print("lb[:4]", lb[0, :4].tolist())
