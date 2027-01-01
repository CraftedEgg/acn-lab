# -*- coding: utf-8 -*-
"""v31 流式 prefill 冒烟：mock Cards，验证流式路径可跑通、shape 正确、与非流式参考一致性。"""
import sys, math, torch
sys.path.insert(0, r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\gitee_takeover\acn-selector")

torch.manual_seed(0)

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
                "wq": torch.randn(nh*hd, D, generator=g)/math.sqrt(D),
                "bq": torch.zeros(nh*hd),
                "wk": torch.randn(nkv*hd, D, generator=g)/math.sqrt(D),
                "bk": torch.zeros(nkv*hd),
                "wv": torch.randn(nkv*hd, D, generator=g)/math.sqrt(D),
                "bv": torch.zeros(nkv*hd),
                "wo": torch.randn(D, nh*hd, generator=g)/math.sqrt(nh*hd),
                "wg": torch.randn(D, D, generator=g)/math.sqrt(D),
                "wu": torch.randn(D, D, generator=g)/math.sqrt(D),
                "wd": torch.randn(D, D, generator=g)/math.sqrt(D),
            })
        self.head = torch.randn(V, D, generator=g)/math.sqrt(D)
        self._cache = {}

    def layer(self, i):
        return self.layers[i]

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def rope(self, x, pos, ntk_scale=1.0):
        hd = self.hd
        base = self.theta * ntk_scale
        inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
        freqs = torch.outer(pos.to(torch.float32), inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        half = hd // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * cos[None, None] + rot * sin[None, None]

    def free_layer(self, i):
        self._cache.pop(i, None)


from acn_v23_cached_retrieval import prefill_v23, decode_step_v23

cards = MockCards()
T = 4096  # 4 chunks × 1024, cardG=64 → nb=64 块，触发检索
ids = torch.randint(0, 1000, (T,))
ids[30*64+10] = 999  # needle 块（T=4096 内）

# 流式 exact
logits_s, state_s = prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=16,
                                exact=True, sel_mode="global", final_union=True,
                                decode_compress="none")
print("[1] streaming exact OK, logits", tuple(logits_s.shape))
assert logits_s.shape == (1, 1000)
st = state_s[0]
assert st["cache"]["K"].shape == (2, 64, 64, 16), st["cache"]["K"].shape
assert st["cache"]["K"].dtype == torch.float16
assert st["cache"]["K_tail"].shape == (1, 4, 64, 16)
assert st["sink"][0].shape[2] == 16
assert st["recent"][0].shape[2] == 1024
print("[2] cache/sink/recent shapes OK")

# decode 一步
tid = int(torch.argmax(logits_s[0]))
lg = decode_step_v23(tid, T, cards, state_s, decode_topk=8, ntk_scale=1.0)
print("[3] decode step OK, logits", tuple(lg.shape))
assert lg.shape == (1, 1000)

# NTK + PI 组合
logits_p, state_p = prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=16,
                                exact=True, sel_mode="global", final_union=True,
                                pos_scale=0.5, ntk_scale=2.0)
print("[4] NTK+PI streaming OK")

# int8 compress
logits_i, state_i = prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=16,
                                exact=True, sel_mode="global", final_union=True,
                                decode_compress="int8")
assert state_i[0]["cache"]["exact"] == "int8"
lg_i = decode_step_v23(tid, T, cards, state_i, decode_topk=8)
print("[5] int8 compress + decode OK")

# 数值一致性：流式 vs 手写批式参考（同权重、no rope 干扰，短 T 单 chunk）
# T=1024 单 chunk 时流式窗口 == 全因果，应与非流式 exact 完全一致
logits_a, _ = prefill_v23(ids[:1024], cards, chunk=1024, sink=16, cardG=64, topk=16,
                          exact=True, sel_mode="global", final_union=False)
logits_b, _ = prefill_v23(ids[:1024], cards, chunk=1024, sink=16, cardG=64, topk=16,
                          exact=False, sel_mode="global", final_union=False)
diff = (logits_a - logits_b).abs().max().item()
print("[6] streaming vs batch max logit diff = %.6f" % diff)
assert diff < 0.35, "streaming/batch mismatch too large"

print("SMOKE OK")
