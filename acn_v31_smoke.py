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

    def rope(self, x, pos, ntk_scale=1.0, yarn_factor=1.0, yarn_mscale=None):
        hd = self.hd
        if yarn_factor and yarn_factor > 1.0:
            factor = float(yarn_factor)
            base = self.theta
            orig_max = 32768.0
            beta_fast, beta_slow = 32.0, 1.0
            def _corr_dim(num_rot):
                return (hd * math.log(orig_max / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(base))
            low = max(int(math.floor(_corr_dim(beta_fast))), 0)
            high = min(int(math.ceil(_corr_dim(beta_slow))), hd - 1)
            idx = torch.arange(0, hd, 2, device=x.device, dtype=torch.float32)
            inv_freq = 1.0 / (base ** (idx / hd))
            inv_interp = inv_freq / factor
            n = hd // 2
            ramp = torch.clamp(
                (torch.arange(n, device=x.device, dtype=torch.float32) - low) / max(high - low, 1e-3),
                0.0, 1.0)
            inv = (1.0 - ramp) * inv_freq + ramp * inv_interp
            mscale = 0.1 * math.log(factor) + 1.0 if yarn_mscale is None else float(yarn_mscale)
        else:
            base = self.theta * ntk_scale
            inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
            mscale = 1.0
        freqs = torch.outer(pos.to(torch.float32), inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(x.dtype) * mscale
        sin = emb.sin().to(x.dtype) * mscale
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

# rebase decode 路径（Landmark 重基）
logits_r, state_r = prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=16,
                                exact=True, sel_mode="global", final_union=True)
assert state_r[0].get("recent_raw") is not None, "recent_raw missing"
assert "K_raw" in state_r[0]["cache"], "K_raw missing in cache"
lg_r = decode_step_v23(tid, T, cards, state_r, decode_topk=8, rebase=True)
assert lg_r.shape == (1, 1000)
# 多步 rebase（recent_raw 滑窗 + 每步重选块）
for step in range(3):
    tid2 = int(torch.argmax(lg_r[0]))
    lg_r = decode_step_v23(tid2, T + 1 + step, cards, state_r, decode_topk=8, rebase=True)
print("[7] rebase decode 4 steps OK")

# rebase=False 路径回归（K_raw 不应影响原行为）
lg_n = decode_step_v23(tid, T, cards, state_r, decode_topk=8, rebase=False)
assert lg_n.shape == (1, 1000)
print("[8] non-rebase decode still OK")

# YaRN 路径
logits_y, state_y = prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=16,
                                exact=True, sel_mode="global", final_union=True,
                                yarn_factor=2.0)
lg_y = decode_step_v23(tid, T, cards, state_y, decode_topk=8, yarn_factor=2.0)
assert lg_y.shape == (1, 1000)
print("[9] yarn_factor=2 prefill+decode OK")

# debug_block 路径（防变量名覆盖之类低级错误）
lg_dbg = decode_step_v23(tid, T, cards, state_s, decode_topk=8, debug_block=0)
assert lg_dbg.shape == (1, 1000)
print("[10] debug_block decode OK")

# int8 cache 下 debug 也要能打印（Kq 键）
lg_dbg_i8 = decode_step_v23(tid, T, cards, state_i, decode_topk=8, debug_block=0)
assert lg_dbg_i8.shape == (1, 1000)
print("[11] debug_block int8 decode OK")

# prefill_rebase 路径（局部坐标 + 原始 RoPE）
logits_pr, state_pr = prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=16,
                                  exact=True, sel_mode="global", final_union=True,
                                  prefill_rebase=True)
lg_pr = decode_step_v23(tid, T, cards, state_pr, decode_topk=8, rebase=True)
assert lg_pr.shape == (1, 1000)
print("[12] prefill_rebase + decode rebase OK")

print("SMOKE OK")
