# -*- coding: utf-8 -*-
"""v26 本地冒烟：fp16 exact cache + expand_blocks + decode 按需检索的 shape/索引链。
规模效应：T=32768, cardG=64 -> nb=512 >> topk。"""
import sys, math, torch

sys.path.insert(0, r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\gitee_takeover\acn-selector")
from acn_v23_cached_retrieval import build_svd_cache, expand_blocks

torch.manual_seed(0)
T, cardG, nh, nkv, hd = 32768, 64, 12, 2, 128
nb = T // cardG
scale = 1.0 / math.sqrt(hd)
rep = nh // nkv

k = torch.randn(1, nkv, T, hd)
v = torch.randn(1, nkv, T, hd)

# 1) exact fp16 cache
cache = build_svd_cache(k, v, nkv, nh, cardG, 4, hd, exact=True)
assert cache["exact"] and cache["K"].dtype == torch.float16 and cache["K_tail"].dtype == torch.float16
assert cache["K"].shape == (nkv, nb, cardG, hd), cache["K"].shape
assert cache["K_tail"].shape == (1, nh, nb, hd), cache["K_tail"].shape
print("[1] exact fp16 cache OK", cache["K"].shape, cache["K_tail"].shape)

# 2) final-chunk union 选择 + expand（per-head topk 并集）
q = torch.randn(1, nh, 1024, hd)
rep_k = cache["K_tail"].float()[:, :, :nb]
scc = (q.float() @ rep_k.float().transpose(-1, -2)) * scale   # [1,nh,1024,nb]
score = scc[0].mean(dim=1)                                     # [nh,nb]
idx = torch.topk(score, min(128, nb), dim=-1).indices.reshape(-1)
sel = sorted({int(x) for x in idx.tolist()})
Ksel, Vsel = expand_blocks(cache, sel, nh)
assert Ksel.shape == (1, nkv, len(sel) * cardG, hd), Ksel.shape
Ksel = Ksel.repeat_interleave(rep, 1).float()
scc2 = (q @ Ksel.transpose(-1, -2)) * scale
assert scc2.shape == (1, nh, 1024, len(sel) * cardG)
print("[2] final-union expand OK sel=%d blocks (per-head 128, nb=%d)" % (len(sel), nb))

# 3) decode 按需检索：单 query per-head top-k
q1 = torch.randn(1, nh, 1, hd)
kt = cache["K_tail"].float()
scq = (q1 @ kt.transpose(-1, -2)) * scale                      # [1,nh,1,nb]
idx = torch.topk(scq[0, :, 0, :], min(16, nb), dim=-1).indices.reshape(-1)
sel_d = sorted({int(x) for x in idx.tolist()})
Kd, Vd = expand_blocks(cache, sel_d, nh)
Kd = Kd.repeat_interleave(rep, 1).float()
Vd = Vd.repeat_interleave(rep, 1).float()
assert Kd.shape == (1, nh, len(sel_d) * cardG, hd), Kd.shape
sc = q1 @ Kd.transpose(-1, -2)
assert sc.shape == (1, nh, 1, len(sel_d) * cardG)
print("[3] decode per-query retrieval OK sel=%d blocks (per-head 16)" % len(sel_d))

# 4) decode recent fp16 拼接
rk = torch.randn(1, nh, 1023, hd).half()
k_new = torch.randn(1, nkv, 1, hd).repeat_interleave(rep, 1)
rk = torch.cat([rk, k_new.half()], dim=2)
assert rk.shape == (1, nh, 1024, hd) and rk.dtype == torch.float16
print("[4] decode recent fp16 cat OK")

# 5) 精度抽查：fp16 cache 展开 vs fp32 原块
blk = 5
k_orig = k[0].reshape(nkv, nb, cardG, hd)[:, blk]
k_fp16 = cache["K"][:, blk].float()
rel = ((k_orig - k_fp16).norm() / k_orig.norm()).item()
print("[5] fp16 roundtrip rel err = %.5f" % rel)
assert rel < 1e-2

# 6) SVD 卡压缩 + expand
from acn_v23_cached_retrieval import exact_to_svd_cards
svd_cache = exact_to_svd_cards(cache, 8)
assert svd_cache["exact"] is False
assert svd_cache["Ak"].shape == (nkv, nb, cardG, 8), svd_cache["Ak"].shape
K_svd, V_svd = expand_blocks(svd_cache, [0, 5, 10], nh)
assert K_svd.shape == (1, nkv, 3 * cardG, hd), K_svd.shape
# 精度：r8 展开与原块对比
k_orig_blk = k[0].reshape(nkv, nb, cardG, hd)[:, 5].float()
k_svd_blk = K_svd[0, :, cardG:2*cardG, :].float()
rel_svd = ((k_orig_blk - k_svd_blk).norm() / k_orig_blk.norm()).item()
print("[6] SVD r8 expand OK rel err = %.5f" % rel_svd)

# 7) int8 卡压缩 + expand
from acn_v23_cached_retrieval import exact_to_int8_cards
i8_cache = exact_to_int8_cards(cache)
assert i8_cache["exact"] == "int8"
assert i8_cache["Kq"].dtype == torch.int8, i8_cache["Kq"].dtype
K_i8, V_i8 = expand_blocks(i8_cache, [0, 5, 10], nh)
assert K_i8.shape == (1, nkv, 3 * cardG, hd), K_i8.shape
k_i8_blk = K_i8[0, :, cardG:2*cardG, :].float()
rel_i8 = ((k_orig_blk - k_i8_blk).norm() / k_orig_blk.norm()).item()
print("[7] int8 expand OK rel err = %.5f" % rel_i8)

print("SMOKE OK")
