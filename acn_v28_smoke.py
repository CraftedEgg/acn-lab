# -*- coding: utf-8 -*-
"""v28 冒烟：hybrid 卡（高熵精确保留 + 剩余 SVD）的 shape/精度链。"""
import sys, math, torch
sys.path.insert(0, r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\gitee_takeover\acn-selector")
from acn_v23_cached_retrieval import build_svd_cache, expand_blocks, exact_to_hybrid_cards

torch.manual_seed(0)
T, cardG, nh, nkv, hd = 32768, 64, 12, 2, 128
nb = T // cardG
vocab = 151936

k = torch.randn(1, nkv, T, hd)
v = torch.randn(1, nkv, T, hd)

# 模拟 token ids：大部分高频，少量低频（模拟 needle）
ids = torch.randint(0, 1000, (T,))  # 高频 token
# 在块 100 注入罕见 token（模拟 needle）
ids[100 * cardG + 10: 100 * cardG + 18] = 700000  # 罕见 token

# 1) exact cache
cache = build_svd_cache(k, v, nkv, nh, cardG, 4, hd, exact=True)
assert cache["exact"] is True and cache["K"].dtype == torch.float16
print("[1] exact cache OK")

# 2) hybrid 卡压缩
hybrid = exact_to_hybrid_cards(cache, ids, rank=8, keep_top=4)
assert hybrid["exact"] == "hybrid"
assert hybrid["Kp"].shape == (nkv, nb, 4, hd), hybrid["Kp"].shape
assert hybrid["Ak"].shape == (nkv, nb, 60, 8), hybrid["Ak"].shape
print("[2] hybrid cards OK Kp=%s Ak=%s comp=%.1fx" % (
    tuple(hybrid["Kp"].shape), tuple(hybrid["Ak"].shape), hybrid["compression"]))

# 3) hybrid expand
sel = [0, 100, 200]
Kh, Vh = expand_blocks(hybrid, sel, nh)
assert Kh.shape == (1, nkv, 3 * cardG, hd), Kh.shape
print("[3] hybrid expand OK shape=" + str(tuple(Kh.shape)))

# 4) 精度：块 100（含 needle token）展开 vs 原块
k_orig = k[0].reshape(nkv, nb, cardG, hd)[:, 100].float()
# hybrid 展开块 100 = 精确 4 token + SVD 60 token
# sel=[0,100,200]，块 100 是第二个
k_hyb = Kh[0, :, cardG:2*cardG, :].float()
rel = ((k_orig - k_hyb).norm() / k_orig.norm()).item()
print("[4] hybrid block 100 (needle) rel err = %.5f" % rel)

# 对比纯 SVD r8
from acn_v23_cached_retrieval import exact_to_svd_cards
svd8 = exact_to_svd_cards(cache, 8)
Ks, Vs = expand_blocks(svd8, [100], nh)
k_svd = Ks[0, :, :, :].float()
rel_svd = ((k_orig - k_svd).norm() / k_orig.norm()).item()
print("[4b] plain SVD r8 block 100 (needle) rel err = %.5f" % rel_svd)

# 5) 精确 token 检查：needle token（position 10-17 in block 100）是否被保留
# hybrid 选的是 top-4 高熵 token，needle token（700000）熵很高，应该被选中
# 检查块 100 的精确部分是否包含了 needle 位置的 K
k_needle_orig = k_orig[:, 10:18, :]  # needle 的 8 个 token
# 精确部分是 4 个 token（keep_top=4），位置取决于哪些被选中
# 只检查：精确部分的 K 应该跟原块对应位置完全一致
kp_blk = hybrid["Kp"][:, 100, :, :].float()  # [nkv, 4, hd]
# 这 4 个 token 应该在原块的某 4 个位置
matched = 0
for i in range(4):
    for j in range(cardG):
        if torch.allclose(kp_blk[:, i, :], k_orig[:, j, :], atol=1e-3):
            matched += 1
            break
print("[5] hybrid precise tokens matched to original: %d/4" % matched)

# 6) 精度对比总结
print("\n=== 精度对比（块 100，含 needle）===")
print("  plain SVD r8:  rel err = %.5f" % rel_svd)
print("  hybrid r8 k4:  rel err = %.5f (精确保留 top-4 高熵 token)" % rel)
print("  improvement:   %.2fx" % (rel_svd / max(rel, 1e-8)))

print("\nSMOKE OK")
