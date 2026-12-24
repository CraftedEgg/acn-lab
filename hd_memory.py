"""超维计算（HDC / VSA）记忆原型：bipolar 超向量 + 绑定/叠加/解绑。

完全不使用 attention / softmax / KV cache：
  - 绑定 bind(a, b) = a ⊙ b（逐位相乘，自逆：bind(bind(a,b),b)=a）
  - 叠加 superposition = 求和（写入）
  - 读取 = unbind(cue) 后在码本里做最近邻（点积 = 汉明距离）

包含：
  - random_hypervectors(n, D): ±1 随机超向量
  - project_embeddings(emb, D): 把预训练 embedding 随机投影成 ±1 超向量
  - BipolarMemory: 键值关联记忆（M = Σ k_i ⊙ v_i）
  - encode_sequence / decode_sequence: 用循环移位 ρ^i 做位置绑定
"""
from __future__ import annotations

import numpy as np


def random_hypervectors(n: int, D: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(n, D))


def project_embeddings(emb: np.ndarray, D: int, seed: int = 0) -> np.ndarray:
    """[V, d] float32 -> [V, D] int8 ±1 via random projection + sign."""
    rng = np.random.default_rng(seed)
    d = emb.shape[1]
    W = rng.standard_normal((d, D), dtype=np.float32) / np.sqrt(d)
    h = emb.astype(np.float32) @ W
    return np.where(h >= 0, np.int8(1), np.int8(-1))


def hamming_scores(cues: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """cues [n,D] ±1 int8, codebook [V,D] ±1 -> similarity scores [n,V] float32 (higher=closer)."""
    return cues.astype(np.float32) @ codebook.T.astype(np.float32)


class BipolarMemory:
    """M = Σ k_i ⊙ v_i. 读：cue ⊙ M → 与 codebook 最近邻。"""

    def __init__(self, D: int):
        self.D = D
        self.M = np.zeros(D, dtype=np.int32)

    def reset(self):
        self.M[:] = 0

    def write(self, keys: np.ndarray, values: np.ndarray, weights: np.ndarray | None = None):
        """keys/values [n,D] ±1 int8 -> 累加绑定向量。"""
        prod = keys.astype(np.int32) * values.astype(np.int32)
        if weights is not None:
            prod = prod * weights.astype(np.int32)[:, None]
        self.M += prod.sum(axis=0)

    def read_cues(self, cues: np.ndarray) -> np.ndarray:
        """cues [n,D] ±1 -> denoised value hypervectors [n,D] (not yet sign)."""
        return cues.astype(np.int32) * self.M[None, :]


def encode_sequence(token_hvecs: np.ndarray) -> np.ndarray:
    """S = Σ_i ρ^i(h_i)，ρ = np.roll(x, 1) 循环移位。"""
    D = token_hvecs.shape[1]
    S = np.zeros(D, dtype=np.int32)
    for i in range(token_hvecs.shape[0]):
        S += np.roll(token_hvecs[i].astype(np.int32), i)
    return S


def decode_sequence(S: np.ndarray, n: int) -> np.ndarray:
    """返回每个位置的去噪向量 [n,D]：ρ^{-i}(S)。"""
    D = S.shape[0]
    out = np.empty((n, D), dtype=np.int32)
    for i in range(n):
        out[i] = np.roll(S, -i)
    return out
