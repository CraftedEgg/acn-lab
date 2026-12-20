"""Qwen2 GGUF weight access for ACN experiments (CPU; dequantize on demand).

依赖：gguf 包（放在 acn-lab/.deps，用 PYTHONPATH 引入）。
只实现本阶段需要的接口：元数据、整张量反量化、按行反量化（embedding）。
"""
from __future__ import annotations

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize


def _to_torch(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


class QwenGGUF:
    def __init__(self, path: str):
        self.reader = GGUFReader(path)
        self._t = {t.name: t for t in self.reader.tensors}
        f = lambda k: self.reader.get_field(k).contents()
        self.arch = str(f("general.architecture"))
        self.n_layers = int(f(f"{self.arch}.block_count"))
        self.d = int(f(f"{self.arch}.embedding_length"))
        self.d_ff = int(f(f"{self.arch}.feed_forward_length"))
        self.n_heads = int(f(f"{self.arch}.attention.head_count"))
        self.n_kv_heads = int(f(f"{self.arch}.attention.head_count_kv"))
        self.context_length = int(f(f"{self.arch}.context_length"))
        self.eps = float(f(f"{self.arch}.attention.layer_norm_rms_epsilon"))
        self.rope_theta = float(f(f"{self.arch}.rope.freq_base"))
        self.head_dim = self.d // self.n_heads

    def has(self, name: str) -> bool:
        return name in self._t

    def _deq(self, t) -> np.ndarray:
        if t.tensor_type == GGMLQuantizationType.F32:
            return np.asarray(t.data, dtype=np.float32)
        return dequantize(t.data, t.tensor_type)

    def tensor(self, name: str) -> torch.Tensor:
        """Dequantize one full tensor -> float32 torch tensor (shape = [out, in] for weights)."""
        return _to_torch(self._deq(self._t[name]))

    def rows(self, name: str, idx) -> torch.Tensor:
        """Dequantize selected rows of a 2D tensor (enables small embedding lookups)."""
        t = self._t[name]
        idx = np.asarray(idx, dtype=np.int64)
        data = np.ascontiguousarray(t.data[idx])
        if t.tensor_type == GGMLQuantizationType.F32:
            out = np.asarray(data, dtype=np.float32)
        else:
            out = dequantize(data, t.tensor_type)
        return _to_torch(out)
