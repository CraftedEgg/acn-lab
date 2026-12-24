"""ACN 记忆档位（memory profiles）：把「质量 vs 性能」的选择显式化，供用户按需切换。

三个后端的实验状态（Qwen2.5-1.5B int8 卡片库，语料 data/corpus.txt）：
  - full    原版全量 attention：质量基线，无额外记忆开销
  - topk    上下文卡 top-k 检索（acn_memory.py）：top_k=64 时 1024 token PPL 19.93
  - vsa     超维记忆压缩（vsa_qwen.py）：上下文压进单个 D 维超向量再重建

用法：
    from acn_profiles import PROFILES, get_profile
    p = get_profile("vsa64k")
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Profile:
    name: str
    backend: str                 # "full" | "topk" | "vsa"
    title: str
    description: str
    params: dict = field(default_factory=dict)
    # 已测指标（来自 runs/ 下 JSON，温度=0 前向，语料前缀）
    measured_ppl: dict = field(default_factory=dict)     # {T: ppl}
    measured_peak_rss_mb: dict = field(default_factory=dict)  # {T: mb}


PROFILES: dict[str, Profile] = {
    "full": Profile(
        name="full", backend="full",
        title="全量 attention 基线（Q4_K_M→int8 卡片权重，非官方原版）",
        description="用同一份 int8 卡片权重做完整 attention；这是同权重教师基线，不是官方 bf16 原版。"
                    "官方 bf16 实测比它低 4.7–5.1% PPL（见 OFFICIAL_QWEN_COMPARISON.md）。",
        measured_ppl={"512": 26.48, "1024": 19.71, "2048": 19.01, "4096": 15.42},
        measured_peak_rss_mb={"512": 2363.6, "1024": 2428.3},
    ),
    "topk64": Profile(
        name="topk64", backend="topk",
        title="上下文卡 top-k 检索（K=64）",
        description="近期 32 token 精确窗口 + 从候选 token 卡中 top-k=64 内容寻址检索；质量近无损。",
        params={"top_k": 64, "recent": 32, "sink": 4, "max_cards": 4096},
        measured_ppl={"512": 26.49, "1024": 19.93, "2048": 19.67},
    ),
    "topk16": Profile(
        name="topk16", backend="topk",
        title="上下文卡 top-k 检索（K=16，更省）",
        description="K=16 检索预算更小，512 token PPL 28.55（比全量 26.48 差 8%）。",
        params={"top_k": 16, "recent": 32, "sink": 4, "max_cards": 4096},
        measured_ppl={"512": 28.55},
    ),
    "vsa32k": Profile(
        name="vsa32k", backend="vsa",
        title="超维记忆压缩（D=32768，1 个超向量）",
        description="上下文 token 序列 → 单个 32768 维 ±1 超向量（128KB int32）；重建后喂给 Qwen。"
                    "512 token 100% 无损，1024 token 97.75% 正确但 PPL +50%。",
        params={"D": 32768},
        measured_ppl={"512": 26.48, "1024": 29.66},
        measured_peak_rss_mb={"512": 2407.3, "1024": 2485.2},
    ),
    "vsa64k": Profile(
        name="vsa64k", backend="vsa",
        title="超维记忆压缩（D=65536，1 个超向量）",
        description="更高维度：1024 token 重建 100%，PPL 19.71 与全量一致；代价是码本 106MB 与解码时间。",
        params={"D": 65536},
        measured_ppl={"1024": 19.71},
        measured_peak_rss_mb={"1024": 2682.5},
    ),
}


def get_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; choices: {list(PROFILES)}")
    return PROFILES[name]


def list_profiles() -> str:
    lines = []
    for p in PROFILES.values():
        lines.append(f"{p.name:8s} | {p.backend:5s} | {p.title}")
        lines.append(f"         {p.description}")
        if p.measured_ppl:
            lines.append(f"         measured PPL: {p.measured_ppl}")
    return "\n".join(lines)


def forward_with_profile(profile_name: str, tids, cards):
    """跑一个档位的前向（实验用；VSA 需要 codebook，见 acn_run.py）。"""
    import torch
    from acn_infer_v2 import forward

    p = get_profile(profile_name)
    if p.backend == "full":
        return forward(tids, cards, None, 1.0, 1.0)
    if p.backend == "topk":
        from acn_memory import MemConfig, memory_attention_forward
        cfg = MemConfig(block=1, recent=p.params["recent"], top_k=p.params["top_k"],
                        exact_cards=True, sink=p.params["sink"], max_cards=p.params["max_cards"])
        lg, _gap = memory_attention_forward(tids, cards, mem=cfg, return_gap=True)
        return lg
    raise ValueError("for vsa backend use acn_run.py (needs tokenizer/vocab codebook)")
