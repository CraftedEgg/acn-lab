# -*- coding: utf-8 -*-
"""LongBench v2 单文档 QA 评测共用件：官方 0shot prompt 模板 + 选项字母 logprob 打分。

- prompt 主体完全照抄官方 prompts/0shot.txt（THUDM/LongBench），末尾追加一句
  "Answer with a single letter: A, B, C, or D."，两边（官方基线 / ACN）用同一份 prompt。
- 打分方式：读最后一个位置的 logits，对 A/B/C/D 四个字母 token（含 " A" 带空格变体）
  取 logsumexp，得到四个 logprob。这样不需要生成文本，一次 forward 就有
  准确率 + margin 两个指标（20 条样本时 margin 比准确率敏感得多）。
"""
import torch

PROMPT_TMPL = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q
Choices:
(A) $CA
(B) $CB
(C) $CC
(D) $CD

Format your response as follows: "The correct answer is (insert answer here)".
Answer with a single letter: A, B, C, or D."""

# Qwen2.5 tokenizer: "A"=32 " B"=425 " C"=356 " D"=422，无空格变体 "A"=32 "B"=33 "C"=34 "D"=35
LETTER_IDS = {"A": [32, 362], "B": [33, 425], "C": [34, 356], "D": [35, 422]}


def build_prompt(item):
    return (PROMPT_TMPL
            .replace("$DOC$", item["context"].strip())
            .replace("$Q", item["question"].strip())
            .replace("$CA", item["choice_A"].strip())
            .replace("$CB", item["choice_B"].strip())
            .replace("$CC", item["choice_C"].strip())
            .replace("$CD", item["choice_D"].strip()))


def letter_logprobs(logits):
    """logits: [V] 张量 -> {"A": logp, ...}（每个字母取两变体 logsumexp）。"""
    lp = torch.log_softmax(logits.float(), dim=-1)
    out = {}
    for k, ids in LETTER_IDS.items():
        out[k] = float(torch.logsumexp(lp[torch.tensor(ids, dtype=torch.long)], dim=-1).item())
    return out


def summarize(probs, gold):
    """返回 (pred, correct, margin)；margin = logp(正确) - max(logp(其余))。"""
    pred = max(probs, key=lambda k: probs[k])
    others = [v for k, v in probs.items() if k != gold]
    return pred, pred == gold, probs[gold] - max(others)
