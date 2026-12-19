# ACN-0 · 装配体卡片网络

实验性架构研究：把预训练 Transformer 的 FFN 权重拆成内容寻址的「概念卡片」，用 top-k 稀疏检索替代注意力式混合，配常驻标量状态和按 gap 开闭的语言出口。

- 架构规范：[ARCH_SPEC.md](ARCH_SPEC.md)
- 研究记录（本地，不随仓库分发）：`RECORD..md`
- 当前状态：阶段 0（FFN → 卡片 转换诊断）

## 目录

| 路径 | 作用 |
|---|---|
| `ARCH_SPEC.md` | ACN-0 架构定义（数据结构、方程、转化协议、验收、预算） |
| `inspect_gguf.py` | 无依赖读取 GGUF 头与张量形状 |
| `gguf_qwen.py` | Qwen2 GGUF 权重访问（按需反量化到 fp32，逐行取 embedding） |
| `stage0_ffn_diag.py` | 阶段 0：FFN→卡片检索诊断（cos 阈值稀疏化 vs 真实 FFN 输出） |
| `stage0b_oracle.py` | 阶段 0b：oracle 上界（按真实贡献选 top-f，测稀疏性天花板） |
| `stage0c_clip_metric.py` | 阶段 0c：CLIP 式可学习低秩余弦度量（STE top-k） |
| `RESULTS_stage0.md` | 阶段 0 三组实验的完整数字与结论 |
| `stage1a_word_cards.py` | 阶段 1a：真实词表下词卡片几何四项检验 |
| `RESULTS_stage1a.md` | 阶段 1a 结果（装配体可分 / 补全 / 语序 / gap 沉默） |
| `stage1b_next_token.py` | 阶段 1b：词卡片上下文 next-token 预测 + gap vs 教师 |
| `stage1c_card_ngram.py` | 阶段 1c：卡片序列记忆（n-gram 回退）next-token + gap |
| `RESULTS_stage1_next.md` | 阶段 1b/1c 结果与阶段判断 |
| `demo_output.py` · `DEMO_output.md` | 逐 token 演示：卡片系统实际输出的词 / gap / 三档动作 |
| `stage2a_attention_cards.py` | 阶段 2a：attention 权重→上下文卡片（逐层误差） |
| `stage2b_attention_e2e.py` | 阶段 2b：attention→卡片 端到端能力损失 |
| `stage2c_ffn_e2e.py` | 阶段 2c：FFN→卡片 端到端（cos vs oracle 选择） |
| `RESULTS_stage2_weight_conversion.md` | 阶段 2 权重转化总账 |

## 运行阶段 0

```bash
# 依赖：.deps 内有 gguf wheel 解包；tokenizer 放在 models/tokenizer_qwen2.5-1.5b/
$env:PYTHONPATH = ".\\.deps"
py -3.12 stage0_ffn_diag.py --seqs 8 --seq-len 64 --skip-tokens 0 --out runs/stage0_ffn_diag_512tok.json
```

诊断逻辑：每层取 FFN 输入 `x`（ffn_norm 之后），`score_j = cos(x, up_j)`，按全局分位阈值保留活跃比例 `f` 的神经元（`f=1.0` 自检 rel=0），量 `y_card` 与真实 FFN 输出的每 token 相对误差与 cosine。

## 环境（实测本机）

- Python 3.12.3 · torch 2.5.1+cpu · numpy 2.2.6 · transformers 4.44.0 · safetensors 0.4.4
- i5-12500H · 15.7 GB DDR5-4800 · 无 CUDA（CPU 路线）

## 教师模型

Qwen2.5-1.5B-Instruct（GGUF Q4_K_M）：
- `qwen2` · 28 层 · d=1536 · d_ff=8960 · SwiGLU · vocab 151936
- 概念卡数 28×8960 = 250,880；key 1536→2048 投影

## 路线

1. 阶段 0：逐层把真实 FFN 输出与卡片检索输出对比（cosine / 相对误差 / 稀疏度扫描）
2. 阶段 1：去 attention 的 ACN-0 整机（上下文卡 + 状态头）
3. 阶段 2：小规模蒸馏（≤10M 可训练参数）

## 说明

一切结论以实测数字为准；已证伪的方向与失败数据同样保留。
