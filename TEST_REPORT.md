# acn-toolkit 实测报告：acn_infer 终于吐出了回复

日期：2026-12-20 · 机器：i5-12500H / 15.7 GB / CPU-only（torch 2.5.1+cpu）
模型：Qwen2.5-1.5B-Instruct Q4_K_M（GGUF）+ tokenizer_qwen2.5-1.5b
工具包位置：`acn-toolkit/acn-toolkit/`

## 结论

`acn_infer.py` 这次**真正跑通了**：引入的 int8 卡片库 + 28 层选择器，能逐 token 生成中文回复。
交接包里写的两条“从未验证”的路径（int8 反量化、稀疏推理）都已实测。

## 实际测试

Prompt（ChatML）：

```
<|im_start|>user
你好，请用一句话介绍你自己。<|im_end|>
<|im_start|>assistant
```

| 配置 | 回复 | 生成统计 |
|---|---|---|
| 完整 FFN（sparsity=1.0，无选择器） | 「我是阿里云开发的一款超大规模语言模型，我叫通义千问。」 | 18 tok / 79.3 s |
| 稀疏 f=0.5 + 原版选择器（训练语料=SPEC 文档 2048 tok） | **24 个空白 token（失败）** | 24 tok / 135.3 s |
| 稀疏 f=0.5 + ChatML 语料重训选择器 | **「我是人工智能助手，可以帮助你解决各种问题。」** | 11 tok / 24.0 s |

三组都用同一 prompt、贪心解码（temperature=0）、max-new=24。

## 准备步骤（本机全部重做）

1. **导出卡片** `export_cards.py --dtype int8`：Qwen2.5-1.5B → `cards15b_int8/`，**1.78 GB（1.66 GiB）**，耗时 57 s。
   - `meta.json`：L=28, d=1536, d_ff=8960, heads=12, kv=2, vocab=151936, tied_embeddings=false。
   - `token_embd` → 151936×1536 int8 + 行 scale；`output.weight` 单独导出 `head`（两矩阵量化的余弦 0.9974，模型本身权重绑定）。
2. **验证 `_deq` 两条分支**（HANDOVER 要求的自检）：
   `_deq(q, {'k_scale': s}, 'k', f32).shape == [4,8]`；`_deq(q, {'scale': s}, 'embed', f32).shape == [4,8]` → 通过。
3. **训练选择器**（`stage4_train_all.py`，2048 tok，T=64，hidden 256，BCE，f=0.5，20 epochs，12 线程）：
   - 文档语料：mean recall@50% = **0.682**，327 s，28 个 `runs/sel_0.5/L*.pt`。
   - ChatML 语料：mean recall@50% = **0.698**，130 s（12 epochs），`runs/sel_chat_0.5/`。

## 失败项诊断（稀疏推理为什么一度吐空白）

- 完整 FFN 的 first-token top6：`我是 21.26 / 我 20.55 / 你好 17.29 / 很高兴 17.08 …`
- 稀疏（文档选择器）first-token top6：`\n 8.9 / A 8.79 / in 8.6 / The 8.41 / You 8.4 / 1 8.34` —— 近乎均匀，模型没崩只是选择器把有用的神经元全跳了。
- 同引擎在训练分布内（`data/corpus.txt` 前 160 token）：
  - full：NLL 3.345 / PPL 28.35 / acc 35.2%
  - sparse：NLL 4.034 / PPL 56.47 / acc 27.0%
  说明 int8 卡片 + 选择器 + 推理引擎链路是通的，弱的是**选择器在 ChatML 模板 & 对话文本上的泛化**（2048 token 的训练语料全是 SPEC 文档，没有 chat 模板和问候语）。
- 把训练语料换成 ChatML 对话（`make_chat_corpus.py` 生成，含问候/自我介绍/文档问答）后重训选择器，同一 prompt 的稀疏回复变成通顺中文。**结论：稀疏推理的质量主要受选择器训练分布支配，按目标分布重训即可。**

## 需要如实标注的限制

- 现在 `acn_infer.py` 的结构是 **“attention 原样 + FFN 选择器稀疏”**，不是 RECORD 里的完整 ACN-0（没有上下文卡、状态标量 s_t、gap 沉默出口——交接包 HANDOVER 里也承认）。
- 稀疏路径仍先算全量 `act` 再 mask，**当前代码没有实际加速**；它验证的是“只保留 top-f 神经元时质量能保住多少”。
- 生成循环无 KV cache，每步重算整段且每层从 npz 重新加载反量化；所以 0.4–1 tok/s。
- 本次只测了一个 prompt（+ 一段训练分布内文本）；ChatML 语料里含相似问候句，回复质量只代表“这条分布的样例”，不代表通用对话能力。
- 1.5B 模型比交接包里 7B 的结果弱；7B 的 6.9 GB 卡片在 16 GB 内存上能跑但更慢，本机未测。

## 产物与日志

```
acn-toolkit/acn-toolkit/
  cards15b_int8/          导出的 int8 卡片（1.66 GiB）
  runs/sel_0.5/           文档语料选择器 28 个（mean recall 0.682）
  runs/sel_chat_0.5/      ChatML 语料选择器 28 个（mean recall 0.698）
  export_cards.log / train_sel05.log / infer_base.log / infer_sparse05.log
  train_sel_chat.log / infer_sparse05_chat.log
  make_chat_corpus.py     生成 chat_corpus.txt
```

## 进阶：attention 也转成上下文卡片（acn_infer_v2.py）

在 `acn_infer_v2.py` 中新增 `--attn-f`：每个 token 每个头只保留可见历史里得分前 f 的上下文卡片（top-f），
在选中集合内做 softmax 重归一化（依据阶段 2a/2b：f=0.25 局部 rel_err 0.06、端到端 PPL 25.65 vs 24.77）。
同一 prompt、贪心、max-new=24：

| 配置 | 回复 | 统计 |
|---|---|---|
| attn-f=0.25 + FFN 全量 | 「我是来自阿里云的超大规模语言模型，我叫通义千问。」 | 18 tok / 37.8 s |
| **attn-f=0.25 + FFN 选择器 f=0.5（chat sel）** | **「你好，很高兴见到你。我是一个AI助手，可以帮你解决各种问题。有什么我能帮你解决呢？」** | 24 tok / 52.1 s |
| attn-f=0.13 + FFN 全量 | 「#1#你好，我是来自中国的一名程序员，致力于开发和维护高质量的软件解决方案。」 | 22 tok / 45.3 s |

**这一版是「两端都转过」的原型**：attention 变成 top-25% 上下文卡片检索、FFN 变成 top-50% 选择器卡片，
同一 prompt 下生成通顺回复。说明权重转化可以走通两层；仍缺 ACN-0 的状态 s_t / gap 沉默出口 / 重建式记忆。

复现：`py -3.12 acn_infer_v2.py --cards cards15b_int8 --attn-f 0.25 --sel-dir runs\sel_chat_0.5 --sparsity 0.5 --tokenizer <tokenizer.json> --prompt "<ChatML>" --max-new 24 --threads 12`
