> **2026-12-26 更新（重建式记忆 v3，最新，优先看 `HANDOVER_RECON_V3.md`）**
>
> 本文件是上一位接手者写的 GPU 期望/任务清单，仍然有效；但当前主攻线已更新为**重建式记忆 v3：用预训练 Qwen2.5-0.5B 当重建 LM**（`acn-selector/reconstruction_memory_v3_pretrained_lm.py`，支持 `--device cuda`、`--arch par|ar`、`--lora-r`、`--card-bits`、`--save-ckpt`）。
> 当前最好 **ΔPPL +2.28%**（c=4，4× 压缩；LoRA r8，600 步，12.9k 语料）；"可用"目标 **≤ +1.0%**（叠 int4 骨架卡后 ~1KB/块 = 8× vs int8 全量）。
> 接手优先级：
> 1. P0 环境 + 基线复现（原文不变）；
> 2. v3 冒烟 → **3000 步 + `data/corpus_ext.txt`**（见 `HANDOVER_RECON_V3.md` §6 P1–P2），看 held-out CE 与 ΔPPL；
> 3. 叠 int4 骨架卡（`--card-bits 4`）核对总字节账；
> 4. 再考虑 MLP LoRA、scheduled sampling、扩语料到 10M token。
> 旧 P1（v2 token LM / 检索+按需重建）作为后备路线保留。

# ACN GPU 接手期望与任务清单（EXPECTATIONS）

> 给接手同学（RTX 5060）和你的 Agent。配合 `HANDOVER.md` 阅读。

> **本次交付说明**：只发 `acn-handover.zip`（微缩版，无 1.4GB cards zip）。同学机器上有 Qwen3.5-9B，但本包目标模型是 Qwen2.5-1.5B-Instruct（结构不同，9B 在 5060 8GB 上也放不下 fp16/int8）；P0 先决定用哪种方式获得 Qwen2.5-1.5B 卡片（下载官方权重后 `export_cards_bf16.py` 生成，或之后另行传输 cards zip）。

## 0. 我们的目标（一句话）

在 RTX 5060 上把 ACN 从“离线探针 + 慢速 CPU serving”推进到**可验证的可用原型**：
先复现基线，再用 GPU 资源解决我们卡住的两个问题——**语料太小**和**全层重建未验证**。

## 1. 硬性要求（所有实验通用）

1. **必须带官方 Qwen 基线**：任何对比都同时给出
   - 官方 Qwen2.5-1.5B-Instruct bf16：PPL **18.7471** / acc **44.19%**（T=1024 文档切片）；
   - 本机 int8 卡片 full attention：PPL **18.7460** / acc **43.99%**（同切片，前向 8–10 s CPU）。
2. **必须记录资源**：峰值显存/内存（RSS）、GPU/CPU 时间、墙钟、线程数、每 token 耗时。
3. **评测切片固定**：T=1024 用 `tokens[0:1024]`，位置 `16..T-2`，目标 `i+1`；训练用 `tokens[1024:]` 的切片，**不得混入测试切片**。
4. **全层结论必须测 28 层**；单层结果只能标“单层”，不能当整机。
5. **负结果必须保留并汇报**（和正结果同等重要）。
6. **代码只推 Gitee** `craftedegg/acn-selector`；大文件（权重/卡片/语料）放网盘或 GitHub Releases，不进 Gitee。

## 2. 任务清单

### P0（0.5–1 天）环境 + 基线复现
- 装 PyTorch CUDA 12.8+（RTX 5060 是 Blackwell/sm_120，旧 cu121 不行），验证 `torch.cuda.is_available()`。
- 下载官方 Qwen2.5-1.5B-Instruct 权重，用 `export_cards_bf16.py` 导出 `cards15b_int8_official`（或直接用附带 zip）。
- 跑 `eval_cards_official.py`，复现 **PPL ≈ 18.7460 / acc ≈ 43.99%**。
- 给 `acn_infer_v3.py` / `acn_serve.py` 加 `--device cuda`，测 GPU 解码 tok/s 与显存占用（对比 CPU 的 1.4 tok/s / 2.9 GB）。
- 交付：一份结果表 + 可复现命令。

### P1（2–4 天，最高优先）扩语料 + token 级重建
- 下载 10M+ token 中文语料（魔搭/开源渠道，如中文维基、FineWeb 中文等），把训练块从 800 扩到几万~几十万。
- 用 `reconstruction_memory_v2_tokenlm.py`（并行版 `--arch par` 优先）训练更大的小 token LM，训练/测试严格分离。
- 验收目标（L0）：
  - 测试 token 重建准确率明显高于当前的 2.4–3.6%；
  - 单层替换 PPL 相对 full **≤ +1.0%**（当前 +2.18%~+3.59%）；
  - 记录训练/推理资源。
- 若 L0 达标，扩展到 L13 并复测（L13 是典型敏感层）。

### P2（2–3 天）全 28 层检索 + 重建
- 把 `retrieval_reconstruction_probe.py`（当前仅 L0，W/k 检索 + 按需重建）扩展到全部 28 层。
- 验收目标：全层 PPL **≤ full +2%**；骨架存储 **≥ 4× 小**（512 vs 2048 token 量级）；报告每查询键数与显存/耗时。
- 与同预算的 window-only、精确检索（不重建）对比，证明重建本身的价值。

### P3（1 天）把记忆/沉默接进 serving
- 给 `acn_serve.py` 增加：top-k 卡片记忆模式、沉默/状态接口（`acn0_state_silence_memory_probe.py` 的 CP95 阈值与 `s_t`）。
- 报告：覆盖率、选中错误率、每 token 延迟；对话样例。

### P4（可选）端到端训练
- 全 28 层端到端训练 summary/recon encoder（显存足够时）；与逐层蒸馏对比。

## 3. 交付格式（每次实验）

用 Markdown 表格 + JSON（放 `runs/`）：

```
| 配置 | PPL | acc | 相对 full | 显存/内存 | 时间 | 备注 |
```

并附：
- 代码 commit hash；
- 复现命令；
- 结论（正/负）与下一步建议。

## 4. 不要做 / 常见误解

- ❌ 不要把当前 ACN serving 当成“新架构”：它是同一份 Qwen2.5-1.5B 的 int8 卡片 full attention，智商 ≈ 原版。
- ❌ 不要只报 loss/MSE 不报 PPL/acc。
- ❌ 不要用单层数字冒充全层；不要改评测切片或混入训练数据。
- ❌ 不要隐藏负结果（我们已经保留了大量负结果，这是判断方向的依据）。
- ❌ 不要忽略数据量：13.9k token 是当前所有重建失败的主因。
- ❌ 不要在没有基线的情况下宣布“超越”。

## 5. 优先级总结

**P0 基线复现 → P1 扩语料重建（最关键）→ P2 全层检索+重建 → P3 serving 接入 → P4 端到端（可选）**。

时间盒：P0 半天；P1 2–4 天；P2 2–3 天；P3 1 天。每完成一个阶段发一次结果表（含基线与资源）。

