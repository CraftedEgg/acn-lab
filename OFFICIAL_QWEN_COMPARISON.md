# 官方 Qwen2.5-1.5B-Instruct vs 我们的 int8 卡片基线：对标报告

日期：2026-12-24

## 0. 先补清楚各方是谁

| 名称 | 权重来源 | 前向实现 |
|---|---|---|
| **官方原版** | ModelScope `Qwen/Qwen2.5-1.5B-Instruct`（bf16 safetensors，3,087,467,144 B，sha256 已校验） | HuggingFace `transformers 5.27.1` `AutoModelForCausalLM` |
| **Q4_K_M fp32** | 之前用的 `lmstudio-community/Qwen2.5-1.5B-Instruct-GGUF` 的 `Q4_K_M`（社区量化） | 我们的 `eval_gguf_qwen.py`：GGUF 反量化为 fp32 后做全量 attention |
| **cards int8（full）** | 上述 GGUF 反量化后再由 `export_cards.py` 逐行 int8 量化（Q4_K_M→fp32→int8 两次量化） | `acn_infer_v2.forward`，全量 attention（我们之前的"full"基线） |

三者 tokenizer 输出完全一致（同一份 `tokenizer.json`，语料 13910 token 的前缀完全相同）。
之前表里的「原版/教师」= 第三行，**不是官方原版**，已更正 `acn_profiles.py` 的文案。

## 1. 质量对比（相同语料前缀，相同评估位置 16..T-1）

| 体系 | T=512 PPL | T=512 acc@1 | T=1024 PPL | T=1024 acc@1 |
|---|---|---|---|---|
| 官方原版（bf16 权重→fp32 计算） | **25.2747** | 41.21% | **18.7471** | 44.19% |
| 官方原版（原生 bfloat16 计算） | 25.2669 | 41.21% | 18.7679 | 44.19% |
| GGUF Q4_K_M → fp32 反量化 | 26.2643 | 41.01% | 19.5987 | 43.30% |
| **cards int8（full attention）** | 26.4791 | 40.81% | 19.7098 | 43.10% |

差值（PPL 相对官方原版）：

| 对比 | T=512 | T=1024 |
|---|---|---|
| GGUF Q4_K_M → fp32 vs 官方 | +3.92% | +4.54% |
| cards int8 vs 官方 | **+4.76%** | **+5.14%** |
| cards int8 vs GGUF Q4_K_M fp32 | +0.82% | +0.57% |

**归因：差距的大头是 Q4_K_M（约 4%），int8 二次量化只再加 0.6–0.8%。**
事先预估的量级（官方比我们低 5–10%）命中，实测为低 4.7–5.1%。

**权重层面 int8 相对 GGUF 反量化的相对 Frobenius 误差**：主要线性层 0.86–1.32%（wq/wk/wv/wo/wg/wu/wd），
embedding（4096 行样本）0.80%，bias 偏大（1.7–3.4%，但量级小）。逐层残差误差见 `runs/int8_vs_gguf_weights.json`。

## 2. 性能对比（含内存占用）

| 体系（T） | 前向耗时 | 峰值 RSS | 备注 |
|---|---|---|---|
| 官方原版 fp32 T=512 | 6.8 s | 7631 MB | 6.2GB fp32 权重常驻 |
| 官方原版 fp32 T=1024 | 13.1 s | 8648 MB | |
| 官方原版 bf16 T=512 | 23.8 s | 4612 MB | CPU bf16 慢 |
| 官方原版 bf16 T=1024 | 46.7 s | 5708 MB | |
| GGUF Q4_K_M fp32 T=512 | 21.7 s | 3512 MB | 每层临时反量化 |
| GGUF Q4_K_M fp32 T=1024 | 26.5 s | 4565 MB | |
| **cards int8 T=512** | 10.95 s | 2363.6 MB | 逐层反量化，embed fp32 |
| **cards int8 T=1024** | 18.1 s | 2428.3 MB | |

- 内存：我们的 int8 卡片路径峰值最低（~2.4 GB vs 官方 fp32 7.6–8.6 GB），
  代价是 PPL 略差 ~5%。
- 时间：不同实现/数值精度之间差异很大，仅作参考——官方 fp32（6.8/13.1 s）比我们手写 fp32 前向快；
  官方 bf16 在 CPU 上反而很慢（23.8/46.7 s）。
- 汇总：**官方原版 = 我们目前质量的上限参考；我们的 int8 卡片 = 用 ~5% PPL 换约 3 倍更低峰值内存。**

## 3. 复现

```powershell
py -3.14 C:\Users\Student\Desktop\acn-artifacts\download_official_qwen.py     # 官方 bf16 下载 + sha 校验
py -3.14 eval_official_qwen.py --lengths 512,1024 --dtype float32             # 官方原版 fp32 计算结果
py -3.14 eval_official_qwen.py --lengths 512,1024 --dtype bfloat16 --out runs/official_bf16_eval.json
py -3.14 eval_gguf_qwen.py --lengths 512,1024                                # Q4_K_M fp32 反量化
py -3.14 diag_int8_vs_gguf.py                                               # int8 权重误差
```

结果 JSON：`runs/official_qwen_eval.json`、`runs/official_bf16_eval.json`、`runs/gguf_fp32_eval.json`、`runs/int8_vs_gguf_weights.json`

## 4. 官方 bf16 直出 int8 卡片（已做，补回差距）

新增 `export_cards_bf16.py`：从官方 `model.safetensors`（bf16）直接做逐行 int8 量化，
输出 `cards15b_int8_official/`（1.55 GB，格式与 cards15b_int8 完全相同），**绕开 Q4_K_M**。

| 体系 | T=512 PPL | T=1024 PPL |
|---|---|---|
| 官方 bf16（fp32 计算） | 25.2747 | 18.7471 |
| 旧：Q4_K_M→int8（cards15b_int8） | 26.4791 | 19.7098 |
| **新：官方 bf16→int8（cards15b_int8_official）** | **25.3383** | **18.7460** |
| 新 vs 官方 | +0.25% | −0.01% |

int8 相对 bf16（fp32）的权重误差：L00 的 wq 1.15%、wg 0.88%、wu 0.86%、wd 1.03%（和旧卡片的 int8 步同量级）。
耗时（独立进程）：T=512 9.0s，T=1024 15.5s；峰值 RSS：T=512 2374 MB，T=1024 3219 MB
（同一脚本下旧卡 T=1024 为 3218 MB，两者一致；与之前 vsa_perf 中 2428 MB 的差异来自测量/分配器波动）。

**结论：把权重源换成官方 bf16 之后，int8 卡片几乎完全追平官方原版（差 ≤0.25%）。**
复现：`py -3.14 export_cards_bf16.py` → `py -3.14 eval_cards_official.py --T 1024`

## 5. 后续

- VSA 接入的对比数字（19.71 @1024）是相对旧 cards int8 full-attention；相对官方原版是 +5.14%。
  新卡片的 full-attention 是 18.746 @1024，已与官方一致。
