# ACN 研究笔记（总）：现状、结论、失败记录与优化思路库

> 写于 2026-12-24 19:42 左右（关机前留档）。目标：**提高上下文长度、降低算力/内存需求，并探索"人脑式记忆重建"**。
> 所有数字均为本机 CPU-only（Qwen2.5-1.5B-Instruct，12 线程）实测；语料 `data/corpus.txt` 前 T token，评估位置 16..T-1。

---

## 0. 一分钟摘要

1. **官方原版基线**（ModelScope `Qwen/Qwen2.5-1.5B-Instruct` bf16 safetensors，sha256 校验）：
   - T=512 PPL **25.2747**；T=1024 PPL **18.7471**（bf16 权重→fp32 计算）；acc@1 41.21% / 44.19%
2. **我们旧的 Q4_K_M→int8 卡片（cards15b_int8）**：26.4791 / 19.7098 → 比官方差 +4.8%/+5.1%；
   归因：Q4_K_M 占 ~4%（GGUF Q4_K_M fp32 反量化 26.2643/19.5987），int8 二次量化只占 0.6–0.8%。
3. **新：从官方 bf16 直出 int8（cards15b_int8_official）**：**25.3383 / 18.7460** → 与官方差 +0.25% / ~0。**差距已补回。**
4. **上下文卡 top-k 记忆层**（acn_memory.py）：质量近无损（T=1024 K=64: 19.93 vs 19.71；2048 无预算 19.67；4096 16.26），
   但 CPU 上**没有加速**（Python topk/scatter 开销），峰值内存也没降。
5. **滑动预算 M=1024**：2048 PPL 21.22（+11.6%）、4096 17.91（+16.1%）→ 这就是"下一步优化"的靶子。
6. **可学习打分头**：证伪——按注意力权重的 oracle 与 dot top-K 完全一致（无空间）；value-aware 启发式不赢；块均值压缩是表示问题。
7. **VSA/HDC 超维记忆**：证明了可行（D=65536、T=1024 重建 100%，PPL 与 full 完全一致），但延迟 +16%、峰值内存 +254MB → 目前没有性能优势。
8. **可配置档位**：`acn_profiles.py` + `acn_run.py`（full/topk64/topk16/vsa32k/vsa64k），用户可按质量-性能偏好选。

---

## 1. 数据表汇总（old cards15b_int8，除非注明 official）

### 1.1 全量 attention 基线（"full"）
| T | PPL | acc@1 | 耗时 |
|---|---|---|---|
| 256 | 33.19 | 36.4% | 6.0s |
| 512 | 26.48 | 40.8% | 6–11s（抖动） |
| 1024 | 19.71 | 43.1% | 12–18s |
| 2048 | 19.01 | 44.7% | 26–29s |
| 4096 | 15.42 | — | 70.2s |

### 1.2 上下文卡记忆层（acn_memory.py：recent=32, sink=4, exact token cards）
| T | 全量 | K=64 无预算 | K=64 预算 M=1024（滑动窗口） |
|---|---|---|---|
| 512 | 26.48 | 26.49 (+0.0%) | — |
| 1024 | 19.71 | 19.93 (+1.1%) | — |
| 2048 | 19.01 | 19.67 (+3.5%) | **21.22 (+11.6%)** |
| 4096 | 15.42 | 16.26 (+5.4%) | **17.91 (+16.1%)** |

- 512 上 K 扫描：K=16→28.55，K=64→26.49，K=128→26.43。
- 2048 的 budget_window 下 K=16 → 23.92。
- 耗时（向量化后）：512 8.4s / 1024 14.8s / 2048 35.2s / 4096 105.8s → 没有速度优势。
- 逐层耗时：FFN 占 **72–81%**（T=256/512/1024）；attention 仅 19–28%。
- 内存：peak RSS 基线 ~2.4–3.2GB（随测试脚本/分配器变动），官方 fp32 7.6–8.6GB。

### 1.3 官方原版 / GGUF / int8 卡片
| 体系 | T=512 PPL | T=1024 PPL | 耗时 512/1024 | 峰值 RSS 512/1024 |
|---|---|---|---|---|
| 官方 bf16 safetensors → fp32 计算 | 25.2747 | 18.7471 | 6.8s / 13.1s | 7631 / 8648 MB |
| 官方 bf16 原生计算 | 25.2669 | 18.7679 | 23.8s / 46.7s | 4612 / 5708 MB |
| GGUF Q4_K_M → fp32 反量化 | 26.2643 | 19.5987 | 21.7s / 26.5s | 3512 / 4565 MB |
| 旧 cards15b_int8（Q4_K_M→int8） | 26.4791 | 19.7098 | 10.95s / 18.1s | 2364 / 2428 MB |
| **新 cards15b_int8_official（bf16→int8）** | **25.3383** | **18.7460** | 9.0s / 15.5s | 2374 / 3219 MB |

- 新卡片 vs 官方：+0.25% / −0.01%。int8 权重误差 ~0.86–1.15%。
- 旧卡片相对 GGUF fp32：+0.82%/+0.57%。
- 官方模型下载：ModelScope `Qwen/Qwen2.5-1.5B-Instruct`：model.safetensors 3,087,467,144 B（sha 校验），config/tokenizer 等。
- 注意：峰值 RSS 随运行脚本不同有波动（同一旧卡 T=1024 测到 2428 与 3218 MB 两种），只做数量级比较。

### 1.4 VSA/HDC 超维记忆
- 键值关联容量（D=8192，V=1617，中心化 embedding 投影 + value role 分离）：N=128→98.4%，256→89.5%，512→62.9%，1024→23.5%。容量∝D，90% 约 D/32 条。
- 序列位置记忆（ρ^i 循环移位绑定）D=8192：n=64→100%，256→97.7%，512→75.0%，1024→29.7%。
- 噪声：cue 翻转 0/5/10/15/20/30% → 89.5/86.7/80.1/67.6/49.2/17.2%。
- **关键坑**：原始 embedding sign 投影 N=256 准确率 0% → 去均值/白化后恢复到 89.8–98.4%（与随机码持平）。
  另一个坑：key/value 共用码本会自引用干扰 → value 加独立 role 向量。
- 接入 Qwen（vsa_qwen.py）：T=512 D=32768 重建 100% → PPL 26.479 与 full 相同；
  T=1024 D=32768 重建 97.75% → PPL 29.66（+50.5%）；T=1024 D=65536 重建 100% → PPL 19.710 与 full 相同。
- 性能（D=65536，T=1024，同进程 3 次中位）：encode 0.065s，decode 2.481s（1.61/2.48/6.65），
  forward 15.36s vs orig 15.45s；总 +15.9%。峰值 RSS：2682.5 vs 2428.3（+254MB）。码本 106MB。
- VSA 单超向量大小：D=32768 int32 128KiB；D=65536 256KiB；sign 后位打包理论 4/8 KiB。
  KV cache 对比 T=1024≈58.7MB；单层 attention score 矩阵≈50.3MB。
- 结论：VSA 没省峰值内存/时间（码本+临时内存），且会因解码小错放大 PPL。

### 1.5 检索 oracle / 打分头诊断（T=1024）
- dot top-K == 按真实 attention 权重的 oracle top-K（质量、输出误差完全相同）→ 学打分头模仿 attention 权重无空间。
- value-aware：p·‖v‖≈dot；p·(v·target) 更差；贪心子集 K=64 明显更差（L20 0.69 vs 0.11；L27 2.93 vs 0.17）。
- 块均值压缩卡（B=4）即使 oracle 选块，输出相对误差仍 0.42–2.65 → 表示问题，不是排序问题；PPL ~6000。
- head 使用：336 个 head 中只有 8 个 candidate mass<0.05；292 个 >0.30 → DuoAttention 式 gates 空间小。

---

## 2. 失败/证伪记录（别再重复）

1. 块级均值压缩卡（key=块尾 K，value=块内 V 均值）→ PPL ~6000，不可用。块内 V 被平均丢信息（oracle 都救不了）。
2. 学打分头（拟合注意力权重）→ 目标饱和（Identity），无提升；value-aware 启发式也不赢。
3. 两路（近期窗口 + 远端卡）各自 softmax 再相加 → 权重和=2 放大残差流 → 必须联合 softmax。
4. `-inf` 直接填 0 做 topk → Qwen 合法 score 可到 -2045，会选错；必须用 `torch.finfo(dtype).min` 当 mask。
5. 全 -inf 行的 softmax 在 torch 2.16 出 NaN → 先填 finfo.min 再 softmax，再乘 finite mask。
6. v_all 拼接后索引偏移 bug（+len_rec）。
7. 原始 embedding 直接 sign 投影崩（各向异性）；去均值/白化才可。
8. VSA key/value 共用码本 → value=某 key 时自引用干扰，结果跳变（2.7% 到 90%）。
9. VSA 以 top-k attention 口径比：gold mass == dot topk，说明"更好排序"无空间。

## 3. 优化思路库（按主题）

### A. 预算/驱逐策略（正在做；本日最后跑的实验）
现有 `budget_window=True`：每 query 只看最近 M=1024 个 token，再 top-k=64 → 2048 +11.6%、4096 +16.1%。
想法：**attention-score 驱动的驱逐（H2O/SnapKV 式）**：
- A1 全局 importance top-M（H2O 长程重击者）oracle：T=2048 PPL **696.6**（很糟！）→ 原因：早期 query 失去自己的近期上下文（全局集合固定，早段可见集被掏空）。**这条不能直接做**。
- A2 修正：per-query allowed = sink(4) + **自己的 recent R** + 全局 HH(1024−R−4)。脚本 `diag_hh_budget_v2.py`，T=2048 测 R=32/64/128/256；本日关机时还在跑（结果写入 `runs/hh_oracle_budget_v2.json`）。
  **已出结果（19:45）：R=32 → PPL 19.717；R=64 → 19.615；R=128 → 19.681；R=256 → 19.790**（对比 FIFO 21.22、全量 19.01）。最优 R=64。
  → **H2O/SnapKV 式重击者 + 每 query 自己的近期窗口，在同样 M=1024 预算下有效，几乎追平全量！**
  下一步：把"全局 oracle importance"换成可实现的因果版本（SnapKV observation window / 流式 H2O 累积）。
  注：全局 importance 用了未来 query，是不可直接部署的 oracle，但证明方向成立。
- A3 SnapKV 式：用末尾 w 个 observation query 的注意力分数选 top-M K/V（训练-free）。可在 prefix+suffix 的 PPL/检索任务上评估。
- A4 分块分层 importance：block 级（16 token）汇总 importance 保 top blocks → 再看块内。
- A5 给 sink 之外再设"静止锚点"/mask：streaming 语义的 per-query masks。

### B. 学习式压缩记忆（中期主攻）
- B1 **learnable summary cards**：每层一个小 cross-attention/MLP 把 16 个旧 token 的 K/V 压成 2–4 张 summary cards；
  逐层蒸馏（让压缩后 attention 输出逼近 full attention 输出），可先 L13 单层验证。**这是解决块均值失败的最有希望方式**。
- B2 多向量块摘要（不学，k-means 聚类 + 多原型）；或共享 value 的 PQ 码本（vector quantization）。
- B3 low-rank KV（MLA 式 / 低秩 K,V），学投影；可以接在 int8 前。
- B4 学 gate 做 head 级预算（DuoAttention）——头部分化小（见 1.5），预期收益小。

### C. 真正减算力
- C1 FFN 真稀疏：selector（stage4_train_all 的方法）训 28 层 MLP；**真 gather 只算选中神经元**（`sparse_ffn_bench.py` 已有单层诊断；FFN 占 72–81% 时间）。
- C2 条件检索/条件计算：用近期窗口 attention mass 或 gap 决定是否做远端检索；early-exit 简单 token。
- C3 混合架构：多数层换 linear attention/SSM（Mamba/Gated DeltaNet/TTT），少数层 full attention；需重训。
- C4 内核：fused top-k attention、torch.compile、KV page/quant（KIVI）。我们 Python 手写慢，官方 transformers fp32 都更快。

### D. VSA/HDC 继续的方向（可选）
- D1 用 int8 码本做整数矩阵乘/位打包，降 decode 2.48s；用 sign(S) 位打包（8KB）。
- D2 分层/分块 VSA：每 256 token 一个超向量，减少 crosstalk；或 D 提到 131072。
- D3 把 VSA 当"外部骨架索引"（retrieve 位置/token ID），不直接替换 KV。
- D4 Hopfield 吸引子迭代重建（可对比）；稀疏分布式记忆 SDM；预测编码事件分割（surprise-gated write）——想法留存。

### E. 系统/评估
- E1 建 passkey / needle-in-haystack / 长文 QA 任务级评测（PPL 小差异不够）。
- E2 计时多次取中位数（单次噪声 13–18s）。
- E3 峰值内存用独立子进程 + psutil peak_wset（本项目已用）。
- E4 `acn_profiles.py` 档位是用户侧接口：full / topk64 / topk16 / vsa32k / vsa64k；
  `acn_run.py --profile <name> --T <n>` 统一入口。
- E5 以后默认权重源用 `cards15b_int8_official`（已与官方持平）。

### F. 文献/架构思路（未实现，留档）
- Infini-attention（2404.07143）线性注意力+压缩记忆；StreamingLLM（2309.17453）attn sink；H2O（2306.14048）；SnapKV（2404.14469）；
  MLA/DeepSeek-V2（2405.04434）；NSA（2502.11089，可训练 sparse attention：compression+selection+sliding window）；
  Unlimiformer（2305.01625）；Landmark attention（2305.16300）；Memorizing Transformers（2203.08913）；RETRO（2112.04426）；kNN-LM（1911.00172）；
  Compressive Transformer（1911.05507）；Mamba（2312.00752）；Gated DeltaNet（2412.06464）；TTT layers（2407.04620）；Titans（2501.00663）；
  HippoRAG（2405.14831）；MemGPT（2310.08560）。
- 留存的非 Transformer 脑式想法：VSA/HDC（已试）、SDM 稀疏分布式记忆、Hopfield 吸引子重建、预测编码/事件分割、fast weights/Hebbian、
  spiking/neuromorphic、reservoir computing、sleep replay/consolidation。

---

## 4. 关键文件索引（acn-selector/）

- **核心**：`acn_memory.py`（context-card 记忆层）、`acn_infer_v2.py`（card 前向）、`acn_profiles.py` + `acn_run.py`（档位/入口）、`vsa_qwen.py`/`hd_memory.py`（VSA）。
- **导出**：`export_cards.py`（旧 GGUF→int8）、`export_cards_bf16.py`（官方 bf16→int8，新，推荐）。
- **评测**：`bench_longctx.py`、`bench_memory.py`、`bench_longctx_memory.py`、`eval_cards_official.py`、`eval_official_qwen.py`、`eval_gguf_qwen.py`。
- **诊断**：`diag_oracle_retrieval.py`、`diag_selection_room.py`、`diag_greedy_oracle.py`、`diag_head_usage.py`、`diag_int8_vs_gguf.py`、`diag_hh_budget.py`、`diag_hh_budget_v2.py`、`bench_profile.py`、`bench_hd_memory*.py`、`diag_hd_whitening.py`。
- **报告**：`HANDOVER.md`（原）、`MEMORY_LAYER_REPORT.md`、`LEARNED_SELECTOR_FINDINGS.md`、`HD_MEMORY_REPORT.md`、`VSA_QWEN_REPORT.md`、`OFFICIAL_QWEN_COMPARISON.md`、本文件。
- **数据**：`cards15b_int8/`（旧）、`cards15b_int8_official/`（新，1.55GB）；`runs/*.json` 结果。
- **其它仓**：`acn-artifacts/`（`download_modelscope.py`、`download_official_qwen.py`、`models/` 下 GGUF 与官方 bf16 权重）；`acn-lab/`（原始实验，未改）。

## 5. Gitee 提交记录（acn-selector main）
`9ab4faf` memory layer → `3301120` retrieval diagnostics → `b7038ae` HD/VSA → `fb011ea` gitignore →
`e6efe32` VSA-Qwen + profiles → `5204346` official comparison → `4d33d73` official-bf16 int8 export（最新已核对远端一致）。
`acn-artifacts`：`bf1e9da` → `eb3cbdb`（下载脚本）。

## 6. 待办 / 明天第一步
1. 看 `runs/hh_oracle_budget_v2.json`（R=32/64/128/256 的 HH+recent oracle PPL 是否过 21.22 的 FIFO 关）。若过 → 做因果版本（SnapKV observation window / 流式 H2O）。
2. 若 HH 不行 → 转 B1（learnable summary cards 单层 L13 蒸馏原型）。
3. 任务级评测（passkey）建议并行补上。
4. 记得用 `cards15b_int8_official` 作为默认基准（与官方 PPL 已平）。
