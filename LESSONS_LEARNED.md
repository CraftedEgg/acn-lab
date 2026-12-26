# 经验教训（LESSONS_LEARNED）— ACN / 重建式记忆 v3 阶段

> 2026-12-26。给接手 GPU 的同学和你的 Agent：这一轮踩过的坑、换来的判断、以及"如果重来会怎么做"。
> 配套：`HANDOVER_RECON_V3.md`（数字与命令）、`HANDOVER.md`（旧全局交接）、`EXPECTATIONS.md`。

---

## 0. 先看 10 条

1. 评测切片固定 `tokens[0:1024]`，训练只用 `tokens[1024:]`；拼外部语料前先查与测试切片的**文本重叠**（`ARCH_SPEC.md` 44/44 命中 → 必须排除）。
2. 每个结论都带官方基线（bf16 **18.7471 / 44.19%**；int8 full **18.7460 / 43.99%**）和资源（RSS、CPU、wall、线程；GPU 记显存）。
3. 单条 1024-token 切片的 ΔPPL 有 ±1% 级噪声 → 结论要用多切片或多 seed 复核。
4. **ΔPPL 跟的是重建 CE，不是 token 命中率**（见 §2 表）。
5. AR(teacher forcing) 的"高准确率"是假的（TF 17–21% vs 贪心 1.5–1.8%，exposure bias）；`--arch par`（位置查询一次出 16 个 token）TF == 贪心，生成快 5–10×。
6. 论文（Gist/ICAE/AutoCompressor/xRAG）都微调 LM；我们"冻结 LM + 只训投影"偏严苛 → 加 LoRA r8 把它从 +3.83% 拉到 **+2.28%**。下一步可加 MLP LoRA（`--lora-mlp`）。
7. 数据 ×5 但步数不变 = 白给（CE 没收敛）；数据红利要用步数换（≈3000 步）。
8. 纯量化对照：int8 基本免费（−0.38%），**int4 直接量化不是免费的**（per-token +35%，per-channel 崩到 +8572%）；重建的价值区间在 16×–32× 压缩。
9. **骨架卡 int4 几乎免费**：PTQ 后 tf_ce 6.4578→6.4624、ΔPPL +7.38%→+7.21%。
10. 没存 ckpt 的 run 不能拿来 PTQ / 续训 / 诊断 → 从此一律 `--save-ckpt`。

---

## 1. 评测与实验纪律（每条都是踩过的坑）

- **(a) 数据泄漏检查**：拼 `corpus_ext.txt` 时把候选文档与测试切片（`tokens[0:1024]` 的正文）做 40 字符片段命中检查：`ARCH_SPEC.md` 44/44 命中（它就是测试文本的来源）→ 排除。最终 ext 语料前 1024 token 与 corpus.txt 逐 token 一致。
- **(b) oracle 自检**：先用**真 token** 重算 L0 K/V → PPL 必须等于 full（18.7460）。每次改管线都先跑这个，否则"重建误差"里可能混着 bug。
- **(c) 指标分层**：`token_acc`（argmax 完全命中，只是参考）→ `tf_ce`（held-out CE，便宜的代理）→ **ΔPPL（终局）**。本轮中段起才有 `tf_ce` 输出，早期 run 只有训练 batch CE。
- **(d) token 命中率会被高频 token 撑起来**：c=8 ckpt 的 `--dump-blocks` 显示重建文本大量 "（" 和空格（token acc 3.5% 主要靠它们）。**要 dump 看文本，不能只看数**。
- **(e) 跨 run 比较前先对齐**：词表大小（1617 vs 4868）、epoch 数（12 vs 2.3）、步数、threads。ext 那一轮同时改了 4 样东西，不能把 +3.55% 归因到"数据多害了"。
- **(f) 单切片噪声**：同一套代码不同配置的 ΔPPL 差 0.5–1% 不奇怪。真判定用多切片（`--test-start` 可换起点；或拼新语料做 8 片）。**别拿单切片小差当结论**。
- **(g) 同字节比较**：报结果要同时给 `bytes/block`、`压缩倍数`、`ΔPPL`；纯量化和重建要按同字节/同压缩比放同一张表。
- **(h) 每次结论都写命令 + JSON**：`runs/*.json` 永远带 config/results/resource，别人才能复核。

---

## 2. ΔPPL 与 CE 的关系（这一轮最有价值的发现）

par 系列（同一测试切片）：

| 运行 | 末次训练 CE | held-out 命中 | ΔPPL |
|---|---|---|---|
| par 冻结 c=4，300 步 | 4.99 | 5.27% | +3.83% |
| par 冻结 c=2，300 步 | 4.98 | 4.20% | +4.41% |
| par+LoRA 600 步，小语料 | **3.57** | 5.57% | **+2.28%** |
| par+LoRA 600 步，ext 语料 | 4.87 | **8.20%** | +3.55% |

- ΔPPL 大致跟 **CE** 走：CE 越低 ΔPPL 越小；命中率顺序对不上（8.20% 反而最差的那一档）。
- 机理：下游 PPL 看的是"用重建 token 重算的 L0 K/V 离真值多远"。CE 低 ⇒ 即使 argmax 错，真 token 概率高、错的多是**近失**（近义/同主题词）⇒ K/V 偏得少；命中率只数完全命中。
- **AR 的 TF CE 不可与贪心对照**（它 conditioned on 真前缀），所以 AR 行不能放进这张表讲 CE。
- 实践：**用 held-out CE 当训练代理，γ 终局看 ΔPPL**；别用 token acc 选模型。

---

## 3. 方法经验（重建式记忆）

- **v2（从零训小 LM）→ v3（预训练 0.5B 重建器）**：v2 在 13.9k 语料上过拟合/欠拟合两难，自由生成命中 2.4–3.6%；v3 换成 Qwen2.5-0.5B（base，494M）只训 prefix 编码器 + 线性投影 + 可选 LoRA。
- **exposure bias**：AR 的 TF 高（17–21%）全无意义；`--arch par`（G=16 个可学习位置查询 × 软前缀，一次前向出 16 token）直接消灭它：TF=贪心=5.27%，生成 6.7s vs 34.6s。
- **LoRA r8（q/k/v/o，1.08M）有效**：600 步 +3.83%→+2.28%（CE 4.99→3.57）。冻结 LM 只训 116k 投影不行。`--lora-mlp` 可把 MLP 也加上（未训过）。
- **数据红利 = 步数**：ext 65.8k token 只跑 600 步 = 2.3 epoch，CE 停在 4.87；要用上这笔数据得 ≈3000 步。小语料 12.9k 600 步 = 12 epoch，是"域内记忆"。
- **c 是压缩旋钮**：c=4 → 4×（fp32 卡）… c=8 200 步短测只有 1/6 计算量，**不能拿它下结论**（+7.38% 不是架构判决）。
- **算子/词表**：受限词表来自整个 `--text` 文件（含测试 token）；ext 词表从 1617 变 4868 → 跨 run 的 acc/CE 不完全可比。
- **评测计算量**：`forward_subset_recon` 每次 eval 10–16 s（CPU，28 层每层 `Cards.layer(l)` 都重新从 npz 读盘，磁盘 I/O 主导）；full 前向 8–11 s。GPU 上这层 I/O 也可能还是瓶颈（可加 keep_layers 缓存）。
- **训练预算**（CPU 8 线程，batch 16，LoRA）：2.3–2.7 s/step ≈ 95 token/s；600 步 23–27 分钟；12000 步 v2 是 3 小时级。**CPU 上唯一值得做的是 200 步级短跑与 eval，长训必须 GPU**。
- **先存 ckpt**：`--save-ckpt` → `runs/checkpoints/<stem>_c<c>.pt`（prefix state_dict + lora 张量列表，顺序见 HANDOVER_RECON_V3 §5.3）。后来加 `--load-ckpt --eval-only` 才能做 PTQ。

---

## 4. 工程经验（环境 / 代码 / 坑）

- 环境变量：`USE_TF=0`（本机 TF/protobuf 损坏）、`PYTHONIOENCODING=utf-8`。`tokenizers==0.19.1`，`transformers>=4.44`。
- **RTX 5060 = Blackwell sm_120** → 必须 CUDA 12.8+ 的 PyTorch（cu121 报 no kernel image）；4060 也装 cu128。
- **路径写死**：`--tokenizer`、`--small-model`、`--cards`、`--text`、`--out` 全部显式传（默认值都是原机器 `D:\Users\Administrator\...`）。
- **device 迁移清单**（这轮改的 3 处）：
  1. `reconstruction_memory_probe.py::forward_subset_recon` 的 `pos`/`causal` 要 `device=H.device`；
  2. `summary_card_all_layers_probe.py::ppl_acc` 的 `ep` 要 `device=tids.device`；
  3. v3 脚本：`lut`（token_id→受限词表下标）与 `TG_loc` 预计算成设备张量，`vocab_t`；**别在 GPU 上逐元素跑 Python 字典**。
- `--device cuda` 代码是在**无 CUDA 的机器上**写的，只做过 CPU 回归，**没有在真 CUDA 上验证** → 先跑 50 步冒烟。
- 显存（8GB 估算）：cards fp32 embed ≈0.93GB + LM fp32 ≈2GB + W_sub 小 + batch16 激活几百 MB；若 OOM → `--batch 8`。
- `Cards(path, device=args.device)` 在非 cpu 设备上**默认 dtype=fp16**；v3 里显式 `dtype=torch.float32`（否则和 fp32 LM 不匹配）。
- ckpt 加载：`torch.load(..., map_location="cpu", weights_only=True)`；`apply_lora` 的 LoRA 张量顺序 = 每层 attention q,k,v,o（然后可选 mlp gate,up,down）；`--lora-mlp` 改变顺序，旧的 attention-only ckpt 不能直接配 `--lora-mlp` 加载。
- `--eval-only` 时 `range(0 if args.eval_only else args.steps)` 跳过训练；其余评估流程照常。
- 结果 JSON / 日志：`runs/` 被 `.gitignore`（`runs/`、`*.pt`、`*.npz`、`cards*/`、`models/`）。**不要 commit smoke 输出、*.log、临时 ckpt**；推送前 `git status` 检查。
- 清理：本轮曾删除 33 个未跟踪 `.log`、6 个 smoke JSON、1 个 smoke ckpt 再 commit。**推送前先跑 `git status --short` 把临时文件清掉**。
- `.gitignore` 已含 `runs/`，所以结果 JSON 只在交接 zip 里出现（`acn-handover-v2/acn-selector/runs/`）。

---

## 5. 协作 / 交付经验

- 交接包放"数字 + 命令 + raw JSON + 日志"，别只写结论；文档里的每个数都能在 JSON/日志里找到。
- 文档要写明**哪些还没验证**（如 `--device cuda` 没上过真卡；`--card-bits 4` 没正式 QAT 训练过）。
- **命名冲突**：旧 HANDOVER 把 `retrieval_reconstruction_probe.py` 叫 "v3 检索+按需重建"；后来这个 `reconstruction_memory_v3_pretrained_lm.py` 也叫 v3。文档里必须说明是两条线。
- 大文件不进 zip/Gitee：cards（1.5GB）、模型（0.5B、1.5B 权重）让接手方从魔搭下/自己导出；zip 只带代码、小语料（corpus、corpus_ext）、JSON 与 ckpt。
- 用户时间宝贵：长训练放后台 + 日志文件，中间被问"现在呢"要直接给 step/CE；先 200 步短跑看趋势，再决定长跑。每个请求开始时如果后台有任务，先报进度再说话。
- 不要让用户久等一个"没有中间输出"的长任务；日志每 25 步打一行。

---

## 6. 下一轮先做什么（优先级）

1. GPU **3000 步 + `data/corpus_ext.txt`**（`HANDOVER_RECON_V3.md` §6 P2）：看 `tf_ce` 能否 < 2.5、ΔPPL ≤ +1%。
2. `--card-bits 4` **QAT** 训练一次（不是 PTQ），把 int4 卡 + 重建端到端算完。
3. `--lora-mlp` / r=16；`--arch ar` 的 scheduled sampling（两遍前向）作对照。
4. 多切片评测（`--test-start` 或新语料切 8 片 1024）。
5. 更大语料（10M+ token，中文维基等）。
6. 还不过线则：下游蒸馏 / 回归 token 嵌入 / 编码器升级（小 Transformer），详见 HANDOVER_RECON_V3 §6.1。

---

## 7. 快速数字卡（便于核对）

- 基线：bf16 **18.7471 / 44.19%**；int8 full **18.7460 / 43.99%**（T=1024，tokens[0:1024]）。
- 最佳 v3：par + LoRA r8 + c=4，600 步，小语料 → **PPL 19.1732 / acc 43.20% / ΔPPL +2.28% / token acc 5.57% / CE 3.57**；峰值 RSS 6313MB、CPU 9870s、wall 1680s、8 线程。
- 次佳：par+LoRA 600 步 ext（65.8k token，2.3 epoch）→ 19.4120 / 43.30% / +3.55% / token acc 8.20% / CE 4.87。
- par 冻结 300 步 c=4：19.4639 / +3.83% / 5.27%；c=2：19.5727 / +4.41%。
- AR 冻结 300 步 c=4：TF 17.29% / 贪心 1.76% / 19.5963 / +4.54%。
- c=8 200 步短测：20.1299 / +7.38% / 3.52%（1/6 计算量，不算数）。
- 纯量化（同切片）：int8 row 18.6750（−0.38%）；int4 row 25.3935（+35.46%）；int2 row 35.1558（+87.54%）；int8 kivi 18.7361（−0.05%）；int4 kivi 1625.59（+8572%）。
- PTQ int4 卡（c=8 ckpt）：tf_ce 6.4624（vs 6.4578）、ΔPPL +7.21%（vs +7.38%）→ 几乎免费。
- 存储：每 16-token 块 layer-0 K/V：fp32 32KB；c=4 骨架 fp32 8KB（4×）；c=4 骨架 int8 2KB（16×）；c=4 骨架 int4 ~1KB（32×）。
- 论文：Gist 2304.08467；ICAE 2307.06945；xRAG 2405.13792；AutoCompressor 2305.14788；UniGist 2509.15763；scheduled sampling 1506.03099。
