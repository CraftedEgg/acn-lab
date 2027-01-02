# PREREGISTRATION — ACN 长上下文方法横向对比

> 写于 2027-01-02，**实验前**。写死之后不许改判据；任何事后改动必须记到文末「变更记录」并标为探索性。
> 配套：`RESULTS_LONGCTX_COMPARE.md`（结果表）、`LESSONS_LONGCTX_V24.md`、`PROGRESS_2027-01-01.md`。

## 0. 问题

同一模型、同一预算、同一评测下：**ACN 的「检索 + reread」是否在某些方面（长度 / 准确率 / 显存 / 延迟）超过主流长上下文外推方法？**

## 1. 已知事实（不重复跑）

- v26/v27：32k needle 双深度全过（exact 与 int8 cache 均可）。
- v54：64k needle 双深度全过（yarn2 + reread）。v57：128k 双深度全过（yarn4 + 词面 top-60）。
- LongBench v2 单文档 QA（16 条，33k–64k）：ACN 5/16 = 31.2%，官方 32k 截断基线 5/16 = 31.2%（打平；1.5B 贴随机）。
- v60 多针：64k 问全部三针 0/3（回日期）；64k 只问乙 1/1 且答案含三码（选择没丢针）；128k 问全部 2/3。
- v61（64k 换问法 + 128k 丙块 debug）已推送，结果待出。
- 有损 KV 压缩（SVD / 训练式 / healing / hybrid）终判全死；存储压缩定格 int8（2× 近无损）。
- 重建线（v3/v14）已降级为备选。

## 2. 预注册判据（先写死，事后不许改）

| 指标 | 算赢 |
|---|---|
| 最大稳定长度 | 同任务准确率 ≥ 90% 时能撑到对手的 2× 长度 |
| 同长度准确率 | 128k 上 ACN ≥ 对手 +10 个百分点 |
| 同准确率成本 | 达到同样准确率时，显存或延迟 ≤ 对手 50% |
| Pareto | (显存, 延迟, 准确率) 三维前沿上占主导 |
| 与 full+YaRN 打平 | ⚠️ 只能算「不输」，不算创新 |
| 输给任一对手 | ❌ 写负结果，停止调参 |

**操作化定义**（写死，避免事后解释）：

- **准确率**：任务指标（RULER 用官方 scoring；needle 用答案字符串命中）。
- **最大稳定长度**：扫 32k/64k/128k/256k，找到准确率跌破 90% 的点；没有跌破就记「≥ 测试上限」。
- **峰值显存**：`torch.cuda.max_memory_allocated()` 在整条样本（prefill+decode）上的最大值，单位 GiB。
- **prefill 墙钟**：从请求发出到首 token，重复 3 次取中位数，单位秒。
- **decode 延迟**：总 decode 时间 / 生成 token 数，单位 ms/token。
- **同预算**：固定显存上限 12 GiB，看谁撑得更长（若某方法在 128k 就超 12 GiB，记失败）。
- **胜负判定**：只有满足上表任一「算赢」行才算超过对手；打平（差异在区间内）记「不输」。

## 3. 对手与方法

第一轮（必跑）：

1. **full + YaRN**（chunked prefill，transformers 分块，数值等价全注意力）。
2. **StreamingLLM**（sink + 滑动窗口，训练-free 长上下文事实标准）。
3. **Quest**（decode 时刻 query-aware 选块，与 ACN 最像）。
4. **ACN-reread**（v57 管线：yarn4 检索 → 层并集 + 词面 top-60 → ≤30k 重建 → 全注意力）。
5. **ACN 消融**：去掉词面通道 / 去掉 reread（单遍检索 + decode 检索）/ 去掉层优先级并集。

第二轮（可选）：SnapKV / H2O、InfLLM。

## 4. 公平性约束（错一条结果作废）

1. 同一模型、同一权重、同一 tokenizer（Qwen2.5-1.5B-Instruct）。
2. 同一组 prompt、同一解码参数（greedy、max_new 相同、停止条件相同）。
3. 所有方法都开 YaRN（外推因子按长度：32k→1、64k→2、128k→4）。
4. 所有方法都开 int8 cache（或记录「不支持」）。
5. 同一评测切片，训练/测试不混。
6. 失败也要报（OOM、崩、答错都记）。
7. 每配置 ≥20 条，报均值 + 区间（至少 mean ± std 或 bootstrap CI）。

## 5. 任务集（三层）

- **层 1：needle**（已有，别指望它证明优势）。单针 / 多针 / 深度 0.1–0.9，32k–128k。
- **层 2：RULER**（关键，最该补）。NIAH（单/多键/多值/多查询）、VT、CWE、FWE、QA；长度 32k / 64k / 128k；官方 scoring；每任务每长度 ≥20 条。这是唯一能测出「最大稳定长度」的基准。
- **层 3：LongBench v2**（已有）。1.5B 上贴随机（31.2%），测不出差异。先用 RULER 定结论；LongBench 作真实任务 sanity。要区分就换 3B/7B 或 easy/short 子集。

## 6. 指标（每个配置都记）

准确率（任务指标）、峰值显存、prefill 墙钟（3 次中位）、decode 延迟（ms/token）、最大稳定长度（32k/64k/128k/256k 扫）、同预算（12 GiB 上限）对比。

## 7. 第一轮矩阵（Kaggle 2×T4，30h/周，单次 ≤12h）

模型 Qwen2.5-1.5B-Instruct；长度 32k / 64k / 128k；方法 full+YaRN、StreamingLLM、Quest、ACN-reread + 三个消融；每条 20 题。

**预算现实检查（实测速度，每样本）**：

| 方法 | 32k | 64k | 128k |
|---|---|---|---|
| full+YaRN（chunked） | ~20s | ~40s | ~80s |
| StreamingLLM | ~10s | ~20s | ~40s |
| Quest | ~20s | ~40s | ~80s |
| ACN-reread | ~75s | ~240s | ~380s |

- 4 方法 × 3 长度 × 20 题 × 1 个 RULER 子任务 ≈ 5.8h；2 个子任务 ≈ 11.6h；三个消融只在 64k 跑（3 × 20 × 240s × 2 子任务 ≈ 8h）→ 合计约 20h，**接近但不超过 30h 配额**。
- 因此第一轮**收缩为 2 个 RULER 子任务**（niah_multikey_1 + vt）+ needle 对照，20 条/配置；其余 RULER 子任务第二轮补。
- 执行顺序：先跑便宜的臂（full+YaRN、StreamingLLM），再跑 Quest，最后跑 ACN 与消融；先 32k 再 64k 再 128k。

## 8. 执行顺序（每步 fail-fast）

1. 写统一 runner：`run(method, task, length) -> (acc, vram, time)`。
2. 先复现 known-good：ACN v57 128k needle 2/2；full+YaRN 32k 9/9。
3. 单样本全长度 pilot（2–3 分钟）通过后再跑批量。
4. 每臂 `returncode != 0` 立即中止并通知，不让后面的臂在坏掉的前置上继续。
5. 先 32k，再 64k，再 128k。
6. 每配置写 `runs/longctx_compare/<method>_<task>_<len>.json`（含 config/results/resources）。

## 9. 禁止事项（踩过的坑）

- 修 OOM 时顺手改语义（v23 教训）。
- 单切片 / 单 seed 下结论。
- 只看 needle（合成任务能 100%，真实任务打平）。
- baseline 挂了没发现（v58 官方基线 OOM，`check=False` 继续跑，白烧 1 小时）。
- 没有基线就宣布「超越」。
- 混杂实验（同时改多个变量）。

## 10. 交付物

1. `runs/longctx_compare/PREREGISTRATION.md`（本文件）。
2. `runs/longctx_compare/*.json`（每配置）。
3. `RESULTS_LONGCTX_COMPARE.md`（方法 × 长度 × 任务 × acc/vram/time）。
4. 更新 `LESSONS_LONGCTX_V24.md` 和 `PROGRESS_*.md`。
5. 推到 Gitee + GitHub。

## 11. 止损

- 若 ACN 在 RULER 128k 上打不过 full+YaRN → 写负结果，停止调参，回到「长上下文系统实现」定位。
- 若 ACN 输给 Quest/SnapKV → 写负结果，砍掉重来。
- 若 1.5B 上所有方法都贴地板（无法区分）→ 换 3B/7B 再试，或换 easy 子集。

## 12. 变更记录

- （空）2027-01-02 首版，实验前写死。
