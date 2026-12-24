# 上下文卡记忆层（方向 A）第一轮实测报告

日期：2026-12-24 ｜ 模型：Qwen2.5-1.5B-Instruct Q4_K_M → int8 卡片库（本机用 GGUF 重导出，1.55 GB）
机器：CPU-only（12 线程）｜ 语料：`data/corpus.txt`（共 13910 token），评估位置 16..T-1

## 1. 目标

把 `acn_infer_v3` 的标准 KV cache 换成「ACN 上下文卡记忆层」：
- 近期窗口保留精确逐 token K/V；
- 更早历史作为「上下文卡」（key=K，value=V，role=层号，ts=位置）做 top-k 内容寻址检索；
- 取回的卡与近期窗口在**同一 softmax** 里归一化后加权求和（保留 Qwen 的 exp 权重形态）；
- `gap = top1 − top2` 检索分差作为置信度标量（`return_gap=True`）；
- 支持容量预算 `max_cards`（`budget_window=True` 为按 query 的滑动预算，模拟流式缓存上限）；
- 可选 `sink`（永久保留前几个 attention sink token）。

## 2. 新增文件

| 文件 | 作用 |
|---|---|
| `acn_memory.py` | 核心：`MemConfig`、`build_cards`、`memory_attention`、`memory_attention_forward`（v2.forward 同接口） |
| `bench_longctx.py` | 全量 attention 基线（PPL/acc/耗时） |
| `bench_memory.py` | 记忆层早期版本对比（含失败配置记录） |
| `bench_longctx_memory.py` | 长上下文记忆层基准（质量/耗时/有效上下文） |
| `bench_profile.py` | 逐层耗时剖析（attention vs FFN） |
| `diag_memory.py` / `diag_layer_err.py` / `diag_divergence.py` | 逐层误差与归因诊断 |
| `runs/bench_memory.json` / `runs/bench_longctx.json` / `runs/bench_longctx_memory.json` / `runs/memory_4096.json` | 原始结果 |

## 3. 核心实测结果（PPL 越低越好；括号内为相对全量 PPL 的变化）

| T | 全量 attention（PPL / 耗时） | 记忆层 exact K=64 无预算 | 记忆层 exact K=64 预算 M=1024 |
|---|---|---|---|
| 512 | 26.48 / 9.1s | 26.49 (+0.0%) / ~8.4s* | — |
| 1024 | 19.71 / 12.2s | 19.93 (+1.1%) / 14.8s | — |
| 2048 | 19.01 / 26.2s | 19.67 (+3.5%) / 35.2s | 21.22 (+11.6%) / 35.2s |
| 4096 | 15.42 / 70.2s | 16.26 (+5.4%) / 105.8s | 17.91 (+16.1%) / 100.9s |

- *T=512 的耗时是向量化后的单独测量（7.5–9s 量级）。
- 512 上 K 扫描：K=16 → 28.55，K=64 → 26.49，K=128 → 26.43（全量 26.48）。
- 2048 上 budget_window 下 K=16 → 23.92。
- 结论：**exact-token 上下文卡 top-k 检索在 CPU 上能保住质量**（T≤1024 几乎无损，T=4096 +5%）；
  **滑动预算 M=1024** 让缓存上限与 T 解耦，4096 时只用 1/4 卡量，PPL 只涨 16%。
- gap 有区分度（数值随上下文从 ~1.7 到 ~1.4）。

## 4. 尚未做到 / 失败的方向（如实记录）

1. **块级压缩卡（B 个 token 压成 1 张均值卡）失败**：`exact_cards=False` 在 T=1024 下 PPL ≈ 6000，
   即使 K 增到 64 也不回升。单纯平均 V 会破坏注意力输出，需要学习投影/多向量摘要才能压缩。
2. **当前没有实测加速**：CPU 上 Python/PyTorch 的 topk+scatter 开销抵消了稀疏收益，记忆层比全量 attention 更慢
   （4096 时 105.8s vs 70.2s）。真正省算力需要：(a) 流式 decode 只做单 query（O(M) 而非 O(T)）；
   (b) 原生稀疏算子/更低层 BLAS；(c) FFN 真稀疏（占 72–81% 耗时）。
3. **预填阶段内存峰值未下降**：仍需算 T×N 的 score 矩阵；只有 KV 常驻量由 `max_cards` 限制。
4. 4096 测试为单次测量，未重复取中位数；耗时有 os 抖动。

## 5. 踩过的关键 bug（后续接手者必读）

- torch 2.16 对整行 `-inf` 的 softmax 会输出 NaN → 先填 `finfo.min` 再 softmax，最后把非法位置权重归零。
- Qwen 的注意力原始 score 可能是 **-2045 这种大负数**。把非法位置 mask 成 `0.0` 再 top-k 会把非法位置排到前面，
  导致检索选错 → mask 必须用 `torch.finfo(dtype).min` 而不是 0。修复后 K=256 时 L0 相对误差从 0.58 降到 0.01。
- `v_all` 索引偏移：拼接 rv+cv 后 card 索引要加 `len_rec`，已修。
- 近期与远端两路各自 softmax 再相加 = 总权重 2 倍，残差流滚雪球 → 必须联合 softmax。

## 6. 复现

```powershell
py -3.14 export_cards.py --model <Qwen2.5-1.5B-Instruct-Q4_K_M.gguf> --out cards15b_int8 --dtype int8
py -3.14 bench_longctx.py --cards cards15b_int8 --lengths 512,1024 --threads 12
py -3.14 bench_longctx_memory.py --cards cards15b_int8 --lengths 512,1024 --configs R32_K64_M1024,R32_K128_M1024
```

`memory_attention_forward(ids, cards, mem=MemConfig(block=1, recent=32, top_k=64, exact_cards=True, sink=4, max_cards=1024, budget_window=True), return_gap=True)`

## 7. 下一步候选

1. **流式 decode 版**：prefill 分块 + 每层只存最近 max_cards + sink；生成每步只对 1 个 query 计算，实测
   「每 token 延迟随 T 恒定」和显存上限（这才是真正的算力收益所在）。
2. **块级压缩卡的改进**：块内多向量摘要 / 可学习投影 key-value / 把卡片 key 改成训练的小 head。
3. **把 FFN 真稀疏接进来**：selector 选中的 top-f 神经元用 gather 真算（`sparse_ffn_bench.py` 已有单层诊断），
   与记忆层叠加，争取 CPU 端总加速。
4. 加入任务级评测（长文问答/密钥检索）。

## 附：逐层耗时剖析（T=256/512/1024，全量 attention）

| T | attention | FFN | FFN 占比 |
|---|---|---|---|
| 256 | 0.457s | 1.869s | 80.4% |
| 512 | 1.002s | 4.263s | 81.0% |
| 1024 | 2.544s | 6.666s | 72.4% |
