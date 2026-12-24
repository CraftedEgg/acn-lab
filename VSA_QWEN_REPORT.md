# VSA 超维记忆接入转化后 Qwen：PPL + 性能实测

日期：2026-12-24 ｜ 模型：Qwen2.5-1.5B-Instruct Q4_K_M → `cards15b_int8`（本机重导出）
语料：`data/corpus.txt` 前 T 个 token，评估位置 16..T-1

## 0. 对比对象

- **原版基线**：同一份 int8 卡片权重、**全量 attention**（`acn_infer_v2.forward`），即之前所有表里的 full/教师基线。
- **VSA 接入**：`vsa_qwen.py` —— 上下文 token 序列 → 去均值 embedding 随机投影成 ±1 超向量 →
  用循环移位 role 叠加到**单个**超向量 `S = Σ ρ^i h(token_i)` → 逐位解绑 + 最近邻重建 token →
  把重建序列喂回同一个转化后 Qwen 前向。

## 1. 质量（PPL 与 token 重建准确率）

| T | D | token 重建准确率 | 原版 PPL | VSA+Qwen PPL | 变化 |
|---|---|---|---|---|---|
| 512 | 32768 | 100.00% | 26.479 | **26.479** | 0% |
| 1024 | 32768 | 97.75% | 19.710 | 29.662 | **+50.5%** |
| 1024 | 65536 | 100.00% | 19.710 | **19.710** | 0% |

- D=32768 时 T=512 完全无损；T=1024 只错 2.25% token（约 23 个），PPL 却从 19.71 掉到 29.66。
  **token 级小错会被语言模型放大**（错 token 之后的上下文被扰动）。
- D=65536 时 T=1024 重建 100%，PPL 与基线逐位一致。
- 对比：之前的 top-k 记忆层在 T=1024 为 19.93（+1.1%）。

## 2. 性能（独立子进程，psutil peak_wset / 计时）

### 2.1 峰值内存（RSS, MB）

| 配置 | 峰值 MB | 相对基线 |
|---|---|---|
| 原版 T=512 | 2363.6 | — |
| VSA T=512 D=32768 | 2407.3 | **+43.7 MB** |
| 原版 T=1024 | 2428.3 | — |
| VSA T=1024 D=32768 | 2485.2 | **+56.9 MB** |
| VSA T=1024 D=65536 | 2682.5 | **+254.2 MB** |

**VSA 这个原型没有省峰值内存**：模型权重本身占约 2.1 GB；加上码本（D=32768 为 53.0 MB，D=65536 为 106.0 MB）
和解码时 `codebook.astype(float32).T` 的临时内存（D=65536 时数百 MB），峰值反而更高。

单条上下文超向量本身很小：
- D=32768：`S` int32 = 131072 B（128 KiB）
- D=65536：`S` int32 = 262144 B（256 KiB）
- 若做 sign 后位打包，理论 4 KiB / 8 KiB（未测）。
对比：T=1024 时 Qwen2.5-1.5B 的 KV cache 约 58.7 MB
（28 层 × 2(K,V) × 2 kv_heads × 128 head_dim × 1024 × 4 B），单层 attention score 矩阵约 50.3 MB。

### 2.2 时间（单次独立进程，计时受负载抖动影响）

| 配置 | 编码 | 解码 | Qwen 前向 | 合计 |
|---|---|---|---|---|
| 原版 T=512 | — | — | 10.95s | 13.76s（含加载） |
| VSA T=512 D=32768 | 0.019s | 0.712s | 9.25s | 12.82s（含加载） |
| 原版 T=1024 | — | — | 18.1s | 21.32s（含加载） |
| VSA T=1024 D=32768 | 0.041s | 0.781s | 13.06s | 16.73s（含加载） |
| VSA T=1024 D=65536 | 0.066s | 1.211s | 14.26s | 18.09s（含加载） |

单次运行波动很大（同一前向 13–18s），不可据此比较快慢。

### 2.3 重复计时（同进程，T=1024 D=65536，3 次，取中位数）

| 项 | 中位耗时 |
|---|---|
| 原版前向 | 15.447 s |
| VSA 后重建序列的前向 | 15.364 s（计算量相同，属噪声） |
| 编码 encode | 0.065 s |
| 解码 decode | 2.481 s（3 次：1.61 / 2.48 / 6.65 s） |
| 原版总时间 | 15.447 s |
| VSA 总时间（encode+decode+forward） | 17.910 s |
| **总开销** | **+15.9%** |

**结论：D=65536 保住了 PPL，但延迟 +16%、峰值内存 +254 MB。VSA 目前没有性能优势**；
唯一真正的收益是那句"上下文骨架"只有 256 KiB（一个超向量），但码本/解码临时内存把收益吃掉了。

## 3. 用户可选的档位（新）

`acn_profiles.py` 定义了一组 memory profile，`acn_run.py --profile` 选择：

```powershell
py -3.14 acn_run.py --list
py -3.14 acn_run.py --profile full   --T 1024   # 原版全量 attention
py -3.14 acn_run.py --profile topk64 --T 1024   # 上下文卡 top-k
py -3.14 acn_run.py --profile topk16 --T 1024
py -3.14 acn_run.py --profile vsa32k --T 1024
py -3.14 acn_run.py --profile vsa64k --T 1024
```

`PROFILES` 里带每个档位的实测 PPL / 峰值内存 / 参数说明，便于用户按"质量 vs 性能"偏好自选。
已用 T=64 冒烟测试 full / topk64 / vsa64k 三个档位都跑通（PPL 一致 83.98）。

## 4. 局限

- VSA 码本只覆盖语料里的 1617 个 token（其他 token 无法编码）；这不是全词表实现。
- 只在语料前缀上做单次前向，没有生成任务/长对话评测。
- 峰值 RSS 包含了约 2.1 GB 的权重加载；时间测量噪声大，`decode` 3 次里 1.61–6.65s 差异明显。
- "重建"只是离散 token 身份恢复，不恢复 hidden state / KV。

## 5. 复现文件

- `vsa_qwen.py`：接入主流程（encode / decode / PPL 对比）
- `vsa_perf_worker.py` + `bench_vsa_perf.py`：独立子进程 peak RSS + 分阶段计时
- `bench_vsa_latency.py`：同进程重复计时取中位数
- `acn_profiles.py` + `acn_run.py`：可配置档位与统一入口
- 结果 JSON：`runs/bench_vsa_qwen*.json`、`runs/vsa_perf.json`、`runs/bench_vsa_latency.json`
