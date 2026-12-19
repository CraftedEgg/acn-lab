# ACN-0：装配体卡片网络架构定稿

- 依据：`RECORD..md` §14–§20（卡片装配体、重建式记忆、gap 置信度、状态标量、沉默零成本）
- 定稿日期：2026-12-19
- 本机实测：Python 3.12.3，torch 2.5.1+cpu，numpy 2.2.6，CUDA 不可用；i5-12500H（12C/16T），15.7 GB DDR5-4800，Iris Xe 核显（不参与计算）

---

## 1. 一句话

把预训练 Transformer 的 FFN 权重拆成**内容寻址的概念卡片**；用 top-k 稀疏检索（不归一化、无 softmax）替代注意力式混合；叠一个常驻标量状态 `s_t` 和一个由 gap 开闭的语言出口：**默认沉默，只有外部触发且 gap 足够时才吐 token，否则只给标量**。

## 2. 对象

| 对象 | 定义 | 维度 |
|---|---|---|
| Token 表 | 沿用教师 tokenizer | V |
| 概念卡 | `c = (key, value, role, layer)` | key ∈ R^D（D=2048），value ∈ R^d |
| 上下文卡 | 已处理 token/装配体写回 | key ∈ R^D，value ∈ R^d，带 timestamp |
| 装配体 A_t | 当步检索到的卡片集合，按 role 分组 | 稀疏（≤ k_max） |
| 状态 s_t | 常驻向量，泄漏积分，慢变 | R^8（可调） |
| 出口决策 | SILENT / SCALAR / TOKEN | 由 gap 阈值判 |

角色 role v0 = 层号 l（12 个）；后续可扩词性/槽位角色（数词、量词、名词…）。

## 3. 从 Transformer 到卡片的转化协议

教师：GPT-2 124M（d=768，d_ff=3072，L=12，V=50257；fp32 权重约 0.5 GB，CPU 可推）。中文教师按同一组参数 (d, d_ff, L) 接入即可。

### 3.1 抽取（训练-free）

1. **嵌入**：token id `x` → `e = E[x]`。单卡内容向量 = `normalize(P·e)`，`P ∈ R^{D×d}` 为固定随机投影（seed=0，近正交化）。
2. **FFN → 概念卡**：第 l 层，j ∈ [1..d_ff]：
   - `key_{l,j} = normalize(P·W_up^l[j])`
   - `value_{l,j} = W_down^l[:, j]`
   - `role = l`
   - 共 L×d_ff = **36,864 张**概念卡。
   - 升维 `P` 把 768 投到 D=2048（文档硬门槛，来自 6 词玩具实验）；D=768 作为消融对照。

### 3.2 推理（一个 token 的一遍）

```
h = e
for l in 1..L:
    s_{l,j} = <normalize(P·h), key_{l,j}>          # j 在本层卡片内
    gap_l   = s_(1) - s_(2)                         # 前二得分差
    A_l     = { j : s_{l,j} > theta_l·(1 + beta_l·s_t[0]) }, 截断到 k_max
    h       = h + sum_{j in A_l} (s_{l,j} - theta_l) · value_{l,j}
logits_t = W_head · h (+ b)                          # W_head 复用教师 LM head
```

要点：**没有 softmax 归一化**，权重不归一到和为 1；未匹配上的卡贡献为 0。再无 attention sink 这一失效模式（文档 §16.1）。

### 3.3 上下文卡（替代 KV cache）

- 每步把 `h_t` 写成一张上下文卡：`key=P·h_t，value=h_t，ts=t`。
- 后续查询对上下文卡走同一套 top-k 阈值检索，按 ts 限制最近窗 `τ_win`。
- **反合并**：新卡与旧卡合并需同时满足 `overlap ≥ ρ` 且 `|Δt| ≤ τ=4`，否则新开一张；τ 固定为 4（文档唯一可用值）。

### 3.4 状态与调制

```
a_t = [gap_t, mean(s_top), |A|/d_ff, H(p_t)]        # 4 个汇总标量
s_t = diag(λ)·s_{t-1} + (1 - diag(λ))·tanh(U·a_t + b)
theta_l(t) = theta_l^0 · (1 + beta_l·s_t[0])        # 状态调制检索阈值
```

λ 初始 0.95（慢变量）。粗读：s_t 直接取整给出（低成本）；细读：另训一个小 head 采样（高成本）。槽位读数是文档里"十位/个位"的可操作形态。

### 3.5 出口三档（按 token logits 的 gap 判）

```
g_t = logit_(1) - logit_(2)
g_t <  e1        → SILENT ：中止生成循环，不输出任何 token（零 token 成本，不需要 EOS）
e1 ≤ g_t < e2    → SCALAR ：只输出 s_t 粗读数 / 标量通道
g_t ≥  e2        → TOKEN  ：采样或 argmax 输出一个 token
```

语言出口由**外部触发**打开（提问/事件），默认关闭；默认状态是沉默。

### 3.6 记忆：骨架 + 重建

- 只存骨架：`(role, 卡片 id, 量化 key 签名)`。
- 重建：缺失槽位按同 role 内 argmax 命中补；细节由 value 表 + LM head 重新生成。
- 预期错误形态：**槽位不坏、值邻近**（文档 §17.8，Jaccard 只差 0.016）。

## 4. 分期（本机全部可跑 CPU）

| 阶段 | 内容 | 训练量 |
|---|---|---|
| 0 诊断 | 在教师真实前向里逐层把 FFN 输出换成卡片检索 Δ_l，量 KL / top-1 一致率；扫 D∈{768,2048}、k_max、θ | 0 |
| 1 ACN-0 整机 | 去 attention，改上下文卡检索 + 概念卡层；只拟合阈值与状态头 | 约 8k 参数的状态头 |
| 2 小蒸馏 | 再训 value、P 或 serializer 的 LoRA | ≤10M 可训练参数，过夜级 |

## 5. 验收（CPU 小样本）

1. **转换保真**：held-out 1000 句，教师 vs 卡片层的 top-1 一致率、KL。
2. **装配体可分**：命中率 1.00 时必须先查可分（文档 §17.5 的坑）。
3. **半线索补全**：独立性 0.94–0.98。
4. **语序无关 / 内容相关**：排列不变、改内容变。
5. **沉默分桶**：低 gap 桶 ~50%、高 gap 桶 100%；覆盖率–正确率曲线。
6. **重建错形**：只错 value、不错 slot。

## 6. 本机预算

| 项 | 数字 |
|---|---|
| 概念卡内存 | 36864×(2048+768)×4 B ≈ **415 MB**（fp16 ≈ 208 MB） |
| 检索算量 | 每层 3072×2048×2 ≈ 12.6 MFLOP；12 层 ≈ 150 MFLOP/token |
| 教师推理 | GPT-2 124M fp32 0.5 GB；1000 句分钟级 |
| 训练 | 只有状态头/阈值可训；10M 级小蒸馏可过夜 |

## 7. 待定项 / 风险（必须承认）

1. **D=2048 是否经得起 768→2048 投影**——原门槛来自 6 词玩具；阶段 0 消融直接判决。
2. **K/N≈0.13 是玩具标定**，36k 卡库里改用 `k_max` + 阈值 θ，不按比例硬套。
3. **FFN 键值语义 ≠ 文档的装配体**：Geva et al. 2021 的"key 检测输入模式、value 写输出分布"是本方案把 FFN 当概念卡的依据；能力保留多少由阶段 0 的 KL 判定。
4. 角色 role v0（仅层号）较原始；词性/槽位角色要等阶段 1 的语料统计出来再上。
5. 上下文卡机制是全新的，无先验结论可借（文档 §16.4 的教训：引用失败结论前先看机制在不在新设计里）。

---

## 8. 教师定稿：Qwen2.5-1.5B-Instruct（GGUF Q4_K_M，2026-12-19 实测）

- 路径：`F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf`（1.04 GB，339 张量）
- GGUF 头实测：arch=qwen2，**L=28，d=1536，d_ff=8960**，heads=12，kv_heads=2，ctx=32768，vocab=151936；tokenizer=byte-BPE(gpt2) pre=qwen2；norm=F32；FFN 三矩阵为 SwiGLU（gate/up 为 Q4_K，down 为 Q6_K）。
- 概念卡：**N = 28×8960 = 250,880**；key 1536→2048（P 投影）；value 1536；gate 行另存（保留 SwiGLU 门控）。
- 内存估算：key fp16 1.03 GB + value 0.77 GB + gate 0.77 GB ≈ **2.57 GB**（fp32 5.1 GB）；反量化教师 fp16 ≈3.1 GB。
- 取权重：`gguf` 包或 llama.cpp 反量化到 fp16（阶段 0 的 KL 以同一反量化教师为基线，不拿原版 fp16 比）。
- 检索权重：`s_j = <q̂, key_j>`，`w_j = silu(<q, gate_j>) · max(0, s_j − θ_l)`；`h += Σ w_j v_j`（v 归一化到单位长度避免缩放失衡，可选）。
- 计算量（含 gate）：每层 36.7+27.5 MFLOP ≈ 64 MFLOP，28 层 ≈ **1.8 GFLOP/token**，读 key+gate ≈ 64 MB/层 → 1.8 GB/token；带宽墙下约 15–30 tok/s 量级，诊断够用。

