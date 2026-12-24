# 方向 1 预检报告：可学习检索打分头（learned selection head）有没有空间？

日期：2026-12-24 ｜ 模型：Qwen2.5-1.5B-Instruct Q4_K_M → int8 卡片库
评测/诊断数据：`data/corpus.txt` 前 1024 token，recent=32，候选 = 比 query 早 32 以上的 token
脚本：`diag_oracle_retrieval.py` `diag_selection_room.py` `diag_greedy_oracle.py` `diag_head_usage.py`
原始数据：`runs/oracle_retrieval_diag.json` `runs/selection_room_diag.json` `runs/greedy_oracle_diag.json` `runs/head_usage_diag.json`

## 结论（先说）

**为"top-k 选卡"训练一个打分头，在当前设定下没有可测的改进空间，建议不做。**
问题不在排序算法，而在卡片表示：按注意力权重排序的 oracle 与现有点积 top-K **完全一致**（因为
attention 权重 p = softmax(q·k/√d) 本来就是点积分数的单调函数）。

## 诊断 1：按注意力权重的 oracle == 点积 top-K

对每层 12 头，计算候选集 C={j ≤ i−32} 上的归一化真实注意力 p，比较：

- 点积 top-K（我们的做法）
- 按真实 p 的 oracle top-K

覆盖的候选注意力质量（mass）与注意力输出的相对误差 **逐层逐 K 完全相同**

| 层 | K=16 dot mass / oracle mass | K=64 dot mass / oracle mass | K=64 输出 rel dot / oracle |
|---|---|---|---|
| L00 | 0.660 / 0.660 | 0.826 / 0.826 | 0.684 / 0.684 |
| L05 | 0.788 / 0.788 | 0.876 / 0.876 | 0.836 / 0.836 |
| L13 | 0.819 / 0.819 | 0.909 / 0.909 | 0.921 / 0.921 |
| L20 | 0.738 / 0.738 | 0.873 / 0.873 | 0.549 / 0.549 |
| L27 | 0.501 / 0.501 | 0.756 / 0.756 | 0.391 / 0.391 |

（表格仅摘录；全 28 层见 JSON。L00 输出范数极小，rel 值不稳，不参与结论。）

因为 top-K 是单调变换不变的，**用"拟合注意力权重"作为监督目标，最优解就是 Identity，学不出提升**。

## 诊断 2：value-aware 选法能不能更好？（输出误差上限）

既然权重排序已最优，唯一可能的余量在"值"：同样注意力质量，不同 V 方向对输出误差影响不同。测了：

| 方法 | L13 K64 rel error | L20 K64 | L27 K64 |
|---|---|---|---|
| dot top-K（p 排序） | 0.084 | 0.110 | 0.173 |
| p·‖v‖ 排序 | 0.082 | 0.109 | 0.200（更差） |
| p·(v·target) 排序 | 0.224 | 0.415 | 0.207（更差） |
| 贪心选子集最小化输出误差 | 0.189 | 0.691 | 2.933（明显更差） |

- p·‖v‖ 与点积几乎持平（L13 −2%，L27 +16%）。
- p·proj 与贪心子集选择在 K=64 反而更差（贪心每步 myopic，且重归一化权重会漂）。
- 结论：**没有证据表明 value-aware 打分头能稳定赢过点积 top-K**。

## 诊断 3：压缩卡为什么救不了（information-limited，不是 ranking-limited）

块级均值压缩卡（B=4：key=块尾 K、value=块内 V 均值）即使用**真实注意力权重**去选块，输出相对误差
仍高达 **0.42–2.65**（各层见 JSON，L13=0.58、L20=1.00、L27=0.52）。原因：块内 V 被平均后
无论怎么选都复原不了完整注意力输出。**打分头只能改排序，救不了表示本身。**

## 诊断 4：按 head 分预算（DuoAttention 式门控）空间也有限

每层每 head 的候选注意力质量（比近窗更早的位置占的注意力比例，T=1024）：

- 仅 **8 / 336** 个 head 的候选质量 < 0.05（近乎纯 streaming head）
- 仅 **12 / 336** < 0.10
- **292 / 336** > 0.30

说明大多数 head 实质用到远端，可省下的"完全不检索"的 head 很少。

## 建议的替代路线（按可行性）

1. **学"卡的值/表示"，不是学排序**：块内多向量摘要（multi-vector summary）、可学习的 value 投影、
   或低秩 KV（MLA 式）——用蒸馏重训这些摘要参数。
2. **KV 驱逐策略**（H2O / SnapKV / StreamingLLM 式）：把 `budget_window` 的 FIFO 换成"重击者 + sink + 窗口"。
3. **端到端训练稀疏注意力**（NSA）：同时改变 key/value 与选择器，代价是继续预训练。

## 复现

```powershell
py -3.14 diag_oracle_retrieval.py    # oracle == dot，block-mean oracle 误差
py -3.14 diag_selection_room.py      # p*||v|| / p*proj 启发式
py -3.14 diag_greedy_oracle.py       # 贪心 oracle
py -3.14 diag_head_usage.py          # 每 head 候选注意力质量
```
