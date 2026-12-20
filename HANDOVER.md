# 交接说明

给接手的人/agent：这里写清楚**哪些验证过、哪些没有**。

## 一、已实测、可信的部分

在 Qwen2.5-7B-Instruct Q4_K_M 上跑过完整流程（CPU，Xeon X5675，4 核）：

| 方案 | 保留神经元 | acc@1 | PPL | 相对教师 |
|---|---|---|---|---|
| 教师原样 | 100% | 38.6% | 51.55 | 1.00× |
| oracle 上界 | 50% | 37.0% | 52.51 | 1.02× |
| 选择器 f=0.5（v2） | 50% | 35.4% | 58.75 | 1.14× |
| 选择器 f=0.25（专项） | 25% | 26.8% | 111.56 | 2.16× |
| cos 相似度 | 50% | 9.4% | 2411 | 47× |

对应脚本：`stage4_train_all.py`（训练）、`stage2c_ffn_e2e.py`（评测）。
数据：`runs/sel_0.5/`、`runs/sel_0.25/` 权重；`REPORT.md` 有完整实验记录。

## 二、**没有验证过**的部分（接手请先看这里）

### 1. `acn_infer.py` 推理引擎 —— 一次都没跑通
代码写完了，但**从未成功生成过一个 token**。过程中修了两个 int8 反量化的 bug：
- `embed_scale.npz` 的键名是 `scale`，层文件是 `{k}_scale`
- `dict.get(k, d[k])` 的默认值会被**立即求值**，导致 KeyError

第二个 bug 修复后的版本在本地 `acn_infer.py`，但**尚未在服务器上验证**。
接手第一步建议：

```bash
cd acn-lab-main
.venv/bin/python -c "
import numpy as np, torch, acn_infer as A
q=np.random.randint(-127,127,(4,8)).astype(np.int8); s=np.ones((4,1)).astype(np.float16)
print(A._deq(q, {'k_scale': s}, 'k', torch.float32).shape)
print(A._deq(q, {'scale': s}, 'embed', torch.float32).shape)
"
```

两个都打印 `torch.Size([4, 8])` 才算过。然后再跑：

```bash
taskset -c 0-3 .venv/bin/python acn_infer.py --cards cards7b \
  --sel-dir runs/sel2 --sparsity 0.5 \
  --tokenizer models/tokenizer_qwen2.5-7b/tokenizer.json \
  --prompt "你好" --max-new 3 --threads 4
```

### 2. GPU 路径 —— 完全没测
`--device cuda` 分支从没运行过。4060（8 GB）上 7B 的 int8 卡片 6.9 GB，**放不下**，
建议先用 1.5B（约 1.5 GB）跑通。

### 3. `export_cards.py` —— 跑通过一次
7B int8，699 秒，6.9 GB，产物在服务器 `cards7b/`。但**没有做过精度校验**
（导出的卡片前向结果 vs 原 GGUF 前向结果是否一致，未比对）。

### 4. ACN-0 整机 —— 不存在
上下文卡、状态 `s_t`、gap 沉默出口只在 `ARCH_SPEC.md` 里有设计，**没有代码**。
现在的 `acn_infer.py` 只是"attention 原样 + 稀疏 FFN"。

## 三、服务器上的东西

```
~/acnlab/acn-lab-main/
  models/           Qwen2.5-7B-Instruct-Q4_K_M.gguf (4.4G) + tokenizer
  cards7b/          导出的卡片库，int8，6.9G
  runs/sel/         f=0.5 第一版（1536 tok / 15 ep / h128 / MSE）
  runs/sel2/        f=0.5 第二版（2048 tok / 20 ep / h256 / BCE）← 最好的一版
  runs/sel3/        f=0.25 专项
  runs/*.json       所有评测结果
  logs/*.log        运行日志
  stage*.py         实验脚本
```

## 四、已知坑

- `tokenizers<1`：新版删了 `.encode().ids`，`setup.sh` 已锁版本
- `stage2c` 的教师基线原本是**硬编码的旧数字**，已改为 `none:1.0` 实测
- 7B 的 `d=3584`、`d_ff=18944`，卡片比 1.5B 大 2.4 倍（6.9 GB vs 1.5 GB）
- 选择器**必须按目标稀疏度训练**，用 f=0.5 的选择器扫 f=0.25 会从 111 掉到 152
- 训练日志里打印的 `recall@50%` 对按 25% 训的选择器**不是对应指标**，看 PPL

## 五、发布状态

Gitee 仓库 https://gitee.com/craftedegg/acn-selector 已发布 **v0.1.0**，
但那个版本**不包含** `export_cards.py` 和 `acn_infer.py`（发布后才写的）。
本地 `acn-toolkit.zip` 是最新的，包含这两个脚本。

GitHub 未发布（没有令牌）。
