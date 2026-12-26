# 重建式记忆 v3 交接文档（HANDOVER_RECON_V3）

> 2026-12-26。原机器：i5-12500H 12C16T / 15.7 GB / 无 CUDA / torch 2.5.1+cpu / Python 3.12。
> 接手：RTX 4060 或 RTX 5060（都按 8GB 显存算，5060 是 Blackwell sm_120，需要 CUDA 12.8+ 版 PyTorch）。
> 本文只讲**重建式记忆 v3（预训练小 LM 重建器）**：思路、全部进度、下一步。全局背景见 `HANDOVER_LEGACY.md`（旧版，仍有效，但注意它把 `retrieval_reconstruction_probe.py` 也叫 "v3 检索+按需重建"，和本文的 `v3_pretrained_lm` 不是一回事）。

---

## 0. 一句话

把 Qwen2.5-1.5B-Instruct 的旧上下文块压成 c 张「骨架卡」（L0 K/V 的注意力池化），回忆时用一个**预训练小 LM（Qwen2.5-0.5B）**重建出这 16 个 token → 重算 layer-0 K/V → 主模型其余照常算。
现在最好成绩 **ΔPPL +2.28%**（600 步、12.9k 语料、LoRA r8、c=4）；"可用"门槛是 **≤ +1.0%**；CPU 训练 95 token/s 太慢，需要 GPU 上 3000+ 步 + 更大语料来验证能不能过线。

---

## 1. 思路（为什么这么做）

### 1.1 ACN 的记忆压缩设定

- 上下文按 `G=16` token 分块。一个 16-token 块的 layer-0 K/V 原始大小：
  16 tokens × `nkv=2` 头 × `hd=128` × (K+V) × 4B = **32 KB**（fp32）。
- **骨架卡**：对每块用可学习 query 池化出 `c` 张卡（每卡 = nkv 头 × (K,V) × 128 = 512 个数）。c=4 时是 **8 KB**，即 **4× 压缩**。
  c 张卡可以再叠 int8 / int4 存（见 §6），与压缩相乘。
- 回忆（重建）：卡 → 小 LM 生成该块的 16 个 token → 用主模型的 embed/Wk/Wv 重算这些位置的 L0 K/V。
  评测时用 `forward_subset_recon`：**只在 layer-0 的 attention 里**，query 块 b 对旧块（b'<b）用重建 K/V，对当前块（含块内因果）用真 K/V；其余 27 层完全照常。
- 自检（oracle）：用真 token 重算 L0 K/V 时 PPL 与 full 一字不差（18.7460）→ 管线正确。

### 1.2 为什么从零训小 LM（v2）换成预训练 0.5B（v3）

v2（`reconstruction_memory_v2_tokenlm.py`，0.8M 参数、从头训）在 13.9k token 语料上：大模型过拟合、小模型欠拟合，自由生成 token 命中率只有 2.4–3.6%，最好 ΔPPL +2.18%（12000 步）。
v3 换 **Qwen2.5-0.5B（base，494M，d=896，24 层，14 head / 2 kv，d_ff 4864，vocab 151936，RoPE θ=1e6）**，利用它的语言先验，只训练：

1. `SkeletonEncoder`：`Q[nkv, c, hd]` 可学习 query 对块的 K/V 做 softmax 注意力池化 → `ks, vs [B, nkv, c, hd]`；
2. 线性投影 `Linear(128 → 896)`：把每个池化向量（P = nkv·2·c 个，c=4 → P=16）变成软前缀 token；
3. 可选 LoRA r=8（α=16）在 0.5B 的 attention q/k/v/o 上（24 层 × 4 投影，共 **1,081,344** 参数）；
4. 可选 G 个「位置查询」`queries [G,896]`（par 解码用）。

### 1.3 两种解码（`--arch`）

- **ar（自回归 teacher-forcing）**：输入 `[软前缀 P | emb(gold tokens[0:G-1])]`，第 i 位预测 token i。生成时逐 token 贪心（16 次前向）。
  问题：**exposure bias**——训练看真前缀、推理看自己输出 → TF 命中 17–21%，贪心只有 1.5–1.8%。
- **par（并行位置查询解码，推荐）**：输入 `[软前缀 P | queries G]` 一次前向，取 queries 位置的 hidden（[B,G,896]）经 `W_sub`（0.5B lm_head 行按受限词表取出）→ 16 个 token 一次出。
  没有 exposure bias：**TF 命中 = 贪心命中**，生成也快 ~5–10×（1024 token：6.7s vs 34.6s）。

受限词表 `W_sub`：只用语料里出现过的 token id（corpus.txt 1617 个；corpus_ext.txt 4868 个），CE 和 argmax 都在这个子空间。
token id ↔ 受限词表下标的映射用 `lut`（`LUT[token_id] = 行号`，设备无关；不要再用 GPU 上逐元素的 Python 字典推导）。

### 1.4 训练数据 & 评测协议（固定，不要混）

- 评测：`tokens[0:1024]`（文档前 1014 token 做条件），位置 `16..T-2`，目标 `i+1`；指标 PPL / acc。
- 训练：从 `tokens[1024:]` 切 512-token 切片 → 每片 32 个 16-token 块。
  - `data/corpus.txt`：13,910 token → 25 片 → **800 块**（12.9k train）；
  - `data/corpus_ext.txt`：66,802 token → 128 片 → **4,096 块**（65.8k train；词表 4868）。
    `corpus_ext` = corpus.txt + `RECORD..md` + `HANDOVER.md` + `README.md` + `ACN_MATH_PROPOSALS.md` + `data/docs/*.md`（**排除 ARCH_SPEC.md**，它与测试切片 44/44 重叠）；已核对前 1024 token 与 corpus.txt 完全一致，无泄漏。
- 基线（T=1024，同一测试切片）：
  - 官方 Qwen2.5-1.5B-Instruct bf16：**PPL 18.7471 / acc 44.19%**
  - 官方 int8 卡片 full attention（本机 CPU）：**PPL 18.7460 / acc 43.99%**
- 每次训练记录 `resource`：peak RSS（`peak_rss_mb`）、CPU 秒、wall 秒、线程数；`--device cuda` 还记 `cuda_max_alloc_mb` / `cuda_max_reserved_mb`。

---

## 2. 全部进度（v3，T=1024 测试切片）

### 2.1 v3 结果表

| 运行 | arch | c | P | 可训参数 | 步数 | 训练时间 | TF 测试 | 贪心/生成 | 生成耗时 | PPL (acc) | ΔPPL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 冻结 LM | ar | 4 | 16 | 116,608 | 300 | 438.7 s | 17.29% | 1.76% | 34.6 s | 19.5963 (43.30%) | +4.54% |
| 冻结 LM | ar | 2 | 8 | 116,096 | 300 | 347.7 s | 21.39% | 1.46% | 24.7 s | 19.7495 (43.40%) | +5.35% |
| 冻结 LM | par | 4 | 16 | 130,944 | 300 | 452.7 s | 5.27% | 5.27% | 6.7 s | 19.4639 (43.00%) | +3.83% |
| 冻结 LM | par | 2 | 8 | 130,432 | 300 | 850.3 s | 4.20% | 4.20% | 2.6 s | 19.5727 (42.90%) | +4.41% |
| **LoRA r8（小语料）** | par | 4 | 16 | **1,212,288** | 600 | 1635.6 s | 5.57% | 5.57% | 5.8 s | **19.1732 (43.20%)** | **+2.28%** |
| LoRA r8（ext 语料） | par | 4 | 16 | 1,212,288 | 600 | 1382.1 s | 8.20% | 8.20% | 4.8 s | 19.4120 (43.30%) | +3.55% |
| LoRA r8 短测 | par | 8 | 32 | 1,213,312 | 200 (batch 8) | 458.8 s | 3.52% | 3.52% | 6.0 s | 20.1299 (42.60%) | +7.38% |

- 所有 run 的 batch=16（除最后一行 8）、lr 1e-3（LoRA lr 3e-4）、threads 8 或 12，详细见 `runs/reconstruction_memory_v3_*.json` 与 `reconstruction_memory_v3_*.log`。
- 资源行：
  - 冻结 ar（c=4,c=2）：peak RSS 7630 MB，CPU 7065.8 s，wall 883.1 s，12 线程
  - 冻结 par（c=4,c=2）：peak RSS 6960 MB，CPU 9010.4 s，wall 1361.7 s，12 线程
  - LoRA par 小语料：peak RSS 6313 MB，CPU 9870.2 s，wall 1680.2 s，8 线程
  - LoRA par ext：peak RSS 6687 MB，CPU 7759.0 s，wall 1424.6 s，8 线程
  - c=8 短测：peak RSS 5408 MB，CPU 2957.1 s，wall 508.6 s，8 线程
- 训练末 batch CE（每 25 步打印，小 batch 噪声大，看趋势）：AR 冻结 3.62 / 3.40；par 冻结 4.99 / 4.98；LoRA 小语料 **3.57**；LoRA ext **4.87**；c=8 短测 ~4.3–5。
- 注：ext 那轮只跑了 600 步 = 2.3 epoch（小语料 600 步 ≈ 12 epoch）；要吃完 66k 语料需 ≈3000 步。
- 注：`tf_ce`（held-out CE）是后来才加进输出的，早期 run 的 JSON 里没有这个字段，但日志里有训练 batch CE。

### 2.2 参考：之前从零训的 v2 / 检索（旧 HANDOVER 原文摘抄）

| 配置 | 指标 |
|---|---|
| v2 token-LM（0.8M，从头训）c=4, L0, 2000 步 | +3.57%（token acc 2.1%） |
| v2 同上 12000 步 | **+2.18%**（teacher-forced 97.5%，自由生成 2.5%） |
| v2b par（d=128）6000 步 c=2 / c=4 | +4.10% / +3.59%（token acc 3.0% / 3.6%） |
| v2b 缩小模型 6000 步 | +2.84%（测试 acc 2.4%） |
| 检索+按需重建（仅 L0）W=4,k=4 / W=2,k=6 / W=1,k=8 | recon PPL 18.8169 / 18.7743 / **18.7204**；exact 对照 18.7780 / 18.7722 / 18.7609 |

---

## 3. 关键发现（给接手的人，少走弯路）

### 3.1 exposure bias 是 AR 的头号问题，par 解掉它

AR 冻结 300 步：TF 测试 17–21%，贪心 1.5–1.8%（物理上：错一个 token 后面全崩）。par 用位置查询一次并行出 16 个，**TF == 贪心（5.27%）**，同样 300 步 ΔPPL 比 AR 好 0.7 个点，生成快 5 倍。后续 arXiv 里 Gist/ICAE/xRAG/AutoCompressor 都是整 LM 微调（LoRA 或全量），没有人像我们一样"冻结 LM 只训投影"。

### 3.2 LoRA 是有效的（600 步：+3.83% → +2.28%）

1.08M LoRA（attention q/k/v/o，r=8，α=16）+ 0.13M 前缀编码器 = 1.21M 可训参数（0.25% LM 体量）。CE 4.99 → 3.57，ΔPPL +3.83% → +2.28%。
**下一步显然可以加 MLP LoRA（gate/up/down）和 r=16**：现在的 `apply_lora()` 只遍历 `self_attn`，要加 MLP 只需在 `apply_lora` 里再对 `layer.mlp.{gate_proj,up_proj,down_proj}` 包装 `LoRALinear`（已支持任意 nn.Linear）。

### 3.3 ΔPPL 跟的是重建 CE，不是 argmax 命中率

par 系列（同一评测）：

| 运行 | 末次 CE | 测试 token 命中 | ΔPPL |
|---|---|---|---|
| par 冻结 c=4 | 4.99 | 5.27% | +3.83% |
| par 冻结 c=2 | 4.98 | 4.20% | +4.41% |
| LoRA 600 步，小语料 | **3.57** | 5.57% | **+2.28%** |
| LoRA 600 步，ext 语料 | 4.87 | **8.20%** | +3.55% |

解释：下游 PPL 取决于错 token 的嵌入离真值多远（K/V 几何）。CE 低 ⇒ 即使 argmax 错，也多为"近失"（真 token 概率高、近义/同主题），K/V 偏得少；命中率只数完全命中。**所以：用 held-out CE 当便宜的代理指标（已加 `tf_ce`），ΔPPL 当终局指标，token 命中率只作参考。** AR 的 TF CE 是"看真前缀"条件化的，不可与贪心/ΔPPL 对照。
（ext 那轮还有三个混淆：词表 1617→4868、只 2.3 epoch、加入的是别的文档；再加上单切片噪声，+3.55% 不能直接当"数据多害了"。）

### 3.4 数据 ×5 但步数没跟上 = 白给

ext 600 步只有 2.3 epoch，CE 没到 3.57（停在 4.87）→ ΔPPL 变差。结论：**加数据必须同步加步数**（≈3000 步 × 16 batch ≈ 1.5M token 训练量，CPU 上要 ~2 小时；GPU 上是分钟级）。

### 3.5 其它

- 单条 1024-token 切片的 ΔPPL 有 ±1% 级别的切片噪声；真判定要 8 切片均值（旧 HANDOVER 的 8 切片协议）。当前脚本只评 `--text` 的前 1024 token，多切片需要自己换文件或小改脚本。
- oracle 自检：真 token 重算 K/V → 与 full 完全一致，管线无误。
- `--card-bits 4`：对池化后的骨架卡做 per-row 对称 int 假量化（STE，QAT / PTQ 均可），只冒烟过（2 步可跑），**没正式训练过**。

---

## 4. 存储账与"可用"标准（叠 int4 版本）

每 16-token 块、layer-0 K/V（fp32）：

| 存储 | 字节/块 | vs fp32 全量 | vs int8 全量 |
|---|---|---|---|
| fp32 全量 | 32 KB | 1× | — |
| int8 全量（官方卡片） | 8 KB | 4× | 1× |
| c=4 骨架 fp32 | 8 KB | 4× | 1× |
| c=4 骨架 int8 | 2 KB | 16× | 4× |
| **c=4 骨架 int4** | **~1 KB** | **32×** | **8×** |
| c=2 骨架 int4 | ~0.5 KB | 64× | 16× |

重建与量化正交、可相乘（骨架卡本身可 int8/int4 存）。

**实测纯量化基线**（`kv_quant_probe.py`，同一 T=1024 测试切片，只量化 layer-0 K/V 的旧块）：

| 方案 | 字节/块 | 压缩 | PPL | acc | ΔPPL |
|---|---|---|---|---|---|
| fp32 全量 | 32 KB | 1× | 18.7460 | 43.99% | 0 |
| int8，per-token | 8 KB | 4× | 18.6750 | 43.69% | −0.38%（≈免费） |
| int4，per-token | 4 KB | 8× | 25.3935 | 40.62% | **+35.46%** |
| int3，per-token | 3 KB | 10.7× | 798.78 | 12.12% | +4161% |
| int2，per-token | 2 KB | 16× | 35.1558 | 35.95% | +87.54% |
| int8，KIVI（K per-channel） | 8 KB | 4× | 18.7361 | 43.89% | −0.05%（≈免费） |
| int4，KIVI | 4 KB | 8× | 1625.59 | 5.16% | +8572% |
| int2，KIVI | 2 KB | 16× | 2361.68 | 3.97% | +12498% |

结论：**int8 K/V 基本免费（4×）；int4 直接量化根本不是免费的**（per-token 也 +35%，按 channel 崩到 +8572%）。
- 4× 预算：int8 纯量化（−0.38%）比现在的重建（+2.28%）好；
- 8× 以上纯量化崩，而重建 c=4 在 16×（卡 int8）/32×（卡 int4）仍是 +2.28% 量级（int4 卡 PTQ 实测几乎不涨，见 §5.5）→ **重建式记忆的价值区间在 16×–32×**。
- 验收：在 16×–32× 区间 ΔPPL ≤ **+1.0%** 算可用；≤ +0.3% 真可用（8 切片均值，std<0.5%）；并附同字节纯量化对照（`kv_quant_probe.py` 可复现上表）。
- 现在：最好 **+2.28%**（≈ 2.3 倍差距）。**PTQ 好消息**：c=8 ckpt 加 `--card-bits 4`（不重训）tf_ce 6.4578→6.4624、ΔPPL +7.38%→+7.21% → 骨架卡 int4 几乎免费。

---

## 5. 代码 / 命令

### 5.1 关键文件（都在 `acn-selector/`）

| 文件 | 说明 |
|---|---|
| `reconstruction_memory_v3_pretrained_lm.py` | **本次主角**：v3 训练/评测脚本；参数见下 |
| `kv_quant_probe.py` | 纯量化 K/V 基线探针（int8/4/3/2；row / kivi / chan / g32 / g64） |
| `runs/kv_quant_*.json` | 上述基线结果 |
| `LESSONS_LEARNED.md` | 经验教训（踩坑清单，接手先读） |
| `reconstruction_memory_v2_tokenlm.py` | 旧 v2 从零训小 LM；被 v3 import：`SkeletonEncoder`、`FixedMem`、`l0_kv` |
| `reconstruction_memory_probe.py` | `forward_subset_recon` + `recon_attn`（**已修 device**：pos/causal 用 H.device） |
| `summary_card_all_layers_probe.py` | `ppl_acc`（**已修 device**：ep 用 tids.device） |
| `acn_infer_v2.py` | `Cards`（支持 device/dtype）+ `forward`（full attention） |
| `eval_cards_official.py` | 基线复现：`--device cuda` 已支持 |
| `export_cards_bf16.py` | 从官方 bf16 safetensors 导出 int8 卡片（必须显式传 `--safetensors --out`） |
| `data/corpus.txt` | 13,910 token，测试=前 1024，训练=1024 之后切 512 |
| `data/corpus_ext.txt` | 66,802 token，测试切片同样前 1024（已验证一致） |
| `runs/reconstruction_memory_v3_*.json` | 所有 v3 结果（配置、tf_acc、token_acc、ppl、delta、resource） |
| `runs/checkpoints/*.pt` | 已存 ckpt（见 5.3） |
| `reconstruction_memory_v3_*.log` | 训练日志（每 25 步的 ce/tf_acc） |

### 5.2 v3 脚本参数

```
--device cpu|cuda          默认 cpu（cuda 路径是新写的，见 §6 注意）
--arch ar|par              par = 并行 queries（推荐）；ar = teacher forcing
--cs 4,2                   逗号分隔，每个 c 训练一次（每次会重置 LoRA）
--G 16 --T-train 512 --T-test 1024 --train-start 1024
--batch 16 --steps 300 --lr 1e-3 --threads 12
--lora-r 8 --lora-alpha 16 --lora-lr 3e-4 --lora-targets q_proj,k_proj,v_proj,o_proj
--lora-mlp                 LoRA 也加到 MLP gate/up/down（参数约 ×4）
--card-bits 32|8|4         骨架卡假量化位数（32=不量化）
--save-ckpt                存 runs/checkpoints/<out stem>_c<c>.pt
--load-ckpt PATH           加载 ckpt（prefix + lora；c 必须与 --cs 一致）
--eval-only                不训练，只加载 ckpt 后评测（PTQ 用）
--test-start N             测试切片起点：tokens[N : N+T_test]（默认 0）
--dump-blocks N            打印前 N 个测试块的重建文本 vs 原文（定性检查）
--small-model              0.5B 模型目录（默认写死原机器路径，必须传）
--tokenizer                原机器路径写死，必须传（可用 Qwen2.5-1.5B-Instruct 的 tokenizer.json）
--cards 卡片目录（默认 cards15b_int8_official）
--text / --out / --skip-gen
```

### 5.3 checkpoint 格式（`runs/checkpoints/<stem>_c<c>.pt`）

`torch.load(path, map_location="cpu")` 得 dict：
- `c`, `P`, `arch`, `lora_r`, `card_bits`；
- `prefix`：`PrefixEncoder.state_dict()`（`enc.Q [nkv,c,hd]`、`proj.weight [896,128]`、`proj.bias [896]`、`queries [G,896]`）；
- `lora`：list of tensors，按层、按 target 顺序：每层 `[A_q, B_q, A_k, B_k, A_v, B_v, A_o, B_o]`，`A: [r, in]`，`B: [out, r]`（加载时按同序 copy 回 `apply_lora` 后的参数即可）。
已有 ckpt：`reconstruction_memory_v3_par_lora_c8_200_c8.pt`（c=8，200 步，小语料；可用来练加载/PTQ/续训）。

### 5.5 ckpt 加载 / PTQ 评测示例（CPU，已验证）

```powershell
py -3.12 reconstruction_memory_v3_pretrained_lm.py --load-ckpt runs/checkpoints/reconstruction_memory_v3_par_lora_c8_200_c8.pt `
  --eval-only --cs 8 --card-bits 32 --arch par --lora-r 8 --lora-lr 3e-4 --batch 16 --T-test 1024 `
  --threads 8 --dump-blocks 3 --out runs/eval_c8_ckpt_ptq32.json
# → tf_acc 3.52% / tf_ce 6.4578 / ΔPPL +7.38%（与初次训练一致）
# 同一条把 --card-bits 32 改成 4（int4 卡 PTQ）→ tf_ce 6.4624 / ΔPPL +7.21%（几乎无代价）
# 定性：dump 出的重建文本多半是 "（（（（…" / 空格 —— 高命中率大半是高频 token，别被 acc 骗了
```

### 5.4 复现命令（CPU，原机器）

```powershell
$env:USE_TF='0'; $env:PYTHONIOENCODING='utf-8'
cd acn-selector
py -3.12 reconstruction_memory_v3_pretrained_lm.py --text data/corpus.txt --arch par `
  --lora-r 8 --lora-lr 3e-4 --steps 600 --batch 16 --cs 4 --lr 1e-3 `
  --T-test 1024 --threads 8 --save-ckpt --out runs/reconstruction_memory_v3_par_lora.json
# -> 19.1732 / acc 43.20% / +2.28% / token acc 5.57%（本次最佳）
```

---

## 6. GPU 接手清单（RTX 4060 / 5060，8GB）

### P0 环境 + 基线（0.5–1 天）

```powershell
# RTX 5060 必须 cu128（Blackwell sm_120）；4060 用 cu128 也可以
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy tokenizers==0.19.1 psutil requests safetensors modelscope "transformers>=4.44"
$env:USE_TF='0'; $env:PYTHONIOENCODING='utf-8'
python check_env.py

# 权重（model 下载）
python -c "from modelscope import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', cache_dir='models'))"
python -c "from modelscope import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B', cache_dir='models'))"

cd acn-selector
python export_cards_bf16.py --safetensors ..\models\Qwen\Qwen2.5-1.5B-Instruct\model.safetensors --out cards15b_int8_official
python eval_cards_official.py --cards cards15b_int8_official --tokenizer ..\models\Qwen\Qwen2.5-1.5B-Instruct\tokenizer.json --text data/corpus.txt --T 1024 --device cuda
# 期望 PPL ≈ 18.7460 / acc ≈ 43.99%（GPU fp16 卡片末位可能略不同，记录实际值）
```

（`snapshot_download` 的具体目录名以你机器上 `models/` 下的实际文件夹为准；`--tokenizer` 用 Qwen2.5-1.5B-Instruct 里的 `tokenizer.json`，`--small-model` 用 Qwen2.5-0.5B 目录。）

### P1 v3 GPU 冒烟（30 分钟）

⚠️ `--device cuda` 是**在无 CUDA 的机器上写的**，只做过 CPU 回归（CPU 冒烟通过），**没在真 CUDA 上跑过**。先跑 50 步确认：

```powershell
python reconstruction_memory_v3_pretrained_lm.py --device cuda `
  --tokenizer ..\models\Qwen\Qwen2.5-1.5B-Instruct\tokenizer.json `
  --small-model ..\models\Qwen\Qwen2.5-0.5B `
  --text data/corpus.txt --arch par --lora-r 8 --lora-lr 3e-4 `
  --steps 50 --batch 16 --cs 4 --lr 1e-3 --T-test 1024 --threads 8 --save-ckpt `
  --out runs/v3_cuda_smoke.json
```
期望：`[full] PPL≈18.746`；打印 `teacher-forced test acc/ce`；`[resource] cuda max_alloc ...`。
显存提醒：cards 的 embed 是 fp32（约 0.93 GB），0.5B fp32 约 2 GB，W_sub 小，batch16 激活若干百 MB；若 OOM → 把 `--batch` 降到 8（或给 0.5B 改 bf16/fp16 —— 还没实现）。
如果报 device mismatch，多半是某处 `torch.*` 张量没带 device；本包已把 `forward_subset_recon`、`ppl_acc`、`l0_kv` 的 device 修好，请把报错原样记下来再改。

### P2 主实验：3000 步 + ext 语料（GPU 上分钟~几十分钟级）

```powershell
python reconstruction_memory_v3_pretrained_lm.py --device cuda ... `
  --text data/corpus_ext.txt --arch par --lora-r 8 --lora-lr 3e-4 `
  --steps 3000 --batch 16 --cs 4 --lr 1e-3 --T-test 1024 --save-ckpt `
  --out runs/v3_cuda_ext_3000.json
```
记录：tf_ce、token_acc、PPL、ΔPPL、显存、wall。
判读：
- 若 **ΔPPL ≤ +1.0%** → 方向成立，进入多切片复核 + int4 叠加；
- 若 CE 已经压到 ~3 以下但 ΔPPL 仍 > +1.5% → 架构/目标问题，转 §6.1 备选；
- 若 CE 停在 4~5 下不去 → 优化/模型容量问题（先加 MLP LoRA、调 lr）。

### P3 叠加与改进（每项都要带基线、资源）

1. **int4 骨架卡**：`--card-bits 4` 可 QAT（训练时假量化）；也可 PTQ（`--load-ckpt … --eval-only --card-bits 4`，见 §5.5）。已在 c=8 ckpt 上做过 PTQ（几乎免费）。全量同字节对照用 `kv_quant_probe.py`。
2. **MLP LoRA**：扩展 `apply_lora()` 到 `layer.mlp.{gate_proj,up_proj,down_proj}`（把 `for name in targets` 改成也查 mlp），并试 r=16。
3. **Scheduled Sampling（AR）**：两遍前向（先用 TF logits 采样出输入，再前向算 loss），把 AR 的 17–21% TF 能力转成生成能力；论文 arXiv:1506.03099。
4. **`--cs 8`（2× 压缩）**：比 c=4 好学的对照，用来判断"是架构问题还是 c=4 太狠"——200 步短测不够（已试，+7.38%，只 1/6 计算量，不能下结论）。
5. **多切片评测**（8 切片），降低 ±1% 噪声。

### 6.1 备选方向（如果 P2 过不了线）

- 下游蒸馏：对齐主模型 full-context 的分布（Gist / xRAG 思路）；
- 换目标：回归 token embedding（MSE）再最近邻，替代 4868 类 CE；
- 换更大的语料（10M+ token 中文，魔搭 / zhwiki）—— 现有 66k 还是太小；
- 编码器升级：`SkeletonEncoder` 目前只有 c 个注意力池化向量，可换小 Transformer/MLP 产 latent code。

### 6.2 记住的红线

- 每次对比必须带官方基线（bf16 18.7471/44.19%；int8 18.7460/43.99%）；
- 记录 RSS/显存、CPU/GPU 时间、wall、线程；
- 评测切片固定 tokens[0:1024]，训练只用 tokens[1024:]；
- 负结果也写进 `runs/*.json` / 文档；
- 代码只进 Gitee `craftedegg/acn-selector`；大文件（权重、卡片、语料）走网盘/GitHub Release，不进 Gitee。

---

## 7. 坑（新+旧，全部踩过）

1. 原机器路径全部写死：`--tokenizer`、`--small-model` 都必须显式传（默认指向 `D:\Users\Administrator\...` 或 `C:\Users\Student\...`）。
2. `USE_TF=0`、`PYTHONIOENCODING=utf-8` 每次都要设。
3. `tokenizers==0.19.1`；`transformers>=4.44`（`AutoModelForCausalLM` 需要）。
4. RTX 5060 = Blackwell (sm_120)：旧 cu121/cu124 轮子会 "no kernel image"；用 cu128。4060 两者皆可。
5. `export_cards_bf16.py` 默认参数是旧路径，必须显式传 `--safetensors --out`。
6. 评测切片/训练切片别混；`data/corpus_ext.txt` 前 1024 token 与 corpus.txt 已核对一致。
7. `data/docs/ARCH_SPEC.md` 与测试切片 44/44 重叠——**不要**拿它进训练（corpus_ext 已排除）。
8. AR 的 TF 准确率和贪心准确率不是一回事（exposure bias）；报告 `token_acc` 时注明解码方式。
9. 不要用 Python dict 逐元素映射 GPU 上的 token id（慢/错）；用 `lut` 查找表（脚本里的 `lut` / `vocab_t` 即此）。
10. `--device cuda` 未在真 CUDA 上验证过（见 P1）；`Cards` 在非 cpu 设备上默认 dtype=fp16，v3 脚本里显式传了 `dtype=torch.float32`（若显存紧可再议）。
11. 旧文档 `HANDOVER_LEGACY.md` 里的 "v3" 指 `retrieval_reconstruction_probe.py`（检索+按需重建），和本文件的 `reconstruction_memory_v3_pretrained_lm.py` 是两条线。
12. `ppl_acc` 的 `ep` 已改成 `device=tids.device`；在 CUDA 上 `torch.exp(torch.tensor(nll))` 返回 CPU 浮点，无碍。

---

## 8. 目录与论文

- 数据：`data/corpus.txt`、`data/corpus_ext.txt`；结果：`runs/reconstruction_memory_v3_*.json`；日志：`reconstruction_memory_v3_*.log`。
- 论文（arXiv，均已核对）：
  - Learning to Compress Prompts with Gist Tokens — 2304.08467
  - In-context Autoencoder for Context Compression (ICAE) — 2307.06945
  - xRAG: Extreme Context Compression with One Token — 2405.13792
  - Adapting Language Models to Compress Contexts (AutoCompressor) — 2305.14788
  - UniGist — 2509.15763；Gist 综述 — 2412.17483
  - Compressive Transformer — 1911.05507；Memorizing Transformers — 2203.08913
  - Scheduled Sampling — 1506.03099
- 旧背景：`HANDOVER_LEGACY.md`（ACN 全局、摘要卡失败、检索、serving）、`EXPECTATIONS.md`、`docs/RECORD.md`。
