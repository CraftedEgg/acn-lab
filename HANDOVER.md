> 2026-12-26 更新：最新主攻线为**重建式记忆 v3（预训练 Qwen2.5-0.5B 当重建 LM）**，请看 **HANDOVER_RECON_V3.md**；本文是全局/旧版交接，仍有效。

# ACN 研究交接文档（HANDOVER）

> 更新：2026-12-26。对应 Gitee `craftedegg/acn-selector` 最新提交 **537ed0b**。
> 原机器：Windows / i5-12500H 12C16T / 15.7 GB RAM / 无 CUDA / Python 3.12 / torch 2.5.1+cpu。
> 接手机器：RTX 5060（Blackwell, sm_120）。

---

## 1. 我们在做什么

把预训练 Transformer（**Qwen2.5-1.5B-Instruct**）往 ACN 架构方向改造。原始设想（见 `docs/RECORD.md`）：

1. **内容寻址卡片**：把上下文/记忆存成卡片，按 query 检索（top-k），而不是全量 KV；
2. **重建式记忆**：不存原文，只存可重建的“骨架”，回忆时用小模型重新生成细节（允许记错）；
3. **沉默 / 标量状态**：默认沉默，只有高置信才吐 token；常驻标量状态 `s_t` 调制阈值；
4. **压缩**：每 16-token 块压成 c 张 summary 卡（目标 4×）。

关键原则：**任何对比都必须带官方 Qwen 基线**；每次记录显存/内存、耗时、线程数。

---

## 1.5 本次交付范围与模型选择（重要）

- **本次只发 `acn-handover.zip`（0.43MB，微缩版），不含 1.4GB 的 `acn-cards15b_int8_official.zip`**（同学不愿花流量下载）。
- 同学机器上有 **Qwen3.5-9B**：可以当作独立对照/聊天模型（4bit GGUF），但**本包全部脚本与结果基于 Qwen2.5-1.5B-Instruct**（28 层、d=1536、12 头/2 KV 头、d_ff=8960、vocab 151936、RoPE θ=1e6）。Qwen3.5-9B 结构参数不同，不能直接套本包的 int8 卡片管线；而且 9B 在 5060 8GB 上 fp16 放不下（约 18GB），int8 也约 9GB，只能 4bit GGUF 推理。
- 获取 Qwen2.5-1.5B 卡片的两条路：
  1. 下载官方 Qwen2.5-1.5B-Instruct 权重（约 3GB，modelscope）→ `python export_cards_bf16.py --safetensors <...>/model.safetensors --out cards15b_int8_official`（几分钟）；
  2. 之后另行传 `acn-cards15b_int8_official.zip`（1.4GB）。
- 若坚持只用本地 Qwen3.5-9B：需要单独做模型适配（读 config、改写 Cards/导出/注意力，并解决显存），不属于本交接包既定路线，建议先单独评估。

---

## 2. 已确认的数字（全部 T=1024 文档切片 tokens[0:1024]，位置 16..T-2）

### 2.1 基线与 int8 卡片（无损）

| 配置 | PPL | acc@1 | 前向 | 说明 |
|---|---|---|---|---|
| 官方 Qwen2.5-1.5B-Instruct bf16 | **18.7471** | **44.19%** | — | 文档基线（另一台机器） |
| 官方 int8 卡片 full attention（本机） | **18.7460** | **43.99%** | 8–10 s | 同一权重导出 int8，基本无损 |

卡片格式：`cards15b_int8_official/`（meta.json + embed.npy + L00..L27.npz + out_norm.npy），1.55 GB；
`meta.json` 里 `context_length=32768`，`tied_embeddings=true`，28 层 / d=1536 / 12 头 / 2 KV 头 / head_dim 128 / RoPE θ=1e6。

### 2.2 上下文卡记忆（ACN-0，exact cards）

| 配置 | PPL | acc | 相对 full |
|---|---|---|---|
| T=1024, topk64（recent 32, sink 4, max_cards 4096） | 18.9678 | 43.30% | **+1.18%** |
| T=2048 full | 18.1528 | 45.74% | — |
| T=2048 topk64（不设预算，全部卡可检索） | 18.8294 | 44.56% | +3.73% |
| T=2048 预算 M=1024：window / topk64 / topk128 | 19.757 / 20.286 / 19.858 | — | +8.8% / +11.7% / +9.4% |
| T=2048 预算 M=256：window / topk64 / topk128 | 26.29 / 26.19 / 26.20 | — | +44% |

结论：**不淘汰卡片时 top-k 检索可用**（省算力）；**预算一紧质量明显下降**，同预算下 top-k 不赢窗口全读。路由不是瓶颈，内容才是。

### 2.3 沉默 / 标量状态（ACN-0 探针）

- 保形阈值 CP95：`t*=4.427`（α=0.05）；测试覆盖率 **11.3%**，选中错误率 **0%**，per-token 错误率 0%。
- 状态 `s_t = 0.95 s_{t-1} + 0.05 tanh(z_t)`（z 为标准化 gap）：autocorr1 ≈ 0.977；
  β 扫描：覆盖率 11.3–12.7%，选中错误率 0–3.45%。
- gap 五等分准确率（full）：21.9 / 19.9 / 28.5 / 52.1 / 90.1%（置信度可用）。

### 2.4 摘要卡压缩（B1，失败）

- 单层 L13（T=512，train tokens[0:512]，test tokens[512:1024]）：full 22.8062 / 41.01%；
  learned c=2 23.5007（+3.0%）/ 40.20%；c=4 23.1771（+1.6%）；mean_pool 24.1245。
- **全 28 层 c=2**：full 18.7460 → **320.73**（acc 14.60%）；mean_pool 779.13 —— 逐层独立蒸馏不叠加（超可加）。
- 容量扫描（L13）：200 步 c=2/4/8/16 → +3.34 / +2.73 / +1.98 / +1.66%；L18 对应 +0.19 / +0.05 / −0.03 / −0.29%。
- 1000 步 L13：c=4 **+1.02%**，c=16 +1.13%；8 切片（4096 token）1000 步：c=4 +1.41%，c=16 **+0.49%**。
- **c=16 = 1 张卡/token（不压缩）仍掉 0.5–1.1%** → 共享 query 池化 encoder 连恒等都表达不了；**4× 压缩的 summary 卡路线判定失败**。
- 端到端 KL 微调 L20 60 步：19.1467 → 19.1409（+2.11%），几乎无改善 → 表示容量上限。

### 2.5 重建式记忆（v0 / v1 / v2 / v3）

| 版本 | 设置 | 结果 | 判定 |
|---|---|---|---|
| v0 凸组合 decoder | L13 c=4，8 切片 1000 步 | recon +1.54% vs summary +1.36% | 打平，无增益 |
| v1 小 Transformer 生成器（2 层 d=128，45 万参数） | L13 c=4，12 切片 | +2.13%（e2e-only 1500 步 +1.92%） | 更差 |
| v2 token 级重建（L0，词表 1617） | c=4，2000 步 | +3.57%（token acc 2.1%） | — |
| v2 token 级重建（L0） | c=4，12000 步 | **+2.18%**（teacher-forced 97.5%，自由生成 2.5%） | 数据量墙 |
| v2b 并行解码（L0） | c=2 / c=4，6000 步 | +4.10% / +3.59%（token acc 3.0 / 3.6%；训练 acc 70–76%） | 过拟合 |
| v2b 缩小模型（d=64, 1 层, wd） | c=4，6000 步 | +2.84%（训练 acc 21%，测试 2.4%） | 欠拟合 |
| v3 检索+按需重建（**仅 L0**） | W=4,k=4 / W=2,k=6 / W=1,k=8 | recon 18.8169 / 18.7743 / **18.7204**；exact 18.7780 / 18.7722 / 18.7609；window 18.8195 / 18.8076 / 18.8112 | L0 与 full 持平（噪声内）；骨架存储 4× 小 |

- oracle 自检：用真 token 重算 K/V → 18.7460，与 full 完全一致，管线正确。
- v3 的“按需”在 T=1024 并未减少重建次数（并集 57–62/64 块都至少重建一次）；省的是存储（512 vs 2048 token）和每查询键数（~144–160 vs 1024）。
- **结论**：重建式记忆在 13.9k token 语料上无法泛化（大模型过拟合、小模型欠拟合），不是思路问题而是数据量问题；GPU 上第一优先是扩语料。

### 2.6 其它已试方案（均失败，脚本保留）

- Proposal A：RFF/MLP 选择器（`rff_selector_probe.py`、`rff_tune.py`）——recall 未达阈值，不如 MLP。
- Proposal B：block-SVD 变换编码（`block_transform_diag.py`、`block_transform_e2e.py`）——PPL 爆炸，且更慢。
- Proposal C：四元数/双极绑定记忆（`quaternion_memory_probe.py`）——同存储下容量不达标，需 4× 存储才持平。

### 2.7 ACN serving（当前可用性）

- `acn_serve.py`：OpenAI 兼容 `/v1/chat/completions`（stream true/false、SSE、usage、ChatML、KV cache、`<|im_end|>` 停止），端口 **8090**，模型名 `acn-1.5b`。
- 当前 serving 用的是 **full attention + int8 卡片**（不是压缩/记忆架构）。
- 速度：CPU 上 `--cache-int8` 约 **1.4 tok/s**（不预载 ~0.4 tok/s）；RSS ~2.9 GB（含 1.25 GB int8 层预载 + 0.9 GB fp32 embed）。
- 对比：Qwen2.5-1.5B Q4_K_M 在 llama.cpp 上 38 tok/s、RSS ~1.8 GB、32K 上下文。
- ACN 服务端当前 `--max-context 2048`（CPU prefill 的注意力矩阵内存限制）；模型 meta 支持 32768，GPU 上可放开。
- 已知修复：SSE 必须 `Connection: close`（或 chunked）+ 客户端 `iter_lines(chunk_size=1)`，否则慢速 SSE 会被 512 字节缓冲卡住。

---

## 3. 代码地图（`acn-selector/`）

| 文件 | 作用 |
|---|---|
| `acn_infer_v2.py` | `Cards` 类（加载 int8 卡片、rms/rope）+ `forward`（full attention，每层用后释放） |
| `acn_infer_v3.py` | KV cache 版：`prefill` / `decode_step` / `preload_int8()`（int8 预载） |
| `acn_memory.py` | `MemConfig`、`build_cards`、`memory_attention`、`memory_attention_forward`（top-k 精确卡、gap） |
| `acn_serve.py` | OpenAI 兼容服务（:8090）；`--cache-int8` / `--cache-layers` / `--max-context` |
| `start_acn_server.bat` | 启动 ACN 服务（Windows） |
| `acn0_state_silence_memory_probe.py` | ACN-0 记忆+沉默+状态接线探针 |
| `conformal_silence_probe.py` | 保形沉默阈值/覆盖率实验 |
| `summary_card_l13_probe.py` / `summary_card_all_layers_probe.py` | B1 单层 / 全 28 层摘要卡 |
| `summary_card_partial_scan.py` / `summary_card_capacity_scan.py` / `summary_card_more_data_probe.py` / `summary_card_e2e_train.py` | 部分层扫描、容量扫描、多切片训练、端到端 KL |
| `window_summary_scan.py` | 滑窗 + 摘要混合扫描 |
| `reconstruction_memory_probe.py` | ACN-R v0（凸组合 decoder） |
| `reconstruction_memory_v1.py` | ACN-R v1（小 Transformer 生成器） |
| `reconstruction_memory_v2_tokenlm.py` | ACN-R v2（token 级重建，含 `--arch par` 并行版） |
| `retrieval_reconstruction_probe.py` | ACN-R v3（检索 + 按需重建，当前仅 L0） |
| `export_cards_bf16.py` | 从官方 bf16 safetensors 导出 int8 卡片（注意传参） |
| `eval_cards_official.py` | 官方切片 T=1024 评测（PPL/acc） |
| `data/corpus.txt` | 13,910 token 文档语料（评测 tokens[0:1024]，训练从 1024 起） |
| `chat_corpus.txt` | 87 KB 对话语料 |
| `runs/*.json` | 所有实验的原始结果（含配置、逐层数字、资源） |
| `acn-chat/acn_chat.py` | tkinter 客户端（OpenAI 兼容；可切 Qwen :8080 / ACN :8090；上下文占用进度条+可调上限） |

---

## 4. 已知坑

1. **路径写死**：很多脚本/文档里是旧路径 `C:\Users\Student\Desktop\...` 或 `D:\Users\Administrator\...`；运行时用参数覆盖（`--cards`、`--tokenizer`、`--text`、`--safetensors`、`--out`）。
2. **GPU 未适配**：所有探针脚本 `Cards(..., device="cpu")` 写死、`torch.set_num_threads`；`Cards` 构造本身支持 `device`（非 cpu 默认 dtype=fp16）。上 GPU 需要给脚本加 `--device`。
3. **RTX 5060 = Blackwell (sm_120)**：需要 PyTorch 的 CUDA 12.8+ 构建（`--index-url https://download.pytorch.org/whl/cu128`）；旧 cu121 轮子会报 no kernel image。
4. **transformers 导入**：本机 TF/protobuf 损坏，务必 `set USE_TF=0`（脚本已设）。
5. **Windows 控制台编码**：`set PYTHONIOENCODING=utf-8`。
6. **tokenizers 版本**：用 `tokenizers==0.19.1`（新版 API 可能变）。
7. **导出卡片**：`export_cards_bf16.py` 默认 `--safetensors`/`--out` 是旧路径，必须显式传。
8. **内存**：ACN 服务 `--cache-int8` 多占 1.25 GB；`--cache-layers` 需 ≥6 GB 空闲（fp32 全层约 5–6 GB）。
9. **SSE 缓冲**：见 2.7；改客户端/服务端时保留 `Connection: close` 与 `chunk_size=1`。
10. **旧文档**：仓库里的 `HANDOVER.md`（旧的 7B 选择器时代）、`REPORT.md`、`RESEARCH_NOTES.md` 等是早期阶段记录，与本文冲突时以本文和 `runs/*.json` 为准。
11. **评测切片**：T=1024 用 `tokens[0:1024]`，位置 `16..T-2`，目标 `i+1`；训练切片从 `tokens[1024:]` 取（如 `1024:1536`）。别把训练/测试混了。

---

## 5. GPU 接手路线（建议）

1. **P0 环境 + 基线（0.5–1 天）**：装 cu128 PyTorch；跑通 `eval_cards_official.py`，复现 PPL 18.7460 / acc 43.99%；给 `acn_infer_v3` / `acn_serve` 加 `--device cuda`，测 GPU 解码 tok/s 与显存。
2. **P1 扩语料 + token 重建（2–4 天）**：下载 10M+ token 中文语料，把 `reconstruction_memory_v2_tokenlm.py` 的训练块从 800 扩到几万~几十万；训练更大的小 LM；测 L0/L13 的 token 重建准确率与 PPL 代价（目标 ≤ +1%）。
3. **P2 全 28 层检索+重建（2–3 天）**：把 `retrieval_reconstruction_probe.py` 的 W/k 检索+重建扩展到全部 28 层；目标 PPL ≤ full +2%，骨架存储 4× 小；记录显存/耗时。
4. **P3 接入 serving（1 天）**：把 top-k 卡片记忆 + 沉默/状态接口接进 `acn_serve.py`；给出覆盖率/选中错误率。
5. **P4 可选**：全 28 层端到端训练 summary/recon encoder（需要显存）。

详细任务与验收标准见 `EXPECTATIONS.md`。

---

## 6. 参考

- Gitee：`https://gitee.com/craftedegg/acn-selector`（只放代码；最新 537ed0b）
- GitHub：`CraftedEgg/acn-lab`、`CraftedEgg/acn-artifacts`（Release v0.1.0）
- 原始架构笔记：`docs/RECORD.md`
- 所有结果：`acn-selector/runs/*.json`（建议先看 `summary_card_partial_scan.json`、`reconstruction_memory_v2_L0_c4_long.json`、`retrieval_reconstruction_L0.json`、`acn_longctx_budget_T2048.json`）

