# 经验教训 — 长上下文检索线（v16→v24b）

> 2027-01-01。接续 `LESSONS_LEARNED.md`（v3 重建器阶段）。这条线回答"检索+按需重建能不能延长 32k/64k 上下文"。
> 证据文件：`kaggle_upload\v24-run1\final.log`、`v24-run2\outputs\acn-v24b-ab.log`、`acn-recon-local\v22out\runs\v22_topk*.json`、`acn_heal_lr_sweep.json`、`svd_baseline_corpus.json`。

---

## 0. 一句话

~~方向已验证：v22 exact……~~ **v26 定案（2027-01-01）：真压缩的检索式记忆成立——prefill global topk（1/4 块）+ final chunk union + decode 按问题 query per-head top-48 现选现展开，32k needle 双深度全过（75.8s，v22 同题 126.8s 且实为近似全量）。** 关键认知：needle 召回发生在 decode 时刻（问题 query 在场），prefill 时的任何压缩选择都看不见未来的问题（v25 坐实）。

---

## 1. 本轮最大教训（按痛感排序）

### 1.1 修 OOM ≠ 允许改语义
- **事实链**：v23 为修"per-head 并集 12×topk 块 OOM"，把检索打分从 v20 的
  ```python
  score = scc[0].mean(dim=1)          # [nh,nb] 只平均 chunk 内位置，保留每 head
  sel = unique(topk(score, k))        # 每 head topk → 12 head 并集
  ```
  改成
  ```python
  score = scc.mean(dim=(1,2))[0]      # [nb] head 也平均
  sel = topk(score, k)               # 全局只选 k 块
  ```
  压缩是狠了（63.5s vs v22 的 126.8s），但 v24b 证明 **exact 模式 32k d=0.1 也挂**（ans='2500'）→ 回归在打分口径，不在 SVD。
- **规则**：修资源问题时只改内存布局/调度；凡是改"选哪些 token 参与注意力"的语义，必须 A/B 到已知好版本。**OOM 修复和语义变更不能混在同一个 commit 里**。
- **信号**：同参数下 prefill 时间减半（126.8s→63.5s）本身就是"选中块数少了一大截"的免费探针。以后看到同任务耗时突变 ±30%，先问"实际计算量变了吗"，别当成优化成绩。

### 1.2 PPL 好 ≠ needle 召回
- 本地 SVD 基线：L0 G64 r4 单层 ΔPPL 仅 **+0.58%**，但 28 层逐层累积后 32k needle 直接丢（v24 r4 全挂，v24b r8 也全挂，连 d=0.9 都挂）。
- needle 测试要求**特定 token 的 K/V 精确保留**；低秩平均掉"不重要维度"的 PPL 收益对 needle 是灾难。**压缩方案必须过 needle，PPL 只是预筛**。
- 对照：exact 检索 d=0.9 过、d=0.1 挂 → 是选择问题；SVD 全挂 → 是重建问题。**两个失败模式要分开诊断**（v24b 的 A/B 设计就是为这个）。

### 1.3 改口径前先 diff 已知好版本（用户提醒过一次的那条）
- v24 迭代失败后我又在 SVD 参数上瞎调了半天，被用户点破"为什么不先对比 v22"。教训固化成流程：
  1. **任何回归先跑 known-good 复现组**（本次 = v24b exact）；
  2. known-good 也挂 → bug 在框架/口径，去 diff，不要调参；
  3. known-good 过了再动新参数。
- 本地冒烟必须触发**规模效应**（nb >> topk），T=1024/cardG=64 时 nb=16，topk 直接选满，测不出选择逻辑的差别。

### 1.4 后台任务要"自动等到完成再通知"
- 反面教材：`kaggle kernels push` 后反复手动 `kernels status` / `-f` 流式轮询。
- 正确姿势（已固化 `kaggle_upload\watch_kernel.py`）：后台 job 每 30s 查一次 `api.kernels_status()`，见 COMPLETE/ERROR 才退出 + 下载日志 + 打印结果行 → 宿主自动通知，**永远不要让用户消息驱动轮询**。

### 1.5 `kernels_output` "卡死"其实是全量下载
- Kaggle kernel 会把整个 `/kaggle/working`（含 1.55GB 的 cards 导出）当输出。`kernels_output(slug, dir)` 看似挂起，实则在拉几个 GB。
- **结果行在 kernel log 里就有**（`[L=... d=...] ok=... ans=...`），不需要下 json：`api.kernels_output(slug, dir, file_pattern='zzz_nomatch')` 只下日志（file_pattern 匹配不到 json 是因为要匹配相对路径，`runs/v24b_*.json` 这类带路径的 pattern 才可能命中；直接拿 log 最稳）。
- 顺手：**别把大目录留在 /kaggle/working**（cards 导出后应该 `shutil.rmtree` 或移走），输出下载从分钟级降到秒级。

### 1.6 本机 Python/Kaggle 环境坑
- 本机裸 `python` 是 WindowsApps 空壳桩（exit 9009，无输出）→ 一律 `py -3.12`。
- `curl -H "Authorization: Basic xxx"` 直调 Kaggle REST 恒 401（PowerShell 向 native exe 传带空格的 header 会碎），**认证一律走 kaggle 包**：`kaggle.api.kaggle_api_extended.KaggleApi` + `KAGGLE_USERNAME/KAGGLE_KEY` 环境变量；`kernels_status` ~1s 返回 `KernelWorkerStatus.RUNNING`（注意是复数 kernels_status，没有 kernel_status）。
- PowerShell 内联 `py -c "..."` 双引号嵌套转义是 SyntaxError 之源（v24 watcher 就死在这）→ **逻辑超过 3 行就写 .py 文件**。
- `print` 不带 `flush=True` 在 pwsh 管道里是块缓冲 → 看起来像卡死。所有 watcher/长任务日志必须 flush。
- 代理：直连 `NO_PROXY=*` 常用于 API 查询；push/上传失败再切 `HTTPS_PROXY=http://127.0.0.1:7890`（FlClash），别一上来就走代理。
- **大文件下载用 gopeed**（本机已装的下载器）：要拉 Kaggle kernel 全量输出（GB 级 cards/模型）、HF 大权重时，别用 `kernels_output`/单线程 requests 硬下，先把直链或文件拖给 gopeed 多线程下。日常"只要结果行"仍然只下日志。

### 1.7 v58 教训：新代码路径先跑全长度 pilot，批量必须 fail-fast

- **事故**：LongBench v2 评测 v58 里，官方基线（transformers sdpa，32k 全注意力）在**第 75 秒**就 OOM（SDPA 在 32k 一次性铺 `[12, 32768, 32768]` float32 注意力矩阵 ≈ 48 GiB，T4 只有 14.56 GB），但 notebook 用 `check=False` 起子进程，基线挂了没停，ACN 分支继续跑满 48 分钟。排队 20 分钟 + 运行 48 分钟，白烧约 1 小时 GPU。
- **根因**：本地冒烟只有 205 token，**没触发规模效应**（§4.5 早写过这条，自己犯了）；且没有 fail-fast。
- **规则**：
  1. 任何新代码路径（新模型加载方式/新注意力实现/新数据集规模）先在 GPU 上跑**单样本全长度 pilot**（2–3 分钟），通过后再跑批量；
  2. 批量里每一臂 `returncode != 0` 立即中止并通知，别让后面的臂在坏掉的前置上继续跑；
  3. **便宜的先跑**（基线 5 分钟）再跑贵的（ACN 48 分钟），顺序反过来就把代价从 3 分钟放大到 1 小时。
- **修复手法**：transformers 32k 全注意力改为分块 prefill（chunk=512 + KV cache，数值等价，不一次性铺注意力矩阵）；本地 CPU 冒烟（分块 vs 整段 margin 一致）通过后，v59 只补跑基线。

### 1.8 v62 教训：transformers 5.x 配置字段变了 + 服务挂了 wait 空等

- **事故**：v62 跑 full+YaRN 基线时，服务启动即崩，`KeyError: 'rope_type'`（`modeling_qwen2.py:58` 读 `self.config.rope_parameters["rope_type"]`）；而 notebook 的 `wait()` 只轮询 `/health`，没检查子进程是否已退出，白白空等到 800s 超时才继续跑 ACN。ACN 单针本身答对了（126225，373.4s），但整轮白等约 13 分钟。
- **根因 1（API 变更）**：Kaggle 环境是 transformers 5.x（配置是 strict dataclass），RoPE 参数统一收进 `cfg.rope_parameters`，key 用 `rope_type` / `factor` / `original_max_position_embeddings` / `rope_theta`；旧写法 `cfg.rope_scaling = {"type": "yarn", ...}` 在新版加载后不生效，`rope_parameters` 里缺 `rope_type` 就崩。旧版 transformer（4.x）用 `rope_scaling` + `type`。
- **根因 2（等待不识死）**：只等 HTTP 200，不等进程存活。子进程崩了还空转轮询。
- **规则**：
  1. 用第三方库的新版本 API 前先打印版本、读对应版本的字段名；旧字段名（rope_scaling/type/rope_theta）在新版可能静默失效或 KeyError；
  2. 服务端启动等待必须同时检查「子进程是否还活着」：`p.poll() is not None` → 立即失败并打印 returncode，不做无谓轮询；
  3. 任何 `KeyError: 'xxx'` 先看是新版把字段搬进了嵌套 dict（本例：`rope_parameters`），不要先怀疑权重/显存。
- **修复手法**（`full_yarn_server.py`）：按版本写 `cfg.rope_parameters`（5.x）或 `cfg.rope_scaling`（4.x）；cache API 用 `inspect.signature(MODEL.forward)` 探测 `cache` / `past_key_values`，输出取 `out.cache` / `out.past_key_values`；加载 dtype 参数按主版本选 `dtype` / `torch_dtype`；启动打印 `transformers.__version__` 与实际 rope 配置。

---

## 2. 已定型的事实表（别再重新争论）

| 结论 | 数值 | 出处 |
|---|---|---|
| 全注意力 32k needle 基线 | 9/9（4k/16k/30k × 10/50/90%） | v8 |
| v22 exact 检索 topk=128（per-head 并集） | 32k d0.1 ✅ 126.8s / d0.9 ✅ 125.1s | `v22_topk128.json` |
| v22 topk=64（per-head 并集） | 32k d0.1 ❌ / d0.9 ✅ | `v22_topk64.json` |
| v24b exact（v23 全局 topk 口径） | 32k d0.1 ❌ '2500' / d0.9 ✅ 57.8s | `v24b_exact` |
| v24b SVD rank=8 | 32k 双深度全 ❌ '110' | `v24b_svd_r8` |
| v24 SVD rank=4 | 32k d0.1 ❌ '110'（OOM 已修，178s 跑完） | `v24_diag` |
| v25 union128 | 32k 双深度 OOM（并集97%≈全量 + 28层展开副本 11GB） | `v25-run1` |
| v25 union16 / union4 | 跑通但答案错（'25'/'110'）→ 真压缩的 prefill 选择全丢 needle | `v25-run1` |
| **v26 dt48（终版）** | **32k d0.1 ✅ 75.8s / d0.9 ✅ 69.8s**（prefill global 128 块 + final union + decode per-head 48） | `v26-run1` |
| v26 dt16 | d0.1 ❌ '7'（差一位）/ d0.9 ✅ → per-head top-16 不够，48 是安全线 | `v26-run1` |
| **v27 int8** | **32k 双深度 ✅**（71.5s/75.3s，存储 2× 压缩无损） | `v27-run1` |
| v27 svd8 | 32k 双深度 ❌（'7'/'71'，188s，5.7× 压缩但误差过大） | `v27-run1` |
| v27 svd16 | d0.1 ❌ '79' / d0.9 ❌ '73912'（差一位，2.9× 压缩仍不够） | `v27-run1` |
| **KV 重建终判** | SVD 四档全测（prefill v24b + decode v27 + 训练 v3/v4 + healing）全死；存储压缩定格 int8 2× | |
| v28 hybrid4_8/8_8/4_16 | 全挂（'7'/'71'/'79'）——干草堆 SVD 噪声竞争 + token 频率≠语义重要性 | `v28-run1` |
| **hybrid 终判** | 熵加权保 needle token 精确 + 干草堆 SVD 也死：attention 软投票中 56 个"有点错"的票淹没 8 个"完全对"的票 | |
| v29 PI 64k | pos_scale=0.5 → 答案崩 '1'/''（PI 把近距离精度也压了） | `v29-run1` |
| v29 PI 128k | rope() OOM（全 T 一次性算 RoPE = 3GB 临时变量） | `v29-run1` |
| v30 NTK 方向写反 | theta/scale 把波长压短（远位置卷更凶）→ 64k 答案 '1234567891011121'；正确方向 theta*scale | `v30-run1` |
| v30 128k OOM 真因 | 不在 rope——`o`/`k2`/`v2` 全 T 张量（各 786MB fp32）；chunked rope 救不了 | `v30-run1` |
| **v31 修复** | NTK 改 theta*scale + exact 路径流式 prefill（逐 chunk 注意力就地写 H，全层只存 fp16 块列表，mock 冒烟流式 vs 批式 diff=0） | |
| v31 结果 | 128k 跑完不 OOM（流式根治）✓；32k ctl 双过 ✓；NTK2/NTK4 质量仍挂（'9'/'12'） | `v31-run1` |
| v32 v1 | rebase 全空答案——`S=sink_raw.shape[2]` 误取 hd=128（应为 shape[1]=16）；**mock hd=16==sink=16 撞车没抓住** → **mock 参数必须故意错开** | `v32-run1` |
| v32b（修 shape 后） | 64k/128k 全崩（''/'```'/'1.'）——**混杂实验**：PI(0.5/0.25)+final-only-retr+rebase 同时改，不能归因于 rebase | `v32-run1` |
| v33（YaRN） | 64k plain 双挂；**yarn2 d0.1 ✅ 739104** / d0.9 ❌ '1916'；128k yarn4 双挂；yarn2+rebase 双挂 → **首次 64k 成功召回（最远距离）** | `v33-run1` |
| v34（诊断） | needle 块（~921）在 final union 26/28 层、decode 全命中 → **不是检索漏选**；dt128 仍 ❌ '118'，d0.1 ✅ → 是 YaRN 注意力几何问题 | `v34-run1` |
| v36–v37（注意力诊断） | d0.9 prefill needle_mass 0.0002 / d0.1 0.0055；d0.9 decode 权重 0.0002；d0.1 needle 不在 decode top-48 却答对（信息来自 prefill） | `v36/v37-run1` |
| v38–v41（rebase） | 修 recent_raw 二次旋转、局部坐标用原始 RoPE、sink 位置 → 32k 仍挂（'7654321'）→ **模型不接受 rebase 位置几何**，放弃 | `v38..v41-run1` |
| v42–v45（reread 雏形） | 64k 检索 → 重建 29k prompt，答错（layer0 sel 漏块 / 特殊 token / 第二遍 topk=128 漏选） | `v42..v45-run1` |
| v46–v49（reread 对照 + 并集修复） | 32k reread d0.9 ✅ / d0.1 ❌ → 各层 final_sel 并集修复后 32k **双过** | `v46..v49-run1` |
| v50–v53（64k reread 迭代） | 预算截断 needle 块 → 层优先级并集（l0→l27→l13）后块都在但只答前几位 | `v50..v53-run1` |
| **v54（64k reread 终版）** | **d0.9 ✅ 739104 / d0.1 ✅ 739104**（sel 460 块，prompt 30424，prefill+decode 全注意力 decode_topk=1024） | `v54-run1` |
| **v57（128k reread 终版）** | **d0.9 ✅ 739104 / d0.1 ✅ 739104**（yarn4 第一遍 + 层优先级并集 + 词面 top-60 通道；dbg_lex 3/5，new_prompt 30488） | `v57-run1` |
| **有损 KV 压缩总结** | 五条路全死（SVD×2 + 训练×2 + healing + hybrid）；attention 软投票对任何 K/V 近似零容忍；只有 int8（近无损 2×）能过 | |
| **认知修正** | v22 topk=128 = per-head 并集 ≈97% 块 = **近似全量注意力**；此前"3.5× 削减"是误读 | v25 分析 |
| 无检索压缩（win/card/topk卡） | 32k PPL +4.19%~+6.65%，needle 全挂 | v10b–v13 |
| int8 全层 KV | 32k PPL +0.36%，与检索**可叠加** | v9 |
| v4 直接 K/V 全局线性 AE | L0 c4 +9.03%，oracle SVD r8 仅 +0.71% → 线性 AE 死路 | v17/v18 |
| healing | LR 1e-5 最优也只有 +0.87%，大 LR 崩到 +14354% → 已关闭 | `heal_lr_sweep.json` |
| 64k 全注意力/检索 decode | OOM（18.5GB 分配失败）| v22 |

## 3. GQA/SVD 工程坑（v19/v23 修过的，防复发）

1. `k/v` 是 `[1,nkv,T,hd]` 4D：SVD 前先 `kk = k[0]`，完后 `unsqueeze(0)`。
2. `topk(...).indices` 在 `[1,nh,nb]` 上取 `[0]` 会越界 → flatten 后再 topk。
3. 展开块时 einsum 全局拼接会把 rank 维和块数维搞混 → **逐块 `A@B` 再 cat**。
4. GQA 广播：`expand_blocks` 返回 `[1,nkv,L,hd]`，调用方再 `repeat_interleave(nh//nkv, dim=1)`；注意 `expand_blocks` 内部从 `K_tail.shape[1]` 算的 rep 恒为 1（K_tail 已是 nh 头），**注释和语义不一致但代码正确**——重构时别"顺手修"。
5. head-logits 只算最后 1 个或 `scored+1` 个位置：`h @ head.T` 全量 [T,151936] 在 64k 直接 18.58GB OOM。
6. 解码侧有界状态（sink + recent chunk + 上次选中块）内存与 T 无关，是 64k 的唯一活路；v22 的全量 decode 只能到 32k。

## 4. 现行最优配置与下一步

- **现行最优（v26）**：`cardG=64, sink=16, chunk=1024, topk=128(global), --exact, --final-union, --decode-topk 48`
  - prefill 非末块：global topk=128（~1/4 块，68s）
  - final chunk（含问题）：union 口径（v22，transient 无跨层副本）
  - decode 每步：当前 query 对 512 块卡打分 → per-head top-48 并集（≤281 块）现展开
  - cache：exact fp16 全保留（32k 全层 ~1GB；冒烟 fp16 误差 2e-4）
- **核心机理（v25→v26 的教训）**：prefill 的 chunk 平均打分看不见未来的问题 → 任何 prefill 压缩选择都丢 d=0.1 needle；needle 召回必须发生在 decode 时刻（问题 query 在场）。dt16 差一位、dt48 全过 → 位置偏差需 per-head ≥48。
- **下一步**：① 64k/128k（v30 NTK-aware RoPE + chunked rope，修 v29 OOM + 保近距离精度）；② LongBench 长文 QA；③ Landmark（检索块局部位置重置）作 NTK 后备。
- **SVD KV 重建终判（2027-01-01）**：五条路全测——prefill 全展开（v24b）、decode 按需展开（v27 r8/r16）、训练式（v3 +5.66%/v4 +9%）、healing（+0.87%）、hybrid 熵加权（v28）——全部不能保 needle。机理：SVD 按最小平方误差保留主方向 = 保共性抹特异性 = 恰好抹掉 needle。hybrid 进一步证明：即使保 needle token 精确，干草堆 SVD 近似的噪声在 attention 软投票中仍淹没 needle。**有损 KV 压缩路线关闭，存储压缩定格 int8（2× 无损，与检索叠加可用）。**
