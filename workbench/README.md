# ACN 训练工作台 v1

给 B 机（Windows + Python 3.14）用的训练封装包：拷贝压缩包 → 解压 → 一键启动。
提供网页控制面板（Flask）、实时日志、内存/CPU 监控、热修改线程数和内存上限、预计剩余时间、
定时存 checkpoint、CE 恶化自动暂停、断点续训、开机静默自启。

## 目录结构

```
acn-workbench/
├─ workbench.py             # 控制面板 + 训练进程管理器（Flask，单文件）
├─ corpus_lib.py            # 语料预设源与下载器（wiki / arrow / parquet / text_url）
├─ config.json              # 全部配置（路径/训练超参/热设置默认值/自启动开关）
├─ start_workbench.bat      # 一键启动：后台起服务并打开浏览器
├─ start_workbench_debug.bat# 调试用：带控制台窗口运行
├─ install_autostart.bat    # 注册开机自启动（当前用户，静默 pythonw）
├─ uninstall_autostart.bat  # 取消开机自启动
├─ README.md
├─ corpora/                 # 下载的语料库（library.json + 各语料 txt + active_corpus.txt）
└─ acn-selector/            # 训练代码（reconstruction_memory_v3_pretrained_lm.py 等）
```

运行后会在 `run_dir`（默认 `runs/`）生成：

- `<run_name>_metrics.jsonl` —— 每 step 一行：ce / tf_acc / micro / rss_mb / avail_mb / 累计耗时
- `<run_name>_status.json` —— trainer 写的最新状态（供面板与自启判断）
- `<run_name>_workbench.log` —— 面板抓到的完整 stdout（实时日志同源）
- `<run_name>.json` —— 训练结束后的最终结果（PPL 等）
- `checkpoints/<run_name>_c4.pt` —— 最新 checkpoint（含 LoRA/prefix/optimizer/RNG/步数）
- `checkpoints/<run_name>_c4_000100.pt` 等 —— 每 `save_every` 步一份，保留 `keep_ckpts` 份
- `workbench_state.json` —— 面板持久化的阶段（用于开机续训）

## 首次使用（B 机）

1. 把 `acn-workbench.zip` 拷到 B 机（如 `D:\acn\`）并解压，得到 `acn-workbench\` 目录。
2. 打开 `config.json` 确认四个路径与本机一致（默认已按之前的部署写好）：
   - `cards`: `D:/acn/cards15b_int8_official`
   - `tokenizer`: `D:/acn/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master/tokenizer.json`
   - `small_model`: `D:/acn/models/models/Qwen--Qwen2.5-0.5B/snapshots/master`
   - `text`: `data/corpus_ext.txt`（相对 `repo_dir` = `acn-selector/`）
3. 双击 `start_workbench.bat`。浏览器打开 `http://127.0.0.1:8765/`。
   - 第一次（无存档、无状态文件）会自动开始训练（`auto_start_on_launch: true`）。
   - 以后启动：未跑完会自动从存档续训；已 `finished`/`stopped` 则不会自己开始，
     在面板上点「开始新训练」或「从存档续训」。
4. 想要**开机静默自启动**：先双击一次 `install_autostart.bat`，之后登录 Windows 时
   会自动用 `pythonw` 起面板进程（无窗口、无浏览器），接着上次未完成的进度跑到结束。
   取消用 `uninstall_autostart.bat`。

> 面板默认监听 `0.0.0.0:8765`，同一局域网可以用 `http://<B机IP>:8765/` 打开。

## 面板功能

- **进度**：completed / steps、进度条、预计剩余时间（按当前平均 s/step 计算，只含训练；
  最后评估阶段状态显示「评估中」）、已用时间（暂停时间不计）、CE、tf_acc、micro-batch。
- **资源**：系统 CPU%、训练进程 CPU%、进程 RSS、系统可用/总内存、torch 线程 / OS 线程、PID。
- **曲线**：CE 曲线；进程 RSS / 系统可用内存曲线。
- **实时日志**：面板每次刷新拉最近 200 行，自动滚到底部。

### 按钮

| 按钮 | 作用 |
|---|---|
| 开始新训练 | 清空 metrics/status 后从头开始（checkpoint 会被覆盖） |
| 从存档续训 | 用最新 checkpoint 继续到 `steps`（`--resume`：恢复权重+优化器+RNG+步数） |
| 暂停 | 当前 step 完成后存档并暂停（进程不退出，可热改参数后继续） |
| 继续 | 手动暂停后继续 |
| 早停后继续 | 早停暂停后继续；基线重置为当前 CE 水平（避免立刻再次触发） |
| 停止 | 发送停止指令，训练循环先存档再退出；15 秒不退则强杀 |

### 热设置（点「应用热设置」即生效，训练中下一 step 起生效）

- **CPU 线程**：`torch.set_num_threads(n)`，实时生效。建议 ≤ 本机逻辑核数（B 机 12 线程，
  建议 6–8）。改太大会拖慢系统界面。
- **进程 RSS 上限 MB**：进程 RSS 超过它就自动把 micro-batch 减半（0=不限）。
- **系统空闲内存底线 MB**：可用物理/提交内存低于它时自动把 micro-batch 减半；
  远程内存恢复后自动加倍回来。两档内存守护都通过**梯度累积**保持等效 batch 不变。
- **CPU 核心数 (0=不限)**：设置训练进程的 CPU 亲和性（只跑在前 N 个逻辑核）。
- **早停**：`CE 滑动均值 > 历史最优窗口均值 × (1 + pct)` 连续 `patience` 次（每 `win/2` 步检查一次）
  → 存 checkpoint → 状态变为「早停暂停」→ 等待人工确认（日志会输出
  `[early-stop] window_ce=... best=...`）。默认 15% / 50 步 / 连续 3 次，只用于抓明显恶化/跑飞，
  正常收敛不要指望它触发。

### 内存守护的内置原理

每步开始前做一次检查（微秒级，不额外起进程）：

- 触发：`RSS > max_rss_mb` 或 `min(可用物理, 可用提交) < min_free_mb` → `micro = micro // 2`，
  同时 `gc.collect()`，打印 `[mem-guard] ... -> micro_batch=...`。
- 恢复：`micro < batch` 且可用内存回到 `min_free_mb + 800` 以上 → `micro = min(batch, micro*2)`。
- 每个逻辑 step 用 `micro` 大小分块前向/反向，梯度累积后再 `opt.step()`；
  损失按 `batch*G` 归一，因此**与原整批训练数学等价**（已用相同随机种子验证 step0 CE 完全一致）。

## 语料库：动态下载（面板里的“语料库”卡片）

预设了 8 个可直接从 B 机访问的源（都走 hf-mirror / gutenberg，不需要代理）：

| id | 内容 | 类型 | 默认 tokens |
|---|---|---|---|
| wiki_zh | 中文维基（0xDing 过滤版 2023-07） | Range 流式解析 JSON | 400000 |
| thucnews | THUCNews 中文新闻（seamew，50k 条） | arrow（需 pyarrow） | 300000 |
| wikitext2 | WikiText-2 raw（英文基准，6.4MB） | parquet | 200000 |
| wikitext103 | WikiText-103 raw（英文，157MB 大文件） | parquet | 1000000 |
| tinystories | TinyStories valid（英文短故事，19MB） | 纯文本流式 | 300000 |
| gutenberg_pp / md / sh | 三本 Gutenberg 英文书 | 纯文本流式 | 120k–250k |

另外支持“自定义纯文本直链”下载（任意 http(s) 的 UTF-8 文本）。

操作流程：

1. 在预设列表勾选若干源、填各自 token 上限（默认值可改），点「下载所选语料」。
   后台线程依次下载，进度/结果写在卡片下方（同时进实时日志，前缀 `[corpus]`）。
2. 下载完的语料出现在「已下载语料」列表（带 token 数、KB、删除按钮）。
3. 勾选想合并的语料，点「用勾选语料构建训练语料」：
   按列表顺序用 `\n\n` 拼接写成 `corpora/active_corpus.txt`，用 Qwen tokenizer 统计 token 数，
   并把 `config.json` 的 `text` 指向它（`corpus_active` 记录来源）。
4. 之后点「开始新训练」就会用新语料（**进行中的训练仍使用启动时读入的旧语料**）。

注意：

- **训练进行中不能追加语料**：trainer 启动时一次性读入语料、分词、预算全量 layer-0 K/V，
  运行中改文件/构建新语料对当前进程无效。要加语料：先「停止」→ 构建新语料 → 「开始新训练」
  （不要用「从存档续训」，语料变化后续训的语义不一致）。
- 语料越大，显存/内存越大：全量 K/V 预计算约 **2 KB/token**，B 机 8GB 建议训练语料 ≤ 约 40 万 tokens；
  再大要改数据管线（按 batch 现场算 K/V 或分片）。
- 中文维基（0xDing）200k tokens 实测（B 机）2.3 秒下完；wikitext103/parquet 与 TinyStories
  走整文件下载会比较慢（157MB / 19MB），进度见 `[corpus]` 日志。
- 依赖：`pyarrow`（arrow/parquet 源需要；B 机已装 27.0.0）、`requests`、`tokenizers`（已随 transformers 装好）。

## 自启动与断点续训的细节

- `workbench.py --autostart`：起 Flask 服务（无浏览器、无窗口），如果
  `workbench_state.json` 的阶段不是 `finished/stopped`、且存在 checkpoint → 自动 `--resume`。
- 进程崩溃（非 0 退出且 trainer 没写 `finished/stopped`）：自动等 8 秒后 `--resume` 重启，
  1 小时内最多 `max_restarts_per_hour`（默认 5）次，避免死循环。
- 训练脚本每 `save_every` 步存一次 checkpoint（含优化器、RNG、步数、累计耗时），
  因此任何时刻被杀都能从最近存档继续，且优化器动量不丢。
- 单实例：面板端口已被占用时，第二次启动只会打开已有面板，不会重复起训练。

## 手动 / 调试

```bat
py -3 workbench.py --config config.json                :: 控制台模式（可看 Flask 日志）
py -3 workbench.py --config config.json --open         :: 起服务并打开浏览器
py -3 workbench.py --config config.json --autostart    :: 静默自启（不弹浏览器）
py -3 workbench.py --config config.json --no-autostart-trainer  :: 只开面板不自动起训练
py -3 workbench.py --install-autostart                 :: 注册开机自启动
py -3 workbench.py --uninstall-autostart               :: 移除开机自启动
```

## 注意事项 / 已知限制

- B 机物理内存只有 7.86 GB，Windows + 希沃教学软件常驻占用大（空载可用往往只剩 1 GB 左右）。
  开训前尽量关掉浏览器/聊天软件；把「系统空闲内存底线」设 700–900 MB、「进程 RSS 上限」设一个
  比可用内存小 300 MB 以上的值，让 micro-batch 自动降档。micro=1 时最省内存但最慢
  （8 个 micro 才更新一次参数）。
- 面板的 `run/monitor` 只跟踪 `cs` 里的第一个 c 值；工作台默认只跑 `cs=4`，不要填多个 c。
- 续训要求：`steps` 不减小；同样的数据/超参（arch、lora 配置、lr 等不要改）；改了超参请新起一 run
  （改 `run_name` 或删 `runs/checkpoints/`）。
- 训练结束的评估（full 前向 + teacher-forced + greedy + PPL）阶段状态显示「评估中」，
  这段时间没有逐 step 指标。
- 首次启动/每次续训都要重新加载 Qwen2.5-0.5B 与数据（约 10–25 秒，CPU），属于正常。
- 面板是开发用 Flask 服务器（threaded），只面向本机/局域网；不要暴露到公网。
