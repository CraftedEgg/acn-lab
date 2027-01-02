# RESULTS — 长上下文方法横向对比（ACN vs full+YaRN 等）

> 判据见 `runs/longctx_compare/PREREGISTRATION.md`（实验前写死，事后不改）。
> 状态：**进行中（第一场 full+YaRN vs ACN @128k 单针，v64 排队/运行中）**。
> 所有数字都能回溯到 `kaggle_upload/v*-run*/` 下的日志 / JSON。

---

## 1. 当前能下的结论（截至 2027-01-02 晚间）

- **方向有利，但未成定论**：128k 单针上 ACN 通过（v57 双深度 2/2 + v62 d=0.625 1/1 = 3/3），full+YaRN 在同一 d=0.625 样本上答错（v63 答 `12`，应为 `126225`）；对手样本量只有 1。
- **判赢门槛**：预注册要求每配置 ≥20 条，128k 上 ACN ≥ 对手 +10pp；v64 正在跑（各 20 条，seed=42）。
- **已有 64k 证据**：v54 单针双深度全过；v61 多针 3/3（换按行格式后）。
- **128k 多针缺陷**（v60/v61）：3 针中 2 针对；丙的块（1843）已进 `sel`（`in_sel=True`, `new_block=387`），但模型把 `146827` 读成 `129739` → 不是检索丢块，是第二遍读数错误。待 v65 验证（`--lex-last` + dump）。

---

## 2. 方法 × 长度 × 任务 总表（随结果填充）

| 方法 | 长度 | 任务 | n | 准确率 | mean_sec | prefill_s | decode_ms/tok | vram_peak_gib | 备注 |
|---|---|---|---|---|---|---|---|---|---|
| ACN-reread | 32k | needle 单针（d 0.1/0.9） | 2 | 2/2 | 70–76 | — | — | — | v26/v27（含 int8） |
| ACN-reread | 64k | needle 单针（d 0.1/0.9） | 2 | 2/2 | 234–249 | — | — | — | v54 |
| ACN-reread | 64k | needle 多针 3（按行问法） | 1 | 3/3 | 252 | — | — | — | v61 |
| ACN-reread | 128k | needle 单针（d 0.1/0.9） | 2 | 2/2 | 377–387 | — | — | — | v57 |
| ACN-reread | 128k | needle 单针（d 0.625） | 1 | 1/1 | 373.4 | — | — | — | v62 |
| full+YaRN | 128k | needle 单针（d 0.625） | 1 | 0/1（答 `12`） | 276.3 | — | — | — | v63（transformers 5.20.2，factor=4） |
| ACN-reread | 128k | needle 单针（d 0.625） | 20 | 待跑 | — | — | — | — | v64 |
| full+YaRN | 128k | needle 单针（d 0.625） | 20 | 待跑 | — | — | — | — | v64 |

---

## 3. 逐条证据

### v62/v63 — 同一 seed=42 样本（i=0, d=0.625, code=126225）
- ACN（v62）：`ans='126225'` ok=True 373.4s（new_prompt=30488, sel=460）
- full+YaRN（v63）：`ans='12'` ok=False 276.3s（pt=131125, chunk=512）

### v61 — 128k 多针 debug（丙块 1843）
- `dbg_lex=4 lex_total=267`
- `union=1711 kept=460 dbg_freq={1842:18,1843:24,1844:18} in_sel=True`
- `debug_block 1843 -> new_block 387`
- 答 `582913, 129739, 739104`：甲 ✓ 乙 ✓ 丙 ✗（把 146827 读成 129739）

### v61 — 64k 多针按行问法
- `ans='甲=739104\n乙=582913\n丙=146827'` 3/3 ok=True 252.0s

---

## 4. 待办 / 下一步

- [ ] v64 完成 → 填 §2 表，按预注册判胜负
- [ ] v65：128k 多针 `--lex-last` + dump 验证读数错误
- [ ] RULER（层 2）接入：NIAH 多键/多值/多查询、VT、CWE、FWE、QA；32k/64k/128k
- [ ] Quest / StreamingLLM 适配器（第二轮对手）
- [ ] 3B/7B、256k（第二轮）
