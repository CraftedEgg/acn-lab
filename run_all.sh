#!/bin/bash
# 一条命令跑完：训练选择器 → 端到端评测 → 打印对照表
# 用法：
#   bash run_all.sh              # 训练 + 评测
#   MODE=eval bash run_all.sh    # 跳过训练，直接用已有 runs/sel_$RANK_F
#   RANK_F=0.25 bash run_all.sh  # 换稀疏度
set -uo pipefail
cd "$(dirname "$0")" || exit 1
[ -f config.env ] && . ./config.env
MODE="${MODE:-all}"

PY=.venv/bin/python
SEL=runs/sel_${RANK_F}
TS=""
if [ -n "${CORES:-}" ] && command -v taskset >/dev/null; then TS="taskset -c $CORES"; fi
say(){ echo "[run] $*"; }

[ -x "$PY" ] || { echo "先跑 bash setup.sh"; exit 1; }

# ---------- 1. 训练 ----------
if [ "$MODE" = "all" ]; then
  say "训练 $RANK_F 稀疏度的选择器（每层一个 MLP）"
  $TS $PY stage4_train_all.py \
    --model "$MODEL" --tokenizer "$TOKENIZER" --text "$TEXT" \
    --tokens "$TOKENS" --T "$SEQ" --hidden "$HIDDEN" --epochs "$EPOCHS" \
    --loss bce --rank-f "$RANK_F" --sel-dir "$SEL" --threads "$THREADS" \
    --out "runs/train_f${RANK_F}.json" || exit 1
fi

# ---------- 2. 端到端 ----------
say "端到端评测：教师 / oracle / 学习选择器"
SEL_DIR="$SEL" $TS $PY stage2c_ffn_e2e.py \
  --model "$MODEL" --tokenizer "$TOKENIZER" --text "$TEXT" \
  --start 0 --W 8 --T 128 --threads "$THREADS" \
  --settings "none:1.0,oracle:${RANK_F},mlp:${RANK_F}" \
  --out "runs/e2e_f${RANK_F}.json" || exit 1

# ---------- 3. 汇总 ----------
$PY - "runs/e2e_f${RANK_F}.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
t = d.get("teacher") or {}
print("\n=== 结果 (f=%s) ===" % sys.argv[1].split("_f")[-1].split(".")[0])
if t:
    print("%-12s acc@1=%5.1f%%  top5=%5.1f%%  PPL=%9.2f" % ("teacher", t["acc@1"]*100, t["top5"]*100, t["ppl"]))
for name, s in d.get("settings", {}).items():
    print("%-12s acc@1=%5.1f%%  top5=%5.1f%%  PPL=%9.2f" % (name, s["acc@1"]*100, s["top5"]*100, s["ppl"]))
if t and "mlp" in "".join(d.get("settings", {})):
    m = [v for k, v in d["settings"].items() if k.startswith("mlp")][0]
    print("\n学习选择器相对教师：PPL %.2f×" % (m["ppl"] / t["ppl"]))
PY
