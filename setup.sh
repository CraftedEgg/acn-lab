#!/bin/bash
# 环境准备：venv + 依赖 + 教师模型 + 语料
# 用法：bash setup.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
[ -f config.env ] && . ./config.env

PY=.venv/bin/python
say(){ echo "[setup] $*"; }

# ---------- 1. venv + pip ----------
if [ ! -x "$PY" ]; then
  say "创建 venv"
  python3 -m venv .venv || { echo "需要 python3 与 venv 模块"; exit 1; }
fi
if ! $PY -m pip -V >/dev/null 2>&1; then
  say "venv 无 pip，用 wheel 引导"
  W=$(curl -s "$PIP_MIRROR/pip/" | grep -o 'href="[^"]*pip-[0-9.]*-py3-none-any\.whl[^"]*"' | tail -1 \
      | sed 's/href="//;s/"$//;s/#.*//;s|^\.\./\.\./|https://pypi.tuna.tsinghua.edu.cn/|')
  curl -sS -o /tmp/pip.whl "$W" && $PY /tmp/pip.whl/pip install --force-reinstall --no-deps -i "$PIP_MIRROR" pip
fi

# ---------- 2. 依赖 ----------
say "安装 numpy / tokenizers<1 / gguf"
$PY -m pip install -q -i "$PIP_MIRROR" numpy "tokenizers<1" gguf || exit 1

if ! $PY -c "import torch" 2>/dev/null; then
  if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    say "检测到 GPU，安装 CUDA 版 torch"
    $PY -m pip install -q -i "$PIP_MIRROR" torch || exit 1
  else
    say "无 GPU，安装 CPU 版 torch"
    $PY -m pip install -q --no-deps --timeout 120 --retries 5 "$TORCH_WHEEL" \
      || $PY -m pip install -q --index-url "$TORCH_INDEX" torch \
      || $PY -m pip install -q -i "$PIP_MIRROR" torch || exit 1
    $PY -m pip install -q -i "$PIP_MIRROR" filelock sympy networkx jinja2 typing_extensions fsspec
  fi
fi
$PY -c "import torch,numpy,tokenizers,gguf,sys;print('[setup] py',sys.version.split()[0],'torch',torch.__version__,'cuda',torch.cuda.is_available())"

# ---------- 3. 教师模型 ----------
mkdir -p "$(dirname "$MODEL")" "$(dirname "$TOKENIZER")"
fetch(){
  local url="$1" out="$2"
  [ -s "$out" ] && { say "已存在 $(basename "$out")"; return 0; }
  say "下载 $(basename "$out")"
  if command -v aria2c >/dev/null; then
    aria2c -x8 -s8 -k4M --continue=true --allow-overwrite=true --auto-file-renaming=false \
      --max-tries=5 --retry-wait=5 -d "$(dirname "$out")" -o "$(basename "$out")" "$url" \
      && [ -s "$out" ] && return 0
  fi
  curl -L --retry 5 -C - -o "$out" "$url"
}
fetch "$MODEL_URL" "$MODEL" || { echo "模型下载失败，可手动放到 $MODEL"; exit 1; }
fetch "$TOKENIZER_URL" "$TOKENIZER" || { echo "tokenizer 下载失败"; exit 1; }

# ---------- 4. 语料 ----------
if [ ! -s "$TEXT" ]; then
  say "生成默认语料（把任意 .txt/.md 放进 data/ 会更好）"
  cat data/docs/*.md 2>/dev/null > "$TEXT"
fi
say "语料 $(wc -c < "$TEXT") 字节"

echo "[setup] 完成。下一步：bash run_all.sh"
