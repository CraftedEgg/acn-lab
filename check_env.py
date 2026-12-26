# -*- coding: utf-8 -*-
"""接手环境自检：python / torch / CUDA / GPU / 依赖 / 关键文件。

用法（在 acn-handover 目录或 acn-selector 目录下均可）：
    python check_env.py
"""
import importlib.util
import os
import sys


def main():
    print("python:", sys.version.replace("\n", " "))
    print("cwd:", os.getcwd())
    for name in ["torch", "numpy", "tokenizers", "psutil", "requests", "safetensors", "modelscope"]:
        print(f"  {name:12s}", "OK" if importlib.util.find_spec(name) else "MISSING")
    try:
        import torch
        print("torch:", torch.__version__)
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("device:", torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            print("capability: sm_%d%d  vram=%.1f GB" % (props.major, props.minor, props.total_memory / 1e9))
        else:
            print("注意：RTX 5060 需要 CUDA 12.8+ 的 PyTorch 构建（pip install torch --index-url https://download.pytorch.org/whl/cu128）")
    except Exception as exc:
        print("torch import failed:", exc)
    for p in ["acn-selector/cards15b_int8_official/meta.json",
              "acn-selector/data/corpus.txt",
              "acn-selector/acn_serve.py"]:
        print(f"  file {p}:", "OK" if os.path.exists(p) else "MISSING")


if __name__ == "__main__":
    main()
