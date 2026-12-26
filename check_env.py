# -*- coding: utf-8 -*-
"""接手环境自检（v2，含重建记忆 v3 检查项）。

用法（acn-handover-v2 目录、acn-selector 目录下都可以）：
    python check_env.py
"""
import importlib.util
import os
import sys
from pathlib import Path


def find_dir_with(start_dirs, marker, name):
    """在若干起始目录下找包含 marker 文件、且目录名含 name 的目录。"""
    hits = []
    for sd in start_dirs:
        p = Path(sd)
        if not p.exists():
            continue
        for cfg in p.glob(f"**/{name}/config.json"):
            hits.append(str(cfg.parent))
    return hits


def main():
    print("python:", sys.version.replace("\n", " "))
    print("cwd:", os.getcwd())
    mods = ["torch", "numpy", "tokenizers", "transformers", "psutil", "requests", "safetensors", "modelscope"]
    for name in mods:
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

    here = Path.cwd()
    roots = [here, here / "acn-selector", here.parent]
    for rel in ["acn-selector/reconstruction_memory_v3_pretrained_lm.py",
                "acn-selector/data/corpus.txt",
                "acn-selector/data/corpus_ext.txt",
                "acn-selector/cards15b_int8_official/meta.json"]:
        ok = any((r / rel).exists() for r in roots)
        print(f"  file {rel:55s}", "OK" if ok else "MISSING")

    # 找 Qwen2.5-0.5B（重建小 LM）和 Qwen2.5-1.5B-Instruct（导出卡片用）的位置
    bounds = [here / "models", here.parent / "models", here / "acn-selector" / "models"]
    small = find_dir_with(bounds, "config.json", "Qwen2.5-0.5B")
    big = find_dir_with(bounds, "config.json", "Qwen2.5-1.5B-Instruct")
    print("  Qwen2.5-0.5B dirs     :", small or "NOT FOUND（modelscope snapshot_download('Qwen/Qwen2.5-0.5B', cache_dir='models')）")
    print("  Qwen2.5-1.5B-Instr dirs:", big or "NOT FOUND（modelscope snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', cache_dir='models')）")


if __name__ == "__main__":
    main()
