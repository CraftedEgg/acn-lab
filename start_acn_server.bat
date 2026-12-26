@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set USE_TF=0
start "acn-serve" /min py -3.12 acn_serve.py --cards cards15b_int8_official --tokenizer "D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json" --port 8090 --max-context 2048 --max-new 256 --threads 12 --cache-int8
