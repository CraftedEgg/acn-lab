# -*- coding: utf-8 -*-
"""v61 本地 CPU 冒烟：reread + question/subqueries 子问题拆分检索 + --reread-dump。

规模小（1024 token 干草堆），只验证代码路径：多遍第一遍检索、问题段原位替换、
dump 写出、needle-in-selection 统计。跑法：py -3.12 smoke_v61_subsplit.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
PY = sys.executable
PORT = 8120
DUMP = HERE / "runs" / "smoke_v61_dump.json"
OUT = HERE / "runs" / "smoke_v61_out.json"
TOK = r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json"


def wait_health(port, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def run_case(subsplit: bool, tag: str):
    if DUMP.exists():
        DUMP.unlink()
    if OUT.exists():
        OUT.unlink()
    cmd = [PY, "acn_multineedle_test.py",
           "--base-url", f"http://127.0.0.1:{PORT}/v1",
           "--tokenizer", TOK, "--haystack", "data/corpus_wiki2m.txt",
           "--lengths", "1024", "--depths", "0.1,0.5,0.9",
           "--max-tokens", "8", "--dump", str(DUMP), "--out", str(OUT)]
    if subsplit:
        cmd.append("--subsplit")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=1200, env=env)
    print(f"--- {tag} rc={p.returncode}", flush=True)
    print(p.stdout[-2000:], flush=True)
    if p.stderr:
        print("stderr:", p.stderr[-1000:], flush=True)
    assert p.returncode == 0, tag
    d = json.loads(OUT.read_text(encoding="utf-8"))
    r = d["results"][0]
    dump = json.loads(DUMP.read_text(encoding="utf-8")) if DUMP.exists() else None
    print(f"[{tag}] result:", {k: r.get(k) for k in
          ("ok", "answer", "n_first_pass", "sel_blocks", "needles_in_selection", "codes_in_selection", "prompt_tokens", "sec")}, flush=True)
    return r, dump


def main():
    os.makedirs(HERE / "runs", exist_ok=True)
    cmd = [PY, "acn_v23_cached_retrieval.py",
           "--cards", "cards15b_int8_official", "--tokenizer", TOK,
           "--host", "127.0.0.1", "--port", str(PORT),
           "--max-context", "4096", "--max-new", "8", "--threads", "12", "--device", "cpu",
           "--chunk", "512", "--sink", "16", "--cardG", "64", "--topk", "128", "--exact",
           "--sel-mode", "global", "--final-union",
           "--decode-compress", "int8", "--decode-topk", "48",
           "--reread", "--reread-suffix", "256", "--reread-dump", str(DUMP)]
    log = open(HERE / "runs" / "smoke_v61_engine.log", "w", encoding="utf-8")
    srv = subprocess.Popen(cmd, cwd=str(HERE), stdout=log, stderr=subprocess.STDOUT)
    try:
        ok = wait_health(PORT)
        print("engine healthy:", ok, flush=True)
        assert ok, "engine failed to start"
        r1, d1 = run_case(False, "plain")
        assert r1.get("n_first_pass") == 1, r1
        assert r1.get("needles_in_selection"), r1
        r2, d2 = run_case(True, "subsplit")
        assert r2.get("n_first_pass") == 4, r2
        assert r2.get("needles_in_selection"), r2
        print("SMOKE PASS: plain n_first_pass=1, subsplit n_first_pass=4", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except Exception:
            srv.kill()
        log.close()


if __name__ == "__main__":
    main()
