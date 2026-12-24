"""Run each VSA/baseline config in a fresh subprocess and collect time + peak-RSS."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(r"C:\Users\Student\Desktop\acn-selector")
WORKER = str(HERE / "vsa_perf_worker.py")

CONFIGS = [
    ("baseline", 512, 0),
    ("baseline", 1024, 0),
    ("vsa", 512, 32768),
    ("vsa", 1024, 32768),
    ("vsa", 1024, 65536),
]


def main():
    out = {}
    for mode, T, D in CONFIGS:
        cmd = [sys.executable, WORKER, "--mode", mode, "--T", str(T)]
        if D:
            cmd += ["--D", str(D)]
        print("RUN", mode, T, D, flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE), timeout=1200)
        if p.returncode != 0:
            print("FAILED", p.stderr[-2000:])
            continue
        rec = None
        for line in p.stdout.splitlines():
            if line.startswith("JSON:"):
                rec = json.loads(line[5:])
        if rec is None:
            print("no json", p.stdout[-1000:], p.stderr[-1000:])
            continue
        key = f"{mode}_T{T}" + (f"_D{D}" if D else "")
        out[key] = rec
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    with open(HERE / "runs" / "vsa_perf.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved")


if __name__ == "__main__":
    main()
