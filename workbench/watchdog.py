# -*- coding: utf-8 -*-
"""ACN workbench 看门狗：每隔 120 秒检查面板是否响应，无响应则用 pythonw 重新拉起 workbench。
由 Startup 里的 acn_workbench_watchdog.vbs 用 pythonw 启动，常驻（无窗口）。"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def log(msg):
    try:
        d = ROOT / "runs"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "watchdog.log", "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def probe(port, timeout=4):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    cfg_path = Path(a.config).resolve()
    time.sleep(20)
    while True:
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            port = int(cfg.get("port", 8765))
            if not probe(port):
                pyw = Path(sys.executable)
                if pyw.name.lower() != "pythonw.exe":
                    c = pyw.with_name("pythonw.exe")
                    if c.exists():
                        pyw = c
                cmd = [str(pyw), str(ROOT / "workbench.py"), "--autostart", "--config", str(cfg_path)]
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.Popen(cmd, cwd=str(ROOT), creationflags=flags)
                log(f"workbench not responding on :{port} -> relaunched")
        except Exception as e:
            log(f"watchdog error: {e!r}")
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
