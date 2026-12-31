# -*- coding: utf-8 -*-
"""ACN 训练工作台（Windows 单文件版）
- Flask 网页控制面板：实时日志、CE/acc 曲线、内存/CPU 监控、预计剩余时间
- 训练进程管理：一键启动 / 从 checkpoint 续训 / 暂停 / 继续 / 停止 / 早停后继续
- 热设置：CPU 线程数、进程 RSS 上限、系统空闲内存底线、CPU 核心数、早停参数
- 后台静默开机自启动：`python workbench.py --autostart`（不弹 UI，自动续训到结束）

用法：
    py -3 workbench.py --open              # 打开浏览器并启动
    py -3 workbench.py --autostart         # 静默自启（不弹浏览器）
    py -3 workbench.py --install-autostart # 注册开机自启动（当前用户）
    py -3 workbench.py --uninstall-autostart
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path

import psutil
from flask import Flask, Response, jsonify, request

import corpus_lib

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
def default_config() -> dict:
    return {
        "host": "0.0.0.0",
        "port": 8765,
        "repo_dir": "acn-selector",
        "cards": "D:/acn/cards15b_int8_official",
        "tokenizer": "D:/acn/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master/tokenizer.json",
        "small_model": "D:/acn/models/models/Qwen--Qwen2.5-0.5B/snapshots/master",
        "text": "data/corpus_ext.txt",
        "run_dir": "runs",
        "run_name": "v3_mlp600",
        "training": {
            "cs": "4", "G": 16, "T_train": 512, "T_test": 1024, "train_start": 1024,
            "batch": 8, "steps": 600, "lr": 0.001, "threads": 6, "device": "cpu",
            "arch": "par", "lora_r": 8, "lora_alpha": 16.0, "lora_lr": 0.0003,
            "lora_mlp": True, "skip_gen": False, "card_bits": 32,
            "save_every": 100, "keep_ckpts": 3,
            "max_rss_mb": 0, "min_free_mb": 700, "cpu_affinity_count": 0,
            "hard_min_free_mb": 200, "hard_resume_mb": 1000,
            "early_stop": True, "early_pct": 0.15, "early_win": 50, "early_patience": 3,
        },
        "auto_start_on_launch": True,
        "auto_resume_on_boot": True,
        "restart_on_crash": True,
        "max_restarts_per_hour": 5,
    }


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def load_config(path: Path) -> dict:
    cfg = default_config()
    try:
        with open(path, "r", encoding="utf-8") as f:
            _merge(cfg, json.load(f))
    except FileNotFoundError:
        pass
    except Exception as e:  # 坏配置不致命
        print(f"[workbench] config load error: {e}", file=sys.stderr)
    return cfg


def _road(p: str, base: Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (base / q)


# --------------------------------------------------------------------------- #
# 管理器
# --------------------------------------------------------------------------- #
class Manager:
    def __init__(self, root: Path, cfg: dict, cfg_path: Path):
        self.root = root
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.repo_dir = _road(cfg["repo_dir"], root).resolve()
        self.run_dir = _road(cfg["run_dir"], root).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = cfg["run_name"]
        self.cs = str(cfg["training"].get("cs", "4")).split(",")[0].strip()
        self.script = self.repo_dir / "reconstruction_memory_v3_pretrained_lm.py"

        self.lock = threading.RLock()
        self.proc = None
        self.started_at = None
        self.exit_code = None
        self.stop_requested = False
        self.last_phase = "idle"
        self.queue_index = 0
        self.log_lines = deque(maxlen=4000)
        self.line_seq = 0
        self.state_path = self.run_dir / "workbench_state.json"
        self._metrics_key = None
        self._metrics_cache: list = []
        self._restart_times: list = []
        self._ps_proc = None
        self.corpus_dir = self.root / "corpora"
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.library_path = self.corpus_dir / "library.json"
        self._corpus_busy = False
        self.corpus_msg = ""
        self.library = self._load_library()

        t = cfg["training"]
        self.ctl = {
            "threads": int(t.get("threads", 6)),
            "max_rss_mb": int(t.get("max_rss_mb", 0)),
            "min_free_mb": int(t.get("min_free_mb", 0)),
            "cpu_affinity_count": int(t.get("cpu_affinity_count", 0)),
            "hard_min_free_mb": int(t.get("hard_min_free_mb", 0)),
            "hard_resume_mb": int(t.get("hard_resume_mb", 1000)),
            "early_stop_enabled": bool(t.get("early_stop", False)),
            "early_pct": float(t.get("early_pct", 0.15)),
            "early_win": int(t.get("early_win", 50)),
            "early_patience": int(t.get("early_patience", 3)),
            "pause": False, "stop": False, "early_resume_token": 0,
        }
        self._load_persisted_phase()
        self._write_ctl()
        threading.Thread(target=self._monitor_loop, daemon=True).start()

    # ---- 路径 ----
    def paths(self) -> dict:
        rd = self.run_dir
        return {
            "out": str(rd / f"{self.run_name}.json"),
            "status": str(rd / f"{self.run_name}_status.json"),
            "metrics": str(rd / f"{self.run_name}_metrics.jsonl"),
            "ctl": str(rd / f"{self.run_name}_control.json"),
            "log": str(rd / f"{self.run_name}_workbench.log"),
            "ckpt": str(rd / "checkpoints" / f"{self.run_name}_c{self.cs}.pt"),
        }

    # ---- 小工具 ----
    def _python_exe(self) -> str:
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe":
            cand = exe.with_name("python.exe")
            if cand.exists():
                return str(cand)
        return str(exe)

    def _read_trainer_status(self):
        try:
            with open(self.paths()["status"], "r", encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, dict) else None
        except Exception:
            return None

    def _load_persisted_phase(self):
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.last_phase = str(d.get("phase", "idle"))
            self.queue_index = int(d.get("queue_index", 0))
        except Exception:
            self.last_phase = "idle"
            self.queue_index = 0

    def _persist_phase(self, phase: str):
        self.last_phase = phase
        try:
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({
                "phase": phase, "run_name": self.run_name, "updated": time.time(),
                "started_at": self.started_at, "pid": (self.proc.pid if self.proc is not None else None),
                "completed": (self._read_trainer_status() or {}).get("completed"),
                "steps": (self._read_trainer_status() or {}).get("steps", self.cfg["training"].get("steps")),
                "queue_index": int(getattr(self, "queue_index", 0)),
            }, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception:
            pass

    def _append_log(self, line: str):
        with self.lock:
            self.line_seq += 1
            self.log_lines.append(line)
        try:
            p = Path(self.paths()["log"])
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _write_ctl(self):
        p = self.paths()["ctl"]
        try:
            tmp = Path(p).with_suffix(".tmp")
            tmp.write_text(json.dumps(self.ctl, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p)
        except Exception:
            pass

    def _save_config(self):
        try:
            with open(self.cfg_path, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _monitor_loop(self):
        while True:
            time.sleep(2.0)
            try:
                self.refresh_phase()
            except Exception:
                pass

    def refresh_phase(self):
        with self.lock:
            if self.proc is not None:
                tr = self._read_trainer_status() or {}
                ph = tr.get("state") or "starting"
                if ph != self.last_phase:
                    self._persist_phase(ph)

    # ---- 训练命令 ----
    def _train_cmd(self, resume: bool = False) -> list:
        t = self.cfg["training"]
        p = self.paths()
        text = Path(self.cfg["text"])
        if not text.is_absolute():
            text = (self.repo_dir / text).resolve()
        cmd = [
            self._python_exe(), "-u", str(self.script),
            "--cards", str(self.cfg["cards"]),
            "--tokenizer", str(self.cfg["tokenizer"]),
            "--small-model", str(self.cfg["small_model"]),
            "--text", str(text),
            "--cs", str(self.cs), "--G", str(t["G"]),
            "--T-train", str(t["T_train"]), "--T-test", str(t["T_test"]),
            "--train-start", str(t["train_start"]),
            "--batch", str(t["batch"]), "--steps", str(t["steps"]),
            "--lr", str(t["lr"]), "--threads", str(t["threads"]),
            "--device", str(t.get("device", "cpu")),
            "--arch", str(t.get("arch", "par")),
            "--lora-r", str(t.get("lora_r", 0)),
            "--lora-alpha", str(t.get("lora_alpha", 16.0)),
            "--lora-lr", str(t.get("lora_lr", 3e-4)),
            "--card-bits", str(t.get("card_bits", 32)),
            "--save-ckpt",
            "--save-every", str(t.get("save_every", 0)),
            "--keep-ckpts", str(t.get("keep_ckpts", 3)),
            "--min-free-mb", str(t.get("min_free_mb", 0)),
            "--max-rss-mb", str(t.get("max_rss_mb", 0)),
            "--hard-min-free-mb", str(t.get("hard_min_free_mb", 0)),
            "--hard-resume-mb", str(t.get("hard_resume_mb", 1000)),
            "--out", p["out"], "--ctl-file", p["ctl"],
            "--status-file", p["status"], "--metrics-file", p["metrics"],
        ]
        if t.get("lora_mlp"):
            cmd.append("--lora-mlp")
        if t.get("skip_gen"):
            cmd.append("--skip-gen")
        if t.get("early_stop"):
            cmd += ["--early-stop",
                    "--early-pct", str(t.get("early_pct", 0.15)),
                    "--early-win", str(t.get("early_win", 50)),
                    "--early-patience", str(t.get("early_patience", 3))]
        if resume:
            cmd += ["--resume", p["ckpt"]]
        return cmd

    # ---- 启停 ----
    def start(self, resume: bool = False) -> dict:
        with self.lock:
            if self.proc is not None:
                return {"ok": False, "error": "训练进程已经在运行"}
            p = self.paths()
            if resume and not Path(p["ckpt"]).exists():
                return {"ok": False, "error": "没有可续训的 checkpoint: " + p["ckpt"]}
            if not self.script.exists():
                return {"ok": False, "error": "找不到训练脚本: " + str(self.script)}
            if not resume:
                for key in ("status", "metrics"):
                    try:
                        Path(p[key]).unlink()
                    except OSError:
                        pass
            self.ctl["pause"] = False
            self.ctl["stop"] = False
            self._write_ctl()
            cmd = self._train_cmd(resume=resume)
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            env.setdefault("USE_TF", "0")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            try:
                proc = subprocess.Popen(
                    cmd, cwd=str(self.repo_dir), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    text=True, encoding="utf-8", errors="replace",
                    bufsize=1, env=env, creationflags=flags)
            except Exception as e:
                self._persist_phase("crashed")
                self._append_log(f"[workbench] 启动失败: {e}")
                return {"ok": False, "error": str(e)}
            self.proc = proc
            self.started_at = time.time()
            self.exit_code = None
            self.stop_requested = False
            self._ps_proc = None
            self._persist_phase("starting")
            self._append_log(f"[workbench] 启动训练 pid={proc.pid} resume={resume}")
            self._append_log("[workbench] cmd=" + " ".join(str(x) for x in cmd))
            threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
            return {"ok": True, "pid": proc.pid, "resume": resume}

    def _reader(self, proc):
        try:
            for line in proc.stdout:
                self._append_log(line.rstrip("\r\n"))
        except Exception as e:
            self._append_log(f"[workbench] reader error: {e}")
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
        rc = proc.wait()
        with self.lock:
            if self.proc is not proc:
                return
            self.proc = None
            self.exit_code = rc
            tr = self._read_trainer_status() or {}
            tstate = tr.get("state")
            if self.stop_requested or tstate == "stopped":
                ph = "stopped"
            elif tstate == "finished":
                ph = "finished"
            else:
                ph = "crashed"
            self._persist_phase(ph)
            self._append_log(f"[workbench] 训练进程退出 code={rc} trainer_state={tstate} -> {ph}")
            self.stop_requested = False
            self._ps_proc = None
            if ph == "crashed" and self.cfg.get("restart_on_crash", True):
                self._schedule_restart()
            elif ph == "finished" and self.cfg.get("queue_enabled", False):
                self._advance_queue()

    def _schedule_restart(self):
        now = time.time()
        self._restart_times = [t for t in self._restart_times if now - t < 3600]
        mx = int(self.cfg.get("max_restarts_per_hour", 5))
        if len(self._restart_times) >= mx:
            self._append_log(f"[workbench] 一小时内已自动重启 {mx} 次，放弃")
            return
        if not Path(self.paths()["ckpt"]).exists():
            self._append_log("[workbench] 无 checkpoint，无法自动续训")
            return
        self._restart_times.append(now)
        self._append_log("[workbench] 8 秒后自动续训…")
        threading.Timer(8.0, lambda: self.start(resume=True)).start()

    def stop(self) -> dict:
        with self.lock:
            if self.proc is None:
                return {"ok": False, "error": "没有在运行的训练进程"}
            self.stop_requested = True
            self.ctl["stop"] = True
            self._write_ctl()
            proc = self.proc
        def killer():
            t0 = time.time()
            while time.time() - t0 < 15:
                if proc.poll() is not None:
                    return
                time.sleep(0.5)
            try:
                proc.kill()
                self._append_log("[workbench] 训练进程 15 秒未退出，已强制结束")
            except Exception:
                pass
        threading.Thread(target=killer, daemon=True).start()
        self._append_log("[workbench] 已发送停止指令（等待训练循环存档后退出）")
        return {"ok": True}

    def set_pause(self, flag: bool) -> dict:
        with self.lock:
            if self.proc is None:
                return {"ok": False, "error": "训练未在运行"}
            self.ctl["pause"] = bool(flag)
            self._write_ctl()
            self._append_log("[workbench] 已发送暂停指令" if flag else "[workbench] 已发送继续指令")
            return {"ok": True}

    def early_resume(self) -> dict:
        with self.lock:
            self.ctl["early_resume_token"] = int(self.ctl.get("early_resume_token", 0)) + 1
            self.ctl["pause"] = False
            self._write_ctl()
            self._append_log("[workbench] 早停后继续（基线重置为当前 CE 水平）")
            return {"ok": True}

    def apply_control(self, body: dict) -> dict:
        t = self.cfg["training"]
        nproc = os.cpu_count() or 1
        out = {}
        with self.lock:
            def _i(key):
                v = int(body[key])
                return v
            if "threads" in body:
                v = max(1, min(_i("threads"), nproc * 2))
                self.ctl["threads"] = v; t["threads"] = v; out["threads"] = v
            if "max_rss_mb" in body:
                v = max(0, _i("max_rss_mb"))
                self.ctl["max_rss_mb"] = v; t["max_rss_mb"] = v; out["max_rss_mb"] = v
            if "min_free_mb" in body:
                v = max(0, _i("min_free_mb"))
                self.ctl["min_free_mb"] = v; t["min_free_mb"] = v; out["min_free_mb"] = v
            if "hard_min_free_mb" in body:
                v = max(0, _i("hard_min_free_mb"))
                self.ctl["hard_min_free_mb"] = v; t["hard_min_free_mb"] = v; out["hard_min_free_mb"] = v
            if "hard_resume_mb" in body:
                v = max(1, _i("hard_resume_mb"))
                self.ctl["hard_resume_mb"] = v; t["hard_resume_mb"] = v; out["hard_resume_mb"] = v
            if "cpu_affinity_count" in body:
                v = max(0, min(_i("cpu_affinity_count"), nproc))
                self.ctl["cpu_affinity_count"] = v; t["cpu_affinity_count"] = v; out["cpu_affinity_count"] = v
            if "early_stop" in body:
                v = bool(body["early_stop"])
                self.ctl["early_stop_enabled"] = v; t["early_stop"] = v; out["early_stop"] = v
            if "early_pct" in body:
                v = float(body["early_pct"])
                self.ctl["early_pct"] = v; t["early_pct"] = v; out["early_pct"] = v
            if "early_win" in body:
                v = max(5, _i("early_win"))
                self.ctl["early_win"] = v; t["early_win"] = v; out["early_win"] = v
            if "early_patience" in body:
                v = max(1, _i("early_patience"))
                self.ctl["early_patience"] = v; t["early_patience"] = v; out["early_patience"] = v
            if "steps" in body:
                v = max(1, _i("steps"))
                t["steps"] = v; out["steps"] = v
            self._write_ctl()
            self._save_config()
        return {"ok": True, "applied": out, "control": dict(self.ctl)}

    # ---- 语料库 ----
    def _load_library(self) -> list:
        try:
            with open(self.library_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, list) else []
        except Exception:
            return []

    def _save_library(self):
        try:
            tmp = self.library_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.library, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.library_path)
        except Exception:
            pass

    def _set_corpus_msg(self, msg: str):
        with self.lock:
            self.corpus_msg = f"[{time.strftime('%H:%M:%S')}] {msg}"
            self._append_log("[corpus] " + msg)

    def start_download(self, items: list) -> dict:
        with self.lock:
            if self._corpus_busy:
                return {"ok": False, "error": "语料任务进行中，请稍候"}
            self._corpus_busy = True
            self.corpus_msg = "开始下载语料…"
        threading.Thread(target=self._download_worker, args=(list(items),), daemon=True).start()
        return {"ok": True}

    def _download_worker(self, items):
        try:
            for it in items:
                sid = str(it.get("id") or "")
                tok = int(it.get("tokens") or 0)
                if sid == "__custom__":
                    url = str(it.get("url") or "").strip()
                    if not url.startswith("http"):
                        raise ValueError("自定义链接无效")
                    sid = "custom_%d" % int(time.time())
                    tail = url.split("/")[-1][:60] or sid
                    preset = {"id": sid, "name": "自定义: " + tail,
                              "kind": "text_url", "url": url, "default_tokens": 200000}
                    tok = tok or preset["default_tokens"]
                else:
                    preset = next((p for p in corpus_lib.PRESETS if p["id"] == sid), None)
                    if preset is None:
                        raise ValueError("未知语料源: " + sid)
                    tok = tok or int(preset.get("default_tokens", 100000))
                self._set_corpus_msg(f"下载 {preset['name']}（目标 {tok} tokens）…")
                counter = corpus_lib.Counter(self.cfg.get("tokenizer"))
                text, cnt = corpus_lib.run_download(preset, tok, counter, self._set_corpus_msg)
                if not text:
                    raise RuntimeError("下载结果为空")
                fn = f"{sid}.txt"
                p = self.corpus_dir / fn
                p.write_text(text, encoding="utf-8")
                entry = {"id": sid, "name": preset["name"], "file": fn, "path": str(p),
                         "bytes": p.stat().st_size, "tokens": int(cnt), "url": preset["url"],
                         "kind": preset.get("kind"), "created": time.time()}
                with self.lock:
                    self.library = [e for e in self.library if e.get("id") != sid] + [entry]
                    self._save_library()
                self._set_corpus_msg(f"完成 {preset['name']}: {cnt} tokens, {p.stat().st_size} bytes -> {p}")
        except Exception as e:
            self._set_corpus_msg(f"下载失败: {e}")
        finally:
            with self.lock:
                self._corpus_busy = False

    def build_active(self, ids: list) -> dict:
        with self.lock:
            if self._corpus_busy:
                return {"ok": False, "error": "语料任务进行中，请稍候"}
            want = set(str(x) for x in ids)
            sel = [e for e in self.library if e.get("id") in want]
            if not sel:
                return {"ok": False, "error": "没有选中已下载的语料"}
            self._corpus_busy = True
            self.corpus_msg = "构建训练语料…"
        threading.Thread(target=self._build_worker, args=(sel,), daemon=True).start()
        return {"ok": True}

    def _build_worker(self, sel):
        try:
            parts = []
            for e in sel:
                parts.append(Path(e["path"]).read_text(encoding="utf-8", errors="replace"))
            text = "\n\n".join(parts)
            active = self.corpus_dir / "active_corpus.txt"
            active.write_text(text, encoding="utf-8")
            self._set_corpus_msg("统计 token…")
            counter = corpus_lib.Counter(self.cfg.get("tokenizer"))
            cnt = counter.count(text)
            del text
            with self.lock:
                self.cfg["text"] = str(active)
                self.cfg["corpus_active"] = {
                    "name": " + ".join(e["name"] for e in sel), "files": [e["id"] for e in sel],
                    "tokens": int(cnt), "bytes": active.stat().st_size, "updated": time.time(),
                }
                self._save_config()
                running = self.proc is not None
            warn = "（训练进行中：该语料要停止并点“开始新训练”后才生效）" if running else ""
            self._set_corpus_msg(f"训练语料已更新: {cnt} tokens, {active.stat().st_size} bytes{warn}")
        except Exception as e:
            self._set_corpus_msg(f"构建失败: {e}")
        finally:
            with self.lock:
                self._corpus_busy = False

    def delete_corpus(self, cid: str) -> dict:
        with self.lock:
            if self._corpus_busy:
                return {"ok": False, "error": "语料任务进行中"}
            ent = next((e for e in self.library if e.get("id") == cid), None)
            if ent is None:
                return {"ok": False, "error": "条目不存在"}
            self.library = [e for e in self.library if e.get("id") != cid]
            try:
                Path(ent["path"]).unlink()
            except OSError:
                pass
            self._save_library()
            self.corpus_msg = f"已删除语料 {cid}"
        return {"ok": True}

    # ---- 任务队列 ----
    def _apply_job(self, idx: int) -> str:
        q = self.cfg.get("queue") or []
        job = q[idx] if 0 <= idx < len(q) else None
        if job is None:
            raise IndexError("queue index out of range")
        name = job.get("run_name") or job.get("name") or f"job{idx + 1}"
        self.run_name = name
        self.cfg["run_name"] = name
        if job.get("text"):
            self.cfg["text"] = job["text"]
        for k, v in (job.get("training") or {}).items():
            self.cfg["training"][k] = v
        self.cs = str(self.cfg["training"].get("cs", self.cs)).split(",")[0].strip()
        if "corpus_active" in job:
            self.cfg["corpus_active"] = job["corpus_active"]
        self.queue_index = idx + 1
        self._save_config()
        self._write_ctl()
        return name

    def _advance_queue(self) -> bool:
        with self.lock:
            if not self.cfg.get("queue_enabled", False):
                return False
            q = self.cfg.get("queue") or []
            idx = int(getattr(self, "queue_index", 0))
            if idx >= len(q):
                self._append_log("[workbench] 队列已全部完成")
                return False
            name = self._apply_job(idx)
            self._append_log(f"[workbench] 队列推进: [{idx + 1}/{len(q)}] -> {name}")
        r = self.start(resume=False)
        if not r.get("ok"):
            self._append_log(f"[workbench] 队列任务启动失败: {r.get('error')}")
            return False
        return True

    # ---- 自启动 ----
    def autostart_logic(self, allow_fresh: bool = True):
        ph = self.last_phase
        if not self.cfg.get("auto_start_on_launch", True):
            return
        if ph == "finished":
            if self.cfg.get("queue_enabled", False) and int(self.queue_index) < len(self.cfg.get("queue") or []):
                self._append_log("[workbench] 检测到上一任务完成，启动队列下一项")
                self._advance_queue()
            return
        if ph == "stopped":
            return
        if ph == "idle":
            if allow_fresh and not Path(self.paths()["ckpt"]).exists():
                self.start(resume=False)
            elif allow_fresh and Path(self.paths()["ckpt"]).exists():
                # 有 checkpoint 但无状态文件：谨慎起见从头开始
                self.start(resume=False)
            return
        if not self.cfg.get("auto_resume_on_boot", True):
            return
        if Path(self.paths()["ckpt"]).exists():
            self.start(resume=True)
        else:
            self._append_log("[workbench] 上次未完成但没有 checkpoint，等待手动开始")

    # ---- 指标 ----
    def _metrics(self):
        p = Path(self.paths()["metrics"])
        try:
            st = p.stat()
        except OSError:
            return []
        key = (st.st_mtime_ns, st.st_size)
        if self._metrics_key != key:
            arr = []
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip("\x00 \t\r\n")
                        if not line:
                            continue
                        try:
                            r = json.loads(line)
                        except Exception:
                            continue
                        if isinstance(r, dict) and r.get("step") is not None:
                            arr.append(r)
            except OSError:
                pass
            by_step = {}
            for r in arr:
                try:
                    by_step[int(r["step"])] = r
                except Exception:
                    pass
            arr = [by_step[k] for k in sorted(by_step)]
            self._metrics_cache = arr[-20000:]
            self._metrics_key = key
        return self._metrics_cache

    # ---- API state ----
    def state(self) -> dict:
        self.refresh_phase()
        with self.lock:
            proc = self.proc
            tr = self._read_trainer_status() or {}
            phase = self.last_phase
            control = dict(self.ctl)
            logs = list(self.log_lines)[-200:]
            metrics = self._metrics()
            pid = tr.get("pid") or (proc.pid if proc is not None else None)
            exit_code = self.exit_code
            started = self.started_at
            corpus = {
                "busy": self._corpus_busy,
                "message": self.corpus_msg,
                "presets": corpus_lib.PRESETS,
                "library": list(self.library),
                "active": self.cfg.get("corpus_active"),
                "active_text": self.cfg.get("text"),
            }
            queue_info = {
                "enabled": bool(self.cfg.get("queue_enabled", False)),
                "index": int(getattr(self, "queue_index", 0)),
                "total": len(self.cfg.get("queue") or []),
                "items": [(j.get("run_name") or j.get("name") or f"job{i + 1}")
                          for i, j in enumerate(self.cfg.get("queue") or [])],
            }
        vm = psutil.virtual_memory()
        sys_cpu = psutil.cpu_percent(None)
        rss_mb = pcpu = nthreads = None
        if pid and proc is not None:
            try:
                if self._ps_proc is None or self._ps_proc.pid != int(pid):
                    self._ps_proc = psutil.Process(int(pid))
                pcpu = self._ps_proc.cpu_percent(None)
                rss_mb = self._ps_proc.memory_info().rss / 1e6
                nthreads = self._ps_proc.num_threads()
            except Exception:
                pass
        if rss_mb is None:
            rss_mb = tr.get("rss_mb")

        arr = []
        for m in metrics:
            arr.append([m.get("step"), m.get("ce"), m.get("tf_acc"), m.get("micro"),
                        m.get("rss_mb"), m.get("avail_mb"), m.get("t")])
        if len(arr) > 400:
            step = len(arr) / 400.0
            ds = [arr[int(i * step)] for i in range(400)]
            ds[-1] = arr[-1]
            arr = ds

        return {
            "time": time.time(),
            "phase": phase,
            "proc": {"alive": proc is not None, "pid": pid, "exit_code": exit_code, "started_at": started},
            "trainer": tr,
            "resource": {
                "sys_cpu": sys_cpu, "proc_cpu": pcpu, "rss_mb": rss_mb,
                "mem_total_mb": vm.total / 1e6, "mem_avail_mb": vm.available / 1e6,
                "mem_used_mb": (vm.total - vm.available) / 1e6,
                "cpu_count": os.cpu_count(), "os_threads": nthreads,
            },
            "control": control,
            "config": {
                "run_name": self.run_name, "steps": self.cfg["training"]["steps"],
                "batch": self.cfg["training"]["batch"], "cs": self.cs,
                "lora_mlp": bool(self.cfg["training"].get("lora_mlp")),
                "repo_dir": str(self.repo_dir),
            },
            "metrics": arr,
            "logs": logs,
            "files": self.paths(),
            "corpus": corpus,
            "queue": queue_info,
        }


# --------------------------------------------------------------------------- #
# 开机自启动（当前用户 Startup 文件夹里的 .vbs，用 pythonw 静默运行）
# --------------------------------------------------------------------------- #
def _startup_vbs() -> Path:
    return (Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu"
            / "Programs" / "Startup" / "acn_workbench_autostart.vbs")


def _watchdog_vbs() -> Path:
    return _startup_vbs().with_name("acn_workbench_watchdog.vbs")


def install_autostart(root: Path, cfg_path: Path):
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")
    runner = pyw if pyw.exists() else exe
    vbs = _startup_vbs()
    vbs.parent.mkdir(parents=True, exist_ok=True)
    script = str(root / "workbench.py")
    cmd = f'"{runner}" "{script}" --autostart --config "{cfg_path}"'
    vbs_cmd = cmd.replace('"', '""')
    content = ('Set sh = CreateObject("WScript.Shell")\r\n'
               f'sh.CurrentDirectory = "{root}"\r\n'
               f'sh.Run "{vbs_cmd}", 0, False\r\n')
    vbs.write_text(content, encoding="utf-16")
    print(f"[autostart] 已写入 {vbs}")
    print(f"[autostart] 内容: {cmd}")
    wd_script = str(root / "watchdog.py")
    wd_cmd = f'"{runner}" "{wd_script}" --config "{cfg_path}"'
    wd_vbs_cmd = wd_cmd.replace('"', '""')
    wd_content = ('Set sh = CreateObject("WScript.Shell")\r\n'
                  f'sh.CurrentDirectory = "{root}"\r\n'
                  f'sh.Run "{wd_vbs_cmd}", 0, False\r\n')
    wd_vbs = _watchdog_vbs()
    wd_vbs.write_text(wd_content, encoding="utf-16")
    print(f"[autostart] 已写入看门狗 {wd_vbs}")
    print(f"[autostart] 看门狗内容: {wd_cmd}")


def uninstall_autostart():
    for vbs in (_startup_vbs(), _watchdog_vbs()):
        try:
            vbs.unlink()
            print(f"[autostart] 已移除 {vbs}")
        except FileNotFoundError:
            print(f"[autostart] 未安装: {vbs}")


# --------------------------------------------------------------------------- #
# Web 页面
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ACN 训练工作台</title>
<style>
:root{--bg:#0f141b;--card:#171e29;--line:#253041;--fg:#dbe4f0;--dim:#8296ad;--acc:#4aa8ff;--ok:#3ddc84;--warn:#ffb020;--bad:#ff5c5c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}
#app{max-width:1180px;margin:0 auto;padding:14px}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.brand{font-size:18px;font-weight:600}
.sub{font-size:12px;color:var(--dim);margin-left:8px;font-weight:400}
.badge{padding:3px 12px;border-radius:20px;background:#263243;font-weight:600}
.badge.running{background:#123a26;color:var(--ok)} .badge.paused,.badge.paused_earlystop{background:#3a2f10;color:var(--warn)}
.badge.finished{background:#123a26;color:var(--ok)} .badge.crashed,.badge.stopped{background:#3a1515;color:var(--bad)}
.grid{display:grid;gap:12px} .top{grid-template-columns:1fr 1fr} .charts{grid-template-columns:1fr 1fr;margin-top:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.row{display:flex;justify-content:space-between;padding:2px 0}
.k{color:var(--dim)} .v b{font-size:16px}
.bar{height:10px;background:#0c1118;border-radius:6px;overflow:hidden;margin:6px 0 8px}
#barFill{height:100%;width:0%;background:linear-gradient(90deg,#2e6fd8,#4aa8ff);transition:width .4s}
.controls{margin-top:12px}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}
button{background:#243145;color:var(--fg);border:1px solid #33465f;border-radius:7px;padding:6px 12px;cursor:pointer;font-size:13px}
button:hover{background:#2d3e57} button.primary{background:#1d4f9c;border-color:#2a6bd0} button.danger{background:#5a1c1c;border-color:#8b2b2b}
button:disabled{opacity:.45;cursor:default}
.hot{display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin:6px 0}
.hot label{color:var(--dim);display:flex;align-items:center;gap:5px}
input[type=number]{width:78px;background:#0c1118;color:var(--fg);border:1px solid #2b3a4d;border-radius:5px;padding:3px 6px}
input[type=checkbox]{accent-color:var(--acc)}
#ctlMsg{min-height:18px;color:var(--ok);margin-top:4px}
.cap{color:var(--dim);font-size:12px;margin-bottom:6px}
canvas{width:100%;height:210px;display:block}
.logcard{margin-top:12px}
pre#log{height:250px;overflow:auto;margin:0;background:#0a0e14;border:1px solid var(--line);border-radius:8px;padding:8px;font:12px/1.45 Consolas,monospace;color:#c6d3e3;white-space:pre-wrap;word-break:break-all}
.dim{color:var(--dim)}
.corpuscard{margin-top:12px}
.presetLine{display:flex;gap:12px;align-items:center;margin:3px 0;flex-wrap:wrap}
.libRow{display:flex;gap:10px;align-items:center;margin:2px 0;flex-wrap:wrap}
.badge2{background:#1f2c3f;border-radius:4px;padding:0 6px;font-size:11px;color:var(--dim)}
#inCustomUrl{background:#0c1118;color:var(--fg);border:1px solid #2b3a4d;border-radius:5px;padding:3px 6px}
@media (max-width:820px){.top,.charts{grid-template-columns:1fr}}
</style></head>
<body><div id="app">
<header><div class="brand">ACN 训练工作台<span class="sub" id="runName"></span></div><div class="badge" id="badge">—</div></header>

<section class="grid top">
 <div class="card">
  <div class="row"><span class="k">训练进度</span><span class="v"><b id="completed">-</b> / <span id="steps">-</span> <span class="dim" id="pct"></span></span></div>
  <div class="bar"><div id="barFill"></div></div>
  <div class="row"><span class="k">预计剩余（仅训练）</span><span class="v" id="eta">-</span></div>
  <div class="row"><span class="k">已用时间</span><span class="v" id="elapsed">-</span></div>
  <div class="row"><span class="k">速度</span><span class="v" id="rate">-</span></div>
  <div class="row"><span class="k">CE / tf_acc</span><span class="v"><span id="ce">-</span> / <span id="acc">-</span></span></div>
  <div class="row"><span class="k">micro-batch / 有效 batch</span><span class="v" id="micro">-</span></div>
  <div class="row"><span class="k">早停状态</span><span class="v" id="es">-</span></div>
 </div>
 <div class="card">
  <div class="row"><span class="k">系统 CPU</span><span class="v" id="sysCpu">-</span></div>
  <div class="row"><span class="k">训练进程 CPU</span><span class="v" id="procCpu">-</span></div>
  <div class="row"><span class="k">训练进程 RSS</span><span class="v" id="rss">-</span></div>
  <div class="row"><span class="k">系统可用内存</span><span class="v" id="memAvail">-</span></div>
  <div class="row"><span class="k">系统总内存</span><span class="v" id="memTotal">-</span></div>
  <div class="row"><span class="k">torch 线程 / OS 线程</span><span class="v" id="threads">-</span></div>
  <div class="row"><span class="k">PID / 退出码</span><span class="v" id="pid">-</span></div>
 </div>
</section>

<section class="card controls">
 <div class="btns">
  <button id="btnStart" class="primary">开始新训练</button>
  <button id="btnResumeRun">从存档续训</button>
  <button id="btnPause">暂停</button>
  <button id="btnResume">继续</button>
  <button id="btnEarlyResume">早停后继续</button>
  <button id="btnStop" class="danger">停止</button>
 </div>
 <div class="hot">
  <label>CPU 线程 <input id="inThreads" type="number" min="1" step="1"></label>
  <label>进程 RSS 上限 MB <input id="inMaxRss" type="number" min="0" step="128"></label>
  <label>系统空闲内存底线 MB <input id="inMinFree" type="number" min="0" step="128"></label>
  <label>CPU 核心数(0=不限) <input id="inAff" type="number" min="0" step="1"></label>
  <label>总步数(下次开始/续训生效) <input id="inSteps" type="number" min="1" step="100"></label>
 </div>
 <div class="hot">
  <label><input id="inEsOn" type="checkbox"> 早停</label>
  <label>CE 恶化 % <input id="inEsPct" type="number" min="0" step="1"></label>
  <label>窗口步 <input id="inEsWin" type="number" min="5" step="1"></label>
  <label>连续次数 <input id="inEsPat" type="number" min="1" step="1"></label>
  <button id="btnApply">应用热设置</button>
 </div>
 <div id="ctlMsg"></div>
</section>

<section class="grid charts">
 <div class="card"><div class="cap">CE 曲线（每 step 一个点）</div><canvas id="chartCe"></canvas></div>
 <div class="card"><div class="cap">进程 RSS / 系统可用内存 (MB)</div><canvas id="chartMem"></canvas></div>
</section>

<section class="card corpuscard">
 <div class="cap">语料库（下载后勾选 → 构建训练语料；训练进行中改动需先停训，再点“开始新训练”才生效）</div>
 <div id="presetList"></div>
 <div class="hot"><label>自定义纯文本直链 <input id="inCustomUrl" type="url" style="width:420px" placeholder="https://.../text.txt"></label>
  <label>tokens <input id="inCustomTokens" type="number" value="200000" step="10000"></label>
  <button id="btnDlCustom">下载</button></div>
 <div class="btns"><button id="btnDl">下载所选语料</button><span class="dim" id="corpusBusy"></span></div>
 <div class="cap">已下载语料（按列表顺序合并）</div>
 <div id="libList"></div>
 <div class="btns"><button id="btnBuild" class="primary">用勾选语料构建训练语料</button><span class="dim" id="activeCorpus"></span></div>
 <div id="corpusMsg" class="dim" style="min-height:18px"></div>
</section>

<section class="card logcard"><div class="cap">实时日志</div><pre id="log"></pre></section>
</div>

<script>
const $ = id => document.getElementById(id);
const ST = {starting:'启动中', running:'运行中', paused:'已暂停', paused_earlystop:'早停暂停',
            evaluating:'评估中', finished:'已完成', stopped:'已停止', crashed:'已崩溃', idle:'空闲'};
let lastLogs = '';
let lastCtl = '';
let lastMetricsLen = -1;
let lastData = null;
let lastSteps = null;

function fmtDur(s){
  if(s === null || s === undefined || isNaN(s)) return '-';
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s/3600), m = Math.floor((s%3600)/60), sec = s%60;
  if(h > 0) return h + 'h' + String(m).padStart(2,'0') + 'm';
  if(m > 0) return m + 'm' + String(sec).padStart(2,'0') + 's';
  return sec + 's';
}
function fmtMB(v){ return (v===null||v===undefined) ? '-' : Math.round(v) + ' MB'; }
function pct1(v){ return (v===null||v===undefined||isNaN(v)) ? '-' : (v*100).toFixed(1) + '%'; }

function render(s){
  lastData = s;
  const tr = s.trainer || {};
  const res = s.resource || {};
  const cfg = s.config || {};
  const ctl = s.control || {};
  const phase = s.phase || 'idle';

  $('runName').textContent = cfg.run_name || '';
  const badge = $('badge');
  badge.textContent = ST[phase] || phase;
  badge.className = 'badge ' + phase;

  const done = (tr.completed !== undefined && tr.completed !== null) ? tr.completed : 0;
  const steps = tr.steps || cfg.steps || 0;
  $('completed').textContent = done;
  $('steps').textContent = steps;
  $('pct').textContent = steps ? '(' + (done*100/steps).toFixed(1) + '%)' : '';
  $('barFill').style.width = steps ? Math.min(100, done*100/steps) + '%' : '0%';

  $('eta').textContent = (phase === 'running' && tr.eta_s !== undefined) ? fmtDur(tr.eta_s) : (phase === 'paused' || phase === 'paused_earlystop' ? '暂停中 ' + fmtDur((tr.eta_s)||0) + '（不计暂停）' : '-');
  $('elapsed').textContent = fmtDur(tr.active_s);
  $('rate').textContent = tr.avg_s_per_step ? (tr.avg_s_per_step.toFixed(2) + ' s/step') : '-';
  $('ce').textContent = (tr.ce !== undefined && tr.ce !== null) ? tr.ce.toFixed(4) : '-';
  $('acc').textContent = tr.tf_acc !== undefined ? pct1(tr.tf_acc) : '-';
  $('micro').textContent = (tr.micro !== undefined ? tr.micro : '-') + ' / ' + (tr.batch || cfg.batch || '-');

  let esTxt = ctl.early_stop_enabled ? '开' : '关';
  if(ctl.early_stop_enabled){
    esTxt += ' · 阈值 ' + (Number(ctl.early_pct)*100).toFixed(0) + '% · 窗口 ' + ctl.early_win + ' · 连续 ' + ctl.early_patience;
    if(tr.es_best !== undefined && tr.es_best !== null) esTxt += ' · 最优窗口CE ' + Number(tr.es_best).toFixed(4);
    if(tr.es_bad) esTxt += ' · 恶化计数 ' + tr.es_bad;
    if(tr.state === 'paused_earlystop' && tr.es_cur !== undefined) esTxt += ' · 当前窗口CE ' + Number(tr.es_cur).toFixed(4);
  }
  $('es').textContent = esTxt;

  $('sysCpu').textContent = res.sys_cpu !== undefined ? res.sys_cpu.toFixed(1) + ' %' : '-';
  $('procCpu').textContent = (res.proc_cpu !== null && res.proc_cpu !== undefined) ? res.proc_cpu.toFixed(1) + ' %' : '-';
  $('rss').textContent = fmtMB(res.rss_mb);
  $('memAvail').textContent = fmtMB(res.mem_avail_mb) + (res.mem_total_mb ? ' / ' + Math.round(res.mem_total_mb) + ' MB' : '');
  $('memTotal').textContent = fmtMB(res.mem_total_mb);
  $('threads').textContent = (tr.threads !== undefined ? tr.threads : (ctl.threads !== undefined ? ctl.threads : '-')) + ' / ' + (res.os_threads !== undefined && res.os_threads !== null ? res.os_threads : '-');
  $('pid').textContent = ((s.proc && s.proc.pid) || '-') + ' / ' + (s.proc && s.proc.exit_code !== null && s.proc.exit_code !== undefined ? s.proc.exit_code : '-');

  // 同步输入框（仅当 control 改变）
  const ctlKey = JSON.stringify(ctl);
  if(ctlKey !== lastCtl){
    lastCtl = ctlKey;
    $('inThreads').value = ctl.threads; $('inMaxRss').value = ctl.max_rss_mb;
    $('inMinFree').value = ctl.min_free_mb; $('inAff').value = ctl.cpu_affinity_count;
    $('inEsOn').checked = !!ctl.early_stop_enabled;
    $('inEsPct').value = Math.round((ctl.early_pct||0)*100);
    $('inEsWin').value = ctl.early_win; $('inEsPat').value = ctl.early_patience;
  }
  if(s.config && s.config.steps !== lastSteps){
    lastSteps = s.config.steps;
    $('inSteps').value = s.config.steps;
  }

  // 按钮状态
  const alive = s.proc && s.proc.alive;
  $('btnStart').disabled = alive; $('btnResumeRun').disabled = alive;
  $('btnPause').disabled = !alive || phase === 'paused';
  $('btnResume').disabled = !alive || phase !== 'paused';
  $('btnEarlyResume').disabled = !alive || phase !== 'paused_earlystop';
  $('btnStop').disabled = !alive;

  // 日志
  const logs = (s.logs || []).join('\n');
  if(logs !== lastLogs){
    const el = $('log');
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    el.textContent = logs;
    if(nearBottom) el.scrollTop = el.scrollHeight;
    lastLogs = logs;
  }

  // 图表
  const m = s.metrics || [];
  if(m.length !== lastMetricsLen){
    lastMetricsLen = m.length;
    drawCharts(m);
  }
  renderCorpus(s.corpus);
}

let presetsReady = false;
let libSig = '';
const selLib = {};

function renderCorpus(cs){
  if(!cs) return;
  if(!presetsReady && cs.presets){
    presetsReady = true;
    $('presetList').innerHTML = cs.presets.map(p =>
      `<div class="presetLine"><label><input type="checkbox" data-pid="${p.id}"> <b>${p.name}</b></label>` +
      `<span class="dim">${p.note||''}</span>` +
      `<label>tokens <input type="number" data-tok="${p.id}" min="1000" step="10000" value="${p.default_tokens||200000}"></label></div>`).join('');
  }
  const nowSig = JSON.stringify(cs.library||[]);
  if(nowSig !== libSig){
    libSig = nowSig;
    const lib = cs.library || [];
    $('libList').innerHTML = lib.length ? lib.map(e =>
      `<div class="libRow"><label><input type="checkbox" data-lid="${e.id}"> <b>${e.name}</b></label>` +
      `<span class="badge2">${e.tokens} tokens</span><span class="badge2">${(e.bytes/1024).toFixed(0)} KB</span>` +
      `<button data-del="${e.id}" style="padding:1px 8px">删</button></div>`).join('')
      : '<div class="dim">（还没有已下载语料）</div>';
    document.querySelectorAll('#libList input[data-lid]').forEach(el => { el.checked = !!selLib[el.dataset.lid]; });
  }
  $('corpusBusy').textContent = cs.busy ? '⏳ ' + (cs.message||'') : '';
  $('corpusMsg').textContent = cs.message || '';
  const act = cs.active;
  $('activeCorpus').textContent = act ? ('当前训练语料: ' + act.name + ' · ' + act.tokens + ' tokens') : ('当前: ' + (cs.active_text||''));
}

function drawSeries(canvas, series, opt){
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 400, h = canvas.clientHeight || 210;
  if(canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)){
    canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  let pts = [];
  for(const s of series) for(const p of s.data) if(p[1] !== null && p[1] !== undefined && !isNaN(p[1])) pts.push(p);
  if(!pts.length){ ctx.fillStyle = '#57687d'; ctx.font = '12px sans-serif'; ctx.fillText('暂无数据', 14, 24); return; }
  let x0 = Math.min(...pts.map(p=>p[0])), x1 = Math.max(...pts.map(p=>p[0]));
  let y0 = Math.min(...pts.map(p=>p[1])), y1 = Math.max(...pts.map(p=>p[1]));
  if(x1 === x0) x1 = x0 + 1;
  if(y1 === y0){ y1 = y0 + 1; y0 = y0 - 1; }
  const padL = 48, padR = 12, padT = 12, padB = 24;
  const pw = w - padL - padR, ph = h - padT - padB;
  const X = x => padL + (x - x0) / (x1 - x0) * pw;
  const Y = y => padT + (1 - (y - y0) / (y1 - y0)) * ph;
  ctx.strokeStyle = '#233044'; ctx.fillStyle = '#7e91a8'; ctx.font = '11px Consolas,monospace'; ctx.lineWidth = 1;
  for(let i = 0; i <= 4; i++){
    const yy = padT + ph * i / 4, val = y1 - (y1 - y0) * i / 4;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
    ctx.fillText(opt.fmtY ? opt.fmtY(val) : val.toFixed(2), 4, yy + 4);
  }
  ctx.fillText(String(x0), padL, h - 6);
  const xl = String(Math.round(x1)); ctx.fillText(xl, padL + pw - ctx.measureText(xl).width, h - 6);
  for(const s of series){
    const d = s.data.filter(p => p[1] !== null && p[1] !== undefined && !isNaN(p[1]));
    if(!d.length) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.6; ctx.beginPath();
    d.forEach((p, i) => { const px = X(p[0]), py = Y(p[1]); if(i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
    ctx.stroke();
  }
  // legend
  let lx = padL + 6;
  for(const s of series){
    ctx.fillStyle = s.color; ctx.fillRect(lx, padT + 2, 10, 10);
    ctx.fillStyle = '#aebfd4'; ctx.fillText(s.label, lx + 14, padT + 11);
    lx += 20 + ctx.measureText(s.label).width + 10;
  }
}

function drawCharts(m){
  drawSeries($('chartCe'), [{data: m.map(r => [r[0], r[1]]), color: '#4aa8ff', label: 'CE'}],
    {fmtY: v => v.toFixed(2)});
  drawSeries($('chartMem'), [
    {data: m.map(r => [r[0], r[4]]), color: '#ff8a8a', label: 'RSS'},
    {data: m.map(r => [r[0], r[5]]), color: '#6fe39a', label: '可用内存'},
  ], {fmtY: v => Math.round(v) + '');
}

async function post(path, body){
  const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
  return await r.json();
}
function msg(t, color){ const el = $('ctlMsg'); el.textContent = t; el.style.color = color || 'var(--ok)'; }

async function poll(){
  try{
    const r = await fetch('/api/state', {cache: 'no-store'});
    const s = await r.json();
    render(s);
  }catch(e){ /* 面板稍后重试 */ }
  setTimeout(poll, 1000);
}

$('btnStart').onclick = async () => {
  if(!confirm('开始新训练会清空本 run 的 metrics 和状态文件（checkpoint 会被新存档覆盖）。继续？')) return;
  const r = await post('/api/start', {resume: false});
  msg(r.ok ? '已开始新训练' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};
$('btnResumeRun').onclick = async () => {
  const r = await post('/api/start', {resume: true});
  msg(r.ok ? '已从 checkpoint 续训' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};
$('btnPause').onclick = async () => {
  const r = await post('/api/pause', {});
  msg(r.ok ? '已发送暂停（当前 step 完成后存档并暂停）' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};
$('btnResume').onclick = async () => {
  const r = await post('/api/resume', {});
  msg(r.ok ? '已继续' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};
$('btnEarlyResume').onclick = async () => {
  const r = await post('/api/early_resume', {});
  msg(r.ok ? '已继续（早停基线重置）' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};
$('btnStop').onclick = async () => {
  if(!confirm('停止训练？训练进程会先存档再退出（最多等 15 秒）。')) return;
  const r = await post('/api/stop', {});
  msg(r.ok ? '已发送停止指令' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};
$('btnApply').onclick = async () => {
  const body = {
    threads: parseInt($('inThreads').value || '1'),
    max_rss_mb: parseInt($('inMaxRss').value || '0'),
    min_free_mb: parseInt($('inMinFree').value || '0'),
    cpu_affinity_count: parseInt($('inAff').value || '0'),
    early_stop: $('inEsOn').checked,
    early_pct: (parseFloat($('inEsPct').value || '15') / 100),
    early_win: parseInt($('inEsWin').value || '50'),
    early_patience: parseInt($('inEsPat').value || '3'),
    steps: parseInt($('inSteps').value || '600'),
  };
  const r = await post('/api/control', body);
  msg(r.ok ? '热设置已应用（线程/内存/早停即时生效；总步数在下次开始或续训时生效）' : '失败', r.ok ? '' : 'var(--bad)');
};

$('presetList').addEventListener('change', e => {
  const t = e.target;
  if(t.dataset.lid) selLib[t.dataset.lid] = t.checked;
});
$('libList').addEventListener('change', e => {
  const t = e.target;
  if(t.dataset.lid) selLib[t.dataset.lid] = t.checked;
});
$('libList').addEventListener('click', async e => {
  const t = e.target;
  if(t.dataset.del){
    if(!confirm('删除语料 ' + t.dataset.del + ' ?')) return;
    const r = await post('/api/corpus/delete', {id: t.dataset.del});
    if(r.ok) libSig = '';
  }
});
$('btnDl').onclick = async () => {
  const items = [];
  document.querySelectorAll('#presetList input[data-pid]').forEach(cb => {
    if(cb.checked){
      const id = cb.dataset.pid;
      const tokEl = document.querySelector('#presetList input[data-tok="' + id + '"]');
      items.push({id, tokens: tokEl ? parseInt(tokEl.value || '0') : 0});
    }
  });
  if(!items.length){ msg('请先勾选至少一个语料源', 'var(--warn)'); return; }
  const r = await post('/api/corpus/download', {items});
  msg(r.ok ? '开始下载语料…' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};
$('btnDlCustom').onclick = async () => {
  const url = $('inCustomUrl').value.trim();
  if(!url){ msg('请填写 URL', 'var(--warn)'); return; }
  const r = await post('/api/corpus/download', {items: [{id: '__custom__', url, tokens: parseInt($('inCustomTokens').value || '200000')}]});
  msg(r.ok ? '开始下载…' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};
$('btnBuild').onclick = async () => {
  const ids = [];
  document.querySelectorAll('#libList input[data-lid]').forEach(cb => { if(cb.checked) ids.push(cb.dataset.lid); });
  if(!ids.length){ msg('请先勾选已下载语料', 'var(--warn)'); return; }
  const r = await post('/api/corpus/build', {ids});
  msg(r.ok ? '开始构建训练语料…' : ('失败: ' + r.error), r.ok ? '' : 'var(--bad)');
};

poll();
window.addEventListener('resize', () => { if(lastData) drawCharts(lastData.metrics || []); });
</script></body></html>
"""


# --------------------------------------------------------------------------- #
# Flask 应用
# --------------------------------------------------------------------------- #
def create_app(mgr: Manager) -> Flask:
    app = Flask(__name__)

    @app.after_request
    def no_cache(resp: Response):
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/")
    def index():
        return INDEX_HTML

    @app.route("/api/state")
    def api_state():
        return jsonify(mgr.state())

    @app.route("/api/start", methods=["POST"])
    def api_start():
        body = request.get_json(silent=True) or {}
        return jsonify(mgr.start(resume=bool(body.get("resume", False))))

    @app.route("/api/pause", methods=["POST"])
    def api_pause():
        return jsonify(mgr.set_pause(True))

    @app.route("/api/resume", methods=["POST"])
    def api_resume():
        return jsonify(mgr.set_pause(False))

    @app.route("/api/early_resume", methods=["POST"])
    def api_early_resume():
        return jsonify(mgr.early_resume())

    @app.route("/api/stop", methods=["POST"])
    def api_stop():
        return jsonify(mgr.stop())

    @app.route("/api/control", methods=["POST"])
    def api_control():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(mgr.apply_control(body))
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)})

    @app.route("/api/corpus/download", methods=["POST"])
    def api_corpus_download():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(mgr.start_download(body.get("items") or []))
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)})

    @app.route("/api/corpus/build", methods=["POST"])
    def api_corpus_build():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(mgr.build_active(body.get("ids") or []))
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)})

    @app.route("/api/corpus/delete", methods=["POST"])
    def api_corpus_delete():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(mgr.delete_corpus(str(body.get("id") or "")))
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)})

    return app


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _already_running(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.6):
            return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    ap.add_argument("--autostart", action="store_true", help="静默开机自启动模式（不弹浏览器）")
    ap.add_argument("--install-autostart", action="store_true")
    ap.add_argument("--uninstall-autostart", action="store_true")
    ap.add_argument("--no-autostart-trainer", action="store_true", help="只开面板不自动启动训练")
    ap.add_argument("--port", type=int, default=0)
    a = ap.parse_args()

    cfg_path = Path(a.config).resolve()
    if a.install_autostart:
        install_autostart(ROOT, cfg_path)
        return
    if a.uninstall_autostart:
        uninstall_autostart()
        return

    cfg = load_config(cfg_path)
    port = a.port or int(cfg.get("port", 8765))

    # ---- pythonw 下 stdout/stderr 与线程异常写入日志文件，便于事后定位
    try:
        log_dir = _road(cfg.get("run_dir", "runs"), ROOT)
        log_dir.mkdir(parents=True, exist_ok=True)
        _errf = open(log_dir / "workbench_stderr.log", "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = _errf
        if sys.stderr is None:
            sys.stderr = _errf
        import traceback as _tb

        def _hook(t, v, tb):
            try:
                _tb.print_exception(t, v, tb, file=_errf)
                _errf.flush()
            except Exception:
                pass

        sys.excepthook = _hook

        def _thook(args):
            try:
                _tb.print_exception(args.exc_type, args.exc_value, args.exc_traceback, file=_errf)
                _errf.flush()
            except Exception:
                pass

        threading.excepthook = _thook
        print(f"[workbench] === start pid={os.getpid()} args={sys.argv[1:]} ===", file=_errf, flush=True)
    except Exception:
        pass

    if _already_running(port):
        url = f"http://127.0.0.1:{port}/"
        print(f"[workbench] 已有实例在运行: {url}")
        if a.open:
            webbrowser.open(url)
        return

    mgr = Manager(ROOT, cfg, cfg_path)
    app = create_app(mgr)

    if not a.no_autostart_trainer:
        try:
            mgr.autostart_logic()
        except Exception as e:
            print(f"[workbench] autostart error: {e}", file=sys.stderr)

    if a.open:
        url = f"http://127.0.0.1:{port}/"
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    app.run(host=cfg.get("host", "0.0.0.0"), port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
