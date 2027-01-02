# -*- coding: utf-8 -*-
"""full + YaRN 基线服务（OpenAI 兼容）：官方 Qwen2.5-1.5B + rope_scaling yarn + 分块 prefill。

用来和 ACN reread 做同 prompt / 同解码参数 / 同 YaRN 因子的公平对照。
  - YaRN 走 transformers 原生 rope_scaling：{"type": "yarn", "factor": f,
    "original_max_position_embeddings": 32768}
  - 分块 prefill（chunk 默认 512 + KV cache），数值等价全注意力，只是不一次性铺注意力矩阵
"""
import argparse
import inspect
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

IM_END, EOT = 151645, 151643
MODEL = None
TOK = None
ARGS = None
CACHE_ARG = "past_key_values"


def _fwd(ids, cache):
    kw = {"input_ids": ids, "use_cache": True}
    if cache is not None:
        kw[CACHE_ARG] = cache
    out = MODEL(**kw)
    new_cache = getattr(out, "cache", None)
    if new_cache is None:
        new_cache = getattr(out, "past_key_values", None)
    return out.logits[:, -1, :].float(), new_cache


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send({"status": "ok", "yarn": ARGS.yarn_factor, "chunk": ARGS.chunk})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            self._send({"error": "not found"}, 404)
            return
        try:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception as exc:
            self._send({"error": "bad request: %s" % exc}, 400)
            return
        messages = body.get("messages") or []
        max_new = int(body.get("max_tokens") or 48)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        text = TOK.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = TOK(text, add_special_tokens=False).input_ids
        ids_t = torch.tensor([ids], device="cuda")
        past = None
        logits = None
        with torch.no_grad():
            for st in range(0, len(ids), ARGS.chunk):
                part = ids_t[:, st:st + ARGS.chunk]
                logits, past = _fwd(part, past)
            t_pre = time.time() - t0
            gen = []
            for step in range(max_new):
                tid = int(logits[0].argmax())
                if tid in (IM_END, EOT):
                    break
                gen.append(tid)
                if step == max_new - 1:
                    break
                logits, past = _fwd(torch.tensor([[tid]], device="cuda"), past)
        ans = TOK.decode(gen)
        t1 = time.time() - t0
        _peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        self._send({"id": "cmpl-" + uuid.uuid4().hex[:16], "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ans},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len(ids), "completion_tokens": len(gen)}})
        print("[full-yarn] pt=%d gen=%d sec=%.1f ans=%r" % (len(ids), len(gen), t1, ans[:40]),
              flush=True)
        print("[metrics] method=full_yarn pt=%d gen=%d prefill_s=%.1f decode_s=%.1f vram_peak_gib=%.2f"
              % (len(ids), len(gen), t_pre, t1 - t_pre, _peak), flush=True)


def main():
    global MODEL, TOK, ARGS, CACHE_ARG
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--chunk", type=int, default=512)
    ARGS = ap.parse_args()

    print("[full-yarn] transformers %s" % transformers.__version__, flush=True)
    cfg = AutoConfig.from_pretrained(ARGS.model)
    f = float(ARGS.yarn_factor)
    orig = 32768
    base_theta = getattr(cfg, "rope_theta", None)
    if base_theta is None:
        rp = getattr(cfg, "rope_parameters", None) or {}
        base_theta = rp.get("rope_theta", 1000000.0)
    # transformers >= 4.5x 用 rope_parameters（rope_type=...）；旧版用 rope_scaling（type=...）
    if hasattr(cfg, "rope_parameters"):
        cfg.rope_parameters = {"rope_type": "yarn", "factor": f,
                               "original_max_position_embeddings": orig,
                               "rope_theta": float(base_theta)}
    else:
        cfg.rope_scaling = {"type": "yarn", "factor": f,
                            "original_max_position_embeddings": orig}
    cfg.max_position_embeddings = max(int(cfg.max_position_embeddings), int(orig * f))
    TOK = AutoTokenizer.from_pretrained(ARGS.model)
    major = int(str(transformers.__version__).split(".")[0])
    dt_kw = {"dtype": torch.float16} if major >= 5 else {"torch_dtype": torch.float16}
    MODEL = AutoModelForCausalLM.from_pretrained(ARGS.model, config=cfg,
                                                 device_map="cuda", **dt_kw)
    MODEL.eval()
    try:
        CACHE_ARG = "cache" if "cache" in inspect.signature(MODEL.forward).parameters \
            else "past_key_values"
    except Exception:
        CACHE_ARG = "past_key_values"
    print("[full-yarn] ready yarn=%s chunk=%s max_pos=%s cache_arg=%s cfg_rope=%s"
          % (ARGS.yarn_factor, ARGS.chunk, cfg.max_position_embeddings, CACHE_ARG,
             getattr(cfg, "rope_parameters", getattr(cfg, "rope_scaling", None))), flush=True)
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
