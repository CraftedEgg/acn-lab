# -*- coding: utf-8 -*-
"""full + YaRN 基线服务（OpenAI 兼容）：官方 Qwen2.5-1.5B + rope_scaling yarn + 分块 prefill。

用来和 ACN reread 做同 prompt / 同解码参数 / 同 YaRN 因子的公平对照。
  - YaRN 走 transformers 原生 rope_scaling：{"type": "yarn", "factor": f,
    "original_max_position_embeddings": 32768}
  - 分块 prefill（chunk 默认 512 + KV cache），数值等价全注意力，只是不一次性铺注意力矩阵
"""
import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

IM_END, EOT = 151645, 151643
MODEL = None
TOK = None
ARGS = None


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
        t0 = time.time()
        text = TOK.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = TOK(text, add_special_tokens=False).input_ids
        ids_t = torch.tensor([ids], device="cuda")
        past = None
        logits = None
        with torch.no_grad():
            for st in range(0, len(ids), ARGS.chunk):
                part = ids_t[:, st:st + ARGS.chunk]
                out = MODEL(input_ids=part, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :].float()
            gen = []
            for step in range(max_new):
                tid = int(logits[0].argmax())
                if tid in (IM_END, EOT):
                    break
                gen.append(tid)
                if step == max_new - 1:
                    break
                out = MODEL(input_ids=torch.tensor([[tid]], device="cuda"),
                            past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :].float()
        ans = TOK.decode(gen)
        t1 = time.time() - t0
        self._send({"id": "cmpl-" + uuid.uuid4().hex[:16], "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ans},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len(ids), "completion_tokens": len(gen)}})
        print("[full-yarn] pt=%d gen=%d sec=%.1f ans=%r" % (len(ids), len(gen), t1, ans[:40]),
              flush=True)


def main():
    global MODEL, TOK, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--chunk", type=int, default=512)
    ARGS = ap.parse_args()

    cfg = AutoConfig.from_pretrained(ARGS.model)
    cfg.rope_scaling = {"type": "yarn", "factor": ARGS.yarn_factor,
                        "original_max_position_embeddings": 32768}
    cfg.max_position_embeddings = max(int(cfg.max_position_embeddings), int(32768 * ARGS.yarn_factor))
    TOK = AutoTokenizer.from_pretrained(ARGS.model)
    MODEL = AutoModelForCausalLM.from_pretrained(ARGS.model, config=cfg,
                                                 torch_dtype=torch.float16, device_map="cuda")
    MODEL.eval()
    print("[full-yarn] ready yarn=%s chunk=%s max_pos=%s" % (ARGS.yarn_factor, ARGS.chunk,
                                                             cfg.max_position_embeddings), flush=True)
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
