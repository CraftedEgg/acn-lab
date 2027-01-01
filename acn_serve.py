# -*- coding: utf-8 -*-
"""ACN Chat Server：把 int8 卡片模型接成 OpenAI 兼容的 /v1/chat/completions（本机回环）。

- 模型：cards15b_int8_official（Qwen2.5-1.5B-Instruct 的 int8 卡片）+ Qwen2.5 tokenizer
- 低内存模式：每层权重用后即释放（cards.free_layer），只保留 embed/head + KV cache；
  如需更快可加 --cache-layers（需要 ~6GB 空闲内存）。
- KV cache：prefill 一次，之后每 token 只算 1 个位置（参考 acn_infer_v3.py 的语义）。
- 接口：
    GET  /health
    GET  /v1/models
    POST /v1/chat/completions   （支持 stream=true SSE 与 stream=false；含 usage）
- 模型名：acn-1.5b（与 acn-chat/config.json 的 profile 对齐，端口 8090）
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v3 import Cards, mask_attn_top_frac_last, mask_attn_top_frac_seq

IM_START, IM_END, EOT = 151644, 151645, 151643
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


# ------------------------------------------------------------------ model ops
@torch.no_grad()
def prefill_lm(ids: torch.Tensor, cards: Cards, kv, attn_f: float, cache_layers: bool, recon=None):
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=H.device), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if l == 0 and recon is not None:
            # 重建记忆：用重建 token 重算的 layer-0 K/V 替换真实 K/V
            k_hat, v_hat = recon.reconstruct_kv(ids)
            k = k_hat.unsqueeze(0)
            v = v_hat.unsqueeze(0)
        kv[l] = (k, v)
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1)
            v2 = v.repeat_interleave(rep, 1)
        s = (q @ k2.transpose(-1, -2)) * scale
        s = s.masked_fill(causal[None, None], float("-inf"))
        s = mask_attn_top_frac_seq(s, attn_f)
        o = (torch.softmax(s, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        if not cache_layers:
            cards.free_layer(l)
    h = cards.rms(H[:, -1:], cards.out_norm).reshape(1, cards.D)
    return h @ cards.head.T


@torch.no_grad()
def decode_step_lm(tid: int, pos_t: int, cards: Cards, kv, attn_f: float, cache_layers: bool):
    H = cards.embed[tid].view(1, 1, cards.D)
    pos = torch.tensor([pos_t], device=H.device)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, 1, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, 1, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, 1, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        pk, pv = kv[l]
        k = torch.cat([pk, k], dim=2)
        v = torch.cat([pv, v], dim=2)
        kv[l] = (k, v)
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1)
            v2 = v.repeat_interleave(rep, 1)
        s = (q @ k2.transpose(-1, -2)) * scale
        s = mask_attn_top_frac_last(s, attn_f)
        o = (torch.softmax(s, dim=-1) @ v2).transpose(1, 2).reshape(1, 1, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(1, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, 1, cards.D)
        if not cache_layers:
            cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(1, cards.D)
    return h @ cards.head.T


# ------------------------------------------------------------------ helpers
def build_chat_text(messages: list[dict]) -> str:
    """ChatML 模板（Qwen2.5 同款）；无 system 时补默认 system。"""
    msgs = [dict(m) for m in messages]
    if not msgs or msgs[0].get("role") != "system":
        msgs = [{"role": "system", "content": DEFAULT_SYSTEM}] + msgs
    parts = []
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def sample_token(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> int:
    logits = logits.float()
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / max(temperature, 1e-5)
    if top_k > 0:
        v, idx = torch.topk(logits, min(top_k, logits.shape[-1]))
        filt = torch.full_like(logits, float("-inf"))
        filt[idx] = v
        logits = filt
    probs = torch.softmax(logits, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        mask = cum - sp > top_p
        sp = sp.masked_fill(mask, 0.0)
        probs = torch.zeros_like(probs)
        probs[si] = sp
        probs = probs / probs.sum().clamp_min(1e-12)
    return int(torch.multinomial(probs, 1))


class Engine:
    def __init__(self, cards, tok, max_context=2048, max_new=512, attn_f=1.0, cache_layers=False, recon=None):
        self.cards = cards
        self.tok = tok
        self.max_context = max_context
        self.max_new = max_new
        self.attn_f = attn_f
        self.cache_layers = cache_layers
        self.recon = recon
        self.lock = threading.Lock()

    def encode_prompt(self, messages):
        text = build_chat_text(messages)
        ids = self.tok.encode(text).ids
        limit = max(64, self.max_context - self.max_new)
        if len(ids) > limit:
            # 保留开头（system）和最近部分
            head = 64
            ids = ids[:head] + ids[-(limit - head):]
        return ids

    def generate(self, messages, max_tokens=None, temperature=0.7, top_p=0.9, top_k=40):
        """yield (kind, payload) ; kind in {'text','finish'}"""
        ids = self.encode_prompt(messages)
        n_prompt = len(ids)
        max_new = self.max_new if max_tokens is None else max(1, int(max_tokens))
        max_new = min(max_new, max(1, self.max_context - n_prompt))
        with self.lock:
            kv = [None] * self.cards.L
            ids_t = torch.tensor(ids, dtype=torch.long)
            t0 = time.time()
            logits = prefill_lm(ids_t, self.cards, kv, self.attn_f, self.cache_layers, self.recon)
            t_pre = time.time() - t0
            n_gen = 0
            finish = "length"
            pos = n_prompt
            for step in range(max_new):
                tid = sample_token(logits[0], temperature, top_p, top_k)
                if tid in (IM_END, EOT):
                    finish = "stop"
                    break
                text = self.tok.decode([tid])
                n_gen += 1
                yield ("text", text)
                pos += 1
                if step == max_new - 1:
                    break
                logits = decode_step_lm(tid, pos - 1, self.cards, kv, self.attn_f, self.cache_layers)
            dt = time.time() - t0
            fin = {"finish_reason": finish, "prompt_tokens": n_prompt,
                   "completion_tokens": n_gen, "prefill_s": round(t_pre, 2),
                   "total_s": round(dt, 2)}
            if self.recon is not None:
                fb, tot = self.recon.last_fallback
                fin["recon"] = {"max_entropy": self.recon.max_entropy,
                                "fallback_blocks": fb, "total_blocks": tot}
            yield ("finish", fin)


# ------------------------------------------------------------------ HTTP
ENGINE: Engine | None = None
MODEL_NAME = "acn-1.5b"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("[http]", fmt % args, flush=True)

    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            info = {"status": "ok"}
            if ENGINE is not None and getattr(ENGINE, "recon", None) is not None:
                fb, tot = ENGINE.recon.last_fallback
                info["recon"] = {"max_entropy": ENGINE.recon.max_entropy,
                                 "fallback_blocks": fb, "total_blocks": tot}
            self._send_json(info)
        elif self.path.startswith("/v1/models"):
            self._send_json({"object": "list", "data": [
                {"id": MODEL_NAME, "object": "model", "owned_by": "acn"}
            ]})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            self._send_json({"error": "not found"}, 404)
            return
        try:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"bad request: {exc}"}, 400)
            return
        messages = body.get("messages") or []
        stream = bool(body.get("stream", False))
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
        temperature = float(body.get("temperature", 0.7))
        top_p = float(body.get("top_p", 0.9))
        top_k = int(body.get("top_k", 40))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def send_chunk(obj):
                data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")
                self.wfile.write(data)
                self.wfile.flush()

            gen = ENGINE.generate(messages, max_tokens, temperature, top_p, top_k)
            finish_info = None
            try:
                send_chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                            "model": MODEL_NAME, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                                              "finish_reason": None}]})
                for kind, payload in gen:
                    if kind == "text":
                        send_chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": MODEL_NAME, "choices": [{"index": 0, "delta": {"content": payload},
                                                                      "finish_reason": None}]})
                    else:
                        finish_info = payload
                        send_chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": MODEL_NAME,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": payload["finish_reason"]}]})
                usage = {"prompt_tokens": finish_info["prompt_tokens"] if finish_info else 0,
                         "completion_tokens": finish_info["completion_tokens"] if finish_info else 0,
                         "total_tokens": (finish_info["prompt_tokens"] + finish_info["completion_tokens"]) if finish_info else 0}
                send_chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                            "model": MODEL_NAME, "choices": [], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # 客户端主动断开（例如点了停止）：关闭生成器以尽快释放锁
                pass
            except Exception as exc:
                try:
                    send_chunk({"error": {"message": str(exc), "type": "server_error"}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                try:
                    gen.close()
                except Exception:
                    pass
        else:
            parts = []
            finish_info = None
            try:
                for kind, payload in ENGINE.generate(messages, max_tokens, temperature, top_p, top_k):
                    if kind == "text":
                        parts.append(payload)
                    else:
                        finish_info = payload
            except Exception as exc:
                self._send_json({"error": {"message": str(exc), "type": "server_error"}}, 500)
                return
            content = "".join(parts)
            usage = {"prompt_tokens": finish_info["prompt_tokens"] if finish_info else 0,
                     "completion_tokens": finish_info["completion_tokens"] if finish_info else 0,
                     "total_tokens": (finish_info["prompt_tokens"] + finish_info["completion_tokens"]) if finish_info else 0}
            self._send_json({
                "id": cid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": finish_info["finish_reason"] if finish_info else "stop"}],
                "usage": usage,
            })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model", default="acn-1.5b")
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--attn-f", type=float, default=1.0)
    ap.add_argument("--cache-layers", action="store_true")
    ap.add_argument("--cache-int8", action="store_true", help="把所有层 int8 原始数组放内存（约 1.25GB），省磁盘读取")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--recon-ckpt", default="", help="v3 recon checkpoint：启用重建记忆（layer-0 用重建 K/V）")
    ap.add_argument("--recon-small-model",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\runs\ms_cache\Qwen\Qwen2___5-0___5B")
    ap.add_argument("--recon-corpus", default="data/corpus_wiki200k.txt")
    ap.add_argument("--recon-max-entropy", type=float, default=1.5,
                    help="重建阀门：块平均香农熵(nats)高于此值的块回退为真实 K/V；0=关闭（默认1.5=保守）")
    ap.add_argument("--recon-max-repeat", type=float, default=0.0,
                    help="重建阀门：块内重复 bigram 比例高于此值回退；0=关闭")
    ap.add_argument("--recon-max-run", type=int, default=0,
                    help="重建阀门：块内最长连续相同 token run 高于此值回退；0=关闭")
    args = ap.parse_args()
    global MODEL_NAME, ENGINE
    MODEL_NAME = args.model
    torch.set_num_threads(args.threads)
    print(f"[acn-serve] loading cards from {args.cards} ...", flush=True)
    t0 = time.time()
    cards = Cards(args.cards, device="cpu")
    if args.cache_int8:
        print("[acn-serve] preloading int8 layers into RAM ...", flush=True)
        cards.preload_int8()
    tok = Tokenizer.from_file(args.tokenizer)
    recon = None
    if args.recon_ckpt:
        from acn_recon import ReconEngine
        print("[acn-serve] loading recon engine ...", flush=True)
        t0 = time.time()
        recon = ReconEngine(cards, tok, args.recon_ckpt, args.recon_small_model, args.recon_corpus,
                            max_entropy=(args.recon_max_entropy if args.recon_max_entropy > 0 else None),
                            max_repeat=(args.recon_max_repeat if args.recon_max_repeat > 0 else None),
                            max_run=(args.recon_max_run if args.recon_max_run > 0 else None))
        print(f"[acn-serve] recon ready in {time.time()-t0:.1f}s", flush=True)
    ENGINE = Engine(cards, tok, max_context=args.max_context, max_new=args.max_new,
                    attn_f=args.attn_f, cache_layers=args.cache_layers, recon=recon)
    print(f"[acn-serve] ready in {time.time()-t0:.1f}s | model={MODEL_NAME} | "
          f"http://{args.host}:{args.port}/v1 | max_context={args.max_context} | cache_layers={args.cache_layers}", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print("[acn-serve] listening", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
