# -*- coding: utf-8 -*-
"""ACN v20：检索 + 按需重建的长上下文服务（混合记忆）。

架构（对每个 query 的每个 chunk）：
  - 窗口：最近 chunk 的精确因果注意力（逐 query）
  - sink：头部 sink 个 token 精确
  - 检索：每个 query 对全部旧块打分（q·块代表K），取 top-k 个块
  - 被选中的块：两种模式
      mode=svd   : 块内 SVD 重建（免训练，G_svd/rank 参数化，逐块自适应基）
      mode=card  : 块均值卡（v10b 老方案，对照）
  - 未选中的块：不参与注意力（这才是省的地方——每个 query 只服务 top-k 块）

用法（serve）：
  py acn_longctx_serve.py --svd 128:4 --retrieve-k 128 --retrieve-G 64 ...   (混合)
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

from acn_infer_v3 import Cards

IM_START, IM_END, EOT = 151644, 151645, 151643
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def lin(x, w, b=None):
    y = x @ w.T
    return y + b if b is not None else y


def svd_recon_block(kk, vv, rank):
    """kk,vv [nkv,L,hd] -> 逐头 SVD 截断重建。"""
    Uk, Sk, Vtk = torch.linalg.svd(kk, full_matrices=False)
    r = min(rank, Sk.shape[-1])
    kh = torch.einsum("hgr,hr,hrd->hgd", Uk[..., :r], Sk[..., :r], Vtk[..., :r, :])
    Uv, Sv, Vtv = torch.linalg.svd(vv, full_matrices=False)
    vh = torch.einsum("hgr,hr,hrd->hgd", Uv[..., :r], Sv[..., :r], Vtv[..., :r, :])
    return kh, vh


@torch.no_grad()
def prefill_retrieve_lm(ids, cards, kv, attn_f, cache_layers,
                        chunk=1024, sink=16, cardG=16, topk=128, score_topk=8,
                        svd=None):
    """检索式长上下文 prefill。

    - 每 chunk：本 chunk 精确因果 + sink 精确 + top-k 个被检索块（SVD 或均值卡重建）
    - 块代表 K = 块尾 token 的 K（与 query 的 RoPE 相位一致，v10b 的打分口径）
    """
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    scale = 1.0 / math.sqrt(cards.hd)
    rep = cards.nh // cards.nkv
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        kv[l] = (k.to(kv[0][0].dtype if isinstance(kv[0], tuple) else torch.float16),
                 v.to(torch.float16))
        k2, v2 = k, v
        if rep > 1:
            k2 = k.repeat_interleave(rep, 1)
            v2 = v.repeat_interleave(rep, 1)
        o = torch.empty((1, cards.nh, T, cards.hd), dtype=q.dtype, device=q.device)
        for start in range(0, T, chunk):
            end = min(start + chunk, T)
            L = end - start
            qs = q[:, :, start:end].float()
            kw = k2[:, :, start:end].float()
            vw = v2[:, :, start:end].float()
            sc = (qs @ kw.transpose(-1, -2)) * scale
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), diagonal=1)
            sc = sc.masked_fill(causal[None, None], float("-inf"))
            parts = [(sc, vw)]
            if start > 0:
                # sink
                ks = k2[:, :, :sink].float()
                vs = v2[:, :, :sink].float()
                scs = (qs @ ks.transpose(-1, -2)) * scale
                parts.append((scs, vs))
                # ---- 检索：块代表 K（块尾 token，RoPE 相位保留）
                nblocks = start // cardG
                if nblocks > 1 and topk > 0:
                    rep_k = k2[:, :, cardG - 1::cardG][:, :, :nblocks]      # [1,nh,nb,hd] 块尾K
                    scc = (qs @ rep_k.transpose(-1, -2)) * scale            # [1,nh,L,nb]
                    score = scc[0].mean(dim=1)                              # [nh,nb] 全 chunk 平均分
                    sel = torch.topk(score, min(topk, nblocks), dim=-1).indices  # [nh,k]
                    sel = torch.unique(sel)                                 # 各 head 并集
                    sel_l = sel.tolist()
                    sk_list, sv_list = [], []
                    for b in sel_l:
                        s0, s1 = b * cardG, min((b + 1) * cardG, start)
                        if s1 <= s0:
                            continue
                        kk = k2[:, :, s0:s1].float()[0]                     # [nkv,Lb,hd]
                        vv_ = v2[:, :, s0:s1].float()[0]
                        if svd is not None:
                            Gs, rank = svd
                            kk_r = torch.empty_like(kk)
                            vv_r = torch.empty_like(vv_)
                            for bs in range(0, kk.shape[1], Gs):
                                e2 = min(bs + Gs, kk.shape[1])
                                kh, vh = svd_recon_block(kk[:, bs:e2, :], vv_[:, bs:e2, :], rank)
                                kk_r[:, bs:e2, :] = kh
                                vv_r[:, bs:e2, :] = vh
                            sk_list.append(kk_r.unsqueeze(0))
                            sv_list.append(vv_r.unsqueeze(0))
                        else:
                            sk_list.append(kk.unsqueeze(0))
                            sv_list.append(vv_.unsqueeze(0))
                    if sk_list:
                        kt = torch.cat(sk_list, dim=2).to(q.dtype)
                        vt = torch.cat(sv_list, dim=2).to(q.dtype)
                        scc2 = (qs.to(kt.dtype) @ kt.transpose(-1, -2)) * scale
                        parts.append((scc2.float(), vt.float()))
            m = torch.stack([p[0].amax(-1) for p in parts], 0).amax(0)
            Z = 0.0
            acc = 0.0
            for sc_, vv_ in parts:
                e = torch.exp(sc_ - m[..., None])
                Z = Z + e.sum(-1)
                acc = acc + torch.matmul(e, vv_)
            o[:, :, start:end] = (acc / Z[..., None]).to(q.dtype)
        o = o.transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        mlp_out = torch.empty_like(X)
        for start in range(0, T, chunk):
            end = min(start + chunk, T)
            Xc = X[start:end]
            act = F.silu(Xc @ w["wg"].T) * (Xc @ w["wu"].T)
            mlp_out[start:end] = act @ w["wd"].T
        H = H + mlp_out.view(1, T, cards.D)
        if not cache_layers:
            cards.free_layer(l)
    h = cards.rms(H[:, -1:], cards.out_norm).reshape(1, cards.D)
    return h @ cards.head.T


def decode_step_stream(tid, pos_t, cards, kv, attn_f, cache_layers):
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
        k = torch.cat([pk, k.to(pk.dtype)], dim=2)
        v = torch.cat([pv, v.to(pv.dtype)], dim=2)
        kv[l] = (k, v)
        k2, v2 = k, v
        if cards.nh != cards.nkv:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1)
            v2 = v.repeat_interleave(rep, 1)
        s = (q.float() @ k2.float().transpose(-1, -2)) * scale
        o = (torch.softmax(s, dim=-1) @ v2.float()).to(q.dtype).transpose(1, 2).reshape(1, 1, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(1, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, 1, cards.D)
        if not cache_layers:
            cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(1, cards.D)
    return h @ cards.head.T


# ---------------------------------------------------------------- HTTP (同 acn_serve)

def build_chat_text(messages):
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


def sample_token(logits, temperature, top_p, top_k):
    logits = logits.float()
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / max(temperature, 1e-5)
    if top_k > 0:
        vv, idx = torch.topk(logits, min(top_k, logits.shape[-1]))
        filt = torch.full_like(logits, float("-inf"))
        filt[idx] = vv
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
    def __init__(self, cards, tok, max_context=32768, max_new=64, attn_f=1.0,
                 cache_layers=False, chunk=1024, sink=16, cardG=16, topk=128, svd=None):
        self.cards = cards
        self.tok = tok
        self.max_context = max_context
        self.max_new = max_new
        self.attn_f = attn_f
        self.cache_layers = cache_layers
        self.chunk, self.sink, self.cardG, self.topk, self.svd = chunk, sink, cardG, topk, svd
        self.lock = threading.Lock()

    def encode_prompt(self, messages):
        text = build_chat_text(messages)
        ids = self.tok.encode(text).ids
        limit = max(64, self.max_context - self.max_new)
        if len(ids) > limit:
            head = 64
            ids = ids[:head] + ids[-(limit - head):]
        return ids

    def generate(self, messages, max_tokens=None, temperature=0.7, top_p=0.9, top_k=40):
        ids = self.encode_prompt(messages)
        n_prompt = len(ids)
        max_new = self.max_new if max_tokens is None else max(1, int(max_tokens))
        max_new = min(max_new, max(1, self.max_context - n_prompt))
        with self.lock:
            kv = [None] * self.cards.L
            ids_t = torch.tensor(ids, dtype=torch.long)
            t0 = time.time()
            logits = prefill_retrieve_lm(ids_t, self.cards, kv, self.attn_f, self.cache_layers,
                                          chunk=self.chunk, sink=self.sink, cardG=self.cardG,
                                          topk=self.topk, svd=self.svd)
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
                logits = decode_step_stream(tid, pos - 1, self.cards, kv, self.attn_f, self.cache_layers)
            dt = time.time() - t0
            yield ("finish", {"finish_reason": finish, "prompt_tokens": n_prompt,
                              "completion_tokens": n_gen, "prefill_s": round(t_pre, 2),
                              "total_s": round(dt, 2), "topk": self.topk,
                              "svd": self.svd})


MODEL_NAME = "acn-1.5b"
ENGINE = None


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
            e = ENGINE
            self._send_json({"status": "ok",
                             "topk": e.topk if e else None, "svd": e.svd if e else None})
        elif self.path.startswith("/v1/models"):
            self._send_json({"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "acn"}]})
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
                            "model": MODEL_NAME, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
                for kind, payload in gen:
                    if kind == "text":
                        send_chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": MODEL_NAME, "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}]})
                    else:
                        finish_info = payload
                        send_chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": MODEL_NAME,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": payload["finish_reason"]}]})
                usage = {"prompt_tokens": finish_info["prompt_tokens"] if finish_info else 0,
                         "completion_tokens": finish_info["completion_tokens"] if finish_info else 0}
                send_chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                            "model": MODEL_NAME, "choices": [], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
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
                gen = ENGINE.generate(messages, max_tokens, temperature, top_p, top_k)
                for kind, payload in gen:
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
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model", default="acn-1.5b")
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--attn-f", type=float, default=1.0)
    ap.add_argument("--cache-layers", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--sink", type=int, default=16)
    ap.add_argument("--cardG", type=int, default=64, help="检索用的块大小")
    ap.add_argument("--topk", type=int, default=128, help="每 chunk 检索的块数")
    ap.add_argument("--svd", default="64:4", help="被检索块的重建方式：'G:rank'（空=块精确 K/V）")
    args = ap.parse_args()

    global MODEL_NAME, ENGINE
    MODEL_NAME = args.model
    torch.set_num_threads(args.threads)

    svd = None
    if args.svd:
        gs, rk = args.svd.split(":")
        svd = (int(gs), int(rk))

    print(f"[acn-v20] loading cards ...", flush=True)
    t0 = time.time()
    cards = Cards(args.cards, device=args.device, dtype=torch.float32)
    tok = Tokenizer.from_file(args.tokenizer)
    ENGINE = Engine(cards, tok, max_context=args.max_context, max_new=args.max_new,
                    attn_f=args.attn_f, cache_layers=args.cache_layers, chunk=args.chunk,
                    sink=args.sink, cardG=args.cardG, topk=args.topk, svd=svd)
    print(f"[acn-v20] ready {time.time()-t0:.1f}s | http://{args.host}:{args.port}/v1 | "
          f"max_context={args.max_context} chunk={args.chunk} cardG={args.cardG} topk={args.topk} svd={svd}", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
