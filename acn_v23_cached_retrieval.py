# -*- coding: utf-8 -*-
"""ACN v23：缓存式「检索 + 按需重建」长上下文引擎。

修复 v20/v21 的瓶颈：
  - SVD 卡在每层 prefill 前**一次性批量**算好（每块存 A(G×r) + B(r×hd) 低秩因子），
    检索命中时只做 A@B 展开，不再逐 chunk 重复算 SVD。
  - 解码侧固定保留 sink + 最近 recent 精确窗口 + 上次检索到的块，内存与 T 无关（消 64k OOM）。

评估：--ppl-only 直接算长上下文 PPL；正常启动则提供 OpenAI 兼容服务（needle 测试）。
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

IM_END, EOT = 151645, 151643
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def lin(x, w, b=None):
    y = x @ w.T
    return y + b if b is not None else y


def build_svd_cache(k, v, nkv, nh, G, rank, hd, exact=False):
    """k,v [1,nkv,T,hd] (RoPE后) -> 全块低秩缓存。

    cache = {'K_tail':[1,nh,nb,hd], 'Ak':[nkv,nb,G,r], 'Bk':[nkv,nb,r,hd],
             'Av':..., 'Bv':...}；exact=True 时直接存原块。
    """
    T = k.shape[2]
    nb = T // G
    kk = k[0, :, :nb * G, :].reshape(nkv, nb, G, hd)      # [nkv,nb,G,hd]
    vv = v[0, :, :nb * G, :].reshape(nkv, nb, G, hd)
    rep = nh // nkv
    K_tail = kk[:, :, -1, :].repeat_interleave(rep, 0).unsqueeze(0)  # [1,nh,nb,hd]
    if exact:
        return {"exact": True, "K_tail": K_tail, "K": kk, "V": vv}
    Mk = kk.reshape(nkv * nb, G, hd)
    Mv = vv.reshape(nkv * nb, G, hd)
    Uk, Sk, Vtk = torch.linalg.svd(Mk.float(), full_matrices=False)
    Uv, Sv, Vtv = torch.linalg.svd(Mv.float(), full_matrices=False)
    r = min(rank, Sk.shape[-1])
    Ak = (Uk[..., :r] * Sk[..., :r].unsqueeze(-2)).to(k.dtype).reshape(nkv, nb, G, r)
    Bk = Vtk[..., :r, :].to(k.dtype).reshape(nkv, nb, r, hd)
    Av = (Uv[..., :r] * Sv[..., :r].unsqueeze(-2)).to(v.dtype).reshape(nkv, nb, G, r)
    Bv = Vtv[..., :r, :].to(v.dtype).reshape(nkv, nb, r, hd)
    return {"exact": False, "K_tail": K_tail, "Ak": Ak, "Bk": Bk, "Av": Av, "Bv": Bv,
            "compression": (G * hd) / (r * (G + hd))}


def expand_blocks(cache, sel, nh):
    """sel: list[int] 块号 -> K,V [1,nh,sumlen,hd]"""
    if not sel:
        return None, None
    rep = nh // cache["K_tail"].shape[1]
    if cache["exact"]:
        K = torch.cat([cache["K"][:, b, :, :] for b in sel], dim=1)   # [nkv,L,hd]
        V = torch.cat([cache["V"][:, b, :, :] for b in sel], dim=1)
    else:
        # 先逐块展开 A@B，再拼接（避免 r 与各块数混淆）
        k_parts = [torch.einsum("hgr,hrd->hgd", cache["Ak"][:, b], cache["Bk"][:, b]) for b in sel]
        v_parts = [torch.einsum("hgr,hrd->hgd", cache["Av"][:, b], cache["Bv"][:, b]) for b in sel]
        K = torch.cat(k_parts, dim=1)
        V = torch.cat(v_parts, dim=1)
    return K.repeat_interleave(rep, 0).unsqueeze(0), V.repeat_interleave(rep, 0).unsqueeze(0)


@torch.no_grad()
def prefill_v23(ids, cards, chunk=1024, sink=16, cardG=64, topk=128,
                rank=4, exact=False, keep_layers=False, ppl_last=0):
    """返回 (last_logits, decode_state)；ppl_last>0 时返回最后 ppl_last 个位置的 logits。"""
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    scale = 1.0 / math.sqrt(cards.hd)
    rep = cards.nh // cards.nkv
    decode_state = [None] * cards.L
    logits_out = None
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        # 一次性建全块缓存（批量 SVD）
        cache = build_svd_cache(k, v, cards.nkv, cards.nh, cardG, rank, cards.hd, exact=exact)
        k2 = k.repeat_interleave(rep, 1)
        v2 = v.repeat_interleave(rep, 1)
        o = torch.empty((1, cards.nh, T, cards.hd), dtype=q.dtype, device=q.device)
        last_sel = []
        for start in range(0, T, chunk):
            end = min(start + chunk, T)
            L = end - start
            qs = q[:, :, start:end]
            kw = k2[:, :, start:end]
            vw = v2[:, :, start:end]
            sc = (qs @ kw.transpose(-1, -2)) * scale
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), diagonal=1)
            sc = sc.masked_fill(causal[None, None], float("-inf"))
            parts = [(sc, vw)]
            if start > 0:
                ks = k2[:, :, :sink]
                vs = v2[:, :, :sink]
                parts.append(((qs @ ks.transpose(-1, -2)) * scale, vs))
                nb = start // cardG
                if nb > 1 and topk > 0:
                    rep_k = cache["K_tail"][:, :, :nb]
                    # 先跨 head 平均成 [nb]，再取全局 top-k：避免 12 个 head 并集膨胀到 12*topk 块
                    score = ((qs.float() @ rep_k.float().transpose(-1, -2)) * scale).mean(dim=(1, 2))[0]  # [nb]
                    ksel = min(topk, nb)
                    sel = torch.topk(score, ksel, dim=-1).indices.tolist()
                    sel = [int(x) for x in sel if 0 <= x < nb]
                    Ksel, Vsel = expand_blocks(cache, sel, cards.nh)
                    if Ksel is not None:
                        Ksel = Ksel.repeat_interleave(rep, 1)   # [1,nh,sel_len,hd]
                        Vsel = Vsel.repeat_interleave(rep, 1)
                        scc = (qs @ Ksel.transpose(-1, -2)) * scale
                        parts.append((scc, Vsel))
                    last_sel = sel
                else:
                    last_sel = []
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
        # 解码状态：sink 精确 + 最近 chunk 精确 + 上次选中的重建块（有界内存）
        recent = min(chunk, T)
        Ksel, Vsel = expand_blocks(cache, last_sel, cards.nh)
        if Ksel is not None:
            Ksel = Ksel.repeat_interleave(rep, 1)
            Vsel = Vsel.repeat_interleave(rep, 1)
        decode_state[l] = {
            "sink": (k2[:, :, :sink].clone(), v2[:, :, :sink].clone()),
            "recent": (k2[:, :, T - recent:T].clone(), v2[:, :, T - recent:T].clone()),
            "selected": (Ksel, Vsel),
        }
        if not keep_layers:
            cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    logits = h @ cards.head.T
    if ppl_last > 0:
        logits_out = logits[-ppl_last:]
    else:
        logits_out = logits[-1:]
    return logits_out, decode_state


@torch.no_grad()
def decode_step_v23(tid, pos_t, cards, decode_state, recent_max=1024):
    H = cards.embed[tid].view(1, 1, cards.D)
    pos = torch.tensor([pos_t], device=H.device)
    scale = 1.0 / math.sqrt(cards.hd)
    rep = cards.nh // cards.nkv
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, 1, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, 1, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, 1, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        st = decode_state[l]
        rk, rv = st["recent"]
        rk = torch.cat([rk, k.repeat_interleave(rep, 1)], dim=2)
        rv = torch.cat([rv, v.repeat_interleave(rep, 1)], dim=2)
        if rk.shape[2] > recent_max:
            rk, rv = rk[:, :, -recent_max:], rv[:, :, -recent_max:]
        st["recent"] = (rk, rv)
        parts = [(rk, rv)]
        ks, vs = st["sink"]
        parts.append((ks, vs))
        Ksel, Vsel = st["selected"]
        if Ksel is not None:
            parts.append((Ksel, Vsel))
        allK = torch.cat([p[0] for p in parts], dim=2)
        allV = torch.cat([p[1] for p in parts], dim=2)
        sc = (q @ allK.transpose(-1, -2)) * scale
        o = (torch.softmax(sc, dim=-1) @ allV).transpose(1, 2).reshape(1, 1, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(1, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, 1, cards.D)
        if not getattr(cards, "_cache", None):
            cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(1, cards.D)
    return h @ cards.head.T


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


class Engine:
    def __init__(self, cards, tok, cfg, max_context=32768, max_new=64):
        self.cards, self.tok, self.cfg = cards, tok, cfg
        self.max_context, self.max_new = max_context, max_new
        self.lock = threading.Lock()

    def generate(self, messages, max_tokens=None, temperature=0.7, top_p=0.9, top_k=40):
        ids = self.tok.encode(build_chat_text(messages)).ids
        limit = max(64, self.max_context - self.max_new)
        if len(ids) > limit:
            ids = ids[:64] + ids[-(limit - 64):]
        n_prompt = len(ids)
        max_new = self.max_new if max_tokens is None else max(1, int(max_tokens))
        max_new = min(max_new, max(1, self.max_context - n_prompt))
        with self.lock:
            t0 = time.time()
            ids_t = torch.tensor(ids, dtype=torch.long)
            logits, state = prefill_v23(ids_t, self.cards, **self.cfg)
            t_pre = time.time() - t0
            n_gen, finish, pos = 0, "length", n_prompt
            for step in range(max_new):
                tid = sample_token(logits[0], temperature, top_p, top_k)
                if tid in (IM_END, EOT):
                    finish = "stop"
                    break
                n_gen += 1
                yield ("text", self.tok.decode([tid]))
                pos += 1
                if step == max_new - 1:
                    break
                logits = decode_step_v23(tid, pos - 1, self.cards, state)
            yield ("finish", {"finish_reason": finish, "prompt_tokens": n_prompt,
                              "completion_tokens": n_gen, "prefill_s": round(t_pre, 2),
                              "total_s": round(time.time() - t0, 2), "cfg": self.cfg})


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
            self._send_json({"status": "ok", "cfg": ENGINE.cfg if ENGINE else None})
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
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
        temperature = float(body.get("temperature", 0.7))
        top_p = float(body.get("top_p", 0.9))
        top_k = int(body.get("top_k", 40))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        parts = []
        info = None
        try:
            for kind, payload in ENGINE.generate(messages, max_tokens, temperature, top_p, top_k):
                if kind == "text":
                    parts.append(payload)
                else:
                    info = payload
        except Exception as exc:
            self._send_json({"error": {"message": str(exc), "type": "server_error"}}, 500)
            return
        content = "".join(parts)
        usage = {"prompt_tokens": info["prompt_tokens"] if info else 0,
                 "completion_tokens": info["completion_tokens"] if info else 0}
        self._send_json({"id": cid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                      "finish_reason": info["finish_reason"] if info else "stop"}],
                         "usage": usage})


def ppl_eval(cards, ids, cfg, scored=512, device="cuda"):
    t0 = time.time()
    tids = torch.tensor(ids, dtype=torch.long, device=device)
    logits, _ = prefill_v23(tids, cards, ppl_last=scored + 1, **cfg)
    # logits: [scored+1, V]，前 scored 个预测后 scored 个 token
    nll = F.cross_entropy(logits[:-1].float(), tids[-scored:]).item()
    acc = (logits[:-1].argmax(-1) == tids[-scored:]).float().mean().item()
    return {"ppl": math.exp(nll), "nll": nll, "acc": acc, "sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model", default="acn-1.5b")
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--sink", type=int, default=16)
    ap.add_argument("--cardG", type=int, default=64)
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--exact", action="store_true", help="禁用 SVD，存精确块")
    ap.add_argument("--ppl-only", action="store_true")
    ap.add_argument("--text", default="")
    ap.add_argument("--T", type=int, default=32768)
    ap.add_argument("--scored", type=int, default=512)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    global MODEL_NAME, ENGINE
    MODEL_NAME = args.model
    torch.set_num_threads(args.threads)
    cfg = dict(chunk=args.chunk, sink=args.sink, cardG=args.cardG, topk=args.topk,
               rank=args.rank, exact=args.exact)
    print(f"[acn-v23] loading cards ...", flush=True)
    t0 = time.time()
    cards = Cards(args.cards, device=args.device, dtype=torch.float32)
    tok = Tokenizer.from_file(args.tokenizer)
    print(f"[acn-v23] ready {time.time()-t0:.1f}s cfg={cfg}", flush=True)

    if args.ppl_only:
        ids = tok.encode(open(args.text, encoding="utf-8").read(), add_special_tokens=False).ids[:args.T]
        r = ppl_eval(cards, ids, cfg, scored=args.scored, device=args.device)
        print("[ppl]", json.dumps(r), flush=True)
        if args.out:
            open(args.out, "w", encoding="utf-8").write(json.dumps(r, ensure_ascii=False, indent=2))
        return

    ENGINE = Engine(cards, tok, cfg, max_context=args.max_context, max_new=args.max_new)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[acn-v23] listening http://{args.host}:{args.port}/v1", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
