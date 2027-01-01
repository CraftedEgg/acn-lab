# -*- coding: utf-8 -*-
"""ACN 长上下文服务：流式记忆注意力 prefill（chunk 内因果 + sink + 块卡）+ OpenAI 兼容接口。

复用 acn_serve 的 Handler / Engine；把 prefill_lm / decode_step_lm 换成流式记忆版：
  - prefill：每 chunk（默认 1024）只看本 chunk 因果 + 前 sink 个精确 token + 更早的块卡（G=16）
  - decode：新 token 看全 KV（fp16 存，用时转 fp32）
  - 可选 recon（layer-0 K/V 用重建版）
"""
from __future__ import annotations

import argparse
import math
import time
from http.server import ThreadingHTTPServer

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import acn_serve
from acn_infer_v3 import Cards

IM_END, EOT = 151645, 151643


def prefill_stream_lm(ids, cards, kv, attn_f, cache_layers, recon=None,
                      chunk=1024, sink=16, G=16, kv_dtype=torch.float16,
                      svd=None):
    """流式记忆 prefill。

    svd=None           : 旧历史用块卡（G token 一张卡，K=块尾K、V=块内均值）
    svd=(G_svd, rank)  : 旧历史用逐块 SVD 压缩（每块存自己的基，运行时重建），近似无损、压缩比 G_svd*hd/(rank*(G_svd+hd))
    """
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if l == 0 and recon is not None:
            k_hat, v_hat = recon.reconstruct_kv(ids)
            k = k_hat.unsqueeze(0)
            v = v_hat.unsqueeze(0)
        kv[l] = (k.to(kv_dtype), v.to(kv_dtype))
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1)
            v2 = v.repeat_interleave(rep, 1)
        o = torch.empty((1, cards.nh, T, cards.hd), dtype=q.dtype, device=q.device)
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
                scs = (qs @ ks.transpose(-1, -2)) * scale
                parts.append((scs, vs))
                if svd is None:
                    ncards = start // G
                    if ncards > 1:
                        kt = k2[:, :, G - 1::G][:, :, 1:ncards]
                        vv = v2[:, :, G:ncards * G].reshape(1, cards.nh, ncards - 1, G, cards.hd).mean(3)
                        scc = (qs @ kt.transpose(-1, -2)) * scale
                        parts.append((scc, vv))
                else:
                    # 逐块 SVD：旧历史按 G_svd 分块，每块用“自己块的 SVD 基”重建（当前 chunk 之前的块）
                    Gs, rank = svd
                    nb = start // Gs
                    if nb > 0:
                        segs_k = []
                        segs_v = []
                        for b in range(nb):
                            s0, s1 = b * Gs, min((b + 1) * Gs, start)
                            kk = k2[:, :, s0:s1].float()
                            vv_ = v2[:, :, s0:s1].float()
                            # SVD per (head, batch): kk [1,nkv,L,hd] -> batch dims h only
                            kk3 = kk[0]                     # [nkv,L,hd]
                            vv3 = vv_[0]
                            Uk, Sk, Vtk = torch.linalg.svd(kk3, full_matrices=False)
                            r = min(rank, Sk.shape[-1])
                            kk_hat = torch.einsum("hgr,hr,hrd->hgd", Uk[..., :r], Sk[..., :r], Vtk[..., :r, :])
                            Uv, Sv, Vtv = torch.linalg.svd(vv3, full_matrices=False)
                            vv_hat = torch.einsum("hgr,hr,hrd->hgd", Uv[..., :r], Sv[..., :r], Vtv[..., :r, :])
                            segs_k.append(kk_hat.unsqueeze(0).to(q.dtype))
                            segs_v.append(vv_hat.unsqueeze(0).to(q.dtype))
                        kt = torch.cat(segs_k, dim=2)
                        vt = torch.cat(segs_v, dim=2)
                        scc = (qs @ kt.transpose(-1, -2)) * scale
                        parts.append((scc, vt))
            m = torch.stack([p[0].amax(-1) for p in parts], 0).amax(0)
            Z = 0.0
            acc = 0.0
            for sc_, vv_ in parts:
                e = torch.exp(sc_ - m[..., None])
                Z = Z + e.sum(-1)
                acc = acc + torch.matmul(e, vv_)
            o[:, :, start:end] = acc / Z[..., None]
        o = o.transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        # MLP 按 chunk 分块算：整段 T=64k 时 [T,8960] 的 fp32 中间量会要 ~2.3GB 显存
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
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1)
            v2 = v.repeat_interleave(rep, 1)
        s = (q.float() @ k2.float().transpose(-1, -2)) * scale
        s = acn_serve.mask_attn_top_frac_last(s, attn_f)
        o = (torch.softmax(s, dim=-1) @ v2.float()).to(q.dtype).transpose(1, 2).reshape(1, 1, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(1, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, 1, cards.D)
        if not cache_layers:
            cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(1, cards.D)
    return h @ cards.head.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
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
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--kv-dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--recon-ckpt", default="")
    ap.add_argument("--recon-small-model",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\runs\ms_cache\Qwen\Qwen2___5-0___5B")
    ap.add_argument("--recon-corpus", default="data/corpus_wiki200k.txt")
    ap.add_argument("--recon-max-entropy", type=float, default=1.5)
    ap.add_argument("--recon-max-repeat", type=float, default=0.0)
    ap.add_argument("--recon-max-run", type=int, default=0)
    ap.add_argument("--svd", default="", help="逐块 SVD 压缩旧历史：'G:rank'，如 '128:4'（空=用块卡）")
    args = ap.parse_args()

    global MODEL_NAME, ENGINE
    acn_serve.MODEL_NAME = args.model
    torch.set_num_threads(args.threads)

    svd = None
    if args.svd:
        gs, rk = args.svd.split(":")
        svd = (int(gs), int(rk))

    kv_dtype = torch.float16 if args.kv_dtype == "fp16" else torch.float32
    acn_serve.prefill_lm = lambda ids, cards, kv, attn_f, cache_layers, recon=None: prefill_stream_lm(
        ids, cards, kv, attn_f, cache_layers, recon, chunk=args.chunk, sink=args.sink, G=args.G,
        kv_dtype=kv_dtype, svd=svd)
    acn_serve.decode_step_lm = decode_step_stream

    print(f"[acn-longctx] loading cards from {args.cards} ...", flush=True)
    t0 = time.time()
    cards = Cards(args.cards, device=args.device, dtype=torch.float32)
    tok = Tokenizer.from_file(args.tokenizer)
    recon = None
    if args.recon_ckpt:
        from acn_recon import ReconEngine
        print("[acn-longctx] loading recon engine ...", flush=True)
        recon = ReconEngine(cards, tok, args.recon_ckpt, args.recon_small_model, args.recon_corpus,
                            device=args.device,
                            max_entropy=(args.recon_max_entropy if args.recon_max_entropy > 0 else None),
                            max_repeat=(args.recon_max_repeat if args.recon_max_repeat > 0 else None),
                            max_run=(args.recon_max_run if args.recon_max_run > 0 else None))
        print(f"[acn-longctx] recon ready {time.time()-t0:.1f}s", flush=True)
    ENGINE = acn_serve.Engine(cards, tok, max_context=args.max_context, max_new=args.max_new,
                              attn_f=args.attn_f, cache_layers=args.cache_layers, recon=recon)
    acn_serve.ENGINE = ENGINE
    print(f"[acn-longctx] ready {time.time()-t0:.1f}s | http://{args.host}:{args.port}/v1 | "
          f"max_context={args.max_context} chunk={args.chunk} sink={args.sink} G={args.G} kv={args.kv_dtype}", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), acn_serve.Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
