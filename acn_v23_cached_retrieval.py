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
        # fp16 存储：32k 全层 K/V 仅 ~1GB，decode 时按需检索展开
        return {"exact": True, "K_tail": K_tail.half(), "K": kk.half(), "V": vv.half()}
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


def exact_to_svd_cards(cache, rank):
    """exact fp16 cache -> SVD 低秩卡（decode 展开用；K_tail 保留原样）。"""
    kk = cache["K"].float()
    vv = cache["V"].float()
    nkv, nb, G, hd = kk.shape
    Mk = kk.reshape(nkv * nb, G, hd)
    Mv = vv.reshape(nkv * nb, G, hd)
    Uk, Sk, Vtk = torch.linalg.svd(Mk, full_matrices=False)
    Uv, Sv, Vtv = torch.linalg.svd(Mv, full_matrices=False)
    r = min(rank, Sk.shape[-1])
    Ak = (Uk[..., :r] * Sk[..., :r].unsqueeze(-2)).half().reshape(nkv, nb, G, r)
    Bk = Vtk[..., :r, :].half().reshape(nkv, nb, r, hd)
    Av = (Uv[..., :r] * Sv[..., :r].unsqueeze(-2)).half().reshape(nkv, nb, G, r)
    Bv = Vtv[..., :r, :].half().reshape(nkv, nb, r, hd)
    return {"exact": False, "K_tail": cache["K_tail"], "Ak": Ak, "Bk": Bk, "Av": Av, "Bv": Bv}


def exact_to_hybrid_cards(cache, ids, rank=8, keep_top=4):
    """exact fp16 cache -> 混合卡：高熵 token 精确保留 + 剩余 SVD。

    机理：SVD 按能量截断抹掉低能量高特异性信号（needle）。混合策略：
    - 按 token 稀有度（-log p）选 top-keep 个"重要"token，保留精确 K/V
    - 剩余 token 走 SVD rank 压缩
    - 展开时：重要 token 直接用，其余 A@B
    存储 ≈ keep_top*hd + rank*(remaining+hd) vs G*hd
    """
    kk = cache["K"].float()       # [nkv,nb,G,hd]
    vv = cache["V"].float()
    nkv, nb, G, hd = kk.shape
    # ids: [T] token ids，需要对齐到块内位置
    # ids 可能在 prefill 时是 ids[:nb*G]，每 G 个一组
    T_ids = ids.shape[0]
    ids_blk = ids[:nb * G].view(nb, G)  # [nb, G]
    # token 频率权重：用 ids 的全局频率算 -log p
    # 简化：直接用 token id 的倒数频次（越罕见权重越高）
    counts = torch.bincount(ids_blk.reshape(-1), minlength=151936).float()
    counts = counts.clamp_min(1.0)
    log_p = torch.log(counts / counts.sum())
    weights = -log_p  # [vocab]，越大越重要
    w_blk = weights[ids_blk]  # [nb, G] 每个块内每 token 的权重

    # 每块选 top-keep 个高权重 token
    topk_vals, topk_idx = torch.topk(w_blk, keep_top, dim=-1)  # [nb, keep_top]

    # 收集精确部分和 SVD 部分
    K_precise = []  # 每块 keep_top 个 token 的精确 K/V
    V_precise = []
    K_svd_list = []
    V_svd_list = []
    for b in range(nb):
        precise_mask = torch.zeros(G, dtype=torch.bool)
        precise_mask[topk_idx[b]] = True
        svd_mask = ~precise_mask
        # 精确部分 [nkv, keep_top, hd]
        K_precise.append(kk[:, b, precise_mask, :])    # 注意 precise_mask 已排序
        V_precise.append(vv[:, b, precise_mask, :])
        # SVD 部分 [nkv, G-keep_top, hd]
        k_rest = kk[:, b, svd_mask, :]
        v_rest = vv[:, b, svd_mask, :]
        K_svd_list.append(k_rest)
        V_svd_list.append(v_rest)

    # 精确部分：[nkv, nb, keep_top, hd]
    Kp = torch.stack(K_precise, dim=1).half()
    Vp = torch.stack(V_precise, dim=1).half()
    # SVD 部分：逐块 SVD
    # 把所有块的"剩余 token"拼成 [nkv*nb, G-keep_top, hd] 做 batch SVD
    Kr = torch.stack(K_svd_list, dim=1)  # [nkv, nb, G-keep_top, hd]
    Vr = torch.stack(V_svd_list, dim=1)
    rem = G - keep_top
    Mk = Kr.reshape(nkv * nb, rem, hd)
    Mv = Vr.reshape(nkv * nb, rem, hd)
    Uk, Sk, Vtk = torch.linalg.svd(Mk, full_matrices=False)
    Uv, Sv, Vtv = torch.linalg.svd(Mv, full_matrices=False)
    r = min(rank, Sk.shape[-1])
    Ak = (Uk[..., :r] * Sk[..., :r].unsqueeze(-2)).half().reshape(nkv, nb, rem, r)
    Bk = Vtk[..., :r, :].half().reshape(nkv, nb, r, hd)
    Av = (Uv[..., :r] * Sv[..., :r].unsqueeze(-2)).half().reshape(nkv, nb, rem, r)
    Bv = Vtv[..., :r, :].half().reshape(nkv, nb, r, hd)

    total_exact = keep_top * hd * 2  # K+V
    total_svd = r * (rem + hd) * 2
    comp = (G * hd * 2) / (total_exact + total_svd)
    return {"exact": "hybrid", "K_tail": cache["K_tail"],
            "Kp": Kp, "Vp": Vp, "Ak": Ak, "Bk": Bk, "Av": Av, "Bv": Bv,
            "keep_top": keep_top, "rem": rem, "compression": comp}


def exact_to_int8_cards(cache):
    """exact fp16 cache -> 逐块逐头 int8 卡（近无损，2× 压缩）。"""
    out = {"exact": "int8", "K_tail": cache["K_tail"]}
    for nm in ("K", "V"):
        X = cache[nm].float()                      # [nkv,nb,G,hd]
        sc = X.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-8) / 127.0
        out[nm + "q"] = (X / sc).round().clamp(-127, 127).to(torch.int8)
        out[nm + "_scale"] = sc[:, :, 0, 0].half()  # [nkv,nb]
    return out


def expand_blocks(cache, sel, nh):
    """sel: list[int] 块号 -> K,V [1,nh,sumlen,hd]"""
    if not sel:
        return None, None
    rep = nh // cache["K_tail"].shape[1]
    if cache["exact"] == "hybrid":
        # 精确部分直接取，SVD 部分 A@B，拼回完整块
        kp = [cache["Kp"][:, b] for b in sel]   # [nkv, keep_top, hd]
        vp = [cache["Vp"][:, b] for b in sel]
        kr = [torch.einsum("hgr,hrd->hgd", cache["Ak"][:, b], cache["Bk"][:, b]) for b in sel]
        vr = [torch.einsum("hgr,hrd->hgd", cache["Av"][:, b], cache["Bv"][:, b]) for b in sel]
        K = torch.cat([torch.cat([kp[i], kr[i]], dim=1) for i in range(len(sel))], dim=1)
        V = torch.cat([torch.cat([vp[i], vr[i]], dim=1) for i in range(len(sel))], dim=1)
    elif cache["exact"] == "int8":
        k_parts = [(cache["Kq"][:, b].float() * cache["K_scale"][:, b][:, None, None]).half() for b in sel]
        v_parts = [(cache["Vq"][:, b].float() * cache["V_scale"][:, b][:, None, None]).half() for b in sel]
        K = torch.cat(k_parts, dim=1)
        V = torch.cat(v_parts, dim=1)
    elif cache["exact"]:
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
                rank=4, exact=False, keep_layers=False, ppl_last=0, sel_mode="union",
                final_union=False, decode_compress="none", pos_scale=1.0, ntk_scale=1.0,
                final_only_retr=False, yarn_factor=1.0, debug_block=-1, yarn_mscale=None,
                prefill_rebase=False):
    """返回 (last_logits, decode_state)；ppl_last>0 时返回最后 ppl_last 个位置的 logits。

    pos_scale<1.0：PI 位置压缩。ntk_scale>1：NTK-aware theta 缩放（保近距离精度）。
    两者可组合。q/k/v/rope 按 chunk 算（消 128k rope OOM）。
    """
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos_all = torch.arange(T, device=H.device, dtype=torch.float32) * pos_scale
    scale = 1.0 / math.sqrt(cards.hd)
    rep = cards.nh // cards.nkv
    decode_state = [None] * cards.L
    logits_out = None
    for l in range(cards.L):
        w = cards.layer(l)
        if exact:
            # ---- 流式路径（v31：任意 T 不 OOM）----
            # 逐 chunk：x/q/k/v 局部算，K/V 只留 fp16 块列表，注意力就地写回 H。
            # 等价于批式计算（层内各 chunk 的 H 行互不依赖）。
            k_blocks, v_blocks, kt_list, kraw_blocks = [], [], [], []
            sink_kv = None
            sink_raw = None
            recent_kv = None
            recent_raw = None
            recent = min(chunk, T)
            for cs in range(0, T, chunk):
                ce = min(cs + chunk, T)
                Lc = ce - cs
                xc = cards.rms(H[:, cs:ce], w["n1"])
                pos_c = pos_all[cs:ce]
                qc_raw = (xc @ w["wq"].T + w["bq"]).view(1, Lc, cards.nh, cards.hd).transpose(1, 2)
                kc_raw = (xc @ w["wk"].T + w["bk"]).view(1, Lc, cards.nkv, cards.hd).transpose(1, 2)
                vc = (xc @ w["wv"].T + w["bv"]).view(1, Lc, cards.nkv, cards.hd).transpose(1, 2)
                qc = cards.rope(qc_raw, pos_c, ntk_scale=ntk_scale, yarn_factor=yarn_factor, yarn_mscale=yarn_mscale)
                kc = cards.rope(kc_raw, pos_c, ntk_scale=ntk_scale, yarn_factor=yarn_factor, yarn_mscale=yarn_mscale)
                nb_here = Lc // cardG
                kb3 = kc[:, :, :nb_here * cardG].reshape(cards.nkv, nb_here, cardG, cards.hd)
                vb3 = vc[:, :, :nb_here * cardG].reshape(cards.nkv, nb_here, cardG, cards.hd)
                kraw3 = kc_raw[:, :, :nb_here * cardG].reshape(cards.nkv, nb_here, cardG, cards.hd)
                for b in range(nb_here):
                    k_blocks.append(kb3[:, b].half())
                    v_blocks.append(vb3[:, b].half())
                    kt_list.append(kb3[:, b, -1, :].half())
                    kraw_blocks.append(kraw3[:, b].half())
                if sink_kv is None:
                    sink_kv = (kc[:, :, :sink].repeat_interleave(rep, 1).half().clone(),
                               vc[:, :, :sink].repeat_interleave(rep, 1).half().clone())
                    sink_raw = (kc_raw[:, :, :sink].repeat_interleave(rep, 1)[0].half().clone(),
                                vc[:, :, :sink].repeat_interleave(rep, 1)[0].half().clone())
                if ce >= T:
                    recent_kv = (kc[:, :, -recent:].repeat_interleave(rep, 1).half().clone(),
                                 vc[:, :, -recent:].repeat_interleave(rep, 1).half().clone())
                    recent_raw = (kc_raw[:, :, -recent:].repeat_interleave(rep, 1)[0].half().clone(),
                                  vc[:, :, -recent:].repeat_interleave(rep, 1)[0].half().clone())
                # ---- 检索选择（用全局 RoPE 打分：选择与几何解耦）----
                last_sel = []
                if cs > 0:
                    nb = cs // cardG
                    if nb > 1 and topk > 0 and (not final_only_retr or ce >= T):
                        rep_k = torch.stack(kt_list[:nb]).float().permute(1, 0, 2) \
                                    .repeat_interleave(rep, 0).unsqueeze(0)          # [1,nh,nb,hd]
                        qs_g = qc.float()
                        use_union = (sel_mode == "union") or (final_union and ce >= T)
                        if use_union:
                            scc = (qs_g @ rep_k.transpose(-1, -2)) * scale           # [1,nh,Lc,nb]
                            score = scc[0].mean(dim=1)                               # [nh,nb]
                            idx = torch.topk(score, min(topk, nb), dim=-1).indices.reshape(-1)
                            last_sel = sorted({int(x) for x in idx.tolist()})
                        else:
                            score = ((qs_g @ rep_k.transpose(-1, -2)) * scale).mean(dim=(1, 2))[0]
                            last_sel = [int(x) for x in torch.topk(score, min(topk, nb), dim=-1).indices.tolist()]
                            last_sel = [x for x in last_sel if 0 <= x < nb]
                        if debug_block >= 0 and ce >= T:
                            chk = [b for b in (debug_block - 1, debug_block, debug_block + 1) if 0 <= b < nb]
                            hits = [b for b in chk if b in last_sel]
                            print(f"[dbg] final-chunk l={l} nb={nb} sel_len={len(last_sel)} hits={hits} chk={chk}",
                                  flush=True)
                sel = last_sel

                # ---- 注意力：全局 YaRN 或 prefill rebase（局部坐标 + 原始 RoPE）----
                if prefill_rebase:
                    Ls = len(sel) * cardG if sel else 0
                    S_ = sink_raw[0].shape[1] if sink_raw is not None else 0
                    # 坐标：sink 0..S-1（最远），检索块 S..S+Ls-1，本 chunk S+Ls..S+Ls+Lc-1
                    pos_l = torch.arange(S_ + Ls, S_ + Ls + Lc, device=H.device, dtype=torch.float32)
                    qc_l = cards.rope(qc_raw, pos_l)
                    kc_l = cards.rope(kc_raw, pos_l)
                    qs = qc_l.float()
                    kw = kc_l.repeat_interleave(rep, 1).float()
                    vw = vc.repeat_interleave(rep, 1).float()
                    sc = (qs @ kw.transpose(-1, -2)) * scale
                    causal = torch.triu(torch.ones(Lc, Lc, dtype=torch.bool, device=H.device), diagonal=1)
                    sc = sc.masked_fill(causal[None, None], float("-inf"))
                    parts = [(sc, vw)]
                    if cs > 0:
                        pos_s = torch.arange(0, S_, device=H.device, dtype=torch.float32)
                        Ks_ = cards.rope(sink_raw[0].float().view(1, cards.nh, S_, cards.hd), pos_s)[0]
                        parts.append(((qs @ Ks_.unsqueeze(0).transpose(-1, -2)) * scale,
                                      sink_raw[1].float().unsqueeze(0)))
                        if sel:
                            Ls_ = len(sel) * cardG
                            Kraw = torch.cat([kraw_blocks[b] for b in sel], dim=1)   # [nkv,Ls,hd]
                            Krep = Kraw.repeat_interleave(rep, 0).float().view(1, cards.nh, Ls_, cards.hd)
                            pos_sel = torch.arange(S_, S_ + Ls_, device=H.device, dtype=torch.float32)
                            Ksel = cards.rope(Krep, pos_sel)[0].unsqueeze(0)
                            Vsel = torch.cat([v_blocks[b] for b in sel], dim=1) \
                                       .repeat_interleave(rep, 0).float().unsqueeze(0)
                            parts.append(((qs @ Ksel.transpose(-1, -2)) * scale, Vsel))
                else:
                    qs = qc.float()
                    kw = kc.repeat_interleave(rep, 1).float()
                    vw = vc.repeat_interleave(rep, 1).float()
                    sc = (qs @ kw.transpose(-1, -2)) * scale
                    causal = torch.triu(torch.ones(Lc, Lc, dtype=torch.bool, device=H.device), diagonal=1)
                    sc = sc.masked_fill(causal[None, None], float("-inf"))
                    parts = [(sc, vw)]
                    if cs > 0:
                        parts.append(((qs @ sink_kv[0].float().transpose(-1, -2)) * scale,
                                      sink_kv[1].float()))
                        if sel:
                            Ksel = torch.cat([k_blocks[b] for b in sel], dim=1) \
                                       .repeat_interleave(rep, 0).float().unsqueeze(0)   # [1,nh,Ls,hd]
                            Vsel = torch.cat([v_blocks[b] for b in sel], dim=1) \
                                       .repeat_interleave(rep, 0).float().unsqueeze(0)
                            parts.append(((qs @ Ksel.transpose(-1, -2)) * scale, Vsel))
                if debug_block >= 0 and ce >= T and l in (0, 13, 27):
                    try:
                        aw_p = torch.softmax(
                            torch.cat([p[0][:, :, -1:, :] for p in parts], dim=-1), dim=-1)
                        off = Lc + (sink if cs > 0 else 0)
                        if debug_block in last_sel:
                            ii = last_sel.index(debug_block)
                            s0 = off + ii * cardG
                            mass = float(aw_p[0, :, 0, s0:s0 + cardG].sum(-1).mean())
                            print(f"[dbg] pf-final l={l} needle_mass={mass:.5f} sel_len={len(last_sel)}",
                                  flush=True)
                        else:
                            print(f"[dbg] pf-final l={l} needle_not_in_sel sel_len={len(last_sel)}",
                                  flush=True)
                    except Exception as e:
                        print("[dbg] pf err", repr(e)[:120], flush=True)
                m = torch.stack([p[0].amax(-1) for p in parts], 0).amax(0)
                Z = 0.0
                acc = 0.0
                for sc_, vv_ in parts:
                    e = torch.exp(sc_ - m[..., None])
                    Z = Z + e.sum(-1)
                    acc = acc + torch.matmul(e, vv_)
                o_c = (acc / Z[..., None]).transpose(1, 2).reshape(1, Lc, cards.D)
                H[:, cs:ce] += o_c @ w["wo"].T
                Xc = cards.rms(H[:, cs:ce], w["n2"])
                act = F.silu(Xc @ w["wg"].T) * (Xc @ w["wu"].T)
                H[:, cs:ce] += act @ w["wd"].T
            cache = {"exact": True,
                     "K_tail": torch.stack(kt_list).permute(1, 0, 2)
                                     .repeat_interleave(rep, 0).unsqueeze(0),        # [1,nh,nb,hd] fp16
                     "K": torch.stack(k_blocks).permute(1, 0, 2, 3),                 # [nkv,nb,G,hd] fp16
                     "V": torch.stack(v_blocks).permute(1, 0, 2, 3),
                     "K_raw": torch.stack(kraw_blocks).permute(1, 0, 2, 3)}          # [nkv,nb,G,hd] RoPE 前
            decode_state[l] = {"sink": sink_kv, "recent": recent_kv, "cache": cache,
                               "sink_raw": sink_raw, "recent_raw": recent_raw,
                               "final_sel": last_sel}
        else:
            x = cards.rms(H, w["n1"])
            # 按 chunk 算 q/k/v + rope（消 128k rope OOM）
            k_full = torch.empty((1, cards.nkv, T, cards.hd), dtype=torch.float32, device=H.device)
            v_full = torch.empty((1, cards.nkv, T, cards.hd), dtype=torch.float32, device=H.device)
            q_chunks = []
            for cs in range(0, T, chunk):
                ce = min(cs + chunk, T)
                xc = x[:, cs:ce, :]
                pos_c = pos_all[cs:ce]
                qc = (xc @ w["wq"].T + w["bq"]).view(1, -1, cards.nh, cards.hd).transpose(1, 2)
                kc = (xc @ w["wk"].T + w["bk"]).view(1, -1, cards.nkv, cards.hd).transpose(1, 2)
                vc = (xc @ w["wv"].T + w["bv"]).view(1, -1, cards.nkv, cards.hd).transpose(1, 2)
                qc, kc = cards.rope(qc, pos_c, ntk_scale=ntk_scale, yarn_factor=yarn_factor, yarn_mscale=yarn_mscale), cards.rope(kc, pos_c, ntk_scale=ntk_scale, yarn_factor=yarn_factor, yarn_mscale=yarn_mscale)
                q_chunks.append(qc)
                k_full[:, :, cs:ce, :] = kc
                v_full[:, :, cs:ce, :] = vc
            q = torch.cat(q_chunks, dim=2)   # [1,nh,T,hd]
            k, v = k_full, v_full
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
                        rep_k = cache["K_tail"].float()[:, :, :nb]
                        # 最后一个 chunk（含问题文本）强制 union：问题 query 在场，v22 口径能召回 needle
                        use_union = (sel_mode == "union") or (final_union and end >= T)
                        if use_union:
                            # v20/v22 口径：仅对 chunk 内位置平均，每个 head 各取 topk，再取并集。
                            # 并集上限 nh*topk 块；远距离 needle 靠 head 多样性被选中（v22 32k 双深度过）。
                            scc = (qs.float() @ rep_k.float().transpose(-1, -2)) * scale  # [1,nh,L,nb]
                            score = scc[0].mean(dim=1)                                    # [nh,nb]
                            idx = torch.topk(score, min(topk, nb), dim=-1).indices.reshape(-1)
                            sel = sorted({int(x) for x in idx.tolist()})
                        else:
                            # v23 global：跨 head 平均后全局 top-k（压缩更狠，但 v24b 证明 d=0.1 丢 needle）
                            score = ((qs.float() @ rep_k.float().transpose(-1, -2)) * scale).mean(dim=(1, 2))[0]  # [nb]
                            sel = torch.topk(score, min(topk, nb), dim=-1).indices.tolist()
                            sel = [int(x) for x in sel if 0 <= x < nb]
                        Ksel, Vsel = expand_blocks(cache, sel, cards.nh)
                        if Ksel is not None:
                            Ksel = Ksel.repeat_interleave(rep, 1).float()   # [1,nh,sel_len,hd]
                            Vsel = Vsel.repeat_interleave(rep, 1).float()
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
            # 解码状态：sink 精确 + 最近窗口（fp16）+ 整层 cache 引用（decode 按需检索，不再存展开副本）
            recent = min(chunk, T)
            decode_state[l] = {
                "sink": (k2[:, :, :sink].half().clone(), v2[:, :, :sink].half().clone()),
                "recent": (k2[:, :, T - recent:T].half().clone(), v2[:, :, T - recent:T].half().clone()),
                "cache": cache,
            }
        if not keep_layers:
            cards.free_layer(l)
    # v27 受控实验：prefill 全 exact，结束后把 cache 压成卡（decode 端按需展开）
    if decode_compress and decode_compress != "none":
        for st in decode_state:
            c = st.get("cache")
            if c is None or c.get("exact") is not True:
                continue
            if decode_compress.startswith("svd"):
                st["cache"] = exact_to_svd_cards(c, int(decode_compress[3:]))
            elif decode_compress == "int8":
                st["cache"] = exact_to_int8_cards(c)
            elif decode_compress.startswith("hybrid"):
                # hybrid4_8: keep_top=4, svd_rank=8
                parts = decode_compress.split("_")
                keep_top = int(parts[1]) if len(parts) > 1 else 4
                svd_rank = int(parts[2]) if len(parts) > 2 else 8
                st["cache"] = exact_to_hybrid_cards(c, ids, rank=svd_rank, keep_top=keep_top)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    if ppl_last > 0:
        logits = (h[-ppl_last:] @ cards.head.T).float()
        logits_out = logits
    else:
        logits_out = (h[-1:] @ cards.head.T).float()
    del H, h
    return logits_out, decode_state


@torch.no_grad()
def decode_step_v23(tid, pos_t, cards, decode_state, recent_max=1024, decode_topk=16,
                    pos_scale=1.0, ntk_scale=1.0, rebase=False, yarn_factor=1.0,
                    debug_block=-1, yarn_mscale=None):
    """单步解码。pos_scale/ntk_scale 与 prefill 一致。

    rebase=True（Landmark 式）：全部 K 在局部坐标系重旋转——
      检索块 local 0..Ls-1，recent local Ls..，sink 最后，query 与 recent 末端同位。
      K_tail 打分仍用全局 RoPE（选择与几何解耦）。V 不受 RoPE 影响，无需处理。
    """
    H = cards.embed[tid].view(1, 1, cards.D)
    pos = torch.tensor([pos_t * pos_scale], device=H.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(cards.hd)
    rep = cards.nh // cards.nkv
    # 先收集各层 rebase 所需信息（Ls 各层相同：同一 sel 逻辑、同一 cache 形状）
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, 1, cards.nh, cards.hd).transpose(1, 2)
        k_raw = (x @ w["wk"].T + w["bk"]).view(1, 1, cards.nkv, cards.hd).transpose(1, 2)
        k = k_raw
        v = (x @ w["wv"].T + w["bv"]).view(1, 1, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos, ntk_scale=ntk_scale, yarn_factor=yarn_factor, yarn_mscale=yarn_mscale), cards.rope(k, pos, ntk_scale=ntk_scale, yarn_factor=yarn_factor, yarn_mscale=yarn_mscale)
        q_raw = (x @ w["wq"].T + w["bq"]).view(1, 1, cards.nh, cards.hd).transpose(1, 2)  # RoPE 前
        st = decode_state[l]
        # --- recent 滑窗（存 rope 后 K 供 rebase=False；raw 供 rebase=True）---
        if rebase and st.get("recent_raw") is not None:
            rkr, rvr = st["recent_raw"]
            rkr = torch.cat([rkr, k_raw.repeat_interleave(rep, 1)[0].half()], dim=1)
            rvr = torch.cat([rvr, v.repeat_interleave(rep, 1)[0].half()], dim=1)
            if rkr.shape[1] > recent_max:
                rkr, rvr = rkr[:, -recent_max:], rvr[:, -recent_max:]
            st["recent_raw"] = (rkr, rvr)
            R = rkr.shape[1]
        rk, rv = st["recent"]
        rk = torch.cat([rk, k.repeat_interleave(rep, 1).half()], dim=2)
        rv = torch.cat([rv, v.repeat_interleave(rep, 1).half()], dim=2)
        if rk.shape[2] > recent_max:
            rk, rv = rk[:, :, -recent_max:], rv[:, :, -recent_max:]
        st["recent"] = (rk, rv)
        if rebase and st.get("recent_raw") is not None:
            R = st["recent_raw"][0].shape[1]
            # 局部坐标系：检索块 0..Ls-1，recent Ls..Ls+R-1，sink 最后
            cache = st.get("cache")
            sel = []
            Ls = 0
            if cache is not None and decode_topk > 0:
                kt = cache["K_tail"].float()
                nb = kt.shape[2]
                scq = (q @ kt.transpose(-1, -2)) * scale
                kk_ = min(decode_topk, nb)
                idx = torch.topk(scq[0, :, 0, :], kk_, dim=-1).indices.reshape(-1)
                sel = sorted({int(x) for x in idx.tolist()})
            kraw = cache.get("K_raw") if cache is not None else None
            S_ = st["sink_raw"][0].shape[1]
            if sel and kraw is not None:
                Kraw = torch.cat([kraw[:, b] for b in sel], dim=1)            # [nkv,Ls,hd] fp16
                Vsel = torch.cat([cache["V"][:, b] for b in sel], dim=1)
                Ls = Kraw.shape[1]
                # 坐标：sink 0..S-1，检索块 S..S+Ls-1，recent S+Ls..，query 在 recent 末端
                pos_sel = torch.arange(S_, S_ + Ls, device=H.device, dtype=torch.float32)
                Krep = Kraw.repeat_interleave(rep, 0).float()                 # [nh,Ls,hd]
                Ksel = cards.rope(Krep.view(1, cards.nh, Ls, cards.hd),
                                  pos_sel, ntk_scale=1.0, yarn_factor=1.0, yarn_mscale=None)[0]            # [nh,Ls,hd] 局部坐标用原始 RoPE
                parts = [(Ksel.unsqueeze(0),
                          Vsel.repeat_interleave(rep, 0).float().unsqueeze(0))]  # [1,nh,Ls,hd]
                p0 = S_ + Ls
            else:
                parts = []
                p0 = S_
            pos_rec = torch.arange(p0, p0 + R, device=H.device, dtype=torch.float32)
            Kr = st["recent_raw"][0].float()                                  # [nh,R,hd]
            Kr = cards.rope(Kr.view(1, cards.nh, R, cards.hd), pos_rec, ntk_scale=1.0, yarn_factor=1.0, yarn_mscale=None)[0]
            parts.append((Kr.unsqueeze(0), st["recent_raw"][1].float().unsqueeze(0)))
            pos_snk = torch.arange(0, S_, device=H.device, dtype=torch.float32)
            Ks = st["sink_raw"][0].float()
            Ks = cards.rope(Ks.view(1, cards.nh, S_, cards.hd), pos_snk, ntk_scale=1.0, yarn_factor=1.0, yarn_mscale=None)[0]
            parts.append((Ks.unsqueeze(0), st["sink_raw"][1].float().unsqueeze(0)))
            # query 用 raw 重旋转到 recent 末端局部位置（与自己 K 同位）
            q_local = torch.tensor([p0 + R - 1], device=H.device, dtype=torch.float32)
            q = cards.rope(q_raw, q_local, ntk_scale=1.0, yarn_factor=1.0, yarn_mscale=None)
        else:
            parts = [(rk.float(), rv.float())]
            ks, vs = st["sink"]
            parts.append((ks.float(), vs.float()))
            cache = st.get("cache")
            if cache is not None and decode_topk > 0:
                kt = cache["K_tail"].float()                      # [1,nh,nb,hd]
                nb = kt.shape[2]
                scq = (q @ kt.transpose(-1, -2)) * scale          # [1,nh,1,nb]
                kk_ = min(decode_topk, nb)
                idx = torch.topk(scq[0, :, 0, :], kk_, dim=-1).indices.reshape(-1)
                sel = sorted({int(x) for x in idx.tolist()})
                if debug_block >= 0 and l == 0:
                    chk = [b for b in (debug_block - 1, debug_block, debug_block + 1) if 0 <= b < nb]
                    hits = [b for b in chk if b in sel]
                    print(f"[dbg] decode pos={pos_t} l=0 sel_len={len(sel)} hits={hits} chk={chk}", flush=True)
                Ksel, Vsel = expand_blocks(cache, sel, cards.nh)
                if Ksel is not None:
                    parts.append((Ksel.repeat_interleave(rep, 1).float(),
                                  Vsel.repeat_interleave(rep, 1).float()))
        allK = torch.cat([p[0] for p in parts], dim=2)
        allV = torch.cat([p[1] for p in parts], dim=2)
        sc = (q @ allK.transpose(-1, -2)) * scale
        if debug_block >= 0 and l == 0 and not rebase:
            try:
                aw = torch.softmax(sc, dim=-1)                        # [1,nh,1,N]（勿用 w，外层 w 是层权重）
                cache_d = st.get("cache")
                kkey = "K" if (cache_d is not None and "K" in cache_d) else (
                    "Kq" if (cache_d is not None and "Kq" in cache_d) else None)
                if kkey is not None:
                    G_ = cache_d[kkey].shape[2]
                    R_ = rk.shape[2]
                    S_ = st["sink"][0].shape[2]
                    nb_sel = (aw.shape[-1] - R_ - S_) // G_
                    bw = aw[0, :, 0, R_ + S_:].reshape(cards.nh, nb_sel, G_).sum(-1)  # [nh,nb_sel]
                    mw = bw.mean(0)
                    topv, topi = torch.topk(mw, min(3, nb_sel))
                    top_blocks = [int(sel[int(i)]) for i in topi.tolist()]
                    try:
                        ii = sel.index(debug_block)
                        mass = float(bw[:, ii].mean())
                    except ValueError:
                        mass = -1.0
                    print(f"[dbg] attn l=0 needle_mass={mass:.5f} top_blocks={top_blocks} "
                          f"top_mass={[round(float(v), 4) for v in topv.tolist()]}", flush=True)
            except Exception as e:
                print("[dbg] attn err", repr(e)[:120], flush=True)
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
    def __init__(self, cards, tok, cfg, max_context=32768, max_new=64, decode_topk=16,
                 pos_scale=1.0, ntk_scale=1.0, rebase=False, yarn_factor=1.0, debug_block=-1,
                 yarn_mscale=None, reread=False, reread_suffix=2048, reread_dump="",
                 lex_last=False, reread_budget=30500):
        self.cards, self.tok, self.cfg = cards, tok, cfg
        self.max_context, self.max_new = max_context, max_new
        self.decode_topk = decode_topk
        self.pos_scale = pos_scale
        self.ntk_scale = ntk_scale
        self.rebase = rebase
        self.yarn_factor = yarn_factor
        self.debug_block = debug_block
        self.yarn_mscale = yarn_mscale
        self.reread = reread
        self.reread_suffix = reread_suffix
        self.reread_dump = reread_dump
        self.lex_last = lex_last
        self.reread_budget = reread_budget
        self.lock = threading.Lock()

    def generate(self, messages, max_tokens=None, temperature=0.7, top_p=0.9, top_k=40,
                 choices=None, question=None, subqueries=None):
        """choices: {name: [token_id, ...]}；给出时在 prefill 后立即 yield ("choice_probs", {name: logprob})。
        question/subqueries（v61）：reread 模式下用子问题分别跑第一遍检索、并集选择。"""
        ids = self.tok.encode(build_chat_text(messages)).ids
        limit = max(64, self.max_context - self.max_new)
        if len(ids) > limit:
            ids = ids[:64] + ids[-(limit - 64):]
        n_prompt = len(ids)
        max_new = self.max_new if max_tokens is None else max(1, int(max_tokens))
        max_new = min(max_new, max(1, self.max_context - n_prompt))
        with self.lock:
            t0 = time.time()
            try:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
            if self.reread:
                # 第一遍：长上下文检索（可用 YaRN 等），只为拿到 final_sel。
                # v61：question/subqueries 给出时，每个子问题各跑一遍第一遍（问题段原位替换），选择取并集。
                def _pass_sel(ids_now):
                    """单次第一遍 prefill：返回（层优先级排序的块列表, 块被几层选中计数）。"""
                    _, st = prefill_v23(torch.tensor(ids_now, dtype=torch.long), self.cards, **self.cfg)
                    nL = len(st) if isinstance(st, (list, tuple)) else 0
                    order = ([0, nL - 1] + [l for l in range(nL) if l not in (0, nL - 1)]) if nL else []
                    seen, lst, cnt = set(), [], {}
                    for l in order:
                        stl = st[l]
                        if stl and stl.get("final_sel"):
                            for b in stl["final_sel"]:
                                if b not in seen:
                                    seen.add(b)
                                    lst.append(b)
                                cnt[b] = cnt.get(b, 0) + 1
                    del st
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    return lst, cnt

                sub_prompts = []
                if subqueries and question:
                    q_ids0 = self.tok.encode(question).ids
                    pos = -1
                    for pad in ("", "\n\n"):
                        q_ids = self.tok.encode(pad + question).ids
                        for i in range(len(ids) - len(q_ids), max(-1, len(ids) - len(q_ids) - 6000), -1):
                            if ids[i:i + len(q_ids)] == q_ids:
                                pos = i + (len(q_ids) - len(q_ids0))   # 跳过填充前缀
                                break
                        if pos >= 0:
                            break
                    if pos < 0:
                        print("[reread] WARN subquery question not found in prompt tail; skip subs", flush=True)
                    else:
                        for sub in subqueries:
                            s_ids = self.tok.encode(sub).ids
                            sub_prompts.append(ids[:pos] + s_ids + ids[pos + len(q_ids0):])
                        print(f"[reread] subsplit: {len(sub_prompts)} sub-passes at pos={pos}", flush=True)

                sel_count = {}
                sel_list = []
                n_pass = 0
                for ids_pass in [ids] + sub_prompts:
                    lst, cnt = _pass_sel(ids_pass)
                    n_pass += 1
                    for b in lst:
                        if b not in sel_count:
                            sel_list.append(b)
                    for b, c in cnt.items():
                        sel_count[b] = sel_count.get(b, 0) + c
                G = self.cfg.get("cardG", 64)
                specials = {151643, 151644, 151645}
                sys_msg = messages[0] if (messages and messages[0].get("role") == "system") else \
                    {"role": "system", "content": DEFAULT_SYSTEM}
                header = (f"<|im_start|>system\n{sys_msg.get('content', DEFAULT_SYSTEM)}"
                          f"<|im_end|>\n<|im_start|>user\n")
                prefix = self.tok.encode(header).ids
                suffix = ids[-self.reread_suffix:]
                # 预算 30000（32k 全注意力在 T4 上会 OOM，v45 的 29k 可跑）
                max_blocks = max(1, (self.reread_budget - len(prefix) - len(suffix)) // G)
                # 层优先级已并入 _pass_sel（v61 多遍并集）；预算截断沿用 sel_list 顺序
                # 稀疏词面通道：问题 token（末尾 80，稀有）与块 token 重叠 → 补进预算。
                # v61：子问题的末尾 token 也并入词面集合。
                from collections import Counter as _C
                _cnt = _C(ids)
                _tails = list(ids[-80:])
                for sp in sub_prompts:
                    _tails.extend(sp[-80:])
                _qtok = [t for t in _tails if t not in specials and _cnt[t] < 50]
                _qset = set(_qtok)
                _lex = []
                _sc = []
                if _qset:
                    _nb_tot = len(ids) // G
                    for b in range(_nb_tot):
                        blk = ids[b * G:(b + 1) * G]
                        c_ = sum(1 for t in blk if t in _qset)
                        if c_ > 0:
                            _sc.append((c_, b))
                    _sc.sort(key=lambda x: (-x[0], x[1]))
                    _lex = [b for _, b in _sc[:60]]
                if self.debug_block >= 0 and _qset:
                    _dbg_lex = {b: c for c, b in _sc}.get(self.debug_block, 0)
                    print(f"[reread] dbg_lex={_dbg_lex} lex_total={len(_sc)}", flush=True)
                _lex_set = set(_lex)
                _rest = [b for b in sel_list if b not in _lex_set]
                sel = sorted(list(_lex_set) + _rest[:max(0, max_blocks - len(_lex_set))])
                if _lex:
                    _lex_in_sel = [b for b in sel if b in _lex_set]
                    print(f"[reread] lexical_blocks={len(_lex)} lex_in_sel={len(_lex_in_sel)} "
                          f"top={_lex[:8]}", flush=True)
                    if self.lex_last:
                        # v65：词面命中的块放到重建 prompt 末尾（紧挨问题），提升 recency 权重
                        sel = sorted([b for b in sel if b not in _lex_set]) + sorted(_lex_in_sel)
                        print(f"[reread] lex_last=1 order_tail={sel[-8:]}", flush=True)
                if self.debug_block >= 0:
                    nb_ = {b: sel_count.get(b, 0) for b in
                           (self.debug_block - 1, self.debug_block, self.debug_block + 1)}
                    print(f"[reread] union={len(sel_count)} kept={len(sel)} dbg_freq={nb_} "
                          f"in_sel={self.debug_block in sel} in_lex={self.debug_block in _lex_set}", flush=True)
                blocks = []
                for b in sel:
                    chunk_ids = ids[b * G:(b + 1) * G]
                    if any(t in specials for t in chunk_ids):
                        continue          # 跳过含特殊 token 的块（系统头/末尾轮次），防 prompt 中间出现 im_end
                    blocks.extend(chunk_ids)
                ids = prefix + blocks + suffix
                print(f"[reread] sel_blocks={len(sel)} new_prompt={len(ids)} passes={n_pass}", flush=True)
                if self.reread_dump:
                    try:
                        with open(self.reread_dump, "w", encoding="utf-8") as f:
                            json.dump({"sel": sel, "prompt_len": len(ids),
                                       "prompt_text": self.tok.decode(ids),
                                       "n_first_pass": n_pass,
                                       "question": question or "",
                                       "subqueries": list(subqueries or [])},
                                      f, ensure_ascii=False)
                    except Exception as exc:
                        print("[reread] dump failed:", exc, flush=True)
                n_prompt = len(ids)
                max_new = min(self.max_new if max_tokens is None else max(1, int(max_tokens)),
                              max(1, self.max_context - n_prompt))
                cfg2 = dict(self.cfg)
                cfg2.update(yarn_factor=1.0, ntk_scale=1.0, pos_scale=1.0,
                            prefill_rebase=False, final_only_retr=False,
                            topk=1024)   # 第二遍 ≤32k：topk≥块数 → union 覆盖全部块 = 全注意力
                if self.debug_block >= 0 and self.debug_block in sel:
                    ni = sel.index(self.debug_block)
                    print(f"[reread] debug_block {self.debug_block} -> new_block {ni}", flush=True)
                    cfg2["debug_block"] = ni
                else:
                    cfg2["debug_block"] = -1
                ids_t2 = torch.tensor(ids, dtype=torch.long)
                logits, state = prefill_v23(ids_t2, self.cards, **cfg2)
                t_pre = time.time() - t0
            else:
                ids_t = torch.tensor(ids, dtype=torch.long)
                logits, state = prefill_v23(ids_t, self.cards, **self.cfg)
                t_pre = time.time() - t0
            if choices:
                _lp = torch.log_softmax(logits[0].float(), dim=-1)
                _cp = {}
                for _k, _v in choices.items():
                    _ids = _v if isinstance(_v, (list, tuple)) else [_v]
                    _cp[str(_k)] = float(torch.logsumexp(_lp[torch.tensor(_ids, dtype=torch.long)], -1).item())
                yield ("choice_probs", _cp)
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
                if self.reread:
                    # 第二遍 prompt ≤30k：decode 也用大 topk → 全注意力，防生成中途丢 needle 块
                    logits = decode_step_v23(tid, pos - 1, self.cards, state,
                                             decode_topk=1024,
                                             pos_scale=1.0, ntk_scale=1.0, rebase=False,
                                             yarn_factor=1.0, debug_block=self.debug_block,
                                             yarn_mscale=None)
                else:
                    logits = decode_step_v23(tid, pos - 1, self.cards, state,
                                             decode_topk=self.decode_topk,
                                             pos_scale=self.pos_scale,
                                             ntk_scale=self.ntk_scale,
                                             rebase=self.rebase,
                                             yarn_factor=self.yarn_factor,
                                             debug_block=self.debug_block,
                                             yarn_mscale=self.yarn_mscale)
            _peak = -1.0
            try:
                if torch.cuda.is_available():
                    _peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            except Exception:
                pass
            yield ("finish", {"finish_reason": finish, "prompt_tokens": n_prompt,
                              "completion_tokens": n_gen, "prefill_s": round(t_pre, 2),
                              "decode_s": round(time.time() - t0 - t_pre, 2),
                              "vram_peak_gib": round(_peak, 2),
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
        cprobs = None
        try:
            for kind, payload in ENGINE.generate(messages, max_tokens, temperature, top_p, top_k,
                                                 choices=body.get("choices"),
                                                 question=body.get("question"),
                                                 subqueries=body.get("subqueries")):
                if kind == "text":
                    parts.append(payload)
                elif kind == "choice_probs":
                    cprobs = payload
                else:
                    info = payload
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self._send_json({"error": {"message": str(exc), "type": "server_error"}}, 500)
            return
        content = "".join(parts)
        if info:
            print("[metrics] method=acn pt=%s gen=%s prefill_s=%s decode_s=%s vram_peak_gib=%s"
                  % (info.get("prompt_tokens"), info.get("completion_tokens"),
                     info.get("prefill_s"), info.get("decode_s"), info.get("vram_peak_gib")),
                  flush=True)
        usage = {"prompt_tokens": info["prompt_tokens"] if info else 0,
                 "completion_tokens": info["completion_tokens"] if info else 0}
        self._send_json({"id": cid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                      "finish_reason": info["finish_reason"] if info else "stop"}],
                         "usage": usage, "choice_probs": cprobs})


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
    ap.add_argument("--topk", type=int, default=128,
                    help="union 模式=每 head topk（并集上限 nh*topk）；global 模式=全局 topk")
    ap.add_argument("--sel-mode", default="union", choices=["union", "global"],
                    help="union=v20/v22 每head并集(已知能过)；global=v23 跨head平均(压缩狠但丢远needle)")
    ap.add_argument("--final-union", action="store_true",
                    help="最后一个chunk(含问题)强制union口径，其余chunk用sel-mode")
    ap.add_argument("--decode-topk", type=int, default=16,
                    help="decode 每步按当前query做 per-head top-k 检索(0=关)")
    ap.add_argument("--decode-compress", default="none",
                    choices=["none", "int8", "svd8", "svd16", "svd32",
                             "hybrid4_8", "hybrid4_16", "hybrid8_8", "hybrid4_32"],
                    help="prefill 全 exact 后把 cache 压成卡(none/int8/svd8/svd16/svd32/hybrid)")
    ap.add_argument("--pos-scale", type=float, default=1.0,
                    help="位置压缩比(PI)。32k模型跑128k用0.256 (=32768/128000)")
    ap.add_argument("--ntk-scale", type=float, default=1.0,
                    help="NTK-aware theta缩放。2×外推用2，4×外推用4")
    ap.add_argument("--rebase", action="store_true",
                    help="decode Landmark 重基：检索块/recent/sink 局部坐标系重旋转")
    ap.add_argument("--yarn-factor", type=float, default=1.0,
                    help="YaRN 外推因子(Qwen2.5 官方: 64k→2, 128k→4)")
    ap.add_argument("--debug-block", type=int, default=-1,
                    help="诊断：打印该块是否被 final union / decode 检索选中")
    ap.add_argument("--yarn-mscale", type=float, default=None,
                    help="覆盖 YaRN mscale（默认自动 0.1*ln(f)+1；1.0=关闭）")
    ap.add_argument("--prefill-rebase", action="store_true",
                    help="prefill 注意力也用局部坐标+原始 RoPE（检索打分仍用全局）")
    ap.add_argument("--reread", action="store_true",
                    help="检索-重读：先长上下文检索拿 final_sel，再把选中块重建成 ≤32k 新上下文再答")
    ap.add_argument("--reread-suffix", type=int, default=2048,
                    help="重读上下文保留的原 prompt 末尾 token 数（含问题）")
    ap.add_argument("--reread-dump", default="",
                    help="reread 每次请求把选中块+重建 prompt 文本写到该 JSON（needle-in-selection 指标用）")
    ap.add_argument("--reread-budget", type=int, default=30500,
                    help="第二遍重建 prompt 的总 token 预算（默认 30500）")
    ap.add_argument("--lex-last", action="store_true",
                    help="词面命中的块放到重建 prompt 末尾（紧挨 suffix/问题）")
    ap.add_argument("--final-only-retr", action="store_true",
                    help="prefill 只在 final chunk 做检索打分（needle 服务提速，PPL 服务勿用）")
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
               rank=args.rank, exact=args.exact, sel_mode=args.sel_mode,
               final_union=args.final_union, decode_compress=args.decode_compress,
               pos_scale=args.pos_scale, ntk_scale=args.ntk_scale,
               final_only_retr=args.final_only_retr, yarn_factor=args.yarn_factor,
               debug_block=args.debug_block, yarn_mscale=args.yarn_mscale,
               prefill_rebase=args.prefill_rebase)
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

    ENGINE = Engine(cards, tok, cfg, max_context=args.max_context, max_new=args.max_new,
                    decode_topk=args.decode_topk, pos_scale=args.pos_scale,
                    ntk_scale=args.ntk_scale, rebase=args.rebase, yarn_factor=args.yarn_factor,
                    debug_block=args.debug_block, yarn_mscale=args.yarn_mscale,
                    reread=args.reread, reread_suffix=args.reread_suffix,
                    reread_dump=args.reread_dump,
                    lex_last=args.lex_last, reread_budget=args.reread_budget)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[acn-v23] listening http://{args.host}:{args.port}/v1", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
