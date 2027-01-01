# -*- coding: utf-8 -*-
"""ACN-R v4：直接重建 K/V（跳过 token 解码）。

v3（token 路线）：卡 -> 0.5B LM -> 16 token -> 重算 K/V，wiki2m 20k 步 ΔPPL +5.66%，且重建文本重复崩坏。
v4：卡 -> 每层每头独立的「池化查询 + 位置查询 cross-attention」-> 直接输出该块 G 个位置的 K/V。
    - 无离散 token => 无重复短语问题；无受限词表；参数量 ~9k（vs v3 的 4.5M）
    - 损失：1 - cos(K) + 1 - cos(V)（K/V 保真，直接对齐下游）
    - 评估与 v1/v3 同口径：旧块用重建 K/V、当前块真值、其余层精确（recon_attn 语义）-> ΔPPL

用法（T4）：
  py reconstruction_memory_v4_direct.py --mode single --layers 0 --cs 4 --steps 20000
  py reconstruction_memory_v4_direct.py --mode single --layers 0 --cs 2 --steps 20000
  py reconstruction_memory_v4_direct.py --mode compose --layers 0,1,9,11,12,18,21,27 --cs 4 --collect-tokens 320000 --steps 6000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward as full_forward
from reconstruction_memory_v2_tokenlm import l0_kv
from reconstruction_memory_probe import forward_subset_recon, recon_attn
from summary_card_all_layers_probe import ppl_acc


def lin(x, w, b=None):
    y = x @ w.T
    return y + b if b is not None else y


# ---------------------------------------------------------------- model

class DirectRecon(nn.Module):
    """True K/V block --unconstrained linear encode (E)--> c cards --linear decode (D)--> G positions.

    Linear autoencoder per kv-head (signed, unconstrained), can converge to the data principal
    components (aligned with the per-block SVD floor). Cards carry c vectors per head per block.
    """

    def __init__(self, nkv, c, G, hd, hidden=0, v_from_k=False):
        super().__init__()
        self.nkv, self.c, self.G, self.hd = nkv, c, G, hd
        self.v_from_k = bool(v_from_k)
        s = 1.0 / math.sqrt(G)
        self.EK = nn.Parameter(torch.randn(nkv, c, G) * s)      # K encode (unconstrained)
        self.EV = nn.Parameter(torch.randn(nkv, c, G) * s)      # V encode (unconstrained)
        self.DK = nn.Parameter(torch.randn(nkv, G, c) * s)      # K decode
        self.DV = nn.Parameter(torch.randn(nkv, G, c) * s)      # V decode
        if self.v_from_k:
            self.WVK = nn.Parameter(torch.zeros(nkv, hd, hd))   # LowRAM: V base = K_hat @ WVK

    def pool(self, kb, vb):
        # kb,vb [B,nkv,G,hd] -> ks,vs [B,nkv,c,hd]
        ks = torch.einsum("hcg,bhgd->bhcd", self.EK, kb)
        vs = torch.einsum("hcg,bhgd->bhcd", self.EV, vb)
        return ks, vs

    def recon(self, ks, vs):
        # ks,vs [B,nkv,c,hd] -> khat,vhat [B,nkv,G,hd]
        khat = torch.einsum("hgc,bhcd->bhgd", self.DK, ks)
        vhat = torch.einsum("hgc,bhcd->bhgd", self.DV, vs)
        return khat, vhat

    def forward(self, kb, vb):
        if self.v_from_k:
            # LowRAM-style: V 的基线由重建出来的 K 线性预测，残差才编码进卡
            ks = torch.einsum("hcg,bhgd->bhcd", self.EK, kb)
            khat = torch.einsum("hgc,bhcd->bhgd", self.DK, ks)
            vbase = torch.einsum("bhgd,hde->bhge", khat, self.WVK)
            resid = vb - vbase
            rs = torch.einsum("hcg,bhgd->bhcd", self.EV, resid)
            vhat = vbase + torch.einsum("hgc,bhcd->bhgd", self.DV, rs)
            return khat, vhat
        ks, vs = self.pool(kb, vb)
        return self.recon(ks, vs)


def recon_loss(khat, vhat, kb, vb):
    """Relative Frobenius error + cosine (same metric as the oracle SVD floor)."""
    rel_k = (khat - kb).pow(2).sum(dim=(-1, -2)) / kb.pow(2).sum(dim=(-1, -2)).clamp_min(1e-8)
    rel_v = (vhat - vb).pow(2).sum(dim=(-1, -2)) / vb.pow(2).sum(dim=(-1, -2)).clamp_min(1e-8)
    cos = (1 - F.cosine_similarity(khat, kb, dim=-1)).mean() + (1 - F.cosine_similarity(vhat, vb, dim=-1)).mean()
    return rel_k.mean() + rel_v.mean() + 0.1 * cos


class BlockReconMem:
    """recon_attn 的 Mem：把 live 真 K/V 按块池化成卡再重建（旧块用重建值；当前块 recon_attn 用真值）。

    幅度标定：重建只学方向（cos 损失），这里把每块重建 K/V 缩放到与真块相同的 Frobenius 范数，
    避免注意力分数被异常幅度放大。
    """

    def __init__(self, model, nkv, G, hd):
        self.model, self.nkv, self.G, self.hd = model, nkv, G, hd

    def reconstruct(self, k, v):
        T = k.shape[1]
        nb = T // self.G
        if nb == 0:
            return k, v
        kb = k[:, :nb * self.G].reshape(self.nkv, nb, self.G, self.hd).permute(1, 0, 2, 3)
        vb = v[:, :nb * self.G].reshape(self.nkv, nb, self.G, self.hd).permute(1, 0, 2, 3)
        khat, vhat = self.model(kb.float(), vb.float())
        # 幅度标定：逐 (块,头) 缩放到真块范数
        kn = kb.float().norm(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        vn = vb.float().norm(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        khat = khat * (kn / khat.norm(dim=(2, 3), keepdim=True).clamp_min(1e-6))
        vhat = vhat * (vn / vhat.norm(dim=(2, 3), keepdim=True).clamp_min(1e-6))
        khat = khat.permute(1, 0, 2, 3).reshape(self.nkv, nb * self.G, self.hd).to(k.dtype)
        vhat = vhat.permute(1, 0, 2, 3).reshape(self.nkv, nb * self.G, self.hd).to(v.dtype)
        if nb * self.G < T:
            khat = torch.cat([khat, k[:, nb * self.G:]], dim=1)
            vhat = torch.cat([vhat, v[:, nb * self.G:]], dim=1)
        return khat, vhat


# ---------------------------------------------------------------- data

def to_blocks(K, V, nkv, G, hd):
    """K,V [nkv,T,hd] (CPU fp16) -> KB,VB [nb,nkv,G,hd] (CPU fp16)"""
    nb = K.shape[1] // G
    KB = K[:, :nb * G].reshape(nkv, nb, G, hd).permute(1, 0, 2, 3).contiguous()
    VB = V[:, :nb * G].reshape(nkv, nb, G, hd).permute(1, 0, 2, 3).contiguous()
    return KB, VB


def build_l0_region(cards, ids_t, G, slice_len=4096):
    """L0 的 K/V 只依赖 token embedding：逐切片 l0_kv，返回 KB,VB [nb,nkv,G,hd] CPU fp16。"""
    w0 = cards.layer(0)
    nkv, hd = cards.nkv, cards.hd
    ks, vs = [], []
    T = ids_t.shape[0]
    for s in range(0, T, slice_len):
        tids = ids_t[s:s + slice_len]
        _, k, v = l0_kv(cards, w0, tids)
        ks.append(k.to(torch.float16).cpu())
        vs.append(v.to(torch.float16).cpu())
    K = torch.cat(ks, dim=1)
    V = torch.cat(vs, dim=1)
    return to_blocks(K, V, nkv, G, hd)


@torch.no_grad()
def collect_layer_kv(cards, ids_t, layers, slice_len=2048, log_every=50):
    """精确前向一遍，收集指定层的 K/V（RoPE 后）。返回 {layer: (K,V [nkv,T,hd] CPU fp16)}。"""
    T = ids_t.shape[0]
    out = {int(l): ([], []) for l in layers}
    scale = 1.0 / math.sqrt(cards.hd)
    t0 = time.time()
    n_sl = (T + slice_len - 1) // slice_len
    for si, s in enumerate(range(0, T, slice_len)):
        e = min(s + slice_len, T)
        tids = ids_t[s:e]
        L = e - s
        H = cards.embed[tids].unsqueeze(0)
        pos = torch.arange(L, device=H.device)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=H.device), diagonal=1)
        for l in range(cards.L):
            w = cards.layer(l)
            x = cards.rms(H, w["n1"])
            q = lin(x, w["wq"], w["bq"]).view(1, L, cards.nh, cards.hd).transpose(1, 2)
            k = lin(x, w["wk"], w["bk"]).view(1, L, cards.nkv, cards.hd).transpose(1, 2)
            v = lin(x, w["wv"], w["bv"]).view(1, L, cards.nkv, cards.hd).transpose(1, 2)
            q, k = cards.rope(q, pos), cards.rope(k, pos)
            if l in out:
                out[l][0].append(k[0].to(torch.float16).cpu())
                out[l][1].append(v[0].to(torch.float16).cpu())
            if cards.nkv != cards.nh:
                rep = cards.nh // cards.nkv
                k2 = k.repeat_interleave(rep, 1)
                v2 = v.repeat_interleave(rep, 1)
            else:
                k2, v2 = k, v
            sc = (q @ k2.transpose(-1, -2)) * scale
            sc = sc.masked_fill(causal[None, None], float("-inf"))
            o = (torch.softmax(sc, dim=-1) @ v2).transpose(1, 2).reshape(1, L, cards.D)
            H = H + o @ w["wo"].T
            X = cards.rms(H, w["n2"]).reshape(L, cards.D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            H = H + (act @ w["wd"].T).view(1, L, cards.D)
            cards.free_layer(l)
        if si % log_every == 0 or si == n_sl - 1:
            print(f"  [collect {si+1}/{n_sl}] {time.time()-t0:.1f}s", flush=True)
    return {l: (torch.cat(out[l][0], dim=1), torch.cat(out[l][1], dim=1)) for l in out}


# ---------------------------------------------------------------- train

def train_model(KB, VB, nkv, c, G, hd, steps, batch, lr, device, log_every=1000, hold_frac=0.05, v_from_k=False):
    model = DirectRecon(nkv, c, G, hd, v_from_k=v_from_k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    n = KB.shape[0]
    hold = max(1, int(n * hold_frac))
    tr_n = n - hold
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, tr_n, (batch,))
        kb = KB[idx].to(device).float()
        vb = VB[idx].to(device).float()
        khat, vhat = model(kb, vb)
        loss = recon_loss(khat, vhat, kb, vb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            with torch.no_grad():
                hidx = torch.arange(tr_n, n)
                hkb = KB[hidx].to(device).float()
                hvb = VB[hidx].to(device).float()
                kh, vh = model(hkb, hvb)
                ck = F.cosine_similarity(kh, hkb, dim=-1).mean().item()
                cv = F.cosine_similarity(vh, hvb, dim=-1).mean().item()
                rk = ((kh - hkb).pow(2).sum(dim=(-1, -2)) / hkb.pow(2).sum(dim=(-1, -2)).clamp_min(1e-8)).mean().item()
                rv = ((vh - hvb).pow(2).sum(dim=(-1, -2)) / hvb.pow(2).sum(dim=(-1, -2)).clamp_min(1e-8)).mean().item()
            print(f"  [step {step}] loss={loss.item():.4f} hold_cos K={ck:.4f} V={cv:.4f} hold_rel K={rk:.4f} V={rv:.4f} elapsed={time.time()-t0:.1f}s", flush=True)
    return model, {"hold_cos_k": ck, "hold_cos_v": cv, "hold_rel_k": rk, "hold_rel_v": rv}


# ---------------------------------------------------------------- healing (grad-enabled)

def forward_multilayer_recon_grad(cards, tids, models, G, keep_layers=False):
    """同 forward_multilayer_recon，但不加 no_grad：梯度经 recon K/V 回传到解码器（healing 蒸馏用）。"""
    T = tids.shape[0]
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=H.device), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if l in models:
            mem = BlockReconMem(models[l], cards.nkv, G, cards.hd)
            o = recon_attn(q[0], k[0], v[0], mem, cards.nkv, cards.nh, G).transpose(0, 1).reshape(T, cards.D)
            o = o.view(1, T, cards.D)
        else:
            if cards.nkv != cards.nh:
                rep = cards.nh // cards.nkv
                k2 = k.repeat_interleave(rep, 1)
                v2 = v.repeat_interleave(rep, 1)
            else:
                k2, v2 = k, v
            sc = (q @ k2.transpose(-1, -2)) * scale
            sc = sc.masked_fill(causal[None, None], float("-inf"))
            o = (torch.softmax(sc, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        if not keep_layers:
            cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    return h @ cards.head.T


def heal_train(models, cards, ids, G, steps, T, lr, device, log_every=50, seed=0):
    """Healing 蒸馏：冻结主模型权重，只训练重建器；loss = KL(p_exact || p_recon)（逐 token 平均）。"""
    params = []
    for m in models.values():
        m.to(device)
        params += list(m.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    n = ids.numel()
    rng = torch.Generator().manual_seed(seed)
    t0 = time.time()
    last_kl = float("nan")
    for l in range(cards.L):
        cards.layer(l)  # 预热到 cache：healing 全程不 free，避免每步 28 次 np.load
    for step in range(steps):
        start = int(torch.randint(0, max(1, n - T), (1,), generator=rng))
        tids = ids[start:start + T].to(device)
        with torch.no_grad():
            logits_t = full_forward(tids, cards, None, 1.0, 1.0, keep_layers=True)
            p_t = torch.softmax(logits_t.float(), dim=-1)
        logits_r = forward_multilayer_recon_grad(cards, tids, models, G, keep_layers=True)
        logp_r = torch.log_softmax(logits_r.float(), dim=-1)
        kl = F.kl_div(logp_r, p_t, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        kl.backward()
        opt.step()
        last_kl = kl.item()
        if step % log_every == 0 or step == steps - 1:
            print(f"  [heal step {step}] kl={kl.item():.4f} elapsed={time.time()-t0:.1f}s", flush=True)
    return models, {"heal_kl": last_kl, "heal_steps": steps, "heal_T": T}


# ---------------------------------------------------------------- eval

@torch.no_grad()
def forward_multilayer_recon(cards, tids, models, G):
    """精确前向；models 里的层用 recon_attn 语义（旧块重建、当前块真值、卡从 live K/V 池化）。"""
    T = tids.shape[0]
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=H.device), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if l in models:
            mem = BlockReconMem(models[l], cards.nkv, G, cards.hd)
            o = recon_attn(q[0], k[0], v[0], mem, cards.nkv, cards.nh, G).transpose(0, 1).reshape(T, cards.D)
            o = o.view(1, T, cards.D)
        else:
            if cards.nkv != cards.nh:
                rep = cards.nh // cards.nkv
                k2 = k.repeat_interleave(rep, 1)
                v2 = v.repeat_interleave(rep, 1)
            else:
                k2, v2 = k, v
            sc = (q @ k2.transpose(-1, -2)) * scale
            sc = sc.masked_fill(causal[None, None], float("-inf"))
            o = (torch.softmax(sc, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    return h @ cards.head.T


def eval_slices(cards, tok, models, G, eval_sets, device):
    """eval_sets: [(label, ids_list)]。返回逐切片结果 + 汇总。"""
    res = []
    for label, slices in eval_sets:
        for si, ids in enumerate(slices):
            tids = torch.tensor(ids, dtype=torch.long, device=device)
            with torch.no_grad():
                lg_full = full_forward(tids, cards, None, 1.0, 1.0)
                ppl_f, acc_f, _ = ppl_acc(lg_full, tids)
            if len(models) == 1:
                layer = list(models.keys())[0]
                mem = BlockReconMem(models[layer], cards.nkv, G, cards.hd)
                lg = forward_subset_recon(cards, tids, mem, G, layer)
            else:
                lg = forward_multilayer_recon(cards, tids, models, G)
            ppl, acc, _ = ppl_acc(lg, tids)
            item = {"set": label, "slice": si, "full_ppl": ppl_f, "full_acc": acc_f,
                    "ppl": ppl, "acc": acc, "delta_pct": 100 * (ppl / ppl_f - 1)}
            res.append(item)
            print(f"[eval {label}#{si}] full={ppl_f:.4f} recon={ppl:.4f} delta={item['delta_pct']:+.2f}%", flush=True)
    deltas = [r["delta_pct"] for r in res]
    summary = {"n_slices": len(res), "delta_mean": sum(deltas) / len(deltas),
               "delta_min": min(deltas), "delta_max": max(deltas)}
    return res, summary


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--text", default="data/corpus_wiki2m.txt")
    ap.add_argument("--eval-text", default="")
    ap.add_argument("--mode", choices=["single", "compose"], default="single")
    ap.add_argument("--layers", default="0")
    ap.add_argument("--cs", type=int, default=4)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--train-start", type=int, default=8192)
    ap.add_argument("--train-tokens", type=int, default=1_900_000)
    ap.add_argument("--collect-tokens", type=int, default=320_000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--test-starts", default="0,2048,4096")
    ap.add_argument("--eval-test-starts", default="0,3072")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--v-from-k", action="store_true", help="LowRAM 风格：V=K_hat@W + 残差卡")
    ap.add_argument("--heal-steps", type=int, default=0, help="healing 蒸馏步数（0=关）")
    ap.add_argument("--heal-T", type=int, default=256)
    ap.add_argument("--heal-lr", type=float, default=3e-4)
    ap.add_argument("--heal-log-every", type=int, default=50)
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.manual_seed(2027)
    dev = torch.device(args.device)
    torch.set_num_threads(args.threads)

    t_all = time.time()
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    print(f"[data] {args.text}: {len(ids)} tokens", flush=True)

    cards = Cards(args.cards, device=args.device, dtype=torch.float32)
    nkv, hd, G = cards.nkv, cards.hd, args.G
    layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]

    # 训练数据
    models = {}
    train_info = {}
    if args.mode == "single" or set(layers) == {0}:
        for layer in layers:
            t0 = time.time()
            ids_t = torch.tensor(ids[args.train_start: args.train_start + args.train_tokens],
                                 dtype=torch.long, device=dev)
            KB, VB = build_l0_region(cards, ids_t, G)
            print(f"[data L{layer}] {KB.shape[0]} blocks ready {time.time()-t0:.1f}s", flush=True)
            m, info = train_model(KB, VB, nkv, args.cs, G, hd, args.steps, args.batch, args.lr, dev, v_from_k=args.v_from_k)
            models[layer] = m
            train_info[layer] = info
            del KB, VB
    else:
        t0 = time.time()
        ids_t = torch.tensor(ids[args.train_start: args.train_start + args.collect_tokens],
                              dtype=torch.long, device=dev)
        kv_all = collect_layer_kv(cards, ids_t, layers)
        print(f"[collect] {args.collect_tokens} tokens x {len(layers)} layers in {time.time()-t0:.1f}s", flush=True)
        for layer in layers:
            K, V = kv_all[layer]
            KB, VB = to_blocks(K, V, nkv, G, hd)
            print(f"[data L{layer}] {KB.shape[0]} blocks", flush=True)
            m, info = train_model(KB, VB, nkv, args.cs, G, hd, args.steps, args.batch, args.lr, dev, v_from_k=args.v_from_k)
            models[layer] = m
            train_info[layer] = info
            del kv_all[layer], KB, VB

    # 评估集：训练语料头部 held-out 切片 (+ 可选第二语料)
    eval_sets = []
    for st in [int(x) for x in args.test_starts.split(",") if x.strip() != ""]:
        eval_sets.append((f"main@{st}", [ids[st: st + args.T_test]]))
    if args.eval_text:
        ids2 = tok.encode(Path(args.eval_text).read_text(encoding="utf-8")).ids
        for st in [int(x) for x in args.eval_test_starts.split(",") if x.strip() != ""]:
            eval_sets.append((f"eval@{st}", [ids2[st: st + args.T_test]]))

    heal_info = {}
    if args.heal_steps > 0:
        print(f"\n[heal] steps={args.heal_steps} T={args.heal_T} lr={args.heal_lr}", flush=True)
        hs = max(0, args.train_start)
        he = args.train_start + args.train_tokens if args.mode == "single" else args.train_start + args.collect_tokens
        he = min(he, len(ids))
        ids_h = torch.tensor(ids[hs:he], dtype=torch.long, device=dev)
        models, heal_info = heal_train(models, cards, ids_h, G, args.heal_steps, args.heal_T,
                                       args.heal_lr, dev, log_every=args.heal_log_every)

    print(f"\n[eval] mode={args.mode} layers={sorted(models.keys())} c={args.cs}", flush=True)
    res, summary = eval_slices(cards, tok, models, G, eval_sets, dev)
    print(f"[summary] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    out = {"config": vars(args), "train_info": {str(k): v for k, v in train_info.items()}, "heal_info": heal_info,
           "results": res, "summary": summary}
    outp = args.out or f"runs/v4_{'compose' if args.mode=='compose' else 'single'}_L{'-'.join(map(str, sorted(models.keys())))}_c{args.cs}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {outp}", flush=True)
    print(f"[result] {json.dumps({'mode': args.mode, 'layers': sorted(models.keys()), 'c': args.cs, **summary}, ensure_ascii=False)}", flush=True)

    if args.save_ckpt:
        ckp = Path(outp).parent / "checkpoints" / (Path(outp).stem + ".pt")
        ckp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({str(l): m.state_dict() for l, m in models.items()}, ckp)
        print(f"[ckpt] {ckp}", flush=True)
    print(f"[wall] {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
