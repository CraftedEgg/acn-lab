# -*- coding: utf-8 -*-
"""逐块自适应 SVD 基线（可实现的强基线）：每个块每个 kv-head 自己算 SVD 基并存储。

与 v4 全局线性 AE 的对比：
  - v4：全局共享 E/D（解码器不随块变），cards = c*hd 个 float / 块 / 头
  - SVD：每块存 A (G×r) + B (r×hd) → 每块每头 r*(G+hd) 个 float；无训练、无解码器参数
字节账（fp16）：原块 G*hd*2；SVD 块 r*(G+hd)*2 → 压缩比 = G*hd / (r*(G+hd))
  G=16,r=8: 1.78×   G=64,r=8: 5.33×   G=128,r=8: 8.0×

用法：
  py -3.12 acn_svd_baseline.py --text data/corpus.txt --start 0 --T 1024 \
      --sets "0;safe8" --G 16,64,128 --ranks 8,4
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward as full_forward
from summary_card_all_layers_probe import ppl_acc

SAFE8 = [0, 1, 9, 11, 12, 18, 21, 27]


def lin(x, w, b=None):
    y = x @ w.T
    return y + b if b is not None else y


@torch.no_grad()
def capture_kv(cards, tids, layers):
    """一次前向，抓取指定层 RoPE 后的 K/V（[nkv,T,hd]）。"""
    T = tids.shape[0]
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=H.device), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    out = {}
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if l in layers:
            out[l] = (k[0].clone(), v[0].clone())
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
    return out


def svd_recon_blocks(kv, nkv, G, rank):
    """kv: (k,v) each [nkv,T,hd] -> 逐块 SVD 截断重建 (khat,vhat)。"""
    k, v = kv
    T = k.shape[1]
    nb = T // G
    kh = torch.empty_like(k)
    vh = torch.empty_like(v)
    # 存每个块自己基的字节数（fp16）：A(G×r)+B(r×hd)
    for x, xh in ((k, kh), (v, vh)):
        for b in range(nb):
            seg = x[:, b * G:(b + 1) * G, :].float()      # [nkv,G,hd]
            U, S, Vt = torch.linalg.svd(seg, full_matrices=False)
            r = min(rank, S.shape[-1])
            approx = torch.einsum("hgr,hr,hrd->hgd", U[..., :r], S[..., :r], Vt[..., :r, :])
            xh[:, b * G:(b + 1) * G, :] = approx.to(x.dtype)
    return kh, vh


class FixedMem:
    def __init__(self, khat, vhat):
        self.khat, self.vhat = khat, vhat

    def reconstruct(self, k, v):
        return self.khat, self.vhat


@torch.no_grad()
def forward_with_mems(cards, tids, mems, G):
    """mems: {layer: FixedMem}；这些层用 recon_attn 语义（旧块重建、当前块真值）。"""
    from reconstruction_memory_probe import recon_attn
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
        if l in mems:
            o = recon_attn(q[0], k[0], v[0], mems[l], cards.nkv, cards.nh, G).transpose(0, 1).reshape(T, cards.D)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer",
                    default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--sets", default="0;safe8", help="分号分隔的层集合：'0' 或 'safe8' 或 '0,1,2'")
    ap.add_argument("--G", default="16,64,128")
    ap.add_argument("--ranks", default="8,4")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tids = torch.tensor(ids[args.start:args.start + args.T], dtype=torch.long)
    cards = Cards(args.cards, device="cpu", dtype=torch.float32)
    nkv, hd = cards.nkv, cards.hd

    layer_sets = {}
    for s in args.sets.split(";"):
        s = s.strip()
        if s == "safe8":
            layer_sets["safe8"] = SAFE8
        elif s == "all":
            layer_sets["all"] = list(range(cards.L))
        elif s:
            layer_sets[s] = [int(x) for x in s.split(",")]

    all_layers = sorted({l for ls in layer_sets.values() for l in ls})
    with torch.no_grad():
        lg_full = full_forward(tids, cards, None, 1.0, 1.0)
    ppl_f, acc_f, _ = ppl_acc(lg_full, tids)
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f}", flush=True)

    t0 = time.perf_counter()
    kv = capture_kv(cards, tids, set(all_layers))
    print(f"[capture] {len(all_layers)} layers in {time.perf_counter()-t0:.1f}s", flush=True)

    out = {"text": args.text, "start": args.start, "T": args.T, "full_ppl": ppl_f, "full_acc": acc_f,
           "results": []}
    for G in [int(x) for x in args.G.split(",")]:
        for rank in [int(x) for x in args.ranks.split(",")]:
            if G % 16:
                continue
            for name, layers in layer_sets.items():
                mems = {}
                for l in layers:
                    kh, vh = svd_recon_blocks(kv[l], nkv, G, rank)
                    mems[l] = FixedMem(kh, vh)
                with torch.no_grad():
                    lg = forward_with_mems(cards, tids, mems, G)
                ppl, acc, _ = ppl_acc(lg, tids)
                comp = G * hd / (rank * (G + hd))
                item = {"set": name, "layers": layers, "G": G, "rank": rank,
                        "bytes_per_block_per_head_fp16": rank * (G + hd) * 2,
                        "orig_bytes_fp16": G * hd * 2, "compression": comp,
                        "ppl": ppl, "acc": acc, "delta_pct": 100 * (ppl / ppl_f - 1)}
                out["results"].append(item)
                print(f"[{name:8s} G={G:3d} r={rank:2d}] comp={comp:5.2f}x ({item['bytes_per_block_per_head_fp16']:5d}B vs {item['orig_bytes_fp16']:5d}B) "
                      f"PPL={ppl:.4f} delta={item['delta_pct']:+.2f}%", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
