"""ACN 卡片推理引擎：加载 export_cards.py 导出的卡片库 + 训练好的选择器，生成文本。

这是"稀疏 FFN 版"的推理：attention 保持原样，FFN 每步只算选择器挑中的 top-f 神经元。

用法：
    python acn_infer.py --cards cards/ --prompt "你好" --max-new 32
    python acn_infer.py --cards cards/ --sel-dir runs/sel_0.5 --sparsity 0.5 --device cuda
"""
from __future__ import annotations

import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


class Sel(nn.Module):
    """与训练时一致的小 MLP 选择器。"""
    def __init__(self, d, h, dff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, dff))

    def forward(self, x):
        return self.net(x)


def _deq(arr, scales, key, dtype):
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if arr.dtype == np.int8:
        sk = f"{key}_scale" if f"{key}_scale" in scales else "scale"
        s = torch.from_numpy(np.ascontiguousarray(scales[sk])).to(torch.float32)
        t = t.to(torch.float32) * s
    return t.to(dtype)


class Cards:
    def __init__(self, path, device="cpu", dtype=None):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.device = device
        self.dtype = dtype or (torch.float16 if device != "cpu" else torch.float32)
        m = self.meta
        self.D, self.dff, self.L = m["d"], m["d_ff"], m["n_layers"]
        self.nh, self.nkv, self.hd = m["n_heads"], m["n_kv_heads"], m["head_dim"]
        self.eps, self.theta = m["eps"], m["rope_theta"]

        self.embed = self._load_matrix("embed", "embed")
        self.head = self.embed if m.get("tied_embeddings") else self._load_matrix("head", "head")
        self.out_norm = torch.from_numpy(np.load(self.path / "out_norm.npy")).to(self.dtype).to(device)
        self._cache = {}

    def _load_matrix(self, fname, key):
        arr = np.load(self.path / f"{fname}.npy", mmap_mode=None)
        sc = self.path / f"{fname}_scale.npz"
        if arr.dtype == np.int8:
            scales = dict(np.load(sc))
            return _deq(arr, scales, key, self.dtype).to(self.device)
        return torch.from_numpy(np.ascontiguousarray(arr)).to(self.dtype).to(self.device)

    def layer(self, i):
        if i in self._cache:
            return self._cache[i]
        z = np.load(self.path / f"L{i:02d}.npz")
        scales = {k: z[k] for k in z.files if k.endswith("_scale")}
        out = {}
        for k in z.files:
            if k.endswith("_scale"):
                continue
            out[k] = _deq(z[k], scales, k, self.dtype).to(self.device)
        self._cache[i] = out
        return out

    def free_layer(self, i):
        self._cache.pop(i, None)

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def rope(self, x, pos):
        hd = self.hd
        inv = 1.0 / (self.theta ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
        freqs = torch.outer(pos.to(torch.float32), inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        half = hd // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * cos[None, None] + rot * sin[None, None]


@torch.no_grad()
def forward(ids, cards, sels=None, sparsity=1.0, keep_layers=False):
    """ids: [T] long -> logits [T, V]"""
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)                      # [1,T,D]
    pos = torch.arange(T, device=H.device)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=H.device), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    kk = max(1, int(round(sparsity * cards.dff)))

    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
        s = (q @ k.transpose(-1, -2)) * scale
        s = s.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T

        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)     # [T, d_ff]
        if sels is not None and sparsity < 1.0:
            score = sels[l](X)
            thr = torch.topk(score, kk, dim=-1).values[:, -1:]
            act = act * (score >= thr)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)

        if not keep_layers:
            cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    return h @ cards.head.T


def load_selectors(sel_dir, device, dtype):
    meta = Path(sel_dir) / "L0.pt"
    if not meta.exists():
        return None
    sels = []
    for i in range(1000):
        p = Path(sel_dir) / f"L{i}.pt"
        if not p.exists():
            break
        ck = torch.load(p, map_location="cpu")
        net = Sel(ck["d"], ck["hidden"], ck["dff"])
        net.load_state_dict(ck["sd"]); net.eval()
        sels.append(net.to(device=device, dtype=dtype))
    return sels or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", required=True)
    ap.add_argument("--sel-dir", default="")
    ap.add_argument("--sparsity", type=float, default=1.0)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--prompt", default="介绍一下你自己")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cards = Cards(args.cards, device=args.device)
    tk = args.tokenizer or str(Path(args.cards).parent / "models/tokenizer_qwen2.5-7b/tokenizer.json")
    tok = Tokenizer.from_file(tk)

    sels = None
    if args.sel_dir and args.sparsity < 1.0:
        sels = load_selectors(args.sel_dir, cards.device, cards.dtype)
        print(f"[sel] {0 if sels is None else len(sels)} 个选择器, sparsity={args.sparsity}")

    ids = torch.tensor(tok.encode(args.prompt).ids, dtype=torch.long, device=cards.device)
    out = list(ids.tolist())
    t0 = time.time()
    for step in range(args.max_new):
        logits = forward(ids, cards, sels, args.sparsity)
        nxt = logits[-1]
        if args.temperature > 0:
            probs = torch.softmax(nxt / args.temperature, dim=-1)
            tid = int(torch.multinomial(probs, 1))
        else:
            tid = int(torch.argmax(nxt))
        out.append(tid)
        ids = torch.cat([ids, torch.tensor([tid], device=cards.device)])
        print(tok.decode([tid]), end="", flush=True)
        if tid in (151645, 151643):   # im_end / eos
            break
    dt = time.time() - t0
    print(f"\n\n[stats] {len(out)-len(tok.encode(args.prompt).ids)} tokens, {dt:.1f}s, "
          f"{len(out)/max(dt,1e-6):.2f} tok/s, sparsity={args.sparsity}")


if __name__ == "__main__":
    main()
