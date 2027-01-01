"""ACN 卡片推理引擎 v3：KV cache + 层权重常驻缓存（把生成从 0.4-1 tok/s 拉回可用）。

- 与 acn_infer_v2.py 的语义完全一致（已在输出上对齐），只是：
  * prefill 一次算完 prompt 并保存每层 K/V；
  * 之后每个新 token 只对 1 个位置做前向（不再整段重算）；
  * 28 层权重反量化后常驻缓存（约 5.2 GB fp32），不再每步读 npz。
- 注意：注意力 top-f 仍是「当前 token 可见的所有位置里取前 f」，
  与 v2 的 per-token 规则一致（可见数 = pos+1）。
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


class Sel(nn.Module):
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

    def preload_int8(self):
        """把所有层的 int8 原始数组读进内存（约 1.25GB），之后每层现反量化，省去每 token 的磁盘读取。"""
        self._raw = []
        for i in range(self.L):
            z = np.load(self.path / f"L{i:02d}.npz")
            self._raw.append({k: z[k] for k in z.files})

    def layer(self, i):
        if i in self._cache:
            return self._cache[i]
        raw = getattr(self, "_raw", None)
        if raw is not None:
            z = raw[i]
            keys = list(z.keys())
            scales = {k: z[k] for k in keys if k.endswith("_scale")}
            out = {}
            for k in keys:
                if k.endswith("_scale"):
                    continue
                out[k] = _deq(z[k], scales, k, self.dtype).to(self.device)
            self._cache[i] = out
            return out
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

    def rope(self, x, pos, ntk_scale=1.0, yarn_factor=1.0, yarn_mscale=None):
        """RoPE。三种模式：
          - 默认 (ntk_scale=1, yarn_factor=1)：原样
          - ntk_scale>1：NTK-aware theta 缩放（theta*scale）
          - yarn_factor>1：YaRN（NTK-by-parts 频率插值 + mscale，Qwen2.5 官方 128k 配方）
        yarn_mscale: 覆盖 mscale（None=自动 0.1*ln(f)+1；1.0=关闭缩放）
        pos: [T] float，支持 PI 压缩值。"""
        hd = self.hd
        if yarn_factor and yarn_factor > 1.0:
            factor = float(yarn_factor)
            base = self.theta
            orig_max = 32768.0
            beta_fast, beta_slow = 32.0, 1.0

            def _corr_dim(num_rot):
                return (hd * math.log(orig_max / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

            low = max(int(math.floor(_corr_dim(beta_fast))), 0)
            high = min(int(math.ceil(_corr_dim(beta_slow))), hd - 1)
            idx = torch.arange(0, hd, 2, device=x.device, dtype=torch.float32)
            inv_freq = 1.0 / (base ** (idx / hd))
            inv_interp = inv_freq / factor
            n = hd // 2
            ramp = torch.clamp(
                (torch.arange(n, device=x.device, dtype=torch.float32) - low) / max(high - low, 1e-3),
                0.0, 1.0)
            inv = (1.0 - ramp) * inv_freq + ramp * inv_interp
            mscale = 0.1 * math.log(factor) + 1.0 if yarn_mscale is None else float(yarn_mscale)
        else:
            base = self.theta * ntk_scale   # NTK: theta 变大 = 波长拉长 = 外推
            inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
            mscale = 1.0
        freqs = torch.outer(pos.to(torch.float32), inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(x.dtype) * mscale
        sin = emb.sin().to(x.dtype) * mscale
        half = hd // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * cos[None, None] + rot * sin[None, None]


def mask_attn_top_frac_last(s, frac):
    """s: [1,nh,1,N]（单 query，所有 N 个可见位置）；保留前 f 比例，其余 -inf。"""
    if frac >= 1.0:
        return s
    N = s.shape[-1]
    k = max(1, int(math.floor(frac * N)))
    sv, _ = s.topk(k, dim=-1)
    thr = sv[..., -1:]
    return s.masked_fill(s < thr, float("-inf"))


def mask_attn_top_frac_seq(s, frac):
    """s: [1,nh,T,T] 已因果掩码；每一行按可见数保留前 f 比例。"""
    if frac >= 1.0:
        return s
    T = s.shape[-1]
    counts = torch.arange(1, T + 1, device=s.device, dtype=torch.float32)
    kt = torch.clamp((counts * frac).floor().long(), min=1)
    kmax = int(kt.max().item())
    sv, _ = s.topk(kmax, dim=-1)
    gidx = (kt - 1).view(1, 1, T, 1).expand(s.shape[0], s.shape[1], T, 1)
    thr = torch.gather(sv, -1, gidx)
    return s.masked_fill(s < thr, float("-inf"))


@torch.no_grad()
def prefill(ids, cards, sels, sparsity, attn_f, kv):
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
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
        kv[l] = (k, v)
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
        s = (q @ k2.transpose(-1, -2)) * scale
        s = s.masked_fill(causal[None, None], float("-inf"))
        s = mask_attn_top_frac_seq(s, attn_f)
        o = (torch.softmax(s, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T

        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        if sels is not None and sparsity < 1.0:
            score = sels[l](X)
            thr = torch.topk(score, kk, dim=-1).values[:, -1:]
            act = act * (score >= thr)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
    h = cards.rms(H[:, -1:], cards.out_norm).reshape(1, cards.D)
    return h @ cards.head.T  # [1, V]


@torch.no_grad()
def decode_step(tid, pos_t, cards, sels, sparsity, attn_f, kv):
    H = cards.embed[tid].view(1, 1, cards.D)
    pos = torch.tensor([pos_t], device=H.device)
    scale = 1.0 / math.sqrt(cards.hd)
    kk = max(1, int(round(sparsity * cards.dff)))
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, 1, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, 1, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, 1, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        pk, pv = kv[l]
        k = torch.cat([pk, k], dim=2)   # [1,nkv,Tp+1,hd]
        v = torch.cat([pv, v], dim=2)
        kv[l] = (k, v)
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
        s = (q @ k2.transpose(-1, -2)) * scale  # [1,nh,1,Tp+1]
        s = mask_attn_top_frac_last(s, attn_f)
        o = (torch.softmax(s, dim=-1) @ v2).transpose(1, 2).reshape(1, 1, cards.D)
        H = H + o @ w["wo"].T

        X = cards.rms(H, w["n2"]).reshape(1, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        if sels is not None and sparsity < 1.0:
            score = sels[l](X)
            thr = torch.topk(score, kk, dim=-1).values[:, -1:]
            act = act * (score >= thr)
        H = H + (act @ w["wd"].T).view(1, 1, cards.D)
    h = cards.rms(H, cards.out_norm).reshape(1, cards.D)
    return h @ cards.head.T


def load_selectors(sel_dir, device, dtype):
    if not Path(sel_dir).exists():
        return None
    sels = []
    for i in range(1000):
        p = Path(sel_dir) / f"L{i}.pt"
        if not p.exists():
            break
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = Sel(ck["d"], ck["hidden"], ck["dff"])
        net.load_state_dict(ck["sd"]); net.eval()
        sels.append(net.to(device=device, dtype=dtype))
    return sels or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", required=True)
    ap.add_argument("--sel-dir", default="")
    ap.add_argument("--sparsity", type=float, default=1.0)
    ap.add_argument("--attn-f", type=float, default=1.0)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cards = Cards(args.cards, device=args.device)
    tok = Tokenizer.from_file(args.tokenizer)
    sels = load_selectors(args.sel_dir, cards.device, cards.dtype) if (args.sel_dir and args.sparsity < 1.0) else None
    print(f"[sel] {0 if sels is None else len(sels)} 选择器, sparsity={args.sparsity}, attn_f={args.attn_f}")

    prompt_ids = tok.encode(args.prompt).ids
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=cards.device)
    kv = [None] * cards.L
    t0 = time.time()
    logits = prefill(ids, cards, sels, args.sparsity, args.attn_f, kv)
    t_pre = time.time() - t0
    out = list(prompt_ids)
    nxt = logits[-1]
    for step in range(args.max_new):
        if args.temperature > 0:
            probs = torch.softmax(nxt / args.temperature, dim=-1)
            tid = int(torch.multinomial(probs, 1))
        else:
            tid = int(torch.argmax(nxt))
        out.append(tid)
        ch = tok.decode([tid])
        print(ch, end="", flush=True)
        if tid in (151645, 151643) or step == args.max_new - 1:
            break
        nxt = decode_step(tid, len(out) - 1, cards, sels, args.sparsity, args.attn_f, kv)[0]
    dt = time.time() - t0
    n_new = len(out) - len(prompt_ids)
    print(f"\n\n[stats] prefill {t_pre:.1f}s; {n_new} tokens, {dt:.1f}s total, "
          f"{n_new/max(dt,1e-6):.2f} tok/s (excl. load), sparsity={args.sparsity}, attn_f={args.attn_f}")


if __name__ == "__main__":
    main()
