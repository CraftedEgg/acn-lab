"""提案 B 端到端：块 SVD / 共享 PCA 压缩 K、V 后的 PPL（T=1024，官方 int8 卡片）。

配置：
  - block_svd B∈{4,8}, m∈{1..4}：每块自己的 SVD 取 top-m 重建（每块基要存 → 存储比 (m+m*hd)/(B*hd)）
    *注：块内重建用到了同块后续 token，属于非因果上限（先判断"表示本身能不能压"）。
  - shared_pca m∈{16,32,64}：每 (层, kv_head) 从校准切片学一个共享 PCA 基（d=128→m），
    逐 token 投影-重建；存储比 hd/m。校准切片与评估切片不重叠（tokens [4096,4608)）。
基线：官方 Qwen2.5-1.5B bf16 T=1024 PPL 18.7471 acc 44.19%；
      本机官方 int8 卡片 full T=1024 PPL 18.7460 acc 43.99%。
"""
from __future__ import annotations

import argparse, json, math, os, time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards


def lin(x, w, b=None):
    y = x @ w.T
    return y + b if b is not None else y


@torch.no_grad()
def forward_with_kv_hook(ids, cards, hook=None):
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if hook is not None:
            k, v = hook(l, k, v)
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
        s = (q @ k2.transpose(-1, -2)) * scale
        s = s.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(s, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    return h @ cards.head.T


def block_svd_recon(x, B, m):
    """x: [1,nkv,T,hd] -> recon same shape (last partial block stays raw)."""
    out = x.clone()
    nkv, T, hd = x.shape[1], x.shape[2], x.shape[3]
    nb = T // B
    z = x[0, :, :nb * B].reshape(nkv * nb, B, hd)
    U, S, Vh = torch.linalg.svd(z, full_matrices=False)
    rec = (U[:, :, :m] * S[:, :m].unsqueeze(-2)) @ Vh[:, :m, :]
    out[0, :, :nb * B] = rec.reshape(nkv, nb * B, hd)
    return out


def make_block_hook(B, m, sides="kv"):
    def hook(l, k, v):
        if "k" in sides:
            k = block_svd_recon(k, B, m)
        if "v" in sides:
            v = block_svd_recon(v, B, m)
        return k, v
    return hook


@torch.no_grad()
def collect_kv_for_pca(cards, ids):
    """返回每层 (k,v) 张量 [nkv,T,hd]（K 已 RoPE）用于拟合共享 PCA 基。"""
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    out = []
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        out.append((k[0].detach().clone(), v[0].detach().clone()))
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
        s = (q @ k2.transpose(-1, -2)) * scale
        s = s.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(s, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)
    return out


def fit_shared_pca(kv_cal, m):
    """kv_cal: list over layers of (K,V) each [nkv,T,hd] -> bases[l][side][head] = (mean, Vh[:m])"""
    bases = []
    for k, v in kv_cal:
        row = {}
        for side, z in (("K", k), ("V", v)):
            lst = []
            for h in range(z.shape[0]):
                x = z[h].float()  # [T,hd]
                mu = x.mean(0)
                xc = x - mu
                # SVD 取主方向（等价 PCA）
                _, _, Vh = torch.linalg.svd(xc, full_matrices=False)
                lst.append((mu, Vh[:m].clone()))  # Vh[:m] [m,hd]
            row[side] = lst
        bases.append(row)
    return bases


def make_shared_hook(bases, sides="kv"):
    def hook(l, k, v):
        row = bases[l]
        if "k" in sides:
            for h in range(k.shape[1]):
                mu, B = row["K"][h]
                z = k[0, h]  # [T,hd]
                c = (z - mu[None, :]) @ B.T  # [T,m]
                k[0, h] = c @ B + mu[None, :]
        if "v" in sides:
            for h in range(v.shape[1]):
                mu, B = row["V"][h]
                z = v[0, h]
                c = (z - mu[None, :]) @ B.T
                v[0, h] = c @ B + mu[None, :]
        return k, v
    return hook


def ppl_acc(logits, tids, W=16):
    T = tids.shape[0]
    ep = torch.arange(W, T - 1)
    lg = logits[ep].float(); tgt = tids[ep + 1]
    nll = F.cross_entropy(lg, tgt).item()
    acc = (lg.argmax(-1) == tgt).float().mean().item()
    return math.exp(nll), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--pca-cal-start", type=int, default=4096)
    ap.add_argument("--pca-cal-T", type=int, default=512)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/block_transform_e2e.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter()
    c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tids = torch.tensor(ids[:args.T], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    print(f"[setup] T={args.T}, cards loaded, wall={time.perf_counter()-t_all:.1f}s", flush=True)

    results = {}
    # calibration KV for shared PCA
    cal_ids = torch.tensor(ids[args.pca_cal_start: args.pca_cal_start + args.pca_cal_T], dtype=torch.long)
    t0 = time.perf_counter()
    kv_cal = collect_kv_for_pca(cards, cal_ids)
    print(f"[pca-cal] collected {args.pca_cal_T} tokens KV, {time.perf_counter()-t0:.1f}s", flush=True)

    configs = []
    for B in (4, 8):
        for m in (1, 2, 3, 4):
            configs.append((f"block_svd_B{B}_m{m}", "block", {"B": B, "m": m, "sides": "kv"}, None))
    pca_bases = {m: fit_shared_pca(kv_cal, m) for m in (8, 16, 32, 64)}
    for side in ("kv", "v"):
        for m in (8, 16, 32, 64):
            configs.append((f"shared_pca_{side}_m{m}", "pca", {"m": m, "sides": side}, None))

    for name, kind, p, cal in configs:
        if kind == "block":
            hook = make_block_hook(p["B"], p["m"], p["sides"])
        else:
            hook = make_shared_hook(pca_bases[p["m"]], p["sides"])
        t0 = time.perf_counter()
        logits = forward_with_kv_hook(tids, cards, hook)
        dt = time.perf_counter() - t0
        ppl, acc = ppl_acc(logits, tids)
        del logits
        results[name] = {"ppl": ppl, "acc": acc, "t": dt}
        print(f"[{name}] PPL={ppl:.4f} acc={acc:.4f} t={dt:.1f}s", flush=True)

    print(f"[resource] peak RSS={(getattr(proc.memory_info(),'peak_wset',proc.memory_info().rss))/1e6:.0f} MB, "
          f"cpu_time={time.process_time()-c0:.1f}s, wall={time.perf_counter()-t_all:.1f}s")
    print("[baseline] official bf16 T=1024 PPL 18.7471 acc 0.4419; official-int8 cards full 18.7460 / 0.4399 (doc baseline)")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args), "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
