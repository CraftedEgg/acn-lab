"""提案 B 第一步诊断：块内 SVD 能量（V / K 的 B=4,8 块）与共享 PCA 基能量。"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from acn_infer_v2 import Cards


@torch.no_grad()
def collect_kv(cards, ids, T=512):
    tok_ids = torch.tensor(ids[:T], dtype=torch.long)
    H = cards.embed[tok_ids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    out = []
    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        out.append((k[0].detach().cpu(), v[0].detach().cpu()))  # [nkv,T,hd]
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
        sc = (q @ k2.transpose(-1, -2)) * scale
        sc = sc.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(sc, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)
    return out  # list of (K,V) each [nkv,T,hd]


def block_svd_energy(x: torch.Tensor, B: int, top=4):
    """x: [nkv, T, hd] -> 每块 SVD 能量占比（平均），返回 top1..top4 和总能量。"""
    nkv, T, hd = x.shape
    nb = T // B
    xx = x[:, :nb * B].reshape(nkv, nb, B, hd).reshape(nkv * nb, B, hd)
    s = torch.linalg.svdvals(xx)  # [nb_total, min(B,hd)]
    e = s ** 2
    tot = e.sum(-1, keepdim=True).clamp_min(1e-12)
    ef = e / tot
    cum = torch.cumsum(ef, dim=-1)
    res = {}
    for m in range(1, top + 1):
        res[m] = float(cum[:, m - 1].mean()) if m <= cum.shape[1] else 1.0
    return res


def shared_pca_energy(x: torch.Tensor, top=4):
    """x: [nkv,T,hd] -> 每 (layer,kv head) 的 token 协方差 PCA 前 m 特征能量占比（共享基）。"""
    nkv, T, hd = x.shape
    out = {m: [] for m in range(1, top + 1)}
    for h in range(nkv):
        z = x[h].float()  # [T,hd]
        z = z - z.mean(0, keepdim=True)
        cov = z.T @ z / T
        ev = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)  # ascending -> descending
        cs = torch.cumsum(ev, 0) / ev.sum().clamp_min(1e-12)
        for m in range(1, top + 1):
            out[m].append(float(cs[m - 1]))
    return {m: sum(v) / len(v) for m, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--Bs", default="4,8")
    ap.add_argument("--out", default="runs/block_transform_diag.json")
    args = ap.parse_args()
    torch.set_num_threads(12)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    t0 = time.time()
    cards = Cards(args.cards, device="cpu")
    kv = collect_kv(cards, ids, args.T)
    print(f"[collect] {len(kv)} layers, T={args.T}, {time.time()-t0:.1f}s", flush=True)

    res = {"config": vars(args), "per_layer": {}}
    Bs = [int(x) for x in args.Bs.split(",")]
    for l, (k, v) in enumerate(kv):
        row = {}
        for B in Bs:
            ev = block_svd_energy(v, B)  # top1..4 energy fraction of V blocks
            ek = block_svd_energy(k, B)
            row[f"V_B{B}"] = ev
            row[f"K_B{B}"] = ek
        pv = shared_pca_energy(v)
        pk = shared_pca_energy(k)
        row["V_sharedPCA"] = {str(m): pv[m] for m in pv}
        row["K_sharedPCA"] = {str(m): pk[m] for m in pk}
        res["per_layer"][str(l)] = row
        if l % 4 == 0 or l == len(kv) - 1:
            print(f"[L{l:02d}] V B4 top3={row['V_B4'][3]:.3f} top1={row['V_B4'][1]:.3f} | "
                  f"V B8 top3={row['V_B8'][3]:.3f} | K B4 top3={row['K_B4'][3]:.3f} | "
                  f"sharedPCA V top3={pv[3]:.3f} K top3={pk[3]:.3f}", flush=True)

    # aggregate
    def mean_over(key, m):
        vals = [res["per_layer"][str(l)][key][m] if isinstance(key, str) and key in res["per_layer"][str(l)] else None for l in range(len(kv))]
        return sum(vals) / len(vals)
    agg = {}
    for B in Bs:
        for side in ("V", "K"):
            key = f"{side}_B{B}"
            agg[key] = {f"top{m}": mean_over(key, m) if key in res["per_layer"]["0"] else None for m in (1, 2, 3, 4)}
    for side, key in (("V", "V_sharedPCA"), ("K", "K_sharedPCA")):
        agg[key] = {str(m): sum(res["per_layer"][str(l)][key][str(m)] for l in range(len(kv))) / len(kv) for m in (1, 2, 3, 4)}
    res["aggregate"] = agg
    print("\n=== aggregate (mean over layers/heads) ===")
    for k, v in agg.items():
        print(f"  {k}: " + " ".join(f"top{m}={float(v[f'top{m}'] if f'top{m}' in v else v[str(m)]):.3f}" for m in (1, 2, 3, 4)))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")
    # verdict
    v43 = agg["V_B4"]["top3"]; v83 = agg["V_B8"]["top3"]
    print(f"[verdict] V block top3 energy: B=4 {v43:.3f}, B=8 {v83:.3f}  (threshold 0.60 -> "
          f"{'PASS' if (v43 >= 0.6 and v83 >= 0.6) else 'CHECK/FAIL'})")


if __name__ == "__main__":
    main()
