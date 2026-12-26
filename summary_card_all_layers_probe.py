"""B1 全层版：28 层都装可学习 summary 卡 encoder（G=16 块，c 张卡/块；当前块 16 token 精确）。

流程：
  1) 捕获训练切片（tokens[1024:1536]，T=512）逐层 q,k,v 与全量 attention 输出（pre-Wo）；
  2) 每层单独训 SummaryEncoder（c×nkv 个可学 query，MSE 蒸馏全量 attention 输出），冻结其它一切；
  3) 在评估切片（tokens[0:1024]，T=1024）上评测整机：
       - full（官方 int8 卡片，全量 attention）vs
       - compressed_all（28 层都换压缩 attention，learned c=2）vs
       - mean_pool_all（28 层都换块均值 summary，c=1）
     记录 PPL/acc、耗时、峰值 RSS、CPU 时间。
"""
from __future__ import annotations

import argparse, json, math, os, time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import SummaryEncoder, compressed_attn, lin


def capture_layer_data(cards: Cards, tids: torch.Tensor, G: int):
    """Full forward; return list of per-layer (q,k,v,target_pre_wo [nh,T,hd])."""
    T = tids.shape[0]; D = cards.D
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    data = []
    with torch.no_grad():
        for l in range(cards.L):
            w = cards.layer(l)
            x = cards.rms(H, w["n1"])
            q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)[0]
            k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)[0]
            v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)[0]
            q, k = cards.rope(q.unsqueeze(0), pos)[0], cards.rope(k.unsqueeze(0), pos)[0]
            k2 = k.repeat_interleave(cards.nh // cards.nkv, 0) if cards.nkv != cards.nh else k
            v2 = v.repeat_interleave(cards.nh // cards.nkv, 0) if cards.nkv != cards.nh else v
            sc = (q @ k2.transpose(-1, -2)) * scale
            sc = sc.masked_fill(causal[None], float("-inf"))
            o = torch.softmax(sc, dim=-1) @ v2  # [nh,T,hd] pre-wo
            data.append((q.clone(), k.clone(), v.clone(), o.clone()))
            attn_out = o.transpose(0, 1).reshape(T, D) @ w["wo"].T  # [T,D]
            H = H + attn_out.view(1, T, D)
            X = cards.rms(H, w["n2"]).reshape(T, D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            H = H + (act @ w["wd"].T).view(1, T, D)
            cards.free_layer(l)
    return data


def train_encoders(cards: Cards, data, c: int, G: int, steps: int, lr: float):
    encs = []
    t0 = time.perf_counter()
    per_layer = []
    for l in range(cards.L):
        q, k, v, target = data[l]
        torch.manual_seed(l)
        enc = SummaryEncoder(cards.nkv, c, cards.hd)
        opt = torch.optim.Adam([enc.Q], lr=lr)
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            oc = compressed_attn(q, k, v, cards.nkv, cards.nh, G, enc=enc)  # [nh,T,hd]
            loss = F.mse_loss(oc, target)
            loss.backward(); opt.step()
        encs.append(enc)
        per_layer.append(float(loss.item()))
        if l % 4 == 0 or l == cards.L - 1:
            print(f"[train] L{l:02d} mse={loss.item():.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return encs, per_layer, time.perf_counter() - t0


@torch.no_grad()
def forward_compressed_all(cards: Cards, tids: torch.Tensor, encs, G: int, mean_pool=False):
    T = tids.shape[0]; D = cards.D
    H = cards.embed[tids].unsqueeze(0)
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
        q, k, v = q[0], k[0], v[0]
        o = compressed_attn(q, k, v, cards.nkv, cards.nh, G,
                            enc=encs[l] if (encs is not None and not mean_pool) else None,
                            mean_pool=mean_pool)
        attn_out = o.transpose(0, 1).reshape(T, D) @ w["wo"].T
        H = H + attn_out.view(1, T, D)
        X = cards.rms(H, w["n2"]).reshape(T, D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        H = H + (act @ w["wd"].T).view(1, T, D)
        cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, D)
    return h @ cards.head.T


def ppl_acc(logits, tids, W=16):
    T = tids.shape[0]
    ep = torch.arange(W, T - 1, device=tids.device)
    lg = logits[ep].float(); tgt = tids[ep + 1]
    nll = F.cross_entropy(lg, tgt).item()
    return float(torch.exp(torch.tensor(nll))), float((lg.argmax(-1) == tgt).float().mean()), ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--train-start", type=int, default=1024)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--cs", default="2")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/summary_card_all_layers.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c_t0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tr_ids = torch.tensor(ids[args.train_start: args.train_start + args.T_train], dtype=torch.long)
    te_ids = torch.tensor(ids[:args.T_test], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    print(f"[setup] train T={args.T_train} @ {args.train_start}; test T={args.T_test} @ 0; G={args.G}", flush=True)

    t0 = time.perf_counter()
    data = capture_layer_data(cards, tr_ids, args.G)
    print(f"[capture] layer data ready {time.perf_counter()-t0:.1f}s", flush=True)

    res = {"config": vars(args), "train": {}, "test": {}}

    enc_cache = {}
    for c in [int(x) for x in args.cs.split(",")]:
        encs, per_layer, dt = train_encoders(cards, data, c, args.G, args.steps, args.lr)
        enc_cache[c] = encs
        res["train"][f"c{c}"] = {"per_layer_mse": per_layer, "train_s": dt,
                                 "mean_mse": sum(per_layer) / len(per_layer),
                                 "params_per_layer": 2 * c * cards.hd}
        print(f"[train c={c}] mean_mse={sum(per_layer)/len(per_layer):.4f} time={dt:.1f}s", flush=True)

    # ---- test: full baseline
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    ppl_f, acc_f, ep = ppl_acc(lg_full, te_ids)
    print(f"[test full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)
    res["test"]["full"] = {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}

    # ---- test: compressed all layers
    for c, encs in enc_cache.items():
        t0 = time.perf_counter()
        lg = forward_compressed_all(cards, te_ids, encs, args.G)
        dt = time.perf_counter() - t0
        ppl, acc, _ = ppl_acc(lg, te_ids)
        res["test"][f"learned_c{c}_all"] = {"ppl": ppl, "acc": acc, "fwd_s": dt}
        print(f"[test learned c={c} all layers] PPL={ppl:.4f} acc={acc:.4f} fwd={dt:.1f}s", flush=True)

    # ---- test: mean-pool baseline all layers
    t0 = time.perf_counter()
    lg = forward_compressed_all(cards, te_ids, None, args.G, mean_pool=True)
    dt = time.perf_counter() - t0
    ppl_m, acc_m, _ = ppl_acc(lg, te_ids)
    res["test"]["mean_pool_all"] = {"ppl": ppl_m, "acc": acc_m, "fwd_s": dt}
    print(f"[test mean_pool all layers] PPL={ppl_m:.4f} acc={acc_m:.4f} fwd={dt:.1f}s", flush=True)

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c_t0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads}
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    print("[baseline] official bf16 T=1024 PPL 18.7471 acc 44.19% (doc); 官方 int8 cards full 同 slice ≈18.7460 / 43.99%")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
