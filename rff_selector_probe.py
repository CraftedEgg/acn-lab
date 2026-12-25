"""提案 A：RFF（随即特征）+ 闭式岭回归 的测试时选择器（L13 单层探针）。

对 Qwen2.5-1.5B（cards15b_int8_official）第 13 层 FFN：
  X = ffn_norm 之后的输入；imp = |act| * ||down_col||（oracle 重要性）
目标：recall@50% = |top-50% score ∩ top-50% imp| / 4480

对比：
  - 原版/Qwen 定义：oracle top-50% 自身，recall=1.00（这是任何选择器的上限；也是"原版权重"给出的真值）
  - cos 基线（X 与 ffn_up 行余弦）
  - 离线 MLP（runs/sel_0.5 / sel_chat_0.5）
  - RFF 闭式岭回归（r/λ 扫描；同分布与跨分布）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards


class Sel(nn.Module):
    def __init__(self, d, h, dff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, dff))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def collect_X_imp(cards: Cards, ids: list[int], layer: int = 13, chunk: int = 64):
    """把 ids 按 chunk 分块，前向到 layer 的 attention 之后，返回 X(ffn 输入) 与 oracle 重要性。"""
    Xs, Imps, Ys = [], [], []
    w_layer = cards.layer(layer)
    wg, wu, wd = w_layer["wg"], w_layer["wu"], w_layer["wd"]
    dn = wd.norm(dim=0)
    for s in range(0, len(ids) - chunk + 1, chunk):
        tids = torch.tensor(ids[s:s + chunk], dtype=torch.long)
        T = chunk
        H = cards.embed[tids].unsqueeze(0)
        pos = torch.arange(T)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scale = 1.0 / math.sqrt(cards.hd)
        for l in range(layer):
            w = cards.layer(l)
            x = cards.rms(H, w["n1"])
            q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
            k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            q, k = cards.rope(q, pos), cards.rope(k, pos)
            k2, v2 = k, v
            if cards.nkv != cards.nh:
                rep = cards.nh // cards.nkv
                k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
            sc = (q @ k2.transpose(-1, -2)) * scale
            sc = sc.masked_fill(causal[None, None], float("-inf"))
            o = (torch.softmax(sc, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
            H = H + o @ w["wo"].T
            Xf = cards.rms(H, w["n2"]).reshape(T, cards.D)
            act = F.silu(Xf @ w["wg"].T) * (Xf @ w["wu"].T)
            H = H + (act @ w["wd"].T).view(1, T, cards.D)
        # layer 13 attention only
        w = w_layer
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        k2, v2 = k, v
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k2 = k.repeat_interleave(rep, 1); v2 = v.repeat_interleave(rep, 1)
        sc = (q @ k2.transpose(-1, -2)) * scale
        sc = sc.masked_fill(causal[None, None], float("-inf"))
        o = (torch.softmax(sc, dim=-1) @ v2).transpose(1, 2).reshape(1, T, cards.D)
        H = H + o @ w["wo"].T
        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ wg.T) * (X @ wu.T)
        imp = act.abs() * dn[None, :]
        Xs.append(X); Imps.append(imp)
    return torch.cat(Xs, 0), torch.cat(Imps, 0)


def recall_at(imp: torch.Tensor, score: torch.Tensor, frac: float = 0.5) -> float:
    k = max(1, int(round(frac * imp.shape[1])))
    it = torch.topk(imp, k, dim=-1).indices
    ip = torch.topk(score, k, dim=-1).indices
    mt = torch.zeros_like(imp, dtype=torch.bool).scatter_(1, it, True)
    mp = torch.zeros_like(score, dtype=torch.bool).scatter_(1, ip, True)
    return ((mt & mp).sum(-1).float() / k).mean().item()


def fit_rff(X, imp, r: int, lam: float, seed: int = 0):
    D = X.shape[1]
    g = torch.Generator().manual_seed(seed)
    Omega = torch.randn(D, r, generator=g) / math.sqrt(D)
    b = torch.rand(r, generator=g) * (2 * math.pi)
    t0 = time.perf_counter()
    Phi = torch.cos(X @ Omega + b)
    Y = torch.log(imp + 1e-6)
    Yz = (Y - Y.mean()) / (Y.std() + 1e-8)
    A = Phi.T @ Phi + lam * torch.eye(r)
    W = torch.linalg.solve(A, Phi.T @ Yz)
    dt = time.perf_counter() - t0
    return Omega, b, W, dt


def score_rff(X, Omega, b, W):
    return torch.cos(X @ Omega + b) @ W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--doc", default="data/corpus.txt")
    ap.add_argument("--chat", default="chat_corpus.txt")
    ap.add_argument("--doc-start", type=int, default=512)
    ap.add_argument("--chat-start", type=int, default=512)
    ap.add_argument("--n-tok", type=int, default=256)  # 128 fit + 128 eval
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--rs", default="256,512,1024")
    ap.add_argument("--lams", default="1e-2,1e-3,1e-4")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/rff_selector_probe.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = Tokenizer.from_file(args.tokenizer)
    doc_ids = tok.encode(Path(args.doc).read_text(encoding="utf-8")).ids[args.doc_start: args.doc_start + args.n_tok]
    chat_ids = tok.encode(Path(args.chat).read_text(encoding="utf-8")).ids[args.chat_start: args.chat_start + args.n_tok]
    nfit = args.n_tok // 2
    cards = Cards(args.cards, device="cpu")

    print(f"[data] layer={args.layer} n_tok={args.n_tok} (fit={nfit}, eval={args.n_tok-nfit})", flush=True)
    t0 = time.time()
    Xd, Id = collect_X_imp(cards, doc_ids, args.layer, args.chunk)
    Xc, Ic = collect_X_imp(cards, chat_ids, args.layer, args.chunk)
    print(f"[data] collected X_doc={tuple(Xd.shape)} X_chat={tuple(Xc.shape)} ({time.time()-t0:.1f}s)", flush=True)

    w_layer = cards.layer(args.layer)
    wu = w_layer["wu"]

    def eval_pair(name, S, imp):
        return recall_at(imp, S, 0.5)

    res = {"config": vars(args), "oracle_original_qwen_recall": 1.0,
           "baselines": {}, "rff": {}}

    def report(key, scores, imp, note=""):
        rec = eval_pair(key, scores, imp)
        print(f"  {key:40s} recall@50% = {rec:.4f} {note}", flush=True)
        return rec

    # ------------- baselines
    with torch.no_grad():
        cos_doc_fit = F.normalize(Xd[:nfit], dim=-1)
        cos_doc_ev = F.normalize(Xd[nfit:], dim=-1)
        cos_chat_ev = F.normalize(Xc[nfit:], dim=-1)

        # cos baseline on eval sets
        S_cos_doc = F.normalize(Xd[nfit:], dim=-1) @ F.normalize(wu, dim=-1).T
        S_cos_chat = F.normalize(Xc[nfit:], dim=-1) @ F.normalize(wu, dim=-1).T
        res["baselines"]["cos_doc_eval"] = eval_pair("cos_doc_eval", S_cos_doc, Id[nfit:])
        res["baselines"]["cos_chat_eval"] = eval_pair("cos_chat_eval", S_cos_chat, Ic[nfit:])
        print(f"  cos baseline: doc-eval recall={res['baselines']['cos_doc_eval']:.4f}, chat-eval recall={res['baselines']['cos_chat_eval']:.4f}", flush=True)

    # ------------- offline MLP (doc-trained & chat-trained)
    for sel_name, sel_dir in (("mlp_doc", "runs/sel_0.5"), ("mlp_chat", "runs/sel_chat_0.5")):
        p = Path(sel_dir) / f"L{args.layer}.pt"
        if not p.exists():
            print(f"  [skip] {p} 不存在", flush=True)
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = Sel(ck["d"], ck["hidden"], ck["dff"]); net.load_state_dict(ck["sd"]); net.eval()
        with torch.no_grad():
            sd = net(Xd[nfit:]); sc = net(Xc[nfit:])
        rd = eval_pair("", sd, Id[nfit:]); rc = eval_pair("", sc, Ic[nfit:])
        res["baselines"][f"{sel_name}_doc_eval"] = rd
        res["baselines"][f"{sel_name}_chat_eval"] = rc
        print(f"  {sel_name}: doc-eval recall={rd:.4f}, chat-eval recall={rc:.4f}", flush=True)

    # ------------- RFF sweeps
    for r in [int(x) for x in args.rs.split(",")]:
        for lam in [float(x) for x in args.lams.split(",")]:
            key = f"r{r}_lam{lam}"
            # fit on doc -> eval doc, eval chat (cross)
            Om, b, W, fit_doc_s = fit_rff(Xd[:nfit], Id[:nfit], r, lam)
            rec_dd = eval_pair("", score_rff(Xd[nfit:], Om, b, W), Id[nfit:])
            rec_dc = eval_pair("", score_rff(Xc[nfit:], Om, b, W), Ic[nfit:])
            # fit on chat -> eval chat, eval doc (cross)
            Om2, b2, W2, fit_chat_s = fit_rff(Xc[:nfit], Ic[:nfit], r, lam)
            rec_cc = eval_pair("", score_rff(Xc[nfit:], Om2, b2, W2), Ic[nfit:])
            rec_cd = eval_pair("", score_rff(Xd[nfit:], Om2, b2, W2), Id[nfit:])
            res["rff"][key] = {"fit_doc_s": fit_doc_s, "fit_chat_s": fit_chat_s,
                               "doc_fit_doc_eval": rec_dd, "doc_fit_chat_eval": rec_dc,
                               "chat_fit_chat_eval": rec_cc, "chat_fit_doc_eval": rec_cd}
            print(f"  [RFF {key}] fit {fit_doc_s*1000:.0f}ms | doc→doc {rec_dd:.4f} | doc→chat {rec_dc:.4f} | "
                  f"chat→chat {rec_cc:.4f} | chat→doc {rec_cd:.4f}", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
