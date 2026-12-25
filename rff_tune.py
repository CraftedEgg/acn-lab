"""RFF 选择器调参 + 离线 MLP 同台对照（L13，官方 bf16→int8 卡片）。

扫描：r ∈ {1024,2048}、λ ∈ {1e-2,1e-3}、omega 尺度 ∈ {0.5,1,2}、拟合 token 数 ∈ {128,512}；
并加载本地离线 MLP（doc / chat 语料训练的 sel_0.5 / sel_chat_0.5 的 L13.pt）作对照。
评估集：doc 语料后 512 token 与 chat 语料后 512 token（fit 用各自前 nfit 个）。
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards
from rff_selector_probe import collect_X_imp, recall_at, Sel


def fit_rff(X, imp, r, lam, om_scale=1.0, seed=0):
    D = X.shape[1]
    g = torch.Generator().manual_seed(seed)
    Omega = torch.randn(D, r, generator=g) * (om_scale / math.sqrt(D))
    b = torch.rand(r, generator=g) * (2 * math.pi)
    t0 = time.perf_counter()
    Phi = torch.cos(X @ Omega + b)
    Y = torch.log(imp + 1e-6)
    Yz = (Y - Y.mean()) / (Y.std() + 1e-8)
    A = Phi.T @ Phi + lam * torch.eye(r)
    W = torch.linalg.solve(A, Phi.T @ Yz)
    return Omega, b, W, time.perf_counter() - t0


def sc_rff(X, Om, b, W):
    return torch.cos(X @ Om + b) @ W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--doc", default="data/corpus.txt")
    ap.add_argument("--chat", default="chat_corpus.txt")
    ap.add_argument("--n-tok", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--eval-tokens", type=int, default=512)
    ap.add_argument("--mlp-doc", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-toolkit\acn-toolkit\runs\sel_0.5")
    ap.add_argument("--mlp-chat", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-toolkit\acn-toolkit\runs\sel_chat_0.5")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/rff_tune.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = Tokenizer.from_file(args.tokenizer)
    doc_ids = tok.encode(Path(args.doc).read_text(encoding="utf-8")).ids[:args.n_tok]
    chat_ids = tok.encode(Path(args.chat).read_text(encoding="utf-8")).ids[:args.n_tok]
    cards = Cards(args.cards, device="cpu")
    t0 = time.time()
    Xd, Id = collect_X_imp(cards, doc_ids, args.layer, args.chunk)
    Xc, Ic = collect_X_imp(cards, chat_ids, args.layer, args.chunk)
    n = args.n_tok
    ed, ec = n - args.eval_tokens, n - args.eval_tokens
    print(f"[data] X_doc={tuple(Xd.shape)} X_chat={tuple(Xc.shape)} ({time.time()-t0:.1f}s); eval slices [{ed}:{n}]", flush=True)

    res = {"config": vars(args), "results": {}, "mlp": {}}

    # ---- offline MLPs
    for name, d in (("mlp_doc", args.mlp_doc), ("mlp_chat", args.mlp_chat)):
        p = Path(d) / f"L{args.layer}.pt"
        if not p.exists():
            print(f"[skip] {p} not found", flush=True); continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = Sel(ck["d"], ck["hidden"], ck["dff"]); net.load_state_dict(ck["sd"]); net.eval()
        with torch.no_grad():
            sd, sc = net(Xd[ed:]), net(Xc[ec:])
        rd = recall_at(Id[ed:], sd); rc = recall_at(Ic[ec:], sc)
        res["mlp"][name] = {"doc_eval": rd, "chat_eval": rc, "ckpt": d}
        print(f"  {name}: doc_eval={rd:.4f} chat_eval={rc:.4f}  ({p})", flush=True)

    # ---- cos baseline
    with torch.no_grad():
        wu = cards.layer(args.layer)["wu"]
        S_cd = F.normalize(Xd[ed:], dim=-1) @ F.normalize(wu, dim=-1).T
        S_cc = F.normalize(Xc[ec:], dim=-1) @ F.normalize(wu, dim=-1).T
        res["cos"] = {"doc_eval": recall_at(Id[ed:], S_cd), "chat_eval": recall_at(Ic[ec:], S_cc)}
    print(f"  cos: doc_eval={res['cos']['doc_eval']:.4f} chat_eval={res['cos']['chat_eval']:.4f}", flush=True)

    # ---- RFF sweep
    best = {}
    for nfit in (128, 512):
        if nfit > n:
            continue
        for r in (1024, 2048):
            for lam in (1e-2, 1e-3):
                for om in (0.5, 1.0, 2.0):
                    key = f"nfit{nfit}_r{r}_lam{lam}_om{om}"
                    Om, b, W, td = fit_rff(Xd[:nfit], Id[:nfit], r, lam, om)
                    dd = recall_at(Id[ed:], sc_rff(Xd[ed:], Om, b, W))
                    dc = recall_at(Ic[ec:], sc_rff(Xc[ec:], Om, b, W))
                    Om2, b2, W2, tc = fit_rff(Xc[:nfit], Ic[:nfit], r, lam, om)
                    cc = recall_at(Ic[ec:], sc_rff(Xc[ec:], Om2, b2, W2))
                    cd = recall_at(Id[ed:], sc_rff(Xd[ed:], Om2, b2, W2))
                    res["results"][key] = {"doc_fit_doc": dd, "doc_fit_chat": dc, "chat_fit_chat": cc,
                                           "chat_fit_doc": cd, "fit_doc_s": td, "fit_chat_s": tc}
                    print(f"  {key}: dd={dd:.4f} dc={dc:.4f} cc={cc:.4f} cd={cd:.4f} fit={td*1000:.0f}/{tc*1000:.0f}ms", flush=True)
                    if key not in best:
                        best[key] = dd + cc + dc + cd

    top = sorted(res["results"].items(), key=lambda kv: -(kv[1]["doc_fit_doc"] + kv[1]["chat_fit_chat"]))
    print("\n[best by same-dist mean]")
    for k, v in top[:5]:
        print(f"  {k}: dd={v['doc_fit_doc']:.4f} cc={v['chat_fit_chat']:.4f} dc={v['doc_fit_chat']:.4f} cd={v['chat_fit_doc']:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
