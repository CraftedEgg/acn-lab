"""B1 端到端版：用最终 logits 的 loss（KL 对齐全量模型 / CE 硬标签）训练 summary 卡 encoder。

与 summary_card_l13_probe.py 的“逐层 MSE 蒸馏”不同：
  - 只压缩 --layers 指定的层，其余层保持精确 attention；
  - 梯度从第 --layers 中最浅一层开始，穿过其后所有精确层一直到最终 logits；
  - 更浅的层 no_grad（不保存激活），所以内存 ≈ (L - min_layer) 层的权重 + 激活。
  - 支持从逐层蒸馏得到的 encoder 初始化（--init-from）。

训练切片 tokens[1024:1536]（T=512，可调），评估切片 tokens[0:1024]（T=1024）。
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from acn_infer_v2 import Cards, forward
from summary_card_l13_probe import SummaryEncoder, compressed_attn, lin
from summary_card_all_layers_probe import ppl_acc
from summary_card_partial_scan import forward_subset


def forward_train(cards: Cards, tids: torch.Tensor, encs: dict, G: int, grad_from: int):
    """28 层前向；encs 中的层用 summary 卡压缩；l < grad_from 的层 no_grad。"""
    T = tids.shape[0]
    D = cards.D
    H = cards.embed[tids].unsqueeze(0)
    pos = torch.arange(T)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scale = 1.0 / math.sqrt(cards.hd)
    for l in range(cards.L):
        with torch.set_grad_enabled(l >= grad_from):
            w = cards.layer(l)
            x = cards.rms(H, w["n1"])
            q = lin(x, w["wq"], w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
            k = lin(x, w["wk"], w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            v = lin(x, w["wv"], w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
            q, k = cards.rope(q, pos), cards.rope(k, pos)
            if l in encs:
                o = compressed_attn(q[0], k[0], v[0], cards.nkv, cards.nh, G, enc=encs[l])
                o = o.transpose(0, 1).reshape(T, D)
            else:
                if cards.nkv != cards.nh:
                    rep = cards.nh // cards.nkv
                    k = k.repeat_interleave(rep, 1)
                    v = v.repeat_interleave(rep, 1)
                s = (q @ k.transpose(-1, -2)) * scale
                s = s.masked_fill(causal[None, None], float("-inf"))
                o = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(T, D)
            H = H + (o @ w["wo"].T).view(1, T, D)
            X = cards.rms(H, w["n2"]).reshape(T, D)
            act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
            H = H + (act @ w["wd"].T).view(1, T, D)
        cards.free_layer(l)
    h = cards.rms(H, cards.out_norm).reshape(T, D)
    return h @ cards.head.T


@torch.no_grad()
def get_teacher(cards: Cards, tr_ids: torch.Tensor, start_pos: int, cache: str):
    p = Path(cache)
    if p.exists():
        return torch.load(p, map_location="cpu")
    lg = forward(tr_ids, cards, None, 1.0, 1.0)
    ep = torch.arange(start_pos, len(tr_ids) - 1)
    t = lg[ep].half().cpu()
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(t, p)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--train-start", type=int, default=1024)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--pos-start", type=int, default=16)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--c", type=int, default=2)
    ap.add_argument("--layers", default="20", help="comma-separated compressed layers, e.g. 20 or 12,20")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--loss", choices=["kl", "ce", "mix"], default="kl")
    ap.add_argument("--kd-weight", type=float, default=0.5, help="only for --loss mix")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--init-from", default="", help="partial distill encs .pt for warm start")
    ap.add_argument("--teacher-cache", default="runs/teacher_logits_T{train}_s{train_start}.pt")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/summary_card_e2e.json")
    ap.add_argument("--log-every", type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter()
    c_t0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    tr_ids = torch.tensor(ids[args.train_start: args.train_start + args.T_train], dtype=torch.long)
    te_ids = torch.tensor(ids[:args.T_test], dtype=torch.long)
    cards = Cards(args.cards, device="cpu")
    layers = sorted(int(x) for x in args.layers.split(","))
    print(f"[setup] layers={layers} c={args.c} G={args.G} loss={args.loss} steps={args.steps} lr={args.lr} train T={args.T_train}@{args.train_start}", flush=True)

    # encoders
    encs = {}
    init = None
    if args.init_from and Path(args.init_from).exists():
        init = torch.load(args.init_from, map_location="cpu")
        print(f"[init] warm start from {args.init_from} (c={init.get('c')})", flush=True)
    for l in layers:
        torch.manual_seed(1000 + l)
        enc = SummaryEncoder(cards.nkv, args.c, cards.hd)
        if init is not None and args.c == init.get("c", args.c):
            with torch.no_grad():
                enc.Q.copy_(init["Q"][l])
            print(f"[init] layer {l} loaded from distill encoder", flush=True)
        encs[l] = enc

    res = {"config": vars(args), "train": {}, "test": {}}

    # baseline full on test
    t0 = time.perf_counter()
    lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    t_full = time.perf_counter() - t0
    ppl_f, acc_f, _ = ppl_acc(lg_full, te_ids)
    res["test"]["full"] = {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}
    print(f"[test full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    # zero-shot (before e2e) with current encoders
    if init is not None:
        enc_list = [encs.get(l) for l in range(cards.L)]
        t0 = time.perf_counter()
        lg0 = forward_subset(cards, te_ids, enc_list, args.G, layers)
        ppl0, acc0, _ = ppl_acc(lg0, te_ids)
        res["test"]["before"] = {"ppl": ppl0, "acc": acc0, "fwd_s": time.perf_counter() - t0}
        print(f"[test before] PPL={ppl0:.4f} acc={acc0:.4f} delta={(ppl0/ppl_f-1)*100:+.2f}%", flush=True)

    # loss targets
    ep = torch.arange(args.pos_start, args.T_train - 1)
    teacher = None
    if args.loss in ("kl", "mix"):
        cache = args.teacher_cache.format(train=args.T_train, train_start=args.train_start)
        t0 = time.perf_counter()
        teacher = get_teacher(cards, tr_ids, args.pos_start, cache)
        print(f"[teacher] logits cached shape={tuple(teacher.shape)} load/build={time.perf_counter()-t0:.1f}s", flush=True)

    params = [enc.Q for enc in encs.values()]
    opt = torch.optim.Adam(params, lr=args.lr)
    grad_from = min(layers)
    t_train0 = time.perf_counter()
    losses = []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        logits = forward_train(cards, tr_ids, encs, args.G, grad_from)  # [T,V]
        stu = logits[ep].float()
        tgt = tr_ids[ep + 1]
        if args.loss == "ce":
            loss = F.cross_entropy(stu, tgt)
        else:
            tea = teacher.float()
            kl = F.kl_div(F.log_softmax(stu, dim=-1), F.log_softmax(tea, dim=-1), log_target=True, reduction="batchmean")
            if args.loss == "kl":
                loss = kl
            else:
                w = args.kd_weight
                loss = (1.0 - w) * F.cross_entropy(stu, tgt) + w * kl
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        losses.append(float(loss.item()))
        if step % args.log_every == 0 or step == args.steps - 1:
            rss = proc.memory_info().rss / 1e6
            with torch.no_grad():
                p_t = float(torch.exp(F.cross_entropy(stu, tgt)).item())
            print(f"[step {step:3d}] loss={loss.item():.4f} train_ppl={p_t:.4f} elapsed={time.perf_counter()-t_train0:.1f}s rss={rss:.0f}MB", flush=True)
        del logits, stu, loss
    train_s = time.perf_counter() - t_train0
    res["train"] = {"losses": losses, "loss_first": losses[0], "loss_last": losses[-1], "train_s": train_s}
    print(f"[train done] loss {losses[0]:.4f} -> {losses[-1]:.4f} time={train_s:.1f}s", flush=True)

    # eval after e2e
    enc_list = [encs.get(l) for l in range(cards.L)]
    t0 = time.perf_counter()
    lg1 = forward_subset(cards, te_ids, enc_list, args.G, layers)
    ppl1, acc1, _ = ppl_acc(lg1, te_ids)
    res["test"]["after"] = {"ppl": ppl1, "acc": acc1, "fwd_s": time.perf_counter() - t0,
                            "delta_ppl_pct": (ppl1 / ppl_f - 1.0) * 100.0}
    print(f"[test after] PPL={ppl1:.4f} acc={acc1:.4f} delta={(ppl1/ppl_f-1)*100:+.2f}%", flush=True)

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c_t0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads}
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
