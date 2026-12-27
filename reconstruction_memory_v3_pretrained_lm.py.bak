# -*- coding: utf-8 -*-
"""ACN-R v3：把预训练小 LM 当“记忆重建器”（骨架 -> soft prefix -> 重建块 token）。

和 v2 的区别：v2 的 token LM 是从零训的 0.8M 小模型（13.9k 语料上过拟合，测试 token 准确率 2.4-3.6%）；
v3 换成一个预训练好的小模型（Qwen2.5-0.5B，权重冻结），只训练：
  - 主模型 layer-0 块 K/V 的 pooling encoder（同 v2 的 SkeletonEncoder）
  - 骨架卡 -> LM soft prefix 的线性投影（每张卡投影成 d_model 维的一个软 token）

回忆流程：主模型旧块的 L0 K/V -> c 张骨架卡 -> 投影成 P 个 soft prefix token -> 冻结小 LM
以 teacher-forcing 方式重建该块 16 个 token -> 用这些 token 重算 L0 K/V -> 其余 27 层精确 -> PPL。

相关论文（arXiv）：
  - Learning to Compress Prompts with Gist Tokens, 2304.08467
  - In-context Autoencoder for Context Compression (ICAE), 2307.06945
  - xRAG: Extreme Context Compression with One Token, 2405.13792
  - Adapting Language Models to Compress Contexts (AutoCompressor), 2305.14788
  - UniGist, 2509.15763
  - Gist token 综述: 2412.17483
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from acn_infer_v2 import Cards
from summary_card_all_layers_probe import ppl_acc
from reconstruction_memory_probe import forward_subset_recon
from reconstruction_memory_v2_tokenlm import SkeletonEncoder, FixedMem, l0_kv


class LoRALinear(nn.Module):
    """冻结线性层 + 低秩旁路（LoRA）；论文里 Gist/AutoCompressor 都用的是微调 LM。"""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x):
        y = self.base(x)
        h = x @ self.A.T
        if self.dropout is not None:
            h = self.dropout(h)
        return y + self.scale * (h @ self.B.T)


def apply_lora(lm, r=8, alpha=16.0, targets=("q_proj", "k_proj", "v_proj", "o_proj"), mlp_targets=()):
    """把 lm.model.layers[*] 的 attention（及可选 MLP）线性层替换成 LoRA 版，返回可训参数列表。
    顺序：每层先 attention targets（q,k,v,o），后 mlp_targets（gate,up,down）——save/load ckpt 依赖这个顺序。"""
    params = []
    for layer in lm.model.layers:
        for name in targets:
            mod = getattr(layer.self_attn, name, None)
            if mod is None:
                continue
            wrapped = LoRALinear(mod, r, alpha)
            setattr(layer.self_attn, name, wrapped)
            params += [wrapped.A, wrapped.B]
        for name in mlp_targets:
            mod = getattr(layer.mlp, name, None)
            if mod is None:
                continue
            wrapped = LoRALinear(mod, r, alpha)
            setattr(layer.mlp, name, wrapped)
            params += [wrapped.A, wrapped.B]
    return params


class PrefixEncoder(nn.Module):
    """骨架卡 -> soft prefix tokens。qbits<32 时对骨架卡做 int 假量化（可叠在 int4/int8 存储上）。"""

    def __init__(self, nkv, c, hd, d_model, G=16, qbits=32):
        super().__init__()
        self.nkv, self.c, self.hd = nkv, c, hd
        self.qbits = qbits
        self.enc = SkeletonEncoder(nkv, c, hd)
        self.proj = nn.Linear(hd, d_model)
        # 并行解码用的 G 个“位置查询”（不含任何 token 信息，避免泄漏）
        self.queries = nn.Parameter(torch.randn(G, d_model) * 0.02)

    def forward(self, kb, vb):
        # kb,vb [B,nkv,G,hd]
        ks, vs = self.enc.pool(kb, vb)                 # [B,nkv,c,hd]
        mem = torch.cat([ks, vs], dim=2)               # [B,nkv,2c,hd]
        B = kb.shape[0]
        mem = mem.reshape(B, self.nkv * 2 * self.c, self.hd)
        if self.qbits < 32:
            mem = fake_quant_lastdim(mem, self.qbits)  # 骨架卡假量化（STE）
        return self.proj(mem)                          # [B,P,d]


def fake_quant_lastdim(x, bits):
    """按最后一维对称 int 假量化；STE 让梯度直通。bits=4 即每 128 维一行 ≈ 64B + 2B scale。"""
    qmax = float(2 ** (bits - 1) - 1)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
    q = torch.round(x / scale).clamp(-qmax, qmax)
    y = q * scale
    return x + (y - x).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="cards15b_int8_official")
    ap.add_argument("--tokenizer", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\acn-lab\models\tokenizer_qwen2.5-1.5b\tokenizer.json")
    ap.add_argument("--text", default="data/corpus.txt")
    ap.add_argument("--small-model", default=r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\runs\ms_cache\Qwen\Qwen2.5-0.5B")
    ap.add_argument("--cs", default="2,4")
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--T-train", type=int, default=512)
    ap.add_argument("--T-test", type=int, default=1024)
    ap.add_argument("--train-start", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda（RTX 5060 需 cu128 版 PyTorch）")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--arch", choices=["ar", "par"], default="ar", help="ar=自回归 teacher-forcing；par=位置查询并行解码")
    ap.add_argument("--lora-r", type=int, default=0, help="LoRA 秩；0=冻结 LM 只训前缀投影")
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-lr", type=float, default=3e-4)
    ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--lora-mlp", action="store_true", help="LoRA 也加到 MLP gate/up/down（参数约 ×4）")
    ap.add_argument("--load-ckpt", default="", help="加载 PrefixEncoder/LoRA 权重（配合 --eval-only 做 PTQ 评测）")
    ap.add_argument("--eval-only", action="store_true", help="不训练，只加载 --load-ckpt 后评测")
    ap.add_argument("--test-start", type=int, default=0, help="测试切片起点：tokens[test_start : test_start+T_test]")
    ap.add_argument("--dump-blocks", type=int, default=0, help="打印前 N 个测试块的重建文本 vs 原文（定性检查）")
    ap.add_argument("--card-bits", type=int, default=32, help="骨架卡假量化位数（32=不量化，8/4=QAT 可叠 int8/int4 存储）")
    ap.add_argument("--save-ckpt", action="store_true", help="每 c 训练完保存 PrefixEncoder/LoRA 权重")
    ap.add_argument("--out", default="runs/reconstruction_memory_v3_pretrained.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    import psutil
    proc = psutil.Process()
    t_all = time.perf_counter(); c0 = time.process_time()

    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    vocab = sorted(set(ids))
    Vc = len(vocab)
    G = args.G
    te_ids = torch.tensor(ids[args.test_start: args.test_start + args.T_test], dtype=torch.long, device=dev)
    cards = Cards(args.cards, device=args.device, dtype=torch.float32)
    nkv, nh, hd, D = cards.nkv, cards.nh, cards.hd, cards.D
    w0 = cards.layer(0)
    # token id -> 受限词表下标（训练/测试共用）
    lut = torch.full((max(vocab) + 1,), -100, dtype=torch.long, device=dev)
    lut[torch.tensor(vocab, dtype=torch.long, device=dev)] = torch.arange(Vc, device=dev)
    vocab_t = torch.tensor(vocab, dtype=torch.long, device=dev)
    print(f"[setup] cs={args.cs} Vc={Vc} G={G} steps={args.steps} batch={args.batch} lr={args.lr} device={dev}", flush=True)

    # ---- 训练块（与 v2 同口径：25×512 切片 -> 800 块，layer-0 真 K/V + 目标 token）
    t0 = time.perf_counter()
    kb_list, vb_list, tg_list = [], [], []
    start = args.train_start
    n_slices = (len(ids) - start) // args.T_train
    for si in range(n_slices):
        s = start + si * args.T_train
        tr = torch.tensor(ids[s:s + args.T_train], dtype=torch.long, device=dev)
        _, k, v = l0_kv(cards, w0, tr)
        kb_list.append(k.reshape(nkv, args.T_train // G, G, hd).permute(1, 0, 2, 3))
        vb_list.append(v.reshape(nkv, args.T_train // G, G, hd).permute(1, 0, 2, 3))
        tg_list.append(torch.tensor(ids[s:s + args.T_train], dtype=torch.long, device=dev).reshape(args.T_train // G, G))
    KB = torch.cat(kb_list); VB = torch.cat(vb_list); TG = torch.cat(tg_list)
    TG_loc = lut[TG]                                              # [nblocks,G] 受限词表下标
    nblocks = TG.shape[0]
    print(f"[data] {n_slices} slices -> {nblocks} blocks ready {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- 测试切片的真 layer-0 K/V 与目标
    _, kte, vte = l0_kv(cards, w0, te_ids)
    nte = args.T_test // G
    kb_te = kte.reshape(nkv, nte, G, hd).permute(1, 0, 2, 3)
    vb_te = vte.reshape(nkv, nte, G, hd).permute(1, 0, 2, 3)
    tg_te = te_ids.reshape(nte, G)
    tg_te_loc = lut[te_ids].reshape(nte, G)

    # ---- 基线
    from acn_infer_v2 import forward
    t0 = time.perf_counter()
    with torch.no_grad():
        lg_full = forward(te_ids, cards, None, 1.0, 1.0)
    ppl_f, acc_f, _ = ppl_acc(lg_full, te_ids)
    t_full = time.perf_counter() - t0
    print(f"[full] PPL={ppl_f:.4f} acc={acc_f:.4f} fwd={t_full:.1f}s", flush=True)

    # ---- 小 LM（冻结）
    print(f"[lm] loading {args.small_model} ...", flush=True)
    lm = AutoModelForCausalLM.from_pretrained(args.small_model, torch_dtype=torch.float32).to(dev)
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    emb_layer = lm.model.embed_tokens
    d_model = emb_layer.weight.shape[1]
    W_sub = lm.lm_head.weight[vocab_t].detach().clone()   # [Vc,d]
    n_params_lm = sum(p.numel() for p in lm.parameters())
    lora_params = []
    if args.lora_r > 0:
        tgt = tuple(x.strip() for x in args.lora_targets.split(",") if x.strip())
        mtgt = ("gate_proj", "up_proj", "down_proj") if args.lora_mlp else ()
        lora_params = apply_lora(lm, args.lora_r, args.lora_alpha, tgt, mtgt)
        lm.to(dev)                                         # LoRA 新参数移到设备
        lora_init = [p.detach().clone() for p in lora_params]
        lora_n = sum(p.numel() for p in lora_params)
        print(f"[lm] LoRA r={args.lora_r} alpha={args.lora_alpha} targets={tgt} mlp={mtgt} params={lora_n}", flush=True)
    else:
        lora_n = 0
    print(f"[lm] loaded: d={d_model} params={n_params_lm/1e6:.1f}M vocab_sub={Vc} lora={args.lora_r}>0 -> {lora_n}", flush=True)

    res = {"config": vars(args), "test": {"full": {"ppl": ppl_f, "acc": acc_f, "fwd_s": t_full}}, "results": []}

    for c in [int(x) for x in args.cs.split(",")]:
        torch.manual_seed(1234 + c)
        penc = PrefixEncoder(nkv, c, hd, d_model, G=G, qbits=args.card_bits).to(dev)
        params_n = sum(p.numel() for p in penc.parameters())
        if lora_params:
            with torch.no_grad():
                for p, s in zip(lora_params, lora_init):
                    p.copy_(s)
            groups = [{"params": list(penc.parameters()), "lr": args.lr},
                      {"params": lora_params, "lr": args.lora_lr}]
        else:
            groups = [{"params": list(penc.parameters()), "lr": args.lr}]
        opt = torch.optim.Adam(groups)
        P = nkv * 2 * c
        total_trainable = params_n + lora_n
        print(f"\n[c={c}] P={P} trainable_params={total_trainable} (prefix={params_n} lora={lora_n})", flush=True)

        if args.load_ckpt:
            ck = torch.load(args.load_ckpt, map_location="cpu", weights_only=True)
            if int(ck.get("c", c)) != c:
                raise SystemExit(f"ckpt c={ck.get('c')} != --cs {c}")
            incompat = penc.load_state_dict(ck["prefix"], strict=True)
            if lora_params and ck.get("lora"):
                with torch.no_grad():
                    for p, t in zip(lora_params, ck["lora"]):
                        p.copy_(t.to(dev))
            elif args.lora_r > 0 and not ck.get("lora"):
                print("[ckpt] WARN: ckpt has no lora tensors", flush=True)
            print(f"[ckpt] loaded {args.load_ckpt}", flush=True)

        t1 = time.perf_counter()
        for step in range(0 if args.eval_only else args.steps):
            idx = torch.randint(0, nblocks, (args.batch,), device=dev)
            kb, vb, tg = KB[idx], VB[idx], TG[idx]
            tgt_loc = TG_loc[idx]                                      # [B,G] 受限词表下标
            prefix = penc(kb, vb)                                     # [B,P,d]
            if args.arch == "par":
                q = penc.queries.unsqueeze(0).expand(args.batch, G, -1)
                inp = torch.cat([prefix, q], dim=1)                    # [B,P+G,d]
                out = lm.model(inputs_embeds=inp, use_cache=False)
                h = out.last_hidden_state[:, P:P + G, :]               # [B,G,d]
            else:
                t_in = tg[:, :-1]                                      # [B,G-1] 真 token id
                emb = emb_layer(t_in)                                  # [B,G-1,d]
                inp = torch.cat([prefix, emb], dim=1)                  # [B,P+G-1,d]
                out = lm.model(inputs_embeds=inp, use_cache=False)
                h = out.last_hidden_state[:, P - 1:P + G - 1, :]       # [B,G,d]
            logits = h @ W_sub.T                                       # [B,G,Vc]
            loss = F.cross_entropy(logits.reshape(-1, Vc), tgt_loc.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 25 == 0 or step == args.steps - 1:
                with torch.no_grad():
                    acc = (logits.argmax(-1) == tgt_loc).float().mean().item()
                print(f"  [c={c} step {step}] ce={loss.item():.4f} tf_acc={acc:.3f} elapsed={time.perf_counter()-t1:.1f}s", flush=True)
        train_s = time.perf_counter() - t1

        if args.save_ckpt:
            ckdir = Path(args.out).parent / "checkpoints"
            ckdir.mkdir(parents=True, exist_ok=True)
            ck = {"c": c, "P": P, "arch": args.arch, "lora_r": args.lora_r,
                  "card_bits": args.card_bits, "prefix": penc.state_dict()}
            if lora_params:
                ck["lora"] = [p.detach().clone() for p in lora_params]
            ckpath = ckdir / (Path(args.out).stem + f"_c{c}.pt")
            torch.save(ck, ckpath)
            print(f"[ckpt] saved {ckpath}", flush=True)

        # ---- teacher-forced 测试
        penc.eval()
        with torch.no_grad():
            accs = []; total = 0
            ce_sum = 0.0; ce_n = 0
            for i in range(0, nte, 16):
                kb = kb_te[i:i + 16]; vb = vb_te[i:i + 16]; tg = tg_te[i:i + 16]
                prefix = penc(kb, vb)
                if args.arch == "par":
                    q = penc.queries.unsqueeze(0).expand(prefix.shape[0], G, -1)
                    inp = torch.cat([prefix, q], dim=1)
                    h = lm.model(inputs_embeds=inp, use_cache=False).last_hidden_state[:, P:P + G, :]
                else:
                    emb = emb_layer(tg[:, :-1])
                    inp = torch.cat([prefix, emb], dim=1)
                    h = lm.model(inputs_embeds=inp, use_cache=False).last_hidden_state[:, P - 1:P + G - 1, :]
                logits = h @ W_sub.T
                tgt = tg_te_loc[i:i + 16]
                acc = (logits.argmax(-1) == tgt).float().mean().item()
                accs.append(acc); total += 1
                ce_sum += F.cross_entropy(logits.reshape(-1, Vc), tgt.reshape(-1), reduction="sum").item()
                ce_n += tgt.numel()
            tf_acc = sum(accs) / len(accs)
            tf_ce = ce_sum / ce_n
            print(f"[c={c}] teacher-forced test acc = {tf_acc:.3f} ce = {tf_ce:.4f}", flush=True)

            gen_loc = None
            if not args.skip_gen:
                t2 = time.perf_counter()
                outs = []
                for i in range(0, nte, 16):
                    prefix = penc(kb_te[i:i + 16], vb_te[i:i + 16])
                    B = prefix.shape[0]
                    if args.arch == "par":
                        q = penc.queries.unsqueeze(0).expand(B, G, -1)
                        inp = torch.cat([prefix, q], dim=1)
                        h = lm.model(inputs_embeds=inp, use_cache=False).last_hidden_state[:, P:P + G, :]
                        outs.append((h @ W_sub.T).argmax(-1))
                        continue
                    seq = []
                    for g in range(G):
                        if seq:
                            emb = emb_layer(torch.stack(seq, dim=1))
                            inp = torch.cat([prefix, emb], dim=1)
                        else:
                            inp = prefix
                        h = lm.model(inputs_embeds=inp, use_cache=False).last_hidden_state[:, -1, :]
                        logits = h @ W_sub.T
                        seq.append(logits.argmax(-1))
                    outs.append(torch.stack(seq, dim=1))
                gen_loc = torch.cat(outs, dim=0)                         # [nte,G] local
                tok_acc = (gen_loc == tg_te_loc).float().mean().item()
                gen_s = time.perf_counter() - t2
                print(f"[c={c}] greedy token acc = {tok_acc:.3f} gen={gen_s:.1f}s", flush=True)
                if args.dump_blocks > 0:
                    for bi in range(min(args.dump_blocks, nte)):
                        gids = tg_te[bi].tolist()
                        rids = [vocab[j] for j in gen_loc[bi].tolist()]
                        print(f"[dump {bi}] GOLD: {tok.decode(gids)!r}", flush=True)
                        print(f"[dump {bi}] RECO: {tok.decode(rids)!r}", flush=True)
                gen_global = vocab_t[gen_loc.reshape(-1)]
                _, khat, vhat = l0_kv(cards, w0, gen_global)
                t3 = time.perf_counter()
                lg = forward_subset_recon(cards, te_ids, FixedMem(khat, vhat), G, 0)
                ppl, acc, _ = ppl_acc(lg, te_ids)
                item = {"c": c, "P": P, "trainable_params": total_trainable, "prefix_params": params_n,
                        "lora_params": lora_n, "lora_r": args.lora_r, "train_s": train_s,
                        "tf_acc": tf_acc, "tf_ce": tf_ce, "token_acc": tok_acc, "gen_s": gen_s,
                        "ppl": ppl, "acc": acc, "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0,
                        "fwd_s": time.perf_counter() - t3}
            else:
                item = {"c": c, "P": P, "trainable_params": total_trainable, "prefix_params": params_n,
                        "lora_params": lora_n, "lora_r": args.lora_r, "train_s": train_s,
                        "tf_acc": tf_acc, "tf_ce": tf_ce}
        res["results"].append(item)
        print("[result]", json.dumps(item, ensure_ascii=False), flush=True)

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads, "device": args.device}
    if dev.type == "cuda":
        res["resource"]["cuda_max_alloc_mb"] = torch.cuda.max_memory_allocated() / 1e6
        res["resource"]["cuda_max_reserved_mb"] = torch.cuda.max_memory_reserved() / 1e6
        print(f"[resource] cuda max_alloc={torch.cuda.max_memory_allocated()/1e6:.0f} MB reserved={torch.cuda.max_memory_reserved()/1e6:.0f} MB", flush=True)
    print(f"[resource] peak RSS={peak:.0f} MB cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
    print("[baseline] full 18.7460/43.99%; bf16 18.7471/44.19%; v2 from-scratch token acc 2.4-3.6% PPL +2.18~3.59%", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
