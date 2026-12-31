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

import argparse, json, math, os, sys, time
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


def mem_avail_mb():
    """返回 (可用物理内存MB, 可用提交内存MB)，供训练循环里的内存守护使用。"""
    if sys.platform == "win32":
        import ctypes
        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = _MS(); st.dwLength = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullAvailPhys / 1048576.0, st.ullAvailPageFile / 1048576.0
    import psutil
    vm = psutil.virtual_memory()
    return vm.available / 1048576.0, vm.available / 1048576.0


def _atomic_write_json(path, obj):
    """原子写 JSON；带重试，失败返回 False、绝不抛异常（遥测失败不得中断训练）。"""
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    try:
        data = json.dumps(obj, ensure_ascii=False)
    except Exception:
        return False
    for attempt in range(8):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
            return True
        except Exception:
            time.sleep(0.02 * (attempt + 1))
    return False


def _repair_metrics(path, max_step):
    """续训前整理 metrics：按 step 去重（保留最后一份）、丢弃 > max_step 的重放步、按 step 排序。失败忽略。"""
    try:
        p = Path(path)
        if not p.exists():
            return
        rows = {}
        for raw in p.read_bytes().splitlines():
            s = raw.decode("utf-8", errors="ignore").strip("\x00 \t\r\n")
            if not s:
                continue
            try:
                r = json.loads(s)
                st = int(r.get("step"))
            except Exception:
                continue
            if st <= max_step:
                rows[st] = r
        if not rows:
            return
        out = "\n".join(json.dumps(rows[k], ensure_ascii=False) for k in sorted(rows)) + "\n"
        tmp = p.with_suffix(p.suffix + ".tmp")
        for attempt in range(8):
            try:
                tmp.write_text(out, encoding="utf-8")
                os.replace(tmp, p)
                break
            except Exception:
                time.sleep(0.02 * (attempt + 1))
    except Exception:
        pass


def _append_metric(path, obj):
    try:
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        return True
    except Exception:
        return False


def _read_ctl(path):
    """读取控制文件；不存在或损坏时返回空 dict（静默忽略，不中断训练）。"""
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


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
    ap.add_argument("--min-free-mb", type=int, default=0, help="内存守护阈值(MB)：可用物理/提交内存低于它时自动把 micro-batch 减半、梯度累积保持等效 batch；0=关闭")
    ap.add_argument("--max-rss-mb", type=int, default=0, help="内存上限(MB)：进程 RSS 超过它时自动把 micro-batch 减半；0=关闭")
    ap.add_argument("--hard-min-free-mb", type=int, default=0, help="硬阈值(MB)：可用物理/提交内存低于它时存档并暂停，等内存恢复；0=关闭")
    ap.add_argument("--hard-resume-mb", type=int, default=1000, help="硬阈值暂停后的恢复阈值(MB)")
    ap.add_argument("--save-every", type=int, default=0, help="每 N 步存一次 checkpoint（需 --save-ckpt；0=仅结束时）")
    ap.add_argument("--keep-ckpts", type=int, default=3, help="--save-every 产生的历史快照最多保留几个")
    ap.add_argument("--resume", default="", help="从含 optimizer/step/rng 的 checkpoint 继续训练")
    ap.add_argument("--ctl-file", default="", help="工作台控制文件(JSON)，每步读取：threads/cpu_affinity_count/max_rss_mb/min_free_mb/pause/stop/resume_early_token/early_*")
    ap.add_argument("--status-file", default="", help="工作台状态文件(JSON)，每步写入")
    ap.add_argument("--metrics-file", default="", help="逐 step 指标 jsonl 输出路径")
    ap.add_argument("--early-stop", action="store_true", help="启用 CE 恶化自动暂停")
    ap.add_argument("--early-pct", type=float, default=0.15, help="CE 滑动均值高于历史最优多少比例算恶化")
    ap.add_argument("--early-win", type=int, default=50, help="CE 滑动窗口步数")
    ap.add_argument("--early-patience", type=int, default=3, help="连续多少次检查恶化后暂停")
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

        # ---- 续训：从含 optimizer/step/rng 的 checkpoint 继续
        start_step = 0
        resume_elapsed = 0.0
        if args.resume:
            ck = torch.load(args.resume, map_location="cpu", weights_only=False)
            if int(ck.get("c", c)) != c:
                raise SystemExit(f"resume ckpt c={ck.get('c')} != --cs {c}")
            penc.load_state_dict(ck["prefix"], strict=True)
            if lora_params and ck.get("lora"):
                with torch.no_grad():
                    for p, t in zip(lora_params, ck["lora"]):
                        p.copy_(t.to(dev))
            if ck.get("opt"):
                opt.load_state_dict(ck["opt"])
            if ck.get("rng") is not None:
                try:
                    rng = ck["rng"]
                    torch.set_rng_state(rng.cpu().to(torch.uint8) if torch.is_tensor(rng) else rng)
                except Exception as e:
                    print("[resume] WARN rng restore failed:", e, flush=True)
            start_step = int(ck.get("step", 0))
            resume_elapsed = float(ck.get("train_elapsed", 0.0))
            print(f"[resume] {args.resume} step={start_step} elapsed={resume_elapsed:.0f}s", flush=True)

        t1 = time.perf_counter()
        clock_base = resume_elapsed
        seg_start = t1

        def elapsed_now():
            return clock_base + (time.perf_counter() - seg_start)

        ctl_path = args.ctl_file
        status_path = Path(args.status_file) if args.status_file else None
        metrics_path = Path(args.metrics_file) if args.metrics_file else None
        if metrics_path:
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            _repair_metrics(metrics_path, start_step)
        ckdir = Path(args.out).parent / "checkpoints"

        st = {"state": "running", "c": c, "completed": start_step, "steps": args.steps,
              "batch": args.batch, "arch": args.arch, "lora_mlp": bool(args.lora_mlp),
              "pid": os.getpid()}

        def write_status():
            if status_path is None:
                return
            st["updated"] = time.time()
            _atomic_write_json(status_path, st)

        def save_state(completed, tag=""):
            ckdir.mkdir(parents=True, exist_ok=True)
            ck = {"c": c, "P": P, "arch": args.arch, "lora_r": args.lora_r,
                  "card_bits": args.card_bits, "prefix": penc.state_dict(),
                  "step": int(completed), "train_elapsed": float(elapsed_now()),
                  "rng": torch.get_rng_state(), "opt": opt.state_dict()}
            if lora_params:
                ck["lora"] = [p.detach().cpu().clone() for p in lora_params]
            latest = ckdir / (Path(args.out).stem + f"_c{c}.pt")
            tmp_latest = latest.with_suffix(latest.suffix + ".tmp")
            torch.save(ck, tmp_latest)
            os.replace(tmp_latest, latest)
            if tag:
                snap = ckdir / (Path(args.out).stem + f"_c{c}_{tag}.pt")
                tmp_snap = snap.with_suffix(snap.suffix + ".tmp")
                torch.save(ck, tmp_snap)
                os.replace(tmp_snap, snap)
                if args.keep_ckpts > 0:
                    snaps = sorted(ckdir.glob(Path(args.out).stem + f"_c{c}_*.pt"))
                    for old in snaps[:-args.keep_ckpts]:
                        try:
                            old.unlink()
                        except Exception:
                            pass
            print(f"[ckpt] saved {latest} completed={completed}" + (f" tag={tag}" if tag else ""), flush=True)
            return latest

        def wait_while(cond, new_state):
            """暂停等待：每秒读一次控制文件；返回 'resume' 或 'stop'。等待期间不计入耗时。"""
            nonlocal clock_base, seg_start
            clock_base = clock_base + (time.perf_counter() - seg_start)
            st["state"] = new_state
            st["active_s"] = clock_base
            write_status()
            while True:
                time.sleep(1.0)
                c2 = _read_ctl(ctl_path)
                if c2.get("stop"):
                    return "stop"
                if not cond(c2):
                    seg_start = time.perf_counter()
                    return "resume"

        es = {"enabled": bool(args.early_stop), "pct": args.early_pct,
              "win": max(5, args.early_win), "patience": max(1, args.early_patience)}
        ce_hist = []
        best_ce = None
        bad_checks = 0
        stop_now = False
        if not args.eval_only:
            micro = args.batch
            completed = start_step
            session_start_elapsed = elapsed_now()
            write_status()
            for step in range(start_step, args.steps):
                ctl = _read_ctl(ctl_path)
                if ctl:
                    if ctl.get("threads"):
                        nt = max(1, int(ctl["threads"]))
                        if nt != torch.get_num_threads():
                            torch.set_num_threads(nt)
                            print(f"[ctl] torch threads -> {nt}", flush=True)
                    if "cpu_affinity_count" in ctl:
                        try:
                            import psutil as _ps
                            n = int(ctl.get("cpu_affinity_count") or 0)
                            allc = list(range(_ps.cpu_count() or 1))
                            want = allc[:max(1, min(n, len(allc)))] if n > 0 else allc
                            pcur = _ps.Process().cpu_affinity()
                            if sorted(pcur) != want:
                                _ps.Process().cpu_affinity(want)
                                print(f"[ctl] cpu affinity -> {len(want)} cores", flush=True)
                        except Exception as e:
                            print("[ctl] affinity err:", e, flush=True)
                    if "max_rss_mb" in ctl:
                        args.max_rss_mb = int(ctl.get("max_rss_mb") or 0)
                    if "min_free_mb" in ctl:
                        args.min_free_mb = int(ctl.get("min_free_mb") or 0)
                    if "hard_min_free_mb" in ctl:
                        args.hard_min_free_mb = int(ctl.get("hard_min_free_mb") or 0)
                    if "hard_resume_mb" in ctl:
                        args.hard_resume_mb = int(ctl.get("hard_resume_mb") or 1000)
                    if "early_stop_enabled" in ctl:
                        es["enabled"] = bool(ctl.get("early_stop_enabled"))
                    if "early_pct" in ctl:
                        es["pct"] = float(ctl.get("early_pct"))
                    if "early_win" in ctl:
                        es["win"] = max(5, int(ctl.get("early_win")))
                    if "early_patience" in ctl:
                        es["patience"] = max(1, int(ctl.get("early_patience")))
                if ctl.get("stop"):
                    save_state(step, tag=f"{step:06d}")
                    st["state"] = "stopped"
                    write_status()
                    print(f"[ctl] stop requested at completed={step}", flush=True)
                    stop_now = True
                    break
                if ctl.get("pause"):
                    save_state(step, tag=f"{step:06d}")
                    print(f"[ctl] paused at completed={step}", flush=True)
                    r = wait_while(lambda x: bool(x.get("pause")), "paused")
                    if r == "stop":
                        st["state"] = "stopped"
                        write_status()
                        print("[ctl] stop while paused", flush=True)
                        stop_now = True
                        break
                    print("[ctl] resumed", flush=True)
                    st["state"] = "running"
                    write_status()

                # ---- 内存守护：每步开始前测一次，按阈值缩/放 micro-batch
                rss_mb = proc.memory_info().rss / 1e6
                mem_phys = mem_commit = None
                if args.min_free_mb > 0 or args.max_rss_mb > 0 or args.hard_min_free_mb > 0:
                    mem_phys, mem_commit = mem_avail_mb()
                if (args.hard_min_free_mb > 0 and mem_phys is not None
                        and min(mem_phys, mem_commit) < args.hard_min_free_mb):
                    save_state(completed, tag=f"{completed:06d}")
                    print(f"[mem-pause] free phys={mem_phys:.0f} commit={mem_commit:.0f} < hard {args.hard_min_free_mb}; paused until >= {args.hard_resume_mb}", flush=True)
                    r = wait_while(lambda x: min(mem_avail_mb()) < args.hard_resume_mb, "paused_mem")
                    if r == "stop":
                        st["state"] = "stopped"
                        write_status()
                        stop_now = True
                        break
                    mem_phys, mem_commit = mem_avail_mb()
                    rss_mb = proc.memory_info().rss / 1e6
                    print(f"[mem-pause] resumed: free phys={mem_phys:.0f} commit={mem_commit:.0f}", flush=True)
                    st["state"] = "running"
                    write_status()
                need_shrink = None
                if args.max_rss_mb > 0 and rss_mb > args.max_rss_mb and micro > 1:
                    need_shrink = f"rss={rss_mb:.0f}>{args.max_rss_mb}"
                if args.min_free_mb > 0 and min(mem_phys, mem_commit) < args.min_free_mb and micro > 1:
                    need_shrink = f"free phys={mem_phys:.0f} commit={mem_commit:.0f}<{args.min_free_mb}"
                if need_shrink:
                    micro = max(1, micro // 2)
                    import gc; gc.collect()
                    print(f"  [mem-guard] {need_shrink} -> micro_batch={micro} (effective {args.batch})", flush=True)
                elif (micro < args.batch and args.min_free_mb > 0
                      and min(mem_phys, mem_commit) > args.min_free_mb + 800
                      and (args.max_rss_mb <= 0 or rss_mb < args.max_rss_mb - 300)):
                    micro = min(args.batch, micro * 2)
                    print(f"  [mem-guard] rss={rss_mb:.0f}MB -> micro_batch={micro}", flush=True)

                idx = torch.randint(0, nblocks, (args.batch,), device=dev)
                kb, vb, tg = KB[idx], VB[idx], TG[idx]
                tgt_loc = TG_loc[idx]                                  # [B,G] 受限词表下标
                opt.zero_grad(set_to_none=True)
                ce_sum = 0.0; corr = 0; n_tok = 0
                for ci in range(0, args.batch, micro):
                    ce = min(micro, args.batch - ci)
                    kb_c, vb_c, tg_c, tgt_c = kb[ci:ci + ce], vb[ci:ci + ce], tg[ci:ci + ce], tgt_loc[ci:ci + ce]
                    prefix = penc(kb_c, vb_c)                          # [ce,P,d]
                    if args.arch == "par":
                        q = penc.queries.unsqueeze(0).expand(ce, G, -1)
                        inp = torch.cat([prefix, q], dim=1)            # [ce,P+G,d]
                        out = lm.model(inputs_embeds=inp, use_cache=False)
                        h = out.last_hidden_state[:, P:P + G, :]       # [ce,G,d]
                    else:
                        t_in = tg_c[:, :-1]                            # [ce,G-1] 真 token id
                        emb = emb_layer(t_in)                          # [ce,G-1,d]
                        inp = torch.cat([prefix, emb], dim=1)          # [ce,P+G-1,d]
                        out = lm.model(inputs_embeds=inp, use_cache=False)
                        h = out.last_hidden_state[:, P - 1:P + G - 1, :]  # [ce,G,d]
                    logits = h @ W_sub.T                               # [ce,G,Vc]
                    loss = F.cross_entropy(logits.reshape(-1, Vc), tgt_c.reshape(-1), reduction="sum") / (args.batch * G)
                    loss.backward()
                    ce_sum += loss.item()
                    with torch.no_grad():
                        corr += (logits.argmax(-1) == tgt_c).sum().item()
                        n_tok += tgt_c.numel()
                    del prefix, inp, out, h, logits, loss
                opt.step()
                completed = step + 1
                acc_val = corr / max(1, n_tok)
                if step % 25 == 0 or step == args.steps - 1:
                    memtxt = f" avail={mem_phys:.0f}MB" if mem_phys is not None else ""
                    print(f"  [c={c} step {step}] ce={ce_sum:.4f} tf_acc={acc_val:.3f}" + (f" micro={micro}" if micro != args.batch else "") + f"{memtxt} elapsed={time.perf_counter()-t1:.1f}s", flush=True)

                active = elapsed_now()
                rate = (active - session_start_elapsed) / max(1, completed - start_step)
                st.update({"state": "running", "completed": completed, "step_last": step,
                           "ce": ce_sum, "tf_acc": acc_val, "micro": micro, "rss_mb": rss_mb,
                           "avail_phys_mb": mem_phys, "avail_commit_mb": mem_commit,
                           "threads": torch.get_num_threads(), "active_s": active,
                           "avg_s_per_step": rate,
                           "eta_s": max(0.0, (args.steps - completed) * rate),
                           "es_enabled": es["enabled"], "es_best": best_ce, "es_bad": bad_checks})
                write_status()
                if metrics_path:
                    _append_metric(metrics_path, {
                        "step": completed, "ce": ce_sum, "tf_acc": acc_val,
                        "micro": micro, "rss_mb": rss_mb,
                        "avail_mb": (min(mem_phys, mem_commit) if mem_phys is not None else None),
                        "t": active})

                # ---- 恶化自动暂停（CE 滑动均值高于历史最优 (1+pct) 连续 patience 次）
                if es["enabled"]:
                    ce_hist.append(ce_sum)
                    keep = max(es["win"] * 4, 50)
                    if len(ce_hist) > keep:
                        del ce_hist[:len(ce_hist) - keep]
                    if len(ce_hist) >= es["win"] and (completed % max(1, es["win"] // 2) == 0):
                        cur = sum(ce_hist[-es["win"]:]) / es["win"]
                        if best_ce is None or cur < best_ce:
                            best_ce = cur; bad_checks = 0
                        elif cur > best_ce * (1.0 + es["pct"]):
                            bad_checks += 1
                        else:
                            bad_checks = 0
                        st["es_best"] = best_ce; st["es_bad"] = bad_checks
                        if bad_checks >= es["patience"]:
                            save_state(completed, tag=f"{completed:06d}")
                            tok = _read_ctl(ctl_path).get("early_resume_token", 0)
                            st.update({"state": "paused_earlystop",
                                       "es_cur": cur, "es_best": best_ce, "es_bad": bad_checks})
                            print(f"[early-stop] window_ce={cur:.4f} best={best_ce:.4f} pct={es['pct']:.2f} bad={bad_checks} at completed={completed}; paused", flush=True)
                            r = wait_while(lambda x: x.get("early_resume_token", 0) == tok, "paused_earlystop")
                            if r == "stop":
                                st["state"] = "stopped"
                                write_status()
                                print("[ctl] stop during early-stop pause", flush=True)
                                stop_now = True
                                break
                            ce_hist = []; best_ce = None; bad_checks = 0
                            st["state"] = "running"; st["es_best"] = None; st["es_bad"] = 0
                            write_status()
                            print("[early-stop] resumed; baseline reset to current level", flush=True)

                # ---- 周期存档
                if args.save_ckpt and args.save_every > 0 and completed % args.save_every == 0 and completed != args.steps:
                    save_state(completed, tag=f"{completed:06d}")

            train_s = time.perf_counter() - t1
            if stop_now:
                break
            st.update({"state": "evaluating", "completed": args.steps})
            write_status()
            if args.save_ckpt:
                save_state(args.steps, tag=f"{args.steps:06d}")
        else:
            train_s = 0.0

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
                        "active_s": float(elapsed_now()),
                        "tf_acc": tf_acc, "tf_ce": tf_ce, "token_acc": tok_acc, "gen_s": gen_s,
                        "ppl": ppl, "acc": acc, "delta_ppl_pct": (ppl / ppl_f - 1) * 100.0,
                        "fwd_s": time.perf_counter() - t3}
            else:
                item = {"c": c, "P": P, "trainable_params": total_trainable, "prefix_params": params_n,
                        "lora_params": lora_n, "lora_r": args.lora_r, "train_s": train_s,
                        "active_s": float(elapsed_now()),
                        "tf_acc": tf_acc, "tf_ce": tf_ce}
        res["results"].append(item)
        print("[result]", json.dumps(item, ensure_ascii=False), flush=True)
        st.update({"state": "finished", "result": item})
        write_status()

    peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    cpu = time.process_time() - c0
    wall = time.perf_counter() - t_all
    res["resource"] = {"peak_rss_mb": peak, "cpu_s": cpu, "wall_s": wall, "threads": args.threads, "device": args.device}
    try:
        res["resource"]["active_s"] = float(elapsed_now())
    except Exception:
        pass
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
