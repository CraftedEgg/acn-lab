"""阶段 2b：端到端把 attention 权重转成上下文卡片检索（去 softmax / top-f 阈值），量能力损失。

设置同一批 784 token（start=6000, W=16）：教师基线 acc@1=39.8%, PPL=24.77。
转换：每层每头的 attention 输出改为
  - renorm  : 保留每 token 得分前 f 的上下文位置，在选中集合内重归一化 softmax 权重
  - relu_norm: 保留前 f，权重 = max(0, score - theta_f)，再按行和归一（无 exp/softmax）
FFN、norm、embedding 保持教师原样。最终测 top1 / top5 / NLL / PPL。
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from gguf_qwen import QwenGGUF
from stage0_ffn_diag import rms_norm, rope_cache, apply_rope, lin


def lm_head_stats(m: QwenGGUF, h: torch.Tensor, seq_ids: list[int], eval_pos: torch.Tensor, topk_out=5):
    """h: [T, D] final normed hidden states; 位置 eval_pos 预测 seq_ids[pos+1]。"""
    T = h.shape[0]
    V = int(m._t["output.weight"].data.shape[0])
    topv = torch.full((T, topk_out), float("-inf"))
    topi = torch.zeros((T, topk_out), dtype=torch.long)
    logZ = torch.full((T,), float("-inf"))
    blk = 16384
    for s in range(0, V, blk):
        e = min(V, s + blk)
        W = m.rows("output.weight", np.arange(s, e, dtype=np.int64))
        lg = h @ W.T  # [T, e-s]
        bv, bi = lg.topk(topk_out, dim=1)
        candv = torch.cat([topv, bv], dim=1)
        candi = torch.cat([topi, bi + s], dim=1)
        nv, ni = candv.topk(topk_out, dim=1)
        topv, topi = nv, torch.gather(candi, 1, ni)
        logZ = torch.logaddexp(logZ, torch.logsumexp(lg, dim=1))
        del W, lg, bv, bi
    tids = torch.tensor(seq_ids, dtype=torch.long)
    targets_pos = eval_pos + 1
    target_ids = tids[targets_pos]
    # target logits via rows of output.weight
    uniq, inv = torch.unique(target_ids, return_inverse=True)
    Wt = m.rows("output.weight", uniq.numpy())
    # need h at positions eval_pos
    hl = h[eval_pos]  # [n, D]
    # map target id -> row index in uniq
    id2row = torch.full((int(target_ids.max()) + 1,), -1, dtype=torch.long)
    id2row[uniq] = torch.arange(len(uniq))
    rows = id2row[target_ids]
    tgt_logit = (hl * Wt[rows]).sum(-1)
    nll = logZ[eval_pos] - tgt_logit
    t1 = topi[eval_pos, 0]
    correct = (t1 == target_ids).float()
    top5 = (topi[eval_pos, :5] == target_ids[:, None]).any(1).float()
    return {"acc@1": float(correct.mean()), "top5": float(top5.mean()),
            "nll": float(nll.mean()), "ppl": float(torch.exp(nll.mean()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\Android Dev\Open-LLM-VTuber\models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--tokenizer", default="models/tokenizer_qwen2.5-1.5b/tokenizer.json")
    ap.add_argument("--text", default=r"C:\Users\Administrator\Downloads\RECORD..md")
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--T", type=int, default=768)
    ap.add_argument("--settings", default="renorm:0.5,renorm:0.25,renorm:0.13,relu_norm:0.25")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/stage2b_attention_e2e.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(Path(args.text).read_text(encoding="utf-8")).ids
    seq_ids = ids[args.start: args.start + args.W + args.T]
    Ls = len(seq_ids)
    T = Ls
    m = QwenGGUF(args.model)
    D = m.d
    nh, nkv, hd = m.n_heads, m.n_kv_heads, m.head_dim
    scale = 1.0 / math.sqrt(hd)

    tids = torch.tensor(seq_ids, dtype=torch.long)
    uniq, inv = torch.unique(tids, return_inverse=True)
    er = m.rows("token_embd.weight", uniq.numpy())
    H0 = er[inv].view(1, T, D).contiguous()
    del er
    cos_t, sin_t = rope_cache(T, hd, m.rope_theta)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    counts = torch.arange(1, T + 1, dtype=torch.float32)
    eval_pos = torch.arange(args.W, T - 1)

    settings = []
    for s in args.settings.split(","):
        mode, fs = s.split(":")
        settings.append((mode, float(fs)))

    out_res = {"config": vars(args), "teacher": {"acc@1": 0.3977, "top5": 0.6402, "nll": 3.2098, "ppl": 24.7739},
               "settings": {}}
    t_all = time.time()

    for mode, f in settings:
        name = f"{mode}:{f}"
        ts = time.time()
        H = H0.clone()
        kt = torch.clamp((counts * f).floor().long(), min=1)
        kmax = int(kt.max().item())
        gidx = (kt - 1).view(1, 1, T, 1).expand(1, nh, T, 1)

        for l in range(m.n_layers):
            n1 = m.tensor(f"blk.{l}.attn_norm.weight")
            wq = m.tensor(f"blk.{l}.attn_q.weight"); bq = m.tensor(f"blk.{l}.attn_q.bias")
            wk = m.tensor(f"blk.{l}.attn_k.weight"); bk = m.tensor(f"blk.{l}.attn_k.bias")
            wv = m.tensor(f"blk.{l}.attn_v.weight"); bv = m.tensor(f"blk.{l}.attn_v.bias")
            wo = m.tensor(f"blk.{l}.attn_output.weight")
            n2 = m.tensor(f"blk.{l}.ffn_norm.weight")
            wg = m.tensor(f"blk.{l}.ffn_gate.weight"); wu = m.tensor(f"blk.{l}.ffn_up.weight"); wd = m.tensor(f"blk.{l}.ffn_down.weight")

            x = rms_norm(H, n1, m.eps)
            q = lin(x, wq, bq).view(1, T, nh, hd).transpose(1, 2)
            k = lin(x, wk, bk).view(1, T, nkv, hd).transpose(1, 2)
            v = lin(x, wv, bv).view(1, T, nkv, hd).transpose(1, 2)
            q = apply_rope(q, cos_t, sin_t)
            k = apply_rope(k, cos_t, sin_t)
            if nkv != nh:
                rep = nh // nkv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            scores = (q @ k.transpose(-1, -2)) * scale
            scores = scores.masked_fill(causal[None, None], float("-inf"))
            sv, _ = scores.topk(kmax, dim=-1)
            thr = torch.gather(sv, -1, gidx)  # [1,nh,T,1]
            sel = scores >= thr

            if mode == "renorm":
                a = torch.softmax(scores.masked_fill(~sel, float("-inf")), dim=-1)
                o = a @ v
                attn = lin(o.transpose(1, 2).reshape(1, T, D), wo)
            elif mode == "relu_norm":
                w = (scores - thr).clamp_min(0.0)
                den = w.sum(-1, keepdim=True)
                w = w / den.clamp_min(1e-12)
                bad = den <= 1e-12
                if bad.any():
                    top1 = scores.argmax(-1, keepdim=True)  # [1,nh,T,1]
                    oh = torch.zeros_like(w)
                    oh.scatter_(-1, top1, 1.0)
                    w = torch.where(bad, oh, w)
                o = w @ v
                attn = lin(o.transpose(1, 2).reshape(1, T, D), wo)
            else:
                raise ValueError(mode)

            H = H + attn
            X = rms_norm(H, n2, m.eps).reshape(T, D)
            act = F.silu(X @ wg.T) * (X @ wu.T)
            H = H + (act @ wd.T).view(1, T, D)
            del n1, wq, bq, wk, bk, wv, bv, wo, n2, wg, wu, wd, x, q, k, v, scores, sv, thr, sel
            if mode == "renorm":
                del a, o, attn
            else:
                del w, o, attn
            del X, act
        outn = m.tensor("output_norm.weight")
        h = rms_norm(H, outn, m.eps).view(T, D)
        st = lm_head_stats(m, h, seq_ids, eval_pos)
        out_res["settings"][name] = st
        print(f"[{name}] acc@1={st['acc@1']*100:.1f}% top5={st['top5']*100:.1f}% "
              f"NLL={st['nll']:.3f} PPL={st['ppl']:.2f}  ({time.time()-ts:.1f}s)", flush=True)
        del H, h, outn
        gc.collect()

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out} total {time.time()-t_all:.1f}s")
    print("teacher baseline: acc@1=39.8% top5=64.0% NLL=3.210 PPL=24.77")


if __name__ == "__main__":
    main()
