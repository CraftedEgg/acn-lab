# -*- coding: utf-8 -*-
"""ACN 重建记忆（recon v3）接入模块：把训练好的 PrefixEncoder + 0.5B LoRA 接到本机卡片 Qwen 上。

训练时（reconstruction_memory_v3_pretrained_lm.py）：
    旧块 L0 K/V -> PrefixEncoder -> soft prefix -> 0.5B(LoRA) 并行解码 16 个 token -> 重算 L0 K/V -> 其余 27 层精确。

本模块做同样的推理侧重建：
    recon = ReconEngine(cards, tok, ckpt, small_model, corpus_text)
    k_hat, v_hat = recon.reconstruct_kv(ids)     # 用重建 token 重算的 L0 K/V（与训练同口径）

acn_serve.py 加 --recon-ckpt 后，prefill 的 layer-0 会换成这份重建 K/V（其余层不变）。
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from acn_infer_v2 import Cards
from reconstruction_memory_v2_tokenlm import SkeletonEncoder, l0_kv
from reconstruction_memory_v3_pretrained_lm import PrefixEncoder, apply_lora


class ReconEngine:
    """加载 v3 ckpt（PrefixEncoder + 0.5B LoRA），提供重建 token / 重建 L0 K/V。"""

    def __init__(self, cards: Cards, tok, ckpt: str, small_model: str,
                 corpus_text: str, device: str = "cpu", max_entropy: float | None = None,
                 max_repeat: float | None = None, max_run: int | None = None):
        self.cards = cards
        self.tok = tok
        self.device = torch.device(device)
        self.max_entropy = max_entropy
        self.max_repeat = max_repeat
        self.max_run = max_run
        self.last_fallback = (0, 0)
        self.ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.c = int(self.ck["c"])
        self.G = 16
        self.arch = self.ck.get("arch", "par")
        self.card_bits = int(self.ck.get("card_bits", 32))

        # 训练语料决定受限词表 Vc（训练时没把 vocab 存进 ckpt，这里按同一规则重建）
        ids = tok.encode(Path(corpus_text).read_text(encoding="utf-8")).ids
        self.vocab = sorted(set(ids))
        self.Vc = len(self.vocab)
        self.vocab_t = torch.tensor(self.vocab, dtype=torch.long, device=self.device)

        self.w0 = cards.layer(0)

        # 0.5B 重建器（冻结基座 + LoRA）
        from transformers import AutoModelForCausalLM
        self.lm = AutoModelForCausalLM.from_pretrained(small_model, torch_dtype=torch.float32).to(self.device)
        self.lm.eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)
        n_lora = len(self.ck.get("lora", []))
        mlp_targets = ("gate_proj", "up_proj", "down_proj") if n_lora >= 24 * 14 else ()
        self.lora_params = apply_lora(self.lm, int(self.ck.get("lora_r", 8)), 16.0,
                                      ("q_proj", "k_proj", "v_proj", "o_proj"), mlp_targets)
        self.lm.to(self.device)  # apply_lora 新建的 LoRA 参数在 CPU，这里一并搬到目标设备
        with torch.no_grad():
            for p, t in zip(self.lora_params, self.ck.get("lora", [])):
                p.copy_(t.to(self.device))
        self.lm.eval()

        self.P = cards.nkv * 2 * self.c
        self.d_model = self.lm.model.embed_tokens.weight.shape[1]
        self.penc = PrefixEncoder(cards.nkv, self.c, cards.hd, self.d_model, G=self.G,
                                  qbits=self.card_bits).to(self.device)
        self.penc.load_state_dict(self.ck["prefix"], strict=True)
        self.penc.eval()
        self.W_sub = self.lm.lm_head.weight[self.vocab_t].detach().clone()

    @staticmethod
    def _decode_logits(logits, no_repeat_ngram: int = 0, repetition_penalty: float = 1.0):
        """对 [B,G,Vc] 的 per-position logits 做解码：默认 argmax；
        可选 repetition_penalty（已出现 token 的 logit 降权）与 no_repeat_ngram（禁止重复 n-gram）。"""
        B, G, V = logits.shape
        if no_repeat_ngram <= 1 and repetition_penalty == 1.0:
            return logits.argmax(-1)
        out = torch.empty((B, G), dtype=torch.long, device=logits.device)
        decoded = [[] for _ in range(B)]
        for pos in range(G):
            li = logits[:, pos, :].clone()
            if repetition_penalty != 1.0 and pos > 0:
                for bi in range(B):
                    seen = set(decoded[bi])
                    if seen:
                        idx = torch.tensor(sorted(seen), device=li.device)
                        v = li[bi, idx]
                        li[bi, idx] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
            if no_repeat_ngram > 1 and pos >= no_repeat_ngram - 1:
                n = no_repeat_ngram
                for bi in range(B):
                    prev = decoded[bi]
                    prefix = tuple(prev[-(n - 1):])
                    banned = set()
                    for j in range(len(prev) - n + 1):
                        if tuple(prev[j:j + n - 1]) == prefix:
                            banned.add(prev[j + n - 1])
                    if banned:
                        li[bi, torch.tensor(sorted(banned), device=li.device)] = float("-inf")
            tok = li.argmax(-1)
            for bi in range(B):
                decoded[bi].append(int(tok[bi]))
            out[:, pos] = tok
        return out

    @torch.no_grad()
    def reconstruct_ids(self, ids: torch.Tensor, return_entropy: bool = False,
                        no_repeat_ngram: int = 0, repetition_penalty: float = 1.0):
        """ids: [T]（T 须为 G 的倍数）-> 重建 token ids [T]；可选返回每 token 的香农熵（nats）。

        no_repeat_ngram>1 / repetition_penalty!=1 时对 per-position logits 做约束解码（去重复短语）。
        """
        T = ids.shape[0]
        assert T % self.G == 0, f"T={T} 不是 G={self.G} 的倍数"
        n = T // self.G
        _, k, v = l0_kv(self.cards, self.w0, ids.to(self.device))
        kb = k.reshape(self.cards.nkv, n, self.G, self.cards.hd).permute(1, 0, 2, 3)
        vb = v.reshape(self.cards.nkv, n, self.G, self.cards.hd).permute(1, 0, 2, 3)
        outs = []
        ents = []
        for i in range(0, n, 16):
            kb_c, vb_c = kb[i:i + 16], vb[i:i + 16]
            prefix = self.penc(kb_c, vb_c)                       # [b,P,d]
            q = self.penc.queries.unsqueeze(0).expand(prefix.shape[0], self.G, -1)
            inp = torch.cat([prefix, q], dim=1)
            h = self.lm.model(inputs_embeds=inp, use_cache=False).last_hidden_state[:, self.P:self.P + self.G, :]
            logits = (h @ self.W_sub.T).float()
            outs.append(self._decode_logits(logits, no_repeat_ngram, repetition_penalty))
            if return_entropy:
                p = torch.softmax(logits, dim=-1)
                ents.append(-(p * p.clamp_min(1e-12).log()).sum(-1))  # [b,G]
        loc = torch.cat(outs, dim=0)                              # [n,G]
        rid = self.vocab_t[loc.reshape(-1)]
        if return_entropy:
            return rid, torch.cat(ents, dim=0).reshape(-1)
        return rid

    @staticmethod
    def _repeat_stats(ids):
        """块内重复度：distinct-2、重复 bigram 比例、最长连续相同 token run。"""
        n = len(ids)
        if n < 2:
            return 1.0, 0.0, 1
        bigr = [tuple(ids[i:i + 2]) for i in range(n - 1)]
        distinct2 = len(set(bigr)) / len(bigr)
        max_run = 1
        cur = 1
        for i in range(1, n):
            if ids[i] == ids[i - 1]:
                cur += 1
                max_run = max(max_run, cur)
            else:
                cur = 1
        return distinct2, 1.0 - distinct2, max_run

    @torch.no_grad()
    def reconstruct_kv(self, ids: torch.Tensor, max_entropy: float | None = None,
                       max_repeat: float | None = None, max_run: int | None = None,
                       no_repeat_ngram: int = 0, repetition_penalty: float = 1.0):
        """重建 token 后重算 layer-0 K/V（位置 0..T-1，与训练/探针同口径）。

        阀门（任一触发即回退为原 token，即该块 K/V 用真实的）：
          - max_entropy：块平均香农熵高于阈值
          - max_repeat：块内重复 bigram 比例高于阈值（崩坏特征：反复输出重复短语）
          - max_run：块内最长连续相同 token run 高于阈值
        no_repeat_ngram / repetition_penalty：解码时约束（去重复短语），在阀门之前生效。
        T 不是 G 的倍数时尾部不足一块的 token 保持原样。
        """
        T = ids.shape[0]
        n = T // self.G
        if n == 0:
            _, k, v = l0_kv(self.cards, self.w0, ids)
            return k, v
        ids_blk = ids[:n * self.G]
        if max_entropy is None:
            max_entropy = self.max_entropy
        if max_repeat is None:
            max_repeat = getattr(self, "max_repeat", None)
        if max_run is None:
            max_run = getattr(self, "max_run", None)
        if max_entropy is None and max_repeat is None and max_run is None:
            rid = self.reconstruct_ids(ids_blk, no_repeat_ngram=no_repeat_ngram,
                                       repetition_penalty=repetition_penalty)
            self.last_fallback = (0, n)
        else:
            rid, ent = self.reconstruct_ids(ids_blk, return_entropy=True,
                                            no_repeat_ngram=no_repeat_ngram,
                                            repetition_penalty=repetition_penalty)
            rid_l = rid.reshape(n, self.G).tolist()
            keep = []
            for b in range(n):
                ok = True
                if max_entropy is not None and float(ent[b * self.G:(b + 1) * self.G].mean()) > max_entropy:
                    ok = False
                if ok and (max_repeat is not None or max_run is not None):
                    distinct2, repeat, mrun = self._repeat_stats(rid_l[b])
                    if max_repeat is not None and repeat > max_repeat:
                        ok = False
                    if max_run is not None and mrun > max_run:
                        ok = False
                keep.append(ok)
            keep = torch.tensor(keep, dtype=torch.bool, device=rid.device)
            orig = ids_blk.reshape(n, self.G).to(rid.device)
            rid2 = rid.reshape(n, self.G).clone()
            rid2[~keep] = orig[~keep]
            rid = rid2.reshape(-1)
            self.last_fallback = (int((~keep).sum()), n)
        if n * self.G < T:
            rid = torch.cat([rid, ids[n * self.G:].to(rid.device)])
        _, k, v = l0_kv(self.cards, self.w0, rid)
        return k, v

    @torch.no_grad()
    def reconstruct_text(self, ids: torch.Tensor) -> str:
        rid = self.reconstruct_ids(ids)
        return self.tok.decode(rid.tolist())
