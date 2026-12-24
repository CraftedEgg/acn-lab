"""ACN 上下文卡记忆层：近期精确窗口 + 远端块级上下文卡 top-k 检索。

设计目标：提高可用上下文、减小算力与内存随长度的增长。
  - 近期 W 个 token 保留精确逐 token K/V（保证局部生成质量）；
  - 更早的历史按 B 个 token 压成一张「上下文卡」：
      key = 块末真实 K（保留 RoPE 相位，与 q 的打分口径一致）
      value = 块内 V 的均值或块末 V（可配置）
    role = 层号，ts = 块末位置；
  - 每层只保留最近 max_cards 张卡（容量预算），注意力只在「近期窗口 + top-k 张远端卡」
    的并集上做 softmax 重归一化，因此注意力的计算/访存由 W + k 决定，不随 T 线性增长；
  - gap = top1 - top2 检索分差，作为置信度标量（ARCH_SPEC §3.5）。

这是「Compressive Transformer / 地标注意力」的 ACN 卡片化实现：
把远端历史写成内容寻址的骨架卡，用当前线索取回少量卡再重建上下文，
而不是把全部历史 KV 线性塞进注意力。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class MemConfig:
    block: int = 4            # 兼容旧字段：每张远端上下文卡覆盖的 token 数
    recent: int = 32          # 近期精确窗口大小（逐 token K/V）
    top_k: int = 16           # 从远端取回的卡/token 数量
    max_cards: int = 1024     # 容量预算
    value_mode: str = "mean"  # "mean" / "last"
    score_mode: str = "dot"   # "dot" / "cos"
    renorm: bool = True       # 在选中集合内做 softmax
    sink: int = 4             # 始终保留的 attention sink token 数（Qwen 关键锚点）
    exact_cards: bool = True  # True=远端按精确 token 检索（保留 RoPE/值）；False=块级压缩卡
    budget_window: bool = False  # True=按 query 的滑动容量预算（streaming 语义）；False=全局截断


def _block_tail(x: torch.Tensor, block: int, start: int = 0) -> torch.Tensor:
    """取每个块最后一个 token：x[..., start:, :] -> [..., n_blocks, D]。"""
    y = x[..., start:, :]
    T = y.shape[-2]
    n = (T + block - 1) // block
    pad = n * block - T
    if pad:
        y = F.pad(y, (0, 0, 0, pad))
    *lead, _, D = y.shape
    return y.view(*lead, n, block, D)[..., -1, :]


def _block_mean(x: torch.Tensor, block: int, start: int = 0) -> torch.Tensor:
    y = x[..., start:, :]
    T = y.shape[-2]
    n = (T + block - 1) // block
    pad = n * block - T
    if pad:
        y = F.pad(y, (0, 0, 0, pad))
    *lead, _, D = y.shape
    return y.view(*lead, n, block, D).mean(dim=-2)


def build_cards(k: torch.Tensor, v: torch.Tensor, cfg: MemConfig, split: int):
    """把 [1, nh, T, hd] 的 K/V 分成 sink + 远端上下文卡 + 近期精确窗口。

    split = T - recent（前 split 个 token 属于远端，后 recent 个属于近期窗口）。
    当 exact_cards=True 时，远端索引本身就是每 token 的精确 K/V（内容寻址卡），
    不再做块均值——避免破坏 RoPE 相位与 attention sink。
    """
    T = k.shape[-2]
    split = max(0, min(split, T))
    sink = max(0, min(cfg.sink, split))
    if cfg.exact_cards:
        ck = k[..., :split, :]
        cv = v[..., :split, :]
        ts = torch.arange(0, split, device=k.device, dtype=torch.long)
    else:
        ck = _block_tail(k, cfg.block, sink)[:, :, : (split - sink + cfg.block - 1) // cfg.block]
        cv = (_block_mean(v, cfg.block, sink) if cfg.value_mode == "mean" else _block_tail(v, cfg.block, sink))
        cv = cv[:, :, : ck.shape[-2]]
        n_blocks = (split - sink + cfg.block - 1) // cfg.block
        ts = torch.arange(sink + cfg.block - 1, split, cfg.block, device=k.device, dtype=torch.long)
        if ts.shape[0] < n_blocks:
            ts = torch.cat([ts, torch.tensor([split - 1], device=k.device, dtype=torch.long)])
        ts = ts[:n_blocks]
    # 保留 sink（前 sink 个精确 token）与容量预算内最近的卡
    # budget_window=True 时不做全局截断：由 memory_attention 按每个 query 的位置做滑动预算。
    if ck.shape[-2] > cfg.max_cards and not cfg.budget_window:
        keep = cfg.max_cards - sink
        if cfg.exact_cards:
            ck = torch.cat([ck[..., :sink, :], ck[..., -keep:, :]], dim=-2)
            cv = torch.cat([cv[..., :sink, :], cv[..., -keep:, :]], dim=-2)
            ts = torch.cat([ts[:sink], ts[-keep:]], dim=-1)
        else:
            ck = torch.cat([k[..., :sink, :], ck[:, :, -keep:]], dim=-2)
            cv = torch.cat([v[..., :sink, :], cv[:, :, -keep:]], dim=-2)
            ts = torch.cat([torch.arange(sink, device=k.device, dtype=torch.long), ts[-keep:]], dim=-1)
    elif not cfg.exact_cards and sink > 0:
        ck = torch.cat([k[..., :sink, :], ck], dim=-2)
        cv = torch.cat([v[..., :sink, :], cv], dim=-2)
        ts = torch.cat([torch.arange(sink, device=k.device, dtype=torch.long), ts], dim=-1)
    rk, rv = k[..., split:, :], v[..., split:, :]
    return ck, cv, ts, rk, rv, split


def memory_attention(
    q: torch.Tensor,
    ck: torch.Tensor,
    cv: torch.Tensor,
    ts: torch.Tensor,
    rk: torch.Tensor,
    rv: torch.Tensor,
    split: int,
    cfg: MemConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """q: [1, nh, T, hd] -> (attn_out [1, nh, T, hd], gap [1, nh, T])。

    近期精确 token 与取回的远端上下文卡在同一分数空间里做**一次联合 softmax**，
    避免两路各自归一化导致总权重 > 1、残差流被放大。
    """
    T = q.shape[-2]
    hd = q.shape[-1]
    qpos = torch.arange(T, device=q.device)
    scale = 1.0 / math.sqrt(hd)

    # 1) 近期精确窗口打分（因果）
    s_rec = (q @ rk.transpose(-1, -2)) * scale
    pos_rec = torch.arange(split, T, device=q.device)
    s_rec = s_rec.masked_fill(pos_rec[None, None, None, :] > qpos[:, None], float("-inf"))
    has_rec = s_rec.shape[-1] > 0

    # 2) 远端上下文卡检索打分
    if ck.shape[-2] > 0:
        if cfg.score_mode == "cos":
            s_card = F.normalize(q, dim=-1) @ F.normalize(ck, dim=-1).transpose(-1, -2)
        else:
            s_card = (q @ ck.transpose(-1, -2)) * scale
        s_card = s_card.masked_fill(ts[None, None, None, :] > qpos[:, None], float("-inf"))
        if cfg.budget_window:
            # 流式语义：每层最多保留 max_cards 张卡（sink 永久保留）。
            # 对位置 qpos 的 query，可见的卡是 [qpos - max_cards, qpos] 内的 (再加 sink)。
            too_old = (ts[None, None, None, :] < (qpos[:, None] - cfg.max_cards)) & (ts[None, None, None, :] >= cfg.sink)
            s_card = s_card.masked_fill(too_old, float("-inf"))
        # 非法位置必须用极小值而非 0：Qwen 的合法分数可能是 -2000 这种大负数，
        # 用 0 会让非法位置在 topk 里排到合法位置前面。
        low = torch.finfo(s_card.dtype).min
        valid = s_card.masked_fill(~torch.isfinite(s_card), low)
        K = min(cfg.top_k, s_card.shape[-1])
        sv, idx = valid.topk(K, dim=-1)
        sv = s_card.gather(-1, idx)                    # 真实分数（非法为 -inf）
        sv_soft = sv.masked_fill(~torch.isfinite(sv), low)
        gap = (sv[..., 0] - sv[..., 1]) if K >= 2 else torch.zeros_like(sv_soft[..., 0])
        gap = torch.nan_to_num(gap, nan=0.0, posinf=0.0, neginf=0.0)
        card_valid = torch.isfinite(sv).to(q.dtype)
    else:
        s_card = None
        sv_soft = None
        card_valid = None
        gap = torch.zeros(q.shape[0], q.shape[1], T, device=q.device, dtype=q.dtype)

    if not has_rec:
        if s_card is None:
            return torch.zeros_like(q), gap
        w_card = torch.softmax(sv_soft, dim=-1) * card_valid
        cv_exp = cv.unsqueeze(-3).expand(q.shape[0], q.shape[1], T, cv.shape[-2], hd)
        sel_v = torch.gather(cv_exp, -2, idx.unsqueeze(-1).expand(-1, -1, -1, -1, hd))
        return (w_card.unsqueeze(-1) * sel_v).sum(dim=-2), gap

    # 3) 联合 softmax：近期精确 token + 取回的远端卡
    #    用 scatter + matmul 从完整 V（近期 + 远端卡）按权重求和，避免 expand+gather 的大张量。
    low = torch.finfo(s_rec.dtype).min
    s_rec_f = s_rec.masked_fill(~torch.isfinite(s_rec), low)
    len_rec = rv.shape[-2]
    local_idx = torch.arange(len_rec, device=q.device).expand(q.shape[0], q.shape[1], T, -1)
    if s_card is not None:
        s_union = torch.cat([s_rec_f, sv_soft], dim=-1)
        v_all = torch.cat([rv, cv], dim=-2)
        valid_union = torch.cat([torch.isfinite(s_rec).to(q.dtype), card_valid], dim=-1)
        idx_all = torch.cat([local_idx, idx + len_rec], dim=-1)
    else:
        s_union = s_rec_f
        v_all = rv
        valid_union = torch.isfinite(s_rec).to(q.dtype)
        idx_all = local_idx
    w = torch.softmax(s_union, dim=-1) * valid_union
    sparse_w = torch.zeros(q.shape[0], q.shape[1], T, v_all.shape[-2],
                           device=q.device, dtype=q.dtype)
    sparse_w.scatter_(-1, idx_all, w)
    o = sparse_w @ v_all
    return o, gap


@torch.no_grad()
def memory_attention_forward(
    ids: torch.Tensor,
    cards,
    sels=None,
    sparsity: float = 1.0,
    mem: MemConfig | None = None,
    return_gap: bool = False,
):
    """与 acn_infer_v2.forward 同接口，但每层 attention 走上下文卡记忆层。"""
    cfg = mem or MemConfig()
    T = ids.shape[0]
    H = cards.embed[ids].unsqueeze(0)
    pos = torch.arange(T, device=H.device)
    kk = max(1, int(round(sparsity * cards.dff)))
    gap_acc = []
    split = max(0, T - cfg.recent)

    for l in range(cards.L):
        w = cards.layer(l)
        x = cards.rms(H, w["n1"])
        q = (x @ w["wq"].T + w["bq"]).view(1, T, cards.nh, cards.hd).transpose(1, 2)
        k = (x @ w["wk"].T + w["bk"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        v = (x @ w["wv"].T + w["bv"]).view(1, T, cards.nkv, cards.hd).transpose(1, 2)
        q, k = cards.rope(q, pos), cards.rope(k, pos)
        if cards.nkv != cards.nh:
            rep = cards.nh // cards.nkv
            k = k.repeat_interleave(rep, 1)
            v = v.repeat_interleave(rep, 1)
        ck, cv, ts, rk, rv, sp = build_cards(k, v, cfg, split)
        o, gap = memory_attention(q, ck, cv, ts, rk, rv, sp, cfg)
        gap_acc.append(gap.mean().item())
        H = H + o.transpose(1, 2).reshape(1, T, cards.D) @ w["wo"].T

        X = cards.rms(H, w["n2"]).reshape(T, cards.D)
        act = F.silu(X @ w["wg"].T) * (X @ w["wu"].T)
        if sels is not None and sparsity < 1.0:
            score = sels[l](X)
            thr = torch.topk(score, kk, dim=-1).values[:, -1:]
            act = act * (score >= thr)
        H = H + (act @ w["wd"].T).view(1, T, cards.D)
        cards.free_layer(l)

    h = cards.rms(H, cards.out_norm).reshape(T, cards.D)
    logits = h @ cards.head.T
    if return_gap:
        return logits, sum(gap_acc) / len(gap_acc)
    return logits
