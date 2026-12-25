"""提案 C：四元数绑定（SU(2)/Hamilton 积）vs 原版 Bipolar（±1 逐位相乘）+ 循环移位序列绑定。

对比三种存储口径：
  bipolar      : D=8192 个 ±1 分量（原版，1 位/分量）
  quat_D8192   : D=8192 个实数 = 2048 个四元数（每槽 4 个 float32，同为 8192 实数）
  quat_D32768  : 8192 个四元数 = 32768 个实数（4× 实数存储）
实验：
  - 容量：V=1617 随机码本，N∈{64,128,256,512,1024}，键值关联 M=Σ K⊗V，读 cue⁻¹⊗M
  - 噪声：N=256（对照文档 49.2%）与 N=512，cue 分量翻转比例 0/5/10/20/30%
  - 序列：S=Σ q_i⊗R_i（四元数用独立随机 role R_i），循环移位基线 S=Σ ρ^i h_i
  - 耗时：写入/读出、序列编码/解码
"""
from __future__ import annotations

import json, time, math
from pathlib import Path
import numpy as np

RNG_SEED = 0


def rand_unit_quats(shape_q, rng):
    """shape_q: (...,) leading dims -> (..., 4) unit quaternions float32."""
    g = rng.standard_normal(shape_q + (4,)).astype(np.float32)
    n = np.linalg.norm(g, axis=-1, keepdims=True)
    return g / n


def qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    w = aw * bw - ax * bx - ay * by - az * bz
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    return np.stack([w, x, y, z], axis=-1)


def qconj(a):
    out = a.copy()
    out[..., 1:] *= -1
    return out


def score_top1(u_flat, cb_flat, target):
    n = u_flat.shape[0]
    correct = 0
    bs = 256
    for i in range(0, n, bs):
        sc = u_flat[i:i + bs].astype(np.float32) @ cb_flat.T.astype(np.float32)
        correct += int((sc.argmax(1) == target[i:i + bs]).sum())
    return correct / n


def run_capacity(kind, V=1617, rng=None):
    """返回 {N: {acc, write_s, read_s}}; kind = bipolar|quat_D8192|quat_D32768|quat_D8192_slots"""
    res = {}
    if kind == "bipolar":
        D = 8192
        cb = np.random.default_rng(rng).choice(np.array([-1, 1], dtype=np.int8), size=(V, D))
    elif kind == "quat_2048":
        Q = 2048
        cb = rand_unit_quats((V, Q), np.random.default_rng(rng))
    elif kind == "quat_8192":
        Q = 8192
        cb = rand_unit_quats((V, Q), np.random.default_rng(rng))
    else:
        raise ValueError(kind)
    cb_flat = cb.reshape(V, -1) if kind != "bipolar" else cb
    r = np.random.default_rng(rng + 1)
    for N in (64, 128, 256, 512, 1024):
        keys = r.choice(V, size=N, replace=False)
        vals = r.integers(0, V, size=N)
        t0 = time.perf_counter()
        if kind == "bipolar":
            M = (cb[keys].astype(np.int32) * cb[vals].astype(np.int32)).sum(0)
        else:
            M = qmul(cb[keys], cb[vals]).sum(0)
        tw = time.perf_counter() - t0
        t0 = time.perf_counter()
        if kind == "bipolar":
            u = cb[keys].astype(np.int32) * M[None, :]
        else:
            u = qmul(qconj(cb[keys]), M[None, :]).reshape(N, -1)
        acc = score_top1(u, cb_flat, vals)
        tr = time.perf_counter() - t0
        res[str(N)] = {"acc": acc, "write_s": tw, "read_s": tr}
        print(f"[cap {kind}] N={N:4d} acc={acc*100:5.1f}% write={tw*1000:.1f}ms read={tr*1000:.1f}ms", flush=True)
    return res


def run_noise(kind, Ns=(256, 512), V=1617, rng=0):
    r = np.random.default_rng(rng + 2)
    if kind == "bipolar":
        D = 8192; cb = np.random.default_rng(rng).choice(np.array([-1, 1], dtype=np.int8), size=(V, D))
    elif kind == "quat_2048":
        Q = 2048; cb = rand_unit_quats((V, Q), np.random.default_rng(rng))
    else:
        Q = 8192; cb = rand_unit_quats((V, Q), np.random.default_rng(rng))
    cb_flat = cb.reshape(V, -1)
    out = {}
    for N in Ns:
        keys = r.choice(V, size=N, replace=False); vals = r.integers(0, V, size=N)
        if kind == "bipolar":
            M = (cb[keys].astype(np.int32) * cb[vals].astype(np.int32)).sum(0)
        else:
            M = qmul(cb[keys], cb[vals]).sum(0)
        for q in (0.0, 0.05, 0.1, 0.2, 0.3):
            flip = np.ones_like(cb[keys], dtype=np.float32)
            if q > 0:
                m = r.random(cb[keys].shape) < q
                flip[m] = -1.0
            cue = cb[keys] * flip
            if kind == "bipolar":
                cue = cue.astype(np.int32); u = cue * M[None, :]
            else:
                u = qmul(qconj(cue), M[None, :]).reshape(N, -1)
            acc = score_top1(u, cb_flat, vals)
            out[f"N{N}_flip{q}"] = acc
            print(f"[noise {kind}] N={N} flip={q:.2f} acc={acc*100:5.1f}%", flush=True)
    return out


def run_sequence(kind, n_max=1024, V=1617, rng=0):
    r = np.random.default_rng(rng + 3)
    if kind == "bipolar":
        D = 8192; cb = np.random.default_rng(rng).choice(np.array([-1, 1], dtype=np.int8), size=(V, D))
        cb_flat = cb
    elif kind == "quat_2048":
        Q = 2048; cb = rand_unit_quats((V, Q), np.random.default_rng(rng)); cb_flat = cb.reshape(V, -1)
    else:
        Q = 8192; cb = rand_unit_quats((V, Q), np.random.default_rng(rng)); cb_flat = cb.reshape(V, -1)
    out = {}
    for n in (64, 256, 512, 1024):
        seq = r.integers(0, V, size=n)
        t0 = time.perf_counter()
        if kind == "bipolar":
            S = np.zeros(D, dtype=np.int32)
            for i in range(n):
                S += np.roll(cb[seq[i]].astype(np.int32), i)
        else:
            roles = rand_unit_quats((n, Q), r)
            S = np.zeros((Q, 4), dtype=np.float32)
            for i in range(n):
                S += qmul(cb[seq[i]], roles[i])
        tw = time.perf_counter() - t0
        t0 = time.perf_counter()
        if kind == "bipolar":
            pos = np.linspace(0, n - 1, min(128, n)).astype(int)
            us = np.stack([np.roll(S, -i) for i in pos])
        else:
            pos = np.linspace(0, n - 1, min(128, n)).astype(int)
            us = np.stack([qmul(S, qconj(roles[i])).reshape(-1) for i in pos])
        acc = score_top1(us, cb_flat, seq[pos])
        tr = time.perf_counter() - t0
        out[str(n)] = {"acc": acc, "encode_s": tw, "decode_s": tr}
        print(f"[seq {kind}] n={n:4d} acc={acc*100:5.1f}% encode={tw:.2f}s decode={tr:.2f}s", flush=True)
    return out


def main():
    res = {"note": "random codebooks V=1617, seeds fixed; quat_2048 = 8192 floats (same real storage as bipolar 8192); quat_8192 = 32768 floats (4x storage)"}
    res["capacity"] = {}
    for kind in ("bipolar", "quat_2048", "quat_8192"):
        res["capacity"][kind] = run_capacity(kind, rng=0)
    res["noise"] = {}
    for kind in ("bipolar", "quat_2048", "quat_8192"):
        res["noise"][kind] = run_noise(kind)
    res["sequence"] = {}
    for kind in ("bipolar", "quat_2048", "quat_8192"):
        res["sequence"][kind] = run_sequence(kind)
    out = Path("runs/quaternion_memory_probe.json"); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
