# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""NumPy reference for the 4-bit weight format that the CUDA kernels read.

The format is the same in this file, in torch_quant.py and in csrc/kernels.cuh:

- A weight matrix W has shape [N, K]: N output features, K input features, y = x @ W.T.
- Each row is cut into groups of G consecutive columns (G = 128 in the published timings).
- Each group has one float16 scale s = max|w| / 7, rounded to float16.
- Each weight is stored as q = round(w / s), clamped to -8..7, plus 8. So q is 0..15.
- The dequantized weight is (q - 8) * s. In float32 this product is exact.
- Eight values of one row go into one 32-bit word: the value of column k = 8 * j + i
  sits in bits 4 * i to 4 * i + 3 of word j. The packed matrix is int32 [N, K / 8].

This is the symmetric group-wise format that GPTQ and Marlin use with G = 128.
The reference accepts any positive multiple of 32. CHECKED_GROUP_SIZES is (128, 64):
64 packs and unpacks exactly on the CPU and is not in the committed timing tables.
"""

import numpy as np

QMAX = 7
OFFSET = 8
CHUNK = 32  # weights per 128-bit load in the kernels
FUSED_THREADS = 128  # threads per block of the fused kernel
WARP = 32
# Published CUDA timings use this group size. 64 is reference-path only.
TIMED_GROUP_SIZE = 128
CHECKED_GROUP_SIZES: tuple[int, ...] = (TIMED_GROUP_SIZE, 64)


def check_shape(k: int, group_size: int) -> None:
    if group_size <= 0 or group_size % CHUNK:
        raise ValueError(f"group size must be a positive multiple of {CHUNK}, got {group_size}")
    if k % group_size:
        raise ValueError(f"K = {k} is not a multiple of the group size {group_size}")


def quantize(w: np.ndarray, group_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """float16 [N, K] -> (q uint8 [N, K] with values 0..15, scales float16 [N, K / G])."""
    w = np.asarray(w)
    if w.dtype != np.float16 or w.ndim != 2:
        raise TypeError("w must be a 2-D float16 array")
    n, k = w.shape
    check_shape(k, group_size)
    wf = w.astype(np.float32).reshape(n, k // group_size, group_size)
    absmax = np.abs(wf).max(axis=-1)
    scales = (absmax / np.float32(QMAX)).astype(np.float16)
    s = scales.astype(np.float32)
    # A group of zeros (or one whose scale underflows float16) gets scale 0 and q = 8.
    safe = np.where(s == 0, np.float32(1), s)
    q = np.clip(np.round(wf / safe[..., None]), -OFFSET, QMAX) + OFFSET
    return q.reshape(n, k).astype(np.uint8), scales


def pack(q: np.ndarray) -> np.ndarray:
    """uint8 [N, K] with values 0..15 -> int32 [N, K / 8]."""
    q = np.asarray(q)
    if q.dtype != np.uint8 or q.ndim != 2:
        raise TypeError("q must be a 2-D uint8 array")
    if q.size and q.max() > 15:
        raise ValueError("q must hold 4-bit values 0..15")
    n, k = q.shape
    if k % 8:
        raise ValueError("K must be a multiple of 8")
    shifts = 4 * np.arange(8, dtype=np.uint32)
    words = q.reshape(n, k // 8, 8).astype(np.uint32) << shifts
    packed: np.ndarray = np.bitwise_or.reduce(words, axis=-1).astype(np.uint32).view(np.int32)
    return packed


def unpack(packed: np.ndarray) -> np.ndarray:
    """int32 [N, K / 8] -> uint8 [N, K]."""
    p = np.ascontiguousarray(packed).view(np.uint32)
    n, words = p.shape
    shifts = 4 * np.arange(8, dtype=np.uint32)
    q = (p[..., None] >> shifts) & np.uint32(0xF)
    return q.reshape(n, words * 8).astype(np.uint8)


def dequantize(q: np.ndarray, scales: np.ndarray, group_size: int = 128) -> np.ndarray:
    """(q - 8) * s as float32 [N, K]. Exact: a 4-bit integer times a float16 needs at most 15 bits."""
    n, k = q.shape
    check_shape(k, group_size)
    s = scales.astype(np.float32).reshape(n, k // group_size, 1)
    w = (q.astype(np.float32) - OFFSET).reshape(n, k // group_size, group_size) * s
    return w.reshape(n, k)


def dequantize_fp16(q: np.ndarray, scales: np.ndarray, group_size: int = 128) -> np.ndarray:
    """What the naive path writes: the exact product rounded once to float16."""
    return dequantize(q, scales, group_size).astype(np.float16)


def reference_gemv(x: np.ndarray, packed: np.ndarray, scales: np.ndarray, group_size: int = 128) -> np.ndarray:
    """y = x @ dequantize(W).T in float64. x is float16 [M, K]; y is float64 [M, N]."""
    w = dequantize(unpack(packed), scales, group_size).astype(np.float64)
    return np.asarray(x).astype(np.float64) @ w.T


def _fma32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    # a * b is exact in float64 for float32 inputs, so this is fmaf up to a rare double rounding.
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)


def kernel_order_gemv(
    x: np.ndarray, packed: np.ndarray, scales: np.ndarray, group_size: int = 128, threads: int = FUSED_THREADS
) -> np.ndarray:
    """The fused kernel's arithmetic in its own order, in float32. Returns float32 [M, N].

    Thread t of a block reads 128-bit chunks t, t + 128, ... of a row (32 weights each).
    Per 32-bit word (8 weights) and batch row it forms d = sum (q - 8) * x with fmaf,
    then acc = fmaf(s, d, acc). The 32 lanes of a warp are summed with an xor-shuffle tree,
    then the warps of the block in order. The kernel rounds the result to float16.
    """
    xf = np.asarray(x).astype(np.float32)
    m, k = xf.shape
    q = unpack(packed)
    n = q.shape[0]
    check_shape(k, group_size)
    f = q.astype(np.float32) - OFFSET
    s = np.asarray(scales).astype(np.float32)
    chunks = k // CHUNK
    acc = np.zeros((threads, n, m), np.float32)
    for t in range(min(threads, chunks)):
        for c in range(t, chunks, threads):
            sc = s[:, (c * CHUNK) // group_size][:, None]
            for j in range(CHUNK // 8):
                k0 = c * CHUNK + 8 * j
                d = f[:, k0][:, None] * xf[:, k0][None, :]
                for i in range(1, 8):
                    d = _fma32(f[:, k0 + i][:, None], xf[:, k0 + i][None, :], d)
                acc[t] = _fma32(np.broadcast_to(sc, d.shape), d, acc[t])
    warps = acc.reshape(threads // WARP, WARP, n, m)
    lanes = np.arange(WARP)
    offset = WARP // 2
    while offset:
        warps = warps + warps[:, lanes ^ offset]
        offset //= 2
    total = warps[0, 0]
    for w in range(1, threads // WARP):
        total = total + warps[w, 0]
    out: np.ndarray = total.T.copy()
    return out


def error_stats(y: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """max |y - ref|, the same divided by max |ref|, and ||y - ref|| / ||ref|| (Frobenius)."""
    y = np.asarray(y, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = y - ref
    max_ref = float(np.abs(ref).max())
    norm_ref = float(np.linalg.norm(ref))
    max_abs = float(np.abs(diff).max())
    return {
        "max_abs_err": max_abs,
        "max_abs_ref": max_ref,
        "max_abs_err_normalized": max_abs / max_ref if max_ref else float("inf"),
        "rel_fro_err": float(np.linalg.norm(diff)) / norm_ref if norm_ref else float("inf"),
    }
