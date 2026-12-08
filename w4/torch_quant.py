# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The format of quant.py in torch, on any device. The tests check that both agree bit for bit."""

import torch

from w4.quant import OFFSET, QMAX, check_shape

_SHIFTS = [4 * i for i in range(8)]


def quantize(w: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """float16 [N, K] -> (q uint8 [N, K] with values 0..15, scales float16 [N, K / G])."""
    if w.dtype != torch.float16 or w.dim() != 2:
        raise TypeError("w must be a 2-D float16 tensor")
    n, k = w.shape
    check_shape(k, group_size)
    wf = w.float().reshape(n, k // group_size, group_size)
    absmax = wf.abs().amax(dim=-1)
    scales = (absmax / QMAX).half()
    s = scales.float()
    safe = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.round(wf / safe[..., None]).clamp(-OFFSET, QMAX) + OFFSET
    return q.reshape(n, k).to(torch.uint8), scales


def pack(q: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K] -> int32 [N, K / 8], value of column 8 * j + i in bits 4 * i .. 4 * i + 3 of word j."""
    n, k = q.shape
    if k % 8:
        raise ValueError("K must be a multiple of 8")
    shifts = torch.tensor(_SHIFTS, dtype=torch.int64, device=q.device)
    words = (q.reshape(n, k // 8, 8).to(torch.int64) << shifts).sum(dim=-1)
    words = torch.where(words >= 2**31, words - 2**32, words)
    return words.to(torch.int32).contiguous()


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """int32 [N, K / 8] -> uint8 [N, K]."""
    n, words = packed.shape
    shifts = torch.tensor(_SHIFTS, dtype=torch.int64, device=packed.device)
    p = packed.to(torch.int64) & 0xFFFFFFFF
    return ((p[..., None] >> shifts) & 0xF).reshape(n, words * 8).to(torch.uint8)


def dequantize(q: torch.Tensor, scales: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """(q - 8) * s as float32 [N, K], exact."""
    n, k = q.shape
    check_shape(k, group_size)
    s = scales.float().reshape(n, k // group_size, 1)
    return ((q.float() - OFFSET).reshape(n, k // group_size, group_size) * s).reshape(n, k)


def tinygemm_inputs(q: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inputs for torch's own int4 kernel (aten._weight_int4pack_mm, "tinygemm").

    It computes w = (q - 8) * scale + zero with bfloat16 scales and zeros. With zero = 0 this is
    the same format, except that the scales are rounded to bfloat16.
    Returns (q as int32 [N, K] for the CPU packer, q as uint8 [N, K / 2] for the CUDA packer,
    scales_and_zeros bfloat16 [K / G, N, 2]).
    """
    n, groups = scales.shape
    q32 = q.to(torch.int32)
    q8 = (q32[:, ::2] << 4 | q32[:, 1::2]).to(torch.uint8)
    s = scales.to(torch.bfloat16).reshape(n, groups, 1)
    sz = torch.cat([s, torch.zeros_like(s)], dim=2).transpose(0, 1).contiguous()
    return q32, q8, sz
