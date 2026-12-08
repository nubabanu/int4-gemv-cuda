# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from typing import Any

import numpy as np
import pytest

torch: Any = pytest.importorskip("torch")

from w4 import quant  # noqa: E402
from w4 import torch_quant as tq  # noqa: E402


def random_w16(n: int, k: int, seed: int = 0) -> Any:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, k, generator=g) * 0.02).half()


@pytest.mark.parametrize(("n", "k", "g"), [(16, 256, 128), (33, 512, 64), (8, 11008, 128)])
def test_torch_quantize_equals_numpy_bit_for_bit(n: int, k: int, g: int) -> None:
    w = random_w16(n, k, seed=n + k)
    q_t, s_t = tq.quantize(w, g)
    q_n, s_n = quant.quantize(w.numpy(), g)
    np.testing.assert_array_equal(q_t.numpy(), q_n)
    np.testing.assert_array_equal(s_t.numpy().view(np.uint16), s_n.view(np.uint16))


def test_torch_pack_equals_numpy() -> None:
    q = torch.randint(0, 16, (12, 512), dtype=torch.uint8)
    p_t = tq.pack(q)
    assert p_t.dtype == torch.int32
    np.testing.assert_array_equal(p_t.numpy(), quant.pack(q.numpy()))
    np.testing.assert_array_equal(tq.unpack(p_t).numpy(), q.numpy())


def test_pack_handles_the_sign_bit() -> None:
    q = torch.full((1, 8), 15, dtype=torch.uint8)
    assert tq.pack(q).item() == -1  # 0xFFFFFFFF
    q = torch.zeros((1, 8), dtype=torch.uint8)
    q[0, 7] = 8
    assert tq.pack(q).item() == -(2**31)  # 0x80000000


def test_torch_dequantize_equals_numpy() -> None:
    w = random_w16(8, 512, seed=3)
    q, s = tq.quantize(w, 128)
    np.testing.assert_array_equal(tq.dequantize(q, s, 128).numpy(), quant.dequantize(q.numpy(), s.numpy(), 128))


def test_tinygemm_layout_on_the_cpu_kernel() -> None:
    # torch's CPU twin of the int4 kernel uses the same scale and zero layout as the CUDA one
    n, k, g, m = 64, 512, 128, 3
    w = random_w16(n, k, seed=4)
    q, s = tq.quantize(w, g)
    q32, q8, sz = tq.tinygemm_inputs(q, s)
    assert sz.shape == (k // g, n, 2) and sz.dtype == torch.bfloat16
    assert q8.shape == (n, k // 2) and q8.dtype == torch.uint8
    packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(q32, 8)
    x = torch.randn(m, k, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    y = torch.ops.aten._weight_int4pack_mm_for_cpu(x, packed, g, sz)
    s_bf = s.to(torch.bfloat16).double().reshape(n, k // g, 1)
    wdq = ((q.double() - 8).reshape(n, k // g, g) * s_bf).reshape(n, k)
    ref = x.double() @ wdq.t()
    rel = (torch.linalg.vector_norm(y.double() - ref) / torch.linalg.vector_norm(ref)).item()
    assert rel < 5e-3


def test_cuda_packer_byte_order() -> None:
    # the CUDA packer takes two values per byte, the even column in the high nibble (as torchao does)
    q = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.uint8)
    s = torch.ones(1, 1, dtype=torch.float16)
    _, q8, _ = tq.tinygemm_inputs(torch.cat([q] * 4, dim=1), s)
    assert q8[0, :4].tolist() == [0x12, 0x34, 0x56, 0x78]
