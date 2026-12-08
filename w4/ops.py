# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The operations the runner times: the CUDA extension, and a CPU stand-in for the dry run in CI."""

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from w4 import torch_quant as tq

if TYPE_CHECKING:
    import torch

CSRC = Path(__file__).parent / "csrc"
FUNCTIONS = ["w4_gemv", "w4_dequant", "read_bandwidth", "device_info", "kernel_info"]
CUDA_FLAGS = ["-O3", "-lineinfo"]
BATCH_TEMPLATES = (1, 2, 4, 8, 16, 32)
KERNEL_NAMES = [f"w4_gemv_kernel<{m}>" for m in BATCH_TEMPLATES] + ["w4_dequant_kernel", "read_kernel"]
DEVICE_FIELDS = [
    "cc_major",
    "cc_minor",
    "sm_count",
    "clock_khz",
    "memory_clock_khz",
    "bus_width_bits",
    "l2_bytes",
    "max_threads_per_sm",
]


def extension_sources() -> tuple[str, str, list[str]]:
    """(C++ declarations, CUDA source, function names), exactly as they go to load_inline."""
    cpp = (CSRC / "binding.cpp").read_text(encoding="utf-8")
    cuda = (CSRC / "kernels.cuh").read_text(encoding="utf-8") + "\n" + (CSRC / "binding.cu").read_text(encoding="utf-8")
    return cpp, cuda, list(FUNCTIONS)


def source_hash() -> str:
    cpp, cuda, functions = extension_sources()
    text = "\n".join([cpp, cuda, *functions, *CUDA_FLAGS])
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class CudaOps:
    kind = "cuda"

    def __init__(self, verbose: bool = False) -> None:
        import torch  # noqa: PLC0415
        from torch.utils.cpp_extension import load_inline  # noqa: PLC0415

        cpp, cuda, functions = extension_sources()
        self.torch = torch
        loader: Any = load_inline
        self.ext: Any = loader(
            name=f"w4ext_{source_hash()}",
            cpp_sources=cpp,
            cuda_sources=cuda,
            functions=functions,
            extra_cuda_cflags=CUDA_FLAGS,
            verbose=verbose,
        )

    def gemv(
        self, x: "torch.Tensor", packed: "torch.Tensor", scales: "torch.Tensor", group_size: int, out: "torch.Tensor"
    ) -> "torch.Tensor":
        self.ext.w4_gemv(x, packed, scales, out, group_size)
        return out

    def dequant(
        self, packed: "torch.Tensor", scales: "torch.Tensor", group_size: int, out: "torch.Tensor"
    ) -> "torch.Tensor":
        self.ext.w4_dequant(packed, scales, out, group_size)
        return out

    def device_info(self, device: int = 0) -> dict[str, Any]:
        return dict(zip(DEVICE_FIELDS, self.ext.device_info(device), strict=True))

    def kernel_info(self) -> list[dict[str, Any]]:
        v = self.ext.kernel_info()
        return [
            {"kernel": name, "registers": v[3 * i], "local_bytes": v[3 * i + 1], "shared_bytes": v[3 * i + 2]}
            for i, name in enumerate(KERNEL_NAMES)
        ]

    def read_times(self, nbytes: int, blocks: int, threads: int = 256, reps: int = 30) -> list[float]:
        """Seconds per full read of an nbytes buffer of random words, one CUDA-event timing per rep."""
        torch = self.torch
        buf = torch.randint(-(2**31), 2**31, (nbytes // 4,), dtype=torch.int32, device="cuda")
        sink = torch.zeros(1, dtype=torch.int32, device="cuda")
        for _ in range(3):
            self.ext.read_bandwidth(buf, sink, blocks, threads)
        torch.cuda.synchronize()
        start: Any = torch.cuda.Event(enable_timing=True)
        end: Any = torch.cuda.Event(enable_timing=True)
        times: list[float] = []
        for _ in range(reps):
            start.record()
            self.ext.read_bandwidth(buf, sink, blocks, threads)
            end.record()
            end.synchronize()
            times.append(float(start.elapsed_time(end)) / 1e3)
        del buf
        torch.cuda.empty_cache()
        return times


class CpuOps:
    """Same interface, plain torch on the CPU. Only for the dry run: it checks the runner, not a kernel."""

    kind = "cpu"

    def __init__(self) -> None:
        import torch  # noqa: PLC0415

        self.torch = torch

    def gemv(
        self, x: "torch.Tensor", packed: "torch.Tensor", scales: "torch.Tensor", group_size: int, out: "torch.Tensor"
    ) -> "torch.Tensor":
        w = tq.dequantize(tq.unpack(packed), scales, group_size)
        out.copy_((x.float() @ w.t()).half())
        return out

    def dequant(
        self, packed: "torch.Tensor", scales: "torch.Tensor", group_size: int, out: "torch.Tensor"
    ) -> "torch.Tensor":
        out.copy_(tq.dequantize(tq.unpack(packed), scales, group_size).half())
        return out

    def device_info(self, _device: int = 0) -> dict[str, Any] | None:
        return None

    def kernel_info(self) -> list[dict[str, Any]]:
        return []

    def read_times(self, _nbytes: int, _blocks: int, _threads: int = 256, _reps: int = 30) -> list[float]:
        return []
