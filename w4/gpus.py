# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Datasheet numbers for GPUs I may run on. The peak bandwidth in the results comes from the device
attributes; this table is a cross-check, and the only source for the tensor-core peak."""

from typing import Any

# Matched against torch.cuda.get_device_name(), most specific entry first.
# bandwidth in GB/s; fp16 tensor-core peak with fp32 accumulation, dense, in TFLOPS.
DATASHEET: list[tuple[str, dict[str, float]]] = [
    ("H100 NVL", {"bandwidth_gbs": 3900.0, "fp16_tensor_tflops": 835.0}),
    ("H100 PCIe", {"bandwidth_gbs": 2000.0, "fp16_tensor_tflops": 756.0}),
    ("H100", {"bandwidth_gbs": 3350.0, "fp16_tensor_tflops": 989.0}),
    ("H200", {"bandwidth_gbs": 4800.0, "fp16_tensor_tflops": 989.0}),
    ("A100-SXM4-80GB", {"bandwidth_gbs": 2039.0, "fp16_tensor_tflops": 312.0}),
    ("A100 80GB PCIe", {"bandwidth_gbs": 1935.0, "fp16_tensor_tflops": 312.0}),
    ("A100", {"bandwidth_gbs": 1555.0, "fp16_tensor_tflops": 312.0}),
    ("L40S", {"bandwidth_gbs": 864.0, "fp16_tensor_tflops": 362.0}),
    ("L40", {"bandwidth_gbs": 864.0, "fp16_tensor_tflops": 181.0}),
    ("L4", {"bandwidth_gbs": 300.0, "fp16_tensor_tflops": 121.0}),
    ("T4", {"bandwidth_gbs": 320.0, "fp16_tensor_tflops": 65.0}),
]


def datasheet(name: str) -> dict[str, Any] | None:
    for key, values in DATASHEET:
        if key in name:
            return {"match": key, **values}
    return None
