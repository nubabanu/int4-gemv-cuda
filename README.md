# int4-gemv-cuda

How close to the memory-bandwidth limit can a CUDA kernel I write myself get for LLM decode with
4-bit weights?

When a language model generates one token for one user, every weight of a layer is read once and
used for one multiply and one add. The GPU spends its time waiting for memory, not computing. So
the speed limit of decode is the memory bandwidth, and 4-bit weights help because they are fewer
bytes. In [sql-under-compression](https://github.com/zuhalsicim/sql-under-compression) I measured
what 4-bit costs in accuracy (3.2 points on Spider for q4_k_m). This repository looks at the other
side, what 4-bit buys in speed, at the level of one kernel.

The kernel reads 4-bit weights with group-wise float16 scales, unpacks them in registers and
multiplies in float32. I compare it with the obvious way (dequantize to float16, then cuBLAS) and
with plain float16 cuBLAS, on the layer shapes of 7B and 70B class models, for batch sizes 1 to 32.
Every result is checked against a float64 reference.

## Results

The tables below are written by `python -m w4.report` from the result files. There are no GPU
numbers yet. The CUDA code compiles in CI and everything around it is tested on a CPU, but the
kernels have not run on a GPU. `TODO-first-gpu-run.md` lists what that first run has to confirm.

### Colab T4

<!-- results:t4:start -->

**PLACEHOLDER, NOT RUN YET.** This block will be replaced by the tables from `results/t4/results.json`.

<!-- results:t4:end -->

### H100

<!-- results:h100:start -->

**PLACEHOLDER, NOT RUN YET.** This block will be replaced by the tables from `results/h100/results.json`.

<!-- results:h100:end -->

## What is measured

### The weight format

A weight matrix W has N rows (output features) and K columns (input features), and a layer computes
y = x W^T for a batch of M rows of x. Each row of W is cut into groups of 128 columns. A group has one
float16 scale s, the largest absolute weight of the group divided by 7. A weight is stored as a
4-bit number q from 0 to 15 and means (q - 8) times s. Eight of them go into one 32-bit word. This
is the symmetric format that GPTQ and Marlin use with group size 128. It costs 4.125 bits per
weight, so a 4096 x 4096 layer is 8.65 MB instead of 33.55 MB in float16.

`w4/quant.py` is the NumPy version of this format and the reference for everything else.
`w4/torch_quant.py` does the same in torch, and the tests check that both give the same bits.

### The kernels

All CUDA code is in `w4/csrc/kernels.cuh`. It is compiled at run time with
`torch.utils.cpp_extension.load_inline`, so it runs in a notebook.

The fused kernel computes two output features per block of 128 threads. The threads split K
between them: each one loads 32 weights with one 128-bit load, so a warp reads 512 consecutive bytes
of a row at a time. A 4-bit value becomes a float with one bit operation and one subtraction (the
value is written into the mantissa of 2^23, and 2^23 + 8 is subtracted). For each word of 8 weights
and each batch row the thread forms the dot product with x, then multiplies it by the group scale
once. x is loaded with 128-bit loads too and stays in the L1 and L2 caches, because every block
reads the same x. At the end the partial sums are added with warp shuffles and shared memory. The
batch size is a template parameter (1, 2, 4, 8, 16, 32), larger batches run in slices of 32.
`w4/quant.py:kernel_order_gemv` repeats the same arithmetic in the same order in NumPy, and the
tests check it against the reference.

The naive path first writes the whole layer as float16 with a small dequantize kernel and then
calls cuBLAS through `torch.mm`. The float16 baseline is `torch.mm` on the original float16
weights. On GPUs with compute capability 8.0 or newer the runner also times torch's own 4-bit
kernel (`aten._weight_int4pack_mm`, called tinygemm), which takes bfloat16 inputs.

### Correctness

Every kernel output is compared with a float64 product. For the 4-bit kernels the reference uses
the same 4-bit weights, so the comparison shows the error of the kernel and nothing else. The
float16 baseline is compared with the float64 product of its own weights. The runner reports the
largest absolute error, the same divided by the largest output, and the relative error over the
whole output (Frobenius norm). A case passes below fixed tolerances that are written in
`run_bench.py` and in every result file. Besides the timed batch sizes it checks batch 3 (not a
template size), batch 40 (two launches) and two small odd shapes.

Separately, the runner measures the error of the format itself: the dequantized weights and the
layer output against the original float16 weights.

The weights are random, normal with standard deviation 0.02, and x is standard normal.

### Timing

Each measurement is a CUDA graph of many launches, replayed 50 times between two CUDA events. The
launches cycle through enough copies of the weights to fill three times the L2 cache, so each
launch reads its weights from memory and not from the cache. Activations stay in the cache, as
they would in a model. The tables show the median time per launch and the 10th to 90th percentile
over the 50 replays.

### The bandwidth limit

Every kernel must at least read its weights once, read x and write y. Achieved bandwidth is that
minimum number of bytes divided by the measured time. The peak is the theoretical bandwidth of the
GPU from its device attributes (memory clock times bus width times 2), and the runner also measures
what a plain read kernel reaches on the same GPU, which is the more honest ceiling.

The batch sweep shows where the fused kernel stops being bandwidth bound. While it is, the time
hardly changes with the batch, because the bytes hardly change. The report marks the first batch
whose time is more than 1.2 times the batch 1 time and puts next to it a prediction from counting
the float32 instructions per weight (one to unpack it, one per batch row to multiply and add, and
one per 8 weights and batch row for the scale) against the float32 throughput of the GPU.

## Run it

On Colab, open `colab_standalone.ipynb` and pick a T4 runtime. It writes all source files from its
cells, builds the extension and runs the benchmark. `colab.ipynb` does the same by cloning this
repository. Both download `results.json` at the end.

On any machine with an NVIDIA GPU, torch with CUDA and nvcc:

```
pip install -r requirements.txt
python run_bench.py --out results/<gpu>
python -m w4.report results/<gpu>/results.json --readme README.md --tag <gpu>
```

`--quick` runs two shapes and two batch sizes. Without a GPU, `pytest` runs the tests and
`python run_bench.py --dry-run --out dry-run-results` runs the whole runner with CPU stand-ins for
the kernels (its numbers mean nothing). CI does both and also compiles the CUDA code with nvcc 12.8
and 13.5 for sm_75, sm_80 and sm_90, and prints the registers and spills of every kernel.

## Limits

The weights are random. Speed does not depend on the values, but the error of the 4-bit format
does, and real LLM weights have outliers that random normal weights do not have. The format error
here is not the error on a real model.

The format is symmetric with one scale per group and no zero points. Formats with zero points or
reordered columns need a few more bytes and instructions.

The fused kernel uses the float32 units, not tensor cores. Once the batch is past the point where it
stops being bandwidth bound, a tensor-core kernel such as Marlin is the right tool. I did not write
one.

Each layer is timed alone. In a model, kernels run back to back and the cache holds other data,
so whole-model numbers will differ.

The theoretical peak bandwidth is not reachable in practice. That is why the plain read kernel is
measured as well.

The Colab T4 is a shared machine whose clocks can change during a run.

tinygemm reads a bfloat16 scale and a bfloat16 zero per group, 2 bytes more than this format.
Its bandwidth is counted with the bytes of this format, so it is slightly understated.

## Files

- `w4/csrc/kernels.cuh`, the CUDA kernels; `w4/csrc/binding.cu`, the torch entry points
- `w4/quant.py`, the NumPy reference; `w4/torch_quant.py`, the same in torch
- `w4/roofline.py`, bytes, operations and limits; `w4/gpus.py`, datasheet values for a cross-check
- `w4/bench.py`, timing; `w4/schema.py`, the layout of `results.json`; `w4/report.py`, the tables
- `run_bench.py`, the runner; `scripts/compile_check.py`, the nvcc check in CI
- `scripts/make_notebooks.py` writes both notebooks from the source files
- `TODO-first-gpu-run.md`, what to check on the first GPU run
