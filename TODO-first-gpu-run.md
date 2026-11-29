# What to check on the first GPU run

The list below is for each new GPU. The first run was on an RTX 3050 Laptop GPU on 30 Nov 2026; what
it showed is at the end. The T4 and H100 runs are still open.

## Build

- [ ] `load_inline` builds on Colab (needs nvcc and ninja; the notebook installs ninja). Note how long it takes.
- [ ] `kernel_resources` in results.json: registers per kernel and `local_bytes`. In the CI
      compile, `w4_gemv_kernel<2>` spills 4 bytes (48 registers; nvcc 12.8 on sm_80 and sm_90,
      nvcc 13.5 on sm_90). Every other
      kernel spills nothing. Check whether batch 2 looks out of line in the sweep; if it does,
      try `#pragma unroll 1` on the chunk loop or a register hint.

## GPU facts

- [ ] `gpu.memory_clock_khz` and `gpu.bus_width_bits` are not null. If they are, the driver no
      longer reports them and the peak came from the datasheet table (`peak_bandwidth_source`).
- [ ] `gpu.peak_bandwidth_gbs` agrees with `datasheet_bandwidth_gbs` (T4 320 GB/s; H100 SXM 3350 GB/s, PCIe 2000 GB/s).
- [ ] The plain read kernel (`read_bandwidth`) gives a plausible share of peak, clearly below 100%.

## Correctness

- [ ] Every case in `correctness` has `passed: true`.
- [ ] If the fused kernel fails and the naive path passes, the bug is in the fused kernel (index
      math or nibble order). If both fail, look at the packing on the GPU first.
- [ ] Batch 3 and batch 40 pass (runtime batch below the template size; the loop over slices of 32).
- [ ] The odd shape 1001 x 384 passes (the last block has one row past N) and 8 x 128 passes.
- [ ] `quantization[0].matches_numpy` is true: torch on the GPU quantizes to the same bits as NumPy.
- [ ] The tolerances in `run_bench.py` were set before the first run. Do not loosen them to make
      a case pass; find the cause.
- [ ] On the H100, tinygemm passes. If it fails, the first suspect is the byte order of its packer
      (`q[:, ::2] << 4 | q[:, 1::2]` in `w4/torch_quant.py`).

## Timing

- [ ] `timing_mode` is `cuda_graph` everywhere and no record has a `graph_error`.
- [ ] `weight_copies` is above 1 where the weights fit in L2, and `pct_peak_bandwidth` is never
      above 100. A value above 100 means the weights came from L2.
- [ ] fp16 cuBLAS at batch 1 lands near the read kernel's bandwidth. If not, the comparison is unfair to it.
- [ ] The p10 to p90 spread is small against the median. If not, rerun with `--reps 200`.
- [ ] The fused kernel's time is flat at small batches and rises after some batch. Compare that
      batch with the predicted one in the report.
- [ ] If the fused kernel is far below the read kernel at batch 1, profile it on the H100 with
      Nsight Compute (`ncu --set full`; Colab does not allow profiler counters) before changing it.

## After the run

- [ ] Copy `results.json` to `results/t4/` (later `results/h100/`) and commit it.
- [ ] `python -m w4.report results/t4/results.json --readme README.md --tag t4`, read the tables, then
      write the sentences about them in the README from the file, nothing from memory.
- [ ] Add a CI step `python -m w4.report results/t4/results.json --readme README.md --tag t4 --check`.
- [ ] Note `wall_time_s` and replace the run time estimate below with it.

## Expected run time (estimate, not measured)

Colab T4: about 2 minutes for the build and 3 to 8 minutes for the run. H100: about 1 to 2 minutes
for the build and 2 to 4 minutes for the run, with tinygemm included.

## Where to run (notes of 28 Nov 2026)

- Colab in her application account is blocked until its Google storage is freed (Drive quota exceeded on upload).
- Her PC has an RTX 3050 Laptop GPU (4 GB, sm_86), CUDA 13.0 nvcc and MSVC 14.44. What is missing is torch for
  CUDA 13.0 (`torch==2.12.0+cu130`, about 3 GB from download-r2.pytorch.org); the download stalled on a slow line.
  With torch in `C:\Users\nuba\.venvs\cuda`, run from a `vcvars64` shell with `TORCH_CUDA_ARCH_LIST=8.6` and
  `--out results/rtx3050-laptop`. The peak bandwidth then comes from the driver: the datasheet table has no entry
  for this laptop part.

## What the laptop run showed (RTX 3050 Laptop GPU, 30 Nov 2026, `results/rtx3050-laptop/`)

- Build: `load_inline` built on Windows with MSVC 14.44 and nvcc 13.0 for sm_86 in about a minute
  (52.6 s in a separate build before the run; the run itself reported "ready after 39 s").
- `w4_gemv_kernel<2>` spills 8 bytes here (48 registers), against 4 bytes in the CI compile; every
  other kernel spills nothing. Batch 2 is not out of line in the sweep: it is between batch 1 and
  batch 4 on three layers and faster than batch 1 on 8192 x 8192, where the clock changed most.
- GPU facts: memory clock 5501 MHz and bus width 128 bits from the driver, so the peak (176 GB/s)
  came from the device attributes; there is no datasheet entry for this laptop part. The plain read
  kernel reached 167 GB/s, 94.6 % of peak.
- Correctness: all 144 cases passed, including batches 3 and 40 and the shapes 1001 x 384 and
  8 x 128. torch on the GPU quantized to the same bits as NumPy. tinygemm passed on sm_86.
- Timing: every record is `cuda_graph`, no `graph_error`. Every layer is larger than three times
  the 1.5 MB L2, so `weight_copies` is 1 everywhere, and no `pct_peak_bandwidth` is above 100.
- fp16 cuBLAS at batch 1 reached 153 GB/s on 4096 x 4096, near the read kernel; on the other three
  layers its medians are far lower (67 to 82 GB/s) while its fastest repetitions reach 95 to 157 GB/s.
- The spread is not small: p10 to p90 is up to 113 % of the median. The cause is the clock, not the
  number of repetitions: in `gpu-log.csv` the SM clock moved between 307 and 1867 MHz under load,
  with power capping and thermal slowdown reported. More repetitions (`--reps 200`) would keep the
  GPU busy longer and throttle it more, so they would not help on this machine.
- The fused kernel's time rises from batch 2 or 4 on, against a prediction of batch 5 at the
  driver's 1057 MHz clock rate; with the clock moving this much, the comparison is not a test.
- At batch 1 the fused kernel's medians are 38 to 65 % of the read kernel's bandwidth, its fastest
  repetitions 93 to 102 %. Profiling with Nsight Compute is still to do, preferably on a GPU that
  holds its clock.
- Run time: 69 s in all, including the build.
