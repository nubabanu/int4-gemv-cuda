# Decisions

Each entry: what was chosen, why, and what was rejected. The design of the kernels, the timing and
the bandwidth limit is explained in the README under "What is measured"; the entries below are the
choices made for the first GPU run.

## The first GPU run is on a laptop

The first run is on an NVIDIA GeForce RTX 3050 Laptop GPU (GA107, sm_86, 16 SMs, 4 GB GDDR6 on a
128-bit bus, 1.5 MB L2) under Windows 11, because the Colab T4 of the plan was not available
(`TODO-first-gpu-run.md`). Its results are in `results/rtx3050-laptop/` and the README labels them
as a laptop GPU result. Rejected: waiting for the T4, which would leave the kernels unrun.

## Build: torch 2.12.0+cu130 with the CUDA 13.0 nvcc and MSVC 14.44

`load_inline` compiles with the nvcc on the machine, and torch refuses a CUDA toolkit whose major
version differs from the one torch was built with, so the torch wheel is the cu130 build that
matches the installed nvcc 13.0. The host compiler is MSVC 14.44 from Visual Studio 2022, set up
with `vcvars64.bat`, which `load_inline` needs on Windows. `TORCH_CUDA_ARCH_LIST=8.6` compiles for
this GPU only, which keeps the build to about a minute. Rejected: building for every architecture
(slower, and only sm_86 runs here).

## The same settings as planned for the T4 and the H100

All four layer shapes, batches 1 to 32, 50 repetitions, 3 ms per repetition, seed 0, the edge
shapes and torch's tinygemm (the GPU is sm_86, so compute capability 8.0 or newer). Nothing was
changed for the laptop, so its tables can be compared with later runs. Rejected: `--quick`, which
would leave out the batch sweep.

## The peak bandwidth comes from the device attributes

There is no datasheet entry for this GPU in `w4/gpus.py`: laptop makers set the memory clock of
the RTX 3050 Laptop GPU, so one datasheet value would be wrong for some laptops. The runner reads
the memory clock and bus width from the driver instead, and the plain read kernel measures what is
reachable. Rejected: adding a datasheet value I cannot tie to this laptop.

## A GPU log next to the results

The laptop GPU shares its cooling with the CPU, and in a Warp run earlier the same evening it held
an SM clock of 307 MHz at 98 C under software thermal slowdown. A slow SM clock can make the 4-bit
kernel compute bound, which changes what the tables mean. So `nvidia-smi` logs temperature, clocks,
power and throttle reasons once a second during the run into `results/rtx3050-laptop/gpu-log.csv`,
and the README states the clocks of the run from it (307 to 1867 MHz under load). Rejected: one
reading before the run, which cannot show throttling during it.

## No rerun with more repetitions

`TODO-first-gpu-run.md` says to rerun with `--reps 200` when the spread is large. Here the spread
comes from the clock moving, and 200 repetitions would keep the GPU busy four times as long and
heat it more. The run is kept as it is, with the log, and the README says which numbers the clock
changes affect. Rejected: a rerun that cannot remove the cause.
