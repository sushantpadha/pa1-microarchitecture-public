# Task 2B -- SIMD width study

## Setup

- One SGEMM dot-product micro-kernel at four widths: scalar, SSE (128), AVX2
  (256), AVX-512 (512). Only the vector type changes; the register tile (4 rows
  of A x 2 rows of B) and loop order stay fixed, so any difference is width alone.
- Graded `matmul_simd.cpp` is the AVX2 one, pinned flags. SSE and AVX-512 are
  separate ungraded files (`-msse4.2` / `-mavx512f`). No 64-bit: x86-64 has no
  64-bit `float` SIMD (MMX is integer, deprecated).
- Instruction counts per call, from a driver with no naive reference in the
  counted run. Machine: Ryzen 7 7840HS (Zen 4), one core.
- Code `answers/task2b/`, data `answers/data/task2b.csv`, plot
  `answers/plots/task2b.png`.

## Table 2.1

We test square problems, M=N=K. 256 fits L2, 1024 is the graded size and spills
L2, 2048 is past L3.

| Metric | width (bits) | 256 | 1024 | 2048 |
|--------|--------------|-----|------|------|
| No SIMD -- instructions | 1   | 5.96e7 | 3.77e9 | 3.01e10 |
| No SIMD -- time (ms)    | 1   | 2.17 | 149.98 | 1260.03 |
| SIMD -- instructions | 128 | 9.86e6 | 5.82e8 | 4.61e9 |
|                      | 256 | 5.61e6 | 3.00e8 | 2.34e9 |
|                      | 512 | 3.65e6 | 1.62e8 | 1.22e9 |
| SIMD -- time (ms) | 128 | 0.58 | 35.85 | 404.06 |
|                   | 256 | 0.30 | 21.32 | 361.33 |
|                   | 512 | 0.28 | 17.83 | 340.93 |
| Speedup vs no SIMD | 128 | 3.7x | 4.2x | 3.1x |
|                    | 256 | 7.2x | 7.0x | 3.5x |
|                    | 512 | 7.7x | 8.4x | 3.7x |

Instruction reduction (naive / SIMD): ~6.5x / 13x / 25x for 128 / 256 / 512-bit.
The full 8-size sweep is in the CSV and the plot.

## What we found

- **Fewer instructions, close to the lane count:** ~6.5x at 128-bit, ~13x at
  256-bit, ~25x at 512-bit. (A bit above the lane count because scalar pays two
  ops per MAC and the vector path one FMA.)
- **Time speedup is smaller:** ~4x / 7x / 8x. The kernel does 6 loads per 8 FMAs,
  so it is load-bound, not FMA-bound -- a wider FMA does not help.
- **512-bit barely beats 256-bit** (7.0x to 8.4x at N=1024). Zen 4 splits a
  512-bit FMA into two 256-bit halves, so it cuts instructions, not cycles.
- **At N=2048 every width drops to ~3x.** The un-blocked kernel re-streams the
  16 MiB B matrix from DRAM per A-block, so it is memory-bound and width stops
  mattering. Cache blocking (Task 2A) fixes this.

## Answers

**Speedup trends across size and width.**
Wider is faster at every size, with diminishing returns (~4x / 7x / 8x, not the
4x / 8x / 16x the lanes suggest). Roughly flat across sizes until the kernel goes
DRAM-bound around N=2048, where all widths collapse to ~3x -- memory bandwidth is
the limit there, not width.

**Best width.**
AVX-512 is nominally best (~8.4x at N=1024) but only ~1.2x over AVX2 for twice
the lanes, because Zen 4 double-pumps 512-bit ops. So AVX2 is the practical
choice, and it is what the graded kernel uses.
