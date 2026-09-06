# Task 1D -- Combining techniques

Setup: Zen 4, one core. Speedups from `scripts/stage_bench.py`
(`data/stages.csv`). Plot: `scripts/plot_technique.py` ->
`plots/technique_compare.png`.

## Combined implementation

`conv_optimized` stacks all four techniques: loop reordering, loop unrolling,
cache tiling, 512-bit SIMD. It is the "tiling + SIMD" line in the plot, with
reorder and unroll on top. Speedup vs naive, K=3:

| N | reorder | unroll | tile | SIMD | combined |
|---|---|---|---|---|---|
| 256 | 1.47x | 2.48x | 1.34x | 9.79x | 24.0x |
| 512 | 1.43x | 2.67x | 1.40x | 9.51x | 23.1x |
| 1024 | 1.39x | 2.61x | 1.30x | 8.97x | 20.0x |
| 2048 | 1.25x | 2.32x | 1.36x | 7.42x | 9.6x |

## Findings

- **Each technique kills a different bottleneck.** Reorder fixes the loop
  structure, unroll hides FMA latency, tiling protects L1 reuse, SIMD does 16
  columns per instruction. SIMD is the big one because the naive kernel is
  compute-bound.
- **Combined beats every single technique, and beats their sum.** At N=1024 the
  combined speedup is 20.0x; the four individual speedups add to only
  1.39 + 2.61 + 1.30 + 8.97 = 14.3x. SIMD alone still runs a naive-style loop
  with redundant address math; put the good loop structure and tiling under it
  and the vector units stay fed. Instruction count shows it: at N=1024 K=3, naive
  is 1.98e9, SIMD alone is 176e6, combined is 94.4e6 -- about half of SIMD alone.
- **The synergy is gone at N=2048.** Combined is 9.6x, below the sum
  1.25 + 2.32 + 1.36 + 7.42 = 12.4x. The 16 MiB output no longer fits L3, so the
  kernel is memory-bound and no technique helps much. Same trend as every earlier
  stage: the speedup fades once N passes the last cache level.
