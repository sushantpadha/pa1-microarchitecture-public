# Task 1A -- Loop Reordering and Unrolling

## Details
- Machine: AMD Ryzen 7 7840HS (Zen 4)
- 1 thread pinned to core 1
- L1d = 32 KiB/core, L2 = 1 MiB/core, L3 = 16 MiB shared
- Flags: `-O2 -fno-tree-vectorize -mavx2 -mfma` (pinned)
- Timing: median of 7 reps from the harness
- Counters: `perf stat` on an isolated single-stage driver (`scripts/prof.sh`, 30 reps, no naive in the counted region).

## 1. What motivated the changes?

The naive kernel's innermost loop is over `kx`, so it has trip count `K` (3 or 5). That is
the wrong loop to have innermost:

- **Loop overhead is high.** For every `K` useful multiply-adds the CPU also runs an
  increment, a compare, and a branch, plus the address arithmetic for
  `in[(oy+ky)*stride + (ox+kx)]` and the reload of `ker[ky*K+kx]`. With `K=3` that
  overhead is a large fraction of the work.
- **The stride-1 streaming dimension (`ox`) is actually three loops deep, ruining effectively seen stride.**
  The hardware prefetcher helps much more with a long, contiguous inner loop.
- **Hoisting of variables** can be done within some loops hence I do it.

These are all fixed by putting `ox` as innermost loop.

Then, for unrolling idea:
    Unrolling the `ox` loop by 4 further reduces loop overhead and increases amount of independent work
    (four independent `o[ox+i]` updates at once) to get more ILP.

## 2. Considerations while implementing

**Zeroing out.** Since `kx,ky` are not innermost, we are touching same cell in `out` multiple times.
So we need to zero out on first touch.

**Choice of loop order.** Two orders were tested:

| Order | Idea | 512² K3 | 2048² K3 | L1D MPKI @2048 |
|---|---|---|---|---|
| `ky, kx, oy, ox` | hoist both kernel loops fully out | 1.39x | 1.15x | 19.5 |
| `oy, ky, kx, ox` | keep one output row resident | 1.44x | 1.30x | 5.2 |

- `ky,kx,oy,ox` makes `K*K` full passes over the whole 16 MB `out` image, which does not fit
in any cache, so every pass touches DRAM (MPKI ~20, roughly `K*K` the miss rate of
naive). It is memory-bandwidth-bound.

- `oy,ky,kx,ox` keeps the current output row (8 KB) and the `K` input rows (~40KB) it reads resident in L1/L2 across that
row's `K*K` taps, and writes `out` in a single pass for one row, so it reduces effective `out` traffic as well.
It was chosen for the submitted `conv_reorder` and `conv_unroll`.

**Unroll factor.** `W` is always a multiple of 8, so unrolling by 4 (or 8) divides evenly.
4 was enough to remove the loop-overhead bottleneck without spilling. 8 independent loads would start to saturate
FP units themselves.

## 3. How effective -- and measured how?

**Primary metric**: speedup = median wall-clock time of naive / median wall-clock time of the stage

**Useful metrics:** instruction count, IPC and L1D MPKI. These
explain *why* the speedup is what it is.

| Workload | stage | speedup | instr | IPC | L1D MPKI |
|---|---|---|---|---|---|
| 512² K3 | naive | 1.00x | 0.79e9 | 5.51 | 1.80 |
| | reorder | 1.44x | 0.49e9 | 4.91 | 2.64 |
| | unroll | 1.52x | 0.34e9 | 3.64 | 3.81 |
| 1024² K3 | naive | 1.00x | 3.14e9 | 6.00 | 1.72 |
| | reorder | 1.36x | 1.94e9 | 4.45 | 2.93 |
| | unroll | 1.45x | 1.36e9 | 3.61 | 3.92 |
| 2048² K3 | naive | 1.00x | 12.57e9 | 5.76 | 2.57 |
| | reorder | 1.30x | 7.76e9 | 4.50 | 5.20 |
| | unroll | 1.29x | 5.42e9 | 3.11 | 7.88 |
| 512² K5 | naive | 1.00x | 1.74e9 | 5.68 | 0.79 |
| | reorder | 1.31x | 1.30e9 | 5.38 | 1.04 |
| | unroll | 1.34x | 0.90e9 | 3.84 | 1.51 |
| 2048² K5 | naive | 1.00x | 27.88e9 | 5.64 | 2.01 |
| | reorder | 1.27x | 20.75e9 | 5.26 | 3.11 |
| | unroll | 1.27x | 14.24e9 | 3.64 | 4.49 |

**Findings:**

- **Reordering removes 30–40 % of the retired instructions**
- **Unrolling removes another large slice of instructions** (7.8e9 → 5.4e9) but IPC falls
  (4.5 → 3.1) and MPKI rises. The kernel is now doing the same memory traffic with far
  fewer instructions, so it is more memory-bound. Net effect: a further ~1.05–1.06x at
  small sizes, but essentially **nothing at 2048²** (1.30x → 1.29x, marginally worse at
  K3).
- **The relative improvement shrinks as the size grows** (1.44x → 1.30x for reorder, K3). At
  512² the ~3 MiB working set is close to L3 and the kernel is still partly
  instruction-bound, so cutting instructions helps a lot. At 2048² the 16 MiB `out`
  exceeds L3 so we become memory-bandwidth-bound again. Also row size is smaller so `K` batch of rows (in reorder code)
  can fully fit in L1D.
- **(Data omitted for this one) The `oy ky kx ox` loop reordering provides better results than `ky kx oy ox`**.
  The former provides better reuse since a `K` batch of rows (K*8 KiB at W=2048) almost (not fully) fits in L1D offering great
  reuse in the `ky kx` loop iterations, of the data fetched in previous full iteration of `ox` loop. The latter
  offers no such reuse. These speedup values are much lower in the latter case!