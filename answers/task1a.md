# Task 1A -- Loop Reordering and Unrolling

## Details
- Machine: AMD Ryzen 7 7840HS (Zen 4)
- 1 thread pinned to core 1
- L1d = 32 KiB/core, L2 = 1 MiB/core, L3 = 16 MiB shared
- Flags: `-O2 -fno-tree-vectorize -mavx2 -mfma` (pinned)
- Timing: median of 7 reps from the harness
- Counters: `perf stat` on an isolated single-stage driver (`scripts/prof.sh`, 30 reps, no naive in the counted region).

## 1. What motivated the changes?

### A. General loop hygiene

The naive order is `oy, ox, ky, kx`, so the innermost loop is `kx` with trip count `K`
(3 or 5). Three basic things are wrong with that:

- **Stride-1 dimension not innermost.** `ox` is the contiguous direction in `in` and
  `out`. It should be the inner loop so the access pattern is one long unit-stride run.
  The prefetcher likes that.
- **Loop overhead.** A trip count of 3 means the increment, compare, and branch cost
  as much as the useful work. A long inner loop amortises them away.
- **Loop-invariant values.** With `ox` innermost, the kernel weight `ker[ky*K+kx]` and
  the row base pointers are constant in the inner loop and can be hoisted out.

Putting `ox` innermost fixes all three. Unrolling `ox` by 4 then cuts the overhead
further and gives 4 independent updates in flight for more ILP.

### B. Miss count for the three orders (N=1024, K=3)

A 64 B line holds 16 floats. The 3 input rows under the kernel are 3 x 4 KB = 12 KB,
which fits in the 32 KB L1. Count misses in units of `N^2 / 16`:

- **`oy, ox, ky, kx` (naive).** The kernel writes each output line once, in order:
  `N^2/16` misses. The 3 input rows stay in L1 while we work a row band, so we miss each
  input line once too: about `N^2/16`. Total ~ **2 N^2/16**. Not bad.
- **`ky, kx, oy, ox`.** For each of the K*K taps we sweep the whole image. Each sweep
  streams all of `in` and all of `out` (4 MB each), which fits no cache, so we pay
  `2 N^2/16` misses per sweep. Times K*K = **18 N^2/16**. About 9x worse.
- **`oy, ky, kx, ox` (chosen).** Per output row, the 3 input rows plus the output row
  are 16 KB and stay in L1 across all K*K taps of that row. So we only take compulsory
  misses: about **2 N^2/16**, same as naive -- but with the long inner loop, hoisted
  weight, and low loop overhead from part A.

So `oy, ky, kx, ox` keeps naive's miss count and drops the instruction overhead. We use
it for `conv_reorder` and `conv_unroll`.

## 2. Considerations while implementing

**Zeroing out.** With `kx,ky` no longer innermost, we touch each `out` cell many times.
So we zero it on the first touch.

**Choice of loop order.** We tested two orders:

| Order | Idea | 512^2 K3 | 2048^2 K3 | L1D MPKI @2048 |
|---|---|---|---|---|
| `ky, kx, oy, ox` | hoist both kernel loops fully out | 1.39x | 1.15x | 19.5 |
| `oy, ky, kx, ox` | keep one output row resident | 1.44x | 1.30x | 5.2 |

- `ky,kx,oy,ox` makes K*K full passes over the whole 16 MB `out` image. That fits in no
cache, so every pass goes to DRAM (MPKI ~20, roughly K*K times naive's miss rate). It is
memory-bandwidth-bound.

- `oy,ky,kx,ox` keeps the current output row (8 KB) and the K input rows it reads (~40 KB)
in L1/L2 across that row's K*K taps, and writes `out` once per row. That cuts the
effective `out` traffic too. We chose it for `conv_reorder` and `conv_unroll`.

**Unroll factor.** `W` is always a multiple of 8, so unrolling by 4 (or 8) divides evenly.
4 was enough to clear the loop-overhead bottleneck without spilling. 8 independent loads
would start to saturate the FP units themselves.

## 3. How effective -- and measured how?

**Primary metric:** speedup = median naive time / median stage time.

**Supporting metrics:** instruction count, IPC, L1D MPKI. These tell us *why* the speedup
is what it is.

| Workload | stage | speedup | instr | IPC | L1D MPKI |
|---|---|---|---|---|---|
| 512^2 K3 | naive | 1.00x | 0.79e9 | 5.51 | 1.80 |
| | reorder | 1.44x | 0.49e9 | 4.91 | 2.64 |
| | unroll | 1.52x | 0.34e9 | 3.64 | 3.81 |
| 1024^2 K3 | naive | 1.00x | 3.14e9 | 6.00 | 1.72 |
| | reorder | 1.36x | 1.94e9 | 4.45 | 2.93 |
| | unroll | 1.45x | 1.36e9 | 3.61 | 3.92 |
| 2048^2 K3 | naive | 1.00x | 12.57e9 | 5.76 | 2.57 |
| | reorder | 1.30x | 7.76e9 | 4.50 | 5.20 |
| | unroll | 1.29x | 5.42e9 | 3.11 | 7.88 |
| 512^2 K5 | naive | 1.00x | 1.74e9 | 5.68 | 0.79 |
| | reorder | 1.31x | 1.30e9 | 5.38 | 1.04 |
| | unroll | 1.34x | 0.90e9 | 3.84 | 1.51 |
| 2048^2 K5 | naive | 1.00x | 27.88e9 | 5.64 | 2.01 |
| | reorder | 1.27x | 20.75e9 | 5.26 | 3.11 |
| | unroll | 1.27x | 14.24e9 | 3.64 | 4.49 |

**Findings:**

- **Reordering removes 30-40% of the retired instructions.** The hoisting and the long
  inner loop pay off directly.
- **Unrolling removes another big slice** (7.8e9 to 5.4e9 at 2048^2), but IPC falls
  (4.5 to 3.1) and MPKI rises. The kernel now does the same memory traffic with far
  fewer instructions, so it is more memory-bound. We get a further ~1.05x at small
  sizes but nothing at 2048^2 (1.30x to 1.29x, a touch worse at K3).
- **The gain shrinks as the matrix grows** (1.44x to 1.30x for reorder, K3). At 512^2 the
  ~3 MiB working set is near L3 and the kernel is still partly instruction-bound, so
  cutting instructions helps a lot. At 2048^2 the 16 MiB `out` exceeds L3 and we are
  memory-bandwidth-bound again.
- **`oy,ky,kx,ox` beats `ky,kx,oy,ox`.** It gets real reuse: the K input rows (K x 8 KiB
  at W=2048) nearly fit in L1D, so the K*K taps reread rows that the previous `ox` sweep
  already loaded. The other order gets no such reuse, and its speedup is much lower.