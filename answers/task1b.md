# Task 1B -- Tiling

Setup: Zen 4, one core. Flags `-O2 -fno-tree-vectorize -mavx2 -mfma`. Time =
harness median of 7. Counters from an isolated driver with no naive call in the
counted run. MPKI = L1-D misses per 1000 instructions; miss rate = misses per
load.

## 1. Profiling the baseline

L1-D cache: 32 KiB/core, 64 B lines, 8-way.

Naive L1-D MPKI:

| Workload | miss rate | MPKI |
|---|---|---|
| 256^2 to 1024^2, K=3 | ~0.8% | 1.7 |
| 2048^2, K=3 | 1.4% | 2.8 |
| 256^2 to 1024^2, K=5 | ~0.4% | 1.0 |
| 2048^2, K=5 | 0.8% | 2.0 |

The K x K window slides by one column per pixel, so almost every input line is
still in L1 from the pixels just computed. The misses left are compulsory. The
rate jumps at 2048^2 because the K input rows under the kernel (~24 KiB at K=3)
no longer fit in the 32 KiB L1.

## 2. Tiled implementation

`conv_tile.cpp` blocks the output into `TILE_H x TILE_W` tiles, with
`conv_reorder`'s loop order inside a tile. Committed: 4 x 128. Speedup vs naive
at 2048^2 K=3 over the shape grid:

| TILE_H \ TILE_W | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| 4 | 1.22 | 1.33 | **1.36** | 1.27 | 1.24 | 1.21 |
| 8 | 1.22 | 1.29 | 1.33 | 1.22 | 1.16 | 1.18 |
| 16 | 1.14 | 1.25 | 1.22 | 1.12 | 1.16 | 1.15 |
| 32 | 0.68 | 1.21 | 1.14 | 1.18 | 1.16 | 1.17 |

- **`TILE_W` 64 to 128 is best.** Smaller wastes time on per-tile setup; larger
  crowds L1.
- **`TILE_H` does not help.** Best is `TILE_H = 4`. Once the strip is narrow its
  K input rows already fit L1, so a taller tile has no extra reuse to capture.
- **The speedup is not a cache effect.** The fast narrow-TW tiles have a slightly
  higher miss rate than the slow wide ones. What they buy is a short inner loop
  and a small out strip that stays hot across the K*K passes. ~1.3x, about what
  plain reorder gets alone.

## 3. Across matrix sizes

| N | naive MPKI | tiled MPKI (4x128) | tiled miss rate | speedup |
|---|---|---|---|---|
| 256 | 1.7 | 2.7 | 0.57% | 1.45x |
| 1024 | 1.7 | 3.7 | 0.76% | 1.40x |
| 2048 | 2.8 | 3.8 | 0.79% | 1.36x |
| 4096 | 2.9 | 3.6 | 0.76% | 1.40x |

Naive MPKI knees near N ~ 2000 where the K input rows outgrow L1. The tiled
kernel's working set does not depend on N, so its speedup stays flat at ~1.4x. It
never becomes DRAM-bound; the limit is scalar FMA throughput.

Plots: `plots/tile_sweep.png`, `plots/tile_vs_size.png`.

## 4. Questions

**1. MPKI change, naive to tiled.**
MPKI goes up, 2.8 to 4.0 at 2048^2 K=3. That is an artifact: tiling drops
instructions ~38% (hoisted weight and pointers) while misses drop by less, so
misses/instructions rises. The miss rate -- misses per load -- is the honest
metric, and it falls from 1.4% to 0.8%. At K=5 the tiled MPKI comes out below
naive (1.8 vs 2.0).

**2. MPKI vs tile size and matrix size.**
Tile size: flat ~3.8 to 4.0 for `TILE_W` 64 to 256. Wide `TILE_W` has a lower
MPKI because it approaches plain reorder (whose K rows fit L1), but it is slower.
Matrix size: naive MPKI knees where the K reused input rows cross L1 capacity
(N ~ 2000); the tiled rate stays roughly flat because its working set is fixed.

**3. Speedup.**
Yes, but small: ~1.4x, flat from N=256 to 4096. It comes from ~38% fewer
instructions and a short unit-stride inner loop, not from cache blocking.
`conv_reorder` already streams one input row at a time and reuses it while hot,
so its miss rate stays low (0.7% at 2048^2 vs naive 1.4%) with no blocking at
all. Tiling cannot do better than that here. Limiting factor: scalar FMA
throughput, no vectorization. Fix: SIMD (Task 1C).
