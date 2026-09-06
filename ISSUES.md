# Open issues / things to check

## Major

### 1. Task 1A numbers were leak-corrupted; refreshed
The old Task 1A effectiveness table (and the loop-order table) used counts from
the leaky `prof.cpp` (it ran `conv_naive` inside the profiled process). The
inflation was large: naive at 2048^2 K3 read as 12.57e9 instructions, real value
is 7.92e9. I refreshed the tables from the leak-free `stage_bench.py`
(`answers/data/stages.csv`).

**This also changed the unroll story.** `conv_unroll.cpp` is now unrolled by 8
(was 4 when the old table was made). Unroll-8 is a real ~2.3 to 2.7x on its own,
not the ~1.05x the old text claimed. The Task 1A "Unroll factor" paragraph and
the unroll findings bullet were rewritten to match.

The `ky, kx, oy, ox` row of the loop-order table is a one-off measurement of a
non-committed variant. I could not re-verify it leak-free (there is no committed
stage for it). Left as-is; treat that row's exact numbers as approximate.

### 2. `conv_optimized` is slower than plain SIMD for K=5 at 2048^2
`stages.csv`: at 2048^2 K=5, `simd` runs in 3.88 ms (8.65x) but `optimized` takes
6.28 ms (5.62x) -- the combined kernel is *worse* than the plain 512-bit SIMD
kernel there. The K != 3 path in `conv_optimized.cpp` (2D tiling `TILE_H=16`,
2-row unroll) does not pay off for K=5 at large N. K=7 and K=9 are fine
(optimized ahead of simd). Worth a look before submission if K=5 large sizes are
graded. The Task 1D plot is K=3 only, so it does not show there.

### 3. `conv_tile.cpp` speedup is not a cache effect
With leak-free counts, plain `conv_reorder` already has a low miss rate at the
tested sizes (0.70% at 2048^2 K3 vs naive 1.36%). It streams one input row at a
time and reuses it while hot, so blocking adds nothing on the cache side. The
~1.3 to 1.45x that tiling gives is essentially what reorder gets on its own, plus
a bit from the narrower inner loop. The Task 1B answers say this plainly, and
frame the stage as "speedup achieved, but the limiting factor is scalar FMA
throughput" (which the assignment's Q3 explicitly allows).

## Plot check (all 4 report figures)

All four match the code and the tables. Notes:

- `tile_sweep.png` -- grid heatmap, `TILE_H` x `TILE_W` at 2048^2 K3. Best cell
  4x128 = 1.36x; miss rate lower toward wide `TILE_W`. Matches `data/tile_sweep.csv`
  and the 1B table.
- `tile_vs_size.png` -- 4x128 (committed) is the flattest/best line, ~1.4x across
  all N. The "K rows = L1 (N~2731)" marker is the pure-K-rows estimate; the real
  MPKI knee is a bit earlier (~1900), because the out row and halo also use L1.
  The MPKI panel is visibly noisy (run-to-run jitter on a shared core) -- the
  trend is right, individual points wobble ~5%.
- `simd_width.png` -- speedup and instruction-reduction vs N, per width, K3 and
  K5. Matches `data/simd_width.csv`.
- `technique_compare.png` -- log2 speedup vs N, K3, 5 techniques. Matches the 1D
  table.

## Minor

### 4. `report/sections/2c.tex` references a missing figure
`task2_technique_comparison.png` does not exist (Task 2C not started). pdflatex
shows a placeholder box, build still succeeds.

### 5. SIMD-width speedup wobble at N=4096 (Task 1C)
The 512-bit K=3 speedup dips at N=2048 to 3072 (~6.9x) then recovers at N=4096
(~7.8x). Run-to-run noise; not over-explained in the text.

### 6. `answers/plots/stages.png` is unreferenced
`plot.py` still writes it (speedup + MPKI vs N for all stages, K3). No report
section includes it -- `technique_compare.png` covers the same ground. Left as a
scratch artifact.
