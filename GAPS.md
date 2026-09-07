# Report gaps and open issues

From a full pass over `CS683_PA1_2026.md` and every report section (2026-09-07).
Not blockers for submission unless marked. Fixed items are in the git log; this
file is only what remains.

## Significant -- data / text inconsistencies

1. **1A speedup table is stale.** `report/sections/1a.tex` "How effective" table
   (reorder 1.40x, unroll 2.77x @ 1024) matches neither `answers/data/stages.csv`
   (1.36x / 2.60x) nor 1A's own "Considerations" table. Regenerate that table from
   the current `stages.csv`, or delete it and point to the Task 1D figure.

2. **Same speedup, three different values across 1A / 1C / 1D.**
   - unroll-alone @ 1024 K3: 2.77x (1A) / 2.60x (stages.csv) / 2.38x (1D
     `technique_k3.csv`).
   - SIMD-alone @ 1024 K3: 9.6x (1C, isolated min-task-clock, matches
     `simd_width.csv` exactly) / 8.65x (1D, harness).
   Different measurement methods and thermal states. Pick one number per quantity
   or add a "measured by method X, see section Y" note.

3. **Instruction-count units differ, unlabeled.** 1A / 1D report totals over the
   20-repetition counted run (naive @ 1024 K3 = 1.98e9). 1C reports per call
   (98.0e6). Same workload, 20x apart. Add "(20-rep run total)" to `\setupnote`
   in `common.tex`, or divide 1A/1D by 20.

4. **1D synergy claim is weak.** The doc asks to show "combined > sum of individual
   optimizations". 1D only says "faster than any individual". The data does not
   cleanly support a >-sum / >-product claim (combined 16.3x vs unroll 2.4x x SIMD
   8.65x ~ 20x). Either soften the doc's framing explicitly or drop the synergy
   language.

5. **1D non-temporal stores: off-by-one in the prose.** "For N <= 1536 ... stream
   version slower" -- but the table shows N=1536 at 1.01x (break-even). Should read
   "N <= 1024".

## Significant -- missing analysis

6. **2C is missing the SIMD-width study.** The doc says "repeat ALL 2A and 2B
   analyses" for the combined kernel. `matmul_optimized` is fixed at the widest
   width the machine has (AVX2 on the Intel box, no variants), so a real sweep is
   not possible without new code. Minimum fix: one sentence in 2C deferring to
   Task 2B and stating the kernel width.

7. **2A / 2C do not state the Intel machine's cache sizes.** `\setupnote` gives the
   AMD sizes (L1d 32 KiB, L2 1 MiB, L3 16 MiB). 2A/2C run on an Intel i7-14650HX
   (P-core: L1d 48 KiB, L2 2 MiB, L3 30 MiB). The "B fits / does not fit L2" claims
   in 2C cannot be checked without these. Add one line to the 2A setup.

## Minor

8. **1B: tiled MPKI >= naive at N = 1024 and 1536** (1.7 vs 1.6; 2.0 vs 1.7), but
   the prose says tiling "improves" locality. True only at N >= 2048. "Stabilizes"
   is correct; soften "improves" for small N.

9. **1B: `tile_vs_size.png` shows three tile shapes** (4x512, 4x128, 8x512); the
   text discusses only the committed 4x512.

10. **2B: the "8.4x near N=768" claim is figure-only**, not in the results table
    (which has 256 / 1024 / 2048). Add the 768 column or say "(see figure)".

11. **2A and 2C both state the optimized-kernel prefetch tuning** (distance ~32,
    T0). Structurally 2A should cover `matmul_prefetch` only and 2C
    `matmul_optimized`; currently 2A's "Optimal parameters" and its figure mix
    both. Cosmetic.

12. **Machine split is stated per-section but nowhere at report level.** Task 1 and
    Task 2B on AMD Ryzen 7 7840HS; Task 2A and 2C on Intel i7-14650HX (the doc
    requires Intel for software prefetching, so this is correct, just not
    signposted).

## Pending measurements

13. **The 2A re-run (`report_bench_2a.sh`, in `task2/report_data_2a/`) has times
    only -- no hardware counters.** Its `perf stat` did not capture HW events
    (likely no `sudo` on the perf calls). The L1/L2/LLC-miss table in 2A's "CPU
    metrics" still comes from the earlier good run (`pfonoff.csv`). If a clean
    counter re-run is wanted, `report_bench_2a.sh` needs its `perf` calls run under
    sudo. The naive-HWPF and pflevel-outlier fixes from that run are already
    merged.

14. **`task2/report_data_2a/` is an untracked stray directory** from that run
    (nested `report_data/report_data/`). Delete it once its useful rows are
    confirmed merged.

## Verified OK -- no action

- FLAG A (submit.sh): `prefetch_raw` fully removed from `matmul.h` / `Makefile` /
  `main.cpp` (commits `1bd455e`, `c3890b2`). Check A passes.
- FLAG B: `plots/` has all 5 canonical PNGs. Check B passes.
- `conv_reorder.cpp` loop order is `oy, ky, kx, ox` -- matches the 1A text.
- 1C table == `simd_width.csv` exactly.
- 2A L1/L2/LLC table == `pfonoff.csv` exactly.
- 2B table == `task2b.csv` exactly.
- 2C throughput + L2-miss tables == `size.csv` exactly.
- `README.md`, both report PDFs present.
