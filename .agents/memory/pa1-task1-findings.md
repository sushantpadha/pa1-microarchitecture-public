---
name: pa1-task1-findings
description: Task 1 convolution - measured results and what each stage taught
metadata: 
  node_type: memory
  type: project
  originSessionId: d3fdae7f-bd7e-4f3c-99b6-713b3589a305
  modified: 2026-09-06T12:32:10.996Z
---

Convolution: out[y,x] = sum over K*K taps of in[y+ky,x+kx]*ker[ky,kx]. Input pre-padded,
no bounds checks. W multiple of 8, K odd (3 and 5 tested). Graded workload 2048x2048 K=3.
Naive nest: oy,ox,ky,kx (inner kx, trip count K). Naive ~5.5 GFLOP/s, IPC ~5.6.

**conv_reorder** (done by user): nest oy,ky,kx,ox. Inner loop ox = long stride-1 stream,
kv=ker[...] hoisted, row pointers hoisted. Must zero out first (in-place accumulation
across K*K passes; harness reuses buffer). Speedup 1.27-1.44x, mostly from cutting 30-40%
of retired instructions (loop overhead + ker reload). Win shrinks as image grows
(1.44x@512 -> 1.30x@2048) because big out exceeds L3 -> memory-bandwidth bound.
Contrast: nest ky,kx,oy,ox does K*K full passes over 16 MB out -> MPKI ~20, only 1.15x
@2048. oy,ky,kx,ox keeps K input rows (~K*8 KiB) ~L1-resident for reuse across ky,kx.

**conv_unroll**: unroll factor U=16 (2026-09-06; swept U=2..32, U>=24 spills past
16 vec regs). Harness ~2.5x @2048 K3, ~2.8x @512-1024. Needs an 8-line scalar tail
(W multiple of 8, not always 16). instr 4.82e9->1.65e9 from reorder @2048 K3, IPC
4.84->2.79, cycles 1.00e9->0.59e9 (~1.7x). Judge by cycles=instr/IPC, not MPKI
(rises automatically) or IPC (falls automatically). 1a.tex/1a.md/1d table updated.

**conv_tile** (2026-09-06: user had me switch it to block NAIVE, not reorder):
naive per-pixel nest oy,ox,ky,kx wrapped in TILE_H x TILE_W tiles, committed
4x512 (picked on cache: no shape beats naive on time so TILE_H=4 no-slowdown +
TILE_W at the MPKI knee). Full sweep: ~1.0x at EVERY shape / N (256-4096) / K (3-9). Blocking does cut L1 miss
rate (1.3%->1.0%, MPKI 2.75->2.1) but naive was never miss-bound (window slides 1
col/pixel, K rows <32KiB L1 up to N~2000). Bound by per-pixel serial FMA chain (K*K
dependent FMAs into one acc) + tiny K-trip inner loops. Tiling adds ~5% instr. Lesson:
match the tool to the bottleneck; measure whether you're miss-bound before blocking.
1b.tex + task1b.md rewritten around this; stages.csv/tile_*.csv refreshed; 1D tile
column updated to ~1.0x. See ISSUES.md #3.

**conv_simd / conv_optimized**: not done yet. SIMD = 8-wide _mm256_fmadd_ps with
broadcast weight on the reorder/tile structure. optimized = tile + SIMD, target 8x for
top tier.

Key arc for the report: naive conv is compute-bound (serial per-pixel FMA chain), not
cache-bound, at all tested sizes. reorder cuts instructions (~1.3x), unroll-8 adds ILP
(~2.3x), tiling alone does nothing (~1.0x -- no misses to remove), SIMD cuts compute
(big), optimized compounds. Tiling is the "wrong tool, we weren't miss-bound" lesson.
