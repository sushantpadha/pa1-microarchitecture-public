# Task 1C -- SIMD

Setup: Zen 4, one core. Instruction counts are per call, from an isolated driver
(`answers/scripts/conv_width_prof.cpp`) that runs one kernel with no naive call
in the counted run. Scripts: `simd_width.sh`, `plot_simd.py`. Data:
`data/simd_width.csv`. Plot: `plots/simd_width.png`.

## SIMD implementation

`conv_simd.cpp` holds three variants: `conv_simd_128` (4 floats/vector), `_256`
(8), `_512` (16). All use `conv_reorder`'s loop order with `ox` stepped by the
vector width. Each tap: broadcast the weight (`set1`), load the shifted input
window (`loadu`, unaligned since it starts at `ox+kx`), one `fmadd`. `conv_simd`
exposes the 512-bit one.

## Instruction count (naive)

| N | K=3 | K=5 |
|---|---|---|
| 256 | 6.3e6 | 13.8e6 |
| 512 | 24.6e6 | 54.5e6 |
| 1024 | 98.0e6 | 218e6 |
| 2048 | 392e6 | 870e6 |
| 4096 | 1.57e9 | 3.48e9 |

Roughly `H*W*K*K` FMAs plus loop and address overhead.

## SIMD instruction count and speedup

Per call, N x N, K=3:

| width | N=1024 instr | reduction | N=1024 speedup | N=2048 speedup |
|---|---|---|---|---|
| naive (1) | 98.0e6 | 1.0x | 1.0x | 1.0x |
| 128-bit (4) | 23.0e6 | 4.3x | 4.0x | 3.9x |
| 256-bit (8) | 12.8e6 | 7.7x | 7.8x | 6.2x |
| 512-bit (16) | 7.7e6 | 12.7x | 9.6x | 6.9x |

## Questions

**1. Instruction count change. Justify.**
The 512-bit kernel runs ~13x fewer instructions at K=3, ~16x fewer at K=5 --
close to the lane counts 4 / 8 / 16. It falls a little short at K=3 because the
`set1` broadcast, the address math, and the `ky, kx, ox` loop checks stay scalar.
K=5 lands almost on the lane count because it has 25 taps per pixel, so the
vectorized load-FMA-store is a bigger share of the work.

**2. Speedup, and what contributed.**
Yes -- ~9.6x at 512-bit for small to mid N, ~4x / ~7.8x at 128 / 256-bit.
Cutting instructions ~13x cuts time ~9.6x: the naive kernel was compute-bound, so
fewer instructions map almost 1:1 to less time. (Contrast Task 2B's SGEMM, which
is load-bound, where the same cut gave a much smaller time win.) At N >= 2048,
K=3 the speedup drops to ~7x -- the K input rows spill out of L1 and the kernel
waits on memory. K=5 keeps ~9x because it does more arithmetic per byte.

**3. Which SIMD intrinsics, and why.**
`_mm512_loadu_ps` (unaligned load, the window starts at `ox+kx`),
`_mm512_set1_ps` (broadcast the one weight to all 16 lanes), `_mm512_fmadd_ps`
(one instruction for the multiply-accumulate, full throughput),
`_mm512_setzero_ps` / `_mm512_storeu_ps` for the accumulator and the write-back.
