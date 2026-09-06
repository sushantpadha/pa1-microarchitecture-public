# CS683 PA-1 -- working notes for AI agents

## Goal

Coursework. The point is **learning computer architecture fundamentals**, not shipping
the fastest code. Priorities, in order:

1. Learning: the user understands every change and why it helps.
2. Clean, simple code: KISS, minimal comments, no abstractions.
3. Good performance numbers for the report.

## Your job

- Help the user understand the fundamentals.
- Diagnose with `perf` and related tools.
- Keep things organized: tidy helper scripts, plotting, report consolidation.
- Write kernel code only when explicitly asked, and keep it minimal. The user writes most of it.

**Keep everything short and simple.** That applies to code, scripts, and explanations.

## Writing style (all prose, answers, docs)

- ASCII only. Use `--` not an em dash. Use `x` not a multiplication sign. No smart quotes,
  no unicode arrows or bullets.
- Write it like a person would. Light abbreviation is fine and normal: `~` for approx,
  common shortforms, slightly tight wording.
- But one idea per clause. Don't cram three facts into a single dense phrase just because
  you can. It reads badly and it isn't needed.
- Essentials only, but readable beats maximally compressed. No redundant restatement.
- Simple active voice. "We found X", "We tried Y", "Note that Z", "This keeps the row in
  L1". Not the abstract passive: "It was found that", "Two orders were tested", "The row
  is kept resident". Say who did what. It sounds human.

## How to explain

Plain, direct language grounded in real mechanisms: **data reuse, locality, working set
vs cache size, memory bandwidth, cache misses, prefetching, instruction overhead, ILP.**
No jargon towers. Back every performance claim with a measurement, never guess numbers.

Don't jump ahead of a stage's teaching point (e.g. no cache blocking in the loop-reorder
stage).

## Authoritative sources

`README.md` and `task*/README.md` first, then `CS683_PA1_2026.md`. Where they disagree,
the READMEs and the build harness win. The doc's appendix uses double precision; the code
is single-precision `float` + AVX2.

## Machine

AMD Ryzen 7 7840HS (Zen 4). L1d 32 KiB/core, L2 1 MiB/core, L3 16 MiB shared.
AVX2 + AVX-512. `perf` works; `LLC-*` events unsupported (use Zen raw events for L2/L3).
Always pin to one core (`taskset -c 1`) for measurements.

**Task 1: AMD is fine.** (Task 2's software-prefetching section assumes Intel, revisit then.)

## Build

Pinned flags, identical for every stage:

```
-std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma
```

Never add `-O3`, `-march=native`, or `-ftree-vectorize`. `-fno-tree-vectorize` is
deliberate so the SIMD stage is hand-written.

Do not modify `main.cpp`, `Makefile`, or any `*_naive.cpp`. Submission is the edited stage
`.cpp` files plus a report PDF.

## Helpers (not part of submission)

`task1/scripts/`: `run.sh` (build + run harness), `perf.sh`, `mpki.sh` (L1-D MPKI),
`prof.sh` (+ `prof.cpp`, a single-stage isolated driver, since the harness always runs
naive next to the chosen stage and pollutes counters). All pass args straight to the binary.
