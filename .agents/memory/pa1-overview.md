---
name: pa1-overview
description: "CS683 PA-1 structure, grading, authoritative docs, machine"
metadata: 
  node_type: memory
  type: project
  originSessionId: d3fdae7f-bd7e-4f3c-99b6-713b3589a305
  modified: 2026-09-03T20:02:28.024Z
---

CS683 (Adv Comp Arch, IIT Bombay, Autumn 2026) PA-1 "Dhurandhar". Hardware-conscious
perf engineering. Deadline 2026-09-07. 15 points total.

Two tasks:
- task1: 2D convolution. Stages: conv_reorder, conv_unroll, conv_tile, conv_simd,
  conv_optimized. Only conv_optimized graded on speed (tiers 2/4/6/8x -> 15/30/45/60);
  rest correctness-only (8 pts each). conv_naive frozen.
- task2: SGEMM (NT layout), injected into llama.cpp. Stages: matmul_simd,
  matmul_prefetch, matmul_optimized. Not started yet.

Authoritative order: README.md + task*/README.md FIRST, then CS683_PA1_2026.md (exported
Google Doc, untracked, huge). The Doc and READMEs disagree on point splits and some
details (Doc says doubles/_pd, code is float/_ps AVX2). Trust READMEs + the harness.

Submission: edited .cpp files + report PDF per task. main.cpp / Makefile / *_naive.cpp
must NOT be modified.

Machine: AMD Ryzen 7 7840HS (Zen 4), NOT Intel. L1d 32 KiB/core, L2 1 MiB/core,
L3 16 MiB shared. Has AVX-512. perf works; LLC-* events not supported (need Zen raw
events for L2/L3). Doc assumes Intel for the prefetch section - flag to TA before task2.

Pinned flags both tasks: -std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma. Never add
-O3/-march=native/-ftree-vectorize.

Helper scripts in task1/scripts/ (not submission): run.sh, perf.sh, mpki.sh, prof.sh +
prof.cpp. prof.cpp = single-stage isolated driver because main.cpp always runs naive
alongside the chosen stage, polluting perf counts. All pass args straight to the binary.

Answers/notes drafted in answers/task1a.md (user rewrites them in their own words).

See [[pa1-working-style]], [[pa1-task1-findings]].
