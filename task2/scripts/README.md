# task2/scripts -- isolated matmul profiling

Helper scripts, not part of the submission. Same idea as `task1/scripts`: the
grading harness (`bin/matmul`) always runs `matmul_naive` next to the chosen
stage, which pollutes perf counters. These run ONE stage in isolation.

Stages: `naive`, `simd`, `prefetch`, `optimized`.
Build flags are pinned to the Makefile set: `-O2 -fno-tree-vectorize -mavx2 -mfma`.

## `prof.sh` -- run one stage under `taskset`, N reps

```
./scripts/prof.sh <stage> [M N K] [reps] [seed]

./scripts/prof.sh simd                              # 1024^3, 10 reps
./scripts/prof.sh optimized 2048 2048 2048 20
CHECK=1 ./scripts/prof.sh optimized 1024 1024 1024  # correctness vs naive, then exit
CPU=3   ./scripts/prof.sh prefetch                  # pin to a different core
```

`CHECK=1` runs the naive reference and compares in a separate process, so it
never touches the counted region. Without `CHECK` there is no naive call at all.
Wrap it in `perf stat` yourself, or use `perf.sh`.

## `perf.sh` -- memory-access profile + prefetcher state

```
./scripts/perf.sh <stage> [M N K] [reps] [seed]

./scripts/perf.sh optimized 2048 2048 2048 20
NOPREFETCH=1   ./scripts/perf.sh simd 1024 1024 1024 20   # disable HW prefetch first
EVENTS=ev1,ev2 ./scripts/perf.sh simd                     # override the probed events
CPU=3          ./scripts/perf.sh simd
```

Prints: per-rep instructions / cycles / IPC, and an L1 / L2 / L3 table
(accesses, misses, miss %, MPKI), plus the CPU hardware-prefetcher enable/disable
status (Intel MSR `0x1A4`, AMD MSR `0xC000_0108`).

The perf event list is probed against the running CPU first, so unsupported
events are dropped -- works on both Intel and AMD. On a busy PMU the default set
can multiplex (shown as `[NN% counted]`); pass `EVENTS=` with a short list for
exact ratios.

`NOPREFETCH=1` and reading the prefetcher MSR need `msr-tools` and root:

```
sudo apt install msr-tools
sudo modprobe msr
```

The MSR is saved per-CPU and restored on exit (including Ctrl-C / error). Without
root the scripts still run; they just print an install hint instead of the
prefetcher state.

## `_build_prof.sh`

Sourced by the other two. `build_prof` compiles `bin/prof` from `src/matmul_*.cpp`
plus `scripts/prof.cpp`. Not run directly.
