# Task 2 report data -- HOWTO (run this on the benchmarking machine)

The main dev box cannot produce trustworthy numbers (thermal/load noise, shared
core). Run this on a quiet Linux machine with `perf`. It collects everything the
Task 2 report needs for `matmul_prefetch` (Task 2A) and `matmul_optimized`
(Task 2C), plus the SIMD-width data (Task 2B).

## 0. Prerequisites

- Linux, `g++` (C++17), `git`, `perf`, `awk`, `taskset`.
- `perf` must be usable as your user:
  `perf stat -e task-clock -- true` should print a number, not a permission error.
  If it errors: `sudo sysctl kernel.perf_event_paranoid=1` (or run the script with `sudo`).
- Optional but wanted for the hardware-prefetcher sweep: `msr-tools` + root.
  `sudo apt install msr-tools && sudo modprobe msr`
- ~30-60 min of wall time, machine otherwise idle. A laptop: plug it in.

## 1. Get the branch

```bash
git fetch origin
git checkout sushant
git pull --ff-only origin sushant
cd task2
make            # sanity: should build and print a score table
```

If `make` fails on `matmul_prefetch_raw.cpp`, run
`git checkout origin/sushant -- src/matmul_prefetch_raw.cpp` and retry.

## 2. Run

```bash
./scripts/report_bench.sh                 # all sweeps
# or a subset:
./scripts/report_bench.sh size pfdist pflevel pfonoff hwpf simd
```

Useful env vars:

| var | effect |
|-----|--------|
| `CPU=3` | pin to core 3 instead of 1 (pick an idle physical core) |
| `REPS_SCALE=2` | double every repetition count -- slower, less noise |
| `sudo -E ./scripts/report_bench.sh` | needed if `perf` needs root, and enables the `hwpf` MSR sweep |

Best run: **close everything else, disable turbo if you can**
(`echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo`, or the AMD
equivalent), then `sudo -E CPU=1 ./scripts/report_bench.sh`.

## 3. What it produces

`task2/report_data/`:

| file | sweep | for the report |
|------|-------|----------------|
| `env.txt` | machine description | reproducibility line |
| `size.csv` | naive / simd / prefetch / optimized vs matrix size (256..3072) | **speedup vs size** plot; the "prefetch helps more at 2048 than 1024" point |
| `pfonoff.csv` | each kernel with SW prefetch on vs off, per size | Task 2A/2C **speedup = t(off)/t(on)** vs size |
| `pfdist.csv` | prefetch **distance** sweep (0..256 floats) at 1024 and 2048 | **speedup vs prefetch degree** plot; best distance |
| `pflevel.csv` | prefetch **cache-fill level** NTA/T2/T1/T0 | **speedup vs prefetch level** plot; best level |
| `hwpf.csv` | each kernel with the CPU HW prefetcher enabled vs disabled | HW-prefetcher study (2A.5) |
| `simd.csv` | no-SIMD / 256-bit / 512-bit, instruction counts | Task 2B width table |

Every CSV has the same columns:

```
sweep,stage,M,N,K,reps,pf_dist,pf_hint,simd_w,hw_pf,mo_pf,
time_ms,gflops,instructions,cycles,ipc,
l1_acc,l1_miss,l2_acc,l2_miss,l3_acc,l3_miss,sw_pf
```

- `time_ms` / `instructions` / `cycles` / cache counts are **per repetition**.
- `pf_dist` = software prefetch distance in floats (`na` when not swept).
- `pf_hint` = 0 NTA, 1 T2, 2 T1, 3 T0 (`na` when not swept).
- `mo_pf` = 1/0 for `matmul_optimized` prefetch on/off (`na` otherwise).
- `hw_pf` = 1 hardware prefetcher on, 0 disabled via MSR.
- `sw_pf` = software-prefetch requests counted by perf (0 if the event is unsupported -- that's fine).

## 4. Did it work?

Open `report_data/env.txt` first. Check:

- `perf   1`  -- if `0`, all timings are wall-clock and cache columns are 0.
  Fix perf and rerun.
- `avx512f 1` or `0` -- if `0`, `simd.csv` has no 512-bit rows and
  `matmul_optimized` ran its AVX2 path. Both are fine, just note it in the report.
- `rdmsr/wrmsr ... root=yes` -- if not, `hwpf.csv` only has `hw_pf=1` rows
  (the disabled half was skipped). The other sweeps are unaffected.
- `governor performance` is ideal; `powersave`/`schedutil` adds noise but still works.

Then check the CSVs:

- **No `WRONG:` lines in the script output.** Every config is correctness-checked
  against `matmul_naive` before timing; a `WRONG` line means that build is broken
  and produced no row. If you see one, capture the full output and stop.
- `size.csv`: `gflops` for `naive` is ~2-4 everywhere. `simd` and `optimized`
  should be tens to low hundreds. `optimized` >= `simd` at 2048 (if not, the
  machine was noisy -- rerun with `REPS_SCALE=2`).
- `pfdist.csv`: the `pf_dist=0` row is the no-prefetch baseline. Others should be
  within a few percent of it at 1024 and show a shallow minimum somewhere in
  32..128 at 2048.
- `pflevel.csv`: 4 rows per (stage,size). All four should be close; T0 or T1
  usually best.
- `pfonoff.csv`: two rows per (stage,size). `time_ms(off) / time_ms(on)` is the
  speedup -- expect ~1.0x at 512-1024 and clearly > 1 only at 2048-3072.
- `simd.csv`: `instructions` drops roughly 4x from `simd_w=0` to `256`, and
  another ~1.8x from `256` to `512`.

Row counts, all sweeps run, AVX-512 present, root:
`size` ~22, `pfonoff` 20, `pfdist` 32, `pflevel` 16, `hwpf` 12, `simd` 9.
Fewer is OK if a capability was missing (see above) -- just not zero.

## 5. Commit

```bash
git add task2/report_data
git commit -m "task2: report bench data ($(hostname))"
git push origin sushant
```

Push it (or open a PR to `sushant`). That's all -- the analysis and plots happen
back on the dev box from these CSVs.

## 6. If you have time -- variations worth adding

- `REPS_SCALE=2 ./scripts/report_bench.sh size pfdist` -- tighter numbers on the
  two plots that matter most.
- Run the whole thing twice (`report_data/` and a copy `report_data_run2/`) so we
  can see the run-to-run spread.
- `CPU=<n>` on a core that shares no SMT sibling with anything busy.
- If turbo can't be disabled, note the base and max clock in a comment in
  `env.txt`.
