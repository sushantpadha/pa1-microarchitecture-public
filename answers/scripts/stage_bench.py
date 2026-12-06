#!/usr/bin/env python3
"""Stage comparison for Task 1: time, speedup, instructions, L1-D MPKI, L1-D miss
rate for every conv stage across matrix sizes and kernel sizes.

Two measurements per config, kept separate on purpose:
  time / speedup  -- from the harness (./bin/conv), its own median of 7
  instr / MPKI / miss rate -- from an ISOLATED driver (./bin/prof) that runs only
      the one stage, so the harness's always-on naive comparison run does not
      pollute the counters.

Writes answers/data/stages.csv and prints one table per (size, K).
"""
import csv
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict

RUNS = 3
SIZES = [256, 512, 1024, 2048]
KERNELS = [3, 5, 7, 9]
STAGES = ["naive", "reorder", "unroll", "tile", "simd", "optimized"]
PROF_REPS = 20

HERE = os.path.dirname(os.path.abspath(__file__))
TASK1 = os.path.abspath(os.path.join(HERE, "..", "..", "task1"))
CONV = os.path.join(TASK1, "bin", "conv")
PROF = os.path.join(TASK1, "bin", "prof")
OUT = os.path.abspath(os.path.join(HERE, "..", "data", "stages.csv"))
CPU = os.environ.get("CPU", "1")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def build():
    print("building harness + isolated prof driver ...")
    sh(["make", "-C", TASK1], check=True)
    sh(["bash", "-c", f"cd {TASK1} && . scripts/_build_prof.sh && build_prof"], check=True)


def harness_time(stage, n, k):
    """(time_ms, speedup) from the harness, or (None, None) if incorrect."""
    r = sh(["taskset", "-c", CPU, CONV, stage, str(n), str(n), str(k)])
    key = "naive" if stage == "naive" else stage
    for line in r.stdout.splitlines():
        parts = line.split()
        if not parts or parts[0] != key:
            continue
        # naive (ref) yes <t> <gf> <sp>x   |   <stage> yes <t> <gf> <sp>x
        if "NO" in parts:
            return None, None
        nums = [p for p in parts if re.match(r"^[\d.]+x?$", p)]
        return float(nums[0]), float(nums[-1].rstrip("x"))
    return None, None


def prof_counters(stage, n, k):
    """(instructions, ipc, mpki, miss_pct) from perf over the isolated driver."""
    r = sh(["perf", "stat", "-x", ",", "-e",
            "instructions,cycles,L1-dcache-loads,L1-dcache-load-misses", "--",
            "taskset", "-c", CPU, PROF, stage, str(n), str(n), str(k), str(PROF_REPS)])
    v = {}
    for line in r.stderr.splitlines():
        c = line.split(",")
        if len(c) >= 3 and c[0] not in ("", "<not supported>", "<not counted>"):
            try:
                v[c[2]] = int(c[0])
            except ValueError:
                pass
    instr = v.get("instructions", 0)
    cyc = v.get("cycles", 0)
    loads = v.get("L1-dcache-loads", 0)
    miss = v.get("L1-dcache-load-misses", 0)
    ipc = instr / cyc if cyc else 0.0
    mpki = 1000.0 * miss / instr if instr else 0.0
    mrate = 100.0 * miss / loads if loads else 0.0
    return instr, ipc, mpki, mrate


def main():
    build()
    rows = []
    for n in SIZES:
        for k in KERNELS:
            print(f"\n=== {n}x{n}  K={k} ===")
            print(f"{'stage':<11}| {'time(ms)':>9} | {'speedup':>7} | "
                  f"{'instr':>13} | {'IPC':>5} | {'MPKI':>6} | {'miss%':>6}")
            print("-" * 74)
            for stage in STAGES:
                ts, sps = [], []
                for _ in range(RUNS):
                    t, s = harness_time(stage, n, k)
                    if t is not None:
                        ts.append(t); sps.append(s)
                if not ts:
                    print(f"{stage:<11}|   INCORRECT / skipped")
                    continue
                instr, ipc, mpki, mrate = prof_counters(stage, n, k)
                t = statistics.median(ts)
                s = statistics.median(sps)
                rows.append([n, k, stage, f"{t:.3f}", f"{s:.3f}",
                             instr, f"{ipc:.3f}", f"{mpki:.3f}", f"{mrate:.3f}"])
                print(f"{stage:<11}| {t:9.3f} | {s:6.2f}x | {instr:13d} | "
                      f"{ipc:5.2f} | {mpki:6.2f} | {mrate:6.3f}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["size", "k", "stage", "time_ms", "speedup",
                    "instructions", "ipc", "mpki", "miss_pct"])
        w.writerows(rows)
    print(f"\nwrote {OUT}  ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())
