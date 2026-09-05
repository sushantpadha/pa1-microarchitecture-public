#!/usr/bin/env python3
import subprocess
import re
import statistics
import sys
from collections import defaultdict

# Configuration
RUNS_PER_CONFIG = 3
MATRIX_SIZES = [256, 512, 1024, 2048]
KERNEL_SIZES = [3, 5, 7, 9]

STAGES = ["naive", "reorder", "unroll", "tile", "simd", "optimized"]

def run_benchmark():
    print("Recompiling...")
    subprocess.run(["make"], check=True, stdout=subprocess.DEVNULL)
    
    # metrics[size][kernel][stage] = list of (time_ms, instructions, l1_misses)
    metrics = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for size in MATRIX_SIZES:
        for k in KERNEL_SIZES:
            print(f"\nBenchmarking Matrix: {size}x{size}, Kernel: {k} (Runs: {RUNS_PER_CONFIG})")
            
            for stage in STAGES:
                for run_idx in range(RUNS_PER_CONFIG):
                    cmd = [
                        "perf", "stat", 
                        "-e", "L1-dcache-load-misses,instructions", 
                        "-x", ",", 
                        "./bin/conv", stage, str(size), str(size), str(k)
                    ]
                    
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    
                    time_ms = 0.0
                    instructions = 0
                    l1_misses = 0
                    
                    for line in result.stdout.split('\n'):
                        if "naive (ref)" in line and stage == "naive":
                            parts = line.split()
                            if len(parts) >= 4 and parts[2].strip() == "yes":
                                time_ms = float(parts[3])
                        else:
                            parts = line.split()
                            if len(parts) >= 3 and parts[0].strip() == stage:
                                if parts[1].strip() != "yes":
                                    if run_idx == 0:
                                        print(f"  [WARNING] {stage} failed correctness check!")
                                else:
                                    time_ms = float(parts[2])

                    for line in result.stderr.split('\n'):
                        parts = line.split(',')
                        if len(parts) >= 2:
                            val_str = parts[0].strip()
                            if not val_str or val_str == '<not supported>':
                                continue
                            try:
                                val = int(val_str)
                                if "instructions" in parts[2] or "instructions" in parts[1]:
                                    instructions = val
                                elif "L1-dcache-load-misses" in parts[2] or "L1-dcache-load-misses" in parts[1]:
                                    l1_misses = val
                            except ValueError:
                                pass

                    if time_ms > 0:
                        metrics[size][k][stage].append((time_ms, instructions, l1_misses))
            
            print(f"{'Stage':<12} | {'Time(ms)':<10} | {'Speedup':<8} | {'Instructions':<14} | {'L1-D MPKI':<10}")
            print("-" * 65)
            
            naive_times = [m[0] for m in metrics[size][k]["naive"]]
            naive_mean = statistics.mean(naive_times) if naive_times else 0.0
            
            for stage in STAGES:
                data = metrics[size][k][stage]
                if data:
                    mean_time = statistics.mean(d[0] for d in data)
                    speedup = naive_mean / mean_time if mean_time > 0 else 0.0
                    
                    mean_instr = statistics.mean(d[1] for d in data)
                    mean_misses = statistics.mean(d[2] for d in data)
                    
                    mpki = (mean_misses / (mean_instr / 1000.0)) if mean_instr > 0 else 0.0
                    
                    print(f"{stage:<12} | {mean_time:<10.3f} | {speedup:<7.2f}x | {int(mean_instr):<14} | {mpki:<10.3f}")

if __name__ == "__main__":
    run_benchmark()
