#!/usr/bin/env python3
# Task 1D plot. Reads answers/data/technique_k3.csv (high-rep isolated timing,
# min task-clock ratio vs naive -- the harness median of 7 is too noisy for the
# sub-ms SIMD/optimized kernels). Writes answers/plots/technique_compare.png:
# speedup vs matrix size, one line per technique, at K=3.
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PLOTS = os.path.join(HERE, "..", "plots")
os.makedirs(PLOTS, exist_ok=True)

K = 3
TECHNIQUES = [
    ("reorder", "loop reordering"),
    ("unroll", "loop unrolling"),
    ("tile", "tiling"),
    ("simd", "SIMD"),
    ("optimized", "tiling + SIMD (all combined)"),
]

with open(os.path.join(DATA, "technique_k3.csv")) as f:
    rows = list(csv.DictReader(f))

sizes = sorted({int(r["size"]) for r in rows})

fig, ax = plt.subplots(figsize=(7, 4.6))
for key, label in TECHNIQUES:
    ys = []
    for s in sizes:
        r = next(r for r in rows if int(r["size"]) == s and r["stage"] == key)
        ys.append(float(r["speedup"]))
    ax.plot(sizes, ys, "o-", label=label)

ax.axhline(1.0, ls="--", c="grey", lw=0.8)
ax.set_yscale("log", base=2)
ax.set_xscale("log", base=2)
ax.set_xticks(sizes)
ax.set_xticklabels(sizes)
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}x"))
ax.set_xlabel("matrix size N (N x N, K=3)")
ax.set_ylabel("speedup vs naive")
ax.set_title("Task 1D: speedup of each technique vs matrix size")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
out = os.path.join(PLOTS, "technique_compare.png")
fig.savefig(out, dpi=110)
print("wrote", out)
