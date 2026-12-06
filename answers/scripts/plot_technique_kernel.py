#!/usr/bin/env python3
# Task 1D companion plot: speedup of each technique vs kernel size K, at fixed
# N=2048. Reads answers/data/technique_kernel.csv. The `speedup` column is the
# same-session measurement normalized to the K=3 point of technique_k3.csv, so
# this plot and technique_compare.png agree where they overlap (N=2048, K=3).
# Writes answers/plots/technique_kernel.png.
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PLOTS = os.path.join(HERE, "..", "plots")
os.makedirs(PLOTS, exist_ok=True)

TECHNIQUES = [
    ("reorder", "loop reordering"),
    ("unroll", "loop unrolling"),
    ("tile", "tiling"),
    ("simd", "SIMD"),
    ("optimized", "tiling + SIMD (all combined)"),
]

with open(os.path.join(DATA, "technique_kernel.csv")) as f:
    rows = list(csv.DictReader(f))

ks = sorted({int(r["k"]) for r in rows})

fig, ax = plt.subplots(figsize=(7, 4.6))
for key, label in TECHNIQUES:
    ys = [float(next(r for r in rows if int(r["k"]) == k and r["stage"] == key)["speedup"])
          for k in ks]
    ax.plot(ks, ys, "o-", label=label)

ax.axhline(1.0, ls="--", c="grey", lw=0.8)
ax.set_yscale("log", base=2)
ax.set_xticks(ks)
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}x"))
ax.set_xlabel("kernel size K (K x K, N=2048)")
ax.set_ylabel("speedup vs naive")
ax.set_title("Task 1D: speedup of each technique vs kernel size")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
out = os.path.join(PLOTS, "technique_kernel.png")
fig.savefig(out, dpi=110)
print("wrote", out)
