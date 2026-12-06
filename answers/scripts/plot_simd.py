#!/usr/bin/env python3
# Task 1C plots from answers/data/simd_width.csv.
#   1. speedup vs matrix size, one line per width (K=3)
#   2. instruction-count reduction vs matrix size, one line per width (K=3)
#   3. speedup vs matrix size (K=5) -- same shape, more compute per pixel
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "simd_width.csv")
PLOTS = os.path.join(HERE, "..", "plots"); os.makedirs(PLOTS, exist_ok=True)

rows = list(csv.DictReader(open(DATA)))
widths = ["128", "256", "512"]


def col(w, k, field):
    rs = sorted((r for r in rows if r["width"] == w and r["k"] == str(k)),
                key=lambda r: int(r["size"]))
    return [int(r["size"]) for r in rs], [float(r[field]) for r in rs]


def speedup(w, k):
    sz, ms = col(w, k, "ms")
    _, nm = col("naive", k, "ms")
    return sz, [n / m for n, m in zip(nm, ms)]


def instr_red(w, k):
    sz, ins = col(w, k, "instructions")
    _, nin = col("naive", k, "instructions")
    return sz, [n / i for n, i in zip(nin, ins)]


fig, ax = plt.subplots(2, 2, figsize=(13, 10))
ax = ax.flatten()
ax[3].axis("off")

for w in widths:
    ax[0].plot(*speedup(w, 3), "o-", label=f"{w}-bit")
    ax[1].plot(*instr_red(w, 3), "o-", label=f"{w}-bit")
    ax[2].plot(*speedup(w, 5), "o-", label=f"{w}-bit")

ax[0].set_title("Speedup vs naive (K=3)")
ax[0].set_ylabel("naive_ms / simd_ms")
ax[1].set_title("Instruction-count reduction (K=3)")
ax[1].set_ylabel("naive_instr / simd_instr")
ax[2].set_title("Speedup vs naive (K=5)")
ax[2].set_ylabel("naive_ms / simd_ms")
for a in ax[:3]:
    a.set_xlabel("N (NxN)")
    a.axhline(1, ls="--", c="grey")
    a.grid(True, alpha=0.3)
    a.legend(fontsize=8)

fig.suptitle("Task 1C: SIMD width study for 2D convolution (taskset -c 1)")
fig.tight_layout()
fig.savefig(os.path.join(PLOTS, "simd_width.png"), dpi=110)
print("wrote", os.path.join(PLOTS, "simd_width.png"))
