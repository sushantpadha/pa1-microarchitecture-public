#!/usr/bin/env python3
# Task 2B plots from answers/data/task2b.csv:
#   1. speedup (scalar_ms / width_ms) vs matrix size, one line per width
#   2. instruction-count reduction (scalar/width) vs matrix size, one line per width
#   3. speedup vs SIMD width, grouped bars at a few sizes
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "task2b.csv")
PLOTS = os.path.join(HERE, "..", "plots"); os.makedirs(PLOTS, exist_ok=True)

rows = list(csv.DictReader(open(DATA)))
widths = ["scalar", "sse", "avx2", "avx512"]
sizes = sorted({int(r["size"]) for r in rows})

def ms(w, s):
    return next(float(r["ms"]) for r in rows if r["width"] == w and int(r["size"]) == s)
def instr(w, s):
    return next(float(r["instructions"]) for r in rows if r["width"] == w and int(r["size"]) == s)

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
ax = ax.flatten()
ax[3].axis("off")

for w in widths:
    ax[0].plot(sizes, [ms("scalar", s) / ms(w, s) for s in sizes], "o-", label=w)
ax[0].set_title("Speedup vs matrix size (per width)")
ax[0].set_xlabel("M=N=K"); ax[0].set_ylabel("scalar_ms / width_ms")
ax[0].axhline(1, ls="--", c="grey")

for w in widths:
    ax[1].plot(sizes, [instr("scalar", s) / instr(w, s) for s in sizes], "o-", label=w)
ax[1].set_title("Instruction-count reduction vs matrix size")
ax[1].set_xlabel("M=N=K"); ax[1].set_ylabel("scalar_instr / width_instr")
ax[1].axhline(1, ls="--", c="grey")

bar_sizes = [s for s in (256, 512, 1024, 2048) if s in sizes]
x = range(len(bar_sizes)); bw = 0.2
for k, w in enumerate(widths):
    ax[2].bar([i + k * bw for i in x],
              [ms("scalar", s) / ms(w, s) for s in bar_sizes], bw, label=w)
ax[2].set_title("Speedup by width, selected sizes")
ax[2].set_xticks([i + 1.5 * bw for i in x]); ax[2].set_xticklabels(bar_sizes)
ax[2].set_xlabel("M=N=K"); ax[2].set_ylabel("speedup vs scalar")

for a in ax[:3]:
    a.grid(True, alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Task 2B: SIMD width study (register-tiled dot-product kernel, taskset -c 1)")
fig.tight_layout()
fig.savefig(os.path.join(PLOTS, "task2b.png"), dpi=110)
print("wrote", os.path.join(PLOTS, "task2b.png"))
