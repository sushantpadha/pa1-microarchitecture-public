#!/usr/bin/env python3
# Task 1D sub-plot. Reads answers/data/nt_stores.csv (interleaved A/B, per-trial
# median ratio t(plain storeu) / t(streaming stores), conv_optimized K=3, with a
# K=5 negative control). Writes answers/plots/nt_stores.png.
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PLOTS = os.path.join(HERE, "..", "plots")
os.makedirs(PLOTS, exist_ok=True)

with open(os.path.join(DATA, "nt_stores.csv")) as f:
    rows = list(csv.DictReader(f))

fig, ax = plt.subplots(figsize=(7, 4.4))
for K, label, style in [("3", "K=3 (has streaming stores)", "o-"),
                        ("5", "K=5 (no streaming stores, control)", "s--")]:
    r = [x for x in rows if x["K"] == K]
    xs = [int(x["size"]) for x in r]
    ys = [float(x["speedup"]) for x in r]
    ax.plot(xs, ys, style, label=label)

ax.set_xscale("log", base=2)
sizes = sorted({int(x["size"]) for x in rows})
ax.set_xticks(sizes); ax.set_xticklabels(sizes)
ax.set_xlabel("matrix size N (N x N)")
ax.set_ylabel("speedup from streaming stores")
ax.set_title("Task 1D: non-temporal output stores in conv_optimized (K=3)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
out = os.path.join(PLOTS, "nt_stores.png")
fig.savefig(out, dpi=110)
print("wrote", out)
