#!/usr/bin/env python3
# Task 2A/2C plots from task2/report_data/*.csv (friend's run: Intel i7-14650HX,
# AVX2, HW counters via perf). Writes into answers/plots/:
#   task2_speedup_vs_size.png    -- 2C: each technique vs matrix size
#   task2_prefetch_degree.png    -- 2A: prefetch distance sweep
#   task2_prefetch_level.png     -- 2A: cache fill level sweep
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "..", "task2", "report_data")
PLOTS = os.path.join(HERE, "..", "plots")
os.makedirs(PLOTS, exist_ok=True)


def rows(name):
    with open(os.path.join(RD, name)) as f:
        return list(csv.DictReader(f))


# ---- 2C: speedup vs size -------------------------------------------------
sz = rows("size.csv")
sizes = sorted({int(r["M"]) for r in sz})
naive_ms = {int(r["M"]): float(r["time_ms"]) for r in sz if r["stage"] == "naive"}
# no naive at 3072; extrapolate from the 2048 point (naive scales as N^3)
if sizes and max(sizes) not in naive_ms:
    n0 = max(k for k in naive_ms)
    for n in sizes:
        naive_ms.setdefault(n, naive_ms[n0] * (n / n0) ** 3)

fig, ax = plt.subplots(figsize=(7, 4.4))
for stage, label in [("prefetch", "software prefetch (scalar)"),
                     ("simd", "SIMD"),
                     ("optimized", "SIMD + blocking + prefetch")]:
    xs, ys = [], []
    for n in sizes:
        m = [float(r["time_ms"]) for r in sz if r["stage"] == stage and int(r["M"]) == n]
        if m:
            xs.append(n); ys.append(naive_ms[n] / m[0])
    ax.plot(xs, ys, "o-", label=label)
ax.axhline(1.0, ls="--", c="grey", lw=0.8)
ax.set_xscale("log", base=2); ax.set_xticks(sizes); ax.set_xticklabels(sizes)
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}x"))
ax.set_xlabel("matrix size N (N x N x N)")
ax.set_ylabel("speedup vs naive")
ax.set_title("Task 2C: speedup of each technique vs matrix size")
ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS, "task2_speedup_vs_size.png"), dpi=110)
print("wrote task2_speedup_vs_size.png")


# ---- 2A: prefetch distance --------------------------------------------------
pd = rows("pfdist.csv")
fig, ax = plt.subplots(figsize=(7, 4.2))
for (stage, N), label in [(("prefetch", 2048), "prefetch kernel, N=2048"),
                          (("optimized", 2048), "optimized kernel, N=2048")]:
    pts = sorted((int(r["pf_dist"]), float(r["time_ms"]))
                 for r in pd if r["stage"] == stage and int(r["M"]) == N)
    tmin = min(t for _, t in pts)
    pts = [(d, t) for d, t in pts if t < 1.3 * tmin]   # drop interference outliers
    ax.plot([d for d, _ in pts], [tmin / t for _, t in pts], "o-", label=label)
ax.set_xlabel("prefetch distance (floats ahead of use)")
ax.set_ylabel("performance vs best (time$_{best}$/time)")
ax.set_title("Task 2A: effect of prefetch distance")
ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS, "task2_prefetch_degree.png"), dpi=110)
print("wrote task2_prefetch_degree.png")


# ---- 2A: cache fill level -------------------------------------------------
pl = rows("pflevel.csv")
levels = {0: "NTA", 1: "T2", 2: "T1", 3: "T0"}
fig, ax = plt.subplots(figsize=(7, 4.2))
xs = [0, 1, 2, 3]
for (stage, N), label in [(("prefetch", 1024), "prefetch kernel, N=1024"),
                          (("optimized", 2048), "optimized kernel, N=2048")]:
    d = {int(r["pf_hint"]): float(r["time_ms"])
         for r in pl if r["stage"] == stage and int(r["M"]) == N}
    tmin = min(d.values())
    ys = [(tmin / d[h] if d[h] < 1.3 * tmin else float("nan")) for h in xs]
    ax.plot(xs, ys, "o-", label=label)
ax.set_xticks(xs); ax.set_xticklabels([levels[h] for h in xs])
ax.set_xlabel("cache fill level")
ax.set_ylabel("performance vs best (time$_{best}$/time)")
ax.set_title("Task 2A: effect of cache fill level")
ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS, "task2_prefetch_level.png"), dpi=110)
print("wrote task2_prefetch_level.png")
