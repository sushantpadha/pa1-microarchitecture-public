#!/usr/bin/env python3
# Plots for Task 1B. Reads answers/data/*.csv, writes answers/plots/*.png
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PLOTS = os.path.join(HERE, "..", "plots")
os.makedirs(PLOTS, exist_ok=True)

L1_KIB = 32  # L1-D per core, Ryzen 7 7840HS


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))


def tile_sweep():
    rows = load("tile_sweep.csv")
    naive = next(r for r in rows if r["th"] == "naive")
    grid = [r for r in rows if r["th"] != "naive"]
    ths = sorted({int(r["th"]) for r in grid})
    tws = sorted({int(r["tw"]) for r in grid})

    def cell(field):
        m = [[float("nan")] * len(tws) for _ in ths]
        for r in grid:
            m[ths.index(int(r["th"]))][tws.index(int(r["tw"]))] = float(r[field])
        return m

    panels = [("speedup", "speedup vs naive", "RdYlGn"),
              ("mpki", "L1-D MPKI", "RdYlGn_r"),
              ("miss_pct", "L1-D miss rate (%)", "RdYlGn_r")]
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    ax = ax.flatten()
    ax[3].axis("off")
    for a, (f, title, cmap) in zip(ax, panels):
        m = cell(f)
        im = a.imshow(m, cmap=cmap, aspect="auto")
        a.set_xticks(range(len(tws))); a.set_xticklabels(tws)
        a.set_yticks(range(len(ths))); a.set_yticklabels(ths)
        a.set_xlabel("TILE_W"); a.set_ylabel("TILE_H")
        a.set_title(f"{title}   (naive {naive[f]})")
        for i in range(len(ths)):
            for j in range(len(tws)):
                a.text(j, i, f"{m[i][j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle("Task 1B part 1: 2D tile-shape sweep, 2048x2048 K=3")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "tile_sweep.png"), dpi=110)
    print("wrote tile_sweep.png")


def tile_vs_size():
    rows = load("tile_vs_size.csv")
    shapes = sorted({(int(r["th"]), int(r["tw"])) for r in rows})

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for th, tw in shapes:
        rs = sorted((r for r in rows if int(r["th"]) == th and int(r["tw"]) == tw),
                    key=lambda r: int(r["size"]))
        sz = [int(r["size"]) for r in rs]
        ax[0].plot(sz, [float(r["mpki"]) for r in rs], "o-", label=f"{th}x{tw}")
        ax[1].plot(sz, [float(r["speedup"]) for r in rs], "o-", label=f"{th}x{tw}")

    rs0 = sorted((r for r in rows
                  if (int(r["th"]), int(r["tw"])) == shapes[0]),
                 key=lambda r: int(r["size"]))
    ax[0].plot([int(r["size"]) for r in rs0], [float(r["naive_mpki"]) for r in rs0],
               "s--", c="grey", label="naive")

    ax[0].set_title("L1-D MPKI vs matrix size"); ax[0].set_ylabel("MPKI")
    ax[1].set_title("Speedup vs matrix size"); ax[1].set_ylabel("tiled / naive")
    ax[1].axhline(1.0, ls="--", c="grey")
    # (K input rows + 1 output row) x 4 bytes = L1  ->  N = 32KiB / ((K+1)*4)
    n_fit = L1_KIB * 1024 / ((3 + 1) * 4)
    for a in ax:
        a.set_xlabel("N (NxN, K=3)"); a.grid(True, alpha=0.3)
        a.axvline(n_fit, ls=":", c="red", alpha=0.6,
                  label=f"K rows + out row = L1 (N~{n_fit:.0f})")
        a.legend(fontsize=8)
    fig.suptitle("Task 1B part 3: 2D-tiled convolution vs matrix size, K=3")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "tile_vs_size.png"), dpi=110)
    print("wrote tile_vs_size.png")


def stages():
    rows = load("stages.csv")
    if not rows:
        return
    stage_order = ["naive", "reorder", "unroll", "tile", "simd", "optimized"]
    ks = sorted({int(r["k"]) for r in rows})
    sizes = sorted({int(r["size"]) for r in rows})

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    K0 = 3
    for st in stage_order:
        rs = sorted((r for r in rows if r["stage"] == st and int(r["k"]) == K0),
                    key=lambda r: int(r["size"]))
        if not rs:
            continue
        sz = [int(r["size"]) for r in rs]
        ax[0].plot(sz, [float(r["speedup"]) for r in rs], "o-", label=st)
        ax[1].plot(sz, [float(r["mpki"]) for r in rs], "o-", label=st)
    ax[0].set_title(f"Speedup vs naive (K={K0})"); ax[0].set_ylabel("speedup")
    ax[0].axhline(1.0, ls="--", c="grey")
    ax[1].set_title(f"L1-D MPKI (K={K0})"); ax[1].set_ylabel("MPKI")
    for a in ax:
        a.set_xlabel("N (NxN)"); a.grid(True, alpha=0.3); a.legend(fontsize=8)
    fig.suptitle("Task 1B: all stages across matrix size, K=3")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "stages.png"), dpi=110)
    print("wrote stages.png")


if __name__ == "__main__":
    tile_sweep()
    tile_vs_size()
    stages()
