#!/usr/bin/env bash
# Part 1: sweep the 2D tile shape (TILE_H x TILE_W) at fixed 2048x2048, K=3.
# For each (TH,TW): harness median time, speedup vs naive, L1-D MPKI, L1-D miss rate.
# Writes answers/data/tile_sweep.csv  (th,tw,time_ms,speedup,mpki,miss_pct)
. "$(dirname "$0")/lib.sh"

H=2048; W=2048; K=3
THS="${THS:-4 8 16 32 64 128}"
TWS="${TWS:-32 64 128 256 512 1024}"
OUT="$DATA/tile_sweep.csv"

echo "th,tw,time_ms,speedup,mpki,miss_pct" > "$OUT"

build_tile 16 128
nb="$(harness_row "$BIN/conv_16_128" naive $H $W $K)"
nmc="$(counters "$BIN/prof_16_128" naive $H $W $K)"
echo "naive,naive,${nb%% *},1.000,${nmc% *},${nmc#* }" | tee -a "$OUT"

for th in $THS; do
    for tw in $TWS; do
        build_tile "$th" "$tw"
        hr="$(harness_row "$BIN/conv_${th}_${tw}" tile $H $W $K)"
        c="$(counters "$BIN/prof_${th}_${tw}" tile $H $W $K)"
        echo "$th,$tw,${hr%% *},${hr##* },${c% *},${c#* }" | tee -a "$OUT"
    done
done

echo; echo "wrote $OUT"
