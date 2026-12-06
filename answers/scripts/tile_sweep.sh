#!/usr/bin/env bash
# Part 1: sweep the 2D tile shape (TILE_H x TILE_W) at fixed 2048x2048, K=3.
# speedup = mintc(naive) / mintc(shape)   -- minimum task-clock over TRIALS runs,
#           so scheduler / thermal outliers are rejected.
# mpki, miss_pct = median over CTRIALS of the isolated L1-D counter run.
# Writes answers/data/tile_sweep.csv  (th,tw,speedup,mpki,miss_pct)
. "$(dirname "$0")/lib.sh"

H=2048; W=2048; K=3
THS="${THS:-4 8 16 32 64 128}"
TWS="${TWS:-32 64 128 256 512 1024}"
OUT="$DATA/tile_sweep.csv"

echo "th,tw,speedup,mpki,miss_pct" > "$OUT"

# naive baseline counters (stable, machine-state independent)
build_tile 16 128
nmc="$(counters "$BIN/prof_16_128" naive $H $W $K)"
echo "naive,naive,1.000,${nmc% *},${nmc#* }" | tee -a "$OUT"

for th in $THS; do
    for tw in $TWS; do
        build_tile "$th" "$tw"
        # naive re-timed against the SAME binary, back to back with the tile run,
        # so slow thermal / load drift over the long sweep cancels in the ratio.
        ntc="$(mintc "$BIN/prof_${th}_${tw}" naive $H $W $K)"
        ttc="$(mintc "$BIN/prof_${th}_${tw}" tile  $H $W $K)"
        sp="$(awk -v n="$ntc" -v t="$ttc" 'BEGIN{printf "%.3f", n/t}')"
        c="$(counters "$BIN/prof_${th}_${tw}" tile $H $W $K)"
        echo "$th,$tw,$sp,${c% *},${c#* }" | tee -a "$OUT"
    done
done

echo; echo "wrote $OUT"
