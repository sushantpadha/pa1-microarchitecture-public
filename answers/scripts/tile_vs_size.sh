#!/usr/bin/env bash
# Part 3: for a few 2D tile shapes, sweep the matrix size (K=3).
# speedup = mintc(naive) / mintc(shape) at that size (minimum task-clock, outlier-safe).
# mpki, miss_pct, naive_mpki = median over CTRIALS of the isolated counter run.
# Writes answers/data/tile_vs_size.csv  (th,tw,size,speedup,mpki,miss_pct,naive_mpki)
. "$(dirname "$0")/lib.sh"

K=3
SHAPES="${SHAPES:-4_512 4_128 8_512}"   # 4_512 = committed; others for comparison
SIZES="${SIZES:-512 1024 1536 2048 2560 3072 4096}"
OUT="$DATA/tile_vs_size.csv"

echo "th,tw,size,speedup,mpki,miss_pct,naive_mpki" > "$OUT"

for shape in $SHAPES; do
    th="${shape%_*}"; tw="${shape#*_}"
    build_tile "$th" "$tw"
    for s in $SIZES; do
        ntc="$(mintc "$BIN/prof_${th}_${tw}" naive "$s" "$s" $K)"
        ttc="$(mintc "$BIN/prof_${th}_${tw}" tile  "$s" "$s" $K)"
        sp="$(awk -v n="$ntc" -v t="$ttc" 'BEGIN{printf "%.3f", n/t}')"
        c="$(counters  "$BIN/prof_${th}_${tw}" tile  "$s" "$s" $K)"
        nc="$(counters "$BIN/prof_${th}_${tw}" naive "$s" "$s" $K)"
        echo "$th,$tw,$s,$sp,${c% *},${c#* },${nc% *}" | tee -a "$OUT"
    done
done

echo; echo "wrote $OUT"
