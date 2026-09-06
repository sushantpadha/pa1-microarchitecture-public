#!/usr/bin/env bash
# Part 3: for a few 2D tile shapes, sweep the matrix size (K=3).
# For each (shape, N): speedup vs naive, tiled L1-D MPKI, tiled miss rate, naive MPKI.
# Writes answers/data/tile_vs_size.csv  (th,tw,size,speedup,mpki,miss_pct,naive_mpki)
. "$(dirname "$0")/lib.sh"

K=3
SHAPES="${SHAPES:-4_128 8_128 16_256}"
SIZES="${SIZES:-256 512 768 1024 1536 2048 3072 4096}"
OUT="$DATA/tile_vs_size.csv"

echo "th,tw,size,speedup,mpki,miss_pct,naive_mpki" > "$OUT"

for shape in $SHAPES; do
    th="${shape%_*}"; tw="${shape#*_}"
    build_tile "$th" "$tw"
    for s in $SIZES; do
        hr="$(harness_row "$BIN/conv_${th}_${tw}" tile "$s" "$s" $K)"
        c="$(counters "$BIN/prof_${th}_${tw}" tile "$s" "$s" $K)"
        nc="$(counters "$BIN/prof_${th}_${tw}" naive "$s" "$s" $K)"
        echo "$th,$tw,$s,${hr##* },${c% *},${c#* },${nc% *}" | tee -a "$OUT"
    done
done

echo; echo "wrote $OUT"
