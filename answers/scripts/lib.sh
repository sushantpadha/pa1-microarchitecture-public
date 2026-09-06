# Shared helpers for the Task 1B tiling experiments.
# conv_tile.cpp now tiles in 2D: constexpr TILE_H (rows) x TILE_W (cols).
# build_tile patches both, without touching src/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANSWERS="$(cd "$HERE/.." && pwd)"
TASK1="$(cd "$ANSWERS/../task1" && pwd)"
BIN="$ANSWERS/.build"
DATA="$ANSWERS/data"
mkdir -p "$BIN" "$DATA"

FLAGS="-std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma -mavx512f -I$TASK1/include"
CPU="${CPU:-1}"
REPS="${REPS:-30}"          # prof.cpp internal reps for the perf-counted loop

STAGE_SRC="$TASK1/src/conv_naive.cpp $TASK1/src/conv_reorder.cpp $TASK1/src/conv_unroll.cpp \
           $TASK1/src/conv_simd.cpp $TASK1/src/conv_optimized.cpp"

# build_tile <TH> <TW>  ->  $BIN/conv_<TH>_<TW> (harness) and $BIN/prof_<TH>_<TW> (driver)
build_tile() {
    local th=$1 tw=$2 tmp
    tmp="$(mktemp -d)"
    sed -e "s/constexpr int TILE_H = [0-9]*;/constexpr int TILE_H = $th;/" \
        -e "s/constexpr int TILE_W = [0-9]*;/constexpr int TILE_W = $tw;/" \
        "$TASK1/src/conv_tile.cpp" > "$tmp/conv_tile.cpp"
    # shellcheck disable=SC2086
    g++ $FLAGS $STAGE_SRC "$tmp/conv_tile.cpp" "$TASK1/src/main.cpp" -o "$BIN/conv_${th}_${tw}"
    # shellcheck disable=SC2086
    g++ $FLAGS $STAGE_SRC "$tmp/conv_tile.cpp" "$TASK1/scripts/prof.cpp" -o "$BIN/prof_${th}_${tw}"
    rm -rf "$tmp"
}

# harness_row <bin> <stage> <H> <W> <K>  ->  "time_ms speedup"  (harness median of 7)
# Fields read from the end so the two-word "naive (ref)" label does not shift them.
harness_row() {
    taskset -c "$CPU" "$1" "$2" "$3" "$4" "$5" 2>/dev/null \
        | awk -v s="$2" '$1==s { sp=$NF; gsub(/x/,"",sp); print $(NF-2), sp }'
}

# counters <bin> <stage> <H> <W> <K>  ->  "mpki missrate_pct" from L1-D load counters
counters() {
    local t; t="$(mktemp)"
    perf stat -x, -o "$t" -e instructions,L1-dcache-loads,L1-dcache-load-misses -- \
        taskset -c "$CPU" "$1" "$2" "$3" "$4" "$5" "$REPS" >/dev/null 2>&1
    awk -F, '
        $3=="instructions"          {i=$1}
        $3=="L1-dcache-loads"       {l=$1}
        $3=="L1-dcache-load-misses" {m=$1}
        END { printf "%.3f %.3f", 1000*m/i, 100*m/l }' "$t"
    rm -f "$t"
}
