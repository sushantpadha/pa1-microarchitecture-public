# Shared helpers for the Task 1B tiling experiments.
# conv_tile.cpp tiles in 2D: constexpr TILE_H (rows) x TILE_W (cols).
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
SPEEDREPS="${SPEEDREPS:-25}"  # prof.cpp internal reps for the timed loop
TRIALS="${TRIALS:-4}"        # timing trials per config; we keep the MINIMUM
CTRIALS="${CTRIALS:-3}"      # counter trials per config; we keep the MEDIAN

STAGE_SRC="$TASK1/src/conv_naive.cpp $TASK1/src/conv_reorder.cpp $TASK1/src/conv_unroll.cpp \
           $TASK1/src/conv_simd.cpp $TASK1/src/conv_optimized.cpp"

# build_tile <TH> <TW>  ->  $BIN/prof_<TH>_<TW>  (isolated single-stage driver)
build_tile() {
    local th=$1 tw=$2 tmp
    tmp="$(mktemp -d)"
    sed -e "s/constexpr int TILE_H = [0-9]*;/constexpr int TILE_H = $th;/" \
        -e "s/constexpr int TILE_W = [0-9]*;/constexpr int TILE_W = $tw;/" \
        "$TASK1/src/conv_tile.cpp" > "$tmp/conv_tile.cpp"
    # shellcheck disable=SC2086
    g++ $FLAGS $STAGE_SRC "$tmp/conv_tile.cpp" "$TASK1/scripts/prof.cpp" -o "$BIN/prof_${th}_${tw}"
    rm -rf "$tmp"
}

# mintc <bin> <stage> <H> <W> <K>  ->  minimum task-clock (ms) over TRIALS runs of
# SPEEDREPS reps. The minimum rejects scheduler-preemption / thermal outliers: a run
# is only ever slowed by interference, never sped up, so the fastest trial is the
# cleanest estimate of the kernel's own cost. Ratios of two mintc values cancel the
# rep count, so we return the raw task-clock.
mintc() {
    local best="" t i
    for ((i = 0; i < TRIALS; ++i)); do
        t="$(perf stat -x, -e task-clock -- \
             taskset -c "$CPU" "$1" "$2" "$3" "$4" "$5" "$SPEEDREPS" 2>&1 \
             | awk -F, '/task-clock/ {print $1}')"
        [ -z "$best" ] && best="$t"
        awk -v a="$t" -v b="$best" 'BEGIN{exit !(a<b)}' && best="$t"
    done
    echo "$best"
}

# counters <bin> <stage> <H> <W> <K>  ->  "mpki missrate_pct"  (median of CTRIALS)
counters() {
    local i mk mr
    { for ((i = 0; i < CTRIALS; ++i)); do
        local t; t="$(mktemp)"
        perf stat -x, -o "$t" -e instructions,L1-dcache-loads,L1-dcache-load-misses -- \
            taskset -c "$CPU" "$1" "$2" "$3" "$4" "$5" "$REPS" >/dev/null 2>&1
        awk -F, '
            $3=="instructions"          {ins=$1}
            $3=="L1-dcache-loads"       {ld=$1}
            $3=="L1-dcache-load-misses" {ms=$1}
            END { printf "%.3f %.3f\n", 1000*ms/ins, 100*ms/ld }' "$t"
        rm -f "$t"
      done; } | sort -n | awk -v n="$CTRIALS" 'NR==int((n+1)/2){print; exit}'
}
