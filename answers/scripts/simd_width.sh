#!/usr/bin/env bash
# Task 1C: SIMD width study for 2D convolution.
# For each (width, size): retired instructions per call (perf over the isolated
# driver's counted loop) and time per call (ms). width = naive | 128 | 256 | 512.
# Writes answers/data/simd_width.csv  (width,size,k,instructions,ms)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK1="$(cd "$HERE/../../task1" && pwd)"
BIN="$(cd "$HERE/.." && pwd)/.build"; mkdir -p "$BIN"
DATA="$(cd "$HERE/.." && pwd)/data"; mkdir -p "$DATA"
OUT="$DATA/simd_width.csv"

CPU="${CPU:-1}"
REPS="${REPS:-30}"                     # kernel calls inside one perf run
K="${K:-3}"
SIZES="${SIZES:-256 512 1024 2048 3072 4096}"
WIDTHS="${WIDTHS:-naive 128 256 512}"
FLAGS="-std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma -mavx512f -I$TASK1/include"

g++ $FLAGS "$TASK1/src/conv_naive.cpp" "$TASK1/src/conv_simd.cpp" \
    "$HERE/conv_width_prof.cpp" -o "$BIN/cwprof"

echo "width,size,k,instructions,ms" > "$OUT"
for w in $WIDTHS; do
    for s in $SIZES; do
        # one-time correctness gate (separate run, uses the naive reference)
        CHECK=1 taskset -c "$CPU" "$BIN/cwprof" "$w" "$s" "$s" "$K" >/dev/null || {
            echo "  $w $s: FAILED CHECK"; continue; }
        # median ms per call: driver times its own loop, no naive call
        ms="$(taskset -c "$CPU" "$BIN/cwprof" "$w" "$s" "$s" "$K" "$REPS" 2>/dev/null | cut -d, -f5)"
        # retired instructions: perf total over REPS kernel-only calls / REPS.
        # No naive call and no ref buffer in this run, so no leakage.
        tot="$(perf stat -x, -e instructions -- \
               taskset -c "$CPU" "$BIN/cwprof" "$w" "$s" "$s" "$K" "$REPS" 2>&1 >/dev/null \
               | awk -F, '/instructions/ {print $1; exit}')"
        instr="$(awk -v t="$tot" -v n="$REPS" 'BEGIN{printf "%.0f", t/n}')"
        echo "$w,$s,$K,$instr,$ms" | tee -a "$OUT"
    done
done
echo; echo "wrote $OUT"
