#!/usr/bin/env bash
# Task 2B sweep: SIMD width x matrix size.
#   time   : median ms of the kernel  (naive ref not timed)
#   instr  : `perf -e instructions` over `perf <PN>` mode / PN  = per-call kernel instr
#            (perf mode runs NO naive ref, so the count is the kernel only)
# Writes answers/data/task2b.csv:  width,bits,size,instructions,ms
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$HERE/bin"
DATA="$(cd "$HERE/../.." && pwd)/answers/data"; mkdir -p "$DATA"
OUT="$DATA/task2b.csv"

CPU="${CPU:-1}"
REPS="${REPS:-7}"          # timed reps for the ms measurement
PN="${PN:-20}"             # kernel calls inside one perf run
SIZES="${SIZES:-128 256 384 512 768 1024 1536 2048}"
WIDTHS="${WIDTHS:-scalar sse avx2 avx512}"

bash "$HERE/build.sh"
echo "width,bits,size,instructions,ms" > "$OUT"

for w in $WIDTHS; do
    for s in $SIZES; do
        taskset -c "$CPU" "$BIN/wk_$w" "$s" "$s" "$s" check || { echo "  $w $s check FAIL"; continue; }
        ms="$(taskset -c "$CPU" "$BIN/wk_$w" "$s" "$s" "$s" time "$REPS" | cut -d, -f5)"
        tot="$(perf stat -x, -e instructions -- \
               taskset -c "$CPU" "$BIN/wk_$w" "$s" "$s" "$s" perf "$PN" 2>&1 >/dev/null \
               | awk -F, '/instructions/ {print $1; exit}')"
        instr="$(awk -v t="$tot" -v n="$PN" 'BEGIN{printf "%.0f", t/n}')"
        echo "$w,$(printf '%s' "$w" | sed 's/scalar/0/;s/sse/128/;s/avx2/256/;s/avx512/512/'),$s,$instr,$ms" | tee -a "$OUT"
    done
done
echo; echo "wrote $OUT"
