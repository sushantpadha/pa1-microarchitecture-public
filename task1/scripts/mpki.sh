#!/usr/bin/env bash
# L1-D MPKI (L1 dcache load misses per 1000 instructions) for ONE stage in isolation,
# via bin/prof (no naive in the counted region). This is the Task 1B metric.
#
# Args pass straight through to bin/prof: <stage> [H W K] [reps] [seed]
#   ./scripts/mpki.sh naive 2048 2048 3
#   for t in naive reorder unroll tile simd optimized; do
#       printf '%-10s ' "$t"; ./scripts/mpki.sh "$t" 2048 2048 3; done
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_build_prof.sh
build_prof

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
perf stat -x, -o "$tmp" \
    -e instructions,L1-dcache-loads,L1-dcache-load-misses -- \
    taskset -c "${CPU:-1}" ./bin/prof "$@" >/dev/null

awk -F, '
    $3=="instructions"          {ins=$1}
    $3=="L1-dcache-loads"       {ld=$1}
    $3=="L1-dcache-load-misses" {miss=$1}
    END {
        if (ins+0==0) { print "no instruction count"; exit 1 }
        printf "L1D MPKI=%.3f  (misses=%d, loads=%d, ins=%d, miss/load=%.4f)\n", \
               1000.0*miss/ins, miss, ld, ins, (ld+0? miss/ld : 0)
    }' "$tmp"
