#!/usr/bin/env bash
# perf stat one stage in isolation (via bin/prof  no naive in the counted region),
# pinned to one core. Args pass straight through to bin/prof: <stage> [H W K] [reps] [seed]
#   ./scripts/perf.sh reorder 2048 2048 3
#   CPU=3 PERF_REPS=3 ./scripts/perf.sh tile 2048 2048 3 40
#
# bin/prof does one naive + one warmup call before the counted loop; use reps >= 20 so
# that setup is <5% of the counts. LLC-* are <not supported> on Zen  set EVENTS= with
# raw events from `perf list` if you need L2/L3.
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_build_prof.sh
build_prof

EVENTS="${EVENTS:-instructions,cycles,L1-dcache-loads,L1-dcache-load-misses,cache-references,cache-misses}"
exec perf stat -r "${PERF_REPS:-1}" -e "$EVENTS" -- \
    taskset -c "${CPU:-1}" ./bin/prof "$@"
