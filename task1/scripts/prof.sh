#!/usr/bin/env bash
# Build the single-stage profiling driver (scripts/prof.cpp) with the SAME pinned flags
# as the Makefile, then run it pinned to one core. Runs ONLY the named stage  no naive
# comparison in the counted region  so perf/time reflect your code alone.
#
# Args pass straight through to bin/prof:  <stage> [H W K] [reps] [seed]
#   ./scripts/prof.sh tile 2048 2048 3
#   ./scripts/prof.sh tile 2048 2048 3 50 42
#   CPU=3 ./scripts/prof.sh simd
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_build_prof.sh
build_prof
exec taskset -c "${CPU:-1}" ./bin/prof "$@"
