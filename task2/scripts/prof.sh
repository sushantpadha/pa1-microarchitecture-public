#!/usr/bin/env bash
# Build the single-stage matmul profiling driver (scripts/prof.cpp) with the SAME pinned
# flags as the Makefile, then run it pinned to one core. Runs ONLY the named stage -- no
# naive comparison in the counted region -- so perf/time reflect your code alone.
#
# Args pass straight through to bin/prof:  <stage> [M N K] [reps] [seed]
#   ./scripts/prof.sh simd
#   ./scripts/prof.sh optimized 2048 2048 2048 20
#   CHECK=1 ./scripts/prof.sh optimized 1024 1024 1024   # correctness gate, then exit
#   CPU=3   ./scripts/prof.sh prefetch
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_build_prof.sh
build_prof
exec taskset -c "${CPU:-1}" ./bin/prof "$@"
