#!/usr/bin/env bash
# Build and run the harness pinned to one core. All args pass through to ./bin/conv.
#   ./scripts/run.sh                 # full graded run
#   ./scripts/run.sh reorder 2048 2048 3
#   CPU=3 ./scripts/run.sh simd
set -euo pipefail
cd "$(dirname "$0")/.."
make -s
exec taskset -c "${CPU:-1}" ./bin/conv "$@"
