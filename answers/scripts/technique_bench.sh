#!/usr/bin/env bash
# Task 1D data: speedup of each technique vs naive, K=3, one row per (size, stage).
# Uses the harness (./bin/conv, its own median of 7) run RUNS times pinned to one
# core; we keep the median speedup. The harness's short pinned bursts are robust to
# background load, unlike a sustained isolated-timing loop. Writes
# answers/data/technique_k3.csv (read by plot_technique.py).
#
#   ./answers/scripts/technique_bench.sh
#   SIZES="256 512 1024 2048" RUNS=5 CPU=1 ./answers/scripts/technique_bench.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK1="$(cd "$HERE/../../task1" && pwd)"
DATA="$(cd "$HERE/.." && pwd)/data"
CPU="${CPU:-1}"
RUNS="${RUNS:-5}"
SIZES="${SIZES:-256 512 1024 2048}"
STAGES="reorder unroll tile simd optimized"
OUT="$DATA/technique_k3.csv"

make -C "$TASK1" >/dev/null

echo "size,stage,speedup" > "$OUT"
for n in $SIZES; do
    declare -A acc=()
    for ((r = 0; r < RUNS; ++r)); do
        while read -r name yes _ _ sp; do
            [ "$yes" = yes ] || continue
            case " $STAGES " in *" $name "*) acc[$name]+="${sp%x} ";; esac
        done < <(taskset -c "$CPU" "$TASK1/bin/conv" all "$n" "$n" 3 \
                 | awk '{print $1, $2, $3, $4, $5}')
    done
    for st in $STAGES; do
        med="$(printf '%s\n' ${acc[$st]} | sort -n | awk '{a[n++]=$1} END{print a[int((n-1)/2)]}')"
        printf "%s,%s,%.2f\n" "$n" "$st" "$med" | tee -a "$OUT"
    done
    unset acc
done
echo "wrote $OUT"
