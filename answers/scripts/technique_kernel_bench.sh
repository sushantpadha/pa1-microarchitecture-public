#!/usr/bin/env bash
# Task 1D companion data: speedup of each technique vs naive as the KERNEL size K
# grows, at fixed matrix size N (default 2048, the graded size). Same harness method
# as technique_bench.sh (median of 7 x RUNS). Writes answers/data/technique_kernel.csv
# (read by plot_technique_kernel.py).
#
#   ./answers/scripts/technique_kernel_bench.sh
#   N=1024 KS="3 5 7 9 11" RUNS=7 ./answers/scripts/technique_kernel_bench.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK1="$(cd "$HERE/../../task1" && pwd)"
DATA="$(cd "$HERE/.." && pwd)/data"
CPU="${CPU:-1}"
RUNS="${RUNS:-5}"
N="${N:-2048}"
KS="${KS:-3 5 7 9}"
STAGES="reorder unroll tile simd optimized"
OUT="$DATA/technique_kernel.csv"

make -C "$TASK1" >/dev/null

echo "n,k,stage,speedup" > "$OUT"
for k in $KS; do
    declare -A acc=()
    for ((r = 0; r < RUNS; ++r)); do
        while read -r name yes _ _ sp; do
            [ "$yes" = yes ] || continue
            case " $STAGES " in *" $name "*) acc[$name]+="${sp%x} ";; esac
        done < <(taskset -c "$CPU" "$TASK1/bin/conv" all "$N" "$N" "$k" \
                 | awk '{print $1, $2, $3, $4, $5}')
    done
    for st in $STAGES; do
        med="$(printf '%s\n' ${acc[$st]} | sort -n | awk '{a[n++]=$1} END{print a[int((n-1)/2)]}')"
        printf "%s,%s,%s,%.2f\n" "$N" "$k" "$st" "$med" | tee -a "$OUT"
    done
    unset acc
done
echo "wrote $OUT"
