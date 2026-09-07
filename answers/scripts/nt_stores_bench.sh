#!/usr/bin/env bash
# Task 1D sub-experiment: effect of non-temporal (streaming) output stores in
# conv_optimized, K=3. Two builds of the SAME kernel -- NT_STORES=1 (always stream
# when aligned) and NT_STORES=0 (plain _storeu_ps) -- timed interleaved trial by
# trial so machine drift cancels in the per-trial ratio.
# Speedup = t(plain stores) / t(stream stores).  K=5 is a negative control (that
# path has no stream stores -> ratio ~1.0 = the method's noise floor).
#
#   ./answers/scripts/nt_stores_bench.sh
#   SIZES="1024 2048 3072" TRIALS=12 ./answers/scripts/nt_stores_bench.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/lib.sh"

TR="${TRIALS:-8}"
SPEEDREPS="${SPEEDREPS:-15}"
SIZES="${SIZES:-512 1024 1536 2048 2560 3072}"
KS="${KS:-3 5}"
OUT="$DATA/nt_stores.csv"

REST="$TASK1/src/conv_naive.cpp $TASK1/src/conv_reorder.cpp $TASK1/src/conv_unroll.cpp \
      $TASK1/src/conv_tile.cpp $TASK1/src/conv_simd.cpp $TASK1/src/conv_optimized.cpp \
      $TASK1/scripts/prof.cpp"
# shellcheck disable=SC2086
g++ $FLAGS -DNT_STORES=1 $REST -o "$BIN/prof_nt_on"
# shellcheck disable=SC2086
g++ $FLAGS -DNT_STORES=0 $REST -o "$BIN/prof_nt_off"

tc() { perf stat -x, -e task-clock -- taskset -c "$CPU" "$1" optimized "$2" "$2" "$3" "$SPEEDREPS" 2>&1 \
       | awk -F, '/task-clock/{print $1}'; }

echo "size,K,t_stream_ms,t_plain_ms,speedup" > "$OUT"
for K in $KS; do
  for n in $SIZES; do
    CHECK=1 "$BIN/prof_nt_on"  optimized "$n" "$n" "$K" 1 2>&1 | grep -q "(OK)" || { echo "WRONG on  $n K$K"; exit 1; }
    CHECK=1 "$BIN/prof_nt_off" optimized "$n" "$n" "$K" 1 2>&1 | grep -q "(OK)" || { echo "WRONG off $n K$K"; exit 1; }
    ratios=""
    on_min=""; off_min=""
    for ((i=0;i<TR;++i)); do
      on="$(tc "$BIN/prof_nt_on"  "$n" "$K")"
      off="$(tc "$BIN/prof_nt_off" "$n" "$K")"
      ratios+="$(awk -v a="$off" -v b="$on" 'BEGIN{printf "%.4f\n", a/b}')"$'\n'
      awk -v x="$on"  -v m="${on_min:-9e9}"  'BEGIN{exit !(x<m)}'  && on_min="$on"
      awk -v x="$off" -v m="${off_min:-9e9}" 'BEGIN{exit !(x<m)}' && off_min="$off"
    done
    med="$(printf '%s' "$ratios" | sort -n | awk 'NF{a[n++]=$1} END{print a[int((n-1)/2)]}')"
    printf "%s,%s,%.3f,%.3f,%.3f\n" "$n" "$K" \
      "$(awk -v v="$on_min" -v r="$SPEEDREPS" 'BEGIN{printf "%.3f", v/r}')" \
      "$(awk -v v="$off_min" -v r="$SPEEDREPS" 'BEGIN{printf "%.3f", v/r}')" \
      "$med" | tee -a "$OUT"
  done
done
echo "wrote $OUT"
