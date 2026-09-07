#!/usr/bin/env bash
# report_bench_2a.sh -- focused Task 2A re-run: prefetch-distance sweep,
# prefetch-fill-level sweep, and HW-prefetcher on/off (now including naive SGEMM).
# Same machinery as report_bench.sh; just the three 2A sweeps, prefetch/naive only.
#
#   cd task2 && sudo -E ./scripts/report_bench_2a.sh          # all three
#   ./scripts/report_bench_2a.sh pfdist pflevel               # pick sweeps
#   REPS_SCALE=2 ./scripts/report_bench_2a.sh                 # less noise, slower
#   CPU=3 ./scripts/report_bench_2a.sh
#
# Output: task2/report_data/{pfdist,pflevel,hwpf}.csv + env_2a.txt
set -uo pipefail
cd "$(dirname "$0")/.."

CPU="${CPU:-1}"
RS="${REPS_SCALE:-1}"
OUT="report_data"
mkdir -p "$OUT" bin
PINNED="-std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma -Iinclude -Wall"
SRC="src/matmul_naive.cpp src/matmul_simd.cpp src/matmul_prefetch.cpp src/matmul_optimized.cpp scripts/prof.cpp"

HAVE_PERF=0;    sudo perf stat -x, -e task-clock -- true >/dev/null 2>&1 && HAVE_PERF=1
HAVE_RDMSR=0;   command -v rdmsr >/dev/null 2>&1 && command -v wrmsr >/dev/null 2>&1 && HAVE_RDMSR=1
VENDOR="$(awk -F': ' '/vendor_id/{print $2; exit}' /proc/cpuinfo)"

{
  echo "date            $(date -Iseconds)"
  echo "host            $(hostname)"
  echo "cpu             $(awk -F': ' '/model name/{print $2; exit}' /proc/cpuinfo)"
  echo "vendor          $VENDOR"
  echo "perf            $HAVE_PERF"
  echo "rdmsr/wrmsr     $HAVE_RDMSR   (root=$([ "$(id -u)" = 0 ] && echo yes || echo no))"
  echo "flags           $PINNED"
  echo "git commit      $(git rev-parse --short HEAD 2>/dev/null)"
  echo "governor        $(cat /sys/devices/system/cpu/cpu${CPU}/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
} | tee "$OUT/env_2a.txt"
echo

# ---------------------------------------------------------------- HW prefetch MSR
PF_MSR=""; PF_MASK=""
case "$VENDOR" in
  GenuineIntel) PF_MSR=0x1A4;        PF_MASK=0xf  ;;
  AuthenticAMD) PF_MSR=0xC0000108;   PF_MASK=0x2f ;;
esac
declare -A MSR_SAVE=()
MSR_DIRTY=0
hwpf_disable() {
  [ "$HAVE_RDMSR" = 1 ] && [ -n "$PF_MSR" ] || return 1
  local w=(wrmsr); [ "$(id -u)" -ne 0 ] && w=(sudo -n wrmsr)
  local r=(rdmsr); [ "$(id -u)" -ne 0 ] && r=(sudo -n rdmsr)
  local c
  for c in $(seq 0 $(( $(nproc) - 1 ))); do
    MSR_SAVE[$c]="$(${r[@]} -c -p "$c" "$PF_MSR" 2>/dev/null)" || return 1
    "${w[@]}" -p "$c" "$PF_MSR" "$PF_MASK" 2>/dev/null || return 1
  done
  MSR_DIRTY=1; return 0
}
hwpf_restore() {
  [ "$MSR_DIRTY" = 1 ] || return 0
  local w=(wrmsr); [ "$(id -u)" -ne 0 ] && w=(sudo -n wrmsr)
  local c; for c in "${!MSR_SAVE[@]}"; do "${w[@]}" -p "$c" "$PF_MSR" "${MSR_SAVE[$c]}" 2>/dev/null || true; done
  MSR_DIRTY=0
}
trap hwpf_restore EXIT

# ---------------------------------------------------------------- perf events
probe() {
  local ev keep=""
  for ev in $1; do
    sudo perf stat -x, -e "$ev" -- taskset -c "$CPU" true >/dev/null 2>&1 && keep+="${keep:+,}$ev"
  done
  echo "$keep"
}
EV_CORE="task-clock,instructions,cycles"
EV_CACHE="$(probe "L1-dcache-loads L1-dcache-load-misses
  l2_rqsts.all_demand_references l2_rqsts.all_demand_miss
  l2_cache_req_stat.ic_dc_hit_in_l2 l2_cache_req_stat.ic_dc_miss_in_l2
  longest_lat_cache.reference longest_lat_cache.miss
  LLC-loads LLC-load-misses cache-references cache-misses
  sw_prefetch_access.t0 sw_prefetch_access.nta sw_prefetch_access.t1_t2
  ls_sw_pf_dc_fills.all ls_pref_instr_disp.prefetch")"
echo "cache/pf events: ${EV_CACHE:-<none>}"
echo

SEL=("$@"); [ "${#SEL[@]}" -eq 0 ] && SEL=(all)
want() { case " ${SEL[*]} " in *" all "*) return 0;; *" $1 "*) return 0;; *) return 1;; esac; }

declare -A BUILT
build() {
  local tag="$1"; shift
  local bin="bin/prof_$tag"
  if [ -z "${BUILT[$tag]:-}" ]; then
    if g++ $PINNED "$@" $SRC -o "$bin" 2>/dev/null; then BUILT[$tag]="$bin"; else BUILT[$tag]="FAIL"; fi
  fi
  [ "${BUILT[$tag]}" = FAIL ] && echo "" || echo "$bin"
}

reps_for() {  # naive and scalar prefetch are ~30x slower than the SIMD kernels
  local stage=$1 sz=$2 base=$(( 10 * RS ))
  { [ "$stage" = naive ] || [ "$stage" = prefetch ]; } && base=$(( 4 * RS ))
  [ "$sz" -ge 2048 ] && base=$(( base > 4 ? 4 : base ))
  echo $(( base < 1 ? 1 : base ))
}

# args: csv sweep stage bin M N K reps  pf_dist pf_hint simd_w hw_pf mopf
measure() {
  local csv=$1 sweep=$2 stage=$3 bin=$4 M=$5 N=$6 K=$7 reps=$8
  local pfd=$9 pfh=${10} sw=${11} hwpf=${12} mopf=${13}
  [ -n "$bin" ] || { echo "  skip $stage $M ($sweep): build failed"; return; }
  CHECK=1 "$bin" "$stage" "$M" "$N" "$K" 1 >/dev/null 2>/tmp/rb_chk || true
  grep -q "(OK)" /tmp/rb_chk || { echo "  WRONG: $stage $M [$sweep pfd=$pfd pfh=$pfh]"; return; }

  local tmp; tmp="$(mktemp)"
  if [ "$HAVE_PERF" = 1 ]; then
    sudo perf stat -x, -o "$tmp" -e "${EV_CORE}${EV_CACHE:+,$EV_CACHE}" \
      -- taskset -c "$CPU" "$bin" "$stage" "$M" "$N" "$K" "$reps" >/dev/null 2>&1
  else
    local t0 t1; t0=$(date +%s.%N)
    taskset -c "$CPU" "$bin" "$stage" "$M" "$N" "$K" "$reps" >/dev/null 2>&1
    t1=$(date +%s.%N)
    echo "$(awk "BEGIN{print ($t1-$t0)*1000}"),msec,task-clock" > "$tmp"
  fi
  awk -F, -v csv="$csv" -v sweep="$sweep" -v stage="$stage" -v M="$M" -v N="$N" -v K="$K" \
      -v reps="$reps" -v pfd="$pfd" -v pfh="$pfh" -v sw="$sw" -v hwpf="$hwpf" -v mopf="$mopf" '
    $1 ~ /^[0-9]/ && $3 != "" { v[$3]=$1+0 }
    END {
      tc=v["task-clock"]; ins=v["instructions"]; cyc=v["cycles"]
      ms = tc/reps
      gf = (ms>0) ? (2.0*M*N*K/1e9)/(ms/1000.0) : 0
      l1a=v["L1-dcache-loads"]; l1m=v["L1-dcache-load-misses"]
      l2a=v["l2_rqsts.all_demand_references"]+v["l2_cache_req_stat.ic_dc_hit_in_l2"]+v["l2_cache_req_stat.ic_dc_miss_in_l2"]
      l2m=v["l2_rqsts.all_demand_miss"]+v["l2_cache_req_stat.ic_dc_miss_in_l2"]
      l3a=v["longest_lat_cache.reference"]+v["LLC-loads"]+v["cache-references"]
      l3m=v["longest_lat_cache.miss"]+v["LLC-load-misses"]+v["cache-misses"]
      swpf=v["sw_prefetch_access.t0"]+v["sw_prefetch_access.nta"]+v["sw_prefetch_access.t1_t2"]+v["ls_sw_pf_dc_fills.all"]+v["ls_pref_instr_disp.prefetch"]
      printf "%s,%s,%d,%d,%d,%d,%s,%s,%s,%s,%s,%.4f,%.2f,%.0f,%.0f,%.4f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f\n",
        sweep,stage,M,N,K,reps,pfd,pfh,sw,hwpf,mopf,
        ms, gf, ins/reps, cyc/reps, (cyc? ins/cyc:0),
        l1a/reps,l1m/reps,l2a/reps,l2m/reps,l3a/reps,l3m/reps,swpf/reps >> csv
    }' "$tmp"
  rm -f "$tmp"
  echo "  ok  $sweep $stage ${M}  reps=$reps pfd=$pfd pfh=$pfh hwpf=$hwpf"
}

HDR="sweep,stage,M,N,K,reps,pf_dist,pf_hint,simd_w,hw_pf,mo_pf,time_ms,gflops,instructions,cycles,ipc,l1_acc,l1_miss,l2_acc,l2_miss,l3_acc,l3_miss,sw_pf"
SIZES="${SIZES:-1024 2048}"

# ================================================================ PF distance
if want pfdist; then
  CSV="$OUT/pfdist.csv"; echo "$HDR" > "$CSV"
  echo "== prefetch distance sweep (matmul_prefetch, hint T0) =="
  for sz in $SIZES; do
    r=$(reps_for prefetch "$sz")
    for d in 0 8 16 24 32 48 64 96 128 192 256; do
      measure "$CSV" pfdist prefetch "$(build pfd_$d -DMP_PF=$d -DMP_PF_HINT=3)" \
        "$sz" "$sz" "$sz" "$r" "$d" 3 na 0 na
    done
  done
fi

# ================================================================ PF fill level
if want pflevel; then
  CSV="$OUT/pflevel.csv"; echo "$HDR" > "$CSV"
  echo "== prefetch fill-level sweep (matmul_prefetch, distance 48) =="
  for sz in $SIZES; do
    r=$(reps_for prefetch "$sz")
    for h in 0 1 2 3; do   # NTA T2 T1 T0
      measure "$CSV" pflevel prefetch "$(build pfh_$h -DMP_PF=48 -DMP_PF_HINT=$h)" \
        "$sz" "$sz" "$sz" "$r" 48 "$h" na 0 na
    done
  done
fi

# ================================================================ HW prefetcher on/off (naive + prefetch)
if want hwpf; then
  CSV="$OUT/hwpf.csv"; echo "$HDR" > "$CSV"
  echo "== HW-prefetcher on/off sweep (naive + matmul_prefetch) =="
  b0=$(build base)
  for hw in 1 0; do
    if [ "$hw" = 0 ]; then
      hwpf_disable && echo "  HW prefetch DISABLED" \
        || { echo "  (cannot disable HW prefetch -- need root + msr-tools; skipping hw=0)"; break; }
    fi
    for sz in $SIZES; do
      for st in naive prefetch; do
        measure "$CSV" hwpf "$st" "$b0" "$sz" "$sz" "$sz" "$(reps_for "$st" "$sz")" na na na "$hw" na
      done
    done
    [ "$hw" = 0 ] && { hwpf_restore; echo "  HW prefetch restored"; }
  done
fi

echo
echo "done."
ls -la "$OUT"/{pfdist,pflevel,hwpf}.csv "$OUT"/env_2a.txt 2>/dev/null
