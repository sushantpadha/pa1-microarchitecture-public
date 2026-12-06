#!/usr/bin/env bash
# report_bench.sh -- Task 2 report data collection. Run on a machine with `perf`
# (and ideally root + msr-tools). Builds bin/prof variants with -D knobs, times each
# under `perf stat` pinned to one core, and writes CSV rows to task2/report_data/.
#
#   cd task2 && ./scripts/report_bench.sh            # everything
#   ./scripts/report_bench.sh size pfdist pflevel    # only named sweeps
#   CPU=3 ./scripts/report_bench.sh                  # pin to a different core
#   REPS_SCALE=2 ./scripts/report_bench.sh           # double every rep count (less noise, slower)
#
# Sweeps: size  pfonoff  pfdist  pflevel  hwpf  simd   (default: all)
#
# Output: task2/report_data/<sweep>.csv  +  env.txt (machine description).
# Commit the whole task2/report_data/ directory.
set -uo pipefail
cd "$(dirname "$0")/.."

CPU="${CPU:-1}"
RS="${REPS_SCALE:-1}"
OUT="report_data"
mkdir -p "$OUT" bin
PINNED="-std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma -Iinclude -Wall"
SRC="src/matmul_naive.cpp src/matmul_simd.cpp src/matmul_prefetch.cpp src/matmul_optimized.cpp scripts/prof.cpp"

HAVE_AVX512=0;  grep -qw avx512f /proc/cpuinfo && HAVE_AVX512=1
HAVE_PERF=0;    sudo perf stat -x, -e task-clock -- true >/dev/null 2>&1 && HAVE_PERF=1
HAVE_RDMSR=0;   command -v rdmsr >/dev/null 2>&1 && command -v wrmsr >/dev/null 2>&1 && HAVE_RDMSR=1
VENDOR="$(awk -F': ' '/vendor_id/{print $2; exit}' /proc/cpuinfo)"

# ---------------------------------------------------------------- machine info
{
  echo "date            $(date -Iseconds)"
  echo "host            $(hostname)"
  echo "cpu             $(awk -F': ' '/model name/{print $2; exit}' /proc/cpuinfo)"
  echo "vendor          $VENDOR"
  echo "avx512f         $HAVE_AVX512"
  echo "perf            $HAVE_PERF"
  echo "rdmsr/wrmsr     $HAVE_RDMSR   (root=$([ "$(id -u)" = 0 ] && echo yes || echo no))"
  echo "flags           $PINNED"
  echo "git branch      $(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
  echo "git commit      $(git rev-parse --short HEAD 2>/dev/null)"
  echo "nproc           $(nproc)"
  echo "governor        $(cat /sys/devices/system/cpu/cpu${CPU}/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
} | tee "$OUT/env.txt"
echo

# ---------------------------------------------------------------- HW prefetch MSR
PF_MSR=""; PF_MASK=""
case "$VENDOR" in
  GenuineIntel) PF_MSR=0x1A4;        PF_MASK=0xf  ;;
  AuthenticAMD) PF_MSR=0xC0000108;   PF_MASK=0x2f ;;
esac
declare -A MSR_SAVE=()
MSR_DIRTY=0
hwpf_disable() {   # returns 0 if it actually disabled
  [ "$HAVE_RDMSR" = 1 ] && [ -n "$PF_MSR" ] || return 1
  local w=(wrmsr); [ "$(id -u)" -ne 0 ] && w=(sudo -n wrmsr)
  local r=(rdmsr); [ "$(id -u)" -ne 0 ] && r=(sudo -n rdmsr)
  local c
  for c in $(seq 0 $(( $(nproc) - 1 ))); do
    MSR_SAVE[$c]="$(${r[@]} -c -p "$c" "$PF_MSR" 2>/dev/null)" || return 1
    "${w[@]}" -p "$c" "$PF_MSR" "$PF_MASK" 2>/dev/null || return 1
  done
  MSR_DIRTY=1
  return 0
}
hwpf_restore() {
  [ "$MSR_DIRTY" = 1 ] || return 0
  local w=(wrmsr); [ "$(id -u)" -ne 0 ] && w=(sudo -n wrmsr)
  local c; for c in "${!MSR_SAVE[@]}"; do "${w[@]}" -p "$c" "$PF_MSR" "${MSR_SAVE[$c]}" 2>/dev/null || true; done
  MSR_DIRTY=0
}
trap hwpf_restore EXIT

# ---------------------------------------------------------------- perf events
probe() {  # echo the comma list of events perf can open here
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

# ---------------------------------------------------------------- selection
SEL=("$@"); [ "${#SEL[@]}" -eq 0 ] && SEL=(all)
want() { case " ${SEL[*]} " in *" all "*) return 0;; *" $1 "*) return 0;; *) return 1;; esac; }

# ---------------------------------------------------------------- build cache
declare -A BUILT
build() {  # build $2... (-D flags) -> bin/prof_$1 ; echo path or "" on failure
  local tag="$1"; shift
  local bin="bin/prof_$tag"
  if [ -z "${BUILT[$tag]:-}" ]; then
    if g++ $PINNED "$@" $SRC -o "$bin" 2>/dev/null; then BUILT[$tag]="$bin"; else BUILT[$tag]="FAIL"; fi
  fi
  [ "${BUILT[$tag]}" = FAIL ] && echo "" || echo "$bin"
}

reps_for() {  # scale reps down for big / slow configs
  local stage=$1 sz=$2 base=20
  # naive and the scalar `prefetch` stage are ~30x slower than the SIMD kernels
  { [ "$stage" = naive ] || [ "$stage" = prefetch ]; } && base=4
  if   [ "$sz" -ge 3072 ]; then base=$(( base<2?base:2 ));
  elif [ "$sz" -ge 2048 ]; then base=$(( base>6?6:base ));
  elif [ "$sz" -ge 1536 ]; then base=$(( base>10?10:base )); fi
  echo $(( base * RS < 1 ? 1 : base * RS ))
}

# one measured run -> one CSV line appended to $CSV
# args: csv sweep stage bin M N K reps  pf_dist pf_hint simd_w hw_pf mopf
measure() {
  local csv=$1 sweep=$2 stage=$3 bin=$4 M=$5 N=$6 K=$7 reps=$8
  local pfd=$9 pfh=${10} sw=${11} hwpf=${12} mopf=${13}
  [ -n "$bin" ] || { echo "  skip $stage $M^3 ($sweep): build failed"; return; }
  # correctness gate (cheap, separate process)
  CHECK=1 "$bin" "$stage" "$M" "$N" "$K" 1 >/dev/null 2>/tmp/rb_chk || true
  grep -q "(OK)" /tmp/rb_chk || { echo "  WRONG: $stage $M $N $K [$sweep pfd=$pfd pfh=$pfh sw=$sw]"; return; }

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
  echo "  ok  $sweep $stage ${M}x${N}x${K} reps=$reps pfd=$pfd pfh=$pfh sw=$sw hwpf=$hwpf mopf=$mopf"
}

HDR="sweep,stage,M,N,K,reps,pf_dist,pf_hint,simd_w,hw_pf,mo_pf,time_ms,gflops,instructions,cycles,ipc,l1_acc,l1_miss,l2_acc,l2_miss,l3_acc,l3_miss,sw_pf"

# ================================================================ SIZE sweep
if want size; then
  CSV="$OUT/size.csv"; echo "$HDR" > "$CSV"
  echo "== size sweep =="
  b0=$(build base)
  for sz in 256 512 1024 1536 2048 3072; do
    for st in naive simd prefetch optimized; do
      { [ "$st" = naive ] && [ "$sz" -gt 2048 ]; } && continue
      measure "$CSV" size "$st" "$b0" "$sz" "$sz" "$sz" "$(reps_for "$st" "$sz")" na na auto 0 na
    done
  done
fi

# ================================================================ PF on/off (2A + 2C speedup)
if want pfonoff; then
  CSV="$OUT/pfonoff.csv"; echo "$HDR" > "$CSV"
  echo "== prefetch on/off sweep =="
  bpn=$(build pf_none -DMP_PF=0)
  bpy=$(build base)
  bon=$(build base)
  bof=$(build mo_off -DMO_PF=0)
  for sz in 512 1024 1536 2048 3072; do
    r=$(reps_for prefetch "$sz")
    measure "$CSV" pfonoff prefetch "$bpn" "$sz" "$sz" "$sz" "$r" 0  na auto 0 na
    measure "$CSV" pfonoff prefetch "$bpy" "$sz" "$sz" "$sz" "$r" 48 3  auto 0 na
    r=$(reps_for optimized "$sz")
    measure "$CSV" pfonoff optimized "$bof" "$sz" "$sz" "$sz" "$r" na na auto 0 0
    measure "$CSV" pfonoff optimized "$bon" "$sz" "$sz" "$sz" "$r" na na auto 0 1
  done
fi

# ================================================================ PF distance sweep
if want pfdist; then
  CSV="$OUT/pfdist.csv"; echo "$HDR" > "$CSV"
  echo "== prefetch distance sweep =="
  for sz in 1024 2048; do
    r=$(reps_for prefetch "$sz")
    for d in 0 8 16 32 48 64 96 128 192 256; do
      measure "$CSV" pfdist prefetch "$(build pfd_$d -DMP_PF=$d -DMP_PF_HINT=3)" "$sz" "$sz" "$sz" "$r" "$d" 3 auto 0 na
    done
    r=$(reps_for optimized "$sz")
    for d in 4 8 16 32 64 128; do
      measure "$CSV" pfdist optimized "$(build opfd_$d -DMO_PF_DIST=$d)" "$sz" "$sz" "$sz" "$r" "$d" 3 auto 0 1
    done
  done
fi

# ================================================================ PF level (T0/T1/T2/NTA)
if want pflevel; then
  CSV="$OUT/pflevel.csv"; echo "$HDR" > "$CSV"
  echo "== prefetch cache-fill-level sweep =="
  for sz in 1024 2048; do
    r=$(reps_for prefetch "$sz")
    for h in 0 1 2 3; do   # NTA T2 T1 T0
      measure "$CSV" pflevel prefetch "$(build pfh_$h -DMP_PF=48 -DMP_PF_HINT=$h)" "$sz" "$sz" "$sz" "$r" 48 "$h" auto 0 na
    done
    r=$(reps_for optimized "$sz")
    for h in 0 1 2 3; do
      measure "$CSV" pflevel optimized "$(build opfh_$h -DMO_PF_HINT=$h)" "$sz" "$sz" "$sz" "$r" na "$h" auto 0 1
    done
  done
fi

# ================================================================ HW prefetcher on/off
if want hwpf; then
  CSV="$OUT/hwpf.csv"; echo "$HDR" > "$CSV"
  echo "== hardware-prefetcher on/off sweep =="
  b0=$(build base)
  for hw in 1 0; do   # 1 = enabled (leave alone), 0 = disabled via MSR
    if [ "$hw" = 0 ]; then
      hwpf_disable && echo "  HW prefetch DISABLED" || { echo "  (cannot disable HW prefetch -- need root + msr-tools; skipping hw=0)"; break; }
    fi
    for sz in 1024 2048; do
      for st in simd prefetch optimized; do
        measure "$CSV" hwpf "$st" "$b0" "$sz" "$sz" "$sz" "$(reps_for "$st" "$sz")" na na auto "$hw" na
      done
    done
    [ "$hw" = 0 ] && { hwpf_restore; echo "  HW prefetch restored"; }
  done
fi

# ================================================================ SIMD width (2B)
if want simd; then
  CSV="$OUT/simd.csv"; echo "$HDR" > "$CSV"
  echo "== SIMD width sweep =="
  for sz in 512 1024 2048; do
    measure "$CSV" simd naive "$(build base)"        "$sz" "$sz" "$sz" "$(reps_for naive "$sz")" na na 0   0 na
    measure "$CSV" simd simd  "$(build sw2 -DMM_SIMD_W=2)" "$sz" "$sz" "$sz" "$(reps_for simd "$sz")" na na 256 0 na
    if [ "$HAVE_AVX512" = 1 ]; then
      measure "$CSV" simd simd "$(build sw5 -DMM_SIMD_W=5)" "$sz" "$sz" "$sz" "$(reps_for simd "$sz")" na na 512 0 na
    else
      echo "  (no avx512f on this CPU -- skipping 512-bit)"
    fi
  done
fi

echo
echo "done. CSVs in $OUT/ :"
ls -la "$OUT"
echo
echo "Commit: git add task2/report_data && git commit -m 'task2 report bench data (<hostname>)'"
