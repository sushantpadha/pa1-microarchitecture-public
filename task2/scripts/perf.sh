#!/usr/bin/env bash
# perf-profile ONE matmul stage in isolation (via bin/prof, no naive in the counted
# region), pinned to one core. Reports memory-access behaviour: L1 / L2 / L3 accesses,
# misses, miss rate and MPKI, plus the CPU's hardware-prefetcher enable/disable state.
#
#   ./scripts/perf.sh <stage> [M N K] [reps] [seed]
#   ./scripts/perf.sh optimized 2048 2048 2048 20
#   CPU=3            ./scripts/perf.sh simd
#   NOPREFETCH=1     ./scripts/perf.sh simd 1024 1024 1024 20   # disable HW prefetch (needs root+msr)
#   EVENTS=ev1,ev2   ./scripts/perf.sh simd                     # override the probed event list
#
# The event list is PROBED against this CPU first, so it works on both Intel and AMD:
# events the kernel PMU does not support are dropped automatically.
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_build_prof.sh
build_prof

CPU="${CPU:-1}"
ARGS=("$@"); [ "${#ARGS[@]}" -ge 1 ] || { echo "usage: $0 <stage> [M N K] [reps] [seed]"; exit 2; }
STAGE="${ARGS[0]}"
REPS=10; [ "${#ARGS[@]}" -ge 5 ] && REPS="${ARGS[4]}"

VENDOR="$(awk -F': ' '/vendor_id/{print $2; exit}' /proc/cpuinfo)"
FAMILY="$(awk -F': ' '/cpu family/{print $2; exit}' /proc/cpuinfo)"
MODELNAME="$(awk -F': ' '/model name/{print $2; exit}' /proc/cpuinfo)"

# ---------------------------------------------------------------- prefetcher MSR
have_rdmsr=0; command -v rdmsr >/dev/null 2>&1 && have_rdmsr=1
PF_MSR=""; declare -a PF_BITS
case "$VENDOR" in
  GenuineIntel) PF_MSR=0x1A4; PF_BITS=(
      "0:L2 hardware prefetcher"
      "1:L2 adjacent-cache-line prefetcher"
      "2:L1 DCU prefetcher"
      "3:L1 DCU IP prefetcher") ; PF_DISABLE_MASK=0xf ;;
  AuthenticAMD) PF_MSR=0xC0000108; PF_BITS=(
      "0:L1 stream prefetcher"
      "1:L1 stride prefetcher"
      "2:L1 region prefetcher"
      "3:L2 stream prefetcher"
      "5:L2 up/down prefetcher") ; PF_DISABLE_MASK=0x2f ;;
esac

pf_report() {
  echo "== hardware prefetchers ($VENDOR family $FAMILY, MSR ${PF_MSR:-n/a}) =="
  if [ -z "$PF_MSR" ]; then echo "  unknown CPU vendor -- no prefetcher MSR mapping"; return; fi
  if [ "$have_rdmsr" -eq 0 ]; then
    echo "  rdmsr not found. Install msr-tools and 'sudo modprobe msr' to read/toggle."
    return
  fi
  local raw
  if ! raw="$(sudo -n rdmsr -c -p "$CPU" "$PF_MSR" 2>/dev/null)"; then
    if ! raw="$(rdmsr -c -p "$CPU" "$PF_MSR" 2>/dev/null)"; then
      echo "  cannot read MSR $PF_MSR on cpu $CPU (need root: 'sudo modprobe msr')"; return
    fi
  fi
  local val=$(( raw ))
  printf "  raw MSR value: 0x%x  (bit set = DISABLED)\n" "$val"
  local e
  for e in "${PF_BITS[@]}"; do
    local b="${e%%:*}" name="${e#*:}"
    if (( (val >> b) & 1 )); then printf "  bit %s  %-38s DISABLED\n" "$b" "$name"
    else                         printf "  bit %s  %-38s enabled\n"  "$b" "$name"; fi
  done
}

RESTORE=""
restore_pf() { [ -n "$RESTORE" ] || return 0; echo "restoring prefetcher MSR..."; eval "$RESTORE" || true; }
trap restore_pf EXIT

pf_disable() {
  [ -n "$PF_MSR" ] || { echo "NOPREFETCH: no MSR mapping for $VENDOR, skipping"; return; }
  command -v wrmsr >/dev/null 2>&1 || { echo "NOPREFETCH: wrmsr not found, skipping"; return; }
  local w=(wrmsr); [ "$(id -u)" -ne 0 ] && w=(sudo -n wrmsr)
  # save current value for every cpu, then disable on all (prefetch MSRs are core-scoped)
  local cpulist orig cmds=""
  cpulist="$(seq 0 "$(( $(nproc) - 1 ))")"
  for c in $cpulist; do
    orig="$(rdmsr -c -p "$c" "$PF_MSR" 2>/dev/null)" || continue
    cmds+="${w[*]} -p $c $PF_MSR $orig; "
    "${w[@]}" -p "$c" "$PF_MSR" "$PF_DISABLE_MASK" 2>/dev/null || {
      echo "NOPREFETCH: wrmsr failed (need root + 'modprobe msr'), skipping"; RESTORE=""; return; }
  done
  RESTORE="$cmds"
  echo "NOPREFETCH: wrote $PF_DISABLE_MASK to $PF_MSR on all cpus"
}

# ---------------------------------------------------------------- event probe
# Kept tight so the common case fits in hardware counters without multiplexing.
# One access/miss pair per level; probe keeps the first that this PMU supports.
# Add more with EVENTS=... (accepts multiplexing; check the "[NN% counted]" tags).
CANDIDATES="${CANDIDATES:-instructions cycles
  L1-dcache-loads L1-dcache-load-misses
  l2_rqsts.all_demand_references l2_rqsts.all_demand_miss
  l2_cache_req_stat.ic_dc_hit_in_l2 l2_cache_req_stat.ic_dc_miss_in_l2
  longest_lat_cache.reference longest_lat_cache.miss
  LLC-loads LLC-load-misses
  cache-references cache-misses}"

probe() {  # keep only events perf can actually open on this CPU
  local ev keep=""
  for ev in $1; do
    if perf stat -x, -e "$ev" -- taskset -c "$CPU" true >/dev/null 2>&1; then
      keep+="${keep:+,}$ev"
    fi
  done
  echo "$keep"
}

# ---------------------------------------------------------------- run
echo "cpu: $MODELNAME  (pinned to core $CPU)"
pf_report
[ "${NOPREFETCH:-0}" = 1 ] && { echo; pf_disable; echo; pf_report; }

EV="${EVENTS:-$(probe "$CANDIDATES" || true)}"
echo
echo "== events used =="
echo "  $EV"
echo
echo "== running: bin/prof ${ARGS[*]}  (reps=$REPS) =="

TMP="$(mktemp)"; trap 'rm -f "$TMP"; restore_pf' EXIT
perf stat -x, -o "$TMP" -e "$EV" -- taskset -c "$CPU" ./bin/prof "${ARGS[@]}" >/dev/null

awk -F, -v reps="$REPS" '
  # perf -x, line: value,unit,event,run_ns,run_pct,...   value may be "<not counted>"
  $1 ~ /^[0-9]/ && $3 != "" { v[$3]=$1+0; if ($5 != "") pct[$3]=$5+0 }
  function has(a,b) { return (a in v) && (b in v) }
  function line(lvl, acc, mis,   a,m) {
    a=v[acc]; m=v[mis]
    printf "  %-4s acc=%-14.0f miss=%-14.0f miss%%=%6.2f  MPKI=%7.2f\n",
           lvl, a, m, (a? 100*m/a : 0), (v["instructions"]? 1000*m/v["instructions"] : 0)
  }
  END {
    ins=v["instructions"]; cyc=v["cycles"]
    printf "\n-- totals over %d reps --\n", reps
    printf "  instructions   %16.0f   (%.3e / rep)\n", ins, ins/reps
    printf "  cycles         %16.0f   (%.3e / rep)\n", cyc, cyc/reps
    if (cyc) printf "  IPC            %16.3f\n", ins/cyc

    printf "\n-- cache hierarchy --\n"
    if (has("L1-dcache-loads","L1-dcache-load-misses"))
      line("L1", "L1-dcache-loads", "L1-dcache-load-misses")

    if (has("l2_rqsts.all_demand_references","l2_rqsts.all_demand_miss"))
      line("L2", "l2_rqsts.all_demand_references", "l2_rqsts.all_demand_miss")
    else if (has("l2_rqsts.references","l2_rqsts.miss"))
      line("L2", "l2_rqsts.references", "l2_rqsts.miss")
    else if (has("l2_cache_req_stat.ic_dc_hit_in_l2","l2_cache_req_stat.ic_dc_miss_in_l2")) {
      hit=v["l2_cache_req_stat.ic_dc_hit_in_l2"]; mis=v["l2_cache_req_stat.ic_dc_miss_in_l2"]
      printf "  %-4s acc=%-14.0f miss=%-14.0f miss%%=%6.2f  MPKI=%7.2f  (acc = L2 hit+miss)\n",
             "L2", hit+mis, mis, ((hit+mis)? 100*mis/(hit+mis):0), (ins? 1000*mis/ins:0)
    }

    if (has("longest_lat_cache.reference","longest_lat_cache.miss"))
      line("L3", "longest_lat_cache.reference", "longest_lat_cache.miss")
    else if (has("LLC-loads","LLC-load-misses"))
      line("L3", "LLC-loads", "LLC-load-misses")
    else if (has("cache-references","cache-misses"))
      line("L3", "cache-references", "cache-misses")

    printf "\n-- all counters (total / per-rep) --\n"
    for (e in v)
      printf "  %-38s %18.0f  %14.3e%s\n", e, v[e], v[e]/reps,
             ((e in pct) && pct[e] < 99 ? sprintf("   [%.0f%% counted]", pct[e]) : "")
  }
' "$TMP"
