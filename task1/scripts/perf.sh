#!/usr/bin/env bash
# perf stat one stage in isolation (via bin/prof  no naive in the counted region),
# pinned to one core, then print a summary with the ratios that actually matter.
# Args pass straight through to bin/prof: <stage> [H W K] [reps] [seed]
#   ./scripts/perf.sh reorder 2048 2048 3
#   CPU=3 ./scripts/perf.sh tile 2048 2048 3 40
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_build_prof.sh
build_prof

EV=task-clock,instructions,cycles,L1-dcache-loads,L1-dcache-load-misses,cache-references,cache-misses
tmp="$(mktemp)"; trap 'rm -f "$tmp"' EXIT
perf stat -x, -o "$tmp" -e "$EV" -- taskset -c "${CPU:-1}" ./bin/prof "$@" >/dev/null

awk -F, '
    $3=="task-clock"              {ms=$1}
    $3=="instructions"            {ins=$1}
    $3=="cycles"                  {cyc=$1}
    $3=="L1-dcache-loads"         {ld=$1}
    $3=="L1-dcache-load-misses"   {lm=$1}
    $3=="cache-references"        {cr=$1}
    $3=="cache-misses"            {cm=$1}
    function g(x) { return x>=1e9 ? sprintf("%.2fG",x/1e9) : sprintf("%.1fM",x/1e6) }
    END {
        printf "  instructions   %8s\n", g(ins)
        printf "  cycles         %8s\n", g(cyc)
        printf "  IPC            %8.2f   (insns retired per cycle)\n", ins/cyc
        if (ms>0) printf "  avg freq       %8.2f GHz\n", cyc/ms/1e6
        printf "\n"
        printf "  L1D loads      %8s\n", g(ld)
        printf "  L1D misses     %8s   %6.2f%% of loads    MPKI %6.2f\n", g(lm), 100*lm/ld, 1000*lm/ins
        printf "  LLC refs       %8s\n", g(cr)
        printf "  LLC misses     %8s   %6.2f%% of refs     MPKI %6.2f\n", g(cm), (cr>0?100*cm/cr:0), 1000*cm/ins
    }' "$tmp"
