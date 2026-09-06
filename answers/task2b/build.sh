#!/usr/bin/env bash
# Build the four SIMD-width bench binaries. Ungraded: per-width -m flags, unlike the
# pinned AVX2-only flags of the graded kernel. -fno-tree-vectorize everywhere so the
# scalar build stays scalar and the vector builds show only hand-written intrinsics.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T2="$(cd "$HERE/../../task2" && pwd)"
BIN="$HERE/bin"; mkdir -p "$BIN"

COMMON="-std=c++17 -O2 -fno-tree-vectorize -I$T2/include"
NAIVE="$T2/src/matmul_naive.cpp"
SRC="$HERE/wk.cpp $HERE/bench.cpp $NAIVE"

build() {  # <name> <bits> <extra flags>
    # shellcheck disable=SC2086
    g++ $COMMON -DWK_BITS=$2 $3 $HERE/wk.cpp $HERE/bench.cpp "$NAIVE" -o "$BIN/wk_$1"
    echo "built $BIN/wk_$1"
}

build scalar 0   ""
build sse    128 "-msse4.2 -mfma"
build avx2   256 "-mavx2 -mfma"
build avx512 512 "-mavx512f -mavx512vl -mfma"
