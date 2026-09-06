# sourced by prof.sh / perf.sh  --  builds bin/prof with the pinned Makefile flags.
build_prof() {
    local CXXFLAGS="-std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma -Iinclude -Wall"
    local SRC="src/matmul_naive.cpp src/matmul_simd.cpp src/matmul_prefetch.cpp \
               src/matmul_optimized.cpp scripts/prof.cpp"
    mkdir -p bin
    # shellcheck disable=SC2086
    g++ $CXXFLAGS $SRC -o bin/prof
}
