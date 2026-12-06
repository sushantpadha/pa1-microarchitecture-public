# sourced by prof.sh / perf.sh / mpki.sh  builds bin/prof with the pinned Makefile flags.
build_prof() {
    local CXXFLAGS="-std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma -mavx512f -Iinclude -Wall"
    local SRC="src/conv_naive.cpp src/conv_reorder.cpp src/conv_unroll.cpp \
               src/conv_tile.cpp src/conv_simd.cpp src/conv_optimized.cpp scripts/prof.cpp"
    mkdir -p bin
    # shellcheck disable=SC2086
    g++ $CXXFLAGS $SRC -o bin/prof
}
