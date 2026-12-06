// bench.cpp  --  standalone driver for the Task 2B SIMD-width study.
//   ./wk_<width> M N K <mode> [arg] [seed]
//
// modes:
//   check       fill, naive ref, one kernel call, assert correct, print "ok"
//   time [reps] naive ref once (untimed) for the check, then median of `reps`
//               timed kernel calls; prints  bits,M,N,K,ms
//   perf <n>    NO naive ref; call the kernel exactly n times; prints bits,M,N,K,n.
//               Run under `perf stat -e instructions`; divide the count by n to get
//               per-call kernel instructions (the one-time fill is negligible).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "matmul.h"
#include "timer.h"
#include "utils.h"

void matmul_wk(const float* A, const float* B, float* C,
               int M, int N, int K, int lda, int ldb, int ldc);

#ifndef WK_BITS
#define WK_BITS 256
#endif

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s M N K check|time|perf [arg] [seed]\n", argv[0]);
        return 2;
    }
    const int M = std::atoi(argv[1]);
    const int N = std::atoi(argv[2]);
    const int K = std::atoi(argv[3]);
    const char* mode = argv[4];
    const int arg = (argc > 5) ? std::atoi(argv[5]) : 5;
    const unsigned seed = (argc > 6) ? std::strtoul(argv[6], nullptr, 10) : 1234u;

    const long szA = static_cast<long>(M) * K;
    const long szB = static_cast<long>(N) * K;
    const long szC = static_cast<long>(M) * N;

    float* A = pa1::alloc_floats(szA);
    float* B = pa1::alloc_floats(szB);
    float* C = pa1::alloc_floats(szC);

    pa1::fill_random(A, szA, seed);
    pa1::fill_random(B, szB, seed + 1u);

    const int lda = K, ldb = K, ldc = N;
    auto run = [&]() { matmul_wk(A, B, C, M, N, K, lda, ldb, ldc); };

    if (std::strcmp(mode, "perf") == 0) {
        for (int i = 0; i < arg; ++i) run();
        std::printf("%d,%d,%d,%d,%d\n", WK_BITS, M, N, K, arg);
        return 0;
    }

    float* ref = pa1::alloc_floats(szC);
    matmul_naive(A, B, ref, M, N, K, lda, ldb, ldc);
    const float tol = 1e-4f * (pa1::max_abs(ref, szC) + 1e-30f);
    run();
    const bool ok = pa1::max_abs_diff(C, ref, szC) <= tol;

    if (std::strcmp(mode, "check") == 0) {
        std::fprintf(stderr, "bits=%d %dx%dx%d: %s\n", WK_BITS, M, N, K,
                     ok ? "ok" : "FAIL");
        return ok ? 0 : 1;
    }
    if (!ok) {
        std::fprintf(stderr, "INCORRECT bits=%d %dx%dx%d\n", WK_BITS, M, N, K);
        return 1;
    }
    const double ms = pa1::time_median_ms(run, 2, arg);
    std::printf("%d,%d,%d,%d,%.4f\n", WK_BITS, M, N, K, ms);
    return 0;
}
