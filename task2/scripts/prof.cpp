// prof.cpp  minimal single-stage matmul profiling driver (NOT part of the submission).
//
// main.cpp always runs matmul_naive alongside the chosen stage, which pollutes perf
// counters. This driver runs exactly ONE stage, REPS times, on one workload -- nothing
// else in the timed/counted region. Correctness is checked once up front (CHECK=1, in a
// separate process) so a broken kernel still gets caught.
//
// Built by scripts/_build_prof.sh with the SAME pinned flags as the Makefile. Links the
// real src/matmul_*.cpp, so it profiles your actual code.
//
//   ./scripts/prof.sh <stage> [M N K] [reps] [seed]

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "matmul.h"
#include "utils.h"

int main(int argc, char** argv) {
    const char* stage = (argc > 1) ? argv[1] : "naive";
    int M    = (argc > 2) ? std::atoi(argv[2]) : 1024;
    int N    = (argc > 3) ? std::atoi(argv[3]) : 1024;
    int K    = (argc > 4) ? std::atoi(argv[4]) : 1024;
    int reps = (argc > 5) ? std::atoi(argv[5]) : 10;
    unsigned seed = (argc > 6) ? static_cast<unsigned>(std::strtoul(argv[6], nullptr, 10))
                               : 1234u;

    struct { const char* key; MatMulFn fn; } stages[] = {
        {"naive", matmul_naive},       {"simd", matmul_simd},
        {"prefetch", matmul_prefetch}, {"optimized", matmul_optimized},
    };
    MatMulFn fn = nullptr;
    for (auto& s : stages)
        if (std::strcmp(s.key, stage) == 0) fn = s.fn;
    if (!fn) { std::fprintf(stderr, "unknown stage '%s'\n", stage); return 1; }

    const long szA = static_cast<long>(M) * K;
    const long szB = static_cast<long>(N) * K;
    const long szC = static_cast<long>(M) * N;

    float* A = pa1::alloc_floats(szA);
    float* B = pa1::alloc_floats(szB);
    float* C = pa1::alloc_floats(szC);
    pa1::fill_random(A, szA, seed);
    pa1::fill_random(B, szB, seed + 1u);

    const int lda = K, ldb = K, ldc = N;

    // CHECK=1: correctness gate only. Runs naive as a reference, so this process
    // is NOT the one you profile. Without CHECK there is no naive call at all,
    // so `perf stat` over the process (divided by reps) is this stage alone.
    if (std::getenv("CHECK")) {
        float* ref = pa1::alloc_floats(szC);
        matmul_naive(A, B, ref, M, N, K, lda, ldb, ldc);
        fn(A, B, C, M, N, K, lda, ldb, ldc);
        const float mag = pa1::max_abs(ref, szC);
        const float err = pa1::max_abs_diff(C, ref, szC);
        const float tol = 1e-4f * (mag + 1e-30f);
        std::fprintf(stderr, "stage=%s M=%d N=%d K=%d  max_abs_err=%.3e tol=%.3e %s\n",
                     stage, M, N, K, err, tol, err <= tol ? "(OK)" : "(WRONG)");
        pa1::free_floats(ref);
        return err <= tol ? 0 : 1;
    }

    // ---- counted region: ONLY this stage ----
    for (int r = 0; r < reps; ++r) fn(A, B, C, M, N, K, lda, ldb, ldc);

    volatile float sink = C[(M / 2) * static_cast<long>(ldc) + N / 2];  // keep C live
    (void)sink;

    pa1::free_floats(A);  pa1::free_floats(B);  pa1::free_floats(C);
    return 0;
}
