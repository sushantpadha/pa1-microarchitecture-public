// prof.cpp  minimal single-stage profiling driver (NOT part of the submission).
//
// main.cpp always runs naive alongside the chosen stage, which pollutes perf counters.
// This driver runs exactly ONE stage, REPS times, on one workload  nothing else in the
// timed/counted region. Correctness is checked once up front (outside the loop) so a
// broken kernel still gets caught.
//
// Built by scripts/prof.sh with the SAME pinned flags as the Makefile. Links the real
// src/conv_*.cpp, so it profiles your actual code.
//
//   ./scripts/prof.sh <stage> [H W K] [reps] [seed]

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "convolution.h"
#include "utils.h"

int main(int argc, char** argv) {
    const char* stage = (argc > 1) ? argv[1] : "naive";
    int H    = (argc > 2) ? std::atoi(argv[2]) : 2048;
    int W    = (argc > 3) ? std::atoi(argv[3]) : 2048;
    int K    = (argc > 4) ? std::atoi(argv[4]) : 3;
    int reps = (argc > 5) ? std::atoi(argv[5]) : 20;
    unsigned seed = (argc > 6) ? static_cast<unsigned>(std::strtoul(argv[6], nullptr, 10))
                               : 1234u;

    struct { const char* key; ConvFn fn; } stages[] = {
        {"naive", conv_naive},       {"reorder", conv_reorder},
        {"unroll", conv_unroll},     {"tile", conv_tile},
        {"simd", conv_simd},         {"optimized", conv_optimized},
    };
    ConvFn fn = nullptr;
    for (auto& s : stages)
        if (std::strcmp(s.key, stage) == 0) fn = s.fn;
    if (!fn) { std::fprintf(stderr, "unknown stage '%s'\n", stage); return 1; }

    float* img = pa1::alloc_floats(static_cast<std::size_t>(H) * W);
    float* ker = pa1::alloc_floats(static_cast<std::size_t>(K) * K);
    float* out = pa1::alloc_floats(static_cast<std::size_t>(H) * W);
    pa1::fill_random(img, static_cast<std::size_t>(H) * W, seed);
    pa1::fill_random(ker, static_cast<std::size_t>(K) * K, seed + 1u);
    float* in = pa1::make_padded(img, H, W, K);

    // CHECK=1: correctness gate only. Runs naive as a reference, so this process
    // is NOT the one you profile. Without CHECK there is no naive call at all,
    // so `perf stat` over the process (divided by reps) is this stage alone.
    if (std::getenv("CHECK")) {
        float* ref = pa1::alloc_floats(static_cast<std::size_t>(H) * W);
        conv_naive(in, ref, ker, H, W, K);
        fn(in, out, ker, H, W, K);
        float err = pa1::max_abs_diff(out, ref, H, W);
        std::fprintf(stderr, "stage=%s H=%d W=%d K=%d  max_abs_err=%.3e %s\n",
                     stage, H, W, K, err, err <= 1e-3f ? "(OK)" : "(WRONG)");
        pa1::free_floats(ref);
        return err <= 1e-3f ? 0 : 1;
    }

    // ---- counted region: ONLY this stage ----
    for (int r = 0; r < reps; ++r) fn(in, out, ker, H, W, K);

    volatile float sink = out[(H / 2) * W + W / 2];  // keep `out` live
    (void)sink;

    pa1::free_floats(in);  pa1::free_floats(img);
    pa1::free_floats(ker); pa1::free_floats(out);
    return 0;
}
