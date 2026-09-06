// conv_width_prof.cpp  --  isolated driver for the Task 1C SIMD-width study.
//   ./cwprof <naive|128|256|512> H W K [reps] [seed]
//
// Default: fill inputs, then run ONLY the chosen kernel `reps` times. Nothing
// else is in the loop, and there is no naive call at all -- so `perf stat` over
// this process, divided by `reps`, is the chosen kernel's instruction count with
// no leakage. Prints "width,H,W,K,median_ms" on stdout.
//
//   CHECK=1 ./cwprof ...   -- instead, run naive once as a reference, run the
//                             kernel once, print the max abs error, and exit.
//                             Used by the sweep for a one-time correctness gate.
//
// The three width variants already exist inside src/conv_simd.cpp
// (conv_simd_128 / _256 / _512); we just declare and call them.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "convolution.h"
#include "utils.h"

void conv_simd_128(const float*, float*, const float*, int, int, int);
void conv_simd_256(const float*, float*, const float*, int, int, int);
void conv_simd_512(const float*, float*, const float*, int, int, int);

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <naive|128|256|512> H W K [reps] [seed]\n", argv[0]);
        return 2;
    }
    const char* w = argv[1];
    const int H = std::atoi(argv[2]);
    const int W = std::atoi(argv[3]);
    const int K = std::atoi(argv[4]);
    const int reps = (argc > 5) ? std::atoi(argv[5]) : 20;
    const unsigned seed = (argc > 6) ? static_cast<unsigned>(std::strtoul(argv[6], nullptr, 10))
                                     : 1234u;
    const bool check = std::getenv("CHECK") != nullptr;

    ConvFn fn = nullptr;
    if (!std::strcmp(w, "naive")) fn = conv_naive;
    else if (!std::strcmp(w, "128")) fn = conv_simd_128;
    else if (!std::strcmp(w, "256")) fn = conv_simd_256;
    else if (!std::strcmp(w, "512")) fn = conv_simd_512;
    else { std::fprintf(stderr, "unknown width '%s'\n", w); return 2; }

    float* img = pa1::alloc_floats(static_cast<std::size_t>(H) * W);
    float* ker = pa1::alloc_floats(static_cast<std::size_t>(K) * K);
    float* out = pa1::alloc_floats(static_cast<std::size_t>(H) * W);
    pa1::fill_random(img, static_cast<std::size_t>(H) * W, seed);
    pa1::fill_random(ker, static_cast<std::size_t>(K) * K, seed + 1u);
    float* in = pa1::make_padded(img, H, W, K);

    if (check) {
        float* ref = pa1::alloc_floats(static_cast<std::size_t>(H) * W);
        conv_naive(in, ref, ker, H, W, K);
        fn(in, out, ker, H, W, K);
        float err = pa1::max_abs_diff(out, ref, H, W);
        std::fprintf(stderr, "width=%s H=%d W=%d K=%d  max_abs_err=%.3e %s\n",
                     w, H, W, K, err, err <= 1e-3f ? "(OK)" : "(WRONG)");
        pa1::free_floats(ref);
        return err <= 1e-3f ? 0 : 1;
    }

    // ---- counted region: only this kernel, reps times ----
    std::vector<double> t;
    t.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        auto a = std::chrono::steady_clock::now();
        fn(in, out, ker, H, W, K);
        auto b = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
        volatile float sink = out[(H / 2) * W + W / 2];
        (void)sink;
    }
    std::sort(t.begin(), t.end());
    std::printf("%s,%d,%d,%d,%.4f\n", w, H, W, K, t[t.size() / 2]);

    pa1::free_floats(in);  pa1::free_floats(img);
    pa1::free_floats(ker); pa1::free_floats(out);
    return 0;
}
