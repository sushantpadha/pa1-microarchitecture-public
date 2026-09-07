// matmul_prefetch.cpp  STAGE 2: CACHE BLOCKING + SOFTWARE PREFETCHING

#include <immintrin.h>

#include "matmul.h"

#define HSUM256_PS(v) ({                       \
    __m128 lo = _mm256_castps256_ps128(v);     \
    __m128 hi = _mm256_extractf128_ps(v, 1);   \
    __m128 sum = _mm_add_ps(lo, hi);           \
    sum = _mm_hadd_ps(sum, sum);               \
    sum = _mm_hadd_ps(sum, sum);               \
    _mm_cvtss_f32(sum);                        \
})

#ifndef MP_NB
#define MP_NB 128
#endif
#ifndef MP_KB
#define MP_KB 1024
#endif
#ifndef MP_MB
#define MP_MB 512
#endif
#ifndef MP_PF
#define MP_PF 48         // prefetch distance in floats ahead of the p cursor; 0 disables SW prefetch
#endif
#ifndef MP_PF_HINT
#define MP_PF_HINT 3     // cache fill level: 0=NTA 1=T2 2=T1 3=T0
#endif
#if   MP_PF_HINT == 0
#define MP_HINT _MM_HINT_NTA
#elif MP_PF_HINT == 1
#define MP_HINT _MM_HINT_T2
#elif MP_PF_HINT == 2
#define MP_HINT _MM_HINT_T1
#else
#define MP_HINT _MM_HINT_T0
#endif

void matmul_prefetch(const float* A, const float* B, float* C,
                     int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int NB = MP_NB, KB = MP_KB, MB = MP_MB, PF = MP_PF;
    (void)PF;

    for (int pp = 0; pp < K; pp += KB) {
        const int p_end = (pp + KB < K) ? (pp + KB) : K;
        const int pv = pp + ((p_end - pp) & ~15);
        const bool first = (pp == 0);

        for (int ii = 0; ii < M; ii += MB) {
            const int i_end = (ii + MB < M) ? (ii + MB) : M;

            for (int jj = 0; jj < N; jj += NB) {
                const int j_end = (jj + NB < N) ? (jj + NB) : N;

                for (int i = ii; i < i_end; ++i) {
                    const float* a = A + static_cast<long>(i) * lda;
                    for (int j = jj; j < j_end; ++j) {
                        const float* b = B + static_cast<long>(j) * ldb;
                        float acc = 0.0f;
                        int p = pp;
                        for (; p < pv; p += 16) {
#if MP_PF > 0
                            _mm_prefetch(b + p + PF, MP_HINT);
#endif
                            for (int q = 0; q < 16; ++q)
                                acc += a[p + q] * b[p + q];
                        }
                        for (; p < p_end; ++p)
                            acc += a[p] * b[p];

                        float* c = C + static_cast<long>(i) * ldc + j;
                        if (first) *c = acc;
                        else       *c += acc;
                    }
                }
            }
        }
    }
}
