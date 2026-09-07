// matmul_prefetch_raw.cpp  STAGE 2 variant: CACHE BLOCKING + SOFTWARE PREFETCH, NO SIMD
#include <xmmintrin.h>
#include "matmul.h"

void matmul_prefetch_raw_old(const float* A, const float* B, float* C,
                         int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int PF_DIST = 16;
    constexpr int NB = 32;

    // TODO: prefetch hints (same ideas as matmul_prefetch.cpp)

    constexpr int MR = 4;
    constexpr int NR = 2;

    for (int jj = 0; jj < N; jj += NB) {
        const int j_end = (jj + NB < N) ? (jj + NB) : N;

        int i = 0;
        for (; i + MR <= M; i += MR) {
            const float* a0 = A + static_cast<long>(i + 0) * lda;
            const float* a1 = A + static_cast<long>(i + 1) * lda;
            const float* a2 = A + static_cast<long>(i + 2) * lda;
            const float* a3 = A + static_cast<long>(i + 3) * lda;

            // for(int p = 0; p < 1; p += 16){
            //     _mm_prefetch(a0 + p + 4 * lda, _MM_HINT_T0);
            //     _mm_prefetch(a1 + p + 4 * lda, _MM_HINT_T0);
            //     _mm_prefetch(a2 + p + 4 * lda, _MM_HINT_T0);
            //     _mm_prefetch(a3 + p + 4 * lda, _MM_HINT_T0);
            // }

            int j = jj;
            for (; j + NR <= j_end; j += NR) {  // MR rows x NR cols
                const float* b0 = B + static_cast<long>(j + 0) * ldb;
                const float* b1 = B + static_cast<long>(j + 1) * ldb;
                float* cr = C + static_cast<long>(i) * ldc + j;

                float s00 = 0, s01 = 0, s10 = 0, s11 = 0;
                float s20 = 0, s21 = 0, s30 = 0, s31 = 0;

                for (int p = 0; p < K; ++p) {
                    _mm_prefetch(b0 + p + PF_DIST, _MM_HINT_T0);
                    _mm_prefetch(b1 + p + PF_DIST, _MM_HINT_T0);

                    const float y0 = b0[p], y1 = b1[p];
                    const float x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                    s00 += x0 * y0; s01 += x0 * y1;
                    s10 += x1 * y0; s11 += x1 * y1;
                    s20 += x2 * y0; s21 += x2 * y1;
                    s30 += x3 * y0; s31 += x3 * y1;
                }

                cr[0] = s00;            cr[1] = s01;
                cr[ldc + 0] = s10;      cr[ldc + 1] = s11;
                cr[2 * ldc + 0] = s20;  cr[2 * ldc + 1] = s21;
                cr[3 * ldc + 0] = s30;  cr[3 * ldc + 1] = s31;
            }

            for (; j < j_end; ++j) {  // N % NR tail: MR rows x 1 col
                const float* b0 = B + static_cast<long>(j) * ldb;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int p = 0; p < K; ++p) {
                    const float y = b0[p];
                    s0 += a0[p] * y; s1 += a1[p] * y;
                    s2 += a2[p] * y; s3 += a3[p] * y;
                }
                float* cr = C + static_cast<long>(i) * ldc + j;
                cr[0] = s0; cr[ldc] = s1; cr[2 * ldc] = s2; cr[3 * ldc] = s3;
            }
        }

        for (; i < M; ++i) {  // M % MR tail: 1 row x 1 col
            const float* a0 = A + static_cast<long>(i) * lda;
            for (int j = jj; j < j_end; ++j) {
                const float* b0 = B + static_cast<long>(j) * ldb;
                float s = 0;
                for (int p = 0; p < K; ++p) s += a0[p] * b0[p];
                C[static_cast<long>(i) * ldc + j] = s;
            }
        }
    }
}
