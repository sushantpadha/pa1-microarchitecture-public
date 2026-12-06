// matmul_simd.cpp  STAGE 1: SIMD micro-kernel

#include <immintrin.h>

#include "matmul.h"

// sum all 8 lanes of a 256-bit reg
#define HSUM256_PS(v) ({                       \
    __m128 lo = _mm256_castps256_ps128(v);     \
    __m128 hi = _mm256_extractf128_ps(v, 1);   \
    __m128 sum = _mm_add_ps(lo, hi);           \
    sum = _mm_hadd_ps(sum, sum);               \
    sum = _mm_hadd_ps(sum, sum);               \
    _mm_cvtss_f32(sum);                        \
})

// sum all 4 lanes of a 128-bit reg
#define HSUM128_PS(v) ({                       \
    __m128 sum = (v);                          \
    sum = _mm_hadd_ps(sum, sum);               \
    sum = _mm_hadd_ps(sum, sum);               \
    _mm_cvtss_f32(sum);                        \
})

void matmul_simd_128(const float* A, const float* B, float* C,
                     int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int MR = 4;
    constexpr int NR = 2;
    const int Kv = K & ~3;  // rounded to multiple of 4

    int i = 0;
    for (; i + MR <= M; i += MR) {
        const float* a0 = A + static_cast<long>(i + 0) * lda;
        const float* a1 = A + static_cast<long>(i + 1) * lda;
        const float* a2 = A + static_cast<long>(i + 2) * lda;
        const float* a3 = A + static_cast<long>(i + 3) * lda;

        int j = 0;
        for (; j + NR <= N; j += NR) {
            const float* b0 = B + static_cast<long>(j + 0) * ldb;
            const float* b1 = B + static_cast<long>(j + 1) * ldb;
            float* cr = C + static_cast<long>(i) * ldc + j;

            __m128 c00 = _mm_setzero_ps(), c01 = _mm_setzero_ps();
            __m128 c10 = _mm_setzero_ps(), c11 = _mm_setzero_ps();
            __m128 c20 = _mm_setzero_ps(), c21 = _mm_setzero_ps();
            __m128 c30 = _mm_setzero_ps(), c31 = _mm_setzero_ps();

            for (int p = 0; p < Kv; p += 4) {
                __m128 bv0 = _mm_loadu_ps(b0 + p);
                __m128 bv1 = _mm_loadu_ps(b1 + p);
                __m128 av;
                av = _mm_loadu_ps(a0 + p);
                c00 = _mm_fmadd_ps(av, bv0, c00);
                c01 = _mm_fmadd_ps(av, bv1, c01);
                av = _mm_loadu_ps(a1 + p);
                c10 = _mm_fmadd_ps(av, bv0, c10);
                c11 = _mm_fmadd_ps(av, bv1, c11);
                av = _mm_loadu_ps(a2 + p);
                c20 = _mm_fmadd_ps(av, bv0, c20);
                c21 = _mm_fmadd_ps(av, bv1, c21);
                av = _mm_loadu_ps(a3 + p);
                c30 = _mm_fmadd_ps(av, bv0, c30);
                c31 = _mm_fmadd_ps(av, bv1, c31);
            }

            float s00 = HSUM128_PS(c00), s01 = HSUM128_PS(c01);
            float s10 = HSUM128_PS(c10), s11 = HSUM128_PS(c11);
            float s20 = HSUM128_PS(c20), s21 = HSUM128_PS(c21);
            float s30 = HSUM128_PS(c30), s31 = HSUM128_PS(c31);

            for (int p = Kv; p < K; ++p) {
                float x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                float y0 = b0[p], y1 = b1[p];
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

        for (; j < N; ++j) {  // N % NR tail: MR rows x 1 col
            const float* b0 = B + static_cast<long>(j) * ldb;
            __m128 c0 = _mm_setzero_ps(), c1 = _mm_setzero_ps();
            __m128 c2 = _mm_setzero_ps(), c3 = _mm_setzero_ps();
            for (int p = 0; p < Kv; p += 4) {
                __m128 bv = _mm_loadu_ps(b0 + p);
                c0 = _mm_fmadd_ps(_mm_loadu_ps(a0 + p), bv, c0);
                c1 = _mm_fmadd_ps(_mm_loadu_ps(a1 + p), bv, c1);
                c2 = _mm_fmadd_ps(_mm_loadu_ps(a2 + p), bv, c2);
                c3 = _mm_fmadd_ps(_mm_loadu_ps(a3 + p), bv, c3);
            }
            float s0 = HSUM128_PS(c0), s1 = HSUM128_PS(c1);
            float s2 = HSUM128_PS(c2), s3 = HSUM128_PS(c3);
            for (int p = Kv; p < K; ++p) {
                float y = b0[p];
                s0 += a0[p] * y; s1 += a1[p] * y;
                s2 += a2[p] * y; s3 += a3[p] * y;
            }
            float* cr = C + static_cast<long>(i) * ldc + j;
            cr[0] = s0; cr[ldc] = s1; cr[2 * ldc] = s2; cr[3 * ldc] = s3;
        }
    }

    for (; i < M; ++i) {  // M % MR tail: 1 row x 1 col, still vector over p
        const float* a0 = A + static_cast<long>(i) * lda;
        for (int j = 0; j < N; ++j) {
            const float* b0 = B + static_cast<long>(j) * ldb;
            __m128 acc = _mm_setzero_ps();
            int p = 0;
            for (; p <= K - 4; p += 4)
                acc = _mm_fmadd_ps(_mm_loadu_ps(a0 + p),
                                   _mm_loadu_ps(b0 + p), acc);
            float s = HSUM128_PS(acc);
            for (; p < K; ++p) s += a0[p] * b0[p];
            C[static_cast<long>(i) * ldc + j] = s;
        }
    }
}

void matmul_simd_avx2(const float* A, const float* B, float* C,
                      int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int MR = 4;
    constexpr int NR = 2;
    const int Kv = K & ~7;  // rounded to multiple of 8

    int i = 0;
    for (; i + MR <= M; i += MR) {
        const float* a0 = A + static_cast<long>(i + 0) * lda;
        const float* a1 = A + static_cast<long>(i + 1) * lda;
        const float* a2 = A + static_cast<long>(i + 2) * lda;
        const float* a3 = A + static_cast<long>(i + 3) * lda;

        int j = 0;
        for (; j + NR <= N; j += NR) {
            const float* b0 = B + static_cast<long>(j + 0) * ldb;
            const float* b1 = B + static_cast<long>(j + 1) * ldb;
            float* cr = C + static_cast<long>(i) * ldc + j;

            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

            for (int p = 0; p < Kv; p += 8) {
                __m256 bv0 = _mm256_loadu_ps(b0 + p);
                __m256 bv1 = _mm256_loadu_ps(b1 + p);
                __m256 av;
                av = _mm256_loadu_ps(a0 + p);
                c00 = _mm256_fmadd_ps(av, bv0, c00);
                c01 = _mm256_fmadd_ps(av, bv1, c01);
                av = _mm256_loadu_ps(a1 + p);
                c10 = _mm256_fmadd_ps(av, bv0, c10);
                c11 = _mm256_fmadd_ps(av, bv1, c11);
                av = _mm256_loadu_ps(a2 + p);
                c20 = _mm256_fmadd_ps(av, bv0, c20);
                c21 = _mm256_fmadd_ps(av, bv1, c21);
                av = _mm256_loadu_ps(a3 + p);
                c30 = _mm256_fmadd_ps(av, bv0, c30);
                c31 = _mm256_fmadd_ps(av, bv1, c31);
            }

            float s00 = HSUM256_PS(c00), s01 = HSUM256_PS(c01);
            float s10 = HSUM256_PS(c10), s11 = HSUM256_PS(c11);
            float s20 = HSUM256_PS(c20), s21 = HSUM256_PS(c21);
            float s30 = HSUM256_PS(c30), s31 = HSUM256_PS(c31);

            for (int p = Kv; p < K; ++p) {
                float x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                float y0 = b0[p], y1 = b1[p];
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

        for (; j < N; ++j) {  // N % NR tail: MR rows x 1 col
            const float* b0 = B + static_cast<long>(j) * ldb;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            for (int p = 0; p < Kv; p += 8) {
                __m256 bv = _mm256_loadu_ps(b0 + p);
                c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + p), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + p), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + p), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + p), bv, c3);
            }
            float s0 = HSUM256_PS(c0), s1 = HSUM256_PS(c1);
            float s2 = HSUM256_PS(c2), s3 = HSUM256_PS(c3);
            for (int p = Kv; p < K; ++p) {
                float y = b0[p];
                s0 += a0[p] * y; s1 += a1[p] * y;
                s2 += a2[p] * y; s3 += a3[p] * y;
            }
            float* cr = C + static_cast<long>(i) * ldc + j;
            cr[0] = s0; cr[ldc] = s1; cr[2 * ldc] = s2; cr[3 * ldc] = s3;
        }
    }

    for (; i < M; ++i) {  // M % MR tail: 1 row x 1 col, still vector over p
        const float* a0 = A + static_cast<long>(i) * lda;
        for (int j = 0; j < N; ++j) {
            const float* b0 = B + static_cast<long>(j) * ldb;
            __m256 acc = _mm256_setzero_ps();
            int p = 0;
            for (; p <= K - 8; p += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + p),
                                      _mm256_loadu_ps(b0 + p), acc);
            float s = HSUM256_PS(acc);
            for (; p < K; ++p) s += a0[p] * b0[p];
            C[static_cast<long>(i) * ldc + j] = s;
        }
    }
}

__attribute__((target("avx512f,avx512dq")))
void matmul_simd_avx512(const float* A, const float* B, float* C,
                        int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int MR = 4;
    constexpr int NR = 2;
    const int Kv = K & ~15;  // rounded to multiple of 16

    int i = 0;
    for (; i + MR <= M; i += MR) {
        const float* a0 = A + static_cast<long>(i + 0) * lda;
        const float* a1 = A + static_cast<long>(i + 1) * lda;
        const float* a2 = A + static_cast<long>(i + 2) * lda;
        const float* a3 = A + static_cast<long>(i + 3) * lda;

        int j = 0;
        for (; j + NR <= N; j += NR) {
            const float* b0 = B + static_cast<long>(j + 0) * ldb;
            const float* b1 = B + static_cast<long>(j + 1) * ldb;
            float* cr = C + static_cast<long>(i) * ldc + j;

            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();

            for (int p = 0; p < Kv; p += 16) {
                __m512 bv0 = _mm512_loadu_ps(b0 + p);
                __m512 bv1 = _mm512_loadu_ps(b1 + p);
                __m512 av;
                av = _mm512_loadu_ps(a0 + p);
                c00 = _mm512_fmadd_ps(av, bv0, c00);
                c01 = _mm512_fmadd_ps(av, bv1, c01);
                av = _mm512_loadu_ps(a1 + p);
                c10 = _mm512_fmadd_ps(av, bv0, c10);
                c11 = _mm512_fmadd_ps(av, bv1, c11);
                av = _mm512_loadu_ps(a2 + p);
                c20 = _mm512_fmadd_ps(av, bv0, c20);
                c21 = _mm512_fmadd_ps(av, bv1, c21);
                av = _mm512_loadu_ps(a3 + p);
                c30 = _mm512_fmadd_ps(av, bv0, c30);
                c31 = _mm512_fmadd_ps(av, bv1, c31);
            }

            float s00 = _mm512_reduce_add_ps(c00), s01 = _mm512_reduce_add_ps(c01);
            float s10 = _mm512_reduce_add_ps(c10), s11 = _mm512_reduce_add_ps(c11);
            float s20 = _mm512_reduce_add_ps(c20), s21 = _mm512_reduce_add_ps(c21);
            float s30 = _mm512_reduce_add_ps(c30), s31 = _mm512_reduce_add_ps(c31);

            for (int p = Kv; p < K; ++p) {
                float x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                float y0 = b0[p], y1 = b1[p];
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

        for (; j < N; ++j) {  // N % NR tail: MR rows x 1 col
            const float* b0 = B + static_cast<long>(j) * ldb;
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
            __m512 c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
            for (int p = 0; p < Kv; p += 16) {
                __m512 bv = _mm512_loadu_ps(b0 + p);
                c0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + p), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + p), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + p), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + p), bv, c3);
            }
            float s0 = _mm512_reduce_add_ps(c0), s1 = _mm512_reduce_add_ps(c1);
            float s2 = _mm512_reduce_add_ps(c2), s3 = _mm512_reduce_add_ps(c3);
            for (int p = Kv; p < K; ++p) {
                float y = b0[p];
                s0 += a0[p] * y; s1 += a1[p] * y;
                s2 += a2[p] * y; s3 += a3[p] * y;
            }
            float* cr = C + static_cast<long>(i) * ldc + j;
            cr[0] = s0; cr[ldc] = s1; cr[2 * ldc] = s2; cr[3 * ldc] = s3;
        }
    }

    for (; i < M; ++i) {  // M % MR tail: 1 row x 1 col, still vector over p
        const float* a0 = A + static_cast<long>(i) * lda;
        for (int j = 0; j < N; ++j) {
            const float* b0 = B + static_cast<long>(j) * ldb;
            __m512 acc = _mm512_setzero_ps();
            int p = 0;
            for (; p <= K - 16; p += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + p),
                                      _mm512_loadu_ps(b0 + p), acc);
            float s = _mm512_reduce_add_ps(acc);
            for (; p < K; ++p) s += a0[p] * b0[p];
            C[static_cast<long>(i) * ldc + j] = s;
        }
    }
}

// 0 = auto (AVX-512 if present else AVX2)
// 1 = 128-bit SSE, 2 = 256-bit AVX2, 5 = 512-bit AVX-512
#ifndef MM_SIMD_W
#define MM_SIMD_W 0
#endif

void matmul_simd(const float* A, const float* B, float* C,
                 int M, int N, int K, int lda, int ldb, int ldc) {
#if MM_SIMD_W == 1
    matmul_simd_128(A, B, C, M, N, K, lda, ldb, ldc);
#elif MM_SIMD_W == 2
    matmul_simd_avx2(A, B, C, M, N, K, lda, ldb, ldc);
#elif MM_SIMD_W == 5
    matmul_simd_avx512(A, B, C, M, N, K, lda, ldb, ldc);
#else
    if (__builtin_cpu_supports("avx512f")) {
        matmul_simd_avx512(A, B, C, M, N, K, lda, ldb, ldc);
    } else {
        matmul_simd_avx2(A, B, C, M, N, K, lda, ldb, ldc);
    }
#endif
}
