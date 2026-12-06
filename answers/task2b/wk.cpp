// wk.cpp  --  SIMD-width study kernel for Task 2B (UNGRADED, local measurement only).
//
// Same dot-product micro-kernel (MR=4 x NR=2 register tile) at four lane widths,
// selected by -DWK_BITS = 0 (scalar) | 128 (SSE) | 256 (AVX2) | 512 (AVX-512).
// Only the vector type / intrinsics change; blocking and tile shape are identical,
// so a speed or instruction-count difference is attributable to width alone.
//
// The graded kernel is src/matmul_simd.cpp (AVX2, pinned flags). This file is built
// separately by build.sh with per-width -m flags and is never submitted.

#include "matmul.h"

#ifndef WK_BITS
#define WK_BITS 256
#endif

#if WK_BITS == 0
typedef float wkv;
#define WKL 1
#define WK_ZERO() 0.0f
#define WK_LOAD(p) (*(p))
#define WK_FMA(a, b, c) ((a) * (b) + (c))
static inline float wk_hsum(float v) { return v; }

#elif WK_BITS == 128
#include <immintrin.h>
typedef __m128 wkv;
#define WKL 4
#define WK_ZERO() _mm_setzero_ps()
#define WK_LOAD(p) _mm_loadu_ps(p)
#define WK_FMA(a, b, c) _mm_fmadd_ps(a, b, c)
static inline float wk_hsum(__m128 v) {
    v = _mm_hadd_ps(v, v);
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(v);
}

#elif WK_BITS == 256
#include <immintrin.h>
typedef __m256 wkv;
#define WKL 8
#define WK_ZERO() _mm256_setzero_ps()
#define WK_LOAD(p) _mm256_loadu_ps(p)
#define WK_FMA(a, b, c) _mm256_fmadd_ps(a, b, c)
static inline float wk_hsum(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

#elif WK_BITS == 512
#include <immintrin.h>
typedef __m512 wkv;
#define WKL 16
#define WK_ZERO() _mm512_setzero_ps()
#define WK_LOAD(p) _mm512_loadu_ps(p)
#define WK_FMA(a, b, c) _mm512_fmadd_ps(a, b, c)
static inline float wk_hsum(__m512 v) { return _mm512_reduce_add_ps(v); }

#else
#error "WK_BITS must be 0, 128, 256, or 512"
#endif

// Named so the compiler keeps the 8 accumulators in registers at every width.
void matmul_wk(const float* A, const float* B, float* C,
               int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int MR = 4, NR = 2;
    const int Kv = K - (K % WKL);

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

            wkv c00 = WK_ZERO(), c01 = WK_ZERO();
            wkv c10 = WK_ZERO(), c11 = WK_ZERO();
            wkv c20 = WK_ZERO(), c21 = WK_ZERO();
            wkv c30 = WK_ZERO(), c31 = WK_ZERO();

            for (int p = 0; p < Kv; p += WKL) {
                wkv bv0 = WK_LOAD(b0 + p);
                wkv bv1 = WK_LOAD(b1 + p);
                wkv av;
                av = WK_LOAD(a0 + p);
                c00 = WK_FMA(av, bv0, c00);
                c01 = WK_FMA(av, bv1, c01);
                av = WK_LOAD(a1 + p);
                c10 = WK_FMA(av, bv0, c10);
                c11 = WK_FMA(av, bv1, c11);
                av = WK_LOAD(a2 + p);
                c20 = WK_FMA(av, bv0, c20);
                c21 = WK_FMA(av, bv1, c21);
                av = WK_LOAD(a3 + p);
                c30 = WK_FMA(av, bv0, c30);
                c31 = WK_FMA(av, bv1, c31);
            }

            float s00 = wk_hsum(c00), s01 = wk_hsum(c01);
            float s10 = wk_hsum(c10), s11 = wk_hsum(c11);
            float s20 = wk_hsum(c20), s21 = wk_hsum(c21);
            float s30 = wk_hsum(c30), s31 = wk_hsum(c31);

            for (int p = Kv; p < K; ++p) {
                float x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                float y0 = b0[p], y1 = b1[p];
                s00 += x0 * y0; s01 += x0 * y1;
                s10 += x1 * y0; s11 += x1 * y1;
                s20 += x2 * y0; s21 += x2 * y1;
                s30 += x3 * y0; s31 += x3 * y1;
            }

            float* cr = C + static_cast<long>(i) * ldc + j;
            cr[0] = s00;            cr[1] = s01;
            cr[ldc + 0] = s10;      cr[ldc + 1] = s11;
            cr[2 * ldc + 0] = s20;  cr[2 * ldc + 1] = s21;
            cr[3 * ldc + 0] = s30;  cr[3 * ldc + 1] = s31;
        }

        for (; j < N; ++j) {  // N % NR
            const float* b0 = B + static_cast<long>(j) * ldb;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int p = 0; p < K; ++p) {
                float y = b0[p];
                s0 += a0[p] * y; s1 += a1[p] * y;
                s2 += a2[p] * y; s3 += a3[p] * y;
            }
            float* cr = C + static_cast<long>(i) * ldc + j;
            cr[0] = s0; cr[ldc] = s1; cr[2 * ldc] = s2; cr[3 * ldc] = s3;
        }
    }

    for (; i < M; ++i) {  // M % MR
        const float* a0 = A + static_cast<long>(i) * lda;
        for (int j = 0; j < N; ++j) {
            const float* b0 = B + static_cast<long>(j) * ldb;
            float s = 0;
            for (int p = 0; p < K; ++p) s += a0[p] * b0[p];
            C[static_cast<long>(i) * ldc + j] = s;
        }
    }
}
