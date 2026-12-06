// matmul_optimized.cpp  STAGE 3: PUT IT ALL TOGETHER
//
// This is the graded function AND the kernel that gets injected into llama.cpp. Combine
// everything you have learned across the whole assignment  loop reordering, register
// blocking and unrolling (Task 1 / Stage 1 here), cache tiling and software prefetch
// (Stage 2)  and TUNE it to be as fast as you can. Your speedup over matmul_naive determines
// your score (see the tier table the harness prints), and this same function will power
// a real LLM inference via `make llama-demo`.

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

// Report knobs (all -D overridable). MO_PF: master SW-prefetch switch, 0 = off.
// MO_PF_DIST: prefetch distance in floats. MO_PF_HINT: 0=NTA 1=T2 2=T1 3=T0 (avx512 B stream).
#ifndef MO_PF
#define MO_PF 1
#endif
#ifndef MO_PF_DIST
#define MO_PF_DIST 16
#endif
#ifndef MO_PF_HINT
#define MO_PF_HINT 3
#endif
#if   MO_PF_HINT == 0
#define MO_HINT _MM_HINT_NTA
#elif MO_PF_HINT == 1
#define MO_HINT _MM_HINT_T2
#elif MO_PF_HINT == 2
#define MO_HINT _MM_HINT_T1
#else
#define MO_HINT _MM_HINT_T0
#endif

namespace {

void optimized_avx2(const float* A, const float* B, float* C,
                    int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int NB = 192;
    constexpr int MB = 1024;
    // TODO: prefetch hints
    // IDEAS: for prefetch and optimized:
    // - there is row reuse across inner j iterations ; can we hoist
    // - prefetch blocks of A? can help
    // - prefetch blocks of B? sounds bad
    // - prefetch blocks of C? can work
    // - increase NB and add tiling on K
    //      - can reduce B memory pressure
    //      - but increase C memory pressure
    // - think about L1 blocking? MR*NR already good enough and no point in L1 prefetching
    
    constexpr int PREFETCH_DISTANCE = MO_PF_DIST;
    constexpr int MR = 8;
    constexpr int NR = 3;
    const int Kv = K & ~7;  // rounded to multiple of 8
    (void)PREFETCH_DISTANCE;

    for (int ii = 0; ii < M; ii += MB){
        const int i_end = (ii + MB < M) ? (ii + MB) : M;
    for (int jj = 0; jj < N; jj += NB) {
        const int j_end = (jj + NB < N) ? (jj + NB) : N;

        int i = ii;
        for (; i + MR <= i_end; i += MR) {
            const float* a0 = A + static_cast<long>(i + 0) * lda;
            const float* a1 = A + static_cast<long>(i + 1) * lda;
            const float* a2 = A + static_cast<long>(i + 2) * lda;
            const float* a3 = A + static_cast<long>(i + 3) * lda;
            const float* a4 = A + static_cast<long>(i + 4) * lda;
            const float* a5 = A + static_cast<long>(i + 5) * lda;
            const float* a6 = A + static_cast<long>(i + 6) * lda;
            const float* a7 = A + static_cast<long>(i + 7) * lda;

#if MO_PF
            for (int p = 0; p < Kv; p += 16) {
                _mm_prefetch(reinterpret_cast<const char*>(a0 + lda + (p)), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(a1 + lda + (p)), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(a2 + lda + (p)), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(a3 + lda + (p)), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(a4 + lda + (p)), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(a5 + lda + (p)), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(a6 + lda + (p)), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(a7 + lda + (p)), _MM_HINT_T1);
            }
#endif
    
            int j = jj;
            for (; j + NR <= j_end; j += NR) {
                const float* b0 = B + static_cast<long>(j + 0) * ldb;
                const float* b1 = B + static_cast<long>(j + 1) * ldb;
	        	const float* b2 = B + static_cast<long>(j + 2) * ldb;
                float* cr = C + static_cast<long>(i) * ldc + j;
    
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps();
                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps();
    
                for (int p = 0; p < Kv; p += 8) {
#if MO_PF
                    if((p & 0xf) == 0){
                        _mm_prefetch(reinterpret_cast<const char*>(b0 + (p + PREFETCH_DISTANCE)), _MM_HINT_ET0);
                        _mm_prefetch(reinterpret_cast<const char*>(b1 + (p + PREFETCH_DISTANCE)), _MM_HINT_ET0);
                        _mm_prefetch(reinterpret_cast<const char*>(b2 + (p + PREFETCH_DISTANCE)), _MM_HINT_ET0);
                    }
#endif

                    __m256 bv0 = _mm256_loadu_ps(b0 + p);
                    __m256 bv1 = _mm256_loadu_ps(b1 + p);
                    __m256 bv2 = _mm256_loadu_ps(b2 + p);
                    __m256 av;

                    av = _mm256_loadu_ps(a0 + p);
                    c00 = _mm256_fmadd_ps(av, bv0, c00);
                    c01 = _mm256_fmadd_ps(av, bv1, c01);
                    c02 = _mm256_fmadd_ps(av, bv2, c02);
                    
                    av = _mm256_loadu_ps(a1 + p);
                    c10 = _mm256_fmadd_ps(av, bv0, c10);
                    c11 = _mm256_fmadd_ps(av, bv1, c11);
                    c12 = _mm256_fmadd_ps(av, bv2, c12);
                        
                    av = _mm256_loadu_ps(a2 + p);
                    c20 = _mm256_fmadd_ps(av, bv0, c20);
                    c21 = _mm256_fmadd_ps(av, bv1, c21);
                    c22 = _mm256_fmadd_ps(av, bv2, c22);
                        
                    av = _mm256_loadu_ps(a3 + p);
                    c30 = _mm256_fmadd_ps(av, bv0, c30);
                    c31 = _mm256_fmadd_ps(av, bv1, c31);
                    c32 = _mm256_fmadd_ps(av, bv2, c32);
                }

                float s00 = HSUM256_PS(c00), s01 = HSUM256_PS(c01), s02 = HSUM256_PS(c02);
                float s10 = HSUM256_PS(c10), s11 = HSUM256_PS(c11), s12 = HSUM256_PS(c12);
                float s20 = HSUM256_PS(c20), s21 = HSUM256_PS(c21), s22 = HSUM256_PS(c22);
                float s30 = HSUM256_PS(c30), s31 = HSUM256_PS(c31), s32 = HSUM256_PS(c32);
        
                    // tail
                for (int p = Kv; p < K; ++p) {
                    float x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                    float y0 = b0[p], y1 = b1[p], y2 = b2[p];
                    s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2;
                    s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2;
                    s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2;
                    s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2;
                }

                cr[0] = s00;            cr[1] = s01;		cr[2] = s02;
                cr[ldc + 0] = s10;      cr[ldc + 1] = s11;	cr[ldc + 2] = s12;
                cr[2 * ldc + 0] = s20;  cr[2 * ldc + 1] = s21;	cr[2 * ldc + 2] = s22;
                cr[3 * ldc + 0] = s30;  cr[3 * ldc + 1] = s31;	cr[3 * ldc + 2] = s32;

                c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps();
                c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
                c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps();
                c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps();

                for (int p = 0; p < Kv; p += 8) {
#if MO_PF
                    if((p & 0x3f) == 0){
                        _mm_prefetch(reinterpret_cast<const char*>(b0 + (p + PREFETCH_DISTANCE)), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(b1 + (p + PREFETCH_DISTANCE)), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(b2 + (p + PREFETCH_DISTANCE)), _MM_HINT_T0);
                    }
#endif
                        
                    __m256 bv0 = _mm256_loadu_ps(b0 + p);
                    __m256 bv1 = _mm256_loadu_ps(b1 + p);
                    __m256 bv2 = _mm256_loadu_ps(b2 + p);
                    __m256 av;

                    av = _mm256_loadu_ps(a4 + p);
                    c00 = _mm256_fmadd_ps(av, bv0, c00);
                    c01 = _mm256_fmadd_ps(av, bv1, c01);
                    c02 = _mm256_fmadd_ps(av, bv2, c02);
                        
                    av = _mm256_loadu_ps(a5 + p);
                    c10 = _mm256_fmadd_ps(av, bv0, c10);
                    c11 = _mm256_fmadd_ps(av, bv1, c11);
                    c12 = _mm256_fmadd_ps(av, bv2, c12);
                        
                    av = _mm256_loadu_ps(a6 + p);
                    c20 = _mm256_fmadd_ps(av, bv0, c20);
                    c21 = _mm256_fmadd_ps(av, bv1, c21);
                    c22 = _mm256_fmadd_ps(av, bv2, c22);
                        
                    av = _mm256_loadu_ps(a7 + p);
                    c30 = _mm256_fmadd_ps(av, bv0, c30);
                    c31 = _mm256_fmadd_ps(av, bv1, c31);
                    c32 = _mm256_fmadd_ps(av, bv2, c32);
                }

                float s40 = HSUM256_PS(c00), s41 = HSUM256_PS(c01), s42 = HSUM256_PS(c02);
                float s50 = HSUM256_PS(c10), s51 = HSUM256_PS(c11), s52 = HSUM256_PS(c12);
                float s60 = HSUM256_PS(c20), s61 = HSUM256_PS(c21), s62 = HSUM256_PS(c22);
                float s70 = HSUM256_PS(c30), s71 = HSUM256_PS(c31), s72 = HSUM256_PS(c32);
        
                    // tail
                for (int p = Kv; p < K; ++p) {
                    float x4 = a4[p], x5 = a5[p], x6 = a6[p], x7 = a7[p];
                    float y0 = b0[p], y1 = b1[p], y2 = b2[p];
                    s40 += x4 * y0; s41 += x4 * y1; s42 += x4 * y2;
                    s50 += x5 * y0; s51 += x5 * y1; s52 += x5 * y2;
                    s60 += x6 * y0; s61 += x6 * y1; s62 += x6 * y2;
                    s70 += x7 * y0; s71 += x7 * y1; s72 += x7 * y2;
                }
        
                cr[4 * ldc + 0] = s40;  cr[4 * ldc + 1] = s41;	cr[4 * ldc + 2] = s42;
                cr[5 * ldc + 0] = s50;  cr[5 * ldc + 1] = s51;	cr[5 * ldc + 2] = s52;
                cr[6 * ldc + 0] = s60;  cr[6 * ldc + 1] = s61;	cr[6 * ldc + 2] = s62;
                cr[7 * ldc + 0] = s70;  cr[7 * ldc + 1] = s71;	cr[7 * ldc + 2] = s72;
            }
    
            for (; j < j_end; ++j) {  // N % NR tail: MR rows x 1 col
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

                c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                for (int p = 0; p < Kv; p += 8) {
                    __m256 bv = _mm256_loadu_ps(b0 + p);
                    c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a4 + p), bv, c0);
                    c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a5 + p), bv, c1);
                    c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a6 + p), bv, c2);
                    c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a7 + p), bv, c3);
                }
                float s4 = HSUM256_PS(c0), s5 = HSUM256_PS(c1);
                float s6 = HSUM256_PS(c2), s7 = HSUM256_PS(c3);
                for (int p = Kv; p < K; ++p) {
                    float y = b0[p];
                    s4 += a4[p] * y; s5 += a5[p] * y;
                    s6 += a6[p] * y; s7 += a7[p] * y;
                }
                cr[4 * ldc] = s4; cr[5 * ldc] = s5;
                cr[6 * ldc] = s6; cr[7 * ldc] = s7;
            }
        }
    
        for (; i < i_end; ++i) {  // M % MR tail: 1 row x 1 col, still vector over p
            const float* a0 = A + static_cast<long>(i) * lda;
            for (int j = jj; j < j_end; ++j) {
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
    }
}

__attribute__((target("avx512f,avx512dq")))
void optimized_avx512(const float* A, const float* B, float* C,
                      int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int NB = 192;
    constexpr int MB = 1024;
    constexpr int PF = MO_PF_DIST;
    (void)PF;
    constexpr int MR = 8;
    constexpr int NR = 3;
    const int Kv = K & ~15;

    for (int ii = 0; ii < M; ii += MB) {
        const int i_end = (ii + MB < M) ? (ii + MB) : M;
    for (int jj = 0; jj < N; jj += NB) {
        const int j_end = (jj + NB < N) ? (jj + NB) : N;

        int i = ii;
        for (; i + MR <= i_end; i += MR) {
            const float* a0 = A + static_cast<long>(i + 0) * lda;
            const float* a1 = A + static_cast<long>(i + 1) * lda;
            const float* a2 = A + static_cast<long>(i + 2) * lda;
            const float* a3 = A + static_cast<long>(i + 3) * lda;
            const float* a4 = A + static_cast<long>(i + 4) * lda;
            const float* a5 = A + static_cast<long>(i + 5) * lda;
            const float* a6 = A + static_cast<long>(i + 6) * lda;
            const float* a7 = A + static_cast<long>(i + 7) * lda;

            int j = jj;
            for (; j + NR <= j_end; j += NR) {
                const float* b0 = B + static_cast<long>(j + 0) * ldb;
                const float* b1 = B + static_cast<long>(j + 1) * ldb;
                const float* b2 = B + static_cast<long>(j + 2) * ldb;
                float* cr = C + static_cast<long>(i) * ldc + j;

                // 24 named accumulators -- MR=8 x NR=3, all live in zmm (32 available).
                __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps();
                __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps();
                __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps();
                __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps();
                __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps(), c42 = _mm512_setzero_ps();
                __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps(), c52 = _mm512_setzero_ps();
                __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps(), c62 = _mm512_setzero_ps();
                __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps(), c72 = _mm512_setzero_ps();

                for (int p = 0; p < Kv; p += 16) {
#if MO_PF
                    _mm_prefetch(reinterpret_cast<const char*>(b0 + p + PF), MO_HINT);
                    _mm_prefetch(reinterpret_cast<const char*>(b1 + p + PF), MO_HINT);
                    _mm_prefetch(reinterpret_cast<const char*>(b2 + p + PF), MO_HINT);
#endif
                    __m512 bv0 = _mm512_loadu_ps(b0 + p);
                    __m512 bv1 = _mm512_loadu_ps(b1 + p);
                    __m512 bv2 = _mm512_loadu_ps(b2 + p);
                    __m512 av;
                    av = _mm512_loadu_ps(a0 + p);
                    c00 = _mm512_fmadd_ps(av, bv0, c00); c01 = _mm512_fmadd_ps(av, bv1, c01); c02 = _mm512_fmadd_ps(av, bv2, c02);
                    av = _mm512_loadu_ps(a1 + p);
                    c10 = _mm512_fmadd_ps(av, bv0, c10); c11 = _mm512_fmadd_ps(av, bv1, c11); c12 = _mm512_fmadd_ps(av, bv2, c12);
                    av = _mm512_loadu_ps(a2 + p);
                    c20 = _mm512_fmadd_ps(av, bv0, c20); c21 = _mm512_fmadd_ps(av, bv1, c21); c22 = _mm512_fmadd_ps(av, bv2, c22);
                    av = _mm512_loadu_ps(a3 + p);
                    c30 = _mm512_fmadd_ps(av, bv0, c30); c31 = _mm512_fmadd_ps(av, bv1, c31); c32 = _mm512_fmadd_ps(av, bv2, c32);
                    av = _mm512_loadu_ps(a4 + p);
                    c40 = _mm512_fmadd_ps(av, bv0, c40); c41 = _mm512_fmadd_ps(av, bv1, c41); c42 = _mm512_fmadd_ps(av, bv2, c42);
                    av = _mm512_loadu_ps(a5 + p);
                    c50 = _mm512_fmadd_ps(av, bv0, c50); c51 = _mm512_fmadd_ps(av, bv1, c51); c52 = _mm512_fmadd_ps(av, bv2, c52);
                    av = _mm512_loadu_ps(a6 + p);
                    c60 = _mm512_fmadd_ps(av, bv0, c60); c61 = _mm512_fmadd_ps(av, bv1, c61); c62 = _mm512_fmadd_ps(av, bv2, c62);
                    av = _mm512_loadu_ps(a7 + p);
                    c70 = _mm512_fmadd_ps(av, bv0, c70); c71 = _mm512_fmadd_ps(av, bv1, c71); c72 = _mm512_fmadd_ps(av, bv2, c72);
                }

                float s00 = _mm512_reduce_add_ps(c00), s01 = _mm512_reduce_add_ps(c01), s02 = _mm512_reduce_add_ps(c02);
                float s10 = _mm512_reduce_add_ps(c10), s11 = _mm512_reduce_add_ps(c11), s12 = _mm512_reduce_add_ps(c12);
                float s20 = _mm512_reduce_add_ps(c20), s21 = _mm512_reduce_add_ps(c21), s22 = _mm512_reduce_add_ps(c22);
                float s30 = _mm512_reduce_add_ps(c30), s31 = _mm512_reduce_add_ps(c31), s32 = _mm512_reduce_add_ps(c32);
                float s40 = _mm512_reduce_add_ps(c40), s41 = _mm512_reduce_add_ps(c41), s42 = _mm512_reduce_add_ps(c42);
                float s50 = _mm512_reduce_add_ps(c50), s51 = _mm512_reduce_add_ps(c51), s52 = _mm512_reduce_add_ps(c52);
                float s60 = _mm512_reduce_add_ps(c60), s61 = _mm512_reduce_add_ps(c61), s62 = _mm512_reduce_add_ps(c62);
                float s70 = _mm512_reduce_add_ps(c70), s71 = _mm512_reduce_add_ps(c71), s72 = _mm512_reduce_add_ps(c72);

                for (int p = Kv; p < K; ++p) {
                    float y0 = b0[p], y1 = b1[p], y2 = b2[p];
                    float x;
                    x = a0[p]; s00 += x * y0; s01 += x * y1; s02 += x * y2;
                    x = a1[p]; s10 += x * y0; s11 += x * y1; s12 += x * y2;
                    x = a2[p]; s20 += x * y0; s21 += x * y1; s22 += x * y2;
                    x = a3[p]; s30 += x * y0; s31 += x * y1; s32 += x * y2;
                    x = a4[p]; s40 += x * y0; s41 += x * y1; s42 += x * y2;
                    x = a5[p]; s50 += x * y0; s51 += x * y1; s52 += x * y2;
                    x = a6[p]; s60 += x * y0; s61 += x * y1; s62 += x * y2;
                    x = a7[p]; s70 += x * y0; s71 += x * y1; s72 += x * y2;
                }

                cr[0 * ldc + 0] = s00; cr[0 * ldc + 1] = s01; cr[0 * ldc + 2] = s02;
                cr[1 * ldc + 0] = s10; cr[1 * ldc + 1] = s11; cr[1 * ldc + 2] = s12;
                cr[2 * ldc + 0] = s20; cr[2 * ldc + 1] = s21; cr[2 * ldc + 2] = s22;
                cr[3 * ldc + 0] = s30; cr[3 * ldc + 1] = s31; cr[3 * ldc + 2] = s32;
                cr[4 * ldc + 0] = s40; cr[4 * ldc + 1] = s41; cr[4 * ldc + 2] = s42;
                cr[5 * ldc + 0] = s50; cr[5 * ldc + 1] = s51; cr[5 * ldc + 2] = s52;
                cr[6 * ldc + 0] = s60; cr[6 * ldc + 1] = s61; cr[6 * ldc + 2] = s62;
                cr[7 * ldc + 0] = s70; cr[7 * ldc + 1] = s71; cr[7 * ldc + 2] = s72;
            }

            for (; j < j_end; ++j) {  // N % NR tail: MR rows x 1 col
                const float* aa[MR] = {a0, a1, a2, a3, a4, a5, a6, a7};
                const float* b0 = B + static_cast<long>(j) * ldb;
                float* cr = C + static_cast<long>(i) * ldc + j;
                for (int r = 0; r < MR; ++r) {
                    __m512 acc = _mm512_setzero_ps();
                    int p = 0;
                    for (; p <= K - 16; p += 16)
                        acc = _mm512_fmadd_ps(_mm512_loadu_ps(aa[r] + p),
                                              _mm512_loadu_ps(b0 + p), acc);
                    float s = _mm512_reduce_add_ps(acc);
                    for (; p < K; ++p) s += aa[r][p] * b0[p];
                    cr[r * ldc] = s;
                }
            }
        }

        for (; i < i_end; ++i) {  // M % MR tail: 1 row x 1 col
            const float* a0 = A + static_cast<long>(i) * lda;
            for (int j = jj; j < j_end; ++j) {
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
    }
}

}  // namespace

void matmul_optimized(const float* A, const float* B, float* C,
                      int M, int N, int K, int lda, int ldb, int ldc) {
    if (__builtin_cpu_supports("avx512f")) {
        // optimized_avx2(A, B, C, M, N, K, lda, ldb, ldc);
        optimized_avx512(A, B, C, M, N, K, lda, ldb, ldc);
    } else {
        optimized_avx2(A, B, C, M, N, K, lda, ldb, ldc);
    }
}
