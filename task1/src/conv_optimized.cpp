// conv_optimized.cpp  STAGE 5: PUT IT ALL TOGETHER
// Hint: measure after every change. Not every "optimization" helps  let the numbers,
// not intuition, decide.

#include <immintrin.h>
#include <cstdint>
#include "convolution.h"

// 0 = plain storeu, 1 = always stream (when aligned), 2 (default) = stream only past L3-sized output (measured best)
#ifndef NT_STORES
#define NT_STORES 2
#endif

__attribute__((target("avx512f,avx512dq")))
void conv_optimized_512(const float* in, float* out, const float* ker,
                        int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;

    if (K == 3) {
        const bool nt_ok = (W % 16 == 0) && (((uintptr_t)out & 63) == 0);
#if   NT_STORES == 0
        const bool nt = false;
#elif NT_STORES == 1
        const bool nt = nt_ok;
#else
        const bool nt = nt_ok && (static_cast<long>(H) * W >= (3L << 20)); // 3*2^20*sizeof(float)=12 MB
#endif
#define ST16(ptr, v) do { if (nt) _mm512_stream_ps((ptr), (v)); \
                          else    _mm512_storeu_ps((ptr), (v)); } while (0)

        __m512 k00 = _mm512_set1_ps(ker[0]);
        __m512 k01 = _mm512_set1_ps(ker[1]);
        __m512 k02 = _mm512_set1_ps(ker[2]);

        __m512 k10 = _mm512_set1_ps(ker[3]);
        __m512 k11 = _mm512_set1_ps(ker[4]);
        __m512 k12 = _mm512_set1_ps(ker[5]);
        
        __m512 k20 = _mm512_set1_ps(ker[6]);
        __m512 k21 = _mm512_set1_ps(ker[7]);
        __m512 k22 = _mm512_set1_ps(ker[8]);
        
        // used in 8-wide remainder loops to avoid in-loop broadcasts
        __m256 y00 = _mm256_set1_ps(ker[0]);
        __m256 y01 = _mm256_set1_ps(ker[1]);
        __m256 y02 = _mm256_set1_ps(ker[2]);
        __m256 y10 = _mm256_set1_ps(ker[3]);
        __m256 y11 = _mm256_set1_ps(ker[4]);
        __m256 y12 = _mm256_set1_ps(ker[5]);
        __m256 y20 = _mm256_set1_ps(ker[6]);
        __m256 y21 = _mm256_set1_ps(ker[7]);
        __m256 y22 = _mm256_set1_ps(ker[8]);

        int oy = 0;
        for (; oy <= H - 4; oy += 4) {
            float* out0 = out + (oy + 0) * W;
            float* out1 = out + (oy + 1) * W;
            float* out2 = out + (oy + 2) * W;
            float* out3 = out + (oy + 3) * W;

            const float* r0 = in + (oy + 0) * in_stride;
            const float* r1 = in + (oy + 1) * in_stride;
            const float* r2 = in + (oy + 2) * in_stride;
            const float* r3 = in + (oy + 3) * in_stride;
            const float* r4 = in + (oy + 4) * in_stride;
            const float* r5 = in + (oy + 5) * in_stride;

            int ox = 0;
            for (; ox <= W - 32; ox += 32) {
                __m512 a0_0 = _mm512_setzero_ps(), a0_1 = _mm512_setzero_ps();
                __m512 a1_0 = _mm512_setzero_ps(), a1_1 = _mm512_setzero_ps();
                __m512 a2_0 = _mm512_setzero_ps(), a2_1 = _mm512_setzero_ps();
                __m512 a3_0 = _mm512_setzero_ps(), a3_1 = _mm512_setzero_ps();

                // kx = 0
                {
                    __m512 v0_0 = _mm512_loadu_ps(r0 + ox + 0);
                    __m512 v0_1 = _mm512_loadu_ps(r0 + ox + 16);
                    a0_0 = _mm512_fmadd_ps(v0_0, k00, a0_0);
                    a0_1 = _mm512_fmadd_ps(v0_1, k00, a0_1);

                    __m512 v1_0 = _mm512_loadu_ps(r1 + ox + 0);
                    __m512 v1_1 = _mm512_loadu_ps(r1 + ox + 16);
                    a0_0 = _mm512_fmadd_ps(v1_0, k10, a0_0);
                    a0_1 = _mm512_fmadd_ps(v1_1, k10, a0_1);
                    a1_0 = _mm512_fmadd_ps(v1_0, k00, a1_0);
                    a1_1 = _mm512_fmadd_ps(v1_1, k00, a1_1);

                    __m512 v2_0 = _mm512_loadu_ps(r2 + ox + 0);
                    __m512 v2_1 = _mm512_loadu_ps(r2 + ox + 16);
                    a0_0 = _mm512_fmadd_ps(v2_0, k20, a0_0);
                    a0_1 = _mm512_fmadd_ps(v2_1, k20, a0_1);
                    a1_0 = _mm512_fmadd_ps(v2_0, k10, a1_0);
                    a1_1 = _mm512_fmadd_ps(v2_1, k10, a1_1);
                    a2_0 = _mm512_fmadd_ps(v2_0, k00, a2_0);
                    a2_1 = _mm512_fmadd_ps(v2_1, k00, a2_1);

                    __m512 v3_0 = _mm512_loadu_ps(r3 + ox + 0);
                    __m512 v3_1 = _mm512_loadu_ps(r3 + ox + 16);
                    a1_0 = _mm512_fmadd_ps(v3_0, k20, a1_0);
                    a1_1 = _mm512_fmadd_ps(v3_1, k20, a1_1);
                    a2_0 = _mm512_fmadd_ps(v3_0, k10, a2_0);
                    a2_1 = _mm512_fmadd_ps(v3_1, k10, a2_1);
                    a3_0 = _mm512_fmadd_ps(v3_0, k00, a3_0);
                    a3_1 = _mm512_fmadd_ps(v3_1, k00, a3_1);

                    __m512 v4_0 = _mm512_loadu_ps(r4 + ox + 0);
                    __m512 v4_1 = _mm512_loadu_ps(r4 + ox + 16);
                    a2_0 = _mm512_fmadd_ps(v4_0, k20, a2_0);
                    a2_1 = _mm512_fmadd_ps(v4_1, k20, a2_1);
                    a3_0 = _mm512_fmadd_ps(v4_0, k10, a3_0);
                    a3_1 = _mm512_fmadd_ps(v4_1, k10, a3_1);

                    __m512 v5_0 = _mm512_loadu_ps(r5 + ox + 0);
                    __m512 v5_1 = _mm512_loadu_ps(r5 + ox + 16);
                    a3_0 = _mm512_fmadd_ps(v5_0, k20, a3_0);
                    a3_1 = _mm512_fmadd_ps(v5_1, k20, a3_1);
                }

                // kx = 1
                {
                    __m512 v0_0 = _mm512_loadu_ps(r0 + ox + 1);
                    __m512 v0_1 = _mm512_loadu_ps(r0 + ox + 17);
                    a0_0 = _mm512_fmadd_ps(v0_0, k01, a0_0);
                    a0_1 = _mm512_fmadd_ps(v0_1, k01, a0_1);

                    __m512 v1_0 = _mm512_loadu_ps(r1 + ox + 1);
                    __m512 v1_1 = _mm512_loadu_ps(r1 + ox + 17);
                    a0_0 = _mm512_fmadd_ps(v1_0, k11, a0_0);
                    a0_1 = _mm512_fmadd_ps(v1_1, k11, a0_1);
                    a1_0 = _mm512_fmadd_ps(v1_0, k01, a1_0);
                    a1_1 = _mm512_fmadd_ps(v1_1, k01, a1_1);

                    __m512 v2_0 = _mm512_loadu_ps(r2 + ox + 1);
                    __m512 v2_1 = _mm512_loadu_ps(r2 + ox + 17);
                    a0_0 = _mm512_fmadd_ps(v2_0, k21, a0_0);
                    a0_1 = _mm512_fmadd_ps(v2_1, k21, a0_1);
                    a1_0 = _mm512_fmadd_ps(v2_0, k11, a1_0);
                    a1_1 = _mm512_fmadd_ps(v2_1, k11, a1_1);
                    a2_0 = _mm512_fmadd_ps(v2_0, k01, a2_0);
                    a2_1 = _mm512_fmadd_ps(v2_1, k01, a2_1);

                    __m512 v3_0 = _mm512_loadu_ps(r3 + ox + 1);
                    __m512 v3_1 = _mm512_loadu_ps(r3 + ox + 17);
                    a1_0 = _mm512_fmadd_ps(v3_0, k21, a1_0);
                    a1_1 = _mm512_fmadd_ps(v3_1, k21, a1_1);
                    a2_0 = _mm512_fmadd_ps(v3_0, k11, a2_0);
                    a2_1 = _mm512_fmadd_ps(v3_1, k11, a2_1);
                    a3_0 = _mm512_fmadd_ps(v3_0, k01, a3_0);
                    a3_1 = _mm512_fmadd_ps(v3_1, k01, a3_1);

                    __m512 v4_0 = _mm512_loadu_ps(r4 + ox + 1);
                    __m512 v4_1 = _mm512_loadu_ps(r4 + ox + 17);
                    a2_0 = _mm512_fmadd_ps(v4_0, k21, a2_0);
                    a2_1 = _mm512_fmadd_ps(v4_1, k21, a2_1);
                    a3_0 = _mm512_fmadd_ps(v4_0, k11, a3_0);
                    a3_1 = _mm512_fmadd_ps(v4_1, k11, a3_1);

                    __m512 v5_0 = _mm512_loadu_ps(r5 + ox + 1);
                    __m512 v5_1 = _mm512_loadu_ps(r5 + ox + 17);
                    a3_0 = _mm512_fmadd_ps(v5_0, k21, a3_0);
                    a3_1 = _mm512_fmadd_ps(v5_1, k21, a3_1);
                }

                // kx = 2
                {
                    __m512 v0_0 = _mm512_loadu_ps(r0 + ox + 2);
                    __m512 v0_1 = _mm512_loadu_ps(r0 + ox + 18);
                    a0_0 = _mm512_fmadd_ps(v0_0, k02, a0_0);
                    a0_1 = _mm512_fmadd_ps(v0_1, k02, a0_1);

                    __m512 v1_0 = _mm512_loadu_ps(r1 + ox + 2);
                    __m512 v1_1 = _mm512_loadu_ps(r1 + ox + 18);
                    a0_0 = _mm512_fmadd_ps(v1_0, k12, a0_0);
                    a0_1 = _mm512_fmadd_ps(v1_1, k12, a0_1);
                    a1_0 = _mm512_fmadd_ps(v1_0, k02, a1_0);
                    a1_1 = _mm512_fmadd_ps(v1_1, k02, a1_1);

                    __m512 v2_0 = _mm512_loadu_ps(r2 + ox + 2);
                    __m512 v2_1 = _mm512_loadu_ps(r2 + ox + 18);
                    a0_0 = _mm512_fmadd_ps(v2_0, k22, a0_0);
                    a0_1 = _mm512_fmadd_ps(v2_1, k22, a0_1);
                    a1_0 = _mm512_fmadd_ps(v2_0, k12, a1_0);
                    a1_1 = _mm512_fmadd_ps(v2_1, k12, a1_1);
                    a2_0 = _mm512_fmadd_ps(v2_0, k02, a2_0);
                    a2_1 = _mm512_fmadd_ps(v2_1, k02, a2_1);

                    __m512 v3_0 = _mm512_loadu_ps(r3 + ox + 2);
                    __m512 v3_1 = _mm512_loadu_ps(r3 + ox + 18);
                    a1_0 = _mm512_fmadd_ps(v3_0, k22, a1_0);
                    a1_1 = _mm512_fmadd_ps(v3_1, k22, a1_1);
                    a2_0 = _mm512_fmadd_ps(v3_0, k12, a2_0);
                    a2_1 = _mm512_fmadd_ps(v3_1, k12, a2_1);
                    a3_0 = _mm512_fmadd_ps(v3_0, k02, a3_0);
                    a3_1 = _mm512_fmadd_ps(v3_1, k02, a3_1);

                    __m512 v4_0 = _mm512_loadu_ps(r4 + ox + 2);
                    __m512 v4_1 = _mm512_loadu_ps(r4 + ox + 18);
                    a2_0 = _mm512_fmadd_ps(v4_0, k22, a2_0);
                    a2_1 = _mm512_fmadd_ps(v4_1, k22, a2_1);
                    a3_0 = _mm512_fmadd_ps(v4_0, k12, a3_0);
                    a3_1 = _mm512_fmadd_ps(v4_1, k12, a3_1);

                    __m512 v5_0 = _mm512_loadu_ps(r5 + ox + 2);
                    __m512 v5_1 = _mm512_loadu_ps(r5 + ox + 18);
                    a3_0 = _mm512_fmadd_ps(v5_0, k22, a3_0);
                    a3_1 = _mm512_fmadd_ps(v5_1, k22, a3_1);
                }

                ST16(out0 + ox + 0, a0_0);
                ST16(out0 + ox + 16, a0_1);
                ST16(out1 + ox + 0, a1_0);
                ST16(out1 + ox + 16, a1_1);
                ST16(out2 + ox + 0, a2_0);
                ST16(out2 + ox + 16, a2_1);
                ST16(out3 + ox + 0, a3_0);
                ST16(out3 + ox + 16, a3_1);
            }

            for (; ox <= W - 16; ox += 16) {
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 0), k00, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 0), k00, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 0), k00, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 0), k00, a3);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 1), k01, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 1), k01, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 1), k01, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 1), k01, a3);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 2), k02, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 2), k02, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 2), k02, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 2), k02, a3);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 0), k10, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 0), k10, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 0), k10, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r4 + ox + 0), k10, a3);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 1), k11, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 1), k11, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 1), k11, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r4 + ox + 1), k11, a3);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 2), k12, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 2), k12, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 2), k12, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r4 + ox + 2), k12, a3);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 0), k20, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 0), k20, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r4 + ox + 0), k20, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r5 + ox + 0), k20, a3);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 1), k21, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 1), k21, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r4 + ox + 1), k21, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r5 + ox + 1), k21, a3);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 2), k22, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + ox + 2), k22, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r4 + ox + 2), k22, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r5 + ox + 2), k22, a3);
                _mm512_storeu_ps(out0 + ox, a0);
                _mm512_storeu_ps(out1 + ox, a1);
                _mm512_storeu_ps(out2 + ox, a2);
                _mm512_storeu_ps(out3 + ox, a3);
            }
            for (; ox < W; ox += 8) {
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + ox + 0), y00, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 0), y00, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 0), y00, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 0), y00, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + ox + 1), y01, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 1), y01, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 1), y01, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 1), y01, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + ox + 2), y02, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 2), y02, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 2), y02, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 2), y02, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 0), y10, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 0), y10, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 0), y10, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 0), y10, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 1), y11, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 1), y11, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 1), y11, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 1), y11, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 2), y12, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 2), y12, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 2), y12, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 2), y12, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 0), y20, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 0), y20, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 0), y20, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r5 + ox + 0), y20, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 1), y21, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 1), y21, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 1), y21, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r5 + ox + 1), y21, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 2), y22, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 2), y22, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 2), y22, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r5 + ox + 2), y22, a3);
                _mm256_storeu_ps(out0 + ox, a0);
                _mm256_storeu_ps(out1 + ox, a1);
                _mm256_storeu_ps(out2 + ox, a2);
                _mm256_storeu_ps(out3 + ox, a3);
            }
        }

        for (; oy < H; ++oy) {
            float* out_ptr = out + oy * W;
            const float* row0 = in + oy * in_stride;
            const float* row1 = row0 + in_stride;
            const float* row2 = row1 + in_stride;
            int ox = 0;
            for (; ox <= W - 16; ox += 16) {
                __m512 acc = _mm512_setzero_ps();
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row0 + ox + 0), k00, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row0 + ox + 1), k01, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row0 + ox + 2), k02, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row1 + ox + 0), k10, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row1 + ox + 1), k11, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row1 + ox + 2), k12, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row2 + ox + 0), k20, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row2 + ox + 1), k21, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row2 + ox + 2), k22, acc);
                _mm512_storeu_ps(out_ptr + ox, acc);
            }
            for (; ox < W; ox += 8) {
                __m256 acc = _mm256_setzero_ps();
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + ox + 0), y00, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + ox + 1), y01, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + ox + 2), y02, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + ox + 0), y10, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + ox + 1), y11, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + ox + 2), y12, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row2 + ox + 0), y20, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row2 + ox + 1), y21, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row2 + ox + 2), y22, acc);
                _mm256_storeu_ps(out_ptr + ox, acc);
            }
        }
        if (nt) _mm_sfence();
        return;
    }
#undef ST16

    // K >= 5
    constexpr int TILE_H = 16;
    constexpr int TILE_W = 128;

    for (int ty = 0; ty < H; ty += TILE_H) {
        const int h_end = (ty + TILE_H < H) ? (ty + TILE_H) : H;
        for (int tx = 0; tx < W; tx += TILE_W) {
            const int w_end = (tx + TILE_W < W) ? (tx + TILE_W) : W;

            int oy = ty;
            for (; oy <= h_end - 2; oy += 2) {
                float* out0 = out + (oy + 0) * W;
                float* out1 = out + (oy + 1) * W;
                const float* base0 = in + oy * in_stride;
                const float* base1 = base0 + in_stride;

                int ox = tx;
                for (; ox <= w_end - 64; ox += 64) {
                    __m512 a0_0 = _mm512_setzero_ps(), a0_1 = _mm512_setzero_ps();
                    __m512 a0_2 = _mm512_setzero_ps(), a0_3 = _mm512_setzero_ps();
                    __m512 a1_0 = _mm512_setzero_ps(), a1_1 = _mm512_setzero_ps();
                    __m512 a1_2 = _mm512_setzero_ps(), a1_3 = _mm512_setzero_ps();

                    const float* in_row0 = base0;
                    const float* in_row1 = base1;
                    const float* kp = ker;
                    for (int ky = 0; ky < K; ++ky, in_row0 += in_stride, in_row1 += in_stride) {
                        for (int kx = 0; kx < K; ++kx, ++kp) {
                            __m512 kval = _mm512_set1_ps(*kp);
                            __m512 v0_0 = _mm512_loadu_ps(in_row0 + ox + kx + 0);
                            __m512 v0_1 = _mm512_loadu_ps(in_row0 + ox + kx + 16);
                            __m512 v0_2 = _mm512_loadu_ps(in_row0 + ox + kx + 32);
                            __m512 v0_3 = _mm512_loadu_ps(in_row0 + ox + kx + 48);

                            __m512 v1_0 = _mm512_loadu_ps(in_row1 + ox + kx + 0);
                            __m512 v1_1 = _mm512_loadu_ps(in_row1 + ox + kx + 16);
                            __m512 v1_2 = _mm512_loadu_ps(in_row1 + ox + kx + 32);
                            __m512 v1_3 = _mm512_loadu_ps(in_row1 + ox + kx + 48);

                            a0_0 = _mm512_fmadd_ps(v0_0, kval, a0_0);
                            a0_1 = _mm512_fmadd_ps(v0_1, kval, a0_1);
                            a0_2 = _mm512_fmadd_ps(v0_2, kval, a0_2);
                            a0_3 = _mm512_fmadd_ps(v0_3, kval, a0_3);

                            a1_0 = _mm512_fmadd_ps(v1_0, kval, a1_0);
                            a1_1 = _mm512_fmadd_ps(v1_1, kval, a1_1);
                            a1_2 = _mm512_fmadd_ps(v1_2, kval, a1_2);
                            a1_3 = _mm512_fmadd_ps(v1_3, kval, a1_3);
                        }
                    }
                    _mm512_storeu_ps(out0 + ox + 0, a0_0);
                    _mm512_storeu_ps(out0 + ox + 16, a0_1);
                    _mm512_storeu_ps(out0 + ox + 32, a0_2);
                    _mm512_storeu_ps(out0 + ox + 48, a0_3);

                    _mm512_storeu_ps(out1 + ox + 0, a1_0);
                    _mm512_storeu_ps(out1 + ox + 16, a1_1);
                    _mm512_storeu_ps(out1 + ox + 32, a1_2);
                    _mm512_storeu_ps(out1 + ox + 48, a1_3);
                }

                for (; ox <= w_end - 16; ox += 16) {
                    __m512 a0 = _mm512_setzero_ps();
                    __m512 a1 = _mm512_setzero_ps();
                    const float* in_row0 = base0;
                    const float* in_row1 = base1;
                    const float* kp = ker;
                    for (int ky = 0; ky < K; ++ky, in_row0 += in_stride, in_row1 += in_stride) {
                        for (int kx = 0; kx < K; ++kx, ++kp) {
                            __m512 kval = _mm512_set1_ps(*kp);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(in_row0 + ox + kx), kval, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(in_row1 + ox + kx), kval, a1);
                        }
                    }
                    _mm512_storeu_ps(out0 + ox, a0);
                    _mm512_storeu_ps(out1 + ox, a1);
                }

                for (; ox < w_end; ox += 8) {
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    const float* in_row0 = base0;
                    const float* in_row1 = base1;
                    const float* kp = ker;
                    for (int ky = 0; ky < K; ++ky, in_row0 += in_stride, in_row1 += in_stride) {
                        for (int kx = 0; kx < K; ++kx, ++kp) {
                            __m256 kval = _mm256_set1_ps(*kp);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(in_row0 + ox + kx), kval, a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(in_row1 + ox + kx), kval, a1);
                        }
                    }
                    _mm256_storeu_ps(out0 + ox, a0);
                    _mm256_storeu_ps(out1 + ox, a1);
                }
            }

            for (; oy < h_end; ++oy) {
                float* out_ptr = out + oy * W;
                const float* base = in + oy * in_stride;
                int ox = tx;
                for (; ox <= w_end - 16; ox += 16) {
                    __m512 acc = _mm512_setzero_ps();
                    const float* in_row = base;
                    const float* kp = ker;
                    for (int ky = 0; ky < K; ++ky, in_row += in_stride) {
                        for (int kx = 0; kx < K; ++kx, ++kp) {
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(in_row + ox + kx), _mm512_set1_ps(*kp), acc);
                        }
                    }
                    _mm512_storeu_ps(out_ptr + ox, acc);
                }
                for (; ox < w_end; ox += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    const float* in_row = base;
                    const float* kp = ker;
                    for (int ky = 0; ky < K; ++ky, in_row += in_stride) {
                        for (int kx = 0; kx < K; ++kx, ++kp) {
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(in_row + ox + kx), _mm256_set1_ps(*kp), acc);
                        }
                    }
                    _mm256_storeu_ps(out_ptr + ox, acc);
                }
            }
        }
    }
}

void conv_optimized_256(const float* in, float* out, const float* ker, int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;

    if (K == 3) {
        const bool nt_ok = (W % 8 == 0) && (((uintptr_t)out & 31) == 0);
#if   NT_STORES == 0
        const bool nt = false;
#elif NT_STORES == 1
        const bool nt = nt_ok;
#else
        const bool nt = nt_ok && (static_cast<long>(H) * W >= (3L << 20));
#endif
#define ST8(ptr, v) do { if (nt) _mm256_stream_ps((ptr), (v)); \
                         else    _mm256_storeu_ps((ptr), (v)); } while (0)

        __m256 k00 = _mm256_set1_ps(ker[0]), k01 = _mm256_set1_ps(ker[1]), k02 = _mm256_set1_ps(ker[2]);
        __m256 k10 = _mm256_set1_ps(ker[3]), k11 = _mm256_set1_ps(ker[4]), k12 = _mm256_set1_ps(ker[5]);
        __m256 k20 = _mm256_set1_ps(ker[6]), k21 = _mm256_set1_ps(ker[7]), k22 = _mm256_set1_ps(ker[8]);

        int oy = 0;
        for (; oy <= H - 4; oy += 4) {
            float* out0 = out + (oy + 0) * W;
            float* out1 = out + (oy + 1) * W;
            float* out2 = out + (oy + 2) * W;
            float* out3 = out + (oy + 3) * W;

            const float* r0 = in + (oy + 0) * in_stride;
            const float* r1 = in + (oy + 1) * in_stride;
            const float* r2 = in + (oy + 2) * in_stride;
            const float* r3 = in + (oy + 3) * in_stride;
            const float* r4 = in + (oy + 4) * in_stride;
            const float* r5 = in + (oy + 5) * in_stride;

            int ox = 0;
            for (; ox <= W - 16; ox += 16) {
                __m256 a0_0 = _mm256_setzero_ps(), a0_1 = _mm256_setzero_ps();
                __m256 a1_0 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps();
                __m256 a2_0 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps();
                __m256 a3_0 = _mm256_setzero_ps(), a3_1 = _mm256_setzero_ps();

                {
                    __m256 v0_0 = _mm256_loadu_ps(r0 + ox + 0), v0_1 = _mm256_loadu_ps(r0 + ox + 8);
                    a0_0 = _mm256_fmadd_ps(v0_0, k00, a0_0);
                    a0_1 = _mm256_fmadd_ps(v0_1, k00, a0_1);

                    __m256 v1_0 = _mm256_loadu_ps(r1 + ox + 0), v1_1 = _mm256_loadu_ps(r1 + ox + 8);
                    a0_0 = _mm256_fmadd_ps(v1_0, k10, a0_0);
                    a0_1 = _mm256_fmadd_ps(v1_1, k10, a0_1);
                    a1_0 = _mm256_fmadd_ps(v1_0, k00, a1_0);
                    a1_1 = _mm256_fmadd_ps(v1_1, k00, a1_1);

                    __m256 v2_0 = _mm256_loadu_ps(r2 + ox + 0), v2_1 = _mm256_loadu_ps(r2 + ox + 8);
                    a0_0 = _mm256_fmadd_ps(v2_0, k20, a0_0);
                    a0_1 = _mm256_fmadd_ps(v2_1, k20, a0_1);
                    a1_0 = _mm256_fmadd_ps(v2_0, k10, a1_0);
                    a1_1 = _mm256_fmadd_ps(v2_1, k10, a1_1);
                    a2_0 = _mm256_fmadd_ps(v2_0, k00, a2_0);
                    a2_1 = _mm256_fmadd_ps(v2_1, k00, a2_1);

                    __m256 v3_0 = _mm256_loadu_ps(r3 + ox + 0), v3_1 = _mm256_loadu_ps(r3 + ox + 8);
                    a1_0 = _mm256_fmadd_ps(v3_0, k20, a1_0);
                    a1_1 = _mm256_fmadd_ps(v3_1, k20, a1_1);
                    a2_0 = _mm256_fmadd_ps(v3_0, k10, a2_0);
                    a2_1 = _mm256_fmadd_ps(v3_1, k10, a2_1);
                    a3_0 = _mm256_fmadd_ps(v3_0, k00, a3_0);
                    a3_1 = _mm256_fmadd_ps(v3_1, k00, a3_1);

                    __m256 v4_0 = _mm256_loadu_ps(r4 + ox + 0), v4_1 = _mm256_loadu_ps(r4 + ox + 8);
                    a2_0 = _mm256_fmadd_ps(v4_0, k20, a2_0);
                    a2_1 = _mm256_fmadd_ps(v4_1, k20, a2_1);
                    a3_0 = _mm256_fmadd_ps(v4_0, k10, a3_0);
                    a3_1 = _mm256_fmadd_ps(v4_1, k10, a3_1);

                    __m256 v5_0 = _mm256_loadu_ps(r5 + ox + 0), v5_1 = _mm256_loadu_ps(r5 + ox + 8);
                    a3_0 = _mm256_fmadd_ps(v5_0, k20, a3_0);
                    a3_1 = _mm256_fmadd_ps(v5_1, k20, a3_1);
                }

                {
                    __m256 v0_0 = _mm256_loadu_ps(r0 + ox + 1), v0_1 = _mm256_loadu_ps(r0 + ox + 9);
                    a0_0 = _mm256_fmadd_ps(v0_0, k01, a0_0);
                    a0_1 = _mm256_fmadd_ps(v0_1, k01, a0_1);

                    __m256 v1_0 = _mm256_loadu_ps(r1 + ox + 1), v1_1 = _mm256_loadu_ps(r1 + ox + 9);
                    a0_0 = _mm256_fmadd_ps(v1_0, k11, a0_0);
                    a0_1 = _mm256_fmadd_ps(v1_1, k11, a0_1);
                    a1_0 = _mm256_fmadd_ps(v1_0, k01, a1_0);
                    a1_1 = _mm256_fmadd_ps(v1_1, k01, a1_1);

                    __m256 v2_0 = _mm256_loadu_ps(r2 + ox + 1), v2_1 = _mm256_loadu_ps(r2 + ox + 9);
                    a0_0 = _mm256_fmadd_ps(v2_0, k21, a0_0);
                    a0_1 = _mm256_fmadd_ps(v2_1, k21, a0_1);
                    a1_0 = _mm256_fmadd_ps(v2_0, k11, a1_0);
                    a1_1 = _mm256_fmadd_ps(v2_1, k11, a1_1);
                    a2_0 = _mm256_fmadd_ps(v2_0, k01, a2_0);
                    a2_1 = _mm256_fmadd_ps(v2_1, k01, a2_1);

                    __m256 v3_0 = _mm256_loadu_ps(r3 + ox + 1), v3_1 = _mm256_loadu_ps(r3 + ox + 9);
                    a1_0 = _mm256_fmadd_ps(v3_0, k21, a1_0);
                    a1_1 = _mm256_fmadd_ps(v3_1, k21, a1_1);
                    a2_0 = _mm256_fmadd_ps(v3_0, k11, a2_0);
                    a2_1 = _mm256_fmadd_ps(v3_1, k11, a2_1);
                    a3_0 = _mm256_fmadd_ps(v3_0, k01, a3_0);
                    a3_1 = _mm256_fmadd_ps(v3_1, k01, a3_1);

                    __m256 v4_0 = _mm256_loadu_ps(r4 + ox + 1), v4_1 = _mm256_loadu_ps(r4 + ox + 9);
                    a2_0 = _mm256_fmadd_ps(v4_0, k21, a2_0);
                    a2_1 = _mm256_fmadd_ps(v4_1, k21, a2_1);
                    a3_0 = _mm256_fmadd_ps(v4_0, k11, a3_0);
                    a3_1 = _mm256_fmadd_ps(v4_1, k11, a3_1);

                    __m256 v5_0 = _mm256_loadu_ps(r5 + ox + 1), v5_1 = _mm256_loadu_ps(r5 + ox + 9);
                    a3_0 = _mm256_fmadd_ps(v5_0, k21, a3_0);
                    a3_1 = _mm256_fmadd_ps(v5_1, k21, a3_1);
                }

                {
                    __m256 v0_0 = _mm256_loadu_ps(r0 + ox + 2), v0_1 = _mm256_loadu_ps(r0 + ox + 10);
                    a0_0 = _mm256_fmadd_ps(v0_0, k02, a0_0);
                    a0_1 = _mm256_fmadd_ps(v0_1, k02, a0_1);

                    __m256 v1_0 = _mm256_loadu_ps(r1 + ox + 2), v1_1 = _mm256_loadu_ps(r1 + ox + 10);
                    a0_0 = _mm256_fmadd_ps(v1_0, k12, a0_0);
                    a0_1 = _mm256_fmadd_ps(v1_1, k12, a0_1);
                    a1_0 = _mm256_fmadd_ps(v1_0, k02, a1_0);
                    a1_1 = _mm256_fmadd_ps(v1_1, k02, a1_1);

                    __m256 v2_0 = _mm256_loadu_ps(r2 + ox + 2), v2_1 = _mm256_loadu_ps(r2 + ox + 10);
                    a0_0 = _mm256_fmadd_ps(v2_0, k22, a0_0);
                    a0_1 = _mm256_fmadd_ps(v2_1, k22, a0_1);
                    a1_0 = _mm256_fmadd_ps(v2_0, k12, a1_0);
                    a1_1 = _mm256_fmadd_ps(v2_1, k12, a1_1);
                    a2_0 = _mm256_fmadd_ps(v2_0, k02, a2_0);
                    a2_1 = _mm256_fmadd_ps(v2_1, k02, a2_1);

                    __m256 v3_0 = _mm256_loadu_ps(r3 + ox + 2), v3_1 = _mm256_loadu_ps(r3 + ox + 10);
                    a1_0 = _mm256_fmadd_ps(v3_0, k22, a1_0);
                    a1_1 = _mm256_fmadd_ps(v3_1, k22, a1_1);
                    a2_0 = _mm256_fmadd_ps(v3_0, k12, a2_0);
                    a2_1 = _mm256_fmadd_ps(v3_1, k12, a2_1);
                    a3_0 = _mm256_fmadd_ps(v3_0, k02, a3_0);
                    a3_1 = _mm256_fmadd_ps(v3_1, k02, a3_1);

                    __m256 v4_0 = _mm256_loadu_ps(r4 + ox + 2), v4_1 = _mm256_loadu_ps(r4 + ox + 10);
                    a2_0 = _mm256_fmadd_ps(v4_0, k22, a2_0);
                    a2_1 = _mm256_fmadd_ps(v4_1, k22, a2_1);
                    a3_0 = _mm256_fmadd_ps(v4_0, k12, a3_0);
                    a3_1 = _mm256_fmadd_ps(v4_1, k12, a3_1);

                    __m256 v5_0 = _mm256_loadu_ps(r5 + ox + 2), v5_1 = _mm256_loadu_ps(r5 + ox + 10);
                    a3_0 = _mm256_fmadd_ps(v5_0, k22, a3_0);
                    a3_1 = _mm256_fmadd_ps(v5_1, k22, a3_1);
                }

                ST8(out0 + ox + 0, a0_0);
                ST8(out0 + ox + 8, a0_1);
                ST8(out1 + ox + 0, a1_0);
                ST8(out1 + ox + 8, a1_1);
                ST8(out2 + ox + 0, a2_0);
                ST8(out2 + ox + 8, a2_1);
                ST8(out3 + ox + 0, a3_0);
                ST8(out3 + ox + 8, a3_1);
            }

            for (; ox <= W - 8; ox += 8) {
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + ox + 0), k00, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 0), k00, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 0), k00, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 0), k00, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + ox + 1), k01, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 1), k01, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 1), k01, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 1), k01, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + ox + 2), k02, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 2), k02, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 2), k02, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 2), k02, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 0), k10, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 0), k10, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 0), k10, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 0), k10, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 1), k11, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 1), k11, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 1), k11, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 1), k11, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + ox + 2), k12, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 2), k12, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 2), k12, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 2), k12, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 0), k20, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 0), k20, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 0), k20, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r5 + ox + 0), k20, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 1), k21, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 1), k21, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 1), k21, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r5 + ox + 1), k21, a3);

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + ox + 2), k22, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + ox + 2), k22, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + ox + 2), k22, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r5 + ox + 2), k22, a3);

                _mm256_storeu_ps(out0 + ox, a0);
                _mm256_storeu_ps(out1 + ox, a1);
                _mm256_storeu_ps(out2 + ox, a2);
                _mm256_storeu_ps(out3 + ox, a3);
            }

            for (; ox < W; ++ox) {
                for (int row = 0; row < 4; ++row) {
                    float s = 0;
                    for (int ky = 0; ky < 3; ++ky) {
                        const float* in_row = in + (oy + row + ky) * in_stride;
                        for (int kx = 0; kx < 3; ++kx) s += in_row[ox + kx] * ker[ky * 3 + kx];
                    }
                    out[(oy + row) * W + ox] = s;
                }
            }
        }

        for (; oy < H; ++oy) {
            float* out_ptr = out + oy * W;
            const float* row0 = in + oy * in_stride;
            const float* row1 = row0 + in_stride;
            const float* row2 = row1 + in_stride;
            int ox = 0;
            for (; ox <= W - 8; ox += 8) {
                __m256 acc = _mm256_setzero_ps();
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + ox + 0), k00, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + ox + 1), k01, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + ox + 2), k02, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + ox + 0), k10, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + ox + 1), k11, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + ox + 2), k12, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row2 + ox + 0), k20, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row2 + ox + 1), k21, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row2 + ox + 2), k22, acc);
                _mm256_storeu_ps(out_ptr + ox, acc);
            }
            for (; ox < W; ++ox) {
                float s = 0;
                for (int ky = 0; ky < 3; ++ky) {
                    const float* in_row = in + (oy + ky) * in_stride;
                    for (int kx = 0; kx < 3; ++kx) s += in_row[ox + kx] * ker[ky * 3 + kx];
                }
                out_ptr[ox] = s;
            }
        }
        if (nt) _mm_sfence();
        return;
    }
#undef ST8

    // K >= 5
    constexpr int TILE_H = 16;
    constexpr int TILE_W = 128;
    for (int ty = 0; ty < H; ty += TILE_H) {
        const int h_end = (ty + TILE_H < H) ? (ty + TILE_H) : H;
        for (int tx = 0; tx < W; tx += TILE_W) {
            const int w_end = (tx + TILE_W < W) ? (tx + TILE_W) : W;

            int oy = ty;
            for (; oy <= h_end - 2; oy += 2) {
                float* out0 = out + (oy + 0) * W;
                float* out1 = out + (oy + 1) * W;
                const float* base0 = in + oy * in_stride;
                const float* base1 = base0 + in_stride;

                int ox = tx;
                for (; ox <= w_end - 16; ox += 16) {
                    __m256 a0_0 = _mm256_setzero_ps(), a0_1 = _mm256_setzero_ps();
                    __m256 a1_0 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps();

                    const float* in_row0 = base0;
                    const float* in_row1 = base1;
                    const float* kp = ker;
                    for (int ky = 0; ky < K; ++ky, in_row0 += in_stride, in_row1 += in_stride) {
                        for (int kx = 0; kx < K; ++kx, ++kp) {
                            __m256 kval = _mm256_set1_ps(*kp);
                            __m256 v0_0 = _mm256_loadu_ps(in_row0 + ox + kx + 0);
                            __m256 v0_1 = _mm256_loadu_ps(in_row0 + ox + kx + 8);
                            __m256 v1_0 = _mm256_loadu_ps(in_row1 + ox + kx + 0);
                            __m256 v1_1 = _mm256_loadu_ps(in_row1 + ox + kx + 8);

                            a0_0 = _mm256_fmadd_ps(v0_0, kval, a0_0);
                            a0_1 = _mm256_fmadd_ps(v0_1, kval, a0_1);
                            a1_0 = _mm256_fmadd_ps(v1_0, kval, a1_0);
                            a1_1 = _mm256_fmadd_ps(v1_1, kval, a1_1);
                        }
                    }
                    _mm256_storeu_ps(out0 + ox + 0, a0_0);
                    _mm256_storeu_ps(out0 + ox + 8, a0_1);
                    _mm256_storeu_ps(out1 + ox + 0, a1_0);
                    _mm256_storeu_ps(out1 + ox + 8, a1_1);
                }
                for (; ox <= w_end - 8; ox += 8) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    const float* in_row0 = base0;
                    const float* in_row1 = base1;
                    const float* kp = ker;
                    for (int ky = 0; ky < K; ++ky, in_row0 += in_stride, in_row1 += in_stride) {
                        for (int kx = 0; kx < K; ++kx, ++kp) {
                            __m256 kval = _mm256_set1_ps(*kp);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(in_row0 + ox + kx), kval, a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(in_row1 + ox + kx), kval, a1);
                        }
                    }
                    _mm256_storeu_ps(out0 + ox, a0);
                    _mm256_storeu_ps(out1 + ox, a1);
                }
                for (; ox < w_end; ++ox) {
                    for (int row = 0; row < 2; ++row) {
                        float s = 0;
                        for (int ky = 0; ky < K; ++ky) {
                            const float* in_row = in + (oy + row + ky) * in_stride;
                            for (int kx = 0; kx < K; ++kx) s += in_row[ox + kx] * ker[ky * K + kx];
                        }
                        out[(oy + row) * W + ox] = s;
                    }
                }
            }

            for (; oy < h_end; ++oy) {
                float* out_ptr = out + oy * W;
                const float* base = in + oy * in_stride;
                int ox = tx;
                for (; ox <= w_end - 8; ox += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    const float* in_row = base;
                    const float* kp = ker;
                    for (int ky = 0; ky < K; ++ky, in_row += in_stride) {
                        for (int kx = 0; kx < K; ++kx, ++kp) {
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(in_row + ox + kx), _mm256_set1_ps(*kp), acc);
                        }
                    }
                    _mm256_storeu_ps(out_ptr + ox, acc);
                }
                for (; ox < w_end; ++ox) {
                    float s = 0;
                    for (int ky = 0; ky < K; ++ky) {
                        const float* in_row = in + (oy + ky) * in_stride;
                        for (int kx = 0; kx < K; ++kx) s += in_row[ox + kx] * ker[ky * K + kx];
                    }
                    out_ptr[ox] = s;
                }
            }
        }
    }
}

void conv_optimized(const float* in, float* out, const float* ker,
                    int H, int W, int K) {
    if (__builtin_cpu_supports("avx512f")) {
        conv_optimized_512(in, out, ker, H, W, K);
        // conv_optimized_256(in, out, ker, H, W, K);
    } else {
        conv_optimized_256(in, out, ker, H, W, K);
    }
}
