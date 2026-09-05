// conv_optimized.cpp  STAGE 5: PUT IT ALL TOGETHER
// Hint: measure after every change. Not every "optimization" helps  let the numbers,
// not intuition, decide.

#include <immintrin.h>
#include "convolution.h"

void conv_optimized(const float* in, float* out, const float* ker,
                    int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;

    constexpr int TILE_H = 16;
    constexpr int TILE_W = 256; // Increased tile width for better unrolling

    for (int ty = 0; ty < H; ty += TILE_H) {
        const int h_end = (ty + TILE_H < H) ? (ty + TILE_H) : H;
        
        for (int tx = 0; tx < W; tx += TILE_W) {
            const int w_end = (tx + TILE_W < W) ? (tx + TILE_W) : W;

            for (int oy = ty; oy < h_end; ++oy) {
                float* out_ptr = out + oy * W;

                int ox = tx;
                // Unroll AVX-512 by 4 (processing 64 floats = 256 bytes per iteration)
                for (; ox <= w_end - 64; ox += 64) {
                    __m512 acc0 = _mm512_setzero_ps();
                    __m512 acc1 = _mm512_setzero_ps();
                    __m512 acc2 = _mm512_setzero_ps();
                    __m512 acc3 = _mm512_setzero_ps();
                    
                    for (int ky = 0; ky < K; ++ky) {
                        const float* in_row = in + (oy + ky) * in_stride;
                        for (int kx = 0; kx < K; ++kx) {
                            __m512 kval = _mm512_set1_ps(ker[ky * K + kx]);
                            
                            __m512 in0 = _mm512_loadu_ps(in_row + ox + kx + 0);
                            __m512 in1 = _mm512_loadu_ps(in_row + ox + kx + 16);
                            __m512 in2 = _mm512_loadu_ps(in_row + ox + kx + 32);
                            __m512 in3 = _mm512_loadu_ps(in_row + ox + kx + 48);
                            
                            acc0 = _mm512_fmadd_ps(in0, kval, acc0);
                            acc1 = _mm512_fmadd_ps(in1, kval, acc1);
                            acc2 = _mm512_fmadd_ps(in2, kval, acc2);
                            acc3 = _mm512_fmadd_ps(in3, kval, acc3);
                        }
                    }
                    _mm512_storeu_ps(out_ptr + ox + 0, acc0);
                    _mm512_storeu_ps(out_ptr + ox + 16, acc1);
                    _mm512_storeu_ps(out_ptr + ox + 32, acc2);
                    _mm512_storeu_ps(out_ptr + ox + 48, acc3);
                }
                
                // Fallback for remainder (16 elements at a time)
                for (; ox <= w_end - 16; ox += 16) {
                    __m512 acc = _mm512_setzero_ps();
                    for (int ky = 0; ky < K; ++ky) {
                        const float* in_row = in + (oy + ky) * in_stride;
                        for (int kx = 0; kx < K; ++kx) {
                            __m512 kval = _mm512_set1_ps(ker[ky * K + kx]);
                            __m512 inval = _mm512_loadu_ps(in_row + ox + kx);
                            acc = _mm512_fmadd_ps(inval, kval, acc);
                        }
                    }
                    _mm512_storeu_ps(out_ptr + ox, acc);
                }
                
                // Fallback for remainder (8 elements at a time)
                for (; ox < w_end; ox += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    for (int ky = 0; ky < K; ++ky) {
                        const float* in_row = in + (oy + ky) * in_stride;
                        for (int kx = 0; kx < K; ++kx) {
                            __m256 kval = _mm256_set1_ps(ker[ky * K + kx]);
                            __m256 inval = _mm256_loadu_ps(in_row + ox + kx);
                            acc = _mm256_fmadd_ps(inval, kval, acc);
                        }
                    }
                    _mm256_storeu_ps(out_ptr + ox, acc);
                }
            }
        }
    }
}
