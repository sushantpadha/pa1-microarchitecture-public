// conv_simd.cpp  STAGE 4: SIMD with AVX2 intrinsics
#include <immintrin.h>

#include "convolution.h"

// 128-bit Version
void conv_simd_128(const float* in, float* out, const float* ker, int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;
    for (int oy = 0; oy < H; ++oy) {
        float* out_ptr = out + oy * W;
        int ox = 0;
        for (; ox <= W - 4; ox += 4) {
            __m128 acc = _mm_setzero_ps();
            for (int ky = 0; ky < K; ++ky) {
                const float* in_row = in + (oy + ky) * in_stride;
                for (int kx = 0; kx < K; ++kx) {
                    __m128 kval = _mm_set1_ps(ker[ky * K + kx]);
                    __m128 inval = _mm_loadu_ps(in_row + ox + kx);
                    acc = _mm_fmadd_ps(inval, kval, acc);
                }
            }
            _mm_storeu_ps(out_ptr + ox, acc);
        }
        for (; ox < W; ++ox) {
            float s = 0.0f;
            for (int ky = 0; ky < K; ++ky) {
                const float* in_row = in + (oy + ky) * in_stride;
                for (int kx = 0; kx < K; ++kx) {
                    s += in_row[ox + kx] * ker[ky * K + kx];
                }
            }
            out_ptr[ox] = s;
        }
    }
}

// 256-bit (AVX2) Version
void conv_simd_256(const float* in, float* out, const float* ker, int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;
    for (int oy = 0; oy < H; ++oy) {
        float* out_ptr = out + oy * W;
        int ox = 0;
        for (; ox <= W - 8; ox += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int ky = 0; ky < K; ++ky) {
                const float* in_row = in + (oy + ky) * in_stride;
                for (int kx = 0; kx < K; ++kx) {
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(ker[ky * K + kx]), _mm256_loadu_ps(in_row + ox + kx), acc);
                }
            }
            _mm256_storeu_ps(out_ptr + ox, acc);
        }
        for (; ox < W; ++ox) {
            float s = 0.0f;
            for (int ky = 0; ky < K; ++ky) {
                const float* in_row = in + (oy + ky) * in_stride;
                for (int kx = 0; kx < K; ++kx) {
                    s += in_row[ox + kx] * ker[ky * K + kx];
                }
            }
            out_ptr[ox] = s;
        }
    }
}

// 512-bit (AVX-512) Version
__attribute__((target("avx512f,avx512dq")))
void conv_simd_512(const float* in, float* out, const float* ker, int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;
    for (int oy = 0; oy < H; ++oy) {
        float* out_ptr = out + oy * W;
        int ox = 0;
        for (; ox <= W - 16; ox += 16) {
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
        // handle remainder
        for (; ox <= W - 8; ox += 8) {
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
        for (; ox < W; ++ox) {
            float s = 0.0f;
            for (int ky = 0; ky < K; ++ky) {
                const float* in_row = in + (oy + ky) * in_stride;
                for (int kx = 0; kx < K; ++kx) {
                    s += in_row[ox + kx] * ker[ky * K + kx];
                }
            }
            out_ptr[ox] = s;
        }
    }
}

void conv_simd(const float* in, float* out, const float* ker,
               int H, int W, int K) {
    // we expose the best performing version (512 if available)
    if (__builtin_cpu_supports("avx512f")) {
        conv_simd_512(in, out, ker, H, W, K);
    } else {
        conv_simd_256(in, out, ker, H, W, K);
    }
}
