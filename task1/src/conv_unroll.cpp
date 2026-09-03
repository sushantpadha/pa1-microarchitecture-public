// conv_unroll.cpp  STAGE 2: LOOP UNROLLING
#include "convolution.h"

void conv_unroll(const float* in, float* out, const float* ker,
                 int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;

    // ! using ky kx oy ox
    // for (int oy = 0; oy < H; ++oy)
    //     for (int ox = 0; ox < W; ++ox)
    //         out[oy * W + ox] = 0.0f;
    // for (int ky = 0; ky < K; ++ky) {
    //     for (int kx = 0; kx < K; ++kx) {
    //         const float kv = ker[ky * K + kx];
    //         for (int oy = 0; oy < H; ++oy) {
    //             const float* r = in + (oy + ky) * in_stride;
    //             float* o = out + oy * W;
    //             for (int ox = 0; ox < W; ox += 4) { // guaranteed 8-wide float aligned
    //                 o[ox + 0] += r[ox + kx + 0] * kv;
    //                 o[ox + 1] += r[ox + kx + 1] * kv;
    //                 o[ox + 2] += r[ox + kx + 2] * kv;
    //                 o[ox + 3] += r[ox + kx + 3] * kv;
    //             }
    //         }
    //     }
    // }

    // ! using oy ky kx ox
    for (int oy = 0; oy < H; ++oy) {
        // zero inline
        for (int ox = 0; ox < W; ++ox) out[oy * W + ox] = 0.0f;

        for (int ky = 0; ky < K; ++ky) {
            float* o = out + oy * W;
            const float* r = in + (oy + ky) * in_stride;
            for (int kx = 0; kx < K; ++kx) {
                const float kv = ker[ky * K + kx];
                for (int ox = 0; ox < W; ox += 4) { // guaranteed 8-wide float aligned
                    o[ox + 0] += r[ox + kx + 0] * kv;
                    o[ox + 1] += r[ox + kx + 1] * kv;
                    o[ox + 2] += r[ox + kx + 2] * kv;
                    o[ox + 3] += r[ox + kx + 3] * kv;
                }
            }
        }
    }
}
