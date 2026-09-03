// conv_reorder.cpp  STAGE 1: LOOP REORDERING
// Hint: loops from outermost to innermost -> ky, kx, oy, ox.

#include "convolution.h"

void conv_reorder(const float* in, float* out, const float* ker,
                  int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;  // padded row stride

    // TODO: do we just keep (ky kx oy ox) order or try other orders?
    // for (int oy = 0; oy < H; ++oy)
    //     for (int ox = 0; ox < W; ++ox)
    //         out[oy * W + ox] = 0.0f;

    // for (int ky = 0; ky < K; ++ky) {
    //     for (int kx = 0; kx < K; ++kx) {
    //         const float kv = ker[ky * K + kx];
    //         for (int oy = 0; oy < H; ++oy) {
    //             const float* r = in + (oy + ky) * in_stride;
    //             float* o = out + oy * W;
    //             for (int ox = 0; ox < W; ++ox) {
    //                 o[ox] += r[ox + kx] * kv;
    //             }
    //         }
    //     }
    // }

    // oy ky kx ox seems better for locality
    for (int oy = 0; oy < H; ++oy) {
        // zero out inline
        for (int ox = 0; ox < W; ++ox) out[oy * W + ox] = 0.0f;
        
        for (int ky = 0; ky < K; ++ky) {
            const float* r = in + (oy + ky) * in_stride;
            float* o = out + oy * W;
            for (int kx = 0; kx < K; ++kx) {
                const float kv = ker[ky * K + kx];
                for (int ox = 0; ox < W; ++ox) {
                    o[ox] += r[ox + kx] * kv;
                }
            }
        }
    }
}
