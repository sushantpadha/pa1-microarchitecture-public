// conv_tile.cpp  STAGE 3: CACHE TILING
#include "convolution.h"

void conv_tile(const float* in, float* out, const float* ker,
               int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;

    constexpr int TILE_H = 4;
    constexpr int TILE_W = 512;

    // tile_y tile_x oy ox ky kx  -- naive per-pixel accumulate, blocked
    for (int ty = 0; ty < H; ty += TILE_H) {
        const int h_end = (ty + TILE_H < H) ? (ty + TILE_H) : H;

        for (int tx = 0; tx < W; tx += TILE_W) {
            const int w_end = (tx + TILE_W < W) ? (tx + TILE_W) : W;

            for (int oy = ty; oy < h_end; ++oy) {
                for (int ox = tx; ox < w_end; ++ox) {
                    float acc = 0.0f;
                    for (int ky = 0; ky < K; ++ky) {
                        const float* in_row = in + (oy + ky) * in_stride + ox;
                        const float* k_row = ker + ky * K;
                        for (int kx = 0; kx < K; ++kx) {
                            acc += in_row[kx] * k_row[kx];
                        }
                    }
                    out[oy * W + ox] = acc;
                }
            }
        }
    }
}
