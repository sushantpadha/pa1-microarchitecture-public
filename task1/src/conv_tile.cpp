// conv_tile.cpp  STAGE 3: CACHE TILING

#include "convolution.h"

void conv_tile(const float* in, float* out, const float* ker,
               int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;

    // Tile dimensions tuned for L1D Cache (48KB)
    constexpr int TILE_H = 16;
    constexpr int TILE_W = 256;

    for (int ty = 0; ty < H; ty += TILE_H) {
        const int h_end = (ty + TILE_H < H) ? (ty + TILE_H) : H;
        
        for (int tx = 0; tx < W; tx += TILE_W) {
            const int w_end = (tx + TILE_W < W) ? (tx + TILE_W) : W;

            for (int oy = ty; oy < h_end; ++oy) {
                float* out_ptr = out + oy * W;

                // Initialize the block of `out` we are about to compute
                for (int ox = tx; ox < w_end; ++ox) {
                    out_ptr[ox] = 0.0f;
                }

                for (int ky = 0; ky < K; ++ky) {
                    const float* in_row = in + (oy + ky) * in_stride;
                    for (int kx = 0; kx < K; ++kx) {
                        float k_val = ker[ky * K + kx];
                        
                        for (int ox = tx; ox < w_end; ++ox) {
                            out_ptr[ox] += in_row[ox + kx] * k_val;
                        }
                    }
                }
            }
        }
    }
}
