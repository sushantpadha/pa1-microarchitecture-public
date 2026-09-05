// conv_unroll.cpp  STAGE 2: LOOP UNROLLING
#include "convolution.h"

void conv_unroll(const float* in, float* out, const float* ker,
                 int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;

    for (int oy = 0; oy < H; ++oy) {
        float* out_ptr = out + oy * W;

        // Unroll ox by 8
        for (int ox = 0; ox < W; ox += 8) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;

            for (int ky = 0; ky < K; ++ky) {
                const float* in_row = in + (oy + ky) * in_stride;
                for (int kx = 0; kx < K; ++kx) {
                    float k_val = ker[ky * K + kx];
                    const float* in_ptr = in_row + ox + kx;
                    
                    s0 += in_ptr[0] * k_val;
                    s1 += in_ptr[1] * k_val;
                    s2 += in_ptr[2] * k_val;
                    s3 += in_ptr[3] * k_val;
                    s4 += in_ptr[4] * k_val;
                    s5 += in_ptr[5] * k_val;
                    s6 += in_ptr[6] * k_val;
                    s7 += in_ptr[7] * k_val;
                }
            }

            out_ptr[ox + 0] = s0;
            out_ptr[ox + 1] = s1;
            out_ptr[ox + 2] = s2;
            out_ptr[ox + 3] = s3;
            out_ptr[ox + 4] = s4;
            out_ptr[ox + 5] = s5;
            out_ptr[ox + 6] = s6;
            out_ptr[ox + 7] = s7;
        }
    }
}
