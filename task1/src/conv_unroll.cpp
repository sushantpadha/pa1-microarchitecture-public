// conv_unroll.cpp  STAGE 2: LOOP UNROLLING
#include "convolution.h"

void conv_unroll(const float* in, float* out, const float* ker,
                 int H, int W, int K) {
    const int p = K / 2;
    const int in_stride = W + 2 * p;

    for (int oy = 0; oy < H; ++oy) {
        float* out_ptr = out + oy * W;

        int ox = 0;
        for (; ox + 16 <= W; ox += 16) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            float s8 = 0, s9 = 0, sa = 0, sb = 0, sc = 0, sd = 0, se = 0, sf = 0;

            for (int ky = 0; ky < K; ++ky) {
                const float* in_row = in + (oy + ky) * in_stride;
                for (int kx = 0; kx < K; ++kx) {
                    float k_val = ker[ky * K + kx];
                    const float* in_ptr = in_row + ox + kx;

                    s0 += in_ptr[0]  * k_val;  s1 += in_ptr[1]  * k_val;
                    s2 += in_ptr[2]  * k_val;  s3 += in_ptr[3]  * k_val;
                    s4 += in_ptr[4]  * k_val;  s5 += in_ptr[5]  * k_val;
                    s6 += in_ptr[6]  * k_val;  s7 += in_ptr[7]  * k_val;
                    s8 += in_ptr[8]  * k_val;  s9 += in_ptr[9]  * k_val;
                    sa += in_ptr[10] * k_val;  sb += in_ptr[11] * k_val;
                    sc += in_ptr[12] * k_val;  sd += in_ptr[13] * k_val;
                    se += in_ptr[14] * k_val;  sf += in_ptr[15] * k_val;
                }
            }

            out_ptr[ox + 0]  = s0;  out_ptr[ox + 1]  = s1;
            out_ptr[ox + 2]  = s2;  out_ptr[ox + 3]  = s3;
            out_ptr[ox + 4]  = s4;  out_ptr[ox + 5]  = s5;
            out_ptr[ox + 6]  = s6;  out_ptr[ox + 7]  = s7;
            out_ptr[ox + 8]  = s8;  out_ptr[ox + 9]  = s9;
            out_ptr[ox + 10] = sa;  out_ptr[ox + 11] = sb;
            out_ptr[ox + 12] = sc;  out_ptr[ox + 13] = sd;
            out_ptr[ox + 14] = se;  out_ptr[ox + 15] = sf;
        }

        for (; ox < W; ++ox) {
            float s = 0;
            for (int ky = 0; ky < K; ++ky) {
                const float* in_row = in + (oy + ky) * in_stride;
                for (int kx = 0; kx < K; ++kx)
                    s += in_row[ox + kx] * ker[ky * K + kx];
            }
            out_ptr[ox] = s;
        }
    }
}
