// Vitis HLS top for the Zynq-7020: a stream of 4x4 complex matrices in, sigma and V out.
//
// AXI-Stream of 32-bit words (one ap_fixed<18,2> value sign-extended per word, re then im,
// row-major), fed by an AXI DMA from DDR through HP0. Per matrix: in 2*M*N words,
// out N + 2*N*N words. The PS scales every matrix to ||A||_F = 1/2 (as svdlab/fixedpoint.py does).
// `count` (AXI-Lite) is the number of matrices in the batch.
#include <ap_axi_sdata.h>
#include <hls_stream.h>
#include "../jacobi_cordic.hpp"

#ifndef TOP_M
#define TOP_M 4
#endif
#ifndef TOP_N
#define TOP_N 4
#endif
#ifndef TOP_WORD
#define TOP_WORD 18
#endif
#ifndef TOP_SWEEPS
#define TOP_SWEEPS 4
#endif
#define TOP_GUARD 6
#define TOP_ITERS TOP_WORD

typedef ap_fixed<TOP_WORD, 2, AP_RND_CONV, AP_SAT> num_t;
typedef ap_fixed<TOP_WORD + TOP_GUARD, 2, AP_TRN, AP_SAT> calc_t;
typedef ap_axis<32, 0, 0, 0> word_t;

static num_t from_word(const word_t &w) {
    num_t x;
    x.range() = w.data.range(TOP_WORD - 1, 0);
    return x;
}

static word_t to_word(const num_t &x, bool last) {
    word_t w;
    w.data = ap_int<32>(ap_int<TOP_WORD>(x.range()));
    w.keep = -1; w.strb = -1;
    w.last = last;
    return w;
}

void svd_top(hls::stream<word_t> &in, hls::stream<word_t> &out, int count) {
#pragma HLS INTERFACE axis port=in
#pragma HLS INTERFACE axis port=out
#pragma HLS INTERFACE s_axilite port=count
#pragma HLS INTERFACE s_axilite port=return
    // 1/K for >= 18 micro-rotations, as a constant (no math at run time); equals the model's value
    // after rounding to calc_t.
    const calc_t inv_gain = calc_t(0.6072529350088812561694);
    for (int b = 0; b < count; ++b) {
        jc::Cx<num_t> a[TOP_M][TOP_N], v[TOP_N][TOP_N];
        num_t s[TOP_N];
#pragma HLS ARRAY_PARTITION variable=a complete dim=1
#pragma HLS ARRAY_PARTITION variable=v complete dim=1
        for (int i = 0; i < TOP_M; ++i)
            for (int j = 0; j < TOP_N; ++j) {
#pragma HLS PIPELINE II=2
                a[i][j].re = from_word(in.read());
                a[i][j].im = from_word(in.read());
            }
        jc::jacobi_svd<num_t, calc_t, TOP_M, TOP_N, TOP_ITERS, TOP_SWEEPS>(a, s, v, inv_gain);
        for (int j = 0; j < TOP_N; ++j) out.write(to_word(s[j], false));
        for (int i = 0; i < TOP_N; ++i)
            for (int j = 0; j < TOP_N; ++j) {
#pragma HLS PIPELINE II=2
                bool last = (b == count - 1) && (i == TOP_N - 1) && (j == TOP_N - 1);
                out.write(to_word(v[i][j].re, false));
                out.write(to_word(v[i][j].im, last));
            }
    }
}
