// C entry point of the Jacobi-CORDIC model for svdlab (svdlab/fixedpoint.py builds it with g++).
//
// Compile-time parameters (-D...):
//   JC_M, JC_N  matrix size (rows, columns)
//   JC_ITERS    CORDIC micro-rotations per rotation
//   JC_SWEEPS   Jacobi sweeps (fixed: hardware has no convergence test)
//   JC_WORD     total bits of ap_fixed<JC_WORD, 2, AP_RND_CONV, AP_SAT>; leave out for double
//
// The caller scales every matrix to ||A||_F = 1/2 and multiplies sigma back.
#include "jacobi_cordic.hpp"

#ifndef JC_GUARD
#define JC_GUARD 6
#endif
#ifdef JC_WORD
#include <ap_fixed.h>
typedef ap_fixed<JC_WORD, 2, AP_RND_CONV, AP_SAT> num_t;              // BRAM word
typedef ap_fixed<JC_WORD + JC_GUARD, 2, AP_TRN, AP_SAT> calc_t;      // CORDIC / MAC datapath
#else
typedef double num_t;
typedef double calc_t;
#endif

extern "C" int jc_shape(int *m, int *n, int *iters, int *sweeps, int *word) {
    *m = JC_M; *n = JC_N; *iters = JC_ITERS; *sweeps = JC_SWEEPS;
#ifdef JC_WORD
    *word = JC_WORD;
#else
    *word = 0;
#endif
    return 0;
}

// a: batch x JC_M x JC_N complex as separate re/im arrays (row-major); sigma: batch x N;
// v: batch x JC_N x JC_N complex (row-major), A V = U diag(sigma).
extern "C" int jc_svd(const double *a_re, const double *a_im, int batch,
                      double *sigma, double *v_re, double *v_im) {
    const calc_t inv_gain = calc_t(jc::cordic_gain_inverse(JC_ITERS));
    for (int b = 0; b < batch; ++b) {
        jc::Cx<num_t> a[JC_M][JC_N], v[JC_N][JC_N];
        num_t s[JC_N];
        for (int i = 0; i < JC_M; ++i)
            for (int j = 0; j < JC_N; ++j) {
                a[i][j].re = num_t(a_re[(b * JC_M + i) * JC_N + j]);
                a[i][j].im = num_t(a_im[(b * JC_M + i) * JC_N + j]);
            }
        jc::jacobi_svd<num_t, calc_t, JC_M, JC_N, JC_ITERS, JC_SWEEPS>(a, s, v, inv_gain);
        for (int j = 0; j < JC_N; ++j) sigma[b * JC_N + j] = jc::to_double(s[j]);
        for (int i = 0; i < JC_N; ++i)
            for (int j = 0; j < JC_N; ++j) {
                v_re[(b * JC_N + i) * JC_N + j] = jc::to_double(v[i][j].re);
                v_im[(b * JC_N + i) * JC_N + j] = jc::to_double(v[i][j].im);
            }
    }
    return 0;
}
