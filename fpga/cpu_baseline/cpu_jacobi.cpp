// CPU baseline for the board: the same one-sided (Hestenes) Jacobi as the FPGA kernel, written the
// ordinary way for a processor (square roots and divisions, float or double, fixed sweeps).
// This is what the Cortex-A9 would run instead of the PL, so its time per matrix is the number
// the PL kernel has to beat. Same C entry point as fpga/jacobi_cordic/model.cpp.
//
//   -DJC_M=4 -DJC_N=4 -DJC_SWEEPS=6 [-DCJ_FLOAT]
#include <cmath>
#include <complex>

#ifdef CJ_FLOAT
typedef float real_t;
#else
typedef double real_t;
#endif
typedef std::complex<real_t> cx;

extern "C" int jc_shape(int *m, int *n, int *iters, int *sweeps, int *word) {
    *m = JC_M; *n = JC_N; *iters = 0; *sweeps = JC_SWEEPS;
#ifdef CJ_FLOAT
    *word = -32;
#else
    *word = -64;
#endif
    return 0;
}

static void jacobi(cx a[JC_M][JC_N], real_t sigma[JC_N], cx v[JC_N][JC_N]) {
    for (int i = 0; i < JC_N; ++i)
        for (int j = 0; j < JC_N; ++j) v[i][j] = cx(i == j ? 1 : 0, 0);
    for (int sweep = 0; sweep < JC_SWEEPS; ++sweep)
        for (int p = 0; p < JC_N - 1; ++p)
            for (int q = p + 1; q < JC_N; ++q) {
                real_t alpha = 0, beta = 0;
                cx gamma = 0;
                for (int k = 0; k < JC_M; ++k) {
                    alpha += std::norm(a[k][p]);
                    beta += std::norm(a[k][q]);
                    gamma += std::conj(a[k][p]) * a[k][q];
                }
                real_t g = std::abs(gamma);
                if (g == 0) continue;
                cx phase = gamma / g;                       // a_q *= conj(phase) makes gamma real
                real_t zeta = (beta - alpha) / (2 * g);
                real_t t = (zeta >= 0 ? 1 : -1) / (std::fabs(zeta) + std::sqrt(1 + zeta * zeta));
                real_t c = 1 / std::sqrt(1 + t * t), s = c * t;
                cx sp = s * phase;                         // folds the phase into the rotation
                for (int k = 0; k < JC_M; ++k) {
                    cx x = a[k][p], y = a[k][q];
                    a[k][p] = c * x - std::conj(sp) * y;
                    a[k][q] = sp * x + c * y;
                }
                for (int k = 0; k < JC_N; ++k) {
                    cx x = v[k][p], y = v[k][q];
                    v[k][p] = c * x - std::conj(sp) * y;
                    v[k][q] = sp * x + c * y;
                }
            }
    for (int j = 0; j < JC_N; ++j) {
        real_t s2 = 0;
        for (int k = 0; k < JC_M; ++k) s2 += std::norm(a[k][j]);
        sigma[j] = std::sqrt(s2);
    }
    for (int i = 0; i < JC_N - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < JC_N; ++j) if (sigma[j] > sigma[best]) best = j;
        if (best != i) {
            real_t t = sigma[i]; sigma[i] = sigma[best]; sigma[best] = t;
            for (int k = 0; k < JC_N; ++k) { cx c = v[k][i]; v[k][i] = v[k][best]; v[k][best] = c; }
        }
    }
}

extern "C" int jc_svd(const double *a_re, const double *a_im, int batch,
                      double *sigma, double *v_re, double *v_im) {
    for (int b = 0; b < batch; ++b) {
        cx a[JC_M][JC_N], v[JC_N][JC_N];
        real_t s[JC_N];
        for (int i = 0; i < JC_M; ++i)
            for (int j = 0; j < JC_N; ++j)
                a[i][j] = cx(real_t(a_re[(b * JC_M + i) * JC_N + j]), real_t(a_im[(b * JC_M + i) * JC_N + j]));
        jacobi(a, s, v);
        for (int j = 0; j < JC_N; ++j) sigma[b * JC_N + j] = s[j];
        for (int i = 0; i < JC_N; ++i)
            for (int j = 0; j < JC_N; ++j) {
                v_re[(b * JC_N + i) * JC_N + j] = v[i][j].real();
                v_im[(b * JC_N + i) * JC_N + j] = v[i][j].imag();
            }
    }
    return 0;
}
