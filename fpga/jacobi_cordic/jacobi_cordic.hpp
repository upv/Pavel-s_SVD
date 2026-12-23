// One-sided (Hestenes) Jacobi SVD of a small complex matrix with CORDIC rotations.
//
// Written in the subset of C++ that Vitis HLS synthesizes (fixed loop bounds, no heap, no
// recursion) and templated on the number type, so the same source is
//   * a reference model with T = double,
//   * a bit-accurate model of the hardware with T = ap_fixed<W, I, ...>, compiled by g++
//     with the open-source headers (github.com/Xilinx/HLS_arbitrary_Precision_Types),
//   * the HLS top function for the Zynq-7020 PL.
//
// Input:  A (M x N, complex), already scaled so that ||A||_F = 1/2 (the host or the PS divides
//         by the Frobenius norm and multiplies sigma back). Every entry of A V then stays below
//         1/2 and the CORDIC gain K = 1.647 still fits in (-2, 2): two integer bits (sign + guard).
// Output: sigma (N, descending) and V (N x N, unitary) with A V = U diag(sigma). U is not formed:
//         a transmit precoder needs V and sigma only. U = A V / sigma when it is needed.
//
// Every rotation is done by CORDIC micro-rotations (shift and add), with no division:
//   1. phase removal: vectoring on gamma = a_i^H a_j records the direction bits that rotate gamma
//      onto the real axis; the same bits rotate every element of a_j and v_j by -arg(gamma);
//   2. the real Jacobi angle theta with tan(2 theta) = 2|gamma| / (beta - alpha), |theta| <= pi/4,
//      is found as a half angle: vectoring on (x, y) gives r = hypot(x, y); vectoring on (x + r, y)
//      gives the direction bits of theta;
//   3. every row pair (a_i[k], a_j[k]) and (v_i[k], v_j[k]) is rotated by +theta with those bits.
// The CORDIC gain is removed by one multiply with 1/K per rotated value.
#pragma once
#include <cmath>

namespace jc {

constexpr int MAX_ITERS = 40;

// No angle register exists: the direction bits of one vectoring are replayed on other vectors.
inline double cordic_gain_inverse(int iters) {
    double k = 1.0;
    for (int i = 0; i < iters; ++i) k *= 1.0 / std::sqrt(1.0 + std::ldexp(1.0, -2 * i));
    return k;
}

// Arithmetic shift: exact power-of-two scaling for double, a wire shift (with the type's
// quantization of the dropped bits) for ap_fixed.
template <typename T>
inline T shift_right(const T &x, int k) { return x >> k; }

inline double shift_right(const double &x, int k) { return std::ldexp(x, -k); }

template <typename T>
inline double to_double(const T &x) { return x.to_double(); }
inline double to_double(const double &x) { return x; }

// Vectoring: rotate (x, y) onto the positive x axis. Records the quadrant fix and the
// direction bits; returns K * hypot(x, y) in x.
template <typename T, int ITERS>
struct Directions {
    signed char quadrant;            // 0: none, +1: rotated by +pi/2, -1: rotated by -pi/2
    signed char d[ITERS];            // +1 / -1 per micro-rotation
};

template <typename T, int ITERS>
inline void vectoring(T &x, T &y, Directions<T, ITERS> &dir) {
    dir.quadrant = 0;
    if (x < T(0)) {                  // bring into the right half plane
        T t = x;
        if (y >= T(0)) { x = y; y = -t; dir.quadrant = -1; }   // rotate by -pi/2
        else           { x = -y; y = t; dir.quadrant = +1; }   // rotate by +pi/2
    }
    for (int k = 0; k < ITERS; ++k) {
#pragma HLS PIPELINE II=1
        signed char d = (y > T(0)) ? -1 : +1;
        T xs = shift_right(x, k), ys = shift_right(y, k);
        T xn = (d > 0) ? T(x - ys) : T(x + ys);
        T yn = (d > 0) ? T(y + xs) : T(y - xs);
        x = xn; y = yn;
        dir.d[k] = d;
    }
}

// Apply the recorded rotation (sign = +1) or its inverse (sign = -1) to (x, y); the CORDIC gain K
// is left in, the caller multiplies by 1/K.
template <typename T, int ITERS>
inline void rotate(T &x, T &y, const Directions<T, ITERS> &dir, int sign) {
    if (sign > 0 && dir.quadrant != 0) {
        T t = x;
        if (dir.quadrant < 0) { x = y; y = -t; } else { x = -y; y = t; }
    }
    for (int k = 0; k < ITERS; ++k) {
#pragma HLS PIPELINE II=1
        // 2-D rotations commute, so the inverse is the same micro-rotations with negated bits.
        int d = sign > 0 ? int(dir.d[k]) : -int(dir.d[k]);
        T xs = shift_right(x, k), ys = shift_right(y, k);
        T xn = (d > 0) ? T(x - ys) : T(x + ys);
        T yn = (d > 0) ? T(y + xs) : T(y - xs);
        x = xn; y = yn;
    }
    if (sign < 0 && dir.quadrant != 0) {
        T t = x;
        if (dir.quadrant < 0) { x = -y; y = t; } else { x = y; y = -t; }
    }
}

template <typename T>
struct Cx { T re, im; };

// Fixed-point square root of a value in [0, 1]; a correctly rounded sqrt core in hardware.
template <typename T>
inline T sqrt_unit(const T &x) { return T(std::sqrt(to_double(x))); }

// Rotate the complex pairs or real pairs of storage values through the wider CORDIC datapath C
// and round back to the storage type T after removing the gain.
template <typename T, typename C, int ITERS>
inline void rotate_pair(T &x, T &y, const Directions<C, ITERS> &dir, int sign, const C &inv_gain) {
    C cx = C(x), cy = C(y);
    rotate<C, ITERS>(cx, cy, dir, sign);
    x = T(C(cx * inv_gain));
    y = T(C(cy * inv_gain));
}

// T: storage of A and V (the BRAM word). C: CORDIC and accumulator datapath, T plus guard bits;
// without guard bits the truncation of every micro-rotation accumulates over the sweeps.
template <typename T, typename C, int M, int N, int ITERS, int SWEEPS>
void jacobi_svd(Cx<T> a[M][N], T sigma[N], Cx<T> v[N][N], const C inv_gain) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) { v[i][j].re = T(i == j ? 1.0 : 0.0); v[i][j].im = T(0); }

    for (int sweep = 0; sweep < SWEEPS; ++sweep) {
        for (int p = 0; p < N - 1; ++p) {
            for (int q = p + 1; q < N; ++q) {
                // Column norms and the inner product gamma = a_p^H a_q (DSP multiply-accumulate).
                C alpha = C(0), beta = C(0), gr = C(0), gi = C(0);
                for (int k = 0; k < M; ++k) {
#pragma HLS PIPELINE II=1
                    C pr = C(a[k][p].re), pi = C(a[k][p].im), qr = C(a[k][q].re), qi = C(a[k][q].im);
                    alpha += C(pr * pr) + C(pi * pi);
                    beta  += C(qr * qr) + C(qi * qi);
                    gr += C(pr * qr) + C(pi * qi);
                    gi += C(pr * qi) - C(pi * qr);
                }
                if (gr == C(0) && gi == C(0)) continue;

                // 1. Phase removal: a_q, v_q *= exp(-j arg(gamma)).
                Directions<C, ITERS> phase;
                C gmag = gr, gtmp = gi;
                vectoring<C, ITERS>(gmag, gtmp, phase);
                gmag = C(gmag * inv_gain);                       // |gamma|
                for (int k = 0; k < M; ++k) rotate_pair<T, C, ITERS>(a[k][q].re, a[k][q].im, phase, +1, inv_gain);
                for (int k = 0; k < N; ++k) rotate_pair<T, C, ITERS>(v[k][q].re, v[k][q].im, phase, +1, inv_gain);

                // 2. Jacobi angle: tan(2 theta) = 2|gamma| / (beta - alpha), |theta| <= pi/4,
                //    as the half angle of (x, y) = ((beta - alpha)/2, |gamma|) with signs folded.
                C diff = C(beta - alpha);
                C x = shift_right(diff < C(0) ? C(-diff) : diff, 1);
                C y = diff < C(0) ? C(-gmag) : gmag;
                Directions<C, ITERS> unused, theta;
                C rx = x, ry = y;
                vectoring<C, ITERS>(rx, ry, unused);
                C r = C(rx * inv_gain);
                C hx = C(x + r), hy = y;
                vectoring<C, ITERS>(hx, hy, theta);            // direction bits of -theta

                // 3. Rotate (a_p, a_q) and (v_p, v_q) by +theta: x' = c x - s y, y' = s x + c y.
                for (int k = 0; k < M; ++k) {
                    rotate_pair<T, C, ITERS>(a[k][p].re, a[k][q].re, theta, -1, inv_gain);
                    rotate_pair<T, C, ITERS>(a[k][p].im, a[k][q].im, theta, -1, inv_gain);
                }
                for (int k = 0; k < N; ++k) {
                    rotate_pair<T, C, ITERS>(v[k][p].re, v[k][q].re, theta, -1, inv_gain);
                    rotate_pair<T, C, ITERS>(v[k][p].im, v[k][q].im, theta, -1, inv_gain);
                }
            }
        }
    }

    // sigma_j = ||a_j||, then a sorting network (selection sort here) on sigma with V columns.
    for (int j = 0; j < N; ++j) {
        C s2 = C(0);
        for (int k = 0; k < M; ++k) {
            C re = C(a[k][j].re), im = C(a[k][j].im);
            s2 += C(re * re) + C(im * im);
        }
        sigma[j] = T(sqrt_unit(s2));
    }
    for (int i = 0; i < N - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < N; ++j) if (sigma[j] > sigma[best]) best = j;
        if (best != i) {
            T t = sigma[i]; sigma[i] = sigma[best]; sigma[best] = t;
            for (int k = 0; k < N; ++k) { Cx<T> c = v[k][i]; v[k][i] = v[k][best]; v[k][best] = c; }
        }
    }
}

}  // namespace jc
