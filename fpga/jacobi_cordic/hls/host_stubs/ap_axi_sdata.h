// Minimal host stand-in for Vitis HLS ap_axis (data, keep, strb, last only).
#pragma once
#include <ap_int.h>
template <int D, int U, int TI, int TD> struct ap_axis {
    ap_int<D> data;
    ap_uint<(D + 7) / 8> keep, strb;
    ap_uint<1> last;
};
