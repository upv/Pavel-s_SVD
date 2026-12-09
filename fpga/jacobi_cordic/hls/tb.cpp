// C simulation testbench: compares svd_top with the svdlab model on random 4x4 matrices.
// Vitis HLS runs it for csim and cosim; it reads tb_in.txt / tb_ref.txt written by gen_tb.py.
#include <cstdio>
#include <cmath>
#include <ap_axi_sdata.h>
#include <hls_stream.h>
typedef ap_axis<32, 0, 0, 0> word_t;
void svd_top(hls::stream<word_t> &in, hls::stream<word_t> &out, int count);

int main() {
    FILE *fi = fopen("tb_in.txt", "r"), *fr = fopen("tb_ref.txt", "r");
    if (!fi || !fr) { printf("missing tb_in.txt / tb_ref.txt (run gen_tb.py)\n"); return 2; }
    int count, nin, nout;
    if (fscanf(fi, "%d %d %d", &count, &nin, &nout) != 3) return 2;
    hls::stream<word_t> in, out;
    for (int k = 0; k < count * nin; ++k) {
        int x; if (fscanf(fi, "%d", &x) != 1) return 2;
        word_t w; w.data = x; w.keep = -1; w.strb = -1; w.last = 0; in.write(w);
    }
    svd_top(in, out, count);
    int mismatches = 0;
    for (int k = 0; k < count * nout; ++k) {
        int ref; if (fscanf(fr, "%d", &ref) != 1) return 2;
        int got = out.read().data.to_int();
        if (got != ref && ++mismatches <= 5) printf("word %d: got %d, model %d\n", k, got, ref);
    }
    printf("%d matrices, %d mismatching words\n", count, mismatches);
    return mismatches != 0;
}
