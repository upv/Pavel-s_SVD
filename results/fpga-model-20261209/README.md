# FPGA Jacobi-CORDIC model sweep, 2026-12-09

Bit-accurate model (`fpga/jacobi_cordic`, g++ 13.3 with github.com/Xilinx/HLS_arbitrary_Precision_Types)
on a cloud x86 host, NumPy 2.5. 512 matrices per case, SNR 20 dB, seed 0, five channel families.
Summary and conclusions: [docs/FPGA.md](../../docs/FPGA.md).

    python -m svdlab mimo jc:dbl:s6 jc:24 jc:20 jc:18 jc:16 jc:14 jc:12 jc:18:s4 jc:18:s5 jc:18:s8 jc:16:s4 \
        --sizes 2x2,4x4,8x8 --batch 512 --csv sweep.csv
    python -m svdlab mimo jc:20:s4 jc:20:s5 jc:19:s6 --sizes 8x8 --batch 512 --csv sweep_8x8_extra.csv

`host_us_per_matrix` is the C++ model on that host (first case of each method includes the g++ build).
