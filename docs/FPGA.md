# SVD on an FPGA: Zynq-7020 track

Goal: a batched SVD kernel in the programmable logic of a Zynq-7020 (the ZYNQ MINI board,
XC7Z020-1CLG400) for 5G eigen-beamforming, checked by the same svdlab harness as the CPU and
GPU methods. The teaching exercise for a real 2×2 reference and input quantization is
[tutorial 6](tutorials/06-zynq-svd.md).

| Level | What runs | What it checks | Status |
| --- | --- | --- | --- |
| 0 | `fpga/jacobi_cordic` compiled by g++ with `ap_fixed` | fixed-point accuracy, no board | done (this page) |
| 1 | runner on the Cortex-A9 (`svdlab/remote.py`), methods `remote:<ip>/...` | CPU baseline on the board | runner ready, board not booted yet |
| 2 | the same C++ through Vitis HLS, AXI DMA | SVD/s, resident and end-to-end, PL resources | after 1 |
| 3 | real channels from the stand (OAI 2x2, P151Q 4x4) | precoding loss on measured H | with 2 |

## The workload

5G precodes every PRB (or subband) with the right singular vectors of its channel H
(Nrx x Ntx) every slot: 2000 slots/s at 30 kHz. At 100 MHz (273 PRB) that is 546,000 SVDs/s
per UE. The Cortex-A9 estimate (two cores, 667 MHz) is 70–100 thousand 4x4 SVDs/s, so on
this chip the PL is needed from 4x4 up.

`python -m svdlab mimo` scores an SVD by what precoding with its V costs:

| Metric | Meaning |
| --- | --- |
| `capacity_loss_db` | SNR penalty at which the ideal precoder reaches the rate the method's V gives, log2 det(I + ρ/k GᴴG), G = H V̂ₖ |
| `angle_deg` | largest angle between v̂ᵢ and vᵢ (phase ignored), streams above the noise and ≥ 10% from their neighbours |
| `sigma_err_db` | largest \|20 log10(ŝᵢ/sᵢ)\| over streams above the noise |

A case passes when the 99th percentile over the batch is ≤ 0.1 dB capacity loss and ≤ 1°
angle. Channel families: `iid`, `corr07`, `corr095` (Kronecker, exponential correlation),
`rician_k10`, `imbalance12` (12 dB spread of receive branch powers, as on our 2x2 UE).
Real channels: `--corpus file.npy` with an array (B, m, n).

```bash
python -m svdlab mimo numpy jc:18:s4 --sizes 4x4          # reference vs the 18-bit model
python -m svdlab mimo jc:20:s5 --sizes 8x8 --csv out.csv
```

## On the board

The board runs Debian 12 from the
[zynq_mini_boardfiles v2.0.0 release](https://github.com/Daxorinator/zynq_mini_boardfiles/releases/tag/v2.0.0)
(`zynqmini-debian12.img.zip`; user `zynq`, password `zynqmini`; eth0 by DHCP). The runner needs
only Python 3, NumPy and g++, which the image has:

```bash
ssh-copy-id zynq@<board-ip>                                   # once
python -m svdlab remote deploy zynq@<board-ip>                # copies svdlab/{remote,fixedpoint}.py, fpga/, ap_fixed headers
python -m svdlab remote info <board-ip>
python -m svdlab mimo remote:<board-ip>/numpy remote:<board-ip>/cpu:f32 remote:<board-ip>/cpu:f32:s4 --sizes 4x4,8x8
```

The board computes each batch `repeat` times and reports the median per matrix; for the C methods
only the kernel call is timed. The host scores the answers. `cpu:f32|f64` is the same one-sided
Jacobi written for a processor (sqrt and division): the number the PL kernel has to beat.
The runner uses one BLAS thread by default (`--threads 2` for both A9 cores).

## The kernel model

`fpga/jacobi_cordic/jacobi_cordic.hpp`: one-sided (Hestenes) Jacobi on complex columns with
CORDIC micro-rotations only (no division, no square root inside the sweeps):

1. vectoring on γ = aₚᴴa_q records direction bits; replaying them removes the phase of a_q and v_q;
2. the Jacobi angle comes as a half angle: vectoring on (x, y) gives r, vectoring on (x + r, y)
   gives the bits of θ with tan 2θ = 2|γ| / (β − α), |θ| ≤ π/4;
3. replaying those bits rotates every (aₚ, a_q) and (vₚ, v_q) row pair by θ.

The host (later the PS) scales H to ‖H‖_F = 1/2 and multiplies σ back. Storage is
`ap_fixed<W, 2>` (the BRAM word), the CORDIC and multiply-accumulate datapath has 6 guard bits.
Only V and σ leave the kernel; U = H V / σ is formed on the host when svdlab needs it.
`jc:dbl` is the same algorithm in double: it matches LAPACK to 1e-14.

## Results, 2026-12-09 (512 matrices per case, SNR 20 dB)

Worst case over the five channel families, 99th percentile
([sweep.csv](../results/fpga-model-20261209/sweep.csv),
[sweep_8x8_extra.csv](../results/fpga-model-20261209/sweep_8x8_extra.csv)):

| Model | 2x2 angle | 4x4 angle | 8x8 angle | Capacity loss, all sizes | Verdict |
| --- | --- | --- | --- | --- | --- |
| 24 bit, 6 sweeps | 0.07° | 0.09° | 0.11° | ≤ 0.0001 dB | all pass |
| 20 bit, 6 sweeps | 0.28° | 0.35° | 0.72° | ≤ 0.0001 dB | all pass |
| 20 bit, 5 sweeps | | | 0.82° | 0.0001 dB | 8x8 passes |
| 20 bit, 4 sweeps | | | 10.6° | 0.0001 dB | 8x8 fails: not converged |
| 18 bit, 4 sweeps | 0.43° | 0.62° | 10.7° | ≤ 0.0003 dB | 2x2, 4x4 pass |
| 18 bit, 6 sweeps | 0.49° | 0.71° | 2.7° | ≤ 0.0004 dB | 8x8 fails |
| 16 bit, 6 sweeps | 1.26° | 1.70° | 10.8° | ≤ 0.002 dB | fails on angle |
| 12 bit, 6 sweeps | 4.9° | 21° | 79° | ≤ 0.032 dB | fails on angle |
| 24 bit, no guard bits | | 0.63° | | 0.0002 dB | passes, 7x worse angle |

What follows from it:

- **4x4: 18-bit words, 4 sweeps.** 18 bits is the native B port of a DSP48E1 (25 x 18), and the
  24-bit datapath fits its A port, so every multiply is one DSP slice.
- **8x8: 20-bit words, 5 sweeps.**
- **The 1° angle limit decides the word length, not the 0.1 dB capacity limit:** even 12 bits
  loses only 0.03 dB of capacity. If capacity alone matters, 14 bits would do. The angle matters
  where V is reused: across subbands, for multi-user nulling, or fed back as a PMI.
- **Guard bits are required:** without them the truncation of every micro-rotation accumulates
  over the sweeps.

Not yet modelled: wider accumulators than the datapath, cycle counts, and the rounding of the
HLS `sqrt` core (σ only). Time per matrix printed by `mimo` is the C++ model on the host, not
the FPGA.

## HLS top (level 2, prepared)

`fpga/jacobi_cordic/hls/`: `top.cpp` (AXI-Stream in/out for an AXI DMA, AXI-Lite `count`, 4x4,
18-bit, 4 sweeps by default), `tb.cpp`, `run_hls.tcl` (csim + synthesis for xc7z020 at 150 MHz) and
`gen_tb.py`, which writes the test vectors from the svdlab model. `make host-csim` builds top +
testbench with plain g++ and host stand-ins for `hls_stream.h` / `ap_axi_sdata.h`: on 2026-12-09 it
matched the model bit for bit on 64 matrices. Not yet run in Vitis HLS; expected differences there:
σ uses a double `sqrt` in the model (an `hls::sqrt` core may differ in the last bit), and the
pragmas still need tuning for II and resources.
