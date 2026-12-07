# Ascend 310B — SVD on the NPU, 7 December 2026

Measured on an Orange Pi AIpro: Ascend 310B1, npu-smi 25.2.0, CANN toolkit 8.0.0,
Python 3.9.2, torch 2.1.0 with torch_npu 2.1.0.post2. All runs float32, host timings
taken on the same board, so NPU and CPU numbers are comparable.

## What the device is good at

Only matmul is worth placing on the NPU. Factorizations have no Ascend kernel and run on
the host, where the extra transfers make them slower than simply staying on the CPU.

| op, m × n | 512 × 256 | 1024 × 512 | 2048 × 512 |
| --- | --- | --- | --- |
| matmul, NPU | 0.1 ms | 0.3 ms | 1.3 ms |
| matmul, CPU | 2.6 ms | 15.7 ms | 30.3 ms |
| `linalg.svd`, NPU | 51 ms | 671 ms | 1382 ms |
| `linalg.svd`, CPU | 44 ms | 477 ms | 577 ms |
| `linalg.qr`, NPU | 19 ms | 260 ms | 580 ms |
| `linalg.qr`, CPU | 14 ms | 103 ms | 189 ms |

Matmul is 20–25× faster on the device; QR and SVD are 1.2–3× slower than the host and lose
further ground as the problem grows. So `--device npu:0` with a factorization-based
algorithm measures the host plus copies, not the NPU.

## Two torch_npu defects that corrupt results silently

Both were found while bringing `randomized_cholqr` up on this board. Neither raises.

1. **`torch.linalg.svd` returns zero-filled singular vectors.** Singular values match the
   host to ~1e-6 and the shapes are correct, but `U` and `Vh` come back as exact zeros
   (`U.abs().max()` is `0.0`), so `(U * S) @ Vh` has relative error 1.0 against the input.
   Reproduced for 2048 × 80 and 80 × 2048. Plausible singular values hide this, so any SVD
   whose vectors are used must be computed on the host; `host_svd` does that explicitly.
2. **Mixing a device operand with a host operand segfaults the process** instead of raising
   a device-mismatch error. Every operand of an expression must be on one device.

`linalg.solve_triangular` with the unknown on the right agrees with the host to 1.4e-07, so
the orthogonalization itself stays on the device.

A float32 Gram matrix is also a hazard rather than a defect: on a low-rank input with a
decaying spectrum, an on-device float32 Cholesky of `Yᴴ Y` fails outright (leading minor of
order 70 of 80 not positive definite). `host_cholesky` keeps the ℓ × ℓ factorization on the
host in float64 and escalates a diagonal shift until it is definite.

## randomized_cholqr

The algorithm keeps every O(m·n·ℓ) product in matmul on the device and offloads only the
ℓ-sized factorizations. Rank 64, oversample 16, one power iteration, on low-rank inputs with
a 1% noise floor:

| m × n | NPU, warm | same algorithm, host | full `linalg.svd`, host | relative error | best possible |
| --- | --- | --- | --- | --- | --- |
| 2048 × 512 | 22 ms | 59 ms | 599 ms | 9.19e-03 | 9.19e-03 |
| 4096 × 1024 | 44 ms | 188 ms | 4.6 s | 9.65e-03 | 9.65e-03 |
| 8192 × 2048 | 126 ms | 659 ms | 28.5 s | 9.81e-03 | 9.81e-03 |

Accuracy is the full accuracy of the sketch: the residual equals the best possible rank-64
truncation and the singular values agree with the host to ~1e-5. Against the full host SVD
the speedup reaches 230×, but most of that belongs to the randomized algorithm. The device's
own contribution is the algorithm-versus-algorithm column: **2.7× at 2048 × 512 rising to
5.2× at 8192 × 2048**. Quote that number.

Two costs do not appear in the table. The first call on a new tensor shape pays Ascend
kernel compilation: ~34 s for the first shape in a process and ~2.4 s for each later one.
Timings must exclude it, and a deployment should keep shapes fixed. The Cholesky-QR also
squares the condition number, which costs a few digits of residual against the QR-based
`randomized` — 1.4e-12 versus 1e-12 on the float64 test input — and needs the second
(CholeskyQR2) pass to recover orthogonality.

## Rerun

```bash
python -m svdbench --config configs/ascend.json --device npu:0 \
    --allow-unverified-npu --output results/ascend.jsonl
```

The same config on the board's CPU is the baseline worth comparing against. The algorithm is
not NPU-specific: on a DGX Spark CPU the same config gives `randomized_cholqr` 51 ms against
`randomized` 65 ms at 8192 x 2048, because it replaces three QR calls per power iteration
with matmuls.
