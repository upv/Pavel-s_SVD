# Build toward an SVD accelerator on Zynq-7020

The first milestone is available now: a real 2x2 SVD reference written from a
Jacobi column rotation and an input-quantization experiment. The Takt course
uses the same example and rounding contract:
https://takt-fpga-pavel-7020.purpleknoll256.chatgpt.site/#svd

This page is the teaching path. The host CORDIC model, MIMO metrics and board
runner already in the repository are documented in [docs/FPGA.md](../FPGA.md).

## Run the first exercise

From the SVD Lab checkout, with the project installed (`python -m pip install -e .`):

```sh
python examples/fpga_svd2.py --width 16 --fraction 12
python examples/fpga_svd2.py --width 16 --fraction 4
python examples/fpga_svd2.py --matrix 20 0 0 -20 --width 8 --fraction 4
python -m unittest discover -s tests -p test_fpga_baseline.py -v
```

Compare `against_original.reconstruction_relative_fro` with
`against_quantized.reconstruction_relative_fro`. The first includes information
lost at the input boundary; the second measures the floating-point solver's
error on the rounded matrix. Predict which error changes when fractional bits
are removed, then check. The third command deliberately saturates: inspect
`saturated_entries`. A nonzero value is a data-range failure to investigate,
not a successful accelerator result.

## Arithmetic and interface contract

`svdlab.fpga_baseline.svd2(a, rank=2)` returns `(U, s, Vh)` for a finite, real,
2x2 CPU matrix; rank may be 1 or 2. It handles zero and rank-deficient inputs,
returns descending nonnegative singular values, and completes an orthogonal
basis even when a singular value is zero. It rejects complex and non-2x2 input
rather than silently changing the problem. It can be called from Python; the
default `svdlab check` suite contains other matrix sizes and is not the test
suite for this deliberately restricted implementation.

An input code is a signed W-bit integer interpreted as `code / 2**F`.
The range is `[-2**(W-1-F), (2**(W-1)-1)/2**F]` with `3 <= W <= 24` and
`0 <= F <= W-2`. Round to nearest, ties to even, then saturate. The count of
saturated entries counts rounded codes outside the representable range.
The Python example and browser exercise use this same contract.

The SVD itself still runs in float64 using host trigonometry and square roots.
This is **input quantization followed by floating-point SVD**, not a bit-accurate
fixed-point solver, cycle simulation, synthesis result, or hardware benchmark.
The current model establishes a test oracle and teaches how to separate errors.

## Development milestones

| Stage | Deliverable | Acceptance evidence | State |
| --- | --- | --- | --- |
| 1 | Real 2x2 reference and quantized input | Reconstruction, orthogonality, spectrum, zero/rank-one cases, ties and saturation | Implemented; see recorded verification |
| 2 | Integer arithmetic for dot products and rotations | Width/rounding at every operation; explicit overflow; compare to the stage-1 reference | Planned |
| 3 | One RTL rotation block | Testbench agrees with stage-2 integer codes; reset, enable and backpressure tests | Planned |
| 4 | Complete 2x2 then 4x4 controller | Convergence, iteration bound and adversarial spectra; no false success on overflow | Planned |
| 5 | PS/PL transfer and board run | Verified board/revision, constraints, timing closure; separate kernel and transfer time | Blocked on board identification and earlier stages |

Before stage 2, declare the required input range and output error budget. The
existing floating-point SVD Lab thresholds remain unchanged. A future integer
experiment must record its own justified tolerance, not weaken the existing tests.
Choose CORDIC, lookup tables, or another rotation implementation only after that
budget and synthesis evidence are available; no resource or speed estimate is
claimed here. Larger, complex, and batched matrices remain future extensions.

## Evidence and rollback

The shared SDR experiment journal records software validation under
`20261210-spark-svd-fpga01`, with raw logs and checksummed archives on Spark.
No FPGA image is built or loaded in stage 1. To roll back this addition, remove
only `svdlab/fpga_baseline.py`, `examples/fpga_svd2.py`,
`tests/test_fpga_baseline.py`, this tutorial, and their navigation links.
