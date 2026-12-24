# SVD Lab — write an SVD, run it, see its accuracy and speed

**Product name:** SVD Lab. GitHub repository: `upv/Pavel-s_SVD`. Python package: `svd-research-bench`.

**Current tree:** version 0.4.0 on `main`. **Archived software release:** [v0.3.0 on GitHub](https://github.com/upv/Pavel-s_SVD/releases/tag/v0.3.0) · [DOI: 10.5281/zenodo.25297972](https://doi.org/10.5281/zenodo.25297972) · [Pavel Uydanov](https://upv.github.io/) · [Pavel's SDR Lab — research website](https://upv.github.io/Pavel-s_SDR/) · [Zenodo research collection](https://zenodo.org/communities/wireless-intelligence-lab/).

Please cite the archive DOI when using the published snapshot. `main` is ahead of that archive: it adds `polar_ifns`, the Ascend `randomized_cholqr` path, the FPGA/MIMO model, and the matrix-type benchmark.

Write a singular value decomposition, or one step of an existing one, in Python, C++ or
CUDA. One command builds it, runs it on a fixed set of test matrices on CPU or GPU and
reports reconstruction, orthogonality and singular-value errors against an FP64
reference, a pass/fail verdict per matrix and the median time.

## Quickstart

```bash
python -m pip install -e .                                   # once, from the repository root
python -m svdlab check examples/my_svd.py --quick            # a working starter SVD, small matrices
```

Your SVD is a function in a file:

```python
def svd(a, rank):          # a: torch tensor (m, n), real or complex; rank <= min(m, n)
    ...
    return U, s, Vh        # (m, k), (k,), (k, n) with k >= rank; torch or NumPy
```

```bash
python -m svdlab new my_svd.py                               # the smallest working SVD; edit its body
python -m svdlab check my_svd.py --quick                     # 6 small matrices, a few seconds
python -m svdlab check my_svd.py --compare torch             # 8 standard matrices, next to torch
python -m svdlab check my_svd.py --device cuda               # the same on the GPU
python -m svdlab check my_svd.py --gpu-check                 # CPU vs GPU: same answers, really on the GPU
python -m svdlab check my_svd.py --csv results.csv           # keep every number
python -m svdlab list                                        # builtin methods, building blocks, matrices
```

| You want to | Start from |
| --- | --- |
| Start from the smallest working SVD (QR, then a small SVD you replace) | `python -m svdlab new my_svd.py`, same as [examples/minimal_svd.py](examples/minimal_svd.py) |
| See a whole SVD written from scratch in Python (one-sided Jacobi) | [examples/my_svd.py](examples/my_svd.py) |
| Replace one step (QR, bidiagonalization, small SVD, ...) of an existing SVD | [examples/replace_a_step.py](examples/replace_a_step.py), [examples/lanczos_then_bdsqr.py](examples/lanczos_then_bdsqr.py), [svdlab/recipes.py](svdlab/recipes.py), [svdlab/blocks.py](svdlab/blocks.py) |
| Write it in C++ (CPU and GPU through ATen) | [examples/native/my_svd.cpp](examples/native/my_svd.cpp) |
| Write your own CUDA kernel | [examples/native/my_svd.cu](examples/native/my_svd.cu) |
| Use it from Python or a notebook, with your own matrices | [examples/from_python.py](examples/from_python.py), [my_svd.ipynb](algorithm_laboratory/my_svd.ipynb) |

`.cpp`/`.cu` files are compiled on first use with `torch.utils.cpp_extension` (no CMake) and
cached until they change. They need `pip install ninja`, the Python headers (`sudo apt install python3-dev`), a C++ compiler and, for `.cu`, nvcc from the CUDA toolkit.

New here? Read [Start here](docs/tutorials/00-start-here.md) (what is what, in ten minutes),
then follow the [tutorials](docs/tutorials/README.md) and run the matching
[quickstart notebooks](notebooks/) (CPU is enough; a GPU is used when present).

The [developer guide](docs/DEVELOPER_GUIDE.md) has the function contract, every option,
the list of building blocks, how the verdict is decided and troubleshooting.

Want to send a change back? [CONTRIBUTING.md](CONTRIBUTING.md) walks through branch,
local checks and pull request.

### What the numbers mean

| Column | Meaning |
| --- | --- |
| `ok` / `FAIL` | orthogonality and reconstruction within 100·eps·max(m, n) of the input dtype; for a truncated SVD the residual within 1.05× the best possible rank-k residual |
| `recon` | ‖A − U diag(s) Vᴴ‖ / ‖A‖ |
| `tail×` | residual divided by the optimal (Eckart–Young) one, truncated cases only |
| `σ-rel` | largest relative error of a singular value above the FP64 noise floor |
| `orth` | max(‖UᴴU − I‖, ‖V Vᴴ − I‖) / √k |
| `ms` | median time of the call alone: input already on the device, warm, nothing else timed |

Every `FAIL` line is followed by the reason, for example `s is ascending (singular values
must be sorted largest first)`, `U not orthonormal: orth 3.1e-05 > 2.1e-12` or
`modified the input matrix in place`. A method that writes into its input fails, because
the timing calls it again. A failing case does not stop the others; its error is printed.
The exit code is 1 when a checked method fails a case and 2 when it cannot run at all (file
not found, no build tools, `--device cuda` without a GPU), so the command works in CI.

### Where things are

| Path | What it is |
| --- | --- |
| `svdlab/` | The front door: `check`, the command line, `blocks` (QR, Householder and Lanczos bidiagonalization, bdsqr, Jacobi, ...), `recipes` (Golub–Kahan, QR + SVD, randomized, Lanczos, Jacobi), `native` |
| `examples/` | Templates to copy |
| `docs/tutorials/`, `notebooks/` | Step-by-step tutorials for new developers and the matching notebooks |
| `tests/` | `python -m unittest discover -s tests` (`SVD_TEST_DEVICE=cuda` for the GPU) |
| `svdbench/standalone/` | The 18 repository SVD implementations and their primitives, which `svdlab.blocks` exposes |
| `algorithm_laboratory/` | A separate tool, not needed for `svdlab`: step-by-step tracing of one algorithm (checkpoints, intermediate arrays, parameter studies). The `mine` and `lab.*` methods in `svdlab list` come from here |
| `svdbench/playground/` | Web playground for interactive comparisons |
| `svdlab/mimo.py`, `svdlab/fixedpoint.py`, `fpga/` | 5G channel batches with precoding metrics, and the fixed-point model of the FPGA SVD kernel ([docs/FPGA.md](docs/FPGA.md)) |
| `svdbench/`, `configs/`, `tools/`, `results/`, `docs/` | Research benchmark harness, saved measurements and reports |

## Research and benchmarks

The repository also holds the research behind SVD Lab: benchmark results on CPU and GPU,
the larger-workload suite, the interactive playground and the algorithm laboratory. You do
not need any of it to write and check an SVD. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Ascend 310B notes and the matmul-only `randomized_cholqr` path are in [docs/ASCEND.md](docs/ASCEND.md).

## License

Apache-2.0. See [LICENSE](LICENSE). Cite the archived release with [CITATION.cff](CITATION.cff)
and the DOI above.

## Author and contact

[Pavel Uydanov](https://github.com/upv) ·
[LinkedIn — project and R&D enquiries](https://www.linkedin.com/in/pavel-uydanov/)

Related work: [WirelessNN](https://github.com/upv/WirelessNN), a 5G NR uplink
receiver and channel-estimation research simulator.

## Zynq-7020 SVD development

The host CORDIC model, MIMO workload and board runner are in [docs/FPGA.md](docs/FPGA.md).
The first teaching exercise, a real 2×2 SVD with input quantization, is
[docs/tutorials/06-zynq-svd.md](docs/tutorials/06-zynq-svd.md). RTL, synthesis and board
validation remain later stages.
