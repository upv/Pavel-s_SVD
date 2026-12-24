# Contributing

Thanks for helping. This page is the whole workflow: from a fresh clone to a merged pull
request. If anything here does not match what you see, say so in your pull request.

## Before you start

- You need write access to `upv/Pavel-s_SVD`. Ask Pavel to add you as a collaborator and
  accept the e-mail invitation. With write access you work in branches of this repository;
  no fork is needed.
- No write access? Use the same steps, but first press **Fork** on GitHub, clone your fork,
  and open the pull request from your fork into `upv/Pavel-s_SVD`, base `main`.

## 1. Clone and install (once)

```bash
git clone git@github.com:upv/Pavel-s_SVD.git      # or https://github.com/upv/Pavel-s_SVD.git
cd Pavel-s_SVD
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[native,laboratory]"    # what CI installs
python -m svdlab check examples/my_svd.py --quick  # should print a table with ok lines
```

`native` (ninja) is only needed for `.cpp`/`.cu` SVDs, `laboratory` for the notebooks. On a
machine without a GPU, install the CPU wheel of PyTorch first to skip several GB of CUDA
libraries: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## 2. One branch per task

Always start from an up-to-date `main`:

```bash
git switch main
git pull
git switch -c feature/<short-name>     # or fix/..., docs/..., bench/...
```

Keep a branch to one idea (one SVD, one fix, one notebook). Small pull requests get
reviewed quickly; large mixed ones wait.

## 3. Make the change and check it locally

```bash
python -m svdlab check path/to/your_svd.py --quick        # if you wrote or changed an SVD
python -m svdlab check path/to/your_svd.py --compare torch
python -m pip install -e ".[lint]"                         # once, for the linter CI runs
ruff check .
python -m unittest discover -s tests -v                    # the full suite, as in CI
python -m unittest tests.test_standalone -v                # just one file, while iterating
SVD_TEST_DEVICE=cuda python -m unittest discover -s tests  # on a GPU machine
```

GitHub Actions currently runs the CPU suite only: the hosted runners have no CUDA
device, and this repository has no self-hosted GPU runner. On a GPU machine, run the
CUDA command above before opening a pull request that touches kernels, scorecard GPU
paths, or native examples.

Rules that the tests enforce:

- **`svdbench/standalone/` uses no library factorizations.** Code there may use only
  matrix products, elementwise operations and reductions: no `torch.linalg` (no `svd`,
  `qr`, `eigh`, `cholesky`, `solve`, `inv`, ...), and no `numpy`, `scipy` or `ctypes`
  imports. `tests/test_standalone.py` checks this and fails the build otherwise. Your own
  SVD files outside that folder (for example in `examples/` or your working copy) may use
  anything.
- **An SVD must not modify its input matrix.** `svdlab check` reports it as `FAIL`.

## 4. Commit

```bash
git status                       # look at what you are about to commit
git add <the files you changed>  # name files; avoid `git add .`
git commit -m "Add blocked Jacobi sweep to svdlab.blocks"
```

- One line in the imperative mood, under ~70 characters; add a blank line and details if
  needed.
- All code, comments, notebooks and docs are in English.

Do not commit:

- editor and IDE folders (`.vs/`, `.vscode/`, `.idea/`) and stray scratch files such as a
  `test.py` in the repository root;
- outputs of your own runs: `experiments/`, `laboratory_runs/` and `.playground*/` are
  ignored for this purpose; put a result under `results/` only when it belongs in the docs;
- large binary files (matrices, checkpoints, archives over a few MB);
- notebook outputs from personal experiments. The tutorial notebooks in `notebooks/` are
  kept with their outputs on purpose; if you change one, re-run it top to bottom before
  committing.

## 5. Push and open a pull request

```bash
git push -u origin feature/<short-name>
```

Git prints a link "Create a pull request for ..."; open it (or use the **Compare & pull
request** button on GitHub). Then:

- base branch: `main`;
- title: what the change does, like a commit message;
- description: what you changed, why, and how you checked it (commands and the result,
  for example the `svdlab check` table or "unit tests pass on CPU");
- reviewer: request Pavel (`upv`);
- not finished yet? Choose **Create draft pull request** and mark it ready later.

The **tests** workflow (`.github/workflows/tests.yml`) runs on every pull request: it
installs the package on CPU, runs `svdlab check examples/my_svd.py --quick` and the whole
unit-test suite. A red check means something to fix before review; click **Details** to see
the log.

## 6. Review and merge

- Answer review comments by pushing more commits to the same branch (`git push`); the
  pull request updates itself. No need to open a new one or force-push.
- If `main` moved on and GitHub shows a conflict, update your branch:
  `git switch main && git pull && git switch - && git merge main`, fix the conflicts,
  commit and push.
- Pavel merges with **Squash and merge**, so the pull request becomes one commit on
  `main`. After the merge, delete your branch and start the next task from a fresh `main`.

Never push directly to `main`; every change goes through a pull request.

## Where to put things

| You are adding | Put it in |
| --- | --- |
| An example SVD for others to copy | `examples/` (and a line in the README table if it is a new kind) |
| A reusable building block or recipe | `svdlab/blocks.py`, `svdlab/recipes.py` |
| A vendor-free implementation in the repository's set | `svdbench/standalone/` (rules above apply) |
| A test | `tests/test_<area>.py`, plain `unittest` |
| Documentation | `docs/`, tutorials in `docs/tutorials/` |

Questions about the code itself: [the developer guide](docs/DEVELOPER_GUIDE.md) and
[Start here](docs/tutorials/00-start-here.md).
