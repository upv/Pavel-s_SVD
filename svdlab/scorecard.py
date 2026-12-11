"""Run any SVD on a fixed set of matrices and report accuracy, a verdict and timing.

Your function receives one matrix and the requested rank and returns (U, s, Vh):

    def svd(a, rank):              # a: torch tensor (m, n); rank: int <= min(m, n)
        ...
        return u, s, vh            # (m, k), (k,), (k, n); torch or NumPy; k >= rank

Extra columns are truncated to `rank`, so a full SVD is a valid answer for every case.
Returning only `s` (a 1-D array) evaluates the spectrum alone.

    from svdlab import check, compare
    rows = check(svd)                                # list of dicts, one per matrix
    rows = compare({'mine': svd, 'torch': 'torch', 'jacobi': 'jacobi'})

A method is a function, a file (`my_svd.py`, `my_svd.py:name`, `my_svd.cpp`, `my_svd.cu`),
`module:function` or a builtin name. The command line is `python -m svdlab`; this module
also keeps the older `python -m algorithm_laboratory.scorecard` options working.
"""
import argparse
import csv
import importlib
import json
import importlib.util
import math
import shutil
import time
from pathlib import Path
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from svdbench.laboratory import MatrixCase, benchmark
from svdbench.laboratory.diagnostics import host
from svdbench.metrics import validate


# Small enough for a CPU FP64 reference in seconds; `rank` is the requested output rank.
DEFAULT_SUITE = (
    dict(name='gaussian_tall', m=200, n=120, family='gaussian', dtype='float64'),
    dict(name='gaussian_wide', m=100, n=180, family='gaussian', dtype='float64'),
    dict(name='ill_conditioned_1e8', m=160, n=120, family='geometric', condition=1e8, dtype='float64'),
    dict(name='clustered', m=160, n=120, family='clustered', cluster_size=4, cluster_spread=1e-6,
         condition=1e3, dtype='float64'),
    dict(name='sparse_dense_storage', m=200, n=150, family='sparse', density=.05, dtype='float64'),
    dict(name='complex_gaussian', m=120, n=80, family='gaussian', dtype='complex128'),
    dict(name='low_rank_k10', m=300, n=200, family='low_rank', rank=10, tail=1e-6, dtype='float64',
         output_rank=10),
    dict(name='low_rank_k16_fp32', m=400, n=300, family='low_rank', rank=16, tail=1e-4, dtype='float32',
         output_rank=16),
)

# Same kinds of matrices, about 4x smaller: a first run in a second or two.
QUICK_SUITE = (
    dict(name='gaussian_tall', m=48, n=32, family='gaussian', dtype='float64'),
    dict(name='gaussian_wide', m=24, n=40, family='gaussian', dtype='float64'),
    dict(name='ill_conditioned_1e8', m=40, n=30, family='geometric', condition=1e8, dtype='float64'),
    dict(name='clustered', m=40, n=30, family='clustered', cluster_size=4, cluster_spread=1e-6,
         condition=1e3, dtype='float64'),
    dict(name='complex_gaussian', m=32, n=20, family='gaussian', dtype='complex128'),
    dict(name='low_rank_k4', m=80, n=60, family='low_rank', rank=4, tail=1e-6, dtype='float64',
         output_rank=4),
)
SUITES = {'default': DEFAULT_SUITE, 'quick': QUICK_SUITE}

NO_GPU = ('{device} requested, but torch sees no CUDA/ROCm GPU here (torch.cuda.is_available() is False). '
          'Run on a machine with a GPU, or leave out --device / --gpu-check to measure on the CPU.')

# `ok` uses these: dtype-scaled limits for exact problems, near-optimal tail for truncated ones.
TOLERANCE_FACTOR = 100
TAIL_RATIO_LIMIT = 1.05

COLUMNS = ('method', 'case', 'm', 'n', 'dtype', 'rank', 'device', 'output_device', 'status', 'ok',
           'time_median_ms', 'time_mad_ms', 'device_time_median_ms', 'gpu_peak_increment_bytes',
           'reconstruction_relative_fro', 'residual_over_optimal_tail', 'resolved_spectrum_max_relative_error',
           'spectrum_error_over_sigma1', 'orthogonality_u_fro_over_sqrt_cols',
           'orthogonality_v_fro_over_sqrt_rows', 'left_triplet_relative_fro', 'right_triplet_relative_fro',
           'right_subspace_leakage_fro_over_sqrt_k', 'singular_values_nonnegative_sorted', 'why', 'error')


def make_case(spec):
    """MatrixCase from a suite entry; a MatrixCase is passed through unchanged."""
    if isinstance(spec, MatrixCase):
        return spec.spec.get('name') or spec.spec.get('family') or spec.sha256[:8], spec, None
    spec = dict(spec)
    name, output_rank = spec.pop('name', None), spec.pop('output_rank', None)
    case = MatrixCase.create(**spec)
    return name or f"{spec.get('family')}_{spec['m']}x{spec['n']}", case, output_rank


def builtin(name):
    """Reference methods: torch, numpy, any svdbench.standalone algorithm, lab.<name> or mine."""
    if name == 'torch':
        return lambda a, rank: torch.linalg.svd(a, full_matrices=False)
    if name == 'numpy':
        return lambda a, rank: np.linalg.svd(host(a), full_matrices=False)
    if name in ('mine', 'lab.mine'):
        from algorithm_laboratory.my_algorithm import solve
        return lambda a, rank: solve(a, rank=rank)
    if name in ('lab.randomized', 'lab.jacobi'):
        from algorithm_laboratory import algorithms
        fn = getattr(algorithms, name[4:])
        return lambda a, rank: fn(a, rank=rank)
    from svdbench.standalone.solvers import ALGORITHMS, svd
    if name in ALGORITHMS:
        return lambda a, rank: tuple(x[0] for x in svd(a[None], algorithm=name, rank=rank))
    raise ValueError(f'Unknown method {name!r}; use torch, numpy, mine, lab.randomized, lab.jacobi, '
                     f'one of {ALGORITHMS} or module:function')


SOURCE_SUFFIXES = ('.py', '.cpp', '.cc', '.cu')


def _split_file(method):
    """'dir/x.py' or 'dir/x.py:fn' -> (Path, fn or None); anything else -> (None, None)."""
    path, _, attribute = method.partition(':') if method.count(':') == 1 else (method, '', '')
    if Path(path).suffix in SOURCE_SUFFIXES:
        return Path(path), attribute or None
    return None, None


def load_file(path, attribute=None):
    """The SVD function in a Python file (`svd`, else `my_svd`) or a C++/CUDA source file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} does not exist')
    if path.suffix != '.py':
        from .native import load
        return load(path, attribute or 'svd')
    name = f'svdlab_user_{path.stem}_{abs(hash(str(path.resolve())))}'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for candidate in ([attribute] if attribute else ['svd', 'my_svd']):
        if callable(getattr(module, candidate, None)):
            return getattr(module, candidate)
    found = [k for k, v in vars(module).items() if callable(v) and getattr(v, '__module__', None) == name]
    raise AttributeError(f'{path} has no function {attribute or "svd"!r}; found {found}. '
                         f'Name it svd or pass {path}:function_name')


def label_of(method):
    if isinstance(method, str):
        path, attribute = _split_file(method)
        if path:                                  # my_svd.py -> my_svd, my_svd.cu -> my_svd.cu
            return attribute or (path.stem if path.suffix == '.py' else path.name)
        if ':' in method:                         # svdlab.recipes:randomized -> recipes.randomized
            module, attribute = method.split(':', 1)
            return f"{module.rsplit('.', 1)[-1]}.{attribute}"
        return method
    return getattr(method, '__name__', 'method')


def resolve(method):
    if callable(method):
        return method
    path, attribute = _split_file(method)
    if path:
        return load_file(path, attribute)
    if ':' in method:
        module, attribute = method.split(':', 1)
        return getattr(importlib.import_module(module), attribute)
    return builtin(method)


def _factors(result, rank, shape=None):
    """(U, s, Vh) truncated to `rank`, as NumPy; U and Vh are None when only s was returned."""
    if isinstance(result, (torch.Tensor, np.ndarray)) or (isinstance(result, tuple) and len(result) == 1):
        s = host(result[0] if isinstance(result, tuple) else result)
        if s.ndim != 1 or len(s) < rank:
            raise ValueError(f'Expected at least {rank} singular values in a 1-D array, got shape {s.shape}')
        return None, s[:rank], None
    if hasattr(result, 'U') and hasattr(result, 'S'):
        result = (result.U, result.S, result.Vh)
    u, s, vh = (host(x) for x in result)
    if s.ndim != 1 or len(s) < rank:
        raise ValueError(f'Expected at least {rank} singular values in a 1-D array, got shape {s.shape}')
    if u.ndim != 2 or vh.ndim != 2 or u.shape[1] < rank or vh.shape[0] < rank:
        raise ValueError(f'Expected U (m, k) and Vh (k, n) with k >= {rank}, got {u.shape} and {vh.shape}')
    if shape is not None and (u.shape[0] != shape[0] or vh.shape[1] != shape[1]):
        m, n = shape
        hint = (' The third output looks like V (n, k); return Vh = V.mH.' if vh.shape[0] == n and u.shape[0] == m
                else ' Are U and Vh swapped?' if u.shape[0] == n and vh.shape[1] == m else '')
        raise ValueError(f'For a {m}x{n} input expected U ({m}, k) and Vh (k, {n}), got U {tuple(u.shape)} '
                         f'and Vh {tuple(vh.shape)}.{hint}')
    return u[:, :rank], s[:rank], vh[:rank]


def _output_devices(result):
    """Where the returned arrays live: 'cuda:0', 'cpu', 'numpy' or a comma-joined mix."""
    items = result if isinstance(result, (tuple, list)) else (result,)
    if hasattr(result, 'U') and hasattr(result, 'S'):
        items = (result.U, result.S, result.Vh)
    return ','.join(sorted({str(x.device) if isinstance(x, torch.Tensor) else 'numpy' for x in items}))


def _verdict(metrics, dtype, shape, exact, factors=None, a=None):
    """(ok, why): `why` is '' for a pass, else every failed check with the value and its limit."""
    tol = TOLERANCE_FACTOR*np.finfo(np.dtype(dtype)).eps*max(shape)
    reasons = []
    if not metrics.get('singular_values_nonnegative_sorted'):
        s = factors[1] if factors is not None else None
        if s is not None and (s < 0).any():
            reasons.append('s has negative values (singular values must be >= 0)')
        elif s is not None and len(s) > 1 and s[0] < s[-1]:
            reasons.append('s is ascending (singular values must be sorted largest first)')
        else:
            reasons.append('s is not sorted largest first')
    if 'reconstruction_relative_fro' not in metrics:          # only s was returned
        if not metrics['spectrum_error_over_sigma1'] <= tol:
            reasons.append(f"max |s - s_ref| / s1 {_number(metrics['spectrum_error_over_sigma1'])} > {_number(tol)}")
        return not reasons, '; '.join(reasons)
    for key, label in (('orthogonality_u_fro_over_sqrt_cols', 'U'), ('orthogonality_v_fro_over_sqrt_rows', 'Vh')):
        if not metrics[key] <= tol:
            reasons.append(f'{label} not orthonormal: orth {_number(metrics[key])} > {_number(tol)}')
    if exact or metrics['residual_over_optimal_tail'] is None:
        if not metrics['reconstruction_relative_fro'] <= tol:
            reasons.append(f"recon {_number(metrics['reconstruction_relative_fro'])} > {_number(tol)}")
    elif not metrics['residual_over_optimal_tail'] <= TAIL_RATIO_LIMIT:
        reasons.append(f"tail× {_number(metrics['residual_over_optimal_tail'])} > {TAIL_RATIO_LIMIT} "
                       '(not the best rank-k approximation)')
    hint = _hint(factors, a) if reasons else ''
    return not reasons, '; '.join(reasons + ([hint] if hint else []))


def _hint(factors, a):
    """A likely cause for a failed reconstruction, when one can be recognised."""
    if factors is None or a is None or factors[0] is None:
        return ''
    u, s, vh = factors
    x = a.astype(np.complex128 if np.iscomplexobj(a) or np.iscomplexobj(vh) else np.float64)
    norm = np.linalg.norm(x) or 1.
    good = lambda y: np.linalg.norm(x - y)/norm <= 1e-6
    if good((u*s) @ vh) or vh.shape[0] != vh.shape[1]:
        return ''
    if good((u*s) @ vh.conj().T):
        return 'hint: the third output looks like V; return Vh = V.mH (conjugate transpose)'
    if np.iscomplexobj(vh) and good((u*s) @ vh.conj()):
        return 'hint: Vh looks conjugated; for complex input return V.mH, not V.mT'
    return ''


def _ok(metrics, dtype, shape, exact):
    return _verdict(metrics, dtype, shape, exact)[0]


def _snapshot(a):
    return a.copy() if isinstance(a, np.ndarray) else a.clone()


def _changed(a, before):
    if isinstance(a, np.ndarray):
        return not np.array_equal(a, before)
    return a.shape != before.shape or not torch.equal(a, before)


def _progress(text):
    """A transient status line on a terminal (overwritten by the result line); silent elsewhere."""
    if sys.stdout.isatty():
        print(f'\r{text[:shutil.get_terminal_size().columns - 1]}\033[K', end='', flush=True)


def evaluate(svd, cases=DEFAULT_SUITE, *, name=None, rank=None, device='cpu', repeat=5, warmup=1,
             threads=4, numpy_input=False, verbose=True, progress=True):
    """One row per matrix. `rank=None` uses each case's output_rank, or the full rank.

    `why` explains a failed verdict. A method that writes into its input matrix fails: the
    timing repeats the call, and every later call would see a different matrix. `progress`
    shows which case is running on a terminal; it prints nothing in notebooks or logs.
    """
    fn = resolve(svd)
    label = name or label_of(svd)
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(NO_GPU.format(device=device))
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if numpy_input and device.type != 'cpu':
        raise ValueError('NumPy input is CPU only')
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    try:
        with threadpool_limits(threads), torch.inference_mode():
            for spec in cases:
                case_name, case, output_rank = make_case(spec)
                m, n = case.array.shape
                k = min(rank or output_rank or min(m, n), m, n)
                row = dict(method=label, case=case_name, m=m, n=n, dtype=str(case.array.dtype), rank=k, device=str(device),
                           status='error', ok=False, why='', error=None)
                try:
                    a = case.array.copy() if numpy_input else case.tensor(device)
                    before = _snapshot(a)
                    if progress:
                        _progress(f'{label:<20} {case_name:<22} running ({m}x{n}, {row["dtype"]}) ...')
                    start = time.perf_counter()
                    result = fn(a, k)
                    first_call = time.perf_counter() - start
                    modified = _changed(a, before)
                    # A GPU method that silently computes on the host would time the wrong thing.
                    row['output_device'] = _output_devices(result)
                    factors = _factors(result, k, (m, n))
                    metrics = validate(case.array, factors, case.reference)['worst']
                    del result
                    row.update(metrics)
                    row['ok'], row['why'] = _verdict(metrics, case.array.dtype, (m, n), k == min(m, n), factors,
                                                     case.array)
                    if modified:      # later calls (and the timing) would see a different matrix
                        row['ok'] = False
                        row['why'] = '; '.join(filter(None, ['modified the input matrix in place '
                                                             '(work on a copy: a = a.clone())', row['why']]))
                        a = before
                    if progress and first_call*(repeat + warmup) > 2:
                        _progress(f'{label:<20} {case_name:<22} timing {warmup} warmup + {repeat} runs, '
                                  f'about {first_call*(repeat + warmup):.0f} s (fewer: --repeat 1) ...')
                    timing = benchmark(lambda: fn(a, k), device, repeat, warmup)
                    row.update(status='done', time_median_ms=timing['wall_ms']['median'],
                               time_mad_ms=timing['wall_ms']['mad'],
                               device_time_median_ms=(timing['device_event_ms'] or {}).get('median'),
                               gpu_peak_increment_bytes=timing['memory']['allocator_peak_increment_bytes'])
                except Exception as exc:  # A failing case must not hide the other results.
                    row['error'] = f'{type(exc).__name__}: {exc}'
                if progress:
                    _progress('')
                rows.append(row)
                if verbose:
                    print(_line(row))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return rows


check = evaluate


def compare(methods, cases=DEFAULT_SUITE, **options):
    """methods: {label: function or method name}. Rows of all methods, same matrices."""
    if not isinstance(methods, dict):
        methods = {label_of(m): m for m in methods}
    cases = list(cases)
    return [row for label, method in methods.items() for row in evaluate(method, cases, name=label, **options)]


def gpu_check(svd, cases=DEFAULT_SUITE, *, device='cuda:0', name=None, **options):
    """Run the same method on CPU and GPU; one row per case with both verdicts and the speedup.

    `passed` needs: outputs returned on the GPU, `ok` on both devices and singular values that
    agree to the case's tolerance, so a GPU path that breaks numerically or falls back to the
    host is caught. ROCm builds use the same cuda spelling. A method that seeds a device generator
    (`mine`, `lab.randomized`) draws different sketches on CPU and CUDA, so its singular values
    agree only where the sketch does not matter.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(NO_GPU.format(device=device))
    cases = list(cases)
    label = name or label_of(svd)
    fn = resolve(svd)
    cpu = evaluate(fn, cases, name=label, device='cpu', **options)
    gpu = evaluate(fn, cases, name=label, device=device, **options)
    rows = []
    for spec, c, g in zip(cases, cpu, gpu):
        row = dict(method=label, case=c['case'], cpu_ok=c['ok'], gpu_ok=g['ok'], gpu_device=g['device'],
                   output_device=g.get('output_device'), on_gpu=g.get('output_device') == g['device'],
                   cpu_ms=c.get('time_median_ms'), gpu_ms=g.get('time_median_ms'),
                   gpu_device_event_ms=g.get('device_time_median_ms'),
                   gpu_peak_increment_bytes=g.get('gpu_peak_increment_bytes'),
                   speedup=None, max_singular_value_difference_over_sigma1=None,
                   error=g.get('error') or c.get('error'))
        if c['status'] == g['status'] == 'done':
            row['speedup'] = c['time_median_ms']/g['time_median_ms'] if g['time_median_ms'] else None
            _, case, _ = make_case(spec)
            k = g['rank']
            with torch.inference_mode():
                s_cpu = _factors(fn(case.tensor('cpu'), k), k)[1]
                s_gpu = _factors(fn(case.tensor(device), k), k)[1]
            top = case.reference[0][1][0] or 1.
            row['max_singular_value_difference_over_sigma1'] = float(np.max(abs(s_cpu-s_gpu))/top)
            tol = TOLERANCE_FACTOR*np.finfo(case.array.dtype).eps*max(case.array.shape)
            agree = row['max_singular_value_difference_over_sigma1'] <= tol
            row['passed'] = bool(row['on_gpu'] and c['ok'] and g['ok'] and agree)
            row['why'] = '; '.join(filter(None, [
                '' if row['on_gpu'] else f"outputs returned on {row['output_device']}, not on {g['device']} "
                                         '(computed on the host?)',
                '' if c['ok'] else f"CPU: {c['why']}", '' if g['ok'] else f"GPU: {g['why']}",
                '' if agree else f"CPU and GPU singular values differ by "
                                 f"{_number(row['max_singular_value_difference_over_sigma1'])} > {_number(tol)}"]))
        else:
            row['passed'] = False
            row['why'] = ''
        rows.append(row)
    return rows


def table(rows):
    """pandas DataFrame when pandas is installed (pip install -e '.[laboratory]').

    Rows of check/compare and of gpu_check both work: the known columns come first, in
    COLUMNS order, then every other key of the rows.
    """
    import pandas as pd
    columns = [c for c in COLUMNS if any(c in r for r in rows)]
    columns += [k for k in dict.fromkeys(k for r in rows for k in r) if k not in columns]
    return pd.DataFrame(rows, columns=columns or None)


def summary(rows):
    """Per method: cases passed, worst errors and total median time."""
    out = {}
    for r in rows:
        s = out.setdefault(r['method'], dict(method=r['method'], cases=0, ok=0, failed_cases=[],
                                              worst_reconstruction=0., worst_orthogonality=0., total_median_ms=0.))
        s['cases'] += 1
        s['ok'] += bool(r['ok'])
        if not r['ok']:
            s['failed_cases'].append(r['case'])
        if r['status'] == 'done':
            s['total_median_ms'] += r['time_median_ms']
            s['worst_reconstruction'] = max(s['worst_reconstruction'], r.get('reconstruction_relative_fro') or 0.)
            s['worst_orthogonality'] = max(s['worst_orthogonality'], r.get('orthogonality_u_fro_over_sqrt_cols') or 0.,
                                           r.get('orthogonality_v_fro_over_sqrt_rows') or 0.)
    return list(out.values())


def save(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.json':
        path.write_text(json.dumps(rows, indent=2, default=str))
    else:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    return path


def _number(x):
    return '-' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.2e}'


def _line(r):
    if r['status'] != 'done':
        return f"{r['method']:<20} {r['case']:<22} ERROR {r['error']}"
    return (f"{r['method']:<20} {r['case']:<22} {'ok  ' if r['ok'] else 'FAIL'} "
            f"{r['time_median_ms']:>9.3f} ms  recon {_number(r.get('reconstruction_relative_fro'))}  "
            f"tail× {_number(r.get('residual_over_optimal_tail'))}  "
            f"σ-rel {_number(r.get('resolved_spectrum_max_relative_error'))}  "
            f"orth {_number(max(r.get('orthogonality_u_fro_over_sqrt_cols') or 0, r.get('orthogonality_v_fro_over_sqrt_rows') or 0))}"
            + (f"\n{'':<20} {'':<22} ↳ {r['why']}" if r.get('why') else ''))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--method', action='append', help='torch, numpy, mine, lab.randomized, a standalone '
                   'algorithm (jacobi, bidiag_qr, ...) or module:function; repeatable. Default: mine and torch')
    p.add_argument('--device', default='cpu')
    p.add_argument('--rank', type=int, help='Override every case; default is each case\'s rank')
    p.add_argument('--repeat', type=int, default=5)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--output', help='.csv or .json')
    p.add_argument('--gpu-check', action='store_true', help='Run each method on CPU and --device '
                   '(default cuda:0) and compare: outputs on GPU, both ok, same singular values')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.gpu_check:
        device = args.device if args.device != 'cpu' else 'cuda:0'
        failed = 0
        for method in args.method or ['mine', 'torch']:
            for r in gpu_check(method, device=device, rank=args.rank, repeat=args.repeat,
                               warmup=args.warmup, threads=args.threads, verbose=False):
                failed += not r['passed']
                speed = f"{r['speedup']:.2f}x" if r['speedup'] else '-'
                print(f"{r['method']:<20} {r['case']:<22} {'PASS' if r['passed'] else 'FAIL'} "
                      f"cpu_ok={r['cpu_ok']} gpu_ok={r['gpu_ok']} output={r['output_device']} "
                      f"Δσ/σ1={_number(r['max_singular_value_difference_over_sigma1'])} speedup={speed}"
                      + (f"  {r['error']}" if r['error'] else ''))
        raise SystemExit(1 if failed else 0)
    rows = compare({m: m for m in args.method or ['mine', 'torch']}, rank=args.rank, device=args.device,
                   repeat=args.repeat, warmup=args.warmup, threads=args.threads)
    print()
    for s in summary(rows):
        print(f"{s['method']}: {s['ok']}/{s['cases']} ok, total median {s['total_median_ms']:.3f} ms"
              + (f", failed: {', '.join(s['failed_cases'])}" if s['failed_cases'] else ''))
    if args.output:
        print(f'Saved {save(rows, args.output).resolve()}')


if __name__ == '__main__':
    main()
