"""Bit-accurate model of the FPGA Jacobi-CORDIC SVD (fpga/jacobi_cordic) as an svdlab method.

The C++ in fpga/jacobi_cordic is the source the HLS kernel is synthesized from. Here it is
compiled by g++ with the open-source ap_fixed headers, so its fixed-point accuracy is checked
on any machine, without Vivado or a board:

    from svdlab.fixedpoint import jacobi_cordic
    svd = jacobi_cordic(word=18, sweeps=6)          # ap_fixed<18, 2>; word=None for double
    U, s, Vh = svd(H, rank)                         # H: (m, n) or (batch, m, n), complex

or from the command line: `python -m svdlab mimo jc:18` (see svdlab/mimo.py).

The headers come from $SVDLAB_HLS_INCLUDE (for example <Vitis>/include), else they are cloned
once from github.com/Xilinx/HLS_arbitrary_Precision_Types into ~/.cache/svdlab. Builds are
cached by their parameters and the source hash.

Only V and sigma come from the model: a precoder needs nothing else. U = A V / sigma is formed
on the host in float64 so that the result also satisfies the ordinary svdlab contract.
"""
import ctypes
import hashlib
import os
import subprocess
import time
from pathlib import Path
import numpy as np

SOURCE = Path(__file__).resolve().parent.parent / 'fpga' / 'jacobi_cordic'
CACHE = Path(os.environ.get('SVDLAB_CACHE', Path.home() / '.cache' / 'svdlab'))
HEADERS_REPO = 'https://github.com/Xilinx/HLS_arbitrary_Precision_Types'
SCALE = 0.5            # the kernel expects ||A||_F = 1/2 (see jacobi_cordic.hpp)


def hls_include():
    """Directory that holds ap_fixed.h."""
    given = os.environ.get('SVDLAB_HLS_INCLUDE')
    if given:
        if not (Path(given) / 'ap_fixed.h').is_file():
            raise FileNotFoundError(f'SVDLAB_HLS_INCLUDE={given} has no ap_fixed.h')
        return Path(given)
    target = CACHE / 'hls_apt'
    if not (target / 'include' / 'ap_fixed.h').is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--depth', '1', '-q', HEADERS_REPO, str(target)], check=True)
    return target / 'include'


def _build(source, defines, tag, include=()):
    """Compile `source` (a .cpp with the jc_svd entry point) once per parameter set; ctypes handle."""
    digest = hashlib.sha256()
    for path in [source] + sorted(source.parent.glob('*.hpp')):
        digest.update(path.read_bytes())
    flags = os.environ.get('SVDLAB_CXXFLAGS', '-O2').split()
    digest.update(' '.join(flags).encode())
    out = CACHE / 'jc' / f'{tag}_{digest.hexdigest()[:10]}.so'
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ['g++', *flags, '-std=c++14', '-shared', '-fPIC', '-w', f'-I{source.parent}',
               *(f'-I{d}' for d in include), *(f'-D{k}={v}' for k, v in defines.items())]
        tmp = out.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(cmd + [str(source), '-o', str(tmp)], check=True)
        tmp.replace(out)
    lib = ctypes.CDLL(str(out))
    p = ctypes.POINTER(ctypes.c_double)
    lib.jc_svd.argtypes = [p, p, ctypes.c_int, p, p, p]
    lib.jc_svd.restype = ctypes.c_int
    return lib


def _library(m, n, iters, sweeps, word, guard):
    defines = dict(JC_M=m, JC_N=n, JC_ITERS=iters, JC_SWEEPS=sweeps)
    if word:
        defines.update(JC_WORD=word, JC_GUARD=guard)
    tag = f'jc_{m}x{n}_i{iters}_s{sweeps}_w{word or "dbl"}_g{guard}'
    return _build(SOURCE / 'model.cpp', defines, tag, [hls_include()] if word else [])


def _ptr(x):
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _wrap(make_library, scale, name):
    """svd(H, rank) over a jc_svd library: (m, n) or (batch, m, n) input, U formed on the host."""
    libraries = {}

    def svd(a, rank=None):
        x = np.asarray(a.detach().cpu().numpy() if hasattr(a, 'detach') else a)
        single = x.ndim == 2
        x = x[None] if single else x
        b, m, n = x.shape
        if (m, n) not in libraries:
            libraries[(m, n)] = make_library(m, n)
        norm = np.linalg.norm(x.reshape(b, -1), axis=1)
        norm = np.where(norm > 0, norm, 1.)
        scaled = x.astype(np.complex128)*(scale/norm)[:, None, None]
        re, im = np.ascontiguousarray(scaled.real), np.ascontiguousarray(scaled.imag)
        s = np.empty((b, n)); vr = np.empty((b, n, n)); vi = np.empty((b, n, n))
        start = time.perf_counter()
        libraries[(m, n)].jc_svd(_ptr(re), _ptr(im), b, _ptr(s), _ptr(vr), _ptr(vi))
        svd.kernel_seconds = time.perf_counter() - start          # the C call alone, for the runner
        v = vr + 1j*vi
        s = s*(norm/scale)[:, None]
        av = x.astype(np.complex128) @ v                       # U on the host, float64
        u = av/np.where(s > 0, s, 1.)[:, None, :]
        k = min(m, n)
        u, s, vh = u[..., :k], s[..., :k], np.conj(np.swapaxes(v, -1, -2))[..., :k, :]
        if not np.iscomplexobj(x):
            u, vh = u.real, vh.real
        return (u[0], s[0], vh[0]) if single else (u, s, vh)

    svd.__name__ = name
    return svd


def jacobi_cordic(word=18, iters=None, sweeps=6, guard=6):
    """An svd(H, rank) function backed by the C++ model of the FPGA kernel.

    word: total bits of ap_fixed<word, 2> (None: the same algorithm in double);
    iters: CORDIC micro-rotations (default word for fixed point, 40 for double);
    sweeps: Jacobi sweeps; guard: extra fractional bits of the CORDIC/accumulator datapath.
    """
    iters = iters or (word if word else 40)
    return _wrap(lambda m, n: _library(m, n, iters, sweeps, word, guard), SCALE,
                 f'jc{word or "dbl"}_s{sweeps}_g{guard}')


def cpu_jacobi(precision='f32', sweeps=6):
    """The same Jacobi written for a CPU (sqrt and division, float or double): the processor baseline."""
    if precision not in ('f32', 'f64'):
        raise ValueError("precision is 'f32' or 'f64'")
    source = SOURCE.parent / 'cpu_baseline' / 'cpu_jacobi.cpp'

    def make(m, n):
        defines = dict(JC_M=m, JC_N=n, JC_SWEEPS=sweeps)
        if precision == 'f32':
            defines['CJ_FLOAT'] = 1
        return _build(source, defines, f'cpu_{m}x{n}_{precision}_s{sweeps}')
    return _wrap(make, 1., f'cpu{precision}_s{sweeps}')


def make_method(spec):
    """The NumPy-only methods by name: numpy, jc:<word>[:s..][:i..][:g..], jc:dbl, cpu:f32|f64[:s..].

    These run anywhere NumPy and g++ do, including the board's runner (svdlab/remote.py).
    """
    if spec == 'numpy':
        def numpy_svd(h, rank=None):
            return np.linalg.svd(h, full_matrices=False)
        return numpy_svd
    kind, *parts = spec.split(':')
    options = {}
    for part in parts:
        if part in ('dbl', 'f32', 'f64'):
            options['precision'] = part
        elif part[:1] in 'sig' and part[1:].isdigit():
            options[{'s': 'sweeps', 'i': 'iters', 'g': 'guard'}[part[0]]] = int(part[1:])
        elif part.isdigit():
            options['word'] = int(part)
        else:
            raise ValueError(f'Cannot read {part!r} in method {spec!r}')
    if kind == 'jc':
        word = None if options.pop('precision', None) == 'dbl' else options.pop('word', 18)
        return jacobi_cordic(word=word, **options)
    if kind == 'cpu':
        return cpu_jacobi(precision=options.pop('precision', 'f32'), **options)
    raise ValueError(f'Unknown method {spec!r}; use numpy, jc:<word>[:s<sweeps>], jc:dbl or cpu:f32|f64[:s<sweeps>]')
