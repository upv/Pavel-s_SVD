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


def _library(m, n, iters, sweeps, word, guard):
    digest = hashlib.sha256()
    for name in ('jacobi_cordic.hpp', 'model.cpp'):
        digest.update((SOURCE / name).read_bytes())
    tag = f'jc_{m}x{n}_i{iters}_s{sweeps}_w{word or "dbl"}_g{guard}_{digest.hexdigest()[:10]}'
    out = CACHE / 'jc' / f'{tag}.so'
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ['g++', '-O2', '-std=c++14', '-shared', '-fPIC', '-w', f'-I{SOURCE}',
               f'-DJC_M={m}', f'-DJC_N={n}', f'-DJC_ITERS={iters}', f'-DJC_SWEEPS={sweeps}']
        if word:
            cmd += [f'-I{hls_include()}', f'-DJC_WORD={word}', f'-DJC_GUARD={guard}']
        tmp = out.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(cmd + [str(SOURCE / 'model.cpp'), '-o', str(tmp)], check=True)
        tmp.replace(out)
    lib = ctypes.CDLL(str(out))
    p = ctypes.POINTER(ctypes.c_double)
    lib.jc_svd.argtypes = [p, p, ctypes.c_int, p, p, p]
    lib.jc_svd.restype = ctypes.c_int
    return lib


def _ptr(x):
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def jacobi_cordic(word=18, iters=None, sweeps=6, guard=6):
    """An svd(H, rank) function backed by the C++ model.

    word: total bits of ap_fixed<word, 2> (None: the same algorithm in double);
    iters: CORDIC micro-rotations (default word for fixed point, 40 for double);
    sweeps: Jacobi sweeps; guard: extra fractional bits of the CORDIC/accumulator datapath.
    """
    iters = iters or (word if word else 40)
    libraries = {}

    def svd(a, rank=None):
        x = np.asarray(a.detach().cpu().numpy() if hasattr(a, 'detach') else a)
        single = x.ndim == 2
        x = x[None] if single else x
        b, m, n = x.shape
        key = (m, n)
        if key not in libraries:
            libraries[key] = _library(m, n, iters, sweeps, word, guard)
        norm = np.linalg.norm(x.reshape(b, -1), axis=1)
        norm = np.where(norm > 0, norm, 1.)
        scaled = x.astype(np.complex128)*(SCALE/norm)[:, None, None]
        re, im = np.ascontiguousarray(scaled.real), np.ascontiguousarray(scaled.imag)
        s = np.empty((b, n)); vr = np.empty((b, n, n)); vi = np.empty((b, n, n))
        libraries[key].jc_svd(_ptr(re), _ptr(im), b, _ptr(s), _ptr(vr), _ptr(vi))
        v = vr + 1j*vi
        s = s*(norm/SCALE)[:, None]
        av = x.astype(np.complex128) @ v                       # U on the host, float64
        u = av/np.where(s > 0, s, 1.)[:, None, :]
        k = min(m, n)
        u, s, vh = u[..., :k], s[..., :k], np.conj(np.swapaxes(v, -1, -2))[..., :k, :]
        if not np.iscomplexobj(x):
            u, vh = u.real, vh.real
        return (u[0], s[0], vh[0]) if single else (u, s, vh)

    svd.__name__ = f'jc{word or "dbl"}_s{sweeps}_g{guard}'
    return svd
