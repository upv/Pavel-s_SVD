"""Write tb_in.txt / tb_ref.txt for tb.cpp from the svdlab model (same arithmetic, bit for bit).

    python gen_tb.py [count]        # from this directory; needs NumPy, g++ and the ap_fixed headers
"""
import ctypes
import importlib.util
import sys
from pathlib import Path
import numpy as np

M = N = 4
WORD, SWEEPS, GUARD = 18, 4, 6
FRAC = WORD - 2

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fixedpoint', here.parents[2] / 'svdlab' / 'fixedpoint.py')
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)


def quantize(x):
    """ap_fixed<18, 2, AP_RND_CONV, AP_SAT> as raw integers."""
    q = np.round(x*2**FRAC)                         # numpy rounds half to even, like AP_RND_CONV
    return np.clip(q, -2**(WORD - 1), 2**(WORD - 1) - 1).astype(np.int64)


def main(count=16):
    rng = np.random.default_rng(7)
    h = (rng.standard_normal((count, M, N)) + 1j*rng.standard_normal((count, M, N)))/np.sqrt(2)
    h *= 0.5/np.linalg.norm(h.reshape(count, -1), axis=1)[:, None, None]
    re, im = quantize(h.real), quantize(h.imag)
    lib = fp._library(M, N, WORD, SWEEPS, WORD, GUARD)
    dre, dim = np.ascontiguousarray(re/2**FRAC), np.ascontiguousarray(im/2**FRAC)
    s = np.empty((count, N)); vr = np.empty((count, N, N)); vi = np.empty((count, N, N))
    lib.jc_svd(fp._ptr(dre), fp._ptr(dim), count, fp._ptr(s), fp._ptr(vr), fp._ptr(vi))
    words_in = np.stack([re, im], axis=-1).reshape(count, -1)
    words_out = np.concatenate([quantize(s), np.stack([quantize(vr), quantize(vi)], -1).reshape(count, -1)], axis=1)
    with open(here / 'tb_in.txt', 'w') as f:
        f.write(f'{count} {words_in.shape[1]} {words_out.shape[1]}\n')
        f.write('\n'.join(' '.join(map(str, row)) for row in words_in) + '\n')
    with open(here / 'tb_ref.txt', 'w') as f:
        f.write('\n'.join(' '.join(map(str, row)) for row in words_out) + '\n')
    print(f'wrote {count} matrices')


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:]))
