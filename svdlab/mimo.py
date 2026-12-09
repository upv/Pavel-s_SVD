"""MIMO workload for svdlab: batches of small complex channel matrices and precoding metrics.

In 5G NR an SVD is taken of every PRB's (or subband's) channel matrix H (Nrx x Ntx) every slot,
and the transmitter precodes with the first k right singular vectors. What matters there is
not the last bit of the factors but how much of the link it costs, so this module scores an SVD
by what eigen-beamforming with its V would lose:

    capacity_loss_db   SNR penalty, in dB, at which the ideal SVD precoder would reach the rate
                       log2 det(I + rho/k G^H G), G = H V_hat[:, :k], that V_hat actually gives
    angle_deg          largest angle between v_hat_i and v_i (phase ignored) over the streams
                       above the noise whose singular value is >= 10% from its neighbours
    sigma_err_db       largest |20 log10(s_hat_i / s_i)| over the streams above the noise

A case passes when the 99th percentile of capacity_loss_db over the batch is <= 0.1 dB and the
99th percentile of angle_deg is <= 1 degree (the thresholds agreed for the FPGA kernel).

    python -m svdlab mimo jc:18 jc:24 numpy                      # model vs reference
    python -m svdlab mimo jc:18 --sizes 4x4 --sweeps-list 4,5,6  # (see --help)
    python -m svdlab mimo numpy --corpus captures/h_4x4.npy      # real channels, (B, m, n)

Methods: `numpy` (batched LAPACK), `jc:<word>[:s<sweeps>][:i<iters>][:g<guard>]` or `jc:dbl` (the
FPGA model, svdlab/fixedpoint.py), `cpu:f32|f64[:s<sweeps>]` (the same Jacobi written for a CPU),
`remote:<host>[:<port>]/<method>` (any of these run on a board by svdlab/remote.py, timed
there), or any svdlab method (called once per matrix).
This module needs NumPy only; svdlab methods given by file or name also need torch.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np

CAPACITY_LOSS_LIMIT_DB = 0.1
ANGLE_LIMIT_DEG = 1.0
PERCENTILE = 99
SEPARATION = 0.10          # angle is scored only for streams this far (relative) from neighbours

FAMILIES = ('iid', 'corr07', 'corr095', 'rician_k10', 'imbalance12')


def _exp_corr(n, r):
    i = np.arange(n)
    return r ** np.abs(i[:, None] - i[None, :])


def _sqrtm_psd(c):
    w, q = np.linalg.eigh(c)
    return (q*np.sqrt(np.clip(w, 0, None))) @ q.conj().T


def channels(m, n, family='iid', batch=512, seed=0):
    """(batch, m, n) complex128 channel matrices, average entry power 1.

    iid          Rayleigh, independent entries
    corr07       Kronecker model, exponential correlation 0.7 at both ends
    corr095      same with 0.95: strongly ill-conditioned, typical of a compact array
    rician_k10   line of sight (rank 1, random angles) plus scatter, K = 10 dB
    imbalance12  iid with receive branch powers spread over 12 dB (as measured on our 2x2 UE)
    """
    rng = np.random.default_rng([seed, m, n, FAMILIES.index(family)])
    g = (rng.standard_normal((batch, m, n)) + 1j*rng.standard_normal((batch, m, n)))/np.sqrt(2)
    if family == 'iid':
        return g
    if family in ('corr07', 'corr095'):
        r = .7 if family == 'corr07' else .95
        return _sqrtm_psd(_exp_corr(m, r)) @ g @ _sqrtm_psd(_exp_corr(n, r))
    if family == 'rician_k10':
        k = 10**(10/10)
        ar = np.exp(1j*np.pi*np.sin(rng.uniform(-np.pi/2, np.pi/2, batch))[:, None]*np.arange(m))
        at = np.exp(1j*np.pi*np.sin(rng.uniform(-np.pi/2, np.pi/2, batch))[:, None]*np.arange(n))
        los = ar[:, :, None]*at[:, None, :].conj()*np.exp(1j*rng.uniform(0, 2*np.pi, batch))[:, None, None]
        return np.sqrt(k/(k + 1))*los + np.sqrt(1/(k + 1))*g
    if family == 'imbalance12':
        gains_db = np.linspace(0, -12, m) if m > 1 else np.zeros(1)
        return g*10**(gains_db/20)[None, :, None]*np.sqrt(m/np.sum(10**(gains_db/10)))
    raise ValueError(f'Unknown family {family!r}; use one of {FAMILIES}')


def _rates(sig2, rho):
    """Sum rate of k parallel streams with gains sig2 (..., k) at total SNR rho, equal power."""
    k = sig2.shape[-1]
    return np.sum(np.log2(1 + rho[..., None]/k*sig2), axis=-1)


def precoding_metrics(h, s_hat, v_hat, k, snr_db=20.):
    """Per-matrix metrics of precoding H with V_hat[:, :k]; s_hat (B, >=k), v_hat (B, n, >=k)."""
    s_ref, v_ref = np.linalg.svd(h)[1:]
    v_ref = np.conj(np.swapaxes(v_ref, -1, -2))
    b = h.shape[0]
    rho = np.full(b, 10**(snr_db/10))
    sig2 = s_ref[:, :k]**2
    g = h @ v_hat[:, :, :k]
    gram = np.conj(np.swapaxes(g, -1, -2)) @ g
    rate_hat = np.linalg.slogdet(np.eye(k) + rho[:, None, None]/k*gram)[1]/np.log(2)
    rate_ref = _rates(sig2, rho)
    # SNR (dB below rho) at which the ideal precoder gives rate_hat: bisection on [0, 30] dB.
    lo, hi = np.zeros(b), np.full(b, 30.)
    for _ in range(50):
        mid = (lo + hi)/2
        too_low = _rates(sig2, rho*10**(-mid/10)) > rate_hat    # still above: need more penalty
        lo, hi = np.where(too_low, mid, lo), np.where(too_low, hi, mid)
    loss = np.where(rate_hat >= rate_ref, 0., (lo + hi)/2)
    # Angles for well-separated streams only (a repeated singular value has no unique vector).
    cos = np.abs(np.einsum('bni,bni->bi', np.conj(v_ref[:, :, :k]), v_hat[:, :, :k]))
    angle = np.degrees(np.arccos(np.clip(cos, 0, 1)))
    s_all = s_ref
    gaps = np.full((b, k), np.inf)
    for i in range(k):
        if i > 0:
            gaps[:, i] = np.minimum(gaps[:, i], (s_all[:, i - 1] - s_all[:, i])/s_all[:, i - 1])
        if i + 1 < s_all.shape[1]:
            gaps[:, i] = np.minimum(gaps[:, i], (s_all[:, i] - s_all[:, i + 1])/np.maximum(s_all[:, i], 1e-300))
    above = rho[:, None]/k*sig2 > 1                      # stream SNR above 0 dB
    angle = np.where((gaps >= SEPARATION) & above, angle, 0.).max(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        err = np.abs(20*np.log10(np.abs(s_hat[:, :k])/s_ref[:, :k]))
    sigma_err = np.where(above, np.nan_to_num(err, nan=np.inf, posinf=np.inf), 0.).max(axis=1)
    return dict(capacity_loss_db=loss, angle_deg=angle, sigma_err_db=sigma_err,
                rate_ref=rate_ref, rate_hat=rate_hat)


def resolve(method):
    """A batched function H (B, m, n) -> (s (B, k), V (B, n, k)) and its label."""
    if callable(method):
        fn, label = method, getattr(method, '__name__', 'method')
    elif method.startswith('remote:'):
        from .remote import RemoteMethod
        fn = RemoteMethod(method)
        label = method
    elif method == 'numpy' or method.split(':')[0] in ('jc', 'cpu'):
        from .fixedpoint import make_method
        fn, label = make_method(method), method
    else:
        from .scorecard import label_of, resolve as resolve_svdlab
        single = resolve_svdlab(method)
        label = label_of(method)

        def fn(h, rank):
            outs = [single(x, rank) for x in h]
            host = lambda t: t.detach().cpu().numpy() if hasattr(t, 'detach') else np.asarray(t)
            return tuple(np.stack([host(o[i]) for o in outs]) for i in range(3))

    def batched(h, rank):
        u, s, vh = fn(h, rank)
        s, vh = np.asarray(s), np.asarray(vh)
        return s, np.conj(np.swapaxes(vh, -1, -2))
    batched.timing = getattr(fn, 'timing', None)     # RemoteMethod: time measured on the board
    return batched, label


def run(methods, sizes=('2x2', '4x4', '8x8'), families=FAMILIES, batch=512, snr_db=20., streams=None,
        corpus=None, seed=0, verbose=True):
    """One row per (method, case): percentiles of the metrics, pass/fail and host time per matrix."""
    cases = []
    if corpus:
        for path in corpus:
            h = np.load(path)
            h = h[None] if h.ndim == 2 else h
            cases.append((Path(path).stem, h.astype(np.complex128)))
    else:
        for size in sizes:
            m, n = (int(x) for x in size.lower().split('x'))
            for family in families:
                cases.append((f'{family}_{m}x{n}', channels(m, n, family, batch, seed)))
    rows = []
    for method in methods:
        fn, label = resolve(method)
        for name, h in cases:
            b, m, n = h.shape
            k = min(streams or min(m, n), m, n)
            row = dict(method=label, case=name, m=m, n=n, batch=b, streams=k, snr_db=snr_db, ok=False, error=None)
            try:
                start = time.perf_counter()
                s, v = fn(h, k)
                row['host_us_per_matrix'] = (time.perf_counter() - start)/b*1e6
                if callable(fn.timing):
                    row.update(fn.timing())
                met = precoding_metrics(h, s, v, k, snr_db)
                for key in ('capacity_loss_db', 'angle_deg', 'sigma_err_db'):
                    row[f'{key}_p{PERCENTILE}'] = float(np.percentile(met[key], PERCENTILE))
                    row[f'{key}_max'] = float(np.max(met[key]))
                row['ok'] = bool(row[f'capacity_loss_db_p{PERCENTILE}'] <= CAPACITY_LOSS_LIMIT_DB
                                 and row[f'angle_deg_p{PERCENTILE}'] <= ANGLE_LIMIT_DEG)
            except Exception as exc:          # one failing case must not hide the rest
                row['error'] = f'{type(exc).__name__}: {exc}'
            rows.append(row)
            if verbose:
                print(_line(row), flush=True)
    return rows


def _line(r):
    if r['error']:
        return f"{r['method']:<14} {r['case']:<20} ERROR {r['error']}"
    p = PERCENTILE
    return (f"{r['method']:<14} {r['case']:<20} {'ok  ' if r['ok'] else 'FAIL'} "
            f"loss p{p} {r[f'capacity_loss_db_p{p}']:.4f} dB (max {r[f'capacity_loss_db_max']:.4f})  "
            f"angle p{p} {r[f'angle_deg_p{p}']:.3f}°  σ err p{p} {r[f'sigma_err_db_p{p}']:.4f} dB  "
            + (f"board {r['board_us_per_matrix']:.1f} µs/matrix ({r['board']})" if 'board_us_per_matrix' in r
               else f"host {r['host_us_per_matrix']:.1f} µs/matrix"))


def save(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.json':
        path.write_text(json.dumps(rows, indent=1))
    else:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    return path


def add_parser(sub):
    p = sub.add_parser('mimo', help='batches of small complex channels, precoding metrics (FPGA target)',
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('methods', nargs='+', help='numpy, jc:<word>[:s..][:i..][:g..], jc:dbl, cpu:f32|f64[:s..], remote:<host>/<method>, or any svdlab method')
    p.add_argument('--sizes', default='2x2,4x4,8x8', help='comma-separated MxN (Nrx x Ntx)')
    p.add_argument('--families', default=','.join(FAMILIES), help=f'comma-separated, from {",".join(FAMILIES)}')
    p.add_argument('--batch', type=int, default=512, help='matrices per case')
    p.add_argument('--snr', type=float, default=20., help='total SNR in dB for the capacity metric')
    p.add_argument('--streams', type=int, help='precoded streams k (default min(m, n))')
    p.add_argument('--corpus', action='append', help='.npy file with (B, m, n) channels; repeatable')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--csv', help='save all rows (.csv or .json)')
    p.set_defaults(run=main_args)
    return p


def main_args(args):
    print(f'pass = p{PERCENTILE} capacity loss <= {CAPACITY_LOSS_LIMIT_DB} dB and p{PERCENTILE} angle <= '
          f'{ANGLE_LIMIT_DEG}° (streams separated by >= {SEPARATION:.0%}); SNR {args.snr} dB; '
          'host time is the model on this machine, not the FPGA\n')
    try:
        rows = run(args.methods, args.sizes.split(','), args.families.split(','), args.batch, args.snr,
                   args.streams, args.corpus, args.seed)
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    if args.csv:
        print(f'Saved {save(rows, args.csv).resolve()}')
    return 0 if all(r['ok'] for r in rows) else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m svdlab.mimo')
    sub = p.add_subparsers(dest='command', required=True)
    add_parser(sub)
    args = p.parse_args(['mimo'] + list(sys.argv[1:] if argv is None else argv))
    return args.run(args)


if __name__ == '__main__':
    sys.exit(main())
