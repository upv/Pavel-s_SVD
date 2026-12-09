"""Run svdlab methods on a board (the Zynq-7020) and time them there.

The board runs a small server that needs Python 3, NumPy and g++ only:

    python -m svdlab remote deploy zynq@192.168.0.50     # copy the runner, start it (ssh keys)
    python -m svdlab remote info 192.168.0.50            # CPU, NumPy, what the runner can do
    python -m svdlab mimo remote:192.168.0.50/numpy remote:192.168.0.50/cpu:f32 --sizes 4x4

The host sends a batch of matrices; the board computes them `repeat` times, keeps the result
of the first call and reports the median time per matrix, so the network is not timed (for the
C methods only the kernel call is timed: no scaling, no U formed on the board).
Accuracy is scored on the host, by the same code as every other method.
Methods on the board: numpy, jc:... (FPGA model), cpu:f32|f64 (Jacobi for the CPU), and later
pl:... (the kernel in the programmable logic).

Protocol: each message is a 4-byte big-endian length, a JSON header, then the raw bytes of the
arrays the header lists (name, dtype, shape) in order. One request, one reply, then close.
"""
import argparse
import json
import os
import platform
import socket
import socketserver
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
import numpy as np

PORT = 5525
ROOT = Path(__file__).resolve().parent.parent          # repository (or bundle) root


def _send(sock, header, arrays=()):
    header = dict(header, arrays=[dict(name=k, dtype=str(v.dtype), shape=list(v.shape)) for k, v in arrays])
    blob = json.dumps(header).encode()
    sock.sendall(struct.pack('>I', len(blob)) + blob)
    for _, a in arrays:
        sock.sendall(np.ascontiguousarray(a).tobytes())


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError('connection closed mid-message')
        buf += chunk
    return bytes(buf)


def _recv(sock):
    n, = struct.unpack('>I', _recv_exact(sock, 4))
    header = json.loads(_recv_exact(sock, n))
    arrays = {}
    for spec in header.pop('arrays', []):
        dtype, shape = np.dtype(spec['dtype']), tuple(spec['shape'])
        size = int(np.prod(shape))*dtype.itemsize
        arrays[spec['name']] = np.frombuffer(_recv_exact(sock, size), dtype=dtype).reshape(shape)
    return header, arrays


# ---------------------------------------------------------------- board side

def _local_methods():
    """svdlab/fixedpoint.py, imported by path so the board needs neither torch nor the package."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('svdlab_fixedpoint', Path(__file__).with_name('fixedpoint.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def board_info():
    cpu = ''
    try:
        lines = Path('/proc/cpuinfo').read_text().splitlines()
        models = [l.split(':', 1)[1].strip() for l in lines if l.lower().startswith(('model name', 'hardware'))]
        cpu = models[0] if models else ''
    except OSError:
        pass
    return dict(host=platform.node(), machine=platform.machine(), cpu=cpu, cores=os.cpu_count(),
                python=platform.python_version(), numpy=np.__version__,
                threads=os.environ.get('OPENBLAS_NUM_THREADS', 'default'))


class _Handler(socketserver.BaseRequestHandler):
    methods = {}
    fixedpoint = None

    def handle(self):
        try:
            header, arrays = _recv(self.request)
            if header['op'] == 'info':
                _send(self.request, dict(ok=True, info=board_info()))
                return
            if header['op'] != 'svd':
                raise ValueError(f"unknown op {header['op']!r}")
            spec = header['method']
            if spec not in self.methods:
                self.methods[spec] = self.fixedpoint.make_method(spec)
            fn = self.methods[spec]
            h, rank = arrays['h'], header.get('rank')
            for _ in range(header.get('warmup', 1)):
                fn(h, rank)
            times = []
            result = None
            for _ in range(max(1, header.get('repeat', 3))):
                start = time.perf_counter()
                out = fn(h, rank)
                # C methods report their kernel call alone (no scaling, no U on the host).
                times.append(getattr(fn, 'kernel_seconds', None) or time.perf_counter() - start)
                result = result or out
            u, s, vh = (np.asarray(x) for x in result)
            b = h.shape[0] if h.ndim == 3 else 1
            _send(self.request, dict(ok=True, us_per_matrix=float(np.median(times))/b*1e6,
                                     runs=len(times), batch=b, info=board_info()),
                  [('u', u), ('s', s), ('vh', vh)])
        except Exception as exc:          # report, keep serving
            try:
                _send(self.request, dict(ok=False, error=f'{type(exc).__name__}: {exc}'))
            except OSError:
                pass


def make_server(port=PORT, threads=1):
    """A TCP server on 0.0.0.0:port (0: any free port). threads: BLAS threads (1 = one core)."""
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(var, str(threads))
    headers = ROOT / 'thirdparty' / 'hls_apt' / 'include'
    if headers.is_dir():
        os.environ.setdefault('SVDLAB_HLS_INCLUDE', str(headers))
    _Handler.fixedpoint = _local_methods()
    socketserver.TCPServer.allow_reuse_address = True
    return socketserver.TCPServer(('0.0.0.0', port), _Handler)


def serve(port=PORT, threads=1):
    """Serve forever (on the board)."""
    with make_server(port, threads) as server:
        print(f'svdlab runner on port {server.server_address[1]}: {board_info()}', flush=True)
        server.serve_forever()


# ---------------------------------------------------------------- host side

def _address(text):
    host, _, port = text.partition(':')
    return host, int(port or PORT)


def request(address, header, arrays=(), timeout=600):
    with socket.create_connection(_address(address), timeout=timeout) as sock:
        _send(sock, header, arrays)
        reply, out = _recv(sock)
    if not reply.get('ok'):
        raise RuntimeError(f"board {address}: {reply.get('error')}")
    return reply, out


class RemoteMethod:
    """`remote:<host>[:<port>]/<method>` as an svd(H, rank) function; .timing() = the board's numbers."""

    def __init__(self, spec, repeat=3, warmup=1):
        address, _, self.method = spec[len('remote:'):].partition('/')
        if not address or not self.method:
            raise ValueError(f'Expected remote:<host>[:<port>]/<method>, got {spec!r}')
        self.address, self.repeat, self.warmup = address, repeat, warmup
        self.__name__ = spec
        self.last = None

    def __call__(self, h, rank=None):
        x = np.asarray(h.detach().cpu().numpy() if hasattr(h, 'detach') else h)
        reply, out = request(self.address, dict(op='svd', method=self.method, rank=rank,
                                                repeat=self.repeat, warmup=self.warmup), [('h', x)])
        self.last = reply
        return out['u'], out['s'], out['vh']

    def timing(self):
        if not self.last:
            return {}
        info = self.last['info']
        return dict(board_us_per_matrix=self.last['us_per_matrix'],
                    board=f"{info['cpu'] or info['machine']}, BLAS threads {info['threads']}")


def bundle(path):
    """A tar.gz with what the runner needs: svdlab/{remote,fixedpoint}.py, fpga/, the ap_fixed headers."""
    hls_include = _local_methods().hls_include
    with tarfile.open(path, 'w:gz') as tar:
        for name in ('remote.py', 'fixedpoint.py'):
            tar.add(Path(__file__).with_name(name), f'svdlab/{name}')
        tar.add(ROOT / 'fpga', 'fpga', filter=lambda t: None if t.name.endswith(('.o', '.so')) else t)
        tar.add(hls_include(), 'thirdparty/hls_apt/include')
    return path


def deploy(target, port=PORT, directory='svdlab-runner', threads=1):
    """Copy the runner to `user@host` (ssh keys) and (re)start it in the background there."""
    with tempfile.TemporaryDirectory() as tmp:
        archive = bundle(Path(tmp) / 'runner.tgz')
        subprocess.run(['scp', '-q', str(archive), f'{target}:/tmp/svdlab-runner.tgz'], check=True)
    script = (f'set -e; mkdir -p {directory}; tar -xzf /tmp/svdlab-runner.tgz -C {directory}; '
              f'pkill -f "svdlab/remote.py serve" || true; cd {directory}; '
              f'nohup python3 svdlab/remote.py serve --port {port} --threads {threads} > runner.log 2>&1 & '
              'sleep 2; cat runner.log')
    subprocess.run(['ssh', target, script], check=True)


def add_parser(sub):
    p = sub.add_parser('remote', help='run methods on a board: deploy the runner, show its info',
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='remote_command', required=True)
    d = s.add_parser('deploy', help='copy the runner to user@host over ssh and start it')
    d.add_argument('target')
    d.add_argument('--port', type=int, default=PORT)
    d.add_argument('--threads', type=int, default=1, help='BLAS threads on the board')
    i = s.add_parser('info', help="the board's CPU, NumPy and runner")
    i.add_argument('address', help='host[:port]')
    v = s.add_parser('serve', help='run the server (on the board)')
    v.add_argument('--port', type=int, default=PORT)
    v.add_argument('--threads', type=int, default=1)
    p.set_defaults(run=main_args)
    return p


def main_args(args):
    if args.remote_command == 'serve':
        serve(args.port, args.threads)
    elif args.remote_command == 'deploy':
        deploy(args.target, args.port, threads=args.threads)
    else:
        print(json.dumps(request(args.address, dict(op='info'))[0]['info'], indent=1))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog='remote.py')
    sub = p.add_subparsers(dest='command', required=True)
    add_parser(sub)
    args = p.parse_args(['remote'] + list(sys.argv[1:] if argv is None else argv))
    return args.run(args)


if __name__ == '__main__':
    sys.exit(main())
