"""MIMO workload and the FPGA Jacobi-CORDIC model (svdlab.mimo, svdlab.fixedpoint)."""
import shutil
import unittest
import numpy as np
from svdlab import mimo


def _model_available():
    if not shutil.which('g++'):
        return False
    try:
        from svdlab.fixedpoint import hls_include
        hls_include()
        return True
    except Exception:
        return False


class ChannelTests(unittest.TestCase):
    def test_shapes_power_and_reproducibility(self):
        for family in mimo.FAMILIES:
            h = mimo.channels(4, 2, family, batch=2000, seed=1)
            self.assertEqual(h.shape, (2000, 4, 2))
            self.assertAlmostEqual(float(np.mean(np.abs(h)**2)), 1., delta=.1, msg=family)
            np.testing.assert_array_equal(h, mimo.channels(4, 2, family, batch=2000, seed=1))

    def test_correlation_worsens_conditioning(self):
        cond = lambda f: np.median(np.linalg.cond(mimo.channels(4, 4, f, batch=500)))
        self.assertGreater(cond('corr095'), 3*cond('iid'))


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.h = mimo.channels(4, 4, 'iid', batch=64)
        _, self.s, vh = np.linalg.svd(self.h)
        self.v = np.conj(np.swapaxes(vh, -1, -2))

    def test_exact_svd_loses_nothing(self):
        m = mimo.precoding_metrics(self.h, self.s, self.v, 4)
        self.assertLess(m['capacity_loss_db'].max(), 1e-9)
        self.assertLess(m['angle_deg'].max(), 1e-5)
        self.assertLess(m['sigma_err_db'].max(), 1e-9)

    def test_phase_of_singular_vectors_does_not_matter(self):
        phases = np.exp(1j*np.random.default_rng(0).uniform(0, 2*np.pi, (64, 1, 4)))
        m = mimo.precoding_metrics(self.h, self.s, self.v*phases, 4)
        self.assertLess(m['capacity_loss_db'].max(), 1e-9)
        self.assertLess(m['angle_deg'].max(), 1e-5)

    def test_identity_precoder_loses_capacity(self):
        eye = np.broadcast_to(np.eye(4), self.v.shape)
        m = mimo.precoding_metrics(self.h, self.s, eye, 2)       # 2 streams through the wrong ports
        self.assertGreater(np.median(m['capacity_loss_db']), .5)

    def test_numpy_method_passes(self):
        rows = mimo.run(['numpy'], sizes=('2x2', '4x4'), batch=32, verbose=False)
        self.assertTrue(all(r['ok'] for r in rows), rows)


@unittest.skipUnless(_model_available(), 'needs g++ and the ap_fixed headers (git clone or SVDLAB_HLS_INCLUDE)')
class FixedPointModelTests(unittest.TestCase):
    def test_double_model_matches_lapack(self):
        from svdlab.fixedpoint import jacobi_cordic
        h = mimo.channels(4, 4, 'corr07', batch=32)
        u, s, vh = jacobi_cordic(word=None)(h)
        np.testing.assert_allclose(s, np.linalg.svd(h, compute_uv=False), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose((u*s[:, None, :]) @ vh, h, atol=1e-10)

    def test_real_and_single_matrix_input(self):
        from svdlab.fixedpoint import jacobi_cordic
        a = np.random.default_rng(3).standard_normal((5, 3))
        u, s, vh = jacobi_cordic(word=None)(a, 3)
        self.assertEqual((u.shape, s.shape, vh.shape), ((5, 3), (3,), (3, 3)))
        self.assertFalse(np.iscomplexobj(vh))
        np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), rtol=1e-10)

    def test_18_bit_4x4_meets_the_kernel_thresholds(self):
        rows = mimo.run(['jc:18:s4'], sizes=('4x4',), batch=128, verbose=False)
        self.assertTrue(all(r['ok'] for r in rows), [(r['case'], r['angle_deg_p99']) for r in rows])

    def test_fewer_bits_cost_accuracy(self):
        rows = {r['method']: r for r in mimo.run(['jc:12', 'jc:20'], sizes=('4x4',), families=('iid',),
                                                 batch=64, verbose=False)}
        self.assertGreater(rows['jc:12']['angle_deg_p99'], 5*rows['jc:20']['angle_deg_p99'])


if __name__ == '__main__':
    unittest.main()


class RemoteRunnerTests(unittest.TestCase):
    """The board runner, served on localhost: same answers, the board's own timing."""

    def test_numpy_through_the_runner(self):
        import threading
        from svdlab import remote
        server = remote.make_server(0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            address = f'127.0.0.1:{server.server_address[1]}'
            self.assertIn('cores', remote.request(address, dict(op='info'))[0]['info'])
            rows = mimo.run([f'remote:{address}/numpy'], sizes=('4x4',), families=('iid',), batch=16,
                            verbose=False)
            self.assertTrue(rows[0]['ok'], rows)
            self.assertGreater(rows[0]['board_us_per_matrix'], 0)
            with self.assertRaises(RuntimeError):
                remote.request(address, dict(op='svd', method='no-such-method'), [('h', np.zeros((1, 2, 2)))])
        finally:
            server.shutdown()
            server.server_close()
