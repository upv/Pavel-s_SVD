"""Numerical contract and hardware-boundary tests for the educational baseline."""
import unittest
import numpy as np
from svdlab.fpga_baseline import InputFormat, errors, study, svd2


class FPGABaseline(unittest.TestCase):
    def test_float_reference_and_degenerate_cases(self):
        rng = np.random.default_rng(7020)
        cases = [np.zeros((2, 2)), np.eye(2), -np.eye(2), [[0, 0], [1, 0]],
                 [[1, 2], [2, 4]], [[0, 1], [-1, 0]], np.diag([1, 1e-14])]
        cases += list(rng.normal(size=(250, 2, 2)))
        for a in cases:
            with self.subTest(a=a):
                result = svd2(a)
                self.assertTrue(np.all(result[1] >= 0))
                self.assertTrue(np.all(np.diff(result[1]) <= 0))
                for name, value in errors(a, result).items():
                    self.assertLess(value, 3e-14, name)

    def test_extreme_scales(self):
        for scale in (1e-200, 1e200):
            a = np.array([[1., .3], [-.2, .7]]) * scale
            u, s, vh = svd2(a)
            np.testing.assert_allclose((u * (s / scale)) @ vh, a / scale, atol=1e-14)
            for value in errors(a, (u, s, vh)).values():
                self.assertLess(value, 3e-14)

    def test_rank_one_is_optimal(self):
        a = np.array([[1., .3], [-.2, .7]])
        u, s, vh = svd2(a, rank=1)
        self.assertAlmostEqual(np.linalg.norm(a - (u * s) @ vh), np.linalg.svd(a, compute_uv=False)[1])

    def test_rounding_ties_and_saturation(self):
        fmt = InputFormat(4, 1)
        codes, _, clipped = fmt.encode([[.25, .75], [-.25, -.75]])
        np.testing.assert_array_equal(codes, [[0, 2], [0, -2]])
        self.assertEqual(clipped, 0)
        codes, _, clipped = fmt.encode([[100, -100], [3.5, -4]])
        np.testing.assert_array_equal(codes, [[7, -8], [7, -8]])
        self.assertEqual(clipped, 2)

    def test_quantization_error_is_not_solver_error(self):
        r = study([[1.1, .3], [-.2, .7]], 16, 4)
        self.assertGreater(r['against_original']['reconstruction_relative_fro'], .001)
        self.assertLess(r['against_quantized']['reconstruction_relative_fro'], 1e-14)
        self.assertFalse(r['hardware_verified'])
        r = study([[.001, 0], [0, -.001]], 8, 2)
        self.assertEqual(r['against_original']['reconstruction_relative_fro'], 1)

    def test_reject_unsupported_input(self):
        for a in (np.eye(3), np.eye(2, dtype=complex), [[np.nan, 0], [0, 1]], [[np.inf, 0], [0, 1]]):
            with self.assertRaises(ValueError):
                svd2(a)
        for rank in (0, 3, True):
            with self.assertRaises(ValueError):
                svd2(np.eye(2), rank)
        for pair in ((2, 0), (16, 15), (16, -1), (16.0, 12)):
            with self.assertRaises(ValueError):
                InputFormat(*pair)


if __name__ == '__main__':
    unittest.main()
