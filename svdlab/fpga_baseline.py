"""Real 2x2 SVD and input quantization study; not a fixed-point SVD or RTL model."""
from dataclasses import dataclass
import math
import numpy as np


def matrix2(a):
    """Accept only finite real 2x2 inputs; never silently discard imaginary parts."""
    if hasattr(a, 'detach'):
        if a.device.type != 'cpu':
            raise ValueError('This educational baseline is CPU-only')
        a = a.detach().numpy()
    raw = np.asarray(a)
    if raw.shape != (2, 2) or np.iscomplexobj(raw):
        raise ValueError('Expected a real 2x2 matrix')
    a = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('Matrix entries must be finite')
    return a


def svd2(a, rank=2):
    """Scaled one-sided Jacobi rotation, with an explicit orthogonal completion.

    NumPy SVD/eigh are not used. sqrt, hypot, atan2, sin and cos are floating-point
    host operations; their hardware implementations remain future work.
    """
    a = matrix2(a)
    if isinstance(rank, bool) or rank not in (1, 2):
        raise ValueError('rank must be 1 or 2')
    rank = int(rank)
    scale = float(np.max(np.abs(a)))
    if scale == 0:
        return np.eye(2)[:, :rank], np.zeros(rank), np.eye(2)[:rank]
    b = a / scale
    alpha, beta = b[:, 0] @ b[:, 0], b[:, 1] @ b[:, 1]
    gamma = b[:, 0] @ b[:, 1]
    theta = 0.5 * math.atan2(2 * gamma, alpha - beta)
    c, s = math.cos(theta), math.sin(theta)
    v = np.array([[c, -s], [s, c]])
    rotated = b @ v
    sigma0 = math.hypot(*rotated[:, 0])
    u0 = rotated[:, 0] / sigma0
    u1 = np.array([-u0[1], u0[0]])
    sigma1 = float(u1 @ rotated[:, 1])
    if sigma1 < 0:
        u1 = -u1
        sigma1 = -sigma1
    singular = np.array([sigma0, sigma1]) * scale
    if not np.isfinite(singular).all():
        raise ValueError('Singular values exceed float64 range')
    order = np.argsort(-singular, kind='stable')
    return np.column_stack((u0, u1))[:, order[:rank]], singular[order[:rank]], v[:, order[:rank]].T


@dataclass(frozen=True)
class InputFormat:
    """Signed W-bit integer / 2**F; ties-to-even rounding, then saturation."""
    width: int = 16
    fraction: int = 12

    def __post_init__(self):
        if type(self.width) is not int or type(self.fraction) is not int:
            raise ValueError('width and fraction must be integers')
        if not 3 <= self.width <= 24 or not 0 <= self.fraction <= self.width - 2:
            raise ValueError('Require 3 <= width <= 24 and 0 <= fraction <= width - 2')

    def encode(self, a):
        a = matrix2(a)
        low, high = -(1 << (self.width - 1)), (1 << (self.width - 1)) - 1
        step = 2.0 ** -self.fraction
        # Clip before scaling to avoid overflow on finite but very large inputs.
        rounded = np.rint(np.clip(a, (low - 1) * step, (high + 1) * step) / step)
        clipped = int(np.count_nonzero((rounded < low) | (rounded > high)))
        codes = np.clip(rounded, low, high).astype(np.int64)
        return codes, codes.astype(np.float64) * step, clipped


def errors(a, result):
    a = matrix2(a)
    u, s, vh = result
    scale = float(np.max(np.abs(a))) or 1.0
    scaled = a / scale
    scaled_s = s / scale
    norm = float(np.linalg.norm(scaled))
    residual = float(np.linalg.norm(scaled - (u * scaled_s) @ vh))
    reference = np.linalg.svd(scaled, compute_uv=False)
    return {
        'reconstruction_relative_fro': residual / norm if norm else residual,
        'orthogonality_u_fro': float(np.linalg.norm(u.T @ u - np.eye(len(s)))),
        'orthogonality_v_fro': float(np.linalg.norm(vh @ vh.T - np.eye(len(s)))),
        'spectrum_error_over_sigma1': float(np.max(np.abs(scaled_s - reference[:len(s)]))) / reference[0] if reference[0] else float(np.max(np.abs(scaled_s))),
    }



def study(a, width=16, fraction=12):
    """Separate error relative to original input from error solving quantized input."""
    a = matrix2(a)
    fmt = InputFormat(width, fraction)
    codes, quantized, clipped = fmt.encode(a)
    result = svd2(quantized)
    return {
        'schema_version': 1, 'model': 'input_quantization_then_float64_svd',
        'width': width, 'fraction': fraction, 'rounding': 'ties_to_even',
        'overflow': 'saturate', 'saturated_entries': clipped,
        'input': a.tolist(), 'integer_codes': codes.tolist(), 'quantized_input': quantized.tolist(),
        'u': result[0].tolist(), 's': result[1].tolist(), 'vh': result[2].tolist(),
        'against_original': errors(a, result), 'against_quantized': errors(quantized, result),
        'hardware_verified': False,
    }
