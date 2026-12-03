"""My SVD. Replace the body of svd() with your own method, then check it:

    python -m svdlab check my_svd.py --quick              # small matrices, a few seconds on the CPU
    python -m svdlab check my_svd.py --compare torch      # the full set, next to torch

The contract: take a torch tensor `a` of shape (m, n), real or complex, and an int `rank`;
return U (m, k), s (k,), Vh (k, n) with k >= rank, where
  * s is real, >= 0 and sorted largest first,
  * U has orthonormal columns and Vh orthonormal rows (Vh is V conjugate-transposed, V.mH),
  * a ≈ U @ diag(s) @ Vh.
Do not write into `a` (work on a.clone()). Extra columns beyond `rank` are cut off for you.

The body below is a working starting point: QR first, then a small SVD of the triangular
factor. Swap any step for your own code; svdlab.blocks has ready-made pieces
(python -m svdlab list shows them).
"""
import torch


def svd(a, rank):
    wide = a.shape[0] < a.shape[1]
    if wide:                                   # work on a tall matrix: svd(a) = transpose of svd(a.mH)
        a = a.mH
    q, r = torch.linalg.qr(a)                  # step 1: a = Q R, R is small and square (n x n)
    u_r, s, vh = torch.linalg.svd(r)           # step 2: SVD of R  <- replace with your own method
    u = q @ u_r                                # step 3: a = (Q U_r) diag(s) Vh
    if wide:
        u, vh = vh.mH, u.mH
    return u[:, :rank], s[:rank], vh[:rank]
