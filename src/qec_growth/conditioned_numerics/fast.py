"""Dense BLAS evaluation for the verified full-KL hybrid solver.

The objective, perturbation distribution, stopping checks, and LM polishing
policy are unchanged. Dense operators are prepared once before the restart
budget is divided; that preparation is charged to the requested total time.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular


class DenseBLASObjective:
    """Original dense KL objective with its gradient reduced by one GEMM."""

    def __init__(self, operators):
        self.operators = np.asarray(operators, dtype=complex)
        if self.operators.ndim != 3 or self.operators.shape[1] != self.operators.shape[2]:
            raise ValueError("operators must have shape (rank,D,D)")

    def loss_gradient(self, v):
        v = np.asarray(v, dtype=complex)
        d, k = v.shape
        av = self.operators @ v
        blocks = v.conj().T @ av
        blocks -= np.trace(blocks, axis1=1, axis2=2)[:, None, None] * np.eye(k) / k
        blocks = (blocks + blocks.conj().transpose(0, 2, 1)) / 2
        loss = float(np.vdot(blocks, blocks).real / k)
        gradient = (4.0/k) * (av.transpose(1, 0, 2).reshape(d, -1) @
                              blocks.reshape(len(blocks)*k, k))
        return loss, gradient

    def qr_loss_gradient(self, x):
        q, r = np.linalg.qr(x, mode='reduced')
        loss, gradient = self.loss_gradient(q)
        gradient -= q @ (q.conj().T @ gradient)
        gradient = solve_triangular(r, gradient.conj().T, lower=False).conj().T
        return loss, gradient
