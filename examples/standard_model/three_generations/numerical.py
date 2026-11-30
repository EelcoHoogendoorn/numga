"""Contained real linear-algebra helpers solve the symmetric cochain eigenproblem and the `Phase+`
singular value decomposition for the magnetized two-torus example.

`chain_eigsh` extracts the lowest eigenpairs of a symmetric `ChainMap` on a `MultiChain` subspace
through SciPy's matrix-free Lanczos solver, returning typed `Scalar+` eigenvalues and unpacked
`MultiChain` modes. `phase_svd` computes the singular value decomposition of a square `Phase+`
matrix in `s+ a+ d+ e+` through a real block SVD, returning `de`-unitary `Phase+` left and right
factor matrices together with ascending nonnegative `Scalar+` singular values.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import eigsh

from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor


# --- plumbing -------------------------------------------------------------------------
def chain_eigsh(
    operator: ChainMap,
    template: MultiChain,
    n_modes: int,
) -> tuple[Extensor, MultiChain]:
    """SciPy's matrix-free Lanczos solver extracts the lowest `n_modes` ascending eigenvalues
    (`[n_modes] Scalar+`) and unpacked modes (`[n_modes] MultiChain`) of symmetric `ChainMap`
    `operator` on `template`."""
    linear_op = operator.to_linear_operator(template)
    values, vectors = eigsh(linear_op, k=n_modes, which="SA")                 # [n_modes], [size, n_modes]
    order = np.argsort(values)                                                # [n_modes]
    eigenvalues = template.context.multivector.scalar(values[order, None])    # [n_modes] Scalar+
    modes = template.unpack(vectors[:, order].T)
    return eigenvalues, modes


def phase_svd(matrix: Extensor) -> tuple[Extensor, Extensor, Extensor]:
    """A real block singular value decomposition factors a square `Phase+` matrix
    (`[n_dim, n_dim] Phase+`) into `de`-unitary `u_left` (`[n_dim, n_dim] Phase+`), ascending
    singular values `sigmas` (`[n_dim] Scalar+`), and `de`-unitary `v_right`
    (`[n_dim, n_dim] Phase+`)."""
    mv = matrix.context.multivector
    scalar_part = matrix.select[0].to_array()                                 # [n_dim, n_dim]
    phase_part = matrix.scalar_product(mv.de.reverse()).to_array()            # [n_dim, n_dim]
    n_dim = scalar_part.shape[0]
    # Real 2n x 2n representation of multiplication by `scalar + phase * de` preserves condition-number accuracy.
    real_block = np.block([[scalar_part, -phase_part], [phase_part, scalar_part]])  # [2 * n_dim, 2 * n_dim]
    u_real, _, _ = np.linalg.svd(real_block)                                  # [2 * n_dim, 2 * n_dim]
    u_ascending = u_real[:, ::-1]                                             # [2 * n_dim, 2 * n_dim]

    # Each singular value appears twice as `{u_k, u_k * de}`; extract one de-orthonormal column per pair.
    u_scalar = np.zeros((n_dim, n_dim))                                       # [n_dim, n_dim]
    u_phase = np.zeros((n_dim, n_dim))                                        # [n_dim, n_dim]
    n_found = 0
    for col in range(2 * n_dim):
        if n_found == n_dim:
            break
        vec_scalar = u_ascending[:n_dim, col].copy()                          # [n_dim]
        vec_phase = u_ascending[n_dim:, col].copy()                           # [n_dim]
        for prev in range(n_found):
            proj_scalar = float(u_scalar[:, prev] @ vec_scalar + u_phase[:, prev] @ vec_phase)
            proj_phase = float(u_scalar[:, prev] @ vec_phase - u_phase[:, prev] @ vec_scalar)
            vec_scalar -= proj_scalar * u_scalar[:, prev] - proj_phase * u_phase[:, prev]
            vec_phase -= proj_scalar * u_phase[:, prev] + proj_phase * u_scalar[:, prev]
        norm = float(np.hypot(np.linalg.norm(vec_scalar), np.linalg.norm(vec_phase)))
        if norm > 1e-6:
            u_scalar[:, n_found] = vec_scalar / norm
            u_phase[:, n_found] = vec_phase / norm
            n_found += 1

    u_left = u_scalar * mv.scalar() + u_phase * mv.de                         # [n_dim, n_dim] Phase+
    # Recover exact singular values and right singular vectors directly inside the Phase algebra.
    weighted_v = (matrix.reverse()[:, :, None] * u_left[:, None, :]).sum(axis=0)  # [n_dim, n_dim] Phase+
    sigmas = weighted_v.scalar_norm_squared().sum(axis=0).square_root()       # [n_dim] Scalar+
    order = sigmas.argsort()
    sigmas = sigmas[order]                                                    # [n_dim] Scalar+
    u_left = u_left[:, order]                                                 # [n_dim, n_dim] Phase+
    weighted_v = weighted_v[:, order]                                         # [n_dim, n_dim] Phase+
    sigma_values = sigmas.to_array()                                          # [n_dim]
    safe_sigma = np.where(sigma_values > 1e-15, sigma_values, 1.0)            # [n_dim]
    v_right = weighted_v / safe_sigma[None, :]                                # [n_dim, n_dim] Phase+
    return u_left, sigmas, v_right
