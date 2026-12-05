"""This module holds real linear-algebra escapes for domain-wall fermion spectra.

`slab_eigh` evaluates the real symmetric matrix elements of a self-adjoint simplicial slab
Hamiltonian over an orthonormal `dirac_adjoint` basis, solves the symmetric eigenproblem with
`numpy.linalg.eigh`, and returns ascending `Scalar+` energies alongside `SliceFermion+` eigenmodes.
`chain_least_energies` solves the symmetric eigenproblem of a `ChainMap` Hamiltonian on a
`MultiChain` template and returns the `n_levels` smallest nonnegative `Scalar+` energies, taking
one value from each opposite-sign pair.
"""

from __future__ import annotations

import numpy as np

from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor


# --- plumbing -------------------------------------------------------------------------
def slab_eigh(
    basis: Extensor,
    image: Extensor,
) -> tuple[Extensor, Extensor]:
    """The ascending real eigenvalues (`[2 * n_s] Scalar+`) and normalized eigenmodes
    (`[2 * n_s, n_s] SliceFermion+`) solve a self-adjoint slab Hamiltonian from its action `image`
    on an orthonormal `dirac_adjoint` basis `basis`."""
    mv = basis.context.multivector
    basis_adjoint = mv.t * basis.reverse() * mv.t.inverse()                   # [2 * n_s, n_s] SliceFermion+
    matrix = basis_adjoint[:, None, :].scalar_product(image[None, :, :]).sum(axis=-1).to_array()  # [2 * n_s, 2 * n_s]
    symmetric = 0.5 * (matrix + matrix.T)                                     # [2 * n_s, 2 * n_s]
    values, vectors = np.linalg.eigh(symmetric)                               # [2 * n_s], [2 * n_s, 2 * n_s]
    energies = values * mv.scalar()                                           # [2 * n_s] Scalar+
    modes = (vectors.T[:, :, None] * basis[None, :, :]).sum(axis=1)           # [2 * n_s, n_s] SliceFermion+
    return energies, modes


def chain_least_energies(
    operator: ChainMap,
    template: MultiChain,
    n_levels: int,
) -> Extensor:
    """The smallest `n_levels` distinct nonnegative energies (`[n_levels] Scalar+`) are extracted
    from a symmetric `ChainMap` Hamiltonian `operator` whose eigenvalues appear in opposite-sign
    pairs on `template`."""
    linear_op = operator.to_linear_operator(template)
    matrix = linear_op.matmat(np.eye(template.size))                          # [size, size]
    symmetric = 0.5 * (matrix + matrix.T)                                     # [size, size]
    values = np.sort(np.abs(np.linalg.eigvalsh(symmetric)))                   # [size]
    levels = values[::2][:n_levels]                                           # [n_levels]
    return template.context.multivector.scalar(levels[:, None])
