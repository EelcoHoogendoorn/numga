"""This module provides contained real numerical escapes for the covalent hydrogen molecule examples.

`chain_eigsh` extracts ascending eigenpairs of a symmetric `ChainMap` on a `MultiChain` subspace through SciPy's sparse Lanczos solver (using shift-invert factorization when `shift` is supplied), returning typed `Scalar+` eigenvalues and unpacked `MultiChain` modes. An iterative eigen-solver works on one extensor, so `stacked` lays the cells of every grade of a `MultiChain` side by side and `unstacked` hands them back. On a periodic cubical torus the lattice Laplacian `d0.adjugate() * d0 / spacing ** 2` is diagonal in the torus's Fourier basis: `lattice_wavenumbers_squared` gives its diagonal there, `lattice_filter` multiplies a field by a function of it, which is the eigen-solve's preconditioner, and `lattice_poisson` divides a vertex density by it, which is the linear solve for a potential. Neither Fourier transform takes a derivative: the electron's equation takes its differences from the coboundary.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh

from numga import concatenate
from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor
from numga.sparse import SparseExtensor
from numga.topology import Cubical


# --- plumbing -------------------------------------------------------------------------
def _chainmap_to_csc(operator: ChainMap, template: MultiChain) -> csc_matrix:
    """Sparse assembly converts a `ChainMap` on `template` into a real CSC matrix for shift-invert solves."""
    offsets: dict[int, tuple[int, int]] = {}
    cursor = 0
    for grade, chain in template.items():
        offsets[grade] = (cursor, chain.gatype.structural_shape[-1])
        cursor += math.prod(chain.structural_shape)

    rows_all, cols_all, data_all = [], [], []
    for (dst, src), block in operator.blocks.items():
        if dst not in offsets or src not in offsets:
            continue
        dst_off, n_dst = offsets[dst]
        src_off, n_src = offsets[src]
        nnz = len(block.rows)
        r_base = dst_off + block.rows * n_dst
        c_base = src_off + block.columns * n_src
        if isinstance(block, SparseExtensor) and block.gatype.arity == 1:
            values = np.asarray(block.cells.kernel, dtype=float)
            rr = r_base[:, None, None] + np.arange(n_dst)[None, :, None]
            cc = c_base[:, None, None] + np.arange(n_src)[None, None, :]
            rows_all.append(np.broadcast_to(rr, (nnz, n_dst, n_src)).ravel())
            cols_all.append(np.broadcast_to(cc, (nnz, n_dst, n_src)).ravel())
            data_all.append(values.ravel())
        else:
            raw = np.asarray(block.cells.kernel if isinstance(block, SparseExtensor) else block.cells, dtype=float).ravel()
            rr = r_base[:, None] + np.arange(n_dst)[None, :]
            cc = c_base[:, None] + np.arange(n_src)[None, :]
            rows_all.append(rr.ravel())
            cols_all.append(cc.ravel())
            data_all.append(np.repeat(raw, n_dst))
    return csc_matrix(
        (np.concatenate(data_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
        shape=(cursor, cursor),
    )


def chain_eigsh(
    operator: ChainMap,
    template: MultiChain,
    n_modes: int,
    shift: float | Extensor | None,
) -> tuple[Extensor, MultiChain]:
    """Sparse Lanczos diagonalization computes ascending eigenvalues (`[n_modes] Scalar+`) and unpacked modes (`[n_modes] MultiChain`) of a symmetric `ChainMap` on `template`, taking the smallest algebraic values when `shift` is `None` or the values nearest `shift` by shift-invert factorization."""
    # The solve runs in double whatever precision the fields are held in, as the reference's small problems do.
    matrix = _chainmap_to_csc(operator, template).astype(np.float64)
    # ARPACK starts from a random vector of its own; a fixed start makes the basis it returns for a degenerate level,
    # and every state picked from that basis, the same in every run.
    start = np.random.default_rng(0).standard_normal(matrix.shape[0])
    if shift is None:
        values, vectors = eigsh(matrix, k=n_modes, which="SA", v0=start)      # [n_modes], [size, n_modes]
    else:
        sigma = float(shift.to_array()) if isinstance(shift, Extensor) else float(shift)
        values, vectors = eigsh(matrix, k=n_modes, sigma=sigma, which="LM", v0=start)   # [n_modes], [size, n_modes]
    order = np.argsort(values)                                                # [n_modes]
    eigenvalues = template.context.multivector.scalar(values[order, None])    # [n_modes] Scalar+
    modes = template.unpack(vectors[:, order].T)
    return eigenvalues, modes


def stacked(chain: MultiChain) -> Extensor:
    """The values of `chain` on all its cells side by side, grade after grade (`[..., N] T`)."""
    return concatenate([cells.batch() for cells in chain], axis=-1)


def unstacked(cells: Extensor, cubical: Cubical) -> MultiChain:
    """Values on all cells side by side (`[..., N] T`), handed back to the cells of each grade of `cubical`."""
    bounds = np.cumsum((0,) + cubical.n_elements).tolist()
    return MultiChain(*(cells[..., start:stop].field() for start, stop in zip(bounds[:-1], bounds[1:])))


def lattice_wavenumbers_squared(cubical: Cubical, spacing: float) -> np.ndarray:
    """The lattice Laplacian `d0.adjugate() * d0 / spacing ** 2` of `cubical` in its Fourier basis (`[*shape]`), where it is diagonal."""
    along_axes = [(2.0 / spacing * np.sin(np.pi * np.fft.fftfreq(n))) ** 2 for n in cubical.shape]
    return sum(np.meshgrid(*along_axes, indexing="ij"))


def lattice_filter(cells: Extensor, cubical: Cubical, weights: np.ndarray) -> Extensor:
    """Every component of `cells` (`[..., n_cells] T`, the cells of each kind in the order of their anchor vertices) multiplied by `weights` (`[*shape]`) in the Fourier basis of `cubical`."""
    xp = cells.context.xp
    n_dim = cubical.n_dim

    def transform(data):
        grid = xp.reshape(data, data.shape[:-2] + (-1,) + cubical.shape + data.shape[-1:])
        grid_axes = tuple(range(grid.ndim - 1 - n_dim, grid.ndim - 1))
        # The weights in the field's own precision, so that the filtered field keeps it.
        weighed = xp.fft.fftn(grid, axes=grid_axes) * xp.asarray(weights, dtype=data.dtype)[..., None]
        return xp.reshape(xp.fft.ifftn(weighed, axes=grid_axes).real, data.shape)

    return cells.map_kernel(transform, preserve_traits=True)


def lattice_poisson(density: Extensor, cubical: Cubical, spacing: float) -> Extensor:
    """The potential of zero mean (`[...] Scalar+[V]`) whose lattice Laplacian `d0.adjugate() * d0 / spacing ** 2` is `4 pi` times `density` (`[...] Scalar+[V]`) less its mean, solved in the Fourier basis of `cubical`, where that Laplacian is diagonal."""
    laplacian = lattice_wavenumbers_squared(cubical, spacing)                 # [*shape]
    enclosed = laplacian > 0.0
    return lattice_filter(density, cubical, np.where(enclosed, 4.0 * np.pi / np.where(enclosed, laplacian, 1.0), 0.0))
