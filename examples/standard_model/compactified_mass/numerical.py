"""This module holds real numerical escapes for the compactified-mass fermion examples.

`chain_eigsh` extracts eigenpairs of a symmetric `ChainMap` on a `MultiChain` subspace via SciPy's sparse Lanczos solver (using shift-invert factorization when `shift` is supplied), returning typed `Scalar+` eigenvalues and unpacked `MultiChain` modes.

A block eigen-solver works on one extensor with a leading axis of states, so `stacked` lays the cells of every grade of a `MultiChain` side by side and `unstacked` hands them back. The solve converges fast when its residuals are divided by an operator close to the squared Hamiltonian. On a periodic cubical torus that operator is the lattice Laplacian `d0.adjugate() * d0` plus a constant, the same for every kind of cell and every internal component, and it is diagonal in the torus's Fourier basis: `lattice_wavenumbers_squared` gives its diagonal there and `lattice_filter` multiplies a field by a function of it. That Fourier transform is the preconditioner's alone and takes no part in the equation of a fermion held on the cells.

The real orthonormal cosine-sine Fourier helpers (`wavenumber_squared`, `spectral_partial`, `spectral_derivative` and `spectral_filter`) differentiate and precondition a field held whole on the vertices of a `Cubical` torus (`T[V]`), for the levels whose sign is read by a phase that the cells have no place for.
"""

from __future__ import annotations

import math
from functools import cache, reduce
from operator import add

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
    """Assembles a `ChainMap` on `template` into a real sparse CSC matrix for shift-invert solves."""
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
        if isinstance(block, SparseExtensor):
            values = np.asarray(block.cells.kernel, dtype=float)
            rr = r_base[:, None, None] + np.arange(n_dst)[None, :, None]
            cc = c_base[:, None, None] + np.arange(n_src)[None, None, :]
            rows_all.append(np.broadcast_to(rr, (nnz, n_dst, n_src)).ravel())
            cols_all.append(np.broadcast_to(cc, (nnz, n_dst, n_src)).ravel())
            data_all.append(values.ravel())
        else:
            rr = r_base[:, None] + np.arange(n_dst)[None, :]
            cc = c_base[:, None] + np.arange(n_src)[None, :]
            rows_all.append(rr.ravel())
            cols_all.append(cc.ravel())
            data_all.append(np.repeat(np.asarray(block.cells, dtype=float), n_dst))
    return csc_matrix(
        (np.concatenate(data_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
        shape=(cursor, cursor),
    )


def chain_eigsh(
    operator: ChainMap,
    template: MultiChain,
    n_modes: int,
    shift: float | None,
) -> tuple[Extensor, MultiChain]:
    """The ascending eigenvalues (`[n_modes] Scalar+`) and unpacked modes (`[n_modes] MultiChain`)
    of a symmetric `ChainMap` on `template` are computed by sparse Lanczos, finding the smallest
    algebraic values when `shift` is `None` or those nearest `shift` by shift-invert factorization."""
    matrix = _chainmap_to_csc(operator, template)
    if shift is None:
        values, vectors = eigsh(matrix, k=n_modes, which="SA")                # [n_modes], [size, n_modes]
    else:
        values, vectors = eigsh(matrix, k=n_modes, sigma=shift, which="LM")   # [n_modes], [size, n_modes]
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
        weighed = xp.fft.fftn(grid, axes=grid_axes) * xp.asarray(weights)[..., None]
        return xp.reshape(xp.fft.ifftn(weighed, axes=grid_axes).real, data.shape)

    return cells.map_kernel(transform, preserve_traits=True)


@cache
def _real_fourier_1d(n: int, length: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The real orthonormal cosine-sine transform `[n, n]`, skew-symmetric spectral derivative
    `[n, n]`, and spectral wavenumbers `[n]` span a periodic axis of `n` sites over `length`."""
    spacing = length / n
    coords = (np.arange(n) - n // 2) * spacing                                # [n]
    rows = [np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)]
    wavenumbers = [0.0]
    skew = np.zeros((n, n), dtype=np.float64)                                 # [n, n]
    n_pairs = (n - 1) // 2
    col = 1
    for mode in range(1, n_pairs + 1):
        km = 2.0 * np.pi * mode / length
        rows.append(np.sqrt(2.0 / n) * np.cos(km * coords))
        rows.append(np.sqrt(2.0 / n) * np.sin(km * coords))
        wavenumbers.extend([km, km])
        skew[col + 1, col] = -km
        skew[col, col + 1] = km
        col += 2
    if n % 2 == 0:
        rows.append(((-1.0) ** np.arange(n)) / np.sqrt(n))
        wavenumbers.append(np.pi / spacing)
    fourier = np.stack(rows, axis=0)                                          # [n, n]
    derivative = fourier.T @ skew @ fourier                                   # [n, n]
    return fourier, derivative, np.asarray(wavenumbers, dtype=np.float64)


def wavenumber_squared(cubical: Cubical, lengths: tuple[float, ...]) -> np.ndarray:
    """The squared real cosine-sine wavenumbers (`[V]`) span the periodic `cubical` torus of `lengths`."""
    k_axes = [_real_fourier_1d(n, length)[2] for n, length in zip(cubical.shape, lengths)]
    grids = np.meshgrid(*k_axes, indexing="ij")
    return sum(grid ** 2 for grid in grids).reshape(-1)


def _apply_axis_matrix(field: Extensor, shape: tuple[int, ...], matrix: np.ndarray, axis: int) -> Extensor:
    """Contracts a real `[shape[axis], shape[axis]]` matrix along spatial `axis` of a vertex field `T[V]`."""
    xp = field.context.xp
    op = xp.asarray(matrix, dtype=xp.float64)
    batch_shape = field.shape
    blade_shape = field.structural_shape[1:]
    grid_axis = len(batch_shape) + axis

    def transform(data):
        grid = xp.reshape(data, batch_shape + shape + blade_shape)
        acted = xp.moveaxis(xp.tensordot(op, grid, axes=([1], [grid_axis])), 0, grid_axis)
        return xp.reshape(acted, batch_shape + (math.prod(shape),) + blade_shape)

    return field.map_kernel(transform, preserve_traits=True)


def spectral_partial(field: Extensor, cubical: Cubical, lengths: tuple[float, ...], axis: int) -> Extensor:
    """The real orthonormal cosine-sine spectral partial derivative differentiates a vertex field `T[V]` along `axis`."""
    _, derivative, _ = _real_fourier_1d(cubical.shape[axis], lengths[axis])
    return _apply_axis_matrix(field, cubical.shape, derivative, axis)


def spectral_derivative(
    field: Extensor,
    axes: Extensor,
    cubical: Cubical,
    lengths: tuple[float, ...],
) -> Extensor:
    """The coordinate-free real spectral geometric derivative sums `axes[k] * d_k(field)` on `cubical`."""
    terms = [axes[ax] * spectral_partial(field, cubical, lengths, ax) for ax in range(cubical.n_dim)]
    return reduce(add, terms)


def spectral_filter(field: Extensor, cubical: Cubical, lengths: tuple[float, ...], weights) -> Extensor:
    """Applies diagonal frequency `weights` (`[V]`) to a vertex field `T[V]` in the separable real
    cosine-sine Fourier basis on `cubical`."""
    xp = field.context.xp
    fouriers = [_real_fourier_1d(n, length)[0] for n, length in zip(cubical.shape, lengths)]
    batch_shape = field.shape
    blade_shape = field.structural_shape[1:]
    shape = cubical.shape
    w_grid = xp.reshape(xp.asarray(weights, dtype=xp.float64), (1,) * len(batch_shape) + shape + (1,) * len(blade_shape))

    def transform(data):
        grid = xp.reshape(data, batch_shape + shape + blade_shape)
        for ax, mat in enumerate(fouriers):
            grid_axis = len(batch_shape) + ax
            grid = xp.moveaxis(xp.tensordot(xp.asarray(mat, dtype=xp.float64), grid, axes=([1], [grid_axis])), 0, grid_axis)
        grid = grid * w_grid
        for ax, mat in enumerate(fouriers):
            grid_axis = len(batch_shape) + ax
            grid = xp.moveaxis(xp.tensordot(xp.asarray(mat.T, dtype=xp.float64), grid, axes=([1], [grid_axis])), 0, grid_axis)
        return xp.reshape(grid, batch_shape + (math.prod(shape),) + blade_shape)

    return field.map_kernel(transform, preserve_traits=True)
