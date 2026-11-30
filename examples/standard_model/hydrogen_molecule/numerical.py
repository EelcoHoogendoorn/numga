"""This module provides contained real numerical escapes for the covalent hydrogen molecule examples.

`chain_eigsh` extracts ascending eigenpairs of a symmetric `ChainMap` on a `MultiChain` subspace through SciPy's sparse Lanczos solver (using shift-invert factorization when `shift` is supplied), returning typed `Scalar+` eigenvalues and unpacked `MultiChain` modes. The real orthonormal cosine-sine Fourier helpers (`wavenumber_squared`, `spectral_partial`, `spectral_gradient`, `spectral_derivative`, `spectral_filter`, `poisson`, and `translate`) differentiate, precondition, shift, and solve periodic Poisson equations on vertex fields (`T[V]`) over a `Cubical` torus while preserving arbitrary leading batch axes and field traits.
"""

from __future__ import annotations

import math
from functools import cache, reduce
from operator import add

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh

from numga import stack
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
    matrix = _chainmap_to_csc(operator, template)
    if shift is None:
        values, vectors = eigsh(matrix, k=n_modes, which="SA")                # [n_modes], [size, n_modes]
    else:
        sigma = float(shift.to_array()) if isinstance(shift, Extensor) else float(shift)
        values, vectors = eigsh(matrix, k=n_modes, sigma=sigma, which="LM")   # [n_modes], [size, n_modes]
    order = np.argsort(values)                                                # [n_modes]
    eigenvalues = template.context.multivector.scalar(values[order, None])    # [n_modes] Scalar+
    modes = template.unpack(vectors[:, order].T)
    return eigenvalues, modes


@cache
def _real_fourier_1d(n: int, length: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-dimensional periodic spectral matrices give the orthonormal cosine-sine transform `[n, n]`, skew-symmetric derivative `[n, n]`, and wavenumbers `[n]` across `n` sites spanning `length`."""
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
    """Squared cosine-sine wavenumbers (`[V]`) span the periodic `cubical` torus of `lengths`."""
    k_axes = [_real_fourier_1d(n, length)[2] for n, length in zip(cubical.shape, lengths)]
    grids = np.meshgrid(*k_axes, indexing="ij")
    return sum(grid ** 2 for grid in grids).reshape(-1)


def _apply_axis_matrix(field: Extensor, shape: tuple[int, ...], matrix: np.ndarray, axis: int) -> Extensor:
    """Axis contraction applies a real `[shape[axis], shape[axis]]` matrix along spatial `axis` of a vertex field `T[V]`."""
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
    """The spectral partial derivative differentiates a periodic vertex field `T[V]` along `axis` in the real cosine-sine basis."""
    _, derivative, _ = _real_fourier_1d(cubical.shape[axis], lengths[axis])
    return _apply_axis_matrix(field, cubical.shape, derivative, axis)


def spectral_gradient(field: Extensor, cubical: Cubical, lengths: tuple[float, ...]) -> Extensor:
    """Stacked spectral partial derivatives (`[..., n_dim] T[V]`) differentiate `field` across every axis of `cubical`."""
    return stack([spectral_partial(field, cubical, lengths, ax) for ax in range(cubical.n_dim)], axis=-1)


def spectral_derivative(
    field: Extensor,
    axes: Extensor,
    cubical: Cubical,
    lengths: tuple[float, ...],
) -> Extensor:
    """The coordinate-free spectral geometric derivative sums `axes[k] * d_k(field)` across the axes of `cubical`."""
    terms = [axes[ax] * spectral_partial(field, cubical, lengths, ax) for ax in range(cubical.n_dim)]
    return reduce(add, terms)


def spectral_filter(field: Extensor, cubical: Cubical, lengths: tuple[float, ...], weights) -> Extensor:
    """Spectral filtering applies diagonal frequency `weights` (`[V]`) to a vertex field `T[V]` in the separable real cosine-sine Fourier basis on `cubical`."""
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


def poisson(density: Extensor, cubical: Cubical, lengths: tuple[float, ...]) -> Extensor:
    """The zero-mean periodic Poisson potential solves `-laplacian phi == 4 pi density` on `cubical`."""
    k2 = wavenumber_squared(cubical, lengths)                                 # [V]
    positive = k2 > 0.0
    green = np.where(positive, 4.0 * np.pi / np.where(positive, k2, 1.0), 0.0)
    return spectral_filter(density, cubical, lengths, green)


def translate(field: Extensor, delta: float, axis: int, cubical: Cubical, lengths: tuple[float, ...]) -> Extensor:
    """Cosine-sine phase rotations shift a periodic vertex field `T[V]` continuously by `delta` along `axis`."""
    n = cubical.shape[axis]
    length = lengths[axis]
    fourier, _, _ = _real_fourier_1d(n, length)
    rotation = np.eye(n, dtype=np.float64)                                    # [n, n]
    col = 1
    for mode in range(1, (n - 1) // 2 + 1):
        angle = 2.0 * np.pi * mode * delta / length
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation[col, col] = cos_a
        rotation[col, col + 1] = sin_a
        rotation[col + 1, col] = -sin_a
        rotation[col + 1, col + 1] = cos_a
        col += 2
    if n % 2 == 0:
        rotation[-1, -1] = np.cos(np.pi * delta / (length / n))
    shift_matrix = fourier.T @ rotation @ fourier                             # [n, n]
    return _apply_axis_matrix(field, cubical.shape, shift_matrix, axis)
