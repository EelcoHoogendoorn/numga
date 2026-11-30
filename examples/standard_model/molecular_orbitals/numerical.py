"""This module provides contained real numerical escapes for periodic spectral operators on a three-dimensional `Cubical` torus.

The orthonormal cosine-sine Fourier helpers (`wavenumber_squared`, `spectral_partial`, `spectral_derivative`, and `spectral_filter`) differentiate and precondition periodic vertex fields (`T[V]`) while preserving arbitrary leading batch axes and algebraic traits. `reflect_sites` reverses every spatial axis (`r -> -r`) on the vertex field for parity projection.
"""

from __future__ import annotations

from functools import cache, reduce
import math
from operator import add

import numpy as np

from numga.extensor import Extensor
from numga.topology import Cubical


# --- plumbing -------------------------------------------------------------------------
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


def reflect_sites(field: Extensor, cubical: Cubical) -> Extensor:
    """Spatial reflection reverses every spatial axis (`r -> -r`) of a periodic vertex field `T[V]` on `cubical` while preserving leading batch axes and algebraic traits."""
    xp = field.context.xp
    site_axis = len(field.shape)
    return field.map_kernel(lambda data: xp.flip(data, axis=site_axis), preserve_traits=True)
