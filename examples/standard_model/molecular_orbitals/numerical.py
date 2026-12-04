"""This module provides the plumbing between the molecular orbitals and their eigen-solve, their readouts and their stored states.

A block eigen-solver works on one extensor with a leading axis of states, so `stacked` lays the cells of every grade of a `MultiChain` side by side and `unstacked` hands them back. The solve converges fast when its residuals are divided by an operator close to the squared Hamiltonian. On a periodic cubical torus that operator is the lattice Laplacian `d0.adjugate() * d0` plus a constant, the same for every kind of cell and every internal component, and it is diagonal in the torus's Fourier basis: `lattice_wavenumbers_squared` gives its diagonal there and `lattice_filter` multiplies a field by a function of it. `reflection_pullback` is the mirror of the torus in some of its axes as a map of cochains, by which the solve is split into blocks. `fourier_slope` differentiates an electron brought to the vertices, for the readout of its angular momentum. The Fourier transforms here belong to the solver and to that readout, and take no part in the electron's equation. `store` and its readers keep solved states and energies in a file, so that a picture is drawn without a new solve.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from numga import Context, GAType, concatenate
from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor
from numga.topology import Cubical


# --- plumbing -------------------------------------------------------------------------
def stacked(chain: MultiChain) -> Extensor:
    """The values of `chain` on all its cells side by side, grade after grade (`[..., N] T`)."""
    return concatenate([cells.batch() for cells in chain], axis=-1)


def unstacked(cells: Extensor, cubical: Cubical) -> MultiChain:
    """Values on all cells side by side (`[..., N] T`), handed back to the cells of each grade of `cubical`."""
    bounds = np.cumsum((0,) + cubical.n_elements).tolist()
    return MultiChain(*(cells[..., start:stop].field() for start, stop in zip(bounds[:-1], bounds[1:])))


@cache
def reflection_pullback(cubical: Cubical, axes: tuple[int, ...]) -> ChainMap:
    """The pullback of a cochain by the mirror of `cubical` through its middle vertex along `axes`: every cell reads the cell its corners are mirrored onto, with a sign for each mirrored axis it spans."""
    shape = np.asarray(cubical.shape)
    mirrored = np.isin(np.arange(cubical.n_dim), axes)                        # [n_dim]
    blocks = {}
    for grade, corners in enumerate(cubical.elements):
        anchors = cubical.coordinates[cubical.anchors[grade]]                 # [N[grade], n_dim]
        # A cell reaches one step from its anchor to its far corner along each axis it spans.
        spans = (cubical.coordinates[corners[:, -1]] - anchors) % shape       # [N[grade], n_dim]
        # Along a mirrored axis the far corner's image is the anchor of the image cell.
        image_anchors = np.where(mirrored, 2 * (shape // 2) - anchors - spans, anchors) % shape
        # A cell is known by the axes it spans and its anchor vertex.
        kinds = spans @ (2 ** np.arange(cubical.n_dim)) * cubical.n_vertices  # [N[grade]]
        keys = kinds + cubical.anchors[grade]
        order = np.argsort(keys)
        images = order[np.searchsorted(keys[order], kinds + np.ravel_multi_index(image_anchors.T, cubical.shape))]
        signs = (-1.0) ** (spans @ mirrored)                                  # [N[grade]]
        blocks[(grade, grade)] = cubical.reading(images, grade) * signs
    return ChainMap(blocks, n_grades=cubical.n_dim + 1)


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


def fourier_slope(field: Extensor, cubical: Cubical, spacing: float, axis: int) -> Extensor:
    """The slope along `axis` of a periodic field on the vertices of `cubical` (`[...] T[V]`), each wave weighed by its own wavenumber in the torus's Fourier basis."""
    xp = field.context.xp
    n = cubical.shape[axis]
    wavenumbers = 2.0 * np.pi * np.fft.rfftfreq(n, spacing)                   # [n // 2 + 1]

    def transform(data):
        grid = xp.reshape(data, data.shape[:-2] + cubical.shape + data.shape[-1:])
        place = grid.ndim - 1 - cubical.n_dim + axis
        spectrum = xp.moveaxis(xp.fft.rfft(grid, axis=place), place, -1) * (1j * xp.asarray(wavenumbers, dtype=data.dtype))
        return xp.reshape(xp.moveaxis(xp.fft.irfft(spectrum, n=n, axis=-1), -1, place), data.shape)

    return field.map_kernel(transform, preserve_traits=True)


def store(path: Path, **values: Extensor | MultiChain | np.ndarray) -> None:
    """This helper writes each named value to the file `path`: an extensor as its components, a cochain as the components on the cells of each grade in single precision, and a plain array as it is."""
    arrays = {}
    for name, value in values.items():
        if isinstance(value, MultiChain):
            arrays.update({f"{name}_{grade}": np.asarray(cells.kernel, dtype=np.float32) for grade, cells in value.items()})
        elif isinstance(value, Extensor):
            arrays[name] = np.asarray(value.kernel)
        else:
            arrays[name] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def stored_array(path: Path, name: str) -> np.ndarray:
    """The plain array that `store` wrote to `path` under `name`."""
    with np.load(path) as arrays:
        return arrays[name]


def stored(path: Path, name: str, context: Context, gatype: GAType) -> Extensor:
    """The extensor of type `gatype` that `store` wrote to `path` under `name`."""
    return context.extensor(gatype, context.xp.asarray(stored_array(path, name), dtype=context.dtype))


def stored_chain(path: Path, name: str, context: Context, gatype: GAType) -> MultiChain:
    """The cochain of values of type `gatype` that `store` wrote to `path` under `name`."""
    with np.load(path) as arrays:
        grades = sorted(int(key.removeprefix(f"{name}_")) for key in arrays.files if key.startswith(f"{name}_"))
    return MultiChain(*(stored(path, f"{name}_{grade}", context, gatype).field() for grade in grades))
