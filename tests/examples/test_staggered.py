"""Tests of the co-location of a field held on the cells of a cubical torus."""

from __future__ import annotations

from functools import reduce
from operator import add

import numpy as np

from examples.util import staggered
from numga import Algebra, NumpyContext, stack
from numga.chains import MultiChain
from numga.extensor import Extensor
from numga.topology import Cubical


def half_step_difference(field: Extensor, shape: tuple[int, ...], axis: int, spacing: float) -> Extensor:
    """The difference of a periodic vertex field (`X[V]`) between half a step forward and half a step back along
    `axis`, over `spacing`: each wave of `k` turns around the axis weighed by `2j * sin(pi * k / n) / spacing`."""
    n = shape[axis]

    def transform(data: np.ndarray) -> np.ndarray:
        grid = data.reshape(tuple(shape) + data.shape[-1:])
        spectrum = np.moveaxis(np.fft.fft(grid, axis=axis), axis, -1) * (2j * np.sin(np.pi * np.fft.fftfreq(n)) / spacing)
        return np.moveaxis(np.fft.ifft(spectrum, axis=-1), -1, axis).real.reshape(data.shape)

    return field.map_kernel(transform, preserve_traits=True)


def test_colocation_turns_the_cells_spatial_operator_into_the_joined_derivative():
    """On odd vertex counts, the co-located image of the coboundary less the coboundary run back equals `-t` times
    the sum of each axis times the half-step difference along it of the co-located field, to round-off."""
    shape, spacing = (5, 7, 3), 0.7
    cubical = Cubical.torus(shape)
    internal = Algebra("t-s+a+")
    mv = NumpyContext(internal).multivector
    Electron = internal.gatype.even()
    duality = (mv.t >> Electron).dual_inverse()
    coboundary = cubical.coboundary * Electron
    dirac = (coboundary - duality.inverse()(duality(coboundary).adjugate())) / spacing

    rng = np.random.default_rng(0)
    chain = MultiChain(*(
        mv(Electron, rng.normal(size=(count, *Electron.structural_shape))).field() for count in cubical.n_elements
    ))
    jmv = NumpyContext(Algebra("x+y+z+") * internal).multivector
    axes = stack((jmv.x, jmv.y, jmv.z))                                       # [3] Vector+
    field = staggered.colocated(chain, cubical, axes, jmv.t)
    derivative = reduce(add, (axes[axis] * half_step_difference(field, shape, axis, spacing) for axis in range(3)))
    residual = staggered.colocated(dirac(chain), cubical, axes, jmv.t) + jmv.t * derivative
    assert np.abs(residual.kernel).max() < 1e-12
    # Nothing is lost on odd counts: the co-located field has the chain's norm.
    assert np.isclose((field.kernel ** 2).sum(), sum((cells.kernel ** 2).sum() for _, cells in chain.items()))
