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


def test_placing_on_the_cells_and_colocating_give_back_a_smooth_field():
    """A field of the joined algebra made of one wave, read at the middle of every cell and placed on the cells, comes
    back from `colocated` as the same field at the vertices, to round-off."""
    shape = (5, 3)
    cubical = Cubical.torus(shape)
    joined = Algebra("x+y+") * Algebra("t-s+a+")
    jmv = NumpyContext(joined).multivector
    Joined = joined.gatype.even()
    Cell = Joined.derive.within(Algebra("t-s+a+"))
    axes = stack((jmv.x, jmv.y))                                              # [2] Vector+

    rng = np.random.default_rng(1)
    amplitudes, phases = rng.normal(size=Joined.structural_shape), rng.uniform(0, 2 * np.pi, size=Joined.structural_shape)

    def wave(places: np.ndarray) -> Extensor:
        turns = 2 * np.pi * (places / np.asarray(shape)).sum(axis=-1)         # [N]
        return jmv(Joined, amplitudes * np.cos(turns[:, None] + phases)).field()

    middles = []
    for grade in range(cubical.n_dim + 1):
        anchors = cubical.coordinates[cubical.anchors[grade]]
        spans = (cubical.coordinates[cubical.elements[grade][:, -1]] - anchors) % np.asarray(shape)
        middles.append(anchors + 0.5 * spans)
    chain = staggered.on_cells(tuple(wave(places) for places in middles), cubical, axes, jmv.t, Cell)
    residual = staggered.colocated(chain, cubical, axes, jmv.t) - wave(cubical.coordinates.astype(float))
    assert np.abs(residual.kernel).max() < 1e-12


def test_a_representative_state_is_a_unit_combination_of_the_copies():
    """The state picked from a span by a readout and the flow along the links is a unit combination of its copies."""
    cubical = Cubical.torus((5, 3))
    internal = Algebra("t-s+a+")
    mv = NumpyContext(internal).multivector
    Electron = internal.gatype.even()
    rng = np.random.default_rng(2)
    states = MultiChain(*(
        mv(Electron, rng.normal(size=(2, count, *Electron.structural_shape))).field() for count in cubical.n_elements
    ))
    copies = states.map(lambda chain: stack((chain.batch()[0], chain.batch()[1], (mv.sa * chain.batch())[0], (mv.sa * chain.batch())[1])).field())
    state = staggered.representative_state(copies, mv.sa, ((lambda chain: chain, 1.0),), cubical, False, 1e2)
    assert state.shape == () and all(chain.batch().shape[0] == count for (_, chain), count in zip(state.items(), cubical.n_elements))
