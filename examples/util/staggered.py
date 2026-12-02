"""Readouts and pictures of a field held on the cells of a cubical torus, after `geometric_calculus/discrete`.

A `MultiChain` over a cubical torus holds each component of a field on the cell its blade spans, so
its components sit half a step apart along the axes their cells span. Before components are read or
shown together they are brought to the vertices by a shift of half a step in the torus's Fourier
basis: `colocated` gives the whole field as one element of the joined algebra at each vertex, for
readouts written in the algebra, and `brought_to_sites` gives plain samples for a picture, read at
`factor` times as many places along each axis in the same pass. A level whose states are
degenerate is shown by one state picked from it: the one that travels most along the lattice's
links, and among those the one whose three shown readings span the most colour with the steadiest
brightness, as `constrained_pick` in `geometric_calculus/discrete/numpy/exact_modes.py` picks it.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import reduce
from operator import add, xor

import numpy as np

from numga.chains import MultiChain
from numga.extensor import Extensor
from numga.topology import Cubical

# How strongly a displayed state avoids colour that alternates from cell to cell, a mixture of the lattice's copies.
grid_weight = 10.0
# The room beside the extreme link flow that a displayed state may use, in hundredths.
flow_room = 0.05
n_phases = 4


def cell_kinds(cubical: Cubical, grade: int) -> np.ndarray:
    """Which axes the cells of each kind span (`[n_kinds, n_dim]` of zero and one): the cells of one
    `grade` come kind after kind, each kind in the order of its anchor vertices."""
    far_corners = cubical.coordinates[cubical.elements[grade][:, -1]]         # [N[grade], n_dim]
    spans = (far_corners - cubical.coordinates[cubical.anchors[grade]]) % np.asarray(cubical.shape)
    return spans.reshape(-1, cubical.n_vertices, cubical.n_dim)[:, 0]


def at_sites(samples: np.ndarray, axis: int, steps_along: float, factor: int) -> np.ndarray:
    """Samples of a periodic field taken `steps_along` of a step forward of the vertices along `axis`,
    read at the vertices themselves and at `factor` times as many places between them."""
    n = samples.shape[axis]
    spectrum = np.moveaxis(np.fft.rfft(samples, axis=axis), axis, -1) * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * steps_along)
    padded = np.zeros(spectrum.shape[:-1] + (n * factor // 2 + 1,), dtype=complex)
    padded[..., :spectrum.shape[-1]] = spectrum
    if factor > 1 and n % 2 == 0:
        # An even axis's fastest wave is one coefficient among the vertices and two among the finer places.
        padded[..., n // 2] *= 0.5
    return np.moveaxis(np.fft.irfft(padded, n=n * factor, axis=-1) * factor, -1, axis)


def brought_to_sites(samples: np.ndarray, cubical: Cubical, grade: int, factor: int) -> np.ndarray:
    """Signed samples on the cells of one `grade` (`[..., N[grade]]`), brought from the middles of their
    cells to the vertices and read `factor` times as finely (`[..., n_kinds, *shape * factor]`)."""
    n_dim = cubical.n_dim
    gridded = samples.reshape(samples.shape[:-1] + (-1,) + cubical.shape)     # [..., n_kinds, *shape]
    kinds = []
    for kind, spans in enumerate(cell_kinds(cubical, grade)):
        values = np.take(gridded, kind, axis=-n_dim - 1)
        for place in range(n_dim):
            # A cell that spans an axis has its middle half a step forward of its anchor along it.
            values = at_sites(values, values.ndim - n_dim + place, 0.5 * spans[place], factor)
        kinds.append(values)
    return np.stack(kinds, axis=-n_dim - 1)


def half_steps_back(data, xp, shape: tuple[int, ...], spanned: np.ndarray):
    """Samples taken half a step forward of the vertices along each of the `spanned` axes of a torus of `shape`
    (`[..., n_vertices, n_components]`), read at the vertices themselves."""
    n_dim = len(shape)
    grid = xp.reshape(data, data.shape[:-2] + tuple(shape) + data.shape[-1:])
    for axis in spanned:
        place = grid.ndim - 1 - n_dim + int(axis)
        n = shape[int(axis)]
        spectrum = xp.moveaxis(xp.fft.rfft(grid, axis=place), place, -1) * xp.exp(-1j * np.pi * xp.fft.rfftfreq(n))
        grid = xp.moveaxis(xp.fft.irfft(spectrum, n=n, axis=-1), -1, place)
    return xp.reshape(grid, data.shape)


def colocated(chain: MultiChain, cubical: Cubical, axes: Extensor, time: Extensor) -> Extensor:
    """The whole field that `chain` holds on the cells of `cubical`, as one element of the algebra of `axes` and
    `time` at each vertex (`[...] X[V]`).

    A cell holds the field's components on the blade of the `axes` it spans (`[n_dim] Vector+`, one for each axis of
    the torus), and a cell of odd grade on that blade times `time`: the value on a face in the plane of the first two
    axes multiplies `axes[0] ^ axes[1]`, the value on an edge along the first multiplies `axes[0] * time`. Every kind
    of cell is brought from the middles of its cells to the vertices by half a step along each axis it spans, in the
    torus's Fourier basis. The cells' spatial operator, the coboundary less the coboundary run back, then reads
    `-time` times the sum over the axes of `axes[i]` times the half-step difference along that axis, whose share of a
    wave of `k` turns around an axis of `n` vertices is `2 * sin(pi * k / n)` for each step. Along an axis with an
    even count of vertices the fastest wave of the cells that span it vanishes at every vertex and has no image
    there; an odd count carries every wave over."""
    joined, n_vertices = axes.context, cubical.n_vertices
    terms = []
    for grade, cells in chain.items():
        values = joined.include_from_algebra(cells.batch())                   # [..., N[grade]] X
        for kind, spans in enumerate(cell_kinds(cubical, grade)):
            spanned = np.flatnonzero(spans)
            blade = reduce(xor, (axes[int(axis)] for axis in spanned), joined.multivector.scalar())
            frame = blade * time if grade % 2 else blade
            at_vertices = values[..., kind * n_vertices:(kind + 1) * n_vertices].map_kernel(
                half_steps_back, values.context.xp, cubical.shape, spanned, preserve_traits=True,
            )                                                                 # [..., V] X
            terms.append(frame * at_vertices)
    return reduce(add, terms).field()


def displayed_state(
    copies: MultiChain,
    turn: Extensor,
    readings: Callable[[MultiChain], np.ndarray],
    cubical: Cubical,
    travelling: bool,
) -> MultiChain:
    """One state of a level for display, after `constrained_pick` in `geometric_calculus/discrete/numpy/exact_modes.py`.

    `copies` (`[k] MultiChain`) span one level, orthonormal and closed under `turn * copy`, the plane a
    state's phase turns in; any sum of them is a state of the level. A `travelling` state has the most
    flow along the lattice's links that the level allows, a standing one the least, either within
    `flow_room`. Among those the state shown is the one whose three shown `readings` (`[k, 3, *shape]`
    at the vertices) span the most colour over half a turn of its phase, with the steadiest brightness
    and the least pattern at the scale of the lattice's cells."""
    from scipy.optimize import minimize

    shape, n_dim = cubical.shape, cubical.n_dim
    k = copies.shape[0]
    turned = turn * copies
    whole, whole_turned = (
        np.concatenate([
            np.asarray(chain.batch().kernel).reshape((k, -1) + shape + (chain.batch().kernel.shape[-1],))
            for _, chain in part.items()
        ], axis=1)
        for part in (copies, turned)
    )                                                                         # [k, n_kinds, *shape, n_components] each
    # The squared density of the cells and the squared flow over the links, as forms on pairs of the state's coefficients.
    density_gram, flow_gram = np.zeros((k * k, k * k)), np.zeros((k * k, k * k))
    for kind in range(whole.shape[1]):
        densities = np.einsum("i...c,j...c->...ij", whole[:, kind], whole[:, kind]).reshape(-1, k * k)
        density_gram += densities.T @ densities
        for place in range(n_dim):
            # A link's flow pairs a cell with the quarter turn of the next cell of its kind along one axis.
            flows = np.einsum("i...c,j...c->...ij", whole[:, kind], np.roll(whole_turned[:, kind], -1, axis=1 + place))
            flows = ((flows + np.swapaxes(flows, -1, -2)) / 2).reshape(-1, k * k)
            flow_gram += flows.T @ flows
    sign = -1.0 if travelling else 1.0

    def flow(a: np.ndarray) -> tuple[float, np.ndarray]:
        pairs = np.outer(a, a).ravel()
        flowing, dense = flow_gram @ pairs, density_gram @ pairs
        numerator, denominator = float(pairs @ flowing), float(pairs @ dense)
        d_numerator = 4 * flowing.reshape(k, k) @ a
        d_denominator = 4 * dense.reshape(k, k) @ a
        return sign * 1e2 * numerator / denominator, sign * 1e2 * (d_numerator - numerator / denominator * d_denominator) / denominator

    # The three shown readings of every copy and of its quarter turn, at the vertices.
    shown, shown_turned = readings(copies), readings(turned)                  # [k, 3, *shape] each
    angles = np.pi * np.arange(n_phases) / n_phases
    basis = (
        np.cos(angles)[:, None, None, None] * np.moveaxis(shown.reshape(k, 3, -1), 0, -1)[None]
        + np.sin(angles)[:, None, None, None] * np.moveaxis(shown_turned.reshape(k, 3, -1), 0, -1)[None]
    )                                                                         # [n_phases, 3, n_sites, k]

    def colour_volume(a: np.ndarray) -> tuple[float, np.ndarray]:
        norm = np.linalg.norm(a)
        unit = a / norm
        signed = basis @ unit                                                 # [n_phases, 3, n_sites]
        rgb = np.abs(signed)
        gram = np.einsum("tcp,tdp->cd", rgb, rgb) / len(rgb)
        cofactors = np.stack([np.cross(gram[1], gram[2]), np.cross(gram[2], gram[0]), np.cross(gram[0], gram[1])])
        derivative = 2 * np.einsum("cd,tdp->tcp", cofactors, rgb) * np.sign(signed) / len(rgb)
        gradient = np.einsum("tcp,tcpi->i", derivative, basis)
        return max(float(gram[0] @ cofactors[0]), 0.0), (gradient - unit * (unit @ gradient)) / norm

    def brightness_variance(a: np.ndarray) -> tuple[float, np.ndarray]:
        norm = np.linalg.norm(a)
        unit = a / norm
        field = basis @ unit                                                  # [n_phases, 3, n_sites]
        intensity = (field ** 2).sum(axis=1)
        mean = intensity.mean(axis=0)
        deviation = intensity - mean
        numerator = np.mean((deviation ** 2).sum(axis=1))
        denominator = max(float(mean @ mean), 1e-30)
        d_numerator = 4 * np.einsum("tp,tcp,tcpi->i", deviation, field, basis) / len(field)
        d_denominator = 4 * np.einsum("p,tcp,tcpi->i", mean, field, basis) / len(field)
        value = numerator / denominator
        gradient = (d_numerator - value * d_denominator) / denominator
        return float(value), (gradient - unit * (unit @ gradient)) / norm

    # The shown readings' power in the upper half of the lattice's wavenumbers, against all of it.
    grid_axes = tuple(range(2, 2 + n_dim))
    high = np.zeros(shape, dtype=bool)
    for place, n in enumerate(shape):
        high |= (np.abs(np.fft.fftfreq(n) * n) > n / 4).reshape([-1 if other == place else 1 for other in range(n_dim)])
    high_power, all_power = np.zeros((k, k)), np.zeros((k, k))
    for part in (shown, shown_turned):
        spectrum = np.fft.fftn(part, axes=grid_axes, norm="ortho")
        high_power += np.einsum("icp,jcp->ij", spectrum[:, :, high].conj(), spectrum[:, :, high]).real
        all_power += np.einsum("icp,jcp->ij", spectrum.reshape(k, 3, -1).conj(), spectrum.reshape(k, 3, -1)).real

    def preference(a: np.ndarray) -> tuple[float, np.ndarray]:
        volume, d_volume = colour_volume(a)
        volume = max(volume, 1e-30)
        variance, d_variance = brightness_variance(a)
        numerator, denominator = float(a @ high_power @ a), max(float(a @ all_power @ a), 1e-30)
        d_fraction = (2 * high_power @ a * denominator - 2 * all_power @ a * numerator) / denominator ** 2
        return (-np.log(volume) + variance + grid_weight * numerator / denominator,
                -d_volume / volume + d_variance + grid_weight * d_fraction)

    alternating = np.cos(np.pi * np.arange(k) / 2)
    starts = [*np.eye(k), np.ones(k), alternating]
    extreme = min((minimize(flow, start, jac=True, method="L-BFGS-B") for start in starts), key=lambda result: result.fun)
    bound = extreme.fun + flow_room
    within = [{"type": "ineq", "fun": lambda a: bound - flow(a)[0], "jac": lambda a: -flow(a)[1]}]
    pool = []
    for seed in (extreme.x, np.ones(k), alternating):
        result = minimize(preference, seed, jac=True, method="SLSQP", constraints=within, options={"maxiter": 100, "ftol": 1e-10})
        if np.all(np.isfinite(result.x)) and flow(result.x)[0] <= bound + 1e-9:
            pool.append(result.x)
    chosen = min(pool, key=lambda a: preference(a)[0]) if pool else extreme.x
    chosen = chosen / np.linalg.norm(chosen)
    return copies.map(lambda chain: (chosen[:, None] * chain.batch()).sum(axis=0).field())
