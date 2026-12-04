"""Readouts and pictures of a field held on the cells of a cubical torus, after `geometric_calculus/discrete`.

A `MultiChain` over a cubical torus holds each component of a field on the cell its blade spans, so
its components sit half a step apart along the axes their cells span. Before components are read or
shown together they are brought to the vertices by a shift of half a step in the torus's Fourier
basis: `colocated` gives the whole field as one element of the joined algebra at each vertex, for
readouts written in the algebra, and `brought_to_sites` gives plain samples for a picture, read at
`factor` times as many places along each axis in the same pass. `on_cells` goes the other way, from
an element of the algebra at the middle of every cell to the field the cells hold. A level whose states are
degenerate is shown by one state picked from it: the one that travels most along the lattice's
links, and among those the one whose three shown readings span the most colour with the steadiest
brightness, as `constrained_pick` in `geometric_calculus/discrete/numpy/exact_modes.py` picks it.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import reduce
from operator import add, xor

import numpy as np

from numga import concatenate
from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor
from numga.topology import Cubical

# How strongly a displayed state avoids colour that alternates from cell to cell, a mixture of the lattice's copies.
grid_weight = 10.0
# The room beside the extreme link flow that a displayed state may use, in hundredths.
flow_room = 0.05
n_phases = 4


def reflection_pullback(cubical: Cubical, axes: tuple[int, ...]) -> ChainMap:
    """The pullback of a cochain by the reflection of `cubical` through its middle vertex along `axes`: every cell reads the cell its corners reflect onto, with a sign for each reflected axis it spans. Reflected along two axes of a plane, it is the half turn in that plane."""
    shape = np.asarray(cubical.shape)
    reflected = np.isin(np.arange(cubical.n_dim), axes)                       # [n_dim]
    blocks = {}
    for grade, corners in enumerate(cubical.elements):
        anchors = cubical.coordinates[cubical.anchors[grade]]                 # [N[grade], n_dim]
        # A cell reaches one step from its anchor to its far corner along each axis it spans.
        spans = (cubical.coordinates[corners[:, -1]] - anchors) % shape       # [N[grade], n_dim]
        # Along a reflected axis the far corner's image becomes the anchor.
        image_anchors = np.where(reflected, 2 * (shape // 2) - anchors - spans, anchors) % shape
        # A cell is known by the axes it spans and its anchor vertex.
        kinds = spans @ (2 ** np.arange(cubical.n_dim)) * cubical.n_vertices  # [N[grade]]
        keys = kinds + cubical.anchors[grade]
        order = np.argsort(keys)
        images = order[np.searchsorted(keys[order], kinds + np.ravel_multi_index(image_anchors.T, cubical.shape))]
        signs = (-1.0) ** (spans @ reflected)                                 # [N[grade]]
        blocks[(grade, grade)] = cubical.reading(images, grade) * signs
    return ChainMap(blocks, n_grades=cubical.n_dim + 1)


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


def on_cells(elements: tuple[Extensor, ...], cubical: Cubical, axes: Extensor, time: Extensor, cell_type) -> MultiChain:
    """The field held on the cells of `cubical` whose value at the middle of each cell is the element of `elements` there (one `[...] X[N[k]]` for each grade `k`, elements of the algebra of `axes` and `time`), as `colocated` reads a field on the cells.

    Each cell holds the part of its element on the blade of the `axes` it spans, divided by that blade, and on a cell of odd grade by that blade times `time`, as a `cell_type` (`[...] cell_type[N[k]]` on each grade): the parts of the element on other blades belong to other cells and are dropped there."""
    joined, n_vertices = axes.context, cubical.n_vertices
    chains = []
    for grade, values in enumerate(elements):
        held = []
        for kind, spans in enumerate(cell_kinds(cubical, grade)):
            blade = reduce(xor, (axes[int(axis)] for axis in np.flatnonzero(spans)), joined.multivector.scalar())
            frame = blade * time if grade % 2 else blade
            at_kind = values.batch()[..., kind * n_vertices:(kind + 1) * n_vertices]   # [..., V] X
            held.append((frame.inverse() * at_kind).cast(cell_type))
        chains.append(concatenate(held, axis=-1).field())
    return MultiChain(*chains)


def flow_ratio(copies: MultiChain, turn: Extensor, cubical: Cubical) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """The flow of a state of the span of `copies` (`[k] MultiChain`, closed under `turn * copy`) along the lattice's links, as a function of its real coefficients on the copies (`[k]`), with its gradient: the sum over the links of the squared flow across each, over the sum over the cells of the squared density, as `SpanSelector.flow` in `geometric_calculus/discrete/numpy/exact_modes.py` reads it. A link's flow pairs a cell with the quarter turn of the next cell of its kind along one axis."""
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
            flows = np.einsum("i...c,j...c->...ij", whole[:, kind], np.roll(whole_turned[:, kind], -1, axis=1 + place))
            flows = ((flows + np.swapaxes(flows, -1, -2)) / 2).reshape(-1, k * k)
            flow_gram += flows.T @ flows

    def ratio(a: np.ndarray) -> tuple[float, np.ndarray]:
        pairs = np.outer(a, a).ravel()
        flowing, dense = flow_gram @ pairs, density_gram @ pairs
        numerator, denominator = float(pairs @ flowing), float(pairs @ dense)
        d_numerator = 4 * flowing.reshape(k, k) @ a
        d_denominator = 4 * dense.reshape(k, k) @ a
        return numerator / denominator, (d_numerator - numerator / denominator * d_denominator) / denominator

    return ratio


def representative_state(
    copies: MultiChain,
    turn: Extensor,
    readouts: tuple[tuple[Callable[[MultiChain], MultiChain], float], ...],
    cubical: Cubical,
    travelling: bool,
    flow_weight: float,
) -> MultiChain:
    """One state of the span of `copies` (`[k] MultiChain`, orthonormal and closed under `turn * copy`) with chosen readings, after `representative_objective` in `geometric_calculus/discrete/numpy/exact_modes.py`: it has the largest sum of each readout's expectation times its weight (`readouts`, pairs of a symmetric map of states and a weight; a spin readout weighed `+1` or `-1` asks for that spin), with the least flow along the lattice's links if it is standing and the most if it is `travelling`, weighed by `flow_weight`. The readouts are read with the components' plain inner product over every cell."""
    from scipy.optimize import minimize

    k = copies.shape[0]
    flat = np.concatenate([np.asarray(chain.batch().kernel).reshape(k, -1) for _, chain in copies.items()], axis=1)
    matrices = []
    for readout, weight in readouts:
        image = readout(copies)
        mapped = np.concatenate([np.asarray(chain.batch().kernel).reshape(k, -1) for _, chain in image.items()], axis=1)
        matrix = flat @ mapped.T
        matrices.append(weight * (matrix + matrix.T) / 2)
    preference = -sum(matrices)                                               # [k, k]
    ratio = flow_ratio(copies, turn, cubical)
    sign = -1.0 if travelling else 1.0

    def objective(a: np.ndarray) -> tuple[float, np.ndarray]:
        norm = float(a @ a)
        expected = float(a @ preference @ a) / norm
        flow, d_flow = ratio(a)
        return expected + sign * flow_weight * flow, 2 * (preference @ a - expected * a) / norm + sign * flow_weight * d_flow

    alternating = np.cos(np.pi * np.arange(k) / 2)
    starts = [*np.eye(k), np.ones(k), alternating]
    best = min((minimize(objective, start, jac=True, method="L-BFGS-B") for start in starts), key=lambda result: result.fun)
    chosen = best.x / np.linalg.norm(best.x)
    return copies.map(lambda chain: (chosen[:, None] * chain.batch()).sum(axis=0).field())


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
    ratio = flow_ratio(copies, turn, cubical)
    sign = -1.0 if travelling else 1.0

    def flow(a: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = ratio(a)
        return sign * 1e2 * value, sign * 1e2 * gradient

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


def displayed_lines(
    modes: MultiChain,
    energies: Extensor,
    tolerance: float,
    start: int,
    turn: Extensor,
    symmetry: Callable[[MultiChain], MultiChain],
    readings: Callable[[MultiChain], np.ndarray],
    cubical: Cubical,
    travelling: bool,
) -> MultiChain:
    """The state shown for each line of a flow at every value the flow took (`[n_taken, n_lines] MultiChain`, the lines in
    ascending order). The carried `modes` (`[n_taken, k] MultiChain`) fall into lines at the value `start` by their
    `energies` there (`[k] Scalar+`), modes within `tolerance` of each other one line. Each line's state is picked there within
    one sector of `symmetry`, a map of the problem's that squares to one (such as the half turn about the middle, which
    takes one well onto the other), the sector holding more of the line, so that the state has the symmetry's balance:
    a mixture of the two sectors would weigh the wells unevenly. The pick is the one with the most colour at the
    steadiest brightness (`displayed_state`), and from the start it is carried to each neighbouring value as the state
    of the line there nearest it, so that it changes only as the line's states do, however the flow turned its carried
    modes among themselves."""
    xp = turn.context.xp
    values = np.asarray(energies.to_array()).ravel()                         # [k]
    order = np.argsort(values)
    lines = np.split(order, np.flatnonzero(np.diff(values[order]) > tolerance) + 1)
    template = modes.map(lambda chain: chain[0, 0])
    rows, turned = modes.pack(), (turn * modes).pack()                       # [n_taken, k, dof] each
    n_taken = rows.shape[0]
    shown = []
    for line in lines:
        basis = np.asarray(xp.concatenate([rows[:, line], turned[:, line]], axis=1), dtype=np.float64)   # [n_taken, 2 m, dof]
        # The line's span at the start, split by the symmetry: the projections onto the two sectors, the larger kept.
        mirrored = np.asarray(symmetry(template.unpack(xp.asarray(basis[start], dtype=rows.dtype))).pack(), dtype=np.float64)
        sectors = [0.5 * (basis[start] + sign * mirrored) for sign in (1.0, -1.0)]
        kept = max(sectors, key=lambda projected: float(np.sum(projected ** 2)))
        left, values, right = np.linalg.svd(kept, full_matrices=False)
        span = right[values > 1e-3 * values[0]]                              # [r, dof], orthonormal
        copies = template.unpack(xp.asarray(span, dtype=rows.dtype))
        pick = np.asarray(displayed_state(copies, turn, readings, cubical, travelling).pack(), dtype=np.float64)
        states = np.empty((n_taken,) + pick.shape)
        states[start] = pick
        # Carried both ways from the start, each value's state the one of the line's span there nearest the last.
        for step in (1, -1):
            for index in range(start + step, n_taken if step == 1 else -1, step):
                coefficients, *_ = np.linalg.lstsq(basis[index].T, states[index - step], rcond=None)
                state = coefficients @ basis[index]
                states[index] = state * (np.linalg.norm(pick) / np.linalg.norm(state))
        shown.append(states)
    return template.unpack(xp.asarray(np.stack(shown, axis=1), dtype=rows.dtype))
