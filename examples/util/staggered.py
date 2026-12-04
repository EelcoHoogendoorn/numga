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

import jax
import jax.numpy as jnp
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
# How many values of a flow, spread over its whole run, a line's displayed combination is chosen over.
n_pick_frames = 6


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


def displayed_combination(
    frames: list[MultiChain],
    turn: Extensor,
    readings: Callable[[MultiChain], np.ndarray],
    cubical: Cubical,
    travelling: bool,
) -> np.ndarray:
    """The coefficients (`[k]`, of unit size) of one state for display, the same on every frame, after `constrained_pick`
    in `geometric_calculus/discrete/numpy/exact_modes.py`.

    Each frame (`[k] MultiChain`) holds the same `k` states of one line at another value of a flow, orthonormal and
    closed under `turn * copy`, the plane a state's phase turns in; a single frame is one level. A `travelling` state has
    the most flow along the lattice's links, averaged over the frames, that the line allows, a standing one the least,
    either within `flow_room`. Among those the state shown is the one whose three colours span the most of colour space
    over half a turn of its phase across all the frames together, with the steadiest brightness and the least pattern at
    the scale of the lattice's cells. `readings` gives each colour's components at the vertices (`[k, 3, n_components,
    *shape]`), and a colour's value is the root of the sum of its components' squares, so the pick is made in the colours
    the picture shows."""
    from scipy.optimize import minimize

    shape, n_dim = cubical.shape, cubical.n_dim
    k = frames[0].shape[0]
    ratios = [flow_ratio(copies, turn, cubical) for copies in frames]
    sign = -1.0 if travelling else 1.0

    def flow(a: np.ndarray) -> tuple[float, np.ndarray]:
        values, gradients = zip(*(ratio(a) for ratio in ratios))
        return sign * 1e2 * float(np.mean(values)), sign * 1e2 * np.mean(gradients, axis=0)

    # The components of the three colours, for every copy and its quarter turn, at the vertices of every frame.
    parts = [(readings(copies), readings(turn * copies)) for copies in frames]   # [k, 3, n_components, *shape] each
    n_components = parts[0][0].shape[2]
    shown = np.concatenate([part.reshape(k, 3, n_components, -1) for part, _ in parts], axis=-1)            # [k, 3, n_components, n_sites]
    shown_turned = np.concatenate([part.reshape(k, 3, n_components, -1) for _, part in parts], axis=-1)    # [k, 3, n_components, n_sites]
    angles = np.pi * np.arange(n_phases) / n_phases
    basis = (
        np.cos(angles)[:, None, None, None, None] * np.moveaxis(shown, 0, -1)[None]
        + np.sin(angles)[:, None, None, None, None] * np.moveaxis(shown_turned, 0, -1)[None]
    )                                                                         # [n_phases, 3, n_components, n_sites, k]

    def colours(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Each colour's value, the root of the sum of its components' squares, and the components themselves.
        signed = basis @ a                                                    # [n_phases, 3, n_components, n_sites]
        return np.sqrt((signed ** 2).sum(axis=2) + 1e-30), signed

    def colour_volume(a: np.ndarray) -> tuple[float, np.ndarray]:
        norm = np.linalg.norm(a)
        unit = a / norm
        rgb, signed = colours(unit)                                           # [n_phases, 3, n_sites], [n_phases, 3, n_components, n_sites]
        gram = np.einsum("tcp,tdp->cd", rgb, rgb) / len(rgb)
        cofactors = np.stack([np.cross(gram[1], gram[2]), np.cross(gram[2], gram[0]), np.cross(gram[0], gram[1])])
        derivative = 2 * np.einsum("cd,tdp->tcp", cofactors, rgb) / len(rgb)  # of the volume by each colour's value
        gradient = np.einsum("tcp,tcqp,tcqpi->i", derivative / rgb, signed, basis)
        return max(float(gram[0] @ cofactors[0]), 0.0), (gradient - unit * (unit @ gradient)) / norm

    def brightness_variance(a: np.ndarray) -> tuple[float, np.ndarray]:
        norm = np.linalg.norm(a)
        unit = a / norm
        field = basis @ unit                                                  # [n_phases, 3, n_components, n_sites]
        intensity = (field ** 2).sum(axis=(1, 2))
        mean = intensity.mean(axis=0)
        deviation = intensity - mean
        numerator = np.mean((deviation ** 2).sum(axis=1))
        denominator = max(float(mean @ mean), 1e-30)
        d_numerator = 4 * np.einsum("tp,tcqp,tcqpi->i", deviation, field, basis) / len(field)
        d_denominator = 4 * np.einsum("p,tcqp,tcqpi->i", mean, field, basis) / len(field)
        value = numerator / denominator
        gradient = (d_numerator - value * d_denominator) / denominator
        return float(value), (gradient - unit * (unit @ gradient)) / norm

    # The shown components' power in the upper half of the lattice's wavenumbers, against all of it, over every frame.
    grid_axes = tuple(range(3, 3 + n_dim))
    high = np.zeros(shape, dtype=bool)
    for place, n in enumerate(shape):
        high |= (np.abs(np.fft.fftfreq(n) * n) > n / 4).reshape([-1 if other == place else 1 for other in range(n_dim)])
    high_power, all_power = np.zeros((k, k)), np.zeros((k, k))
    for frame in parts:
        for part in frame:
            spectrum = np.fft.fftn(part, axes=grid_axes, norm="ortho")       # [k, 3, n_components, *shape]
            high_power += np.einsum("icqp,jcqp->ij", spectrum[..., high].conj(), spectrum[..., high]).real
            all_power += np.einsum("icqp,jcqp->ij", spectrum.reshape(k, 3, n_components, -1).conj(), spectrum.reshape(k, 3, n_components, -1)).real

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
    return chosen / np.linalg.norm(chosen)


def displayed_state(
    copies: MultiChain,
    turn: Extensor,
    readings: Callable[[MultiChain], np.ndarray],
    cubical: Cubical,
    travelling: bool,
) -> MultiChain:
    """One state of a level for display (`displayed_combination` on the level's `copies` alone, `[k] MultiChain`,
    orthonormal and closed under `turn * copy`), its three colours the signed `readings` (`[k, 3, *shape]`), each
    shown by its size."""
    chosen = displayed_combination([copies], turn, lambda states: readings(states)[:, :, None], cubical, travelling)
    return copies.map(lambda chain: (chosen[:, None] * chain.batch()).sum(axis=0).field())


# The colours of a projection: the first rows of the rotated pairs of a site, one row for each colour.
colour_groups = (1, 1, 1)
# How strongly a projection is held to show the state at a steady amplitude: the share of the density its colours
# hold, frame by frame, is asked to stay the same over the run and close to the whole.
amplitude_weight = 10.0


# The plane across the grey axis of colour space, two orthonormal directions in it: a colour's offset there is its hue
# and saturation, nothing of its brightness.
hue_plane = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, -2.0]]) / np.sqrt([[2.0], [6.0]])   # [2, 3]
# The floor under each of a frame's two spreads of hue, against the squared saturation of a primary, `2 / 3`: a frame of
# two colours, whose hues spread along one line, ranks above a frame of one colour and below one of three or more.
hue_floor = 0.05


def frame_colour_volumes(colours: jax.Array) -> jax.Array:
    """How many colours each frame of each line shows at once (`[n_lines, n_frames]`), from the colours (`[3, n_lines,
    n_frames, n_sites]`, non-negative): in each frame each site's colour direction is placed in the plane across the
    grey axis (`hue_plane`), and the frame's colour volume is the area of their spread about the frame's mean colour
    there, each site weighted by its brightness (a determinant, over `hue_floor`). A frame of one colour, white, grey or
    any single hue, has no spread and the least volume; saturated colours side by side in one frame the most."""
    brightness = colours.sum(axis=0)                                          # [n_lines, n_frames, n_sites]
    # Each site's colour as a direction, the darkest sites, which weigh nothing, kept finite.
    directions = colours / jnp.sqrt((colours ** 2).sum(axis=0) + (1e-6 * brightness.mean()) ** 2)
    hues = jnp.einsum("hc,clfs->lfsh", hue_plane, directions)                # [n_lines, n_frames, n_sites, 2]
    weights = brightness / brightness.sum(axis=2, keepdims=True)              # [n_lines, n_frames, n_sites]
    offsets = hues - jnp.einsum("lfs,lfsh->lfh", weights, hues)[:, :, None]   # [n_lines, n_frames, n_sites, 2]
    spreads = jnp.einsum("lfs,lfsh,lfsk->lfhk", weights, offsets, offsets)   # [n_lines, n_frames, 2, 2]
    return jnp.linalg.det(spreads + hue_floor * jnp.eye(2))


def colour_measure(colours: jax.Array, whole: jax.Array) -> jax.Array:
    """Minus the mean over every frame of every line of the log of how many colours the frame shows at once
    (`frame_colour_volumes` of the colours, `[3, n_lines, n_frames, n_sites]`): a projection that shows many colours in
    every frame shows many over the run. Added is `amplitude_weight` times the worst line's spread of the share of its
    density (`whole`, `[n_lines, n_frames, n_sites]`) the colours hold from frame to frame, over its mean, and its
    shortfall from the whole: a projection through which any line passes into darkness scores badly however colourful
    it is."""
    shares = colours.sum(axis=(0, 3)) / whole.sum(axis=2)                    # [n_lines, n_frames]
    mean = shares.mean(axis=1)
    return -jnp.log(frame_colour_volumes(colours)).mean() + amplitude_weight * (shares.std(axis=1) / mean + 1 - mean).max()


def component_measure(colours: jax.Array) -> jax.Array:
    """Minus the mean over every frame of every line of the log of how many colours the frame shows at once
    (`frame_colour_volumes` of the colours, `[3, n_lines, n_frames, n_sites]`, each the size of one real combination of
    a site's components), plus `amplitude_weight` times the worst line's spread of its brightness from frame to frame,
    over its mean: the colours need hold no set share of the field, only show each line at a steady brightness."""
    brightness = colours.sum(axis=(0, 3))                                     # [n_lines, n_frames]
    return -jnp.log(frame_colour_volumes(colours)).mean() + amplitude_weight * (brightness.std(axis=1) / brightness.mean(axis=1)).max()


@jax.jit
def component_spread(generator: jax.Array, components: jax.Array, first: jax.Array) -> jax.Array:
    """The component measure (`component_measure`) of the rotation `first @ exp(A)` of a site's real components
    (`components`, `[m, n_lines, n_frames, n_sites]`), `A` the antisymmetric part of `generator` (`[m, m]`) and `first`
    (`[m, m]`, orthogonal) the rotation it turns from: the colours are the sizes of the rotated components' first three
    rows."""
    rotation = first @ jax.scipy.linalg.expm((generator - generator.T) / 2)
    return component_measure(jnp.abs(jnp.einsum("ij,jlfp->ilfp", rotation[:3], components)))


component_spread_and_gradient = jax.jit(jax.value_and_grad(component_spread))


def component_rotation(components: np.ndarray, first: np.ndarray) -> np.ndarray:
    """The rotation (`[m, m]`, orthogonal) of every site's real components whose first three rows are a picture's red,
    green and blue, each the size of its real combination of the components (`components`, `[m, n_lines, n_frames,
    n_sites]`, the frames of the lines shown with it, read at one phase), chosen once for a whole run for the most
    colours in every frame at a steady brightness (`component_measure`), turning from the rotation `first` (`[m, m]`):
    started there, the choice scores at least as well as `first` does."""
    from scipy.optimize import minimize

    m = components.shape[0]
    arguments = (jnp.asarray(components, dtype=jnp.float64), jnp.asarray(first, dtype=jnp.float64))

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = component_spread_and_gradient(jnp.asarray(flat.reshape(m, m)), *arguments)
        return float(value), np.asarray(gradient, dtype=float).ravel()

    best = minimize(objective, np.zeros(m * m), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    generator = best.x.reshape(m, m)
    return first @ np.asarray(jax.scipy.linalg.expm(jnp.asarray((generator - generator.T) / 2)))


@jax.jit
def colour_spread(generator: jax.Array, pairs: jax.Array) -> jax.Array:
    """The colour measure (`colour_measure`) of the rotation `exp(i H)` (`H` Hermitian, its real and imaginary
    parts the two halves of `generator`, `[2, m, m]`): the squared sizes of the first rows of the rotated `pairs`
    (`[m, n_lines, n_frames, n_sites]` complex), one row for each colour (`colour_groups`), are the three colours."""
    real, imaginary = generator[0], generator[1]
    hermitian = (real + real.T) / 2 + 1j * (imaginary - imaginary.T) / 2
    rotation = jax.scipy.linalg.expm(1j * hermitian)
    densities = jnp.abs(jnp.einsum("ij,jlfp->ilfp", rotation, pairs)) ** 2    # [m, n_lines, n_frames, n_sites]
    bounds = np.cumsum((0,) + colour_groups)
    colours = jnp.stack([densities[start:end].sum(axis=0) for start, end in zip(bounds[:-1], bounds[1:])])   # [3, n_lines, n_frames, n_sites]
    return colour_measure(colours, (jnp.abs(pairs) ** 2).sum(axis=0))


colour_spread_and_gradient = jax.jit(jax.value_and_grad(colour_spread))


def colour_rotation(pairs: np.ndarray) -> np.ndarray:
    """The unitary rotation (`[m, m]` complex) of every site's phase pairs whose first rows are a picture's colours
    (`colour_groups`), chosen once for a whole run: the one whose colours walk most widely around the hues over `pairs`
    (`[m, n_lines, n_frames, n_sites]` complex, the pairs of the sites of the frames of the lines shown with it, each
    pair turned alike by any turn of the phase), every line at a steady brightness (`colour_measure`). Each colour is the squared size of one fixed complex combination of all of a site's components, so the
    picture is a linear projection of the field itself, unchanged by any turn of the phase or the gauge, and the three
    colours together hold as much of the density as three such combinations can."""
    from scipy.optimize import minimize

    m = pairs.shape[0]
    pairs = jnp.asarray(pairs, dtype=jnp.complex128)

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = colour_spread_and_gradient(jnp.asarray(flat.reshape(2, m, m)), pairs)
        return float(value), np.asarray(gradient, dtype=float).ravel()

    best = minimize(objective, np.zeros(2 * m * m), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    real, imaginary = best.x.reshape(2, m, m)
    hermitian = (real + real.T) / 2 + 1j * (imaginary - imaginary.T) / 2
    return np.asarray(jax.scipy.linalg.expm(1j * jnp.asarray(hermitian)))


@jax.jit
def spin_spread(parameters: jax.Array, pairs: jax.Array, up: jax.Array, down: jax.Array) -> jax.Array:
    """The colour measure (`colour_measure`) of a projection that respects spin: red a combination of the spin-up pairs
    (`up`, `[4, m]`, orthonormal rows), blue a combination of the spin-down pairs (`down`), green any combination
    orthogonal to both; each colour the squared size of its combination of `pairs` (`[m, n_lines, n_frames, n_sites]` complex). The red
    and blue combinations and green's direction are the real and imaginary halves of `parameters` (`[2, 4 + 4 + m]`)."""
    weights = parameters[0] + 1j * parameters[1]
    red = weights[:4] @ up
    red = red / jnp.linalg.norm(red)
    blue = weights[4:8] @ down
    blue = blue / jnp.linalg.norm(blue)
    green = weights[8:] - (jnp.vdot(red, weights[8:]) * red + jnp.vdot(blue, weights[8:]) * blue)
    green = green / jnp.linalg.norm(green)
    colours = jnp.abs(jnp.einsum("ci,ilfp->clfp", jnp.stack([red, green, blue]).conj(), pairs)) ** 2   # [3, n_lines, n_frames, n_sites]
    return colour_measure(colours, (jnp.abs(pairs) ** 2).sum(axis=0))


spin_spread_and_gradient = jax.jit(jax.value_and_grad(spin_spread))


def spin_projection(pairs: np.ndarray, spin: np.ndarray) -> np.ndarray:
    """The three rows (`[3, m]` complex) of a projection of every site's phase pairs that respects spin, chosen once for
    a whole run for the widest walk around the hues over `pairs` (`[m, n_lines, n_frames, n_sites]` complex): red from the pairs of spin up, blue
    from those of spin down, green any combination orthogonal to both, where `spin` (`[m, m]` Hermitian, squaring to
    one) is the spin read at a site. A state of one spin shows in red and green or in blue and green, a mixture in all
    three."""
    from scipy.optimize import minimize

    values, vectors = np.linalg.eigh(spin)
    up, down = vectors[:, values > 0].T, vectors[:, values < 0].T            # [4, m] each
    m = pairs.shape[0]
    arguments = (jnp.asarray(pairs, dtype=jnp.complex128), jnp.asarray(up), jnp.asarray(down))

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = spin_spread_and_gradient(jnp.asarray(flat.reshape(2, -1)), *arguments)
        return float(value), np.asarray(gradient, dtype=float).ravel()

    start = np.random.default_rng(0).normal(size=(2, 8 + m))
    best = minimize(objective, start.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    weights = best.x.reshape(2, -1)[0] + 1j * best.x.reshape(2, -1)[1]
    red = weights[:4] @ up
    red = red / np.linalg.norm(red)
    blue = weights[4:8] @ down
    blue = blue / np.linalg.norm(blue)
    green = weights[8:] - (np.vdot(red, weights[8:]) * red + np.vdot(blue, weights[8:]) * blue)
    return np.stack([red, green / np.linalg.norm(green), blue])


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
    ascending order): one combination of the line's carried modes and their quarter turns, the same coefficients at
    every value. The carried `modes` (`[n_taken, k] MultiChain`, each keeping its identity along the flow) fall into
    lines at the value `start` by their `energies` there (`[k] Scalar+`), modes within `tolerance` of each other one
    line. The combinations allowed lie in one sector of `symmetry` at the start, a map of the problem's that squares to
    one (such as the half turn about the middle, which takes one well onto the other), the sector holding more of the
    line, so that the state has the symmetry's balance. Among them the one shown is chosen once, over `n_pick_frames`
    values spread over the whole run, for the most colour in the picture's own colours: `readings` gives each colour's
    components at the vertices (`[k, 3, n_components, *shape]`, `displayed_combination`)."""
    xp = turn.context.xp
    values = np.asarray(energies.to_array()).ravel()                         # [k]
    order = np.argsort(values)
    lines = np.split(order, np.flatnonzero(np.diff(values[order]) > tolerance) + 1)
    template = modes.map(lambda chain: chain[0, 0])
    rows, turned = modes.pack(), (turn * modes).pack()                       # [n_taken, k, dof] each
    n_taken = rows.shape[0]
    sampled = np.unique(np.round(np.linspace(0, n_taken - 1, n_pick_frames)).astype(int))
    shown = []
    for line in lines:
        basis = np.asarray(xp.concatenate([rows[:, line], turned[:, line]], axis=1), dtype=np.float64)   # [n_taken, 2 m, dof]
        # The symmetry on the line's span at the start, as a map of the coefficients on its modes and their turns, and
        # the projections onto its two sectors; the one holding more of the line is kept.
        mirrored = np.asarray(symmetry(template.unpack(xp.asarray(basis[start], dtype=rows.dtype))).pack(), dtype=np.float64)
        on_basis, *_ = np.linalg.lstsq(basis[start].T, mirrored.T, rcond=None)
        sectors = [0.5 * (np.eye(len(on_basis)) + sign * on_basis.T) for sign in (1.0, -1.0)]
        kept = max(sectors, key=lambda projector: float(np.sum((projector @ basis[start]) ** 2)))
        # The kept sector as coefficients of an orthonormal span at the start (`[r, 2 m]`), the same at every value.
        left, sizes, _ = np.linalg.svd(kept @ basis[start], full_matrices=False)
        significant = sizes > 1e-3 * sizes[0]
        coefficients = (left[:, significant] / sizes[significant]).T @ kept   # [r, 2 m]
        frames = [template.unpack(xp.asarray(coefficients @ basis[index], dtype=rows.dtype)) for index in sampled]
        chosen = displayed_combination(frames, turn, readings, cubical, travelling) @ coefficients   # [2 m]
        shown.append(np.einsum("m,tmd->td", chosen, basis))                  # [n_taken, dof]
    return template.unpack(xp.asarray(np.stack(shown, axis=1), dtype=rows.dtype))
