"""This module models a planar electron bound in a round well in a magnetic field on a periodic cubical torus.

The electron is modelled as an even element of the internal algebra `t- s+ a+` carried across the vertices, edges, and faces of a periodic cubical torus. Electric charge turns states in the internal plane `sa`, so a magnetic field places a charge rotor on every edge of the coboundary, and subtracting its metric adjugate under `(t >> Electron).dual_inverse()` gives a skew-adjoint spatial operator. The field is uniform about the middle of the torus and falls to nothing near its edge, in the symmetric gauge, so that every strength closes on the torus. Multiplying by `sa`, subtracting the grade-alternating rest mass `tsa * Electron * (mass * s)`, and adding the round potential well evaluated at unwrapped cell centres yields a real symmetric Hamiltonian.

The electron's spin is the sense in which the two-dimensional Hodge star turns its spatial cochain grades against the sense in which its phase turns in `sa`. Pairing states with `(-0.5 * sa) * star` separates the two spin senses and splits the circling levels into an aligned doublet and an anti-aligned doublet even at zero magnetic field.

The solved states are grouped into levels by their energies alone, by single linkage at a stated gap. The states of one level differ slightly in energy, because each kind of cell reads the well at its own middle.

The electron is stepped by the leapfrog of the lattice. It holds the field in the two halves that the temporal parity `t * Electron * t.inverse()` splits it into, the moving half half a step on, and updates each half from the other. The well turns each cell in place, so it enters as a rotor on each time link, split into two half links on either side of each update. The eigenvectors of the symmetric Hamiltonian are modes of that step only to the square of the time step, and the exact modes of the step are found from them, at a step scaled so that the levels a run shows beat once in a whole number of steps.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import numpy as np

from examples.standard_model.compactified_mass import numerical
from examples.util import exact_modes, staggered
from numga import Algebra, concatenate, where
from numga.backend.jax import JaxContext
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse, SparseExtensor
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Spatial geometry on the two-dimensional torus.
space = Algebra("x+y+")
smv = JaxContext(space, np.float32).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-
SpaceScalar = space.gatype.scalar()                                           # Scalar+

# Internal time-and-mass algebra `t-s+a+`: mass multiplies by `s`, charge turns in `sa`.
ga = Algebra("t-s+a+")
ctx = JaxContext(ga, np.float32)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+
PhaseRotor = (mv.scalar() + mv.sa).gatype                                     # Rotor+

# Positive-definite metric pairing on even internal states: `(electron_metric(e) & e).select[0] == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-
# The electron's own internal parity, the sign of the rest energy on vertices and faces; commutes with both the
# electric-potential and mass-well Hamiltonians, splitting the staggered lattice into two decoupled identical copies
# whose half-turn signs on edges are opposite.
rest_parity = -(mv.tsa * Electron * mv.s)                                     # [] Electron+ <- Electron+


# --- plumbing -------------------------------------------------------------------------
def periodic_displacements(displacements: SpacePoint, box: SpacePoint) -> SpacePoint:
    """Periodic displacements on the torus whose sides the displacement `box` spans wrap each axis difference onto the half side either way of nothing, each axis by its own side `axis & box`."""
    for axis in (smv.x, smv.y):
        side = axis & box                                                     # [] SpaceScalar+
        across = 0 * displacements + side * axis.dual()                       # [...] SpacePoint-
        displacements = displacements + where((axis & displacements) < -0.5 * side, across, 0 * displacements)
        displacements = displacements - where((axis & displacements) >= 0.5 * side, across, 0 * displacements)
    return displacements


def cell_centres(cubical: Cubical, positions: SpacePoint, box: SpacePoint) -> tuple[SpacePoint, ...]:
    """Unwrapped cell centres give the midpoint positions (`SpacePoint-[V, E, F]`) of vertices, edges, and faces on `cubical`."""
    centres = [positions]
    for grade in range(1, cubical.n_dim + 1):
        anchors = positions.batch()[cubical.anchors[grade]].field()           # SpacePoint-[N[grade]]
        # Unwrap corner offsets from each cell's anchor before averaging so seam-crossing cells stay whole.
        corner_offsets = periodic_displacements(cubical.incidence[grade, 0] * positions - anchors[None], box)
        centres.append(anchors + corner_offsets.mean(axis=0))
    return tuple(centres)


def edge_axes(cubical: Cubical, positions: SpacePoint, spacing: float, box: SpacePoint) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (`[E]`, `[E]`) identify edges aligned with the `x` and `y` axes."""
    edge_steps = periodic_displacements(cubical.d[0] * positions, box)   # SpacePoint-[E]
    is_x = np.asarray((smv.x & edge_steps).abs() > 0.5 * spacing)             # [E]
    is_y = np.asarray((smv.y & edge_steps).abs() > 0.5 * spacing)             # [E]
    return is_x, is_y


def levels(energies: Scalar, gap: float) -> list[np.ndarray]:
    """The states of each level as indices into `energies` (`[n_states] Scalar+`), the levels in ascending order of energy. Single linkage at `gap` starts a new level wherever two neighbouring energies lie more than `gap` apart, as `clusters` in `geometric_calculus/discrete/halide/block_solver.py` groups a solve. The highest level is left out, since a solve may have found only some of its states."""
    order = energies.argsort()                                                # [n_states]
    ascending = energies[order]                                               # [n_states] Scalar+
    breaks = np.flatnonzero((ascending[1:] - ascending[:-1]) > gap) + 1
    return np.split(order, breaks)[:-1]


def looping_step(step: float, turn: Scalar, n_steps: int) -> float:
    """The time step at which a turn of `turn` per step at the step `step` (`[] Scalar+`) closes in `n_steps` steps, the turn growing nearly in proportion to the step."""
    return float(step * (2 * np.pi / n_steps) / turn.to_array())


def rollout_length(gap: Scalar, step: float, n_gap_turns: float) -> int:
    """The steps of size `step` over which two phases whose energies lie `gap` apart (`[] Scalar+`) turn `n_gap_turns` times against each other: the length of a rollout that tells a block of levels from the nearest level outside it."""
    return int(np.ceil(n_gap_turns * 2 * np.pi / (step * float(gap.to_array()))))


def tapered_field_angles(
    cubical: Cubical,
    positions: SpacePoint,
    spacing: float,
    box: SpacePoint,
    flux_quanta: np.ndarray,
    taper_edge: float,
    taper_width: float,
) -> np.ndarray:
    """Symmetric-gauge edge phase angles (`[n_fields, E]`) in `sa` carry `flux_quanta` (`[n_fields]`) of magnetic flux through the torus's face in a field that is uniform about the middle. The potential turns about the middle, is read at each edge's own midpoint, and falls to nothing between `taper_edge - taper_width` and `taper_edge` of each axis's length from the middle, so every field strength closes on the torus."""
    is_x, _ = edge_axes(cubical, positions, spacing, box)
    shape = np.asarray(cubical.shape)
    tails = cubical.coordinates[cubical.elements[1][:, 0]].astype(float)      # [E, 2]
    midpoints = tails + 0.5 * np.stack((is_x, ~is_x), axis=-1) - shape / 2    # [E, 2]
    ramp = np.clip((taper_edge * shape - np.abs(midpoints)) / (taper_width * shape), 0.0, 1.0)
    window = (np.sin(0.5 * np.pi * ramp) ** 2).prod(axis=-1)                  # [E]
    turning = np.where(is_x, -0.5 * midpoints[:, 1], 0.5 * midpoints[:, 0]) * window   # [E]
    return 2 * np.pi * flux_quanta[:, None] / shape.prod() * turning


def magnetic_half_turn(cubical: Cubical, angles: np.ndarray) -> ChainMap:
    """The half turn about the middle of the box in the field of edge angles `angles` (`[E]`): each cell carried onto the one whose anchor is the image of its far corner, and, since the transported coboundary holds every cell in the frame of its anchor, each value carried across its cell from the frame of the image's anchor to that of its far corner, along an edge by the edge's link and across a face by half its four links, the mean of the two paths around it. It commutes with the step as nearly as the flux through one face allows."""
    across = (np.zeros(cubical.n_elements[0]), angles, 0.5 * cubical.incidence[2, 1](angles).sum(axis=0))
    carried = ChainMap.diagonal(tuple((phi * mv.sa).exp().field() * Electron for phi in across))
    return carried * staggered.reflection_pullback(cubical, (0, 1))


def hodge_star(cubical: Cubical, positions: SpacePoint, spacing: float, box: SpacePoint) -> ChainMap:
    """The two-dimensional Hodge star (`ChainMap`) on `cubical` maps anchor vertices to faces, faces to minus vertices, `x`-edges to `-y`-edges, and `y`-edges to `x`-edges, satisfying `star * star == -1`."""
    V, E, _ = cubical.n_elements
    is_x, is_y = edge_axes(cubical, positions, spacing, box)
    x_edges, y_edges = np.flatnonzero(is_x), np.flatnonzero(is_y)
    # Pair the x-edge and y-edge sharing each anchor vertex so edge grades turn in place.
    x_by_vertex = np.empty(V, dtype=np.intp)
    y_by_vertex = np.empty(V, dtype=np.intp)
    x_by_vertex[cubical.anchors[1][x_edges]] = x_edges
    y_by_vertex[cubical.anchors[1][y_edges]] = y_edges
    star_edges = Sparse(
        np.concatenate((-np.ones(V), np.ones(V))),
        np.concatenate((y_by_vertex, x_by_vertex)),
        np.concatenate((x_by_vertex, y_by_vertex)),
        (E, E),
    )
    return ChainMap(
        {
            (2, 0): cubical.anchor[2, 0] * Electron,
            (0, 2): -cubical.anchor[2, 0].adjugate() * Electron,
            (1, 1): star_edges * Electron,
        },
        n_grades=3,
    )


# --- math -----------------------------------------------------------------------------
def well_hamiltonian(
    cubical: Cubical,
    spacing: float,
    mass: float,
    well: MultiChain,
    angles: np.ndarray,
) -> ChainMap:
    """The real symmetric planar Hamiltonian (`ChainMap`) combines the gauge-coupled spatial operator, the grade-alternating rest mass, and the potential `well` across vertices, edges, and faces."""
    links = (angles * mv.sa).exp()                                            # [E] PhaseRotor+
    covariant = ChainMap.coboundary(cubical, links * Electron)
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    dirac = (covariant - codifferential) / spacing
    grade_parity = ChainMap.parity(cubical.n_elements)
    return mv.sa * dirac - grade_parity * (mv.tsa * Electron * (mass * mv.s)) + well


def half_link_coboundary(cubical: Cubical, angles: np.ndarray) -> ChainMap:
    """The coboundary (`ChainMap`) of an electron whose value on each cell is held in the frame of the cell's middle,
    for the field whose angle along each edge is `angles` (`[E]`): each facet's value is carried to the cell's middle by
    a half link, the turn in `sa` along the half edge between their middles. A facet across the direction `d` lies half
    a step from the cell's middle along `d`, and the half edge's angle is half the mean angle of the cell's edges along
    `d`, positive from the far facet and negative from the near one. A half turn about the middle takes cell middles to
    cell middles and half edges to half edges, so in a field it maps onto itself, this coboundary commutes with it."""
    n_sites = int(np.prod(cubical.shape))
    spans = [staggered.cell_kinds(cubical, grade)[np.arange(count) // n_sites].astype(bool) for grade, count in enumerate(cubical.n_elements)]   # [N[k], n_dim] each
    # The mean angle along each axis of each cell's edges along it, up the grades: an edge's own angle, then over the
    # facets of a cell that span the axis.
    means = [None, spans[1] * np.asarray(angles)[:, None]]                    # [N[1], n_dim]
    for grade in range(2, cubical.n_dim + 1):
        incidence = cubical.d[grade - 1]
        parallel = [Sparse(spans[grade - 1][incidence.columns, axis].astype(float), incidence.rows, incidence.columns, incidence.shape) for axis in range(cubical.n_dim)]
        means.append(np.stack([part(means[grade - 1][:, axis]) / np.maximum(part(np.ones(incidence.shape[1])), 1) for axis, part in enumerate(parallel)], axis=-1))
    blocks = []
    for grade, (incidence, shifted) in enumerate(zip(cubical.d, cubical.coboundary_edges)):
        # The direction each entry crosses: the axis its cell spans and its facet does not.
        crossed = np.argmax(spans[grade + 1][incidence.rows] & ~spans[grade][incidence.columns], axis=-1)   # [n_entries]
        half = 0.5 * means[grade + 1][incidence.rows, crossed] * np.where(shifted >= 0, 1.0, -1.0)   # [n_entries]
        turns = ((half * mv.sa).exp() * Electron).batch()                     # [n_entries] Electron+ <- Electron+
        blocks.append(SparseExtensor(turns * incidence.cells, incidence.rows, incidence.columns, incidence.shape))
    return ChainMap.from_shift(blocks, shift=1)


def uniform_field_coboundary(cubical: Cubical, plane: tuple[int, int], flux_quanta: float) -> ChainMap:
    """The coboundary (`ChainMap`) of an electron held in the frame of each cell's middle, carrying uniform magnetic
    flux `flux_quanta` through the torus face spanned by the two axes `plane` in the periodic symmetric gauge on the
    doubled half-step torus. Each cell sits at half-step coordinates `2 * anchor + span`, and every quarter-plaquette
    in `plane` encloses exact flux `2 * pi * flux_quanta / (4 * shape[a] * shape[b])` with the periodic seam jump on
    the last half-step row and column; a far facet is carried by the cell's own outgoing half link and a near facet by
    the reverse of the facet's outgoing half link."""
    first, second = plane
    shape = np.asarray(cubical.shape)
    n_first, n_second = 2 * int(shape[first]), 2 * int(shape[second])
    quarter_flux = 2 * np.pi * flux_quanta / (n_first * n_second)
    n_sites = cubical.n_vertices
    spans = [staggered.cell_kinds(cubical, grade)[np.arange(count) // n_sites] for grade, count in enumerate(cubical.n_elements)]   # [N[k], n_dim]
    # Outgoing half-step angle along each axis from every cell's middle on the doubled torus.
    outgoing = []
    for grade, count in enumerate(cubical.n_elements):
        half_at = 2 * cubical.coordinates[cubical.anchors[grade]] + spans[grade]   # [N[grade], n_dim]
        angles = np.zeros((count, cubical.n_dim), dtype=np.float64)           # [N[grade], n_dim]
        seam_first = np.where(half_at[:, first] == n_first - 1, 1.0 + n_first, 1.0)
        seam_second = np.where(half_at[:, second] == n_second - 1, 1.0 + n_second, 1.0)
        angles[:, first] = -0.5 * quarter_flux * (half_at[:, second] - 0.5 * n_second) * seam_first
        angles[:, second] = 0.5 * quarter_flux * (half_at[:, first] - 0.5 * n_first) * seam_second
        outgoing.append(angles)
    blocks = []
    for grade, (incidence, shifted) in enumerate(zip(cubical.d, cubical.coboundary_edges)):
        # The axis crossed from facet to cell: spanned by the cell and not by the facet.
        crossed = np.argmax(spans[grade + 1][incidence.rows].astype(bool) & ~spans[grade][incidence.columns].astype(bool), axis=-1)   # [n_entries]
        half = np.where(shifted >= 0, outgoing[grade + 1][incidence.rows, crossed], -outgoing[grade][incidence.columns, crossed])   # [n_entries]
        turns = ((half * mv.sa).exp() * Electron).batch()                     # [n_entries] Electron+ <- Electron+
        blocks.append(SparseExtensor(turns * incidence.cells, incidence.rows, incidence.columns, incidence.shape))
    return ChainMap.from_shift(blocks, shift=1)


def uniform_half_turn(cubical: Cubical, plane: tuple[int, int], flux_quanta: float) -> ChainMap:
    """The magnetic half turn (`ChainMap`) in `plane` about the middle vertex of `cubical` for
    `uniform_field_coboundary`: the cochain reflection pullback across both axes of `plane`, multiplied on the two
    half-step seam lines `h_first == 0` and `h_second == 0` by the gauge rotor in `sa` that aligns the pulled-back
    half links with the gauge. Squares to the identity and commutes with the Hamiltonian and leapfrog for every
    integer `flux_quanta`."""
    first, second = plane
    shape = np.asarray(cubical.shape)
    n_first, n_second = 2 * int(shape[first]), 2 * int(shape[second])
    quarter_flux = 2 * np.pi * flux_quanta / (n_first * n_second)
    n_sites = cubical.n_vertices
    phases = []
    for grade, count in enumerate(cubical.n_elements):
        spans = staggered.cell_kinds(cubical, grade)[np.arange(count) // n_sites]   # [N[grade], n_dim]
        half_at = 2 * cubical.coordinates[cubical.anchors[grade]] + spans     # [N[grade], n_dim]
        h_first, h_second = half_at[:, first], half_at[:, second]
        on_second_seam = np.where(h_second == 0, -0.5 * quarter_flux * n_second * (h_first - 0.5 * n_first), 0.0)
        on_first_seam = np.where(h_first == 0, -0.5 * quarter_flux * n_first * (((n_second - h_second) % n_second) - 0.5 * n_second), 0.0)
        phases.append(((on_second_seam + on_first_seam) * mv.sa).exp().field() * Electron)
    return ChainMap.diagonal(tuple(phases)) * staggered.reflection_pullback(cubical, plane)


def uniform_quarter_turn(cubical: Cubical, plane: tuple[int, int], flux_quanta: float) -> ChainMap:
    """The magnetic quarter turn (`ChainMap`) in the equal-sided `plane` `(first, second)` about the middle vertex of
    `cubical` (`(first, second) -> (-second, first)`) for `uniform_field_coboundary`: the oriented cochain pullback
    multiplied on the seam `h_second == 0` by the gauge rotor in `sa` that aligns the pulled-back half links with the
    gauge. Satisfies `quarter_turn^4 == 1` and commutes with the Hamiltonian and leapfrog for every integer
    `flux_quanta`."""
    first, second = plane
    shape = np.asarray(cubical.shape)
    middle = shape // 2
    n_side = 2 * int(shape[first])
    quarter_flux = 2 * np.pi * flux_quanta / (n_side * n_side)
    turn = np.eye(cubical.n_dim, dtype=int)                                   # [n_dim, n_dim]
    turn[first, first], turn[first, second] = 0, -1
    turn[second, first], turn[second, second] = 1, 0
    n_sites = cubical.n_vertices
    blocks = {}
    for grade, count in enumerate(cubical.n_elements):
        kinds = staggered.cell_kinds(cubical, grade)
        rows, columns, cells = [], [], []
        for within, spans in enumerate(kinds):
            image_spans = np.abs(turn) @ spans
            image_within = next(index for index, other in enumerate(kinds) if np.all(other == image_spans))
            # The turned anchor, shifted back one step along every axis onto which a spanned axis maps negatively.
            shift = np.minimum(turn * spans[None, :], 0).sum(axis=1)
            constant = middle - turn @ middle + shift
            image_coords = (constant[None, :] + cubical.coordinates @ turn.T) % shape[None, :]   # [V, n_dim]
            image_sites = np.ravel_multi_index(image_coords.T, cubical.shape)   # [V]
            spanned = np.flatnonzero(spans)
            sign = float(np.round(np.linalg.det(turn[:, spanned][np.flatnonzero(image_spans)]))) if len(spanned) else 1.0
            half_at = 2 * cubical.coordinates + spans[None, :]                # [V, n_dim]
            phase = np.where(half_at[:, second] == 0, -0.5 * quarter_flux * n_side * (half_at[:, first] - 0.5 * n_side), 0.0)
            rows.append(within * n_sites + np.arange(n_sites))
            columns.append(image_within * n_sites + image_sites)
            cells.append(((phase * mv.sa).exp() * (sign * Electron)).batch())
        blocks[(grade, grade)] = SparseExtensor(concatenate(cells, axis=0), np.concatenate(rows), np.concatenate(columns), (count, count))
    return ChainMap(blocks, n_grades=cubical.n_dim + 1)


def mass_well_hamiltonian(
    cubical: Cubical,
    spacing: float,
    masses: MultiChain,
    covariant: ChainMap,
) -> ChainMap:
    """The real symmetric planar Hamiltonian (`ChainMap`) of an electron whose mass varies from place to place combines the gauge-coupled spatial operator, from the coboundary `covariant` that carries the field (`ChainMap.coboundary` with the edges' rotors, cells held in their first corners' frames, or `half_link_coboundary`, cells held in their middles' frames), with the grade-alternating rest mass `tsa * Electron * (mass * s)`, the mass read on every cell from `masses` (`Scalar+` on the cells of each grade)."""
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    dirac = (covariant - codifferential) / spacing
    grade_parity = ChainMap.parity(cubical.n_elements)
    rest = ChainMap.diagonal(tuple(mass * (mv.tsa * Electron * mv.s) for mass in masses))
    return mv.sa * dirac - grade_parity * rest


def bound_levels(
    hamiltonian: ChainMap,
    template: MultiChain,
    floor: float,
    n_states: int,
) -> tuple[Scalar, MultiChain]:
    """The `n_states` bound states closest to `floor`, by shift-invert Lanczos on the assembled Hamiltonian, give ascending energies (`[n_states] Scalar+`) and orthonormal electron cochains (`[n_states] MultiChain`)."""
    return numerical.chain_eigsh(hamiltonian, template, n_states, floor)


def spin_parts(star: ChainMap, electron: MultiChain) -> tuple[MultiChain, MultiChain]:
    """The Hodge spin involution `sa * star` splits `electron` into its spin-up (`+1/2`) and spin-down (`-1/2`) components."""
    turned = mv.sa * star(electron)
    return 0.5 * (electron - turned), 0.5 * (electron + turned)


def spins(star: ChainMap, electrons: MultiChain) -> Scalar:
    """Pairing each unit-norm electron state with `(-0.5 * sa) * star` gives its spin expectation value (`[...] Scalar+`)."""
    turned = mv.sa * star(electrons)
    return (-0.5 * (electron_metric(electrons) & turned)).select[0]


def leapfrog_step(hamiltonian: ChainMap, well: MultiChain, split: ChainMap, electron: MultiChain, step: float) -> MultiChain:
    """One leapfrog step of size `step` of the electron on the cells (`MultiChain`, its moving half half a step on) under `hamiltonian`: the potential `well` (`Scalar+` on the cells of each grade) turns each cell by half a step of its energy on either side of each half's update, and the rest of `-sa * hamiltonian` carries each half of `split` into the other. Built inside a compiled function from arguments, one compilation serves every Hamiltonian of the same structure."""
    half_turns = well.map(lambda energy: ((mv.sa * (-0.5 * step)) * energy).exp())
    return exact_modes.time_link_stepped(-mv.sa * (hamiltonian - well), half_turns, split, step)(electron)


def leapfrog(hamiltonian: ChainMap, well: MultiChain, split: ChainMap) -> Callable[[MultiChain, float], MultiChain]:
    """One leapfrog step under `hamiltonian` as a map of the electron on the cells (`MultiChain`, its moving half half a step on) and the step's size, compiled once for every size: the potential `well` (`Scalar+` on the cells of each grade) turns each cell by half a step of its energy on either side of each half's update, and the rest of `-sa * hamiltonian` carries each half of `split` into the other."""
    return jax.jit(partial(leapfrog_step, hamiltonian, well, split))


def beating_modes(
    hamiltonian: ChainMap,
    well: MultiChain,
    split: ChainMap,
    shell: MultiChain,
    energies: Scalar,
    middle: Scalar,
    gap: Scalar,
    n_steps: int,
    n_gap_turns: float,
    n_rounds: int,
) -> tuple[Scalar, MultiChain, Scalar, float]:
    """The exact modes of the leapfrog under `hamiltonian` nearest its eigenvectors `shell` (`[k] MultiChain`, two whole levels either side of the energy `middle`, closed under `sa * state`) of `energies` (`[k] Scalar+`), at the step at which the two levels beat once in `n_steps` steps: their energies (`[k] Scalar+`, ascending), the modes (`[k] MultiChain`), what one step leaves outside each mode's turning over the mode's size (`[k] Scalar+`), and the step. The step is scaled once from the step at which the Hamiltonian's two levels would beat once in `n_steps` short steps, by the beat of the exact modes found there. The two levels are solved together at each step, warm from the modes found before, by `n_rounds` rounds of filtering with a rollout over `n_gap_turns` turns of the phase against the nearest level outside them, `gap` away (`[] Scalar+`), and Rayleigh–Ritz (`exact_modes.step_modes`): the rollout cannot tell apart two levels that lie closer than about `2 * pi / (n_filter * step)`."""
    stepped = leapfrog(hamiltonian, well, split)
    # Over a short step the beat turns by the difference of the levels' energies times the step.
    step = looping_step(1.0, energies[energies > middle].mean() - energies[energies < middle].mean(), n_steps)
    found, modes, _ = exact_modes.step_modes(
        shell, energies, partial(stepped, step=step), split, mv.sa, step, rollout_length(gap, step, n_gap_turns), n_rounds,
    )
    # A mode of energy `E` turns by `2 * arcsin(step * E / 2)` in each step.
    turns = 2 * (0.5 * step * found).arcsin()                                 # [k] Scalar+
    step = looping_step(step, turns[found > middle].mean() - turns[found < middle].mean(), n_steps)
    found, modes, residuals = exact_modes.step_modes(
        modes, found, partial(stepped, step=step), split, mv.sa, step, rollout_length(gap, step, n_gap_turns), n_rounds,
    )
    return found, modes, residuals, step
