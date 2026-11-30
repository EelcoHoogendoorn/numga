"""This module models a planar electron bound in a round well in a magnetic field on a periodic cubical torus.

The electron is modelled as an even element of the internal algebra `t- s+ a+` carried across the vertices, edges, and faces of a periodic cubical torus. Electric charge turns states in the internal plane `sa`, so a magnetic field places a charge rotor on every edge of the coboundary, and subtracting its metric adjugate under `(t >> Electron).dual_inverse()` gives a skew-adjoint spatial operator. Multiplying by `sa`, subtracting the grade-alternating rest mass `tsa * Electron * (mass * s)`, and adding the round potential well evaluated at unwrapped cell centres yields a real symmetric Hamiltonian.

The electron's spin is the sense in which the two-dimensional Hodge star turns its spatial cochain grades against the sense in which its phase turns in `sa`. Pairing states with `(-0.5 * sa) * star` separates the two spin senses and splits the circling levels into an aligned doublet and an anti-aligned doublet even at zero magnetic field.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.fine_structure import numerical
from examples.util.integrators import evolve_strang_leapfrog
from numga import Algebra, NumpyContext, stack, where
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

# Spatial geometry on the two-dimensional torus.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-
SpaceScalar = space.gatype.scalar()                                           # Scalar+

# Internal time-and-mass algebra `t-s+a+`: mass multiplies by `s`, charge turns in `sa`.
ga = Algebra("t-s+a+")
ctx = NumpyContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+
PhaseRotor = (mv.scalar() + mv.sa).gatype                                     # Rotor+

# Positive-definite metric pairing on even internal states: `(electron_metric(e) & e).select[0] == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-
# Positive-energy vertex electron at rest: `(-tsa * at_rest * s) == at_rest`.
at_rest = ((mv.scalar() + mv.ta) / np.sqrt(2)).cast(Electron)                 # [] Electron+
# Two spin senses across four internal components give eight real states per spatial level.
n_copies = 8


# --- plumbing -------------------------------------------------------------------------
def periodic_displacements(displacements: SpacePoint, box_span: float) -> SpacePoint:
    """Periodic displacements on the torus wrap each axis difference onto `[-box_span / 2, box_span / 2)`."""
    half_box = 0.5 * box_span
    displacements = displacements + where(
        (smv.x & displacements) < -half_box, 0 * displacements + box_span * smv.x.dual(), 0 * displacements
    )
    displacements = displacements + where(
        (smv.y & displacements) < -half_box, 0 * displacements + box_span * smv.y.dual(), 0 * displacements
    )
    displacements = displacements - where(
        (smv.x & displacements) >= half_box, 0 * displacements + box_span * smv.x.dual(), 0 * displacements
    )
    return displacements - where(
        (smv.y & displacements) >= half_box, 0 * displacements + box_span * smv.y.dual(), 0 * displacements
    )


def cell_centres(cubical: Cubical, positions: SpacePoint, box_span: float) -> tuple[SpacePoint, ...]:
    """Unwrapped cell centres give the midpoint positions (`SpacePoint-[V, E, F]`) of vertices, edges, and faces on `cubical`."""
    centres = [positions]
    for grade in range(1, cubical.n_dim + 1):
        anchors = positions.batch()[cubical.anchors[grade]].field()           # SpacePoint-[N[grade]]
        # Unwrap corner offsets from each cell's anchor before averaging so seam-crossing cells stay whole.
        corner_offsets = periodic_displacements(cubical.incidence[grade, 0] * positions - anchors[None], box_span)
        centres.append(anchors + corner_offsets.mean(axis=0))
    return tuple(centres)


def edge_axes(cubical: Cubical, positions: SpacePoint, spacing: float, box_span: float) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (`[E]`, `[E]`) identify edges aligned with the `x` and `y` axes."""
    edge_steps = periodic_displacements(cubical.d[0] * positions, box_span)   # SpacePoint-[E]
    is_x = np.asarray((smv.x & edge_steps).abs() > 0.5 * spacing)             # [E]
    is_y = np.asarray((smv.y & edge_steps).abs() > 0.5 * spacing)             # [E]
    return is_x, is_y


def field_angles(
    cubical: Cubical,
    positions: SpacePoint,
    spacing: float,
    box_span: float,
    fields: np.ndarray,
) -> np.ndarray:
    """Landau-gauge edge phase angles (`[n_fields, E]`) in `sa` grow linearly with `x` on `y`-edges and close the periodic jump on the boundary `x`-edges."""
    is_x, _ = edge_axes(cubical, positions, spacing, box_span)
    coords = cubical.coordinates.astype(float)                                # [V, 2]
    tails = cubical.elements[1][:, 0]                                         # [E]
    tail_x, tail_y = coords[tails, 0], coords[tails, 1]                       # [E], [E]
    flux = fields[:, None] * spacing ** 2                                     # [n_fields, 1]
    seam = np.where(tail_x == cubical.shape[0] - 1, -flux * cubical.shape[0] * tail_y[None, :], 0.0)
    return np.where(is_x[None, :], seam, flux * tail_x[None, :])


def hodge_star(cubical: Cubical, positions: SpacePoint, spacing: float, box_span: float) -> ChainMap:
    """The two-dimensional Hodge star (`ChainMap`) on `cubical` maps anchor vertices to faces, faces to minus vertices, `x`-edges to `-y`-edges, and `y`-edges to `x`-edges, satisfying `star * star == -1`."""
    V, E, _ = cubical.n_elements
    is_x, is_y = edge_axes(cubical, positions, spacing, box_span)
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


def bound_levels(
    hamiltonian: ChainMap,
    template: MultiChain,
    floor: float,
    n_states: int,
) -> tuple[Scalar, MultiChain]:
    """The lowest `n_states` bound levels closest to `floor` give ascending energies (`[n_states] Scalar+`) and orthonormal electron cochains (`[n_states] MultiChain`)."""
    return numerical.chain_eigsh_near(hamiltonian, template, floor, n_states)


def spin_parts(star: ChainMap, electron: MultiChain) -> tuple[MultiChain, MultiChain]:
    """The Hodge spin involution `sa * star` splits `electron` into its spin-up (`+1/2`) and spin-down (`-1/2`) components."""
    turned = mv.sa * star(electron)
    return 0.5 * (electron - turned), 0.5 * (electron + turned)


def spins(star: ChainMap, electrons: MultiChain) -> Scalar:
    """Pairing each unit-norm electron state with `(-0.5 * sa) * star` gives its spin expectation value (`[...] Scalar+`)."""
    turned = mv.sa * star(electrons)
    return (-0.5 * (electron_metric(electrons) & turned)).select[0]


def within(shell: MultiChain, seed: MultiChain) -> MultiChain:
    """Orthogonal projection maps `seed` onto the orthonormal electron states of `shell` (`[n_shell] MultiChain`)."""
    shares = (electron_metric(shell) & seed).select[0]                        # [n_shell] Scalar+
    return shell.map(lambda chain: (shares * chain).sum(axis=0))


def precession_states(
    hamiltonians: tuple[ChainMap, ...],
    well: MultiChain,
    initial: MultiChain,
    step: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[MultiChain, ...]]:
    """Each yielded tuple holds synchronized planar electron cochains turning under `-sa * hamiltonian`,
    spaced by `n_substeps` explicit Strang-split staggered leapfrog steps of size `step`."""
    n_elements = tuple(len(chain.batch()) for chain in initial)
    split = ChainMap.parity(n_elements) * (mv.t * Electron * mv.t.inverse())
    # Subtract the diagonal scalar well from `-sa * hamiltonian` so the remaining kinetic+magnetic+mass rate is strictly off-diagonal under `split`.
    free_rates = tuple(-mv.sa * (hamiltonian - well) for hamiltonian in hamiltonians)
    half_rotor = well.map(lambda pot: (-0.5 * step * pot * mv.sa).exp())

    even = 0.5 * (initial + split(initial))
    odd = 0.5 * (initial - split(initial))
    start_even = tuple(even for _ in free_rates)
    start_odd = tuple(odd for _ in free_rates)

    def pair_rates(states: tuple[MultiChain, ...]) -> tuple[MultiChain, ...]:
        return tuple(rate(state) for rate, state in zip(free_rates, states))

    def pair_turn(states: tuple[MultiChain, ...]) -> tuple[MultiChain, ...]:
        return tuple(half_rotor * state for state in states)

    for cur_even, cur_odd in evolve_strang_leapfrog(
        start_even, start_odd, pair_rates, pair_rates, pair_turn, step, n_substeps, n_frames,
    ):
        yield tuple(first + second for first, second in zip(cur_even, cur_odd))


def vertex_densities(cubical: Cubical, electron: MultiChain) -> Scalar:
    """Averaging edge and face densities onto adjacent vertices collects the full probability density of `electron` onto vertices (`[...] Scalar+[V]`)."""
    cell_densities = electron.map(lambda chain: (electron_metric(chain) & chain).select[0])
    return cubical.vertex_average.adjugate()(cell_densities)[0]


def spin_densities(cubical: Cubical, star: ChainMap, electron: MultiChain) -> Scalar:
    """Vertex-lifted spin-up and spin-down densities (`[2, ...] Scalar+[V]`) separate the probability density of `electron` by spin sense."""
    spin_up, spin_down = spin_parts(star, electron)
    return stack((vertex_densities(cubical, spin_up), vertex_densities(cubical, spin_down)))
