"""This module models an electron on a periodic cubical torus whose mass changes sign across two walls.

On a one- or two-dimensional periodic cubical torus, the electron is modelled as an even element of
the internal algebra `t- s+ a+` carried on vertices, edges, and faces. Each cell grade evaluates the
wall mass at its own unwrapped cell centre, so vertices and horizontal edges lie on rows while
vertical edges and faces lie half a step between rows.

Subtracting the metric adjugate of the coboundary from the coboundary builds the skew-adjoint
spatial derivative `dirac`, and subtracting the alternating-parity mass coupling `t * Electron * s`
gives the first-order time-evolution rate, which maps each half of the spacetime-parity split
strictly into the other for two-step leapfrog stepping. Multiplying the rate from the left by `sa`
yields the symmetric energy Hamiltonian whose eigenvalues appear in opposite-sign pairs. On the
planar torus, combining `wall_flip` with cell parity and `t * Electron * s` forms a symmetric
involution that splits the electron into the chiral half bound to the lower wall and the opposite
half bound to the upper wall.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.domain_wall import numerical
from numga import Algebra, NumpyContext, stack, where
from numga.chains import ChainMap, MultiChain
from numga.sparse.numeric import Sparse
from numga.topology import Cubical

# Spatial geometry on the periodic torus.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpaceScalar = space.gatype.scalar()                                           # Scalar+
SpacePoint = space.gatype.antivector()                                        # Antivector-

# Internal time-and-mass algebra `t-s+a+`: mass acts along `s`, charge turns in `sa`.
ga = Algebra("t-s+a+")
ctx = NumpyContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+

# Positive-definite metric pairing on even internal states: `electron_metric(e) & e == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-


# --- plumbing -------------------------------------------------------------------------
def periodic_displacements(displacements: SpacePoint, box_span: tuple[float, float]) -> SpacePoint:
    """Wraps torus coordinate differences onto `[-span / 2, span / 2)` along each periodic spatial axis."""
    span_x, span_y = box_span
    if span_x > 0.0:
        half_x = 0.5 * span_x
        displacements = displacements + where(
            (smv.x & displacements) < -half_x, 0 * displacements + span_x * smv.x.dual(), 0 * displacements
        )
        displacements = displacements - where(
            (smv.x & displacements) >= half_x, 0 * displacements + span_x * smv.x.dual(), 0 * displacements
        )
    if span_y > 0.0:
        half_y = 0.5 * span_y
        displacements = displacements + where(
            (smv.y & displacements) < -half_y, 0 * displacements + span_y * smv.y.dual(), 0 * displacements
        )
        displacements = displacements - where(
            (smv.y & displacements) >= half_y, 0 * displacements + span_y * smv.y.dual(), 0 * displacements
        )
    return displacements


def cell_centres(cubical: Cubical, positions: SpacePoint, box_span: tuple[float, float]) -> tuple[SpacePoint, ...]:
    """The unwrapped midpoint positions (`SpacePoint-[N[k]]` per grade `k`) locate every cubical cell on `cubical`."""
    centres = [positions]
    for grade in range(1, cubical.n_dim + 1):
        anchors = positions.batch()[cubical.anchors[grade]].field()           # SpacePoint-[N[grade]]
        # Unwrap corner offsets from each cell's origin anchor so seam-crossing cells stay whole.
        corner_offsets = periodic_displacements(cubical.incidence[grade, 0] * positions - anchors[None], box_span)
        centres.append(anchors + corner_offsets.mean(axis=0))
    return tuple(centres)


def edge_axes(
    cubical: Cubical,
    positions: SpacePoint,
    spacing: float,
    box_span: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """These boolean masks (`[E]`, `[E]`) select edges directed along the `x` and `y` axes."""
    edge_steps = periodic_displacements(cubical.d[0] * positions, box_span)   # SpacePoint-[E]
    is_x = (smv.x & edge_steps).abs() > 0.5 * spacing                         # [E]
    is_y = (smv.y & edge_steps).abs() > 0.5 * spacing                         # [E]
    return is_x, is_y


def wall_flip_map(
    cubical: Cubical,
    positions: SpacePoint,
    spacing: float,
    box_span: tuple[float, float],
) -> ChainMap:
    """This symmetric involution `ChainMap` pairs each vertex with its anchored `y`-edge (`+1`) and
    each `x`-edge with its anchored face (`-1`) on a two-dimensional `Cubical` torus."""
    is_x, is_y = edge_axes(cubical, positions, spacing, box_span)
    n_edges = cubical.n_elements[1]
    edge_idx = np.arange(n_edges, dtype=np.intp)                              # [E]
    select_x = Sparse(is_x.astype(float), edge_idx, edge_idx, (n_edges, n_edges))
    select_y = Sparse(is_y.astype(float), edge_idx, edge_idx, (n_edges, n_edges))
    anchor_x = select_x * cubical.anchor[1, 0]                                # Scalar+[E <- V]
    anchor_y = select_y * cubical.anchor[1, 0]                                # Scalar+[E <- V]
    x_to_face = cubical.anchor[2, 0] * anchor_x.adjugate()                    # Scalar+[F <- E]
    return ChainMap({
        (1, 0): anchor_y,
        (0, 1): anchor_y.adjugate(),
        (2, 1): -x_to_face,
        (1, 2): -x_to_face.adjugate(),
    }, n_grades=3)


# --- math -----------------------------------------------------------------------------
def dirac_operator(cubical: Cubical, spacing: float) -> ChainMap:
    """This skew-adjoint kinetic operator `(d - d^*) / spacing` acts across all grades of `cubical`."""
    covariant = cubical.coboundary * Electron
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    return (covariant - codifferential) / spacing


def electron_rate(cubical: Cubical, masses: MultiChain, spacing: float) -> ChainMap:
    """This first-order time-evolution `ChainMap` couples `dirac_operator` and the cell-centred
    mass `masses` across all grades of an `Electron+` `MultiChain`."""
    dirac = dirac_operator(cubical, spacing)
    parity = ChainMap.parity(cubical.n_elements)
    mass_op = ChainMap.diagonal(tuple(masses[k] * (mv.t * Electron * mv.s) for k in range(len(masses))))
    return dirac - parity * mass_op


def hamiltonian(cubical: Cubical, masses: MultiChain, spacing: float) -> ChainMap:
    """This symmetric energy `ChainMap` on an `Electron+` `MultiChain` multiplies `electron_rate`
    from the left by `sa`."""
    dirac = dirac_operator(cubical, spacing)
    parity = ChainMap.parity(cubical.n_elements)
    mass_op = ChainMap.diagonal(tuple(masses[k] * (mv.tsa * Electron * mv.s) for k in range(len(masses))))
    return mv.sa * dirac - parity * mass_op


def least_energies(energy: ChainMap, cubical: Cubical, n_levels: int) -> Scalar:
    """The smallest `n_levels` nonnegative energies (`[n_levels] Scalar+`) are extracted from
    symmetric `energy` on `cubical`."""
    template = MultiChain.zeros(ctx, cubical.n_elements, Electron)
    return numerical.chain_least_energies(energy, template, n_levels)


def wall_chirality_map(cubical: Cubical, wall_flip: ChainMap) -> ChainMap:
    """This symmetric involution `ChainMap` combines cell parity, `wall_flip`, and `t * Electron * s`,
    binding its `+1` eigenspace to the lower wall and its `-1` eigenspace to the upper wall."""
    parity = ChainMap.parity(cubical.n_elements)
    return (parity * wall_flip) * (mv.t * Electron * mv.s)


def wall_halves(wall_chirality: ChainMap, electron: MultiChain) -> tuple[MultiChain, MultiChain]:
    """The returned pair holds the orthogonal chiral halves (`MultiChain`, `MultiChain`) of
    `electron` under `wall_chirality`, with the `+1` half bound to the lower wall and the `-1`
    half bound to the upper wall."""
    turned = wall_chirality(electron)
    return (electron + turned) / 2, (electron - turned) / 2


def half_strengths(cubical: Cubical, wall_chirality: ChainMap, electron: MultiChain) -> Scalar:
    """These vertex-lifted strengths (`[2, ...] Scalar+[V]`) measure the lower-wall and upper-wall
    chiral halves of `electron` under the positive-definite `electron_metric`."""
    kept, flipped = wall_halves(wall_chirality, electron)
    lift = cubical.anchor.adjugate()
    kept_density = kept.map(lambda chain: (electron_metric(chain) & chain).select[0])
    flipped_density = flipped.map(lambda chain: (electron_metric(chain) & chain).select[0])
    kept_strength = lift(kept_density)[0].square_root()                       # [...] Scalar+[V]
    flipped_strength = lift(flipped_density)[0].square_root()                 # [...] Scalar+[V]
    return stack((kept_strength, flipped_strength))


def electron_states(
    cubical: Cubical,
    rate: ChainMap,
    electron: MultiChain,
    step: float,
    n_steps: int,
    stride: int,
) -> Iterator[MultiChain]:
    """Yields `electron` (`[...] MultiChain(Electron+)`) every `stride` leapfrog steps, alternating
    the two bipartite halves split by `parity * (t * Electron * t.inverse())`."""
    parity = ChainMap.parity(cubical.n_elements)
    split = parity * (mv.t * Electron * mv.t.inverse())
    # The time-evolution rate maps each bipartite half strictly into the other.
    rate_moving = 0.5 * (rate - split * rate)
    rate_resting = 0.5 * (rate + split * rate)
    yield electron
    for index in range(1, n_steps + 1):
        electron = electron + step * rate_moving(electron)
        electron = electron + step * rate_resting(electron)
        if index % stride == 0:
            yield electron
