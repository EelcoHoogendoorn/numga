"""This module models an electron on a periodic cubical torus whose mass changes sign across two walls.

On a one- or two-dimensional periodic cubical torus, the electron is modelled as an even element of
`Algebra("s+a+")` over vertices, edges, and faces, with the scalar part carrying the resting
component and the `sa` part carrying the moving component. Each cell grade reads the wall mass at
its own unwrapped cell centre, so vertices and horizontal edges lie on rows while vertical edges
and faces lie half a step between rows.

Subtracting the adjugate of the coboundary builds the skew-adjoint spatial derivative `dirac`.
Coupling `dirac` through `s * Fermion * a` and the diagonal cell mass through `sa * Fermion` gives
the first-order time-evolution rate, while reflecting the moving component via
`(-s * Fermion * s)(rate)` yields the symmetric energy operator whose eigenvalues appear in
opposite-sign pairs. On the planar torus, the involution `wall_flip` swaps each vertex with its
vertical edge and negates the swap between each horizontal edge and its face; combining `wall_flip`
with `s * fermion * s` splits the electron into the chiral half bound to the lower wall and the
opposite half bound to the upper wall.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.particles.domain_wall import numerical
from numga import Algebra, NumpyContext, stack, where
from numga.chains import ChainMap, MultiChain
from numga.sparse.numeric import Sparse
from numga.topology import Cubical

# Spatial geometry on the periodic torus.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpaceScalar = space.gatype.scalar()                                           # Scalar+
SpacePoint = space.gatype.antivector()                                        # Antivector-

# Internal mass-and-phase algebra: scalar carries the resting component and `sa` the moving component.
ga = Algebra("s+a+")
ctx = NumpyContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Fermion = (mv.scalar() + mv.sa).gatype                                        # Even+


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
    coboundary = cubical.coboundary
    return (coboundary - coboundary.adjugate()) / spacing


def fermion_rate(cubical: Cubical, masses: MultiChain, spacing: float) -> ChainMap:
    """This first-order time-evolution `ChainMap` couples the resting and moving components of a
    `Fermion+` `MultiChain` through `dirac_operator` and the cell-centred mass `masses`."""
    dirac = dirac_operator(cubical, spacing)
    return dirac * (mv.s * Fermion * mv.a) + masses * (mv.sa * Fermion)


def hamiltonian(cubical: Cubical, masses: MultiChain, spacing: float) -> ChainMap:
    """This symmetric energy `ChainMap` on a `Fermion+` `MultiChain` reflects the moving component
    of `fermion_rate` via `-s * Fermion * s`."""
    return (-mv.s * Fermion * mv.s)(fermion_rate(cubical, masses, spacing))


def least_energies(energy: ChainMap, cubical: Cubical, n_levels: int) -> Scalar:
    """The smallest `n_levels` nonnegative energies (`[n_levels] Scalar+`) are extracted from
    symmetric `energy` on `cubical`."""
    template = MultiChain.zeros(ctx, cubical.n_elements, Fermion)
    return numerical.chain_least_energies(energy, template, n_levels)


def wall_halves(wall_flip: ChainMap, fermion: MultiChain) -> tuple[MultiChain, MultiChain]:
    """The returned pair holds the orthogonal chiral halves (`MultiChain`, `MultiChain`) of
    `fermion` under the wall reflection `wall_flip(s * fermion * s)`, with the `+1` half bound to
    the lower wall and the `-1` half bound to the upper wall."""
    turned = wall_flip(mv.s * fermion * mv.s)
    return (fermion + turned) / 2, (fermion - turned) / 2


def half_strengths(cubical: Cubical, wall_flip: ChainMap, fermion: MultiChain) -> Scalar:
    """These vertex-lifted strengths (`[2, ...] Scalar+[V]`) measure the lower-wall and upper-wall
    chiral halves of `fermion`."""
    kept, flipped = wall_halves(wall_flip, fermion)
    lift = cubical.anchor.adjugate()
    kept_strength = lift(kept.scalar_norm_squared())[0].square_root()         # [...] Scalar+[V]
    flipped_strength = lift(flipped.scalar_norm_squared())[0].square_root()   # [...] Scalar+[V]
    return stack((kept_strength, flipped_strength))


def fermion_states(
    rate: ChainMap,
    fermion: MultiChain,
    step: float,
    n_steps: int,
    stride: int,
) -> Iterator[MultiChain]:
    """Yields `fermion` (`[...] MultiChain(Fermion+)`) every `stride` leapfrog steps, alternating
    the moving (`sa`) and resting (`1`) components."""
    yield fermion
    for index in range(1, n_steps + 1):
        # The moving (`sa`) component sits half a time step after the resting (`1`) component.
        fermion = fermion + step * rate(fermion).select[2]
        fermion = fermion + step * rate(fermion).select[0]
        if index % stride == 0:
            yield fermion
