"""This module models an electron cochain in a ring around a magnetic flux tube on a periodic cubical topology.

The electron is modelled as a graded `MultiChain` of intrinsic two-component elements in the internal phase algebra
`s+ a+` across vertices, edges, and faces of a two-dimensional `Cubical` torus. Electric charge turns states in the
plane `sa`, so a magnetic potential places a rotor in `sa` on each edge, and the holonomy around a face is the
ordered product of its four edge rotors. For a tube through one face, the horizontal edges crossing a vertical cut
from that face to the torus boundary turn by the flux, and around every other face except the boundary return face
the turns cancel.

The gauged coboundary couples neighbouring cell grades across edge rotors, and subtracting its metric adjugate builds
a skew-adjoint evolution operator that conserves a symplectic quadratic norm under two-component real leapfrog
integration with a confining ring mass.
"""

from __future__ import annotations

from collections.abc import Iterator

import jax
import numpy as np

from numga import Algebra, NumpyContext, stack, where
from numga.backend.jax import JaxContext
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Spatial geometry on the two-dimensional torus.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-

# Internal electric-phase algebra: charge turns electron states in the `sa` plane.
ga = Algebra("s+a+")
ctx = JaxContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.antivector()                                             # Antivector-
PhaseRotor = ga.gatype.rotor()                                                # Rotor+

# Positive-definite metric pairing on intrinsic electron states: `electron_metric(e) & e == ||e||^2`.
electron_metric = Electron.dual_inverse()                                     # [] Readout+ <- Electron-
electron_metric_inv = electron_metric.inverse()                               # [] Electron- <- Readout+
real_electron = mv.s.dual()                                                   # [] Electron-


# --- plumbing -------------------------------------------------------------------------
def periodic_displacements(displacements: SpacePoint, box_span: float) -> SpacePoint:
    """Periodic displacements wrap torus coordinate differences onto `[-box_span / 2, box_span / 2)` along each axis."""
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
    """The cell centres are the unwrapped midpoint positions of vertices, edges, and faces on a periodic cubical torus."""
    centres = [positions]
    for grade in range(1, cubical.n_dim + 1):
        anchors = positions.batch()[cubical.anchors[grade]].field()           # SpacePoint-[N[grade]]
        # Unwrap corner offsets from each cell's anchor before averaging so seam-crossing cells stay whole.
        corner_offsets = periodic_displacements(cubical.incidence[grade, 0] * positions - anchors[None], box_span)
        centres.append(anchors + corner_offsets.mean(axis=0))
    return tuple(centres)


def edge_axes(cubical: Cubical, positions: SpacePoint, spacing: float, box_span: float) -> tuple[Scalar, Scalar]:
    """The edge indicators mark edges aligned with the x and y axes."""
    edge_steps = periodic_displacements(cubical.d[0] * positions, box_span)   # SpacePoint-[E]
    is_x = ((smv.x & edge_steps).abs() > 0.5 * spacing).astype(float)         # [E]
    is_y = ((smv.y & edge_steps).abs() > 0.5 * spacing).astype(float)         # [E]
    return mv.scalar(is_x[:, None]).field(), mv.scalar(is_y[:, None]).field()


def cut_edges(cubical: Cubical, positions: SpacePoint, spacing: float, box_span: float) -> np.ndarray:
    """The cut mask marks horizontal edges crossing the vertical cut from the central face to the torus boundary."""
    edge_steps = periodic_displacements(cubical.d[0] * positions, box_span)   # SpacePoint-[E]
    is_x = (smv.x & edge_steps).abs() > 0.5 * spacing                         # [E]
    tail_positions = cubical.incidence[1, 0][0] * positions                   # SpacePoint-[E]
    tail_x = smv.x & tail_positions                                           # [] Scalar+[E]
    tail_y = smv.y & tail_positions                                           # [] Scalar+[E]
    return is_x & (tail_x.abs() < 0.5 * spacing) & (tail_y <= 0.5 * spacing)


# --- math -----------------------------------------------------------------------------
def tube_links(crossing: np.ndarray, fluxes: np.ndarray) -> PhaseRotor:
    """The edge gauge rotors turn by the magnetic fluxes across the cut edges."""
    angles = fluxes[:, None] * crossing[None, :]                              # [n_fluxes, E]
    return (mv.sa * (-0.5 * angles)).exp().cast(PhaseRotor)


def face_holonomy(cubical: Cubical, links: PhaseRotor) -> PhaseRotor:
    """The face holonomy is the ordered product of the four edge rotors around each face."""
    face_edges = cubical.boundary_indices[1]                                  # [F, 4]
    face_signs = cubical.orientation[1]                                       # [F, 4]
    face_links = where(face_signs > 0, links[..., face_edges], links[..., face_edges].reverse())   # [..., F, 4] PhaseRotor+
    return face_links[..., 0] * face_links[..., 1] * face_links[..., 2] * face_links[..., 3]


def dirac_operator(cubical: Cubical, link_rotors: PhaseRotor, spacing: float) -> tuple[ChainMap, ChainMap]:
    """The gauged evolution operator and metric map form a skew-adjoint discrete operator on the cubical torus."""
    transport = link_rotors.reverse() >> Electron                             # [E] Electron- <- Electron-
    covariant = ChainMap.coboundary(cubical, transport)                       # ChainMap(Electron- <- Electron-)
    metric = ChainMap.diagonal(tuple(mv.scalar(np.ones((count, 1))).field() * electron_metric for count in cubical.n_elements))
    metric_inv = ChainMap.diagonal(
        tuple(mv.scalar(np.ones((count, 1))).field() * electron_metric_inv for count in cubical.n_elements)
    )
    dirac = (covariant - metric_inv * (metric * covariant).adjugate()) / spacing
    return dirac, metric


def electron_states(
    cubical: Cubical,
    masses: MultiChain,
    links: PhaseRotor,
    initial_rest: MultiChain,
    initial_move: MultiChain,
    spacing: float,
    step: float,
    n_steps: int,
    stride: int,
) -> Iterator[tuple[MultiChain, MultiChain]]:
    """Yields the paired electron cochains batched over all fluxes every `stride` leapfrog steps."""

    @jax.jit
    def advance(carry: tuple[MultiChain, MultiChain], link_rotors: PhaseRotor) -> tuple[MultiChain, MultiChain]:
        dirac, _ = dirac_operator(cubical, link_rotors, spacing)
        forward_op = dirac + masses
        backward_op = -(dirac - masses)

        def body(state: tuple[MultiChain, MultiChain], _) -> tuple[tuple[MultiChain, MultiChain], None]:
            rest_cur, move_cur = state
            half_move = move_cur + (0.5 * step) * forward_op(rest_cur)
            next_rest = rest_cur - step * backward_op(half_move)
            next_move = half_move + (0.5 * step) * forward_op(next_rest)
            return (next_rest, next_move), None

        return jax.lax.scan(body, carry, None, length=stride)[0]

    step_fluxes = jax.jit(jax.vmap(advance, in_axes=(0, 0)))
    n_fluxes = len(links)
    rest_batch = MultiChain(*(stack([initial_rest[k]] * n_fluxes) for k in range(len(initial_rest))))
    move_batch = MultiChain(*(stack([initial_move[k]] * n_fluxes) for k in range(len(initial_move))))
    state = (rest_batch, move_batch)
    n_frames = n_steps // stride + 1
    for frame in range(n_frames):
        yield state
        if frame < n_frames - 1:
            state = step_fluxes(state, links)


def symplectic_norm(
    cubical: Cubical,
    masses: MultiChain,
    link_rotors: PhaseRotor,
    rest: MultiChain,
    move: MultiChain,
    spacing: float,
    step: float,
) -> Scalar:
    """The symplectic norm is the quadratic invariant conserved by synchronized leapfrog stepping."""
    dirac, metric = dirac_operator(cubical, link_rotors, spacing)
    l_rest = (dirac + masses)(rest)
    return (rest & metric(rest)) + (move & metric(move)) - (0.25 * step * step) * (l_rest & metric(l_rest))


def grade_strengths(
    cubical: Cubical,
    is_x_edge: Scalar,
    is_y_edge: Scalar,
    rest: MultiChain,
    move: MultiChain,
) -> Scalar:
    """The grade strengths lift vertex, x-edge, y-edge, and face electron amplitudes onto the vertices."""
    lift_edges = cubical.incidence[1, 0].mean(axis=0).adjugate()              # Scalar+[V <- E]
    lift_faces = cubical.incidence[2, 0].mean(axis=0).adjugate()              # Scalar+[V <- F]
    vertex_density = rest[0].scalar_norm_squared() + move[0].scalar_norm_squared()   # [...] Scalar+[V]
    edge_density = rest[1].scalar_norm_squared() + move[1].scalar_norm_squared()     # [...] Scalar+[E]
    face_density = rest[2].scalar_norm_squared() + move[2].scalar_norm_squared()     # [...] Scalar+[F]
    x_strength = (lift_edges * (is_x_edge * edge_density)).square_root()      # [...] Scalar+[V]
    y_strength = (lift_edges * (is_y_edge * edge_density)).square_root()      # [...] Scalar+[V]
    vertex_strength = vertex_density.square_root()                            # [...] Scalar+[V]
    face_strength = (lift_faces * face_density).square_root()                 # [...] Scalar+[V]
    return stack((x_strength, y_strength, vertex_strength, face_strength))
