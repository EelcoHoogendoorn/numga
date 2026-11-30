"""This module models a planar relativistic electron in a ring around a magnetic flux tube on a periodic cubical torus.

The electron is modelled as a single graded `MultiChain` of even elements in the internal algebra
`t- s+ a+` across the vertices, edges, and faces of a two-dimensional `Cubical` torus. Electric
charge turns states in the internal plane `sa` from the left, so a magnetic potential places a rotor
in `sa` on each edge, and the holonomy around a face is the ordered product of its four edge rotors.
For a tube through one face, the horizontal edges crossing a vertical cut from that face to the
torus boundary turn by the flux, and around every other face except the boundary return face the
turns cancel.

The gauged coboundary couples neighbouring cell grades across edge rotors, and subtracting its
metric adjugate builds the skew-adjoint kinetic operator `dirac`. A confining ring mass enters from
the right through `-parity * (masses * (t * Electron * s))`, and bipartite leapfrog splits the
resulting evolution rate across the two halves separated by `parity * (t * Electron * t.inverse())`,
conserving an exact quadratic symplectic invariant.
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

# Internal time-and-mass algebra `t-s+a+`: charge turns in `sa`, mass acts through `t` and `s`.
ga = Algebra("t-s+a+")
ctx = JaxContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+
PhaseRotor = (mv.scalar() + mv.sa).gatype                                     # Rotor+

# Positive-definite metric pairing on even internal states: `(electron_metric(e) & e).select[0] == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-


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
    tail_x = smv.x & tail_positions                                           # Scalar+[E]
    tail_y = smv.y & tail_positions                                           # Scalar+[E]
    return is_x & (tail_x.abs() < 0.5 * spacing) & (tail_y <= 0.5 * spacing)


# --- math -----------------------------------------------------------------------------
def tube_links(crossing: np.ndarray, fluxes: np.ndarray) -> PhaseRotor:
    """The edge gauge rotors turn by the magnetic fluxes across the cut edges."""
    angles = fluxes[:, None] * crossing[None, :]                              # [n_fluxes, E]
    return (mv.sa * angles).exp().cast(PhaseRotor)


def face_holonomy(cubical: Cubical, links: PhaseRotor) -> PhaseRotor:
    """The face holonomy is the ordered product of the four edge rotors around each face."""
    face_edges = cubical.boundary_indices[1]                                  # [F, 4]
    face_signs = cubical.orientation[1]                                       # [F, 4]
    face_links = where(face_signs > 0, links[..., face_edges], links[..., face_edges].reverse())   # [..., F, 4] PhaseRotor+
    return face_links[..., 0] * face_links[..., 1] * face_links[..., 2] * face_links[..., 3]


def dirac_operator(cubical: Cubical, link_rotors: PhaseRotor, spacing: float) -> ChainMap:
    """The gauged kinetic operator `(d_A - d_A*) / spacing` is skew-adjoint on the cubical torus."""
    covariant = ChainMap.coboundary(cubical, link_rotors * Electron)
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    return (covariant - codifferential) / spacing


def leapfrog_rates(
    cubical: Cubical,
    masses: MultiChain,
    link_rotors: PhaseRotor,
    spacing: float,
) -> tuple[ChainMap, ChainMap]:
    """The bipartite leapfrog rates split the skew-adjoint evolution operator into two nilpotent halves."""
    dirac = dirac_operator(cubical, link_rotors, spacing)
    parity = ChainMap.parity(cubical.n_elements)
    mass_op = ChainMap.diagonal(tuple(masses[k] * (mv.t * Electron * mv.s) for k in range(3)))
    rate = dirac - parity * mass_op
    split = parity * (mv.t * Electron * mv.t.inverse())
    # The evolution rate maps each bipartite half strictly into the other.
    rate_moving = 0.5 * (rate - split * rate)
    rate_resting = 0.5 * (rate + split * rate)
    return rate_moving, rate_resting


def electron_states(
    cubical: Cubical,
    masses: MultiChain,
    links: PhaseRotor,
    initial_electron: MultiChain,
    spacing: float,
    step: float,
    n_steps: int,
    stride: int,
) -> Iterator[MultiChain]:
    """Yields the electron cochain batched over all fluxes every `stride` bipartite leapfrog steps."""

    @jax.jit
    def advance(carry: MultiChain, link_rotors: PhaseRotor) -> MultiChain:
        rate_moving, rate_resting = leapfrog_rates(cubical, masses, link_rotors, spacing)

        def body(electron: MultiChain, _) -> tuple[MultiChain, None]:
            electron = electron + step * rate_moving(electron)
            electron = electron + step * rate_resting(electron)
            return electron, None

        return jax.lax.scan(body, carry, None, length=stride)[0]

    step_fluxes = jax.jit(jax.vmap(advance, in_axes=(0, 0)))
    n_fluxes = len(links)
    state = initial_electron.map(lambda c: stack([c.retyped(Electron).field()] * n_fluxes))
    n_frames = n_steps // stride + 1
    for frame in range(n_frames):
        yield state
        if frame < n_frames - 1:
            state = step_fluxes(state, links)


def symplectic_norm(
    cubical: Cubical,
    masses: MultiChain,
    link_rotors: PhaseRotor,
    electron: MultiChain,
    spacing: float,
    step: float,
) -> Scalar:
    """The symplectic norm is the quadratic invariant conserved by bipartite leapfrog stepping."""
    rate_moving, _ = leapfrog_rates(cubical, masses, link_rotors, spacing)
    return (electron_metric(electron) & (electron + step * rate_moving(electron))).select[0]


def grade_strengths(
    cubical: Cubical,
    is_x_edge: Scalar,
    is_y_edge: Scalar,
    electron: MultiChain,
) -> Scalar:
    """The grade strengths lift vertex, x-edge, y-edge, and face electron strengths onto the vertices."""
    lift_edges = cubical.incidence[1, 0].mean(axis=0).adjugate()              # Scalar+[V <- E]
    lift_faces = cubical.incidence[2, 0].mean(axis=0).adjugate()              # Scalar+[V <- F]
    densities = electron.map(lambda chain: (electron_metric(chain) & chain).select[0])
    x_strength = (lift_edges * (is_x_edge * densities[1])).square_root()      # [...] Scalar+[V]
    y_strength = (lift_edges * (is_y_edge * densities[1])).square_root()      # [...] Scalar+[V]
    vertex_strength = densities[0].square_root()                              # [...] Scalar+[V]
    face_strength = (lift_faces * densities[2]).square_root()                 # [...] Scalar+[V]
    return stack((x_strength, y_strength, vertex_strength, face_strength))
