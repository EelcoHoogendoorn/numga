"""Nonlinear gravitational waves of a closed universe evolve on the 600-cell three-sphere in the coframe formulation of
general relativity, advanced by a local symplectic implicit midpoint stepper.

A curved spacetime slice is described at each vertex by a symmetric spatial coframe mapping tangent steps of the round
three-sphere into a local orthonormal frame, paired with a dynamical clock-rate lapse and spatial coordinate shift.
Comparing neighbouring coframes across each tetrahedron together with the constant Maurer–Cartan curl of the smooth
Clifford frame on the round three-sphere yields a first-order field that fixes the Levi-Civita connection algebraically
in one line. The gravitational potential energy becomes a two-term quadratic action over that connection, while
balancing the three-sphere's positive spatial curvature against a cosmological constant and uniform dust density places
the round 600-cell at an exact static equilibrium.

All geometry and dynamics live in one five-dimensional Lorentzian algebra `x+ y+ z+ w+ t-`, where the 600-cell sits on
the unit three-sphere in `x+ y+ z+ w+` and local spacetime tangent steps live in `x+ y+ z+ t-`. Pulling the flat
Minkowski duality map back through the vertex coframe produces the Lorentzian metric and its determinant spacetime
volume directly, pairing one harmonic spacetime momentum `(lapse * lapse_momentum) * t + shift_momentum` through the
inverse metric gives opposite kinetic signs for clock rates and coordinate drift directly from `t * t == -1`, and
Cartan's magic formula `L_shift e = (d e & shift) + d(e & shift)` carries the curved three-sphere background into shift
advection automatically. A conservative tetrahedral De Donder restoration removes short-wavelength mismatch between
tetrahedron divergences and vertex momenta so the canonical harmonic flow stays strictly free of spurious instabilities.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import NamedTuple

import jax
import numpy as np

from numga import Algebra, stack, where
from numga.backend.jax import JaxContext, derivative
from numga.topology import Simplicial

jax.config.update("jax_enable_x64", True)

# Ambient four-space of the unit three-sphere joined with Lorentzian time.
ga = Algebra("x+y+z+w+t-")
ctx = JaxContext(ga)
mv = ctx.multivector

Scalar = ga.gatype.scalar()                                                     # Scalar+
Plane = ga.gatype.vector()                                                      # Vector+
SpherePlane = Plane.derive.within(Algebra("x+y+z+w+"))                          # Vector+
SpherePoint = SpherePlane.derive.dual                                           # Antivector-
SpacetimePlane = Plane.derive.within(Algebra("x+y+z+t-"))                       # Vector+
SpacetimeStep = SpacetimePlane.derive.dual                                      # Antivector-
SpacePlane = Plane.derive.within(Algebra("x+y+z+"))                             # Vector+
SpaceStep = SpacePlane.derive.dual                                              # Antivector-
SphereRate = ga.gatype.bivector().derive.within(Algebra("x+y+z+w+"))            # Bivector+
SpacetimeBivector = ga.gatype.bivector().derive.within(Algebra("x+y+z+t-"))     # Bivector+
Motor = ga.gatype.rotor().derive.within(Algebra("x+y+z+w+"))                    # Rotor+
SpaceRotor = ga.gatype.rotor().derive.within(Algebra("x+y+z+"))                 # Rotor+

Translating = ga.gatype((SpaceStep, SpacePlane))
Coframe = ga.gatype((SpacetimeStep, SpacetimeStep))
Metric = ga.gatype((SpacetimePlane, SpacetimeStep))
InverseMetric = ga.gatype((SpacetimeStep, SpacetimePlane))
SpacetimeEndomorphism = ga.gatype((SpacetimePlane, SpacetimePlane))
CoframeDerivative = ga.gatype((SpacetimeBivector, SpacetimePlane))

# Equatorial plane `w`, its pole `origin` on the unit three-sphere, and the three-sphere pseudoscalar.
equator = mv.w                                                                  # [] SpherePlane+
origin = equator.dual()                                                         # [] SpherePoint-
pseudoscalar = mv.xyzw                                                          # [] Pseudoscalar+
t = mv.t                                                                        # [] SpacetimePlane+
time_step = -t.dual()                                                           # [] SpacetimeStep-
space_planes = stack((mv.x, mv.y, mv.z))                                        # [3] SpacePlane+
space_steps = space_planes.dual()                                               # [3] SpaceStep-
unit_scalar = mv.scalar([1.0])                                                  # [] Scalar+

# Flat Minkowski duality map (`+1` on space, `-1` on `t`) and spatial-slice projection identity.
flat_space_metric = ((space_planes & SpacetimeStep) * space_planes).sum(axis=0)   # [] SpacePlane+ <- SpacetimeStep-
flat_metric = flat_space_metric - (t & SpacetimeStep) * t                       # [] SpacetimePlane+ <- SpacetimeStep-
flat_inverse = flat_metric.inverse()                                            # [] SpacetimeStep- <- SpacetimePlane+
space_identity = (space_planes.cast(SpacetimePlane) * (SpacetimePlane & space_steps)).sum(axis=0)   # [] SpacetimePlane+ <- SpacetimePlane+
# DeWitt supermetric trace coefficient `1 / (dimension - 1)` in three spatial dimensions.
dewitt_trace_coeff = 0.5

# Left-isoclinic frame rolling maps on the unit three-sphere and their Maurer–Cartan background curl.
translating = origin.commutator(equator ^ SpacePlane).cast(Translating)         # [] SpaceStep- <- SpacePlane+
polar = translating.inverse()                                                   # [] SpacePlane+ <- SpaceStep-
moving = equator ^ polar(SpaceStep)                                             # [] Bivector+ <- SpaceStep-
turning = moving * pseudoscalar                                                 # [] Bivector+ <- SpaceStep-
space_projection = (space_planes * (SpacetimePlane & space_steps)).sum(axis=0)  # [] SpacePlane+ <- SpacetimePlane+
# Exterior derivative of the round unit three-sphere's left-isoclinic background coframe (`[e_a, e_b] = 2 eps_abc e_c`).
background_curl = -2 * turning(translating(space_projection))                   # [] SpacetimeBivector+ <- SpacetimePlane+

# Exact Ricci curvature of the unit three-sphere stabilizing the harmonic shift equation against conformal drift.
unit_sphere_ricci = 2.0
# Einstein's static dust universe (`Lambda = 1, dust = 2, wall = 0`) and stable domain-wall closed universe
# (`Lambda = -3, dust = 0, wall = 6`), both exact static equilibria of the unit three-sphere (`R = +6`).
static_cosmological = 1.0
static_dust = 2.0
stable_cosmological = -3.0
stable_wall = 6.0


class CoframeState(NamedTuple):
    """Canonical Lorentzian coframe gravity state on the vertices of a simplicial three-sphere."""

    coframe_steps: SpaceStep                                                    # [3] SpaceStep-[V]
    coframe_momentum: SpacePlane                                                # [3] SpacePlane+[V]
    lapse: Scalar                                                               # Scalar+[V]
    lapse_momentum: Scalar                                                      # Scalar+[V]
    shift: SpaceStep                                                            # SpaceStep-[V]
    shift_momentum: SpacePlane                                                  # SpacePlane+[V]


class SphereGeometry(NamedTuple):
    """Simplicial topology, vertex positions, pulled-back tetrahedral simplex gradients, and cell volumes."""

    topology: Simplicial
    vertices: SpherePoint                                                       # SpherePoint-[V]
    gradients: SpherePlane                                                      # [4] SpherePlane+[T]
    frame_gradients: SpacePlane                                                 # [4, T] SpacePlane+
    tet_volumes: Scalar                                                         # [T] Scalar+
    vertex_volumes: Scalar                                                      # [V] Scalar+


# --- math -----------------------------------------------------------------------------
def frame(places: SpherePoint) -> Motor:
    """Smooth left-isoclinic Clifford frame motors `Motor+` carry the origin to unit three-sphere `places`."""
    return ((1 + pseudoscalar) * ((places / places.antinorm()) / origin) + (1 - pseudoscalar)) / 2


def right_frame(places: SpherePoint) -> Motor:
    """Smooth right-isoclinic Clifford frame motors `Motor+` carry the origin to unit three-sphere `places`."""
    return ((1 - pseudoscalar) * ((places / places.antinorm()) / origin) + (1 + pseudoscalar)) / 2


def sphere_geometry(topology: Simplicial, vertices: SpherePoint) -> SphereGeometry:
    """Simplex gradients with unread `time_step`, pulled into each tetrahedron's Clifford frame, together with
    tetrahedral and lumped dual vertex volumes."""
    corners_op = topology.incidence[3, 0]                                       # [4] Scalar+[T <- V]
    corners = corners_op * vertices                                             # [4] SpherePoint-[T]
    facing = topology.off[3, 0] * vertices                                      # [3, 4] SpherePoint-[T]
    # Joining each opposite triangle facet with the unread time direction gives its four-space plane.
    facets = facing[0] & facing[1] & facing[2] & time_step                      # [4] Plane-[T]
    gradients = (facets / (facets & corners)).cast(SpherePlane)                 # [4] SpherePlane+[T]
    tet_midpoints = corners.mean(axis=0)                                        # SpherePoint-[T]
    tet_places = tet_midpoints / tet_midpoints.antinorm()                       # SpherePoint-[T]
    tet_frames = frame(tet_places)                                              # Motor+[T]
    frame_gradients = (tet_frames.inverse() >> gradients).cast(SpacePlane).batch()   # [4, T] SpacePlane+
    spans = corners[1:] - corners[0]                                            # [3] SpherePoint-[T]
    tet_volumes = (spans[0] & spans[1] & spans[2] & tet_places & time_step).norm().batch() / 6   # [T] Scalar+
    vertex_volumes = (corners_op.adjugate() * (tet_volumes.field() / 4)).sum(axis=0).batch()     # [V] Scalar+
    return SphereGeometry(topology, vertices, gradients, frame_gradients, tet_volumes, vertex_volumes)


def coframe_map(coframe_steps: SpaceStep, lapse: Scalar) -> Coframe:
    """Symmetric Lorentzian slice coframe `SpacetimeStep- <- SpacetimeStep-` combining spatial `coframe_steps`
    (leading axis `3`) with clock rate `lapse` along `time_step`."""
    planes = space_planes[(slice(None),) + (None,) * lapse.ndim]                # [3, ...] SpacePlane+
    raw_space = (coframe_steps.cast(SpacetimeStep) * (planes & SpacetimeStep)).sum(axis=0)
    # Symmetrizing the spatial block relative to `flat_metric` fixes redundant local spatial frame rotations.
    sym_space = 0.5 * (raw_space + flat_inverse(raw_space.adjugate()(flat_space_metric)))
    return sym_space + (lapse * time_step) * (t & SpacetimeStep)


def spacetime_metric(coframe: Coframe, lapse: Scalar) -> tuple[Scalar, Scalar, Metric, InverseMetric]:
    """Spatial volume `Scalar+`, spacetime volume `lapse * volume`, Lorentzian metric `SpacetimePlane+ <- SpacetimeStep-`,
    and its inverse pulled back from Minkowski `flat_metric`."""
    spacetime_volume = coframe.det().clip(1e-6, 1e6)                            # [...] Scalar+
    volume = (spacetime_volume / lapse).clip(1e-6, 1e6)                         # [...] Scalar+
    metric = coframe.adjugate()(flat_metric(coframe))                           # [...] SpacetimePlane+ <- SpacetimeStep-
    return volume, spacetime_volume, metric, metric.inverse()


def shifted_momentum(
    coframe_adj: SpacetimeEndomorphism,
    coframe_momentum: SpacePlane,
    lapse: Scalar,
    lapse_momentum: Scalar,
) -> SpacetimeEndomorphism:
    """Symmetric canonical spatial momentum endomorphism `SpacetimePlane+ <- SpacetimePlane+` shifted by the
    harmonic clock-rate trace `lapse * lapse_momentum`."""
    steps = space_steps[(slice(None),) + (None,) * lapse.ndim]                  # [3, ...] SpaceStep-
    momentum_map = (coframe_momentum.cast(SpacetimePlane) * (SpacetimePlane & steps)).sum(axis=0)
    frame_momentum = momentum_map(coframe_adj)                                  # [...] SpacetimePlane+ <- SpacetimePlane+
    sym_momentum = 0.5 * (frame_momentum + flat_metric(frame_momentum.adjugate()(flat_inverse)))
    return sym_momentum + (lapse * lapse_momentum) * space_identity


def curvature_density(
    coframe: Coframe,
    metric: Metric,
    inverse_metric: InverseMetric,
    spacetime_volume: Scalar,
    d_coframe: CoframeDerivative,
) -> Scalar:
    """Two-term quadratic Levi-Civita connection curvature energy density `-0.5 * spacetime_volume * R`."""
    field = d_coframe(coframe.inverse().adjugate())                             # [...] SpacetimeBivector+ <- SpacetimePlane+
    lowered_field = field(metric(SpacetimeStep))                                # [...] SpacetimeBivector+ <- SpacetimeStep-
    connection = 0.5 * (lowered_field + (SpacetimePlane ^ (lowered_field & SpacetimeStep)).trace(1, 2))
    connection_step = inverse_metric(connection & SpacetimeStep)                # [...] SpacetimeStep- <- SpacetimeStep-, SpacetimeStep-
    connection_trace = connection_step.trace(0, 1)                              # [...] Scalar+ <- SpacetimeStep-
    raised_connection = connection_step(SpacetimeStep, inverse_metric(SpacetimePlane))
    return -0.5 * spacetime_volume * (
        (connection_trace(inverse_metric) * connection_trace).trace()
        + connection_step(SpacetimeStep, raised_connection).trace(0, 2).trace(1, 2)
    )


def ricci_scalar(geometry: SphereGeometry, coframe_steps: SpaceStep, lapse: Scalar) -> Scalar:
    """Tetrahedral four-dimensional curvature scalar `R` (`[T] Scalar+`) from the coframe exterior derivative and
    the unit three-sphere's Maurer–Cartan background curl."""
    corners = geometry.topology.incidence[3, 0]                                 # [4] Scalar+[T <- V]
    lapse_clipped = lapse.clip(1e-6, 1e6)                                       # Scalar+[V]
    corner_steps = (corners[None, :] * coframe_steps[:, None]).batch()          # [3, 4, T] SpaceStep-
    corner_lapse = (corners * lapse_clipped).batch()                            # [4, T] Scalar+
    corner_coframes = coframe_map(corner_steps, corner_lapse)                   # [4, T] SpacetimeStep- <- SpacetimeStep-
    tet_coframe = corner_coframes.mean(axis=0)                                  # [T] SpacetimeStep- <- SpacetimeStep-
    tet_lapse = corner_lapse.mean(axis=0)                                       # [T] Scalar+
    _, spacetime_volume, metric, inverse_metric = spacetime_metric(tet_coframe, tet_lapse)
    d_coframe = (geometry.frame_gradients ^ corner_coframes.adjugate()).sum(axis=0) + background_curl(tet_coframe.adjugate())
    return -2 * curvature_density(tet_coframe, metric, inverse_metric, spacetime_volume, d_coframe) / spacetime_volume


def hamiltonian(
    geometry: SphereGeometry,
    state: CoframeState,
    cosmological_constant: float,
    dust_density: float,
    wall_density: float,
    shift_stiffness: float,
) -> Scalar:
    """Integrated canonical harmonic coframe Hamiltonian `[] Scalar+` across vertices and tetrahedra of `geometry`,
    combining curvature, cosmological constant, uniform dust (`a^0`), and uniform domain-wall gas (`a^2 = vol^(2/3)`)."""
    corners = geometry.topology.incidence[3, 0]                                 # [4] Scalar+[T <- V]
    lapse_v = state.lapse.clip(1e-6, 1e6)                                       # Scalar+[V]
    lapse_vb = lapse_v.batch()                                                  # [V] Scalar+
    coframe_v = coframe_map(state.coframe_steps.batch(), lapse_vb)              # [V] SpacetimeStep- <- SpacetimeStep-
    coframe_v_adj = coframe_v.adjugate()                                        # [V] SpacetimePlane+ <- SpacetimePlane+
    vol_v, st_vol_v, metric_v, inv_metric_v = spacetime_metric(coframe_v, lapse_vb)
    inv_vol_v = vol_v.inverse()                                                 # [V] Scalar+

    # Vertex kinetic energies for the spatial coframe, clock-rate lapse, and coordinate shift.
    sh_mom_v = shifted_momentum(coframe_v_adj, state.coframe_momentum.batch(), lapse_vb, state.lapse_momentum.batch())
    kinetic_metric = 0.5 * (lapse_vb * inv_vol_v) * (
        sh_mom_v(sh_mom_v).trace() - dewitt_trace_coeff * sh_mom_v.trace().squared()
    )                                                                           # [V] Scalar+
    harmonic_momentum = (lapse_vb * state.lapse_momentum.batch()) * t + state.shift_momentum.batch()   # [V] SpacetimePlane+
    kinetic_harmonic = -(lapse_vb ** 3 * inv_vol_v) * (harmonic_momentum & inv_metric_v(harmonic_momentum))   # [V] Scalar+
    shift_vb = state.shift.batch()                                              # [V] SpaceStep-
    # Stabilizing harmonic shift gauge source counteracts the unit three-sphere's positive Ricci curvature.
    shift_potential = -0.5 * shift_stiffness * st_vol_v * (metric_v(shift_vb) & shift_vb)   # [V] Scalar+
    vertex_energy = (geometry.vertex_volumes * (kinetic_metric + kinetic_harmonic + shift_potential)).sum(axis=0)

    # Gather vertex states onto tetrahedral corners via the combinatorial incidence operator.
    corner_steps = (corners[None, :] * state.coframe_steps[:, None]).batch()    # [3, 4, T] SpaceStep-
    corner_lapse = (corners * lapse_v).batch()                                  # [4, T] Scalar+
    corner_coframes = coframe_map(corner_steps, corner_lapse)                   # [4, T] SpacetimeStep- <- SpacetimeStep-
    corner_coframes_adj = corner_coframes.adjugate()                            # [4, T] SpacetimePlane+ <- SpacetimePlane+
    tet_coframe = corner_coframes.mean(axis=0)                                  # [T] SpacetimeStep- <- SpacetimeStep-
    tet_coframe_adj = tet_coframe.adjugate()                                    # [T] SpacetimePlane+ <- SpacetimePlane+
    tet_coframe_inv_adj = tet_coframe.inverse().adjugate()                      # [T] SpacetimePlane+ <- SpacetimePlane+
    tet_lapse = corner_lapse.mean(axis=0)                                       # [T] Scalar+
    vol_t, st_vol_t, metric_t, inv_metric_t = spacetime_metric(tet_coframe, tet_lapse)
    inv_vol_t = vol_t.inverse()                                                 # [T] Scalar+

    # Spatial simplex exterior derivative plus exact Maurer–Cartan background curl of the three-sphere frame.
    d_coframe = (geometry.frame_gradients ^ corner_coframes_adj).sum(axis=0) + background_curl(tet_coframe_adj)
    curv = curvature_density(tet_coframe, metric_t, inv_metric_t, st_vol_t, d_coframe)   # [T] Scalar+

    # Cartan Lie advection of the coframe along shift and unimodular harmonic advection of lapse and shift.
    corner_cf_mom = (corners[None, :] * state.coframe_momentum[:, None]).batch()   # [3, 4, T] SpacePlane+
    corner_lap_mom = (corners * state.lapse_momentum).batch()                   # [4, T] Scalar+
    tet_sh_mom = shifted_momentum(
        corner_coframes_adj, corner_cf_mom, corner_lapse, corner_lap_mom,
    ).mean(axis=0)                                                              # [T] SpacetimePlane+ <- SpacetimePlane+
    tet_lap_mom = corner_lap_mom.mean(axis=0)                                   # [T] Scalar+
    corner_shift = (corners * state.shift).batch()                              # [4, T] SpaceStep-
    tet_shift = corner_shift.mean(axis=0)                                       # [T] SpaceStep-
    tet_shift_mom = (corners.mean(axis=0) * state.shift_momentum).batch()       # [T] SpacePlane+

    lie_coframe_adj = (d_coframe & tet_shift) + (geometry.frame_gradients * (corner_coframes_adj & corner_shift)).sum(axis=0)
    adv_coframe = tet_sh_mom(lie_coframe_adj(tet_coframe_inv_adj)).trace()      # [T] Scalar+

    lapse_flux_v = ((vol_v / lapse_vb) * shift_vb).field()                      # SpaceStep-[V]
    div_lapse_flux = (geometry.frame_gradients & (corners * lapse_flux_v).batch()).sum(axis=0)   # [T] Scalar+
    adv_lapse = -(tet_lapse ** 2 * tet_lap_mom * inv_vol_t) * div_lapse_flux    # [T] Scalar+

    # Metric density divergence gathered through vertex steps (unimodular frame has zero background divergence).
    flux_steps_v = (st_vol_v * inv_metric_v(space_planes[:, None])).cast(SpaceStep).field()   # [3] SpaceStep-[V]
    corner_flux_steps = (corners[:, None] * flux_steps_v[None, :]).batch()      # [4, 3, T] SpaceStep-
    grad_shares = geometry.frame_gradients[:, None] & space_steps[None, :, None]   # [4, 3, T] Scalar+
    div_flux = (corner_flux_steps * grad_shares).sum(axis=1).sum(axis=0)        # [T] SpaceStep-
    shift_adv_self = (corner_shift * (geometry.frame_gradients & tet_shift)).sum(axis=0)   # [T] SpaceStep-
    adv_shift = tet_shift_mom & (shift_adv_self - (tet_lapse * inv_vol_t) * div_flux)   # [T] Scalar+

    # Conservative tetrahedral De Donder restoration equals tetrahedron divergence energy minus its vertex projection.
    div_flux_v = (corners.adjugate() * (geometry.tet_volumes * div_flux / 4).field()).sum(axis=0).batch() / geometry.vertex_volumes
    nyquist = (
        (geometry.tet_volumes * (0.25 / st_vol_t) * (metric_t(div_flux) & div_flux)).sum(axis=0)
        - (geometry.vertex_volumes * (0.25 / st_vol_v) * (metric_v(div_flux_v) & div_flux_v)).sum(axis=0)
    )                                                                           # [] Scalar+

    wall_energy = wall_density * tet_lapse * ((2 / 3) * vol_t.log()).exp()      # [T] Scalar+
    tet_density = (
        curv + cosmological_constant * st_vol_t + dust_density * tet_lapse + wall_energy
        + adv_coframe + adv_lapse + adv_shift
    )
    return (vertex_energy + (geometry.tet_volumes * tet_density).sum(axis=0) + nyquist).cast(Scalar)


def lapse_balance(
    geometry: SphereGeometry,
    state: CoframeState,
    cosmological_constant: float,
    wall_density: float,
    shift_stiffness: float,
) -> Scalar:
    """Uniform dust density (`[] Scalar+`) that sets the initial spatial-average Hamiltonian constraint `dH / d(lapse)`
    to zero on the closed three-sphere, preventing secular zero-mode lapse drift."""
    grad_lap = derivative(
        lambda lapse: hamiltonian(
            geometry, state._replace(lapse=lapse), cosmological_constant, 0.0, wall_density, shift_stiffness,
        )
    )(state.lapse)
    return -(grad_lap.batch()(unit_scalar).sum(axis=0) / geometry.tet_volumes.sum(axis=0)).cast(Scalar)


def rates(
    geometry: SphereGeometry,
    state: CoframeState,
    cosmological_constant: float,
    dust_density: float,
    wall_density: float,
    shift_stiffness: float,
) -> CoframeState:
    """Canonical time derivatives `CoframeState` from exact variational derivatives of `hamiltonian`."""
    grads = derivative(
        lambda active: hamiltonian(
            geometry, active, cosmological_constant, dust_density, wall_density, shift_stiffness,
        )
    )(state)
    inv_vol = geometry.vertex_volumes.inverse()                                 # [V] Scalar+
    d_cf = ((grads[1].batch()[..., None](space_planes) * space_steps).sum(axis=-1) * inv_vol[None]).field()
    d_cf_mom = (-(grads[0].batch()[..., None](space_steps) * space_planes).sum(axis=-1) * inv_vol[None]).field()
    d_lap = (grads[3].batch()(unit_scalar) * inv_vol).field()
    d_lap_mom = (-grads[2].batch()(unit_scalar) * inv_vol).field()
    d_shift = ((grads[5].batch()[..., None](space_planes) * space_steps).sum(axis=-1) * inv_vol).field()
    d_shift_mom = (-(grads[4].batch()[..., None](space_steps) * space_planes).sum(axis=-1) * inv_vol).field()
    return CoframeState(d_cf, d_cf_mom, d_lap, d_lap_mom, d_shift, d_shift_mom)


def carry_typed(state: CoframeState) -> CoframeState:
    """Canonical state with every field widened to its full layout for a JAX `lax.scan` carry."""
    return CoframeState(
        state.coframe_steps.batch().retyped(SpaceStep).field(),
        state.coframe_momentum.batch().retyped(SpacePlane).field(),
        state.lapse.batch().retyped(Scalar).field(),
        state.lapse_momentum.batch().retyped(Scalar).field(),
        state.shift.batch().retyped(SpaceStep).field(),
        state.shift_momentum.batch().retyped(SpacePlane).field(),
    )


def midpoint_stepper(
    geometry: SphereGeometry,
    stride: int,
    n_passes: int,
) -> Callable[[CoframeState, float, float, float, float, float], CoframeState]:
    """Compiled local fixed-point implicit symplectic midpoint advancer running `stride` steps with `n_passes`
    local fixed-point iterations per step, parameterized dynamically over step size and cosmological couplings."""

    @jax.jit
    def advance(
        state: CoframeState,
        time_step: float,
        cosmological_constant: float,
        dust_density: float,
        wall_density: float,
        shift_stiffness: float,
    ) -> CoframeState:
        half_step = 0.5 * time_step

        def one_step(current: CoframeState, _) -> tuple[CoframeState, None]:
            def fixed_point(midpoint: CoframeState, _) -> tuple[CoframeState, None]:
                rate = rates(
                    geometry, midpoint, cosmological_constant, dust_density, wall_density, shift_stiffness,
                )
                updated = CoframeState(*(s + half_step * r for s, r in zip(current, rate)))
                return carry_typed(updated), None

            midpoint, _ = jax.lax.scan(fixed_point, current, None, length=n_passes)
            next_state = CoframeState(*(2 * m - s for m, s in zip(midpoint, current)))
            return carry_typed(next_state), None

        return jax.lax.scan(one_step, carry_typed(state), None, length=stride)[0]

    return advance


def evolve(
    advance: Callable[[CoframeState, float, float, float, float, float], CoframeState],
    initial_state: CoframeState,
    time_step: float,
    n_frames: int,
    cosmological_constant: float,
    dust_density: float,
    wall_density: float,
    shift_stiffness: float,
) -> Iterator[CoframeState]:
    """Yields `n_frames` canonical coframe states stepped by a compiled `advance` midpoint map."""
    state = carry_typed(initial_state)
    for _ in range(n_frames):
        yield state
        state = advance(state, time_step, cosmological_constant, dust_density, wall_density, shift_stiffness)


def round_state(geometry: SphereGeometry) -> CoframeState:
    """Unperturbed round unit three-sphere at rest with unit coframe, unit lapse, and zero shift."""
    V = geometry.topology.n_elements[0]
    ones = mv.scalar(np.ones((V, 1))).field()                                   # Scalar+[V]
    zeros = mv.scalar(np.zeros((V, 1))).field()                                 # Scalar+[V]
    return CoframeState(
        space_steps * ones,
        space_planes * zeros,
        ones,
        zeros,
        space_steps[0] * zeros,
        space_planes[0] * zeros,
    )


def quadrupole_state(
    geometry: SphereGeometry,
    stretched: SpacePlane,
    squeezed: SpacePlane,
    lags: np.ndarray,
    swing: float,
    frequency: float,
) -> CoframeState:
    """Finite-amplitude left-invariant quadrupole gravitational wave combining patterns stretched along `stretched`
    and squeezed along `squeezed` with phase lags `lags` (`[...]`) and wave amplitude `swing`."""
    V = geometry.topology.n_elements[0]
    ones = mv.scalar(np.ones((V, 1)))                                           # [V] Scalar+
    zeros = mv.scalar(np.zeros((V, 1))).field()                                 # Scalar+[V]
    # Traceless symmetric quadrupole pattern `stretched (stretched & Step) - squeezed (squeezed & Step)` at the origin.
    pattern = (
        translating(stretched) * (stretched & SpaceStep)
        - translating(squeezed) * (squeezed & SpaceStep)
    )                                                                           # [...] SpaceStep- <- SpaceStep-
    initial_strain = (swing * np.cos(lags) * pattern).sum(axis=0)               # [] SpaceStep- <- SpaceStep-
    # Initial time derivative `-swing * frequency * sin(-lags) = +swing * frequency * sin(lags)` for `cos(wt - lag)`.
    initial_rate = (swing * frequency * np.sin(lags) * pattern).sum(axis=0)     # [] SpaceStep- <- SpaceStep-
    # Exact 3D matrix exponential `exp(S) = I + sinh(s)/s * S + (cosh(s)-1)/s^2 * S^2` keeps `det == 1` exactly.
    strain_norm = (initial_strain(initial_strain).trace() / 2).abs().square_root()   # [] Scalar+
    cosh_s = (strain_norm.exp() + (-strain_norm).exp()) / 2                     # [] Scalar+
    safe_s = strain_norm.clip(1e-10, 1e10)                                      # [] Scalar+
    sinh_over_s = where(strain_norm > 1e-10, ((strain_norm.exp() - (-strain_norm).exp()) / 2) / safe_s, unit_scalar)
    cosh_m1_over_s2 = where(strain_norm > 1e-10, (cosh_s - 1) / safe_s.squared(), 0.5 * unit_scalar)
    spatial_coframe = SpaceStep + sinh_over_s * initial_strain + cosh_m1_over_s2 * initial_strain(initial_strain)
    coframe_steps = (spatial_coframe(space_steps)[:, None] * ones[None]).field()   # [3] SpaceStep-[V]
    # For a traceless rate at unit volume, canonical momentum satisfies `pi = rate` on the spatial coframe.
    rate_planes = polar(initial_rate(space_steps))                              # [3] SpacePlane+
    coframe_momentum = (rate_planes[:, None] * ones[None]).field()              # [3] SpacePlane+[V]
    return CoframeState(
        coframe_steps,
        coframe_momentum,
        ones.field(),
        zeros,
        space_steps[0] * zeros,
        space_planes[0] * zeros,
    )


def modulated_quadrupole_state(
    geometry: SphereGeometry,
    stretched: SpacePlane,
    squeezed: SpacePlane,
    lags: np.ndarray,
    swing: float,
    modulation: float,
    circling: SphereRate,
    frequency: float,
) -> CoframeState:
    """Hopf-fibre-invariant quadrupole wave whose amplitude varies smoothly across the Hopf base sphere so nonlinear
    curvature and kinetic energy generate a spatially varying clock-rate `lapse` modulation."""
    V = geometry.topology.n_elements[0]
    zeros = mv.scalar(np.zeros((V, 1))).field()                                 # Scalar+[V]
    # Pulling the Hopf-circle tangent back into the left-isoclinic frame gives each vertex's base-sphere point.
    circle_dirs = geometry.vertices.batch().commutator(circling)                # [V] SpherePoint-
    bases = (frame(geometry.vertices.batch()).inverse() >> circle_dirs).cast(SpaceStep)   # [V] SpaceStep-
    bases = bases / bases.antinorm()                                            # [V] SpaceStep-
    envelope = 1 + modulation * (mv.z & bases)                                  # [V] Scalar+

    pattern = (
        translating(stretched) * (stretched & SpaceStep)
        - translating(squeezed) * (squeezed & SpaceStep)
    )                                                                           # [...] SpaceStep- <- SpaceStep-
    strain_v = envelope * (swing * np.cos(lags) * pattern).sum(axis=0)          # [V] SpaceStep- <- SpaceStep-
    rate_v = envelope * (swing * frequency * np.sin(lags) * pattern).sum(axis=0)   # [V] SpaceStep- <- SpaceStep-
    strain_norm = (strain_v(strain_v).trace() / 2).abs().square_root()          # [V] Scalar+
    cosh_s = (strain_norm.exp() + (-strain_norm).exp()) / 2                     # [V] Scalar+
    safe_s = strain_norm.clip(1e-10, 1e10)                                      # [V] Scalar+
    sinh_over_s = where(strain_norm > 1e-10, ((strain_norm.exp() - (-strain_norm).exp()) / 2) / safe_s, unit_scalar)
    cosh_m1_over_s2 = where(strain_norm > 1e-10, (cosh_s - 1) / safe_s.squared(), 0.5 * unit_scalar)
    spatial_coframe = SpaceStep + sinh_over_s * strain_v + cosh_m1_over_s2 * strain_v(strain_v)
    coframe_steps = spatial_coframe[None](space_steps[:, None]).field()         # [3] SpaceStep-[V]
    coframe_momentum = polar(rate_v[None](space_steps[:, None])).field()        # [3] SpacePlane+[V]
    return CoframeState(
        coframe_steps,
        coframe_momentum,
        mv.scalar(np.ones((V, 1))).field(),
        zeros,
        space_steps[0] * zeros,
        space_planes[0] * zeros,
    )


def spatial_strain(state: CoframeState) -> Metric:
    """Metric perturbation `metric - flat_metric` (`[V] SpacetimePlane+ <- SpacetimeStep-`) in the left-isoclinic
    frame at every vertex."""
    cf_v = coframe_map(state.coframe_steps.batch(), state.lapse.batch())        # [V] SpacetimeStep- <- SpacetimeStep-
    return cf_v.adjugate()(flat_metric(cf_v)) - flat_metric


def state_volume(geometry: SphereGeometry, state: CoframeState) -> Scalar:
    """Total proper spatial volume (`[] Scalar+`) normalized by the round reference three-sphere volume."""
    cf_v = coframe_map(state.coframe_steps.batch(), state.lapse.batch())        # [V] SpacetimeStep- <- SpacetimeStep-
    vol_v = cf_v.det() / state.lapse.batch()                                    # [V] Scalar+
    return (geometry.vertex_volumes * vol_v).sum(axis=0) / geometry.vertex_volumes.sum(axis=0)


def interpolate_state(
    geometry: SphereGeometry,
    state: CoframeState,
    tetrahedra: np.ndarray,
    places: SpherePoint,
) -> tuple[SpaceStep, Scalar]:
    """Simplex-gradient corner weights interpolate vertex `coframe_steps` (`[3, ...] SpaceStep-`) and `lapse`
    (`[...] Scalar+`) onto `places` `[...] SpherePoint-[V_sites]` inside `tetrahedra`."""
    corners = geometry.topology.incidence[3, 0]                                 # [4] Scalar+[T <- V]
    tet_reading = geometry.topology.reading(tetrahedra, 3)[..., None]           # [..., 1] Scalar+[V_sites <- T]
    place_gradients = tet_reading * geometry.gradients                          # [..., 4] SpherePlane+[V_sites]
    weights = (place_gradients & places[..., None]) / (place_gradients.sum(axis=-1) & places)[..., None]   # [..., 4] Scalar+[V_sites]
    corner_lapse = corners * state.lapse                                        # [4] Scalar+[T]
    site_lapse = (weights * (tet_reading * corner_lapse)).sum(axis=-1).batch()  # [...] Scalar+
    corner_steps = corners[None, :] * state.coframe_steps[:, None]              # [3, 4] SpaceStep-[T]
    corner_broad = corner_steps[(slice(None),) + (None,) * places.ndim + (slice(None),)]
    site_steps = (weights[None] * (tet_reading[None] * corner_broad)).sum(axis=-1).batch()   # [3, ...] SpaceStep-
    return site_steps, site_lapse


def fibre_observables(
    geometry: SphereGeometry,
    state: CoframeState,
    tetrahedra: np.ndarray,
    places: SpherePoint,
    directions: SpaceStep,
) -> tuple[Scalar, Scalar]:
    """Exact nonlinear proper-length stretch (`[...] Scalar+`) along `directions` and clock-rate shift `lapse - 1`
    (`[...] Scalar+`) interpolated at `places` inside `tetrahedra`."""
    site_steps, site_lapse = interpolate_state(geometry, state, tetrahedra, places)
    cf = coframe_map(site_steps, site_lapse)                                    # [...] SpacetimeStep- <- SpacetimeStep-
    metric = cf.adjugate()(flat_metric(cf))                                     # [...] SpacetimePlane+ <- SpacetimeStep-
    dir_st = directions.cast(SpacetimeStep)                                     # [...] SpacetimeStep-
    proper_stretch = (metric(dir_st) & dir_st).square_root() / (flat_metric(dir_st) & dir_st).square_root() - 1
    return proper_stretch, site_lapse - 1
