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
the unit three-sphere in `x+ y+ z+ w+` and local spacetime tangent steps live in `x+ y+ z+ t-`. Pulling the algebra's
Lorentzian dual `coframe.dual_inverse()` back through `coframe.adjugate()` produces the spacetime metric and its
determinant spacetime volume directly, pairing one harmonic spacetime momentum `(lapse * lapse_momentum) * t + shift_momentum` through the
inverse metric gives opposite kinetic signs for clock rates and coordinate drift directly from `t * t == -1`, and
Cartan's magic formula `L_shift e = (d e & shift) + d(e & shift)` carries the curved three-sphere background into shift
advection automatically. A conservative tetrahedral De Donder restoration removes short-wavelength mismatch between
tetrahedron divergences and vertex momenta so the canonical harmonic flow stays strictly free of spurious instabilities.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.util import integrators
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
SpaceBivector = ga.gatype.bivector().derive.within(Algebra("x+y+z+"))           # Bivector+
SpacetimeBivector = ga.gatype.bivector().derive.within(Algebra("x+y+z+t-"))     # Bivector+
Motor = ga.gatype.rotor().derive.within(Algebra("x+y+z+w+"))                    # Rotor+

Translating = ga.gatype((SpaceStep, SpacePlane))
Polar = ga.gatype((SpacePlane, SpaceStep))
Moving = ga.gatype((SphereRate.derive.touching(Algebra("w+")), SpaceStep))
SpaceMap = ga.gatype((SpaceStep, SpaceStep))
SpaceDerivative = ga.gatype((SpaceBivector, SpacePlane))
SpinConnection = ga.gatype((SpaceBivector, SpaceStep))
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

# Spatial-slice projection identity (`+1` on spatial planes, `0` on `t`).
space_identity = (space_planes.cast(SpacetimePlane) * (SpacetimePlane & space_steps)).sum(axis=0)   # [] SpacetimePlane+ <- SpacetimePlane+
# DeWitt supermetric trace coefficient `1 / (dimension - 1)` in three spatial dimensions.
dewitt_trace_coeff = 0.5

# Left-isoclinic frame rolling maps on the unit three-sphere and their Maurer–Cartan background curl.
translating = origin.commutator(equator ^ SpacePlane).cast(Translating)         # [] SpaceStep- <- SpacePlane+
polar = translating.inverse()                                                   # [] SpacePlane+ <- SpaceStep-
moving = equator ^ polar(SpaceStep)                                             # [] SphereRate+ <- SpaceStep-
turning = moving * pseudoscalar                                                 # [] SphereRate+ <- SpaceStep-
space_projection = (space_planes * (SpacetimePlane & space_steps)).sum(axis=0)  # [] SpacePlane+ <- SpacetimePlane+
# Exterior derivative of the round unit three-sphere's left-isoclinic background coframe (`[e_a, e_b] = 2 eps_abc e_c`).
background_curl = -2 * turning(translating(space_projection))                   # [] SpacetimeBivector+ <- SpacetimePlane+
space_background_curl = (-2 * turning(translating(SpacePlane))).cast(SpaceDerivative)   # [] SpaceBivector+ <- SpacePlane+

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


def spatial_coframe_map(coframe_steps: SpaceStep) -> SpaceMap:
    """Symmetric spatial coframe `SpaceStep- <- SpaceStep-` mapping left-isoclinic coordinate steps to local
    orthonormal steps."""
    planes = space_planes[(slice(None),) + (None,) * (coframe_steps.ndim - 1)]   # [3, ...] SpacePlane+
    raw = (coframe_steps * (planes & SpaceStep)).sum(axis=0)                     # [...] SpaceStep- <- SpaceStep-
    return 0.5 * (raw + translating(raw.adjugate()(polar)))


def coframe_map(coframe_steps: SpaceStep, lapse: Scalar) -> Coframe:
    """Symmetric Lorentzian slice coframe `SpacetimeStep- <- SpacetimeStep-` combining spatial `coframe_steps`
    (leading axis `3`) with clock rate `lapse` along `time_step`."""
    planes = space_planes[(slice(None),) + (None,) * lapse.ndim]                # [3, ...] SpacePlane+
    raw_space = (coframe_steps.cast(SpacetimeStep) * (planes & SpacetimeStep)).sum(axis=0)
    # Symmetrizing the spatial block relative to the local Lorentzian dual fixes redundant local spatial frame rotations.
    sym_space = 0.5 * (raw_space + raw_space.adjugate()(SpacetimeStep.dual_inverse()).dual())
    return sym_space + (lapse * time_step) * (t & SpacetimeStep)


def spacetime_metric(coframe: Coframe, lapse: Scalar) -> tuple[Scalar, Scalar, Metric, InverseMetric]:
    """Spatial volume `Scalar+`, spacetime volume `lapse * volume`, Lorentzian metric `SpacetimePlane+ <- SpacetimeStep-`,
    and its inverse pulled back from the local Lorentzian dual `coframe.dual_inverse()`."""
    spacetime_volume = coframe.det().clip(1e-6, 1e6)                            # [...] Scalar+
    volume = (spacetime_volume / lapse).clip(1e-6, 1e6)                         # [...] Scalar+
    metric = coframe.adjugate()(coframe.dual_inverse())                         # [...] SpacetimePlane+ <- SpacetimeStep-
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
    sym_momentum = 0.5 * (frame_momentum + frame_momentum.adjugate()(SpacetimePlane.dual()).dual_inverse())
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
    connection = 0.5 * (lowered_field + (SpacetimePlane ^ (lowered_field & SpacetimeStep)).trace(..., ..., SpacetimeStep))
    connection_step = inverse_metric(connection & SpacetimeStep)                # [...] SpacetimeStep- <- (SpacetimeStep-, SpacetimeStep-)
    connection_trace = connection_step.trace(..., SpacetimeStep)                # [...] Scalar+ <- SpacetimeStep-
    raised_connection = connection_step(SpacetimeStep, inverse_metric(SpacetimePlane))
    return -0.5 * spacetime_volume * (
        (connection_trace(inverse_metric) * connection_trace).trace()
        + connection_step(SpacetimeStep, raised_connection).trace(SpacetimeStep, ..., SpacetimePlane).trace()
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


def midpoint_pass(
    geometry: SphereGeometry,
    state: CoframeState,
    time_step: float,
    n_passes: int,
    cosmological_constant: float,
    dust_density: float,
    wall_density: float,
    shift_stiffness: float,
) -> CoframeState:
    """One local fixed-point implicit symplectic midpoint step of size `time_step` with `n_passes` iterations."""
    half_step = 0.5 * time_step

    def fixed_point(midpoint: CoframeState, _) -> tuple[CoframeState, None]:
        rate = rates(
            geometry, midpoint, cosmological_constant, dust_density, wall_density, shift_stiffness,
        )
        updated = CoframeState(*(s + half_step * r for s, r in zip(state, rate)))
        return carry_typed(updated), None

    midpoint, _ = jax.lax.scan(fixed_point, carry_typed(state), None, length=n_passes)
    next_state = CoframeState(*(2 * m - s for m, s in zip(midpoint, state)))
    return carry_typed(next_state)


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
        def one_step(current: CoframeState, _) -> tuple[CoframeState, None]:
            return (
                midpoint_pass(
                    geometry, current, time_step, n_passes,
                    cosmological_constant, dust_density, wall_density, shift_stiffness,
                ),
                None,
            )

        return jax.lax.scan(one_step, carry_typed(state), None, length=stride)[0]

    return advance


def yoshida_stepper(
    geometry: SphereGeometry,
    stride: int,
    n_passes: int,
) -> Callable[[CoframeState, float, float, float, float, float], CoframeState]:
    """Fourth-order Yoshida composition of the compiled local symplectic midpoint step, cancelling the second-order
    chord-midpoint constraint bias across long multi-period evolutions without tripling the compiled graph."""
    single = midpoint_stepper(geometry, 1, n_passes)

    def advance(
        state: CoframeState,
        time_step: float,
        cosmological_constant: float,
        dust_density: float,
        wall_density: float,
        shift_stiffness: float,
    ) -> CoframeState:
        def stage(current: CoframeState, stage_step: float) -> CoframeState:
            return single(
                current, stage_step,
                cosmological_constant, dust_density, wall_density, shift_stiffness,
            )

        current = carry_typed(state)
        for _ in range(stride):
            current = integrators.yoshida_step(current, stage, time_step)
        return current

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
    # Applying `spatial_coframe.inverse()` keeps `momentum_map(coframe_adj)` symmetric and traceless (`d_lapse == 0`).
    rate_planes = polar(initial_rate(spatial_coframe.inverse()(space_steps)))   # [3] SpacePlane+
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
    coframe_momentum = polar(rate_v[None](spatial_coframe.inverse()[None](space_steps[:, None]))).field()   # [3] SpacePlane+[V]
    return CoframeState(
        coframe_steps,
        coframe_momentum,
        mv.scalar(np.ones((V, 1))).field(),
        zeros,
        space_steps[0] * zeros,
        space_planes[0] * zeros,
    )


def spatial_strain(state: CoframeState) -> Metric:
    """Metric perturbation `metric - SpacetimeStep.dual_inverse()` (`[V] SpacetimePlane+ <- SpacetimeStep-`) in the
    left-isoclinic frame at every vertex."""
    cf_v = coframe_map(state.coframe_steps.batch(), state.lapse.batch())        # [V] SpacetimeStep- <- SpacetimeStep-
    return cf_v.adjugate()(cf_v.dual_inverse()) - SpacetimeStep.dual_inverse()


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
    metric = cf.adjugate()(cf.dual_inverse())                                   # [...] SpacetimePlane+ <- SpacetimeStep-
    dir_st = directions.cast(SpacetimeStep)                                     # [...] SpacetimeStep-
    proper_stretch = (metric(dir_st) & dir_st).square_root() / (dir_st.dual_inverse() & dir_st).square_root() - 1
    return proper_stretch, site_lapse - 1


def equilibrium_scale(wave_energy_density: Scalar) -> Scalar:
    """Static closed-universe scale factor `[] Scalar+` balancing the radiation pressure of `wave_energy_density`
    against the stable domain-wall background (`6 a^3 (a - 1) + E_0 (2 - a) == 0`)."""
    scale = 1 - wave_energy_density / 6                                         # [] Scalar+
    for _ in range(3):
        residual = 6 * scale ** 3 * (scale - 1) + wave_energy_density * (2 - scale)
        slope = 24 * scale ** 3 - 18 * scale ** 2 - wave_energy_density
        scale = scale - residual / slope
    return scale


def rescaled_state(state: CoframeState, scale: Scalar) -> CoframeState:
    """Uniform spatial rescaling of `state` by `scale` preserving `momentum_map(coframe_adj)` identically."""
    return state._replace(
        coframe_steps=scale * state.coframe_steps,
        coframe_momentum=scale.inverse() * state.coframe_momentum,
    )


def round_steps(graph: Simplicial, places: SpherePoint) -> SpaceStep:
    """Pulling each edge's head back into its tail's left-isoclinic frame gives the edge's tangent step `SpaceStep-[E]`."""
    tails, heads = graph.incidence[1, 0] * places                               # SpherePoint-[E], SpherePoint-[E]
    return (frame(tails).inverse() >> heads).cast(SpaceStep)


class CoframeLocal(NamedTuple):
    """Exact nonlinear coframe geometric fields interpolated at space-time sites."""

    spatial_coframe: SpaceMap                                                   # [...] SpaceStep- <- SpaceStep-
    inverse_coframe: SpaceMap                                                   # [...] SpaceStep- <- SpaceStep-
    squeeze: SpaceMap                                                           # [...] SpaceStep- <- SpaceStep-
    lapse: Scalar                                                               # [...] Scalar+
    shift: SpaceStep                                                            # [...] SpaceStep-
    spin_connection: SpinConnection                                             # [...] SpaceBivector+ <- SpaceStep-
    lapse_acceleration: SpaceStep                                               # [...] SpaceStep-


def frame_fields(geometry: SphereGeometry, state: CoframeState) -> CoframeLocal:
    """Vertex spatial coframes, inverse coframes, extrinsic-curvature squeezes, lapses, and shifts together with
    tetrahedral orthonormal Levi-Civita spin connections and clock-rate accelerations from `state`."""
    corners = geometry.topology.incidence[3, 0]                                 # [4] Scalar+[T <- V]
    lapse_v = state.lapse.clip(1e-6, 1e6)                                       # Scalar+[V]
    lapse_vb = lapse_v.batch()                                                  # [V] Scalar+
    coframe_v = coframe_map(state.coframe_steps.batch(), lapse_vb)              # [V] SpacetimeStep- <- SpacetimeStep-
    space_v = spatial_coframe_map(state.coframe_steps.batch())                  # [V] SpaceStep- <- SpaceStep-
    inv_space_v = space_v.inverse()                                             # [V] SpaceStep- <- SpaceStep-
    sh_mom_v = shifted_momentum(
        coframe_v.adjugate(), state.coframe_momentum.batch(), lapse_vb, state.lapse_momentum.batch(),
    )                                                                           # [V] SpacetimePlane+ <- SpacetimePlane+
    vol_v = (coframe_v.det() / lapse_vb).clip(1e-6, 1e6)                        # [V] Scalar+
    extrinsic_plane = vol_v.inverse() * (sh_mom_v - dewitt_trace_coeff * sh_mom_v.trace() * space_identity)
    squeeze_sym = translating(space_projection(extrinsic_plane(polar(SpaceStep).cast(SpacetimePlane))))
    # Antisymmetric Fermi frame rotation of the symmetric spatial coframe along the Eulerian normal.
    fermi = 0.25 * (space_v(squeeze_sym(inv_space_v)) - inv_space_v(squeeze_sym(space_v)))
    squeeze_v = squeeze_sym + fermi                                             # [V] SpaceStep- <- SpaceStep-

    # Exact tetrahedral orthonormal spatial Levi-Civita spin connection and gravitational clock-rate acceleration.
    corner_steps = (corners[None, :] * state.coframe_steps[:, None]).batch()    # [3, 4, T] SpaceStep-
    corner_spaces = spatial_coframe_map(corner_steps)                           # [4, T] SpaceStep- <- SpaceStep-
    tet_space = corner_spaces.mean(axis=0)                                      # [T] SpaceStep- <- SpaceStep-
    tet_inv = tet_space.inverse()                                               # [T] SpaceStep- <- SpaceStep-
    tet_inv_adj = tet_inv.adjugate()                                            # [T] SpacePlane+ <- SpacePlane+
    d_space = (geometry.frame_gradients ^ corner_spaces.adjugate()).sum(axis=0) + space_background_curl(
        tet_space.adjugate()
    )                                                                           # [T] SpaceBivector+ <- SpacePlane+
    anholonomy = 0.5 * (
        space_planes[:, None] ^ tet_inv_adj[None](d_space[None] & tet_inv[None](space_steps[:, None]))
    ).sum(axis=0)                                                               # [T] SpaceBivector+ <- SpacePlane+
    anholonomy_step = anholonomy(polar)                                         # [T] SpaceBivector+ <- SpaceStep-
    spin_conn = 0.5 * (anholonomy_step + (SpacePlane ^ (anholonomy_step & SpaceStep)).trace(..., ..., SpaceStep))

    corner_lapse = (corners * lapse_v).batch()                                  # [4, T] Scalar+
    tet_lapse = corner_lapse.mean(axis=0)                                       # [T] Scalar+
    grad_lapse = (geometry.frame_gradients * corner_lapse).sum(axis=0)          # [T] SpacePlane+
    lapse_accel = translating(tet_inv_adj(grad_lapse / tet_lapse))              # [T] SpaceStep-
    return CoframeLocal(space_v, inv_space_v, squeeze_v, lapse_vb, state.shift.batch(), spin_conn, lapse_accel)


class CoframeWaves:
    """Stored nonlinear coframe history interpolating vertex coframes, inverse coframes, extrinsic-curvature squeezes,
    lapses, and shifts together with tetrahedral spin connections and clock-rate accelerations across space and time."""

    def __init__(
        self,
        geometry: SphereGeometry,
        states: list[CoframeState],
        first_time: float,
        level_step: float,
    ) -> None:
        self.topology = geometry.topology
        self.gradients = geometry.gradients                                     # [4] SpherePlane+[T]
        self.tet_gradients = stack(tuple(geometry.gradients.batch()), axis=-1)  # [T, 4] SpherePlane+
        self.tet_corners = jnp.asarray(geometry.topology.incidence_indices[3, 0], dtype=jnp.int32)   # [T, 4]
        self.first_time = float(first_time)
        self.level_step = float(level_step)
        self.n_levels = len(states)

        extract = jax.jit(lambda state: frame_fields(geometry, state))
        levels = [extract(carry_typed(state)) for state in states]
        self.spatial_coframes = stack([level.spatial_coframe for level in levels])       # [n_levels, V] SpaceStep- <- SpaceStep-
        self.inverse_coframes = stack([level.inverse_coframe for level in levels])       # [n_levels, V] SpaceStep- <- SpaceStep-
        self.squeezes = stack([level.squeeze for level in levels])                       # [n_levels, V] SpaceStep- <- SpaceStep-
        self.lapses = stack([level.lapse for level in levels])                           # [n_levels, V] Scalar+
        self.shifts = stack([level.shift for level in levels])                           # [n_levels, V] SpaceStep-
        self.spin_connections = stack([level.spin_connection for level in levels])       # [n_levels, T] SpaceBivector+ <- SpaceStep-
        self.lapse_accelerations = stack([level.lapse_acceleration for level in levels]) # [n_levels, T] SpaceStep-

    def at(self, tetrahedra: jnp.ndarray, places: SpherePoint, time: float) -> CoframeLocal:
        """Simplex-gradient corner weights and linear time weights interpolate all coframe fields at `places`
        `[...] SpherePoint-` inside `tetrahedra` `[...]`."""
        place_gradients = self.tet_gradients[tetrahedra]                        # [..., 4] SpherePlane+
        weights = (place_gradients & places[..., None]) / (place_gradients.sum(axis=-1) & places)[..., None]
        level = jnp.clip((time - self.first_time) / self.level_step, 0.0, float(self.n_levels - 2))
        early = jnp.floor(level).astype(jnp.int32)
        share = level - early
        corner_ids = self.tet_corners[tetrahedra]                               # [..., 4]

        def blended_vertex(values):
            return (weights * (values[early][corner_ids] * (1.0 - share) + values[early + 1][corner_ids] * share)).sum(
                axis=-1
            )

        def blended_tet(values):
            return values[early][tetrahedra] * (1.0 - share) + values[early + 1][tetrahedra] * share

        return CoframeLocal(
            blended_vertex(self.spatial_coframes),
            blended_vertex(self.inverse_coframes),
            blended_vertex(self.squeezes),
            blended_vertex(self.lapses),
            blended_vertex(self.shifts),
            blended_tet(self.spin_connections),
            blended_tet(self.lapse_accelerations),
        )


def massive(
    geometry: SphereGeometry,
    waves: CoframeWaves,
    bonds: Simplicial,
    rest: Scalar,
    stiffness: Scalar,
    damping: Scalar,
    starts: SpherePoint,
    velocities: SpaceStep,
    start_tets: np.ndarray,
    start: float,
    step: float,
    times: np.ndarray,
) -> Iterator[tuple[SpherePoint, Scalar]]:
    """Yields atom positions `SpherePoint-[V_atoms]` and exact nonlinear bond proper strains `Scalar+[E_bonds]` at
    `times` as spring-bound unit-mass atoms step through `waves` by reparametrization-invariant proper-time
    symplectic Euler."""
    tails = bonds.incidence[1, 0][0]                                            # Scalar+[E_bonds <- V_atoms]
    neighbours = jnp.asarray(geometry.topology.neighbours[0], dtype=jnp.int32)  # [T, 4]
    tet_gradients = waves.tet_gradients                                         # [T, 4] SpherePlane+
    rest_b = rest.batch()                                                       # [E_bonds] Scalar+
    stiffness_b = stiffness.batch()                                             # [E_bonds] Scalar+
    damping_b = damping.batch()                                                 # [E_bonds] Scalar+

    def locate(positions: SpherePoint, tets: jnp.ndarray) -> jnp.ndarray:
        for _ in range(2):
            weights = tet_gradients[tets] & positions[:, None]                  # [V_atoms, 4] Scalar+
            min_corner = weights.argmin(axis=-1)
            outside = (weights < 0.0).any(axis=-1)
            tets = jnp.where(outside, neighbours[tets, min_corner], tets)
        return tets

    @jax.jit
    def advance(carry, n_substeps):
        def one_step(_, state):
            positions, vels, lengths, tets, current_time = state
            tets = locate(positions, tets)
            local = waves.at(tets, positions, current_time)
            places = positions.field()                                          # SpherePoint-[V_atoms]
            proper = (tails * local.spatial_coframe.field())(round_steps(bonds, places))   # SpaceStep-[E_bonds]
            previous_lengths, next_lengths = lengths, proper.antinorm().batch() # [E_bonds] Scalar+, [E_bonds] Scalar+
            # Springs and dashpots act along exact proper separations over each bond's local proper time `lapse * step`.
            bond_proper_dt = (tails * local.lapse.field()).batch() * step       # [E_bonds] Scalar+
            pulls = (
                stiffness_b * (next_lengths - rest_b)
                + damping_b * (next_lengths - previous_lengths) / bond_proper_dt
            ) / next_lengths                                                    # [E_bonds] Scalar+
            forces = -(bonds.d[0].adjugate() * (pulls.field() * proper)).batch()   # [V_atoms] SpaceStep-
            proper_dt = local.lapse * step                                      # [V_atoms] Scalar+
            carried = vels - vels.commutator(local.spin_connection(vels)).cast(SpaceStep) * proper_dt
            next_vels = carried - (local.squeeze(carried) + local.lapse_acceleration) * proper_dt + forces * proper_dt
            rolling = local.lapse * local.inverse_coframe(next_vels) - local.shift   # [V_atoms] SpaceStep-
            rolls = frame(positions) * (moving(rolling) * (-step / 2)).exp()    # [V_atoms] Motor+
            moved = rolls >> origin                                             # [V_atoms] SpherePoint-
            next_positions = moved / moved.antinorm()                           # [V_atoms] SpherePoint-
            return (
                next_positions.retyped(SpherePoint),
                next_vels.retyped(SpaceStep),
                next_lengths.retyped(Scalar),
                tets,
                current_time + step,
            )

        return jax.lax.fori_loop(0, n_substeps, one_step, carry)

    positions = starts.batch().retyped(SpherePoint)                             # [V_atoms] SpherePoint-
    vels = velocities.batch().retyped(SpaceStep)                                # [V_atoms] SpaceStep-
    tets = jnp.asarray(start_tets, dtype=jnp.int32)                             # [V_atoms]
    initial_local = waves.at(tets, positions, start)
    initial_proper = (tails * initial_local.spatial_coframe.field())(round_steps(bonds, positions.field()))
    lengths = initial_proper.antinorm().batch().retyped(Scalar)                 # [E_bonds] Scalar+
    carry = (positions, vels, lengths, tets, jnp.asarray(start, dtype=jnp.float64))
    time = float(start)
    for target in times:
        n_substeps = max(int(np.floor((float(target) - time) / step + 0.5)), 0)
        if n_substeps > 0:
            carry = advance(carry, n_substeps)
            time += n_substeps * step
        yield carry[0].field(), (carry[2] / rest_b - 1).field()


# Coframe-native backward null-geodesic ray legs across tetrahedral charts in `x+ y+ z+ w+ t-` WGSL.
coframe_wave_step = 0.16
coframe_n_rolls = 8

coframe_walk_source = '''
struct Tet {
    corners: vec4<u32>,
    neighbours: vec4<u32>,
    entries: vec4<u32>,
    gradients: array<SpherePlane, 4>,
}

var<storage, read> tets: array<Tet>;
var<storage, read> inverse_coframes: array<SpaceMap>;
var<storage, read> squeezes: array<SpaceMap>;
var<storage, read> lapses: array<f32>;
var<storage, read> shifts: array<SpaceStep>;
var<storage, read> spin_connections: array<SpinConnection>;
var<storage, read> lapse_accelerations: array<SpaceStep>;
var<uniform> n_vertices: u32;
var<uniform> n_tets: u32;
var<uniform> n_levels: u32;
var<uniform> first_time: f32;
var<uniform> level_step: f32;
var<uniform> origin: SpherePoint;
var<uniform> polar: Polar;
var<uniform> moving: Moving;
var<uniform> step: f32;
var<uniform> n_rolls: u32;

struct Leg {
    plane: SpherePlane,
    chart: SpherePoint,
    segment: SpherePoint,
    length: f32,
    dt: f32,
    heading: SpaceStep,
    tet: u32,
    entry: u32,
}

struct Local {
    inverse_coframe: SpaceMap,
    squeeze: SpaceMap,
    lapse: f32,
    shift: SpaceStep,
    spin_connection: SpinConnection,
    lapse_acceleration: SpaceStep,
}

fn unit_point(place: SpherePoint) -> SpherePoint {
    return place / place.antinorm();
}

fn unit_step(direction: SpaceStep) -> SpaceStep {
    return direction / direction.antinorm();
}

fn frame(place: SpherePoint) -> Motor {
    return ((1.0 + mv.xyzw) * (place / origin) + (1.0 - mv.xyzw)) * 0.5;
}

fn local_waves(tet: u32, place: SpherePoint, time: f32) -> Local {
    let level = clamp((time - first_time) / level_step, 0.0, f32(n_levels - 2u));
    let early = u32(floor(level));
    let share = level - floor(level);
    let now = early * n_vertices;
    let later = now + n_vertices;
    let unit = tets[tet].gradients[0] + tets[tet].gradients[1] + tets[tet].gradients[2] + tets[tet].gradients[3];
    let norm = unit & place;
    var waves: Local;
    for (var corner = 0u; corner < 4u; corner++) {
        let vertex = tets[tet].corners[corner];
        let weight = (tets[tet].gradients[corner] & place) / norm;
        let early_weight = weight * (1.0 - share);
        let late_weight = weight * share;
        waves.inverse_coframe = waves.inverse_coframe + inverse_coframes[now + vertex] * early_weight
                                + inverse_coframes[later + vertex] * late_weight;
        waves.squeeze = waves.squeeze + squeezes[now + vertex] * early_weight
                        + squeezes[later + vertex] * late_weight;
        waves.lapse = waves.lapse + lapses[now + vertex] * early_weight + lapses[later + vertex] * late_weight;
        waves.shift = waves.shift + shifts[now + vertex] * early_weight + shifts[later + vertex] * late_weight;
    }
    waves.spin_connection = spin_connections[early * n_tets + tet] * (1.0 - share)
                            + spin_connections[(early + 1u) * n_tets + tet] * share;
    waves.lapse_acceleration = lapse_accelerations[early * n_tets + tet] * (1.0 - share)
                               + lapse_accelerations[(early + 1u) * n_tets + tet] * share;
    return waves;
}

fn coordinate_step(heading: SpaceStep, waves: Local) -> SpaceStep {
    return waves.inverse_coframe(heading) + waves.shift * (1.0 / waves.lapse);
}

fn heading_change(heading: SpaceStep, waves: Local) -> SpaceStep {
    let raw = -heading.commutator(waves.spin_connection(heading)).cast(SpaceStep)
              + waves.squeeze(heading) - waves.lapse_acceleration;
    return raw - heading * (polar(heading) & raw);
}

fn next_leg(place: SpherePoint, heading: SpaceStep, tet: u32, entry: u32, time: f32) -> Leg {
    let unit = tets[tet].gradients[0] + tets[tet].gradients[1] + tets[tet].gradients[2] + tets[tet].gradients[3];
    let chart = place / (unit & place);
    let start_waves = local_waves(tet, place, time);
    let start_coord = coordinate_step(heading, start_waves);
    let step_end = (frame(place) * (moving(start_coord) * (-0.5 * step)).exp()) >> origin;
    let step_segment = step_end / (unit & step_end) - chart;
    var share = 1.0;
    var exit = 4u;
    for (var corner = 0u; corner < 4u; corner++) {
        let change = tets[tet].gradients[corner] & step_segment;
        if (corner != entry && change < 0.0) {
            let run_out = max(-(tets[tet].gradients[corner] & chart) / change, 0.0);
            if (run_out < share) {
                share = run_out;
                exit = corner;
            }
        }
    }
    let arc = acos(clamp(place.dot(unit_point(chart + step_segment * share)), -1.0, 1.0));
    let proper_length = arc / max(start_coord.antinorm(), 1e-6);
    let n_leg_rolls = max(u32(ceil(f32(n_rolls) * share)), 1u);
    let roll = proper_length / f32(n_leg_rolls);
    var leg_end = place;
    var end_heading = heading;
    var roll_time = time;
    var leg_dt = 0.0;
    for (var k = 0u; k < n_leg_rolls; k++) {
        let roll_waves = local_waves(tet, leg_end, roll_time);
        let half_dt = 0.5 * roll / roll_waves.lapse;
        let half_heading = unit_step(end_heading + heading_change(end_heading, roll_waves) * (0.5 * roll));
        let half_place = unit_point(
            (frame(leg_end) * (moving(coordinate_step(end_heading, roll_waves)) * (-0.25 * roll)).exp()) >> origin
        );
        let half_waves = local_waves(tet, half_place, roll_time - half_dt);
        let step_dt = roll / half_waves.lapse;
        leg_end = unit_point(
            (frame(leg_end) * (moving(coordinate_step(half_heading, half_waves)) * (-0.5 * roll)).exp()) >> origin
        );
        end_heading = unit_step(end_heading + heading_change(half_heading, half_waves) * roll);
        roll_time = roll_time - step_dt;
        leg_dt = leg_dt + step_dt;
    }
    var this_leg = Leg(unit, chart, leg_end / (unit & leg_end) - chart, proper_length, leg_dt, end_heading, tet, 4u);
    if (exit < 4u) {
        this_leg.tet = tets[tet].neighbours[exit];
        this_leg.entry = tets[tet].entries[exit];
    }
    return this_leg;
}
'''
