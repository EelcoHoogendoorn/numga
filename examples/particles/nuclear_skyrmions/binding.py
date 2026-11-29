"""Eight-dimensional Skyrme–Maxwell equations govern nuclear binding curves, sextic stabilization, and electrostatics.

Chiral rotor fields inhabit the eight-dimensional product algebra over `x+ y+ z+ w+ t-` and `a+ d+ e+`
on a closed simplicial topology of the three-sphere. Combining temporal turning and spatial simplex gradients
produces one grade-3 spacetime chiral current whose exterior square gives the grade-4 quartic Skyrme curvature and
whose exterior cube gives the spacetime baryon current. Pairing all three against their Minkowski duals defines
the relativistic quadratic, quartic, and sextic Lagrangian, its variational current response, and its
positive-definite vertex inertia.

Electromagnetic fields inhabit the spacetime bivector subspace `Field+`, whose single vacuum duality map
`Field.dual()` pulls back through tangential Whitney edge planes to form both the magnetic stiffness and the
electrostatic Laplacian. Subtracting a volume-weighted uniform background density satisfies closed-sphere Gauss
solvability on stereographically focused discrete topologies, and differentiating the smooth topological charge
via four-rotor cofactors supplies the closed-form Coulomb repulsion torque for self-consistent relaxation and
live nuclear breakup dynamics.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial

import jax
import numpy as np

from numga import Algebra, Extensor, stack, where
from numga.backend.jax import JaxContext
from numga.sparse import SparseExtensor, spdiag
from numga.topology import Simplicial

jax.config.update("jax_enable_x64", True)

space, spacetime, internal = Algebra("x+y+z+w+"), Algebra("x+y+z+w+t-"), Algebra("a+d+e+")
ga = spacetime * internal
mv = JaxContext(ga, execution="sparse").multivector

Scalar = ga.gatype.scalar()                                          # Scalar+
Antiscalar = ga.gatype.antiscalar()                                  # Antiscalar-
Plane = ga.gatype.vector().derive.within(space)                      # Vector+
Point = Plane.derive.dual                                            # Antivector-
SpacetimePlane = ga.gatype.vector().derive.within(spacetime)         # Vector+
Field = ga.gatype.bivector().derive.within(spacetime)                # Bivector+
SpacetimeTrivector = ga.gatype.trivector().derive.within(spacetime)  # Trivector+
SpatialVolume = ga.gatype.trivector().derive.within(space)           # Trivector+
FourVolume = ga.gatype.quadvector().derive.within(space)             # Quadvector+
SpatialOrientation = FourVolume.derive.dual                          # Antiquadvector-
SpacetimeHanded = mv.xyzwt.dual().gatype                             # Antitrivector-
Motor = ga.gatype.rotor().derive.within(space)                       # Rotor+
Chiral = ga.gatype.rotor().derive.within(internal)                   # Rotor+
Rate = ga.gatype.bivector().derive.within(internal)                  # Bivector+
Momentum = Rate.derive.dual                                          # Antibivector-
Current = ga.gatype(SpacetimePlane ^ Rate)                           # Trivector+
SpatialCurrent = ga.gatype(Plane ^ Rate)                             # Trivector+
TemporalCurrent = ga.gatype(mv.t.gatype ^ Rate)                      # Trivector+
Inertia = ga.gatype((Momentum, Rate))                                # Momentum- <- Rate+

origin = mv.w.dual()                                                 # [] Point-
chiral_unit = mv.xyzwt.dual()                                        # [] SpacetimeHanded-
isospin_plane = 0.5 * mv.ad                                          # [] Rate+
rotor_axes = stack((mv.scalar(), mv.de, mv.ea, mv.ad))               # [4] Chiral+
spatial_planes = stack((mv.w, mv.x, mv.y, mv.z))                     # [4] Plane+
rotor_of = (rotor_axes * (spatial_planes & Point)).sum(axis=0)       # [] Chiral+ <- Point-
quadrature = np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4       # [4, 4]


@dataclass(frozen=True, eq=False)
class SimplicialGeometry:
    """Precomputed spacetime operators reside on a closed three-sphere simplicial topology."""

    topology: Simplicial
    vertices: Point
    radius: float
    coframe: Plane
    tangential_coframe: Plane
    volumes: Scalar
    physical_volumes: Scalar
    cells: Scalar
    radial_scales: Scalar
    corner_orientations: SpatialOrientation
    electric_operator: SparseExtensor
    magnetic_operator: SparseExtensor
    magnetic_stiffness: SparseExtensor
    electric_mass: Antiscalar
    laplacian: SparseExtensor


# --- plumbing -------------------------------------------------------------------------
def left_rkmk4(
    motor: Extensor,
    momentum: Extensor,
    step_time: float,
    rates: Callable,
    scan: Callable,
) -> tuple[Extensor, Extensor]:
    """Fourth-order Munthe–Kaas Lie stepping advances a chiral field and its conjugate momentum."""
    xp = motor.context.xp
    fractions = xp.asarray([0.0, 0.5, 0.5, 1.0])                     # [4]
    weights = xp.asarray([1.0, 2.0, 2.0, 1.0])                       # [4]
    zero_turn = motor.restrict[2] * 0                                # Rate+[V]
    zero_load = momentum * 0                                         # Momentum-[V]

    def stage(state, coefficients):
        previous, previous_load, total, total_load = state
        fraction, weight = coefficients
        turn = previous * (step_time * fraction)                     # Rate+[V]
        impulse = momentum + previous_load * (step_time * fraction)  # Momentum-[V]
        generator, load = rates((turn.exp() * motor).normalized(), impulse)
        change = generator - turn.commutator(generator) + turn.commutator(turn.commutator(generator)) / 3   # Rate+[V]
        return (change, load, total + weight * change, total_load + weight * load), None

    initial = (zero_turn, zero_load, zero_turn, zero_load)
    (_, _, total, total_load), _ = scan(stage, initial, (fractions, weights))
    return ((total * (step_time / 6)).exp() * motor).normalized(), momentum + total_load * (step_time / 6)


# --- math -----------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("topology",))
def tetrahedra(
    topology: Simplicial,
    vertices: Point,
    radius: float,
) -> tuple[Plane, Scalar, Scalar, Scalar, SpatialOrientation]:
    """Simplex gradients, cell volumes, dual vertex volumes, radial scales, and oriented cell volumes arise from corner joins."""
    corners = topology.incidence[3, 0] * vertices                    # [4] Point-[T]
    facing = topology.off[3, 0] * vertices                           # [3, 4] Point-[T]
    facets = facing[0] & facing[1] & facing[2]                       # [4] Odd-[T]
    tet_volumes = facets & corners                                   # [4] SpatialOrientation-[T]
    coframe = facets / tet_volumes                                   # [4] Plane+[T]
    # Radial projection supplies each affine cell's chord height at unit-antinorm vertices.
    volumes = tet_volumes[0].dual_inverse().norm() * radius ** 3 / 6   # Scalar+[T]
    cells = (topology.incidence[3, 0].adjugate() * (volumes / 4)).sum(axis=0)   # Scalar+[V]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Point-[T]
    radial_scales = samples.dual_inverse().norm()                    # [4] Scalar+[T]
    # Unit oriented volumes at all four corners carry exact alternating simplex parity under mirrors.
    corner_orientations = tet_volumes / tet_volumes.dual_inverse().norm()   # [4] SpatialOrientation-[T]
    return coframe, volumes, cells, radial_scales, corner_orientations


@partial(jax.jit, static_argnames=("topology",))
def cell_operators(
    topology: Simplicial,
    vertices: Point,
    radius: float,
    time_plane: SpacetimePlane,
) -> tuple[Plane, Plane, Scalar, Scalar, Scalar, Scalar, SpatialOrientation, Field, Field, Antiscalar]:
    """Corner joins and vacuum duality assemble per-tetrahedron coframes, Whitney edge bivectors, and lumped electric mass."""
    coframe, volumes, cells, radial_scales, corner_orientations = tetrahedra(topology, vertices, radius)
    corners = topology.incidence[3, 0] * vertices                    # [4] Point-[T]
    centroid_scale = corners.mean(axis=0).dual_inverse().norm()      # Scalar+[T]
    physical_volumes = volumes / centroid_scale ** 4                 # Scalar+[T]
    # Remove each tetrahedron's radial normal so tangential simplex gradients sum to zero identically.
    normal = coframe.sum(axis=0).normalized()                        # Plane+[T]
    tangential_coframe = coframe - (coframe & normal.dual()) * normal   # [4] Plane+[T]

    tails, heads = topology.corners[3, 1]                            # [6], [6]
    edge_planes_quadrature = (
        quadrature[:, tails] * tangential_coframe[None, heads]
        - quadrature[:, heads] * tangential_coframe[None, tails]
    ) * (centroid_scale / radius)                                    # [4, 6] Plane+[T]
    edge_planes_centroid = (
        (tangential_coframe[heads] - tangential_coframe[tails]) * (centroid_scale / (4 * radius))
    )                                                                # [6] Plane+[T]
    # Wedging each tangential Whitney edge plane with `time_plane` forms a temporal electric bivector in `Field+`.
    edge_electric_quadrature = (edge_planes_quadrature ^ time_plane).cast(Field)   # [4, 6] Field+[T]
    edge_electric_centroid = (edge_planes_centroid ^ time_plane).cast(Field)       # [6] Field+[T]
    edge_curls = (
        2 * (tangential_coframe[tails] ^ tangential_coframe[heads]) * (centroid_scale / radius) ** 2
    ).cast(Field)                                                    # [6] Field+[T]

    # Because `time_plane` squares to `-1`, temporal bivectors pair negatively with their duals, so negating yields positive electric mass.
    cell_electric_mass = -(physical_volumes / 4) * (
        edge_electric_quadrature & edge_electric_quadrature.dual()
    ).sum(axis=0)                                                    # [6] Scalar+[T]
    electric_mass = (topology.incidence[3, 1].adjugate() * cell_electric_mass).sum(axis=0).dual()   # Antiscalar-[E]
    return (
        coframe, tangential_coframe, volumes, physical_volumes, cells, radial_scales, corner_orientations,
        edge_electric_centroid, edge_curls, electric_mass,
    )


def simplicial_geometry(
    topology: Simplicial,
    vertices: Point,
    radius: float,
    time_plane: SpacetimePlane,
) -> SimplicialGeometry:
    """Metric-free corner joins and the single vacuum duality map assemble all Skyrme and Maxwell operators."""
    (
        coframe, tangential_coframe, volumes, physical_volumes, cells, radial_scales, corner_orientations,
        edge_electric_centroid, edge_curls, electric_mass,
    ) = cell_operators(topology, vertices, radius, time_plane)

    magnetic_operator = (spdiag(edge_curls * Scalar) * topology.oriented[3, 1]).sum(axis=0)   # (Field+ <- Scalar+)[T <- E]
    electric_operator = (spdiag(edge_electric_centroid * Scalar) * topology.oriented[3, 1]).sum(axis=0)   # (Field+ <- Scalar+)[T <- E]
    magnetic_stiffness = magnetic_operator.adjugate()(
        spdiag(physical_volumes * Field.dual())(magnetic_operator)
    )                                                                # (Antiscalar- <- Scalar+)[E <- E]
    d0 = topology.d[0] * Scalar                                      # (Scalar+ <- Scalar+)[E <- V]
    laplacian = d0.adjugate()(spdiag(electric_mass * Scalar)(d0))    # (Antiscalar- <- Scalar+)[V <- V]

    return SimplicialGeometry(
        topology=topology,
        vertices=vertices,
        radius=radius,
        coframe=coframe,
        tangential_coframe=tangential_coframe,
        volumes=volumes,
        physical_volumes=physical_volumes,
        cells=cells,
        radial_scales=radial_scales,
        corner_orientations=corner_orientations,
        electric_operator=electric_operator,
        magnetic_operator=magnetic_operator,
        magnetic_stiffness=magnetic_stiffness,
        electric_mass=electric_mass,
        laplacian=laplacian,
    )


def spatial_current(topology: Simplicial, coframe: Plane, radius: float, field: Chiral) -> SpatialCurrent:
    """Simplex gradients of a chiral field yield left-invariant spatial chiral currents on all four tetrahedron corners."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    return (derivative * corners.reverse()).restrict[3]


def skyrme_lagrangian_density(current: Current, sextic: float) -> Scalar:
    """Relativistic quadratic, quartic, and sextic Skyrme Lagrangian density pairs current, swept planes, and baryon current with their duals."""
    swept = current.squared().restrict[4] / 2                        # [...] Quadvector+
    baryon = (swept * current).cast(SpacetimeTrivector) / (6 * np.pi ** 2)   # [...] SpacetimeTrivector+
    return -(current & current.dual()) - (swept & swept.dual()) - sextic * (baryon & baryon.dual())


def skyrme_response(current: Current, sextic: float) -> Current:
    """First variation of the quadratic, quartic, and sextic Skyrme Lagrangian satisfies `dL == dJ & response.dual()`."""
    swept = current.squared().restrict[4] / 2                        # [...] Quadvector+
    baryon = (swept * current).cast(SpacetimeTrivector) / (6 * np.pi ** 2)   # [...] SpacetimeTrivector+
    return (
        2 * (-current + current.anticommutator(swept).cast(current.gatype))
        - (sextic / np.pi ** 2) * (baryon * swept).cast(current.gatype)
    )


def bogomolny_bound(baryon_number: int, pion_mass: float, sextic: float) -> float:
    """Combined Faddeev–Bogomolny and sextic BPS energy bounds the static energy of every degree-`B` nucleus."""
    return (12 * np.pi ** 2 + (128 / (15 * np.pi)) * np.sqrt(sextic) * pion_mass) * abs(baryon_number)


@partial(jax.jit, static_argnames=("topology",))
def inertia(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radius: float,
    sextic: float,
    field: Chiral,
) -> Inertia:
    """Linearizing the temporal Skyrme and sextic response produces the full relativistic vertex inertia map."""
    current = spatial_current(topology, coframe, radius, field)      # [4] SpatialCurrent+[T]
    temporal = mv.t ^ Rate                                           # [] TemporalCurrent+ <- Rate+
    swept_space = current.squared().restrict[4] / 2                  # [4] Quadvector+[T]
    cross = temporal.anticommutator(current).restrict[4]             # [4] (Quadvector+ <- Rate+)[T]
    baryon_rate = (swept_space * temporal).cast(SpacetimeTrivector) / (2 * np.pi ** 2)   # [4] (SpacetimeTrivector+ <- Rate+)[T]
    response = (
        2 * (-temporal + current.anticommutator(cross).cast(TemporalCurrent))
        - (sextic / np.pi ** 2) * (baryon_rate * swept_space).cast(TemporalCurrent)
    )                                                                # [4] (TemporalCurrent+ <- Rate+)[T]
    local = Rate.dual()((mv.t | response).cast(Rate))                # [4] (Momentum- <- Rate+)[T]
    return (topology.incidence[3, 0].adjugate() * (volumes * local / 4)).sum(axis=0)


@partial(jax.jit, static_argnames=("topology",))
def potential_energy(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    sextic: float,
    field: Chiral,
) -> Scalar:
    """Static Skyrme, sextic, and pion-mass potential energy integrates over interior normalized quadrature."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    current = (derivative * samples.reverse()).restrict[3] * radial_scales / length.squared()   # [4] SpatialCurrent+[T]
    density = -skyrme_lagrangian_density(current, sextic) + 2 * pion_mass ** 2 * (1 - samples.select[0] / length)   # [4] Scalar+[T]
    return (volumes * (density / radial_scales ** 4).mean(axis=0)).sites.sum()


@partial(jax.jit, static_argnames=("topology",))
def kinetic_energy(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radius: float,
    sextic: float,
    field: Chiral,
    rate: Rate,
) -> Scalar:
    """Timelike sector of the unified Skyrme and sextic Lagrangian yields the exact relativistic kinetic energy."""
    current_space = spatial_current(topology, coframe, radius, field)   # [4] SpatialCurrent+[T]
    turning = topology.incidence[3, 0] * rate                        # [4] Rate+[T]
    temporal = mv.t ^ turning                                        # [4] TemporalCurrent+[T]
    swept_space = current_space.squared().restrict[4] / 2            # [4] Quadvector+[T]
    cross = temporal.anticommutator(current_space).restrict[4]       # [4] Quadvector+[T]
    baryon_flux = (swept_space * temporal).cast(SpacetimeTrivector) / (2 * np.pi ** 2)   # [4] SpacetimeTrivector+[T]
    density = -(temporal & temporal.dual()) - (cross & cross.dual()) - sextic * (baryon_flux & baryon_flux.dual())   # [4] Scalar+[T]
    return (volumes * density.mean(axis=0)).sites.sum()


@partial(jax.jit, static_argnames=("topology",))
def static_force(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    sextic: float,
    field: Chiral,
) -> Momentum:
    """Static variation `-dV / d(turn)` of the Skyrme, sextic, and pion-mass potential supplies the restoring torque."""
    incidence = topology.incidence[3, 0]
    corners = incidence * field                                      # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    current = (derivative * samples.reverse()).restrict[3] * radial_scales / length.squared()   # [4] SpatialCurrent+[T]
    response = skyrme_response(current, sextic)                      # [4] SpatialCurrent+[T]
    weights = volumes / radial_scales ** 4                           # [4] Scalar+[T]
    factor = radial_scales / length.squared()                        # [4] Scalar+[T]
    derivative_response = (weights * factor * response * samples).mean(axis=0)   # Odd+[T]
    local = (coframe | derivative_response) / radius                 # [4] Chiral+[T]
    sample_response = factor * (response.reverse() * derivative).cast(Chiral)   # [4] Chiral+[T]
    sample_response -= 2 * samples * (current & response.dual()) / length.squared()   # [4] Chiral+[T]
    sample_response += 2 * pion_mass ** 2 * (1 / length - samples * samples.select[0] / length ** 3)   # [4] Chiral+[T]
    local += (quadrature * (weights * sample_response)[:, None]).mean(axis=0)   # [4] Chiral+[T]
    gradient = (incidence.adjugate() * local).sum(axis=0)            # Chiral+[V]
    return (gradient * field.reverse()).restrict[2].dual()


@partial(jax.jit, static_argnames=("topology",))
def force(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    sextic: float,
    field: Chiral,
    rate: Rate,
) -> Momentum:
    """First variation of the Skyrme and sextic Lagrangian under a local left turn supplies the vertex torque."""
    incidence = topology.incidence[3, 0]
    corners = incidence * field                                      # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    current_linear = (derivative * corners.reverse()).restrict[3]    # [4] SpatialCurrent+[T]
    turning = incidence * rate                                       # [4] Rate+[T]
    temporal = mv.t ^ turning                                        # [4] TemporalCurrent+[T]
    swept_space = current_linear.squared().restrict[4] / 2           # [4] Quadvector+[T]
    cross = temporal.anticommutator(current_linear).restrict[4]      # [4] Quadvector+[T]
    baryon_flux = (swept_space * temporal).cast(SpacetimeTrivector) / (2 * np.pi ** 2)   # [4] SpacetimeTrivector+[T]
    kinetic_response = (
        2 * temporal.anticommutator(cross).cast(SpatialCurrent)
        - (sextic / np.pi ** 2) * (baryon_flux * cross).cast(SpatialCurrent)
    )                                                                # [4] SpatialCurrent+[T]
    derivative_response = (kinetic_response * corners).mean(axis=0)  # Odd+[T]
    local = (coframe | derivative_response) / radius                 # [4] Chiral+[T]
    local += (kinetic_response.reverse() * derivative).cast(Chiral) / 4   # [4] Chiral+[T]
    kinetic_gradient = (incidence.adjugate() * (volumes * local)).sum(axis=0)   # Chiral+[V]
    kinetic_torque = (kinetic_gradient * field.reverse()).restrict[2].dual()   # Momentum-[V]
    return kinetic_torque + static_force(
        topology, coframe, volumes, radial_scales, radius, pion_mass, sextic, field,
    )


def rotor_cofactor(first: Chiral, second: Chiral, third: Chiral) -> Chiral:
    """Four-rotor cross product satisfies `(x & rotor_cofactor(p, q, r).dual()).select[0] == det(x, p, q, r)`."""
    return (third * second.reverse() * first - first * second.reverse() * third) / 2


@partial(jax.jit, static_argnames=("topology",))
def winding(topology: Simplicial, field: Chiral, target: Chiral) -> Scalar:
    """Signed preimages of a generic target rotor count the exact integer topological baryon number."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    determinant = (corners[0] & rotor_cofactor(corners[1], corners[2], corners[3]).dual()).select[0]   # Scalar+[T]
    nondegenerate = determinant.abs() > 1e-12                        # [T]
    safe_determinant = where(nondegenerate, determinant, determinant * 0 + 1)   # Scalar+[T]
    replaced = where(np.eye(4, dtype=bool)[..., None], target + corners[0] * 0, corners[None, :])   # [4, 4] Chiral+[T]
    weights = (
        (replaced[:, 0] & rotor_cofactor(replaced[:, 1], replaced[:, 2], replaced[:, 3]).dual()).select[0]
        / safe_determinant
    )                                                                # [4] Scalar+[T]
    inside = np.all(weights > 0, axis=0) & nondegenerate             # [T]
    signs = where(determinant > 0, determinant * 0 + 1, determinant * 0 - 1)   # Scalar+[T]
    return where(inside, signs, 0).sites.sum()


@partial(jax.jit, static_argnames=("topology",))
def baryon_density(
    topology: Simplicial,
    coframe: Plane,
    vertices: Point,
    radius: float,
    field: Chiral,
) -> FourVolume:
    """Signed tetrahedral corner winding density reverses only under spatial mirrors."""
    current = spatial_current(topology, coframe, radius, field)      # [4] SpatialCurrent+[T]
    swept = current.squared().restrict[4] / 2                        # [4] Quadvector+[T]
    volume = (swept * current).cast(SpatialVolume)                   # [4] SpatialVolume+[T]
    radials = (topology.incidence[3, 0] * vertices).dual_inverse()   # [4] Plane+[T]
    return (radials ^ volume) / (6 * np.pi ** 2)


# --- electrostatics, Gell-Mann-Nishijima charge, and Coulomb torque -------------------
@partial(jax.jit, static_argnames=("geom",))
def spherical_baryon_charge(
    geom: SimplicialGeometry,
    field: Chiral,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Antiscalar:
    """Smooth spherical baryon charge weighted by `chiral_coupling` integrates to `B` on the closed three-sphere."""
    incidence = geom.topology.incidence[3, 0]
    corners = incidence * field                                      # [4] Chiral+[T]
    facing = geom.topology.off[3, 0] * field                         # [3, 4] Chiral+[T]
    cofactors = rotor_cofactor(facing[0], facing[1], facing[2])      # [4] Chiral+[T]
    determinant = (corners[0] & cofactors[0].dual()).select[0]       # Scalar+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    inverse_fourth_norm = (1 / samples.scalar_norm_squared().squared()).mean(axis=0)   # Scalar+[T]
    orientation_weight = (geom.corner_orientations[0].dual_inverse() ^ time_plane) & chiral_coupling   # Scalar+[T]
    cell_charge = orientation_weight * determinant * inverse_fourth_norm / (12 * np.pi ** 2)   # Scalar+[T]
    return (incidence.adjugate() * (cell_charge / 4).dual()).sum(axis=0)


def gmn_charge_density(
    geom: SimplicialGeometry,
    field: Chiral,
    target_isospin: float,
    sextic: float,
    time_plane: SpacetimePlane,
) -> tuple[Antiscalar, Scalar]:
    """Gell-Mann–Nishijima charge density combines Noether isovector and baryon charges alongside isorotation energy."""
    unit_rate = isospin_plane - (field >> isospin_plane)             # Rate+[V]
    mass = inertia(geom.topology, geom.coframe, geom.volumes, geom.radius, sextic, field)   # (Momentum- <- Rate+)[V]
    unit_momentum = mass(unit_rate)                                  # Momentum-[V]
    unit_isospin = -(unit_rate & unit_momentum).sites.sum()          # [] Scalar+
    safe_isospin = where(unit_isospin.abs() > 1e-12, unit_isospin, unit_isospin * 0 + 1)   # [] Scalar+
    omega = where(unit_isospin.abs() > 1e-12, target_isospin / safe_isospin, 0)   # [] Scalar+
    rate = omega * unit_rate                                         # Rate+[V]
    momentum = mass(rate)                                            # Momentum-[V]
    rotational_energy = (rate & momentum).sites.sum() / 2            # [] Scalar+
    isovector_charge = -(unit_rate & momentum).dual()                # Antiscalar-[V]
    baryon_charge = spherical_baryon_charge(geom, field, 0.5 * chiral_unit, time_plane)   # Antiscalar-[V]
    return isovector_charge + baryon_charge, rotational_energy


def neutralize_charge(geom: SimplicialGeometry, charge: Antiscalar) -> Antiscalar:
    """Subtracting a volume-weighted uniform background satisfies closed-sphere Gauss solvability uniformly across focused topologies."""
    volume_share = geom.cells / geom.cells.sites.sum()               # Scalar+[V]
    return charge - volume_share * charge.sites.sum()


@partial(jax.jit, static_argnames=("geom",))
def solve_coulomb_potential(
    geom: SimplicialGeometry,
    charge: Antiscalar,
    initial_potential: Scalar,
    n_iterations: int,
) -> tuple[Scalar, Antiscalar, Scalar]:
    """Jacobi-preconditioned conjugate gradient solves discrete Gauss's law on the closed three-sphere."""
    volume_share = geom.cells / geom.cells.sites.sum()               # Scalar+[V]
    rhs = charge - volume_share * charge.sites.sum()                 # Antiscalar-[V]
    # Diagonal of `d0^T M_E d0` provides a strong preconditioner across stereographically stretched cells.
    diagonal = (geom.topology.incidence[1, 0].adjugate() * geom.electric_mass.dual_inverse()).sum(axis=0)   # Scalar+[V]
    inverse_diagonal = 1 / where(diagonal > 1e-24, diagonal, diagonal * 0 + 1)   # Scalar+[V]

    potential_start = initial_potential - (volume_share * initial_potential).sites.sum()   # Scalar+[V]
    residual_start = rhs - geom.laplacian(potential_start)           # Antiscalar-[V]
    scaled_start = inverse_diagonal * residual_start.dual_inverse()  # Scalar+[V]
    preconditioned_start = scaled_start - (volume_share * scaled_start).sites.sum()   # Scalar+[V]
    inner_start = (preconditioned_start & residual_start).sites.sum()   # [] Scalar+

    def body(_, state):
        potential, residual, direction, inner = state
        applied = geom.laplacian(direction)                          # Antiscalar-[V]
        curvature = (direction & applied).sites.sum()                # [] Scalar+
        safe_curvature = where(curvature > 1e-30, curvature, curvature * 0 + 1)   # [] Scalar+
        step = where(curvature > 1e-30, inner / safe_curvature, 0)   # [] Scalar+
        updated_potential = potential + step * direction             # Scalar+[V]
        next_potential = updated_potential - (volume_share * updated_potential).sites.sum()   # Scalar+[V]
        next_residual = residual - step * applied                    # Antiscalar-[V]
        scaled_residual = inverse_diagonal * next_residual.dual_inverse()   # Scalar+[V]
        next_preconditioned = scaled_residual - (volume_share * scaled_residual).sites.sum()   # Scalar+[V]
        next_inner = (next_preconditioned & next_residual).sites.sum()   # [] Scalar+
        safe_inner = where(inner > 1e-30, inner, inner * 0 + 1)      # [] Scalar+
        beta = where(inner > 1e-30, next_inner / safe_inner, 0)      # [] Scalar+
        updated_direction = next_preconditioned + beta * direction   # Scalar+[V]
        next_direction = updated_direction - (volume_share * updated_direction).sites.sum()   # Scalar+[V]
        return next_potential, next_residual, next_direction, next_inner

    potential_solution, _, _, _ = jax.lax.fori_loop(
        0, n_iterations, body, (potential_start, residual_start, preconditioned_start, inner_start),
    )
    edge_electric = -(geom.topology.d[0] * potential_solution)       # Scalar+[E]
    electric_flux = geom.electric_mass * edge_electric               # Antiscalar-[E]
    return potential_solution, electric_flux, edge_electric


@partial(jax.jit, static_argnames=("geom",))
def coulomb_force(
    geom: SimplicialGeometry,
    field: Chiral,
    potential: Scalar,
    alpha_em: float,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Momentum:
    """Exact variational Coulomb torque `-dE_coulomb / d(turn)` pulls back `potential` through four-rotor cofactors."""
    incidence = geom.topology.incidence[3, 0]
    corners = incidence * field                                      # [4] Chiral+[T]
    facing = geom.topology.off[3, 0] * field                         # [3, 4] Chiral+[T]
    cofactors = rotor_cofactor(facing[0], facing[1], facing[2])      # [4] Chiral+[T]
    determinant = (corners[0] & cofactors[0].dual()).select[0]       # Scalar+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    sample_norm_squared = samples.scalar_norm_squared()              # [4] Scalar+[T]
    inverse_fourth_norm = (1 / sample_norm_squared.squared()).mean(axis=0)   # Scalar+[T]
    cell_potential = (incidence * potential).mean(axis=0)            # Scalar+[T]
    corner_weights = (geom.corner_orientations.dual_inverse() ^ time_plane) & chiral_coupling   # [4] Scalar+[T]
    determinant_gradient = (cell_potential * corner_weights / (12 * np.pi ** 2)) * inverse_fourth_norm * cofactors   # [4] Chiral+[T]
    cell_weight = cell_potential * corner_weights[0] / (12 * np.pi ** 2)   # Scalar+[T]
    sample_gradient = (-cell_weight * determinant / (sample_norm_squared ** 3)) * samples   # [4] Chiral+[T]
    norm_gradient = (quadrature * sample_gradient[:, None]).sum(axis=0)   # [4] Chiral+[T]
    vertex_gradient = (incidence.adjugate() * (determinant_gradient + norm_gradient)).sum(axis=0)   # Chiral+[V]
    return (-4 * np.pi * alpha_em) * (vertex_gradient * field.reverse()).restrict[2].dual()


def electric_density_vertices(geom: SimplicialGeometry, edge_electric: Scalar) -> Scalar:
    """Vertex-averaged electrostatic field energy density `-(electric & electric.dual()) / 2` reads from `Field+`."""
    electric_field = geom.electric_operator(edge_electric)           # Field+[T]
    cell_energy = -(electric_field & electric_field.dual()) / 2      # Scalar+[T]
    incidence = geom.topology.incidence[3, 0]
    return (incidence.adjugate() * (geom.volumes * cell_energy / 4)).sum(axis=0) / geom.cells


# --- self-consistent relaxation and live Coulomb breakup dynamics ---------------------
@jax.jit
def arrested_update(
    step_time: float,
    current_field: Chiral,
    current_rate: Rate,
    torque: Momentum,
    mass: Inertia,
) -> tuple[Chiral, Rate]:
    """One arrested Newton update caps carried velocity and turning angle inside a `0.08 rad` trust region."""
    acceleration = mass.batch().solve(torque.batch()).field()        # Rate+[V]
    power = (current_rate & torque).sites.sum()                      # [] Scalar+
    carried_rate = current_rate * where(power > 0, power * 0 + 1, 0)   # Rate+[V]
    damped_rate = (carried_rate + step_time * acceleration) * 0.96   # Rate+[V]
    step_turn = damped_rate * step_time                              # Rate+[V]
    turn_norm = step_turn.norm()                                     # Scalar+[V]
    safe_norm = where(turn_norm > 0.08, turn_norm, turn_norm * 0 + 1)   # Scalar+[V]
    scale = where(turn_norm > 0.08, 0.08 / safe_norm, turn_norm * 0 + 1)   # Scalar+[V]
    next_rate = damped_rate * scale                                  # Rate+[V]
    next_field = ((step_turn * scale).exp() * current_field).normalized()   # Chiral+[V]
    return next_field, next_rate


def relax_neutral(
    geom: SimplicialGeometry,
    pion_mass: float,
    sextic: float,
    field: Chiral,
    step_time: float,
    n_steps: int,
) -> tuple[Chiral, Scalar]:
    """Arrested Newton flow relaxes a neutral nucleus under Skyrme, sextic, and pion-mass forces."""
    current_field = field.normalized()                               # Chiral+[V]
    current_rate = (current_field * 0).restrict[2]                   # Rate+[V]
    for _ in range(n_steps):
        torque = static_force(
            geom.topology, geom.coframe, geom.volumes, geom.radial_scales,
            geom.radius, pion_mass, sextic, current_field,
        )                                                            # Momentum-[V]
        mass = inertia(geom.topology, geom.coframe, geom.volumes, geom.radius, sextic, current_field)   # (Momentum- <- Rate+)[V]
        current_field, current_rate = arrested_update(step_time, current_field, current_rate, torque, mass)
    skyrme_energy = potential_energy(
        geom.topology, geom.coframe, geom.volumes, geom.radial_scales,
        geom.radius, pion_mass, sextic, current_field,
    )                                                                # [] Scalar+
    return current_field, skyrme_energy


def relax_charged(
    geom: SimplicialGeometry,
    pion_mass: float,
    sextic: float,
    alpha_em: float,
    charge_fraction: float,
    field: Chiral,
    step_time: float,
    n_steps: int,
    n_cg_step: int,
    n_cg_final: int,
) -> tuple[Chiral, Scalar, Antiscalar, Scalar, Scalar]:
    """Arrested Newton flow relaxes a charged nucleus self-consistently under Skyrme, sextic, pion-mass, and Coulomb pressure."""
    current_field = field.normalized()                               # Chiral+[V]
    current_rate = (current_field * 0).restrict[2]                   # Rate+[V]
    current_potential = current_field.select[0] * 0                  # Scalar+[V]
    chiral_coupling = charge_fraction * chiral_unit                  # [] SpacetimeHanded-

    initial_charge = spherical_baryon_charge(geom, current_field, chiral_coupling, mv.t)   # Antiscalar-[V]
    current_potential, _, _ = solve_coulomb_potential(geom, initial_charge, current_potential, max(40, n_cg_step))
    for _ in range(n_steps):
        torque = (
            static_force(
                geom.topology, geom.coframe, geom.volumes, geom.radial_scales,
                geom.radius, pion_mass, sextic, current_field,
            )
            + coulomb_force(geom, current_field, current_potential, alpha_em, chiral_coupling, mv.t)
        )                                                            # Momentum-[V]
        mass = inertia(geom.topology, geom.coframe, geom.volumes, geom.radius, sextic, current_field)   # (Momentum- <- Rate+)[V]
        current_field, current_rate = arrested_update(step_time, current_field, current_rate, torque, mass)
        charge = spherical_baryon_charge(geom, current_field, chiral_coupling, mv.t)   # Antiscalar-[V]
        current_potential, _, _ = solve_coulomb_potential(geom, charge, current_potential, n_cg_step)

    skyrme_energy = potential_energy(
        geom.topology, geom.coframe, geom.volumes, geom.radial_scales,
        geom.radius, pion_mass, sextic, current_field,
    )                                                                # [] Scalar+
    final_charge = spherical_baryon_charge(geom, current_field, chiral_coupling, mv.t)   # Antiscalar-[V]
    final_potential, final_flux, _ = solve_coulomb_potential(geom, final_charge, current_potential, n_cg_final)
    coulomb_energy = 2 * np.pi * alpha_em * (final_potential & final_charge).sites.sum()   # [] Scalar+
    return current_field, final_potential, final_flux, skyrme_energy, coulomb_energy


@partial(jax.jit, static_argnames=("geom",))
def advance_coulomb_dynamics(
    geom: SimplicialGeometry,
    pion_mass: float,
    sextic: float,
    alpha_em: float,
    charge_fraction: float,
    field: Chiral,
    momentum: Momentum,
    initial_potential: Scalar,
    step_time: float,
    n_substeps: int,
    n_cg: int,
) -> tuple[Chiral, Momentum, Scalar]:
    """Compiled Munthe–Kaas stepping evolves coupled Skyrme, sextic, and self-consistent Coulomb dynamics."""
    chiral_coupling = charge_fraction * chiral_unit                  # [] SpacetimeHanded-

    def rates(current_field: Chiral, current_momentum: Momentum, potential_guess: Scalar) -> tuple[Rate, Momentum]:
        mass = inertia(geom.topology, geom.coframe, geom.volumes, geom.radius, sextic, current_field)   # (Momentum- <- Rate+)[V]
        rate = mass.batch().solve(current_momentum.batch()).field()  # Rate+[V]
        load = force(
            geom.topology, geom.coframe, geom.volumes, geom.radial_scales,
            geom.radius, pion_mass, sextic, current_field, rate,
        )                                                            # Momentum-[V]
        charge = spherical_baryon_charge(geom, current_field, chiral_coupling, mv.t)   # Antiscalar-[V]
        potential, _, _ = solve_coulomb_potential(geom, charge, potential_guess, n_cg)
        load = load + coulomb_force(geom, current_field, potential, alpha_em, chiral_coupling, mv.t)   # Momentum-[V]
        return rate, load + 2 * rate.commutator(current_momentum)

    def step(_, carry):
        current_field, current_momentum, current_potential = carry
        next_field, next_momentum = left_rkmk4(
            current_field, current_momentum, step_time,
            lambda f, m: rates(f, m, current_potential), jax.lax.scan,
        )
        next_charge = spherical_baryon_charge(geom, next_field, chiral_coupling, mv.t)   # Antiscalar-[V]
        next_potential, _, _ = solve_coulomb_potential(geom, next_charge, current_potential, n_cg)
        return next_field, next_momentum, next_potential

    return jax.lax.fori_loop(0, n_substeps, step, (field.normalized(), momentum, initial_potential))


def coulomb_dynamics(
    geom: SimplicialGeometry,
    pion_mass: float,
    sextic: float,
    alpha_em: float,
    charge_fraction: float,
    initial: Chiral,
    momentum: Momentum,
    step_time: float,
    n_substeps: int,
    n_frames: int,
    n_cg: int,
) -> Iterator[tuple[Chiral, Momentum, Scalar]]:
    """Coupled Skyrme–Coulomb evolution yields field, momentum, and electrostatic potential frame by frame."""
    field = initial.normalized()                                     # Chiral+[V]
    chiral_coupling = charge_fraction * chiral_unit                  # [] SpacetimeHanded-
    initial_charge = spherical_baryon_charge(geom, field, chiral_coupling, mv.t)   # Antiscalar-[V]
    potential, _, _ = solve_coulomb_potential(geom, initial_charge, field.select[0] * 0, max(120, n_cg))
    yield field, momentum, potential
    for _ in range(n_frames - 1):
        field, momentum, potential = advance_coulomb_dynamics(
            geom, pion_mass, sextic, alpha_em, charge_fraction,
            field, momentum, potential, step_time, n_substeps, n_cg,
        )
        yield field, momentum, potential
