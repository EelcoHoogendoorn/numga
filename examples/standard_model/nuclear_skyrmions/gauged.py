"""Dynamical electromagnetic nuclear Skyrme–Maxwell equations in eight-dimensional spacetime algebra on the three-sphere.

All fields inhabit the product algebra over `x+ y+ z+ w+ t-` and `a+ d+ e+` on a closed tetrahedral simplicial
topology of the three-sphere. Temporal electric bivectors formed by wedging spatial Whitney edge potentials with
time (`edge_potentials ^ time_plane`) and spatial magnetic curls share one homogeneous `Field+` type whose single
vacuum duality map `Field.dual()` pulls back into both the magnetic stiffness and the electric edge mass, so
Ampère–Maxwell evolution preserves discrete Gauss's law directly. Parallel transport along `charge = (e / 2) * ad`
preserves exact finite vertex gauge invariance and Noether conservation of isovector charge `I_3`, while the
topological current weighted by the handed spacetime coupling `chiral_coupling = (e / 2) * xyzwt.dual()` supplies
the isoscalar baryon charge `B / 2`, yielding the electric charge `Q = e * (I_3 + B / 2)`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import jax
import numpy as np

from numga import stack, where
from numga.sparse import SparseExtensor, spdiag
from numga.topology import Simplicial
from examples.standard_model.nuclear_skyrmions import core
from examples.util.integrators import left_lie_midpoint_step

mv = core.mv
ga = core.ga
Scalar = core.Scalar
Antiscalar = ga.gatype.antiscalar()                                  # Antiscalar-
Plane = core.Plane
Point = core.Point
SpacetimePlane = core.SpacetimePlane
SpacetimePoint = core.SpacetimePoint
SpatialCellVolume = core.SpatialCellVolume
Field = ga.gatype.bivector().derive.within(core.spacetime)           # Bivector+
SpacetimeHanded = core.SpacetimeHanded
Chiral = core.Chiral
Rate = core.Rate
Momentum = core.Momentum
StressEnergy = ga.gatype((SpacetimePoint, SpacetimePlane))           # SpacetimePoint- <- SpacetimePlane+

# Reference tetrahedron incidences map local edges to oriented corner pairs and opposing faces back onto corners.
reference_tet = Simplicial(4, [[0, 1, 2, 3]])
ref_tails, ref_heads = reference_tet.corners[3, 1]
tail_basis, head_basis = np.eye(4)[ref_tails], np.eye(4)[ref_heads]
pair_from_edge = (
    tail_basis[:, :, None] * head_basis[:, None, :]
    - head_basis[:, :, None] * tail_basis[:, None, :]
).transpose(1, 2, 0)                                                 # [4, 4, 6]
face_corners = reference_tet.corners[3, 2]                           # [3, 4]
face_to_corner = (face_corners[None, :, :] == np.array([0, 1, 2, 3])[:, None, None]).astype(float)   # [4, 3, 4]
face_parity = reference_tet.orientation[2][0]                        # [4]

# Symmetric 3-point edge-midpoint quadrature on each opposing tetrahedron face.
face_quadrature = np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])   # [3, 3]
face_weights = np.full(3, 1 / 6)                                     # [3]


@dataclass(frozen=True)
class MaxwellGeometry:
    """Precomputed spacetime-DDGA simplicial operators carry coupled Skyrme-Maxwell evolution on the three-sphere."""

    topology: Simplicial
    radius: float
    coframe: Plane                        # [4] Plane+[T]
    tangent_coframe: Plane                # [4] Plane+[T]
    volumes: Scalar                       # Scalar+[T]
    physical_volumes: Scalar              # Scalar+[T]
    cells: Scalar                         # Scalar+[V]
    radial_scales: Scalar                 # [4] Scalar+[T]
    centroid_scales: Scalar               # Scalar+[T]
    cell_orientation: SpatialCellVolume   # SpatialCellVolume-[T]
    magnetic_map: SparseExtensor          # (Field+ <- Scalar+)[T <- E]
    electric_map: SparseExtensor          # (Field+ <- Scalar+)[T <- E]
    magnetic_stiffness: SparseExtensor    # (Antiscalar- <- Scalar+)[E <- E]
    electric_mass: SparseExtensor         # (Antiscalar- <- Scalar+)[E <- E]
    lumped_electric_mass: Antiscalar      # Antiscalar-[E]
    laplacian: SparseExtensor             # (Antiscalar- <- Scalar+)[V <- V]
    lumped_laplacian: SparseExtensor      # (Antiscalar- <- Scalar+)[V <- V]


# --- math -----------------------------------------------------------------------------
def magnetic_potential(vertices: Point, radius: float, magnetic_field: Field) -> Plane:
    """The symmetric-gauge vector potential pairs a uniform magnetic plane directly with each vertex."""
    return (radius / 2.0) * (magnetic_field & vertices)              # Plane+[V]


def maxwell_operators(
    topology: Simplicial,
    vertices: Point,
    radius: float,
    time_plane: SpacetimePlane,
) -> MaxwellGeometry:
    """Simplicial spacetime Maxwell operators pull the single vacuum duality coupling back onto vertices and edges."""
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    corners = topology.incidence[3, 0] * vertices                    # [4] Point-[T]
    facing = topology.off[3, 0] * vertices                           # [3, 4] Point-[T]
    facets = facing[0] & facing[1] & facing[2]                       # [4] Antitrivector-[T]
    tet_volume = facets[0] & corners[0]                              # SpatialCellVolume-[T]
    # The unit intrinsic volume carries spatial orientation under mirrors without stripping sign.
    cell_orientation = tet_volume / tet_volume.antinorm()            # SpatialCellVolume-[T]

    centroid_scales = corners.mean(axis=0).antinorm()                # Scalar+[T]
    physical_volumes = volumes / centroid_scales ** 4                # Scalar+[T]
    # Subtracting each tetrahedron's radial normal makes the tangent simplex gradients sum to zero.
    normal = coframe.sum(axis=0).normalized()                        # Plane+[T]
    tangent_coframe = coframe - (coframe & normal.dual()) * normal   # [4] Plane+[T]

    tails, heads = topology.corners[3, 1]
    quad = core.quadrature
    # Spatial Whitney edge potentials wedge with `time_plane` to form temporal electric bivectors `-(t * d_t) ^ A`.
    edge_potentials = (
        quad[:, tails] * tangent_coframe[None, heads] - quad[:, heads] * tangent_coframe[None, tails]
    ) * (centroid_scales / radius)                                   # [4, 6] Plane+[T]
    centroid_potentials = (tangent_coframe[heads] - tangent_coframe[tails]) * (centroid_scales / (4 * radius))   # [6] Plane+[T]
    edge_electric = (edge_potentials ^ time_plane).cast(Field)       # [4, 6] Field+[T]
    centroid_electric = (centroid_potentials ^ time_plane).cast(Field)   # [6] Field+[T]
    edge_curls = (2 * (tangent_coframe[tails] ^ tangent_coframe[heads]) * (centroid_scales / radius) ** 2).cast(Field)   # [6] Field+[T]

    oriented = topology.oriented[3, 1]                               # [6] Scalar+[T <- E]
    magnetic_map = (spdiag(edge_curls * Scalar) * oriented).sum(axis=0)          # (Field+ <- Scalar+)[T <- E]
    electric_map = (spdiag(centroid_electric * Scalar) * oriented).sum(axis=0)   # (Field+ <- Scalar+)[T <- E]

    # One vacuum duality pairing pulls back into both magnetic stiffness and electric edge mass.
    local_magnetic = physical_volumes * (edge_curls[:, None] & edge_curls[None, :].dual())   # [6, 6] Scalar+[T]
    magnetic_stiffness = (
        oriented[:, None].adjugate() * spdiag(local_magnetic * Scalar.dual()) * oriented[None, :]
    ).sum(axis=0).sum(axis=0)                                        # (Antiscalar- <- Scalar+)[E <- E]

    # Temporal bivectors pair negatively with their duals, so negating gives positive electric mass.
    local_electric = -(physical_volumes / 4) * (edge_electric[:, :, None] & edge_electric[:, None, :].dual()).sum(axis=0)   # [6, 6] Scalar+[T]
    electric_mass = (
        oriented[:, None].adjugate() * spdiag(local_electric * Scalar.dual()) * oriented[None, :]
    ).sum(axis=0).sum(axis=0)                                        # (Antiscalar- <- Scalar+)[E <- E]

    local_lumped = -(physical_volumes / 4) * (edge_electric & edge_electric.dual()).sum(axis=0)   # [6] Scalar+[T]
    lumped_electric_scale = (topology.incidence[3, 1].adjugate() * local_lumped).sum(axis=0)      # Scalar+[E]
    lumped_electric_mass = lumped_electric_scale * mv.scalar().dual()                             # Antiscalar-[E]

    d0 = topology.d[0] * Scalar                                      # (Scalar+ <- Scalar+)[E <- V]
    laplacian = d0.adjugate()(electric_mass(d0))                     # (Antiscalar- <- Scalar+)[V <- V]
    lumped_laplacian = d0.adjugate()(spdiag(lumped_electric_scale * Scalar.dual())(d0))   # (Antiscalar- <- Scalar+)[V <- V]

    return MaxwellGeometry(
        topology=topology,
        radius=radius,
        coframe=coframe,
        tangent_coframe=tangent_coframe,
        volumes=volumes,
        physical_volumes=physical_volumes,
        cells=cells,
        radial_scales=radial_scales,
        centroid_scales=centroid_scales,
        cell_orientation=cell_orientation,
        magnetic_map=magnetic_map,
        electric_map=electric_map,
        magnetic_stiffness=magnetic_stiffness,
        electric_mass=electric_mass,
        lumped_electric_mass=lumped_electric_mass,
        laplacian=laplacian,
        lumped_laplacian=lumped_laplacian,
    )


def conjugate_gradient(
    apply_operator: Callable[[Scalar], Antiscalar],
    rhs: Antiscalar,
    initial: Scalar,
    n_iterations: int,
    zero_mean: bool,
) -> Scalar:
    """Conjugate-gradient iterations invert a symmetric positive-semidefinite DDGA map."""
    def project(value: Scalar) -> Scalar:
        return value - value.sites.mean() if zero_mean else value

    x_init = project(initial)                                        # Scalar+[...]
    r_init = rhs - apply_operator(x_init)                            # Antiscalar-[...]
    p_init = project(r_init.dual_inverse())                          # Scalar+[...]
    rs_init = (p_init & r_init).sites.sum()                          # [] Scalar+

    def body(_, state):
        solution, residual, direction, rs = state
        applied = apply_operator(direction)                          # Antiscalar-[...]
        curvature = (direction & applied).sites.sum()                # [] Scalar+
        alpha = where(curvature > 1e-30, rs / where(curvature > 1e-30, curvature, mv.scalar()), 0)   # [] Scalar+
        next_solution = project(solution + alpha * direction)        # Scalar+[...]
        next_residual = residual - alpha * applied                   # Antiscalar-[...]
        preconditioned = project(next_residual.dual_inverse())       # Scalar+[...]
        next_rs = (preconditioned & next_residual).sites.sum()       # [] Scalar+
        beta = where(rs > 1e-30, next_rs / where(rs > 1e-30, rs, mv.scalar()), 0)   # [] Scalar+
        return next_solution, next_residual, project(preconditioned + beta * direction), next_rs

    solution, _, _, _ = jax.lax.fori_loop(0, n_iterations, body, (x_init, r_init, p_init, rs_init))
    return solution


def solve_electric_field(
    geometry: MaxwellGeometry,
    electric_momentum: Antiscalar,
    lumped: bool,
    n_iterations: int,
) -> Scalar:
    """Inverting the electric edge mass recovers the temporal-gauge electric edge component from its canonical momentum."""
    initial = electric_momentum / geometry.lumped_electric_mass      # Scalar+[E]
    if lumped:
        return initial
    return conjugate_gradient(geometry.electric_mass, electric_momentum, initial, n_iterations, False)   # Scalar+[E]


def solve_gauss_initial(
    geometry: MaxwellGeometry,
    charge_density: Antiscalar,
    lumped: bool,
    n_iterations: int,
) -> tuple[Scalar, Antiscalar, Scalar]:
    """Solving the discrete Poisson equation gives an electrostatic potential, electric momentum, and curl-free electric edge field."""
    laplacian = geometry.lumped_laplacian if lumped else geometry.laplacian
    rhs = charge_density - charge_density.sites.mean()               # Antiscalar-[V]
    zero_potential = rhs.dual_inverse() * 0                          # Scalar+[V]
    vertex_potential = conjugate_gradient(laplacian, rhs, zero_potential, n_iterations, True)   # Scalar+[V]
    electric_edge = -(geometry.topology.d[0] * vertex_potential)     # Scalar+[E]
    electric_momentum = (
        geometry.lumped_electric_mass * electric_edge if lumped else geometry.electric_mass(electric_edge)
    )                                                                # Antiscalar-[E]
    return vertex_potential, electric_momentum, electric_edge


def gauss_residual(geometry: MaxwellGeometry, electric_momentum: Antiscalar, charge_density: Antiscalar) -> Antiscalar:
    """Discrete divergence of the electric momentum minus the vertex charge density measures Gauss violation."""
    return -(geometry.topology.d[0].adjugate() * electric_momentum) - charge_density   # Antiscalar-[V]


def maxwell_lagrangian_density(electromagnetic: Field) -> Scalar:
    """Pairing the electromagnetic bivector with its spacetime dual yields the Maxwell Lagrangian density."""
    return -(electromagnetic & electromagnetic.dual()) / 2           # [...] Scalar+


def maxwell_stress_energy(electromagnetic: Field) -> StressEnergy:
    """The symmetric Minkowski stress-energy duality map sends each observer hyperplane to its electromagnetic energy-momentum current."""
    excitation = electromagnetic.dual()                              # [...] Excitation-
    negative_lagrangian = (electromagnetic & excitation) / 2         # [...] Scalar+
    return -negative_lagrangian * SpacetimePlane.dual() + ((SpacetimePlane.dual() & electromagnetic) ^ excitation)   # [...] SpacetimePoint- <- SpacetimePlane+


# --- gauged Skyrme sector -------------------------------------------------------------
def tet_edge_pairs(topology: Simplicial, edge_potential: Scalar) -> Scalar:
    """Oriented edge potentials assemble into the antisymmetric table of corner-to-corner potentials per tetrahedron."""
    tet_potentials = topology.oriented[3, 1] * edge_potential        # [6] Scalar+[T]
    return (tet_potentials[None, None, :] * pair_from_edge).sum(axis=-1)   # [4, 4] Scalar+[T]


def skyrme_potential_energy(
    geometry: MaxwellGeometry,
    pion_mass: float,
    field: Chiral,
    edge_potential: Scalar,
    charge: Rate,
) -> Scalar:
    """Corner-transported spatial currents give the finite-gauge-invariant static Skyrme energy on the three-sphere."""
    corners = geometry.topology.incidence[3, 0] * field              # [4] Chiral+[T]
    link = (-tet_edge_pairs(geometry.topology, edge_potential) * charge).exp()   # [4, 4] Chiral+[T]
    transported = link >> corners[None, :]                           # [4, 4] Chiral+[T]
    covariant = (geometry.tangent_coframe[None, :] * transported).sum(axis=1) * (geometry.centroid_scales / geometry.radius)   # [4] Odd+[T]
    samples = (core.quadrature * transported).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    current = (covariant * samples.reverse()).restrict[3] / length.squared()   # [4] SpatialCurrent+[T]
    density = -core.skyrme_lagrangian_density(current) + 2 * pion_mass ** 2 * (1 - samples.select[0] / length)   # [4] Scalar+[T]
    return (geometry.physical_volumes * density.mean(axis=0)).sites.sum()   # [] Scalar+


def skyrme_kinetic_energy(
    geometry: MaxwellGeometry,
    field: Chiral,
    rate: Rate,
    edge_potential: Scalar,
    charge: Rate,
) -> Scalar:
    """The timelike sector of the gauged spacetime Skyrme Lagrangian yields the gauge-invariant kinetic energy."""
    corners = geometry.topology.incidence[3, 0] * field              # [4] Chiral+[T]
    link = (-tet_edge_pairs(geometry.topology, edge_potential) * charge).exp()   # [4, 4] Chiral+[T]
    transported = link >> corners[None, :]                           # [4, 4] Chiral+[T]
    covariant = (geometry.tangent_coframe[None, :] * transported).sum(axis=1) * (geometry.centroid_scales / geometry.radius)   # [4] Odd+[T]
    corner_current = (covariant * corners.reverse()).restrict[3]     # [4] SpatialCurrent+[T]
    turning = geometry.topology.incidence[3, 0] * rate               # [4] Rate+[T]
    temporal = mv.t ^ turning                                        # [4] Current+[T]
    cross = temporal.anticommutator(corner_current).restrict[4]      # [4] Quadvector+[T]
    density = -(temporal & temporal.dual()) - (cross & cross.dual()) # [4] Scalar+[T]
    return (geometry.physical_volumes * density.mean(axis=0)).sites.sum()   # [] Scalar+


def skyrme_inertia(
    geometry: MaxwellGeometry,
    field: Chiral,
    edge_potential: Scalar,
    charge: Rate,
) -> core.Inertia:
    """Each vertex inertia map pulls the spacetime Skyrme response back across the gauged spatial currents."""
    corners = geometry.topology.incidence[3, 0] * field              # [4] Chiral+[T]
    link = (-tet_edge_pairs(geometry.topology, edge_potential) * charge).exp()   # [4, 4] Chiral+[T]
    transported = link >> corners[None, :]                           # [4, 4] Chiral+[T]
    covariant = (geometry.tangent_coframe[None, :] * transported).sum(axis=1) * (geometry.centroid_scales / geometry.radius)   # [4] Odd+[T]
    corner_current = (covariant * corners.reverse()).restrict[3]     # [4] SpatialCurrent+[T]
    cross = corner_current.commutator(Rate)                          # [4] (SpatialCurrent+ <- Rate+)[T]
    local = 2 * (Rate - corner_current.commutator(cross).cast(Rate)).dual()   # [4] (Momentum- <- Rate+)[T]
    return (geometry.topology.incidence[3, 0].adjugate() * (geometry.physical_volumes * local / 4)).sum(axis=0)   # (Momentum- <- Rate+)[V]


def isovector_charge_density(field: Chiral, canonical_momentum: Momentum, charge: Rate) -> Antiscalar:
    """Pairing the internal gauge generator with canonical momentum yields the Noether isovector charge density."""
    generator = charge - (field >> charge)                           # Rate+[V]
    return -(generator & canonical_momentum) * mv.scalar().dual()    # Antiscalar-[V]


def isospin_momentum(
    geometry: MaxwellGeometry,
    field: Chiral,
    edge_potential: Scalar,
    charge: Rate,
    target_isospin: float,
) -> tuple[Rate, Momentum]:
    """Rigid internal isorotation about the charge plane `ad / 2` carries the requested third component of isospin."""
    isospin_plane = 0.5 * mv.ad                                      # [] Rate+
    unit_rate = isospin_plane - (field >> isospin_plane)             # Rate+[V]
    mass = skyrme_inertia(geometry, field, edge_potential, charge)   # (Momentum- <- Rate+)[V]
    unit_momentum = mass(unit_rate)                                  # Momentum-[V]
    unit_isospin = -(unit_rate & unit_momentum).sites.sum()          # [] Scalar+
    omega = where(
        unit_isospin.abs() > 1e-12,
        target_isospin / where(unit_isospin.abs() > 1e-12, unit_isospin, mv.scalar()),
        0,
    )                                                                # [] Scalar+
    rate = omega * unit_rate                                         # Rate+[V]
    return rate, mass(rate)                                          # Rate+[V], Momentum-[V]


# --- topological baryon current and Callan-Witten coupling ----------------------------
def chiral_orientation(
    geometry: MaxwellGeometry,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Scalar:
    """Pairing each tetrahedron's oriented spacetime volume with the handed anomaly coupling gives its chiral weight."""
    return (geometry.cell_orientation.dual_inverse() ^ time_plane) & chiral_coupling   # Scalar+[T]


def spherical_baryon_charge(
    geometry: MaxwellGeometry,
    field: Chiral,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Antiscalar:
    """Integrating the signed chiral rotor volume over each tetrahedron supplies the vertex baryon charge density."""
    corners = geometry.topology.incidence[3, 0] * field              # [4] Chiral+[T]
    rotor_volume = core.oriented_volume(corners[0], corners[1], corners[2], corners[3])   # Scalar+[T]
    samples = (core.quadrature * corners[None, :]).sum(axis=1)       # [4] Chiral+[T]
    inverse_norm_fourth = (1 / samples.scalar_norm_squared().squared()).mean(axis=0)   # Scalar+[T]
    tet_weight = chiral_orientation(geometry, chiral_coupling, time_plane)   # Scalar+[T]
    solid_angle = tet_weight * rotor_volume * inverse_norm_fourth / (12 * np.pi ** 2)   # Scalar+[T]
    return (geometry.topology.incidence[3, 0].adjugate() * (solid_angle * mv.scalar().dual() / 4)).sum(axis=0)   # Antiscalar-[V]


def rotor_cross(first: Chiral, second: Chiral, third: Chiral) -> Chiral:
    """The four-dimensional rotor cross product pairs with any fourth rotor to give their oriented four-volume."""
    return (third * second.reverse() * first - first * second.reverse() * third) / 2   # [...] Chiral+


def baryon_face_flux(
    geometry: MaxwellGeometry,
    field: Chiral,
    rate: Rate,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Scalar:
    """Three-point midpoint quadrature integrates the signed chiral flux crossing each opposing tetrahedron face."""
    corners = geometry.topology.incidence[3, 0] * field              # [4] Chiral+[T]
    velocities = geometry.topology.incidence[3, 0] * (rate * field)  # [4] Chiral+[T]
    corner_a, corner_b, corner_c = corners[face_corners[0]], corners[face_corners[1]], corners[face_corners[2]]
    vel_a, vel_b, vel_c = velocities[face_corners[0]], velocities[face_corners[1]], velocities[face_corners[2]]
    face_cofactor = rotor_cross(corner_a, corner_b, corner_c)        # [4] Chiral+[T]
    wa, wb, wc = face_quadrature[:, 0, None], face_quadrature[:, 1, None], face_quadrature[:, 2, None]
    face_rotors = wa * corner_a[None, :] + wb * corner_b[None, :] + wc * corner_c[None, :]   # [3, 4] Chiral+[T]
    face_velocities = wa * vel_a[None, :] + wb * vel_b[None, :] + wc * vel_c[None, :]        # [3, 4] Chiral+[T]
    signed_rate = (face_velocities & face_cofactor[None, :].dual()).select[0]                # [3, 4] Scalar+[T]
    flux_sum = (face_weights[:, None] * signed_rate / face_rotors.scalar_norm_squared().squared()).sum(axis=0)   # [4] Scalar+[T]
    tet_weight = chiral_orientation(geometry, chiral_coupling, time_plane)   # Scalar+[T]
    return tet_weight * face_parity * flux_sum / (2 * np.pi ** 2)    # [4] Scalar+[T]


def baryon_edge_current(
    geometry: MaxwellGeometry,
    field: Chiral,
    rate: Rate,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Antiscalar:
    """Opposing face fluxes distribute onto tetrahedron edges to form the discrete topological baryon current."""
    face_flux = baryon_face_flux(geometry, field, rate, chiral_coupling, time_plane)   # [4] Scalar+[T]
    tails, heads = geometry.topology.corners[3, 1]
    local_current = ((face_flux[tails] - face_flux[heads]) / 12) * mv.scalar().dual()   # [6] Antiscalar-[T]
    return (geometry.topology.oriented[3, 1].adjugate() * local_current).sum(axis=0)    # Antiscalar-[E]


def spacetime_cw_action(
    geometry: MaxwellGeometry,
    field: Chiral,
    rate: Rate,
    vertex_potential: Scalar,
    edge_potential: Scalar,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Scalar:
    """Combining temporal scalar potential and spatial edge potential pairings forms the spacetime Callan-Witten action."""
    baryon_charge = spherical_baryon_charge(geometry, field, chiral_coupling, time_plane)   # Antiscalar-[V]
    baryon_current = baryon_edge_current(geometry, field, rate, chiral_coupling, time_plane)   # Antiscalar-[E]
    return -(vertex_potential & baryon_charge).sites.sum() + (edge_potential & baryon_current).sites.sum()   # [] Scalar+


def cw_momentum_shift(
    geometry: MaxwellGeometry,
    field: Chiral,
    edge_potential: Scalar,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Momentum:
    """Differentiating the Callan-Witten coupling with respect to turning rate yields the canonical momentum shift."""
    incidence = geometry.topology.incidence[3, 0]                    # [4] Scalar+[T <- V]
    corners = incidence * field                                      # [4] Chiral+[T]
    potential_sum = tet_edge_pairs(geometry.topology, edge_potential).sum(axis=1) / 12   # [4] Scalar+[T]
    tet_weight = chiral_orientation(geometry, chiral_coupling, time_plane)   # Scalar+[T]
    face_factor = potential_sum * tet_weight * face_parity / (2 * np.pi ** 2)   # [4] Scalar+[T]
    corner_a, corner_b, corner_c = corners[face_corners[0]], corners[face_corners[1]], corners[face_corners[2]]
    face_cofactor = rotor_cross(corner_a, corner_b, corner_c)        # [4] Chiral+[T]
    wa, wb, wc = face_quadrature[:, 0, None], face_quadrature[:, 1, None], face_quadrature[:, 2, None]
    face_rotors = wa * corner_a[None, :] + wb * corner_b[None, :] + wc * corner_c[None, :]   # [3, 4] Chiral+[T]
    quad_weight = face_factor[None, :] * face_weights[:, None] / face_rotors.scalar_norm_squared().squared()   # [3, 4] Scalar+[T]
    face_momenta = stack((
        (quad_weight * wa).sum(axis=0) * face_cofactor,
        (quad_weight * wb).sum(axis=0) * face_cofactor,
        (quad_weight * wc).sum(axis=0) * face_cofactor,
    ), axis=0)                                                       # [3, 4] Chiral+[T]
    local_momenta = (face_to_corner * face_momenta[None]).sum(axis=(1, 2))   # [4] Chiral+[T]
    return ((incidence.adjugate() * local_momenta).sum(axis=0) * field.reverse()).restrict[2].dual()   # Momentum-[V]


# --- energies, charge, and coupled DDGA Lie-midpoint time-stepping --------------------
def em_energy(
    geometry: MaxwellGeometry,
    edge_potential: Scalar,
    electric_momentum: Antiscalar,
    lumped: bool,
    n_iterations: int,
) -> tuple[Scalar, Scalar]:
    """Pairing the electric field with its momentum and the vector potential with magnetic stiffness yields field energies."""
    electric_edge = solve_electric_field(geometry, electric_momentum, lumped, n_iterations)   # Scalar+[E]
    electric_energy = (electric_edge & electric_momentum).sites.sum() / 2                     # [] Scalar+
    magnetic_energy = (edge_potential & geometry.magnetic_stiffness(edge_potential)).sites.sum() / 2   # [] Scalar+
    return electric_energy, magnetic_energy


def total_charge_density(
    geometry: MaxwellGeometry,
    field: Chiral,
    canonical_momentum: Momentum,
    charge: Rate,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
) -> Antiscalar:
    """Isovector Noether charge and topological baryon charge sum into the total Gell-Mann-Nishijima charge density."""
    return isovector_charge_density(field, canonical_momentum, charge) + spherical_baryon_charge(
        geometry, field, chiral_coupling, time_plane,
    )                                                                # Antiscalar-[V]


def total_energy(
    geometry: MaxwellGeometry,
    pion_mass: float,
    field: Chiral,
    canonical_momentum: Momentum,
    edge_potential: Scalar,
    electric_momentum: Antiscalar,
    charge: Rate,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
    lumped: bool,
    n_iterations: int,
) -> tuple[Scalar, Scalar, Scalar, Scalar]:
    """Kinetic, static Skyrme, electric, and magnetic energies sum to the gauge-invariant coupled Hamiltonian."""
    anomaly_momentum = cw_momentum_shift(geometry, field, edge_potential, chiral_coupling, time_plane)   # Momentum-[V]
    kinetic_momentum = canonical_momentum - anomaly_momentum         # Momentum-[V]
    mass = skyrme_inertia(geometry, field, edge_potential, charge)   # (Momentum- <- Rate+)[V]
    rate = mass.batch().solve(kinetic_momentum.batch()).field()      # Rate+[V]
    kinetic = (rate & kinetic_momentum).sites.sum() / 2              # [] Scalar+
    potential = skyrme_potential_energy(geometry, pion_mass, field, edge_potential, charge)   # [] Scalar+
    electric, magnetic = em_energy(geometry, edge_potential, electric_momentum, lumped, n_iterations)   # [] Scalar+, [] Scalar+
    return kinetic, potential, electric, magnetic


def coupled_rates(
    geometry: MaxwellGeometry,
    pion_mass: float,
    field: Chiral,
    canonical_momentum: Momentum,
    edge_potential: Scalar,
    electric_momentum: Antiscalar,
    charge: Rate,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
    lumped: bool,
    n_iterations: int,
) -> tuple[Rate, tuple[Momentum, Scalar, Antiscalar]]:
    """Euler-Lagrange equations determine the coupled time rates of the chiral field, momentum, potential, and electric momentum."""
    incidence = geometry.topology.incidence[3, 0]                    # [4] Scalar+[T <- V]
    corners = incidence * field                                      # [4] Chiral+[T]
    potential_pairs = tet_edge_pairs(geometry.topology, edge_potential)   # [4, 4] Scalar+[T]

    # Precompute face geometry and quadrature weights once for both momentum shift and Callan-Witten torque/current.
    potential_sum = potential_pairs.sum(axis=1) / 12                 # [4] Scalar+[T]
    tet_weight = chiral_orientation(geometry, chiral_coupling, time_plane)   # Scalar+[T]
    face_factor = potential_sum * tet_weight * face_parity / (2 * np.pi ** 2)   # [4] Scalar+[T]
    corner_a, corner_b, corner_c = corners[face_corners[0]], corners[face_corners[1]], corners[face_corners[2]]
    face_cofactor = rotor_cross(corner_a, corner_b, corner_c)        # [4] Chiral+[T]
    wa, wb, wc = face_quadrature[:, 0, None], face_quadrature[:, 1, None], face_quadrature[:, 2, None]
    face_rotors = wa * corner_a[None, :] + wb * corner_b[None, :] + wc * corner_c[None, :]   # [3, 4] Chiral+[T]
    inverse_norm_sq = 1 / face_rotors.scalar_norm_squared()          # [3, 4] Scalar+[T]
    inverse_norm_fourth = inverse_norm_sq * inverse_norm_sq          # [3, 4] Scalar+[T]
    quad_weight = face_factor[None, :] * face_weights[:, None] * inverse_norm_fourth   # [3, 4] Scalar+[T]
    face_momenta = stack((
        (quad_weight * wa).sum(axis=0) * face_cofactor,
        (quad_weight * wb).sum(axis=0) * face_cofactor,
        (quad_weight * wc).sum(axis=0) * face_cofactor,
    ), axis=0)                                                       # [3, 4] Chiral+[T]
    local_momenta = (face_to_corner * face_momenta[None]).sum(axis=(1, 2))   # [4] Chiral+[T]
    anomaly_momentum = ((incidence.adjugate() * local_momenta).sum(axis=0) * field.reverse()).restrict[2].dual()   # Momentum-[V]
    kinetic_momentum = canonical_momentum - anomaly_momentum         # Momentum-[V]

    # Single corner-transport pass shared by vertex inertia, Skyrme torque, and minimal-U(1) edge current.
    link = (-potential_pairs * charge).exp()                         # [4, 4] Chiral+[T]
    transported = link >> corners[None, :]                           # [4, 4] Chiral+[T]
    scale = geometry.centroid_scales / geometry.radius               # Scalar+[T]
    covariant = (geometry.tangent_coframe[None, :] * transported).sum(axis=1) * scale   # [4] Odd+[T]
    samples = (core.quadrature * transported).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    inverse_length_sq = 1 / length.squared()                         # [4] Scalar+[T]
    corner_current = (covariant * corners.reverse()).restrict[3]     # [4] SpatialCurrent+[T]
    interior_current = (covariant * samples.reverse()).restrict[3] * inverse_length_sq   # [4] SpatialCurrent+[T]

    cross_map = corner_current.commutator(Rate)                      # [4] (SpatialCurrent+ <- Rate+)[T]
    local_mass = 2 * (Rate - corner_current.commutator(cross_map).cast(Rate)).dual()   # [4] (Momentum- <- Rate+)[T]
    mass = (incidence.adjugate() * (geometry.physical_volumes * local_mass / 4)).sum(axis=0)   # (Momentum- <- Rate+)[V]
    rate = mass.batch().solve(kinetic_momentum.batch()).field()      # Rate+[V]

    turning = incidence * rate                                       # [4] Rate+[T]
    kinetic_response = 2 * turning.commutator(corner_current.commutator(turning))   # [4] SpatialCurrent+[T]
    potential_response = core.skyrme_response(interior_current)      # [4] SpatialCurrent+[T]

    cell_weight = geometry.physical_volumes / 4                      # Scalar+[T]
    covariant_pull = cell_weight * (kinetic_response * corners + inverse_length_sq * potential_response * samples)   # [4] Odd+[T]
    kinetic_corners = cell_weight * (kinetic_response.reverse() * covariant).cast(Chiral)   # [4] Chiral+[T]
    sample_pull = cell_weight * (
        inverse_length_sq * (potential_response.reverse() * covariant).cast(Chiral)
        - 2 * samples * (interior_current & potential_response.dual()) * inverse_length_sq
        + 2 * pion_mass ** 2 * (1 / length - samples * samples.select[0] / length ** 3)
    )                                                                # [4] Chiral+[T]
    transport_pull = (geometry.tangent_coframe[None, :] | covariant_pull[:, None]) * scale + core.quadrature * sample_pull[:, None]   # [4, 4] Chiral+[T]
    corner_pull = (link.reverse() >> transport_pull).sum(axis=0) + kinetic_corners   # [4] Chiral+[T]
    vertex_pull = (incidence.adjugate() * corner_pull).sum(axis=0)   # Chiral+[V]
    skyrme_torque = (vertex_pull * field.reverse()).restrict[2].dual()   # Momentum-[V]

    # Differentiating the link rotor with respect to `potential_pairs` yields the exact minimal-U(1) Noether edge current.
    link_derivative = -2 * charge.commutator(transported)            # [4, 4] Chiral+[T]
    pair_current = link_derivative.reverse().scalar_product(transport_pull)   # [4, 4] Scalar+[T]
    local_minimal = (pair_current[:, :, None] * pair_from_edge).sum(axis=(0, 1)) * mv.scalar().dual()   # [6] Antiscalar-[T]
    minimal_current = (geometry.topology.oriented[3, 1].adjugate() * local_minimal).sum(axis=0)   # Antiscalar-[E]

    # Finish Callan-Witten variational torque and baryon edge current using the already-computed face geometry.
    velocities = turning * corners                                   # [4] Chiral+[T]
    rate_a, rate_b, rate_c = turning[face_corners[0]], turning[face_corners[1]], turning[face_corners[2]]
    vel_a, vel_b, vel_c = velocities[face_corners[0]], velocities[face_corners[1]], velocities[face_corners[2]]
    face_velocities = wa * vel_a[None, :] + wb * vel_b[None, :] + wc * vel_c[None, :]   # [3, 4] Chiral+[T]
    signed_rate = (face_velocities & face_cofactor[None, :].dual()).select[0]           # [3, 4] Scalar+[T]
    norm_pullback = (-4 * quad_weight * signed_rate * inverse_norm_sq) * face_rotors    # [3, 4] Chiral+[T]
    face_forces = stack((
        ((quad_weight * wa) * (rate_a.reverse() * face_cofactor)[None, :] - quad_weight * rotor_cross(face_velocities, corner_b[None, :], corner_c[None, :]) + wa * norm_pullback).sum(axis=0),
        ((quad_weight * wb) * (rate_b.reverse() * face_cofactor)[None, :] + quad_weight * rotor_cross(face_velocities, corner_a[None, :], corner_c[None, :]) + wb * norm_pullback).sum(axis=0),
        ((quad_weight * wc) * (rate_c.reverse() * face_cofactor)[None, :] - quad_weight * rotor_cross(face_velocities, corner_a[None, :], corner_b[None, :]) + wc * norm_pullback).sum(axis=0),
    ), axis=0)                                                       # [3, 4] Chiral+[T]
    local_forces = (face_to_corner * face_forces[None]).sum(axis=(1, 2))   # [4] Chiral+[T]
    anomaly_torque = ((incidence.adjugate() * local_forces).sum(axis=0) * field.reverse()).restrict[2].dual()   # Momentum-[V]

    flux_sum = (face_weights[:, None] * signed_rate * inverse_norm_fourth).sum(axis=0)   # [4] Scalar+[T]
    face_flux = tet_weight * face_parity * flux_sum / (2 * np.pi ** 2)   # [4] Scalar+[T]
    tails, heads = geometry.topology.corners[3, 1]
    local_baryon = ((face_flux[tails] - face_flux[heads]) / 12) * mv.scalar().dual()   # [6] Antiscalar-[T]
    baryon_current = (geometry.topology.oriented[3, 1].adjugate() * local_baryon).sum(axis=0)   # Antiscalar-[E]

    momentum_rate = skyrme_torque + anomaly_torque + 2 * rate.commutator(canonical_momentum)   # Momentum-[V]
    electric_edge = solve_electric_field(geometry, electric_momentum, lumped, n_iterations)    # Scalar+[E]
    electric_momentum_rate = geometry.magnetic_stiffness(edge_potential) - (minimal_current + baryon_current)   # Antiscalar-[E]
    return rate, (momentum_rate, -electric_edge, electric_momentum_rate)


def advance_coupled(
    geometry: MaxwellGeometry,
    pion_mass: float,
    field: Chiral,
    canonical_momentum: Momentum,
    edge_potential: Scalar,
    electric_momentum: Antiscalar,
    step_time: float,
    n_substeps: int,
    charge: Rate,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
    lumped: bool,
    n_iterations: int,
) -> tuple[Chiral, Momentum, Scalar, Antiscalar]:
    """Iterated implicit Lie-midpoint substeps advance the coupled Skyrme-Maxwell state by one frame."""
    def rates(current_field: Chiral, linear_state: tuple[Momentum, Scalar, Antiscalar]):
        current_momentum, current_potential, current_electric = linear_state
        return coupled_rates(
            geometry, pion_mass, current_field, current_momentum, current_potential, current_electric,
            charge, chiral_coupling, time_plane, lumped, n_iterations,
        )

    def body(_, state):
        current_field, linear_state = state
        return left_lie_midpoint_step(current_field, linear_state, rates, step_time)

    next_field, (next_momentum, next_potential, next_electric) = jax.lax.fori_loop(
        0, n_substeps, body, (field.normalized(), (canonical_momentum, edge_potential, electric_momentum)),
    )
    return next_field, next_momentum, next_potential, next_electric


def coupled_dynamics(
    geometry: MaxwellGeometry,
    pion_mass: float,
    field: Chiral,
    canonical_momentum: Momentum,
    edge_potential: Scalar,
    electric_momentum: Antiscalar,
    step_time: float,
    n_substeps: int,
    n_frames: int,
    charge: Rate,
    chiral_coupling: SpacetimeHanded,
    time_plane: SpacetimePlane,
    lumped: bool,
    n_iterations: int,
) -> Iterator[tuple[Chiral, Momentum, Scalar, Antiscalar]]:
    """Yields coupled Skyrme-Maxwell states across `n_frames` frames under implicit Lie-midpoint stepping."""
    step_frame = jax.jit(lambda cur_f, cur_p, cur_a, cur_pi: advance_coupled(
        geometry, pion_mass, cur_f, cur_p, cur_a, cur_pi, step_time, n_substeps,
        charge, chiral_coupling, time_plane, lumped, n_iterations,
    ))
    state = (field.normalized(), canonical_momentum, edge_potential, electric_momentum)
    yield state
    for _ in range(n_frames - 1):
        state = jax.block_until_ready(step_frame(*state))
        yield state


def electric_magnetic_densities(
    geometry: MaxwellGeometry,
    edge_potential: Scalar,
    electric_momentum: Antiscalar,
    lumped: bool,
    n_iterations: int,
) -> tuple[Scalar, Scalar]:
    """Volume-weighted averages onto vertices read temporal electric and spatial magnetic energy densities of the spacetime field."""
    electric_edge = solve_electric_field(geometry, electric_momentum, lumped, n_iterations)   # Scalar+[E]
    electric = geometry.electric_map(electric_edge)                  # Field+[T]
    magnetic = geometry.magnetic_map(edge_potential)                 # Field+[T]
    electric_cell = -(electric & electric.dual()) / 2                # Scalar+[T]
    magnetic_cell = (magnetic & magnetic.dual()) / 2                 # Scalar+[T]
    incidence = geometry.topology.incidence[3, 0]                    # [4] Scalar+[T <- V]
    vertex_volumes = (incidence.adjugate() * (geometry.physical_volumes / 4)).sum(axis=0)   # Scalar+[V]
    electric_vertex = (incidence.adjugate() * (geometry.physical_volumes * electric_cell / 4)).sum(axis=0) / vertex_volumes   # Scalar+[V]
    magnetic_vertex = (incidence.adjugate() * (geometry.physical_volumes * magnetic_cell / 4)).sum(axis=0) / vertex_volumes   # Scalar+[V]
    return electric_vertex, magnetic_vertex
