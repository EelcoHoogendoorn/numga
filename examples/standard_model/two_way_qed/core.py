"""This module models two-way coupled simplicial electron fields and discrete spacetime Maxwell fields
in the six-dimensional real geometric algebra `x+ y+ z+ t- s+ a+`.

Spacetime `x+ y+ z+ t-` carries flat two-dimensional and three-dimensional simplicial geometry together
with an electromagnetic bivector `photon = electric + magnetic`, where both the temporal electric part
and the spatial magnetic part are extrinsic spacetime bivectors. Pulling back the spacetime vacuum
duality `photon & photon.dual()` across simplicial edge bases builds consistent electric mass and
magnetic stiffness obeying `magnetic_stiffness(d0_interior) == 0`, so discrete Ampère–Maxwell
evolution preserves Gauss's law on every interior vertex directly from the local Noether current
after a single initial electrostatic solve.

The orthogonal internal plane `s+ a+` supplies the real electric-phase plane `sa`, whose commutator
turns intrinsic two-component electron states and whose rotors transport graded cochains across
shifted coboundary blocks. Because the variational derivative of the electron energy with respect to
the edge potential equals the exact discrete Noether current, symplectic Strang splitting conserves
total electron and photon energy in closed cavities, drives dipole emission damping from `1s + 2p`
toward `1s` when an outer boundary sponge absorbs outgoing fields, deflects mutually coupled
two-electron pulses into repulsion or opposite-charge attraction, and captures self-consistent
two-electron helium screening and correlated energy exchange.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import eigsh

from numga import Algebra, NumpyContext, stack
from numga.chains import ChainMap, MultiChain
from numga.sparse import SparseExtensor, spdiag
from numga.topology import Simplicial

# --- algebra setup
# Unified six-dimensional real electron slice: spacetime `x+y+z+t-` joined with mass and phase `s+a+`.
space = Algebra("x+y+z+")
internal = Algebra("s+a+")
ga = Algebra("x+y+z+t-s+a+")
ctx = NumpyContext(ga)
mv = ctx.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Antiscalar = ga.gatype.antiscalar()                                           # Antiscalar-
Plane = ga.gatype.vector().derive.within(space)                               # Vector+
Point = Plane.derive.dual                                                     # Antivector-
ChargeReadout = ga.gatype.vector().derive.within(internal)                    # Vector+
Electron = ChargeReadout.derive.dual                                          # Antivector-
ElectronTransport = ga.gatype((Electron, Electron))

spatial_planes = stack((mv.x, mv.y, mv.z))                                    # [3] Plane+
# Skew-adjoint electric phase generator satisfying `phase_turn(phase_turn(e)) == -e`.
phase_turn = mv.sa.commutator(Electron)                                       # [] Electron- <- Electron-
# Single reference phase direction in `s+a+` rotated by rotors in `sa` (including quarter turns).
phase_direction = mv.s.dual()                                                 # [] Electron-
quarter_turn = (mv.sa * (0.25 * np.pi)).exp()                                 # [] Rotor+

# Quadratic-exact symmetric interior quadrature weights for triangles (2D) and tetrahedra (3D).
quadrature_2d = np.eye(3) / 2.0 + 1.0 / 6.0                                   # [3, 3]
quadrature_3d = np.eye(4) / np.sqrt(5.0) + (1.0 - 1.0 / np.sqrt(5.0)) / 4.0   # [4, 4]


@dataclass(frozen=True)
class SimplicialDomain:
    """An oriented flat two-dimensional or three-dimensional simplicial topology in `x+ y+ z+ t- s+ a+`
    holds vertex positions, simplex gradients, cell measures, and barycentric Hodge weights."""

    topology: Simplicial
    n_dim: int
    vertices: Point                                                           # Point-[N[0]]
    gradients: Plane                                                          # [n_dim + 1] Plane+[N[-1]]
    cell_measure: Scalar                                                      # Scalar+[N[-1]]
    hodge: MultiChain
    hodge_map: ChainMap
    hodge_inverse: ChainMap
    radius: float
    center_index: int

    @property
    def n_elements(self) -> tuple[int, ...]:
        """The simplex counts give the number of cells at each grade of this topology."""
        return self.topology.n_elements


@dataclass(frozen=True)
class MaxwellOperators:
    """The discrete spacetime Maxwell operators on a grounded-rim simplicial topology pull back
    the vacuum duality `photon & photon.dual()`."""

    magnetic_operator: SparseExtensor                                         # (Field+ <- Scalar+)[N[-1] <- N[1]]
    electric_operator: SparseExtensor                                         # (Field+ <- Scalar+)[N[-1] <- N[1]]
    vertex_embed: SparseExtensor                                              # (Scalar+ <- Scalar+)[N[0] <- V_interior]
    edge_embed: SparseExtensor                                                # (Scalar+ <- Scalar+)[N[1] <- E_interior]
    edge_select: SparseExtensor                                               # (Scalar+ <- Scalar+)[E_interior <- N[1]]
    d0_interior: SparseExtensor                                               # (Scalar+ <- Scalar+)[E_interior <- V_interior]
    magnetic_stiffness: SparseExtensor                                        # (Antiscalar- <- Scalar+)[E_interior <- E_interior]
    electric_mass: SparseExtensor                                             # (Antiscalar- <- Scalar+)[E_interior <- E_interior]
    laplacian: SparseExtensor                                                 # (Antiscalar- <- Scalar+)[V_interior <- V_interior]
    cells: Scalar                                                             # Scalar+[N[0]]


@dataclass(frozen=True)
class ElectronOperators:
    """The gauged simplicial electron operators act on real electron cochains through spatial edge
    transport rotors in `s+ a+`."""

    dirac_plus: ChainMap
    dirac_minus: ChainMap
    hodge_map: ChainMap
    edge_transport: ElectronTransport                                         # [N[1]] Electron- <- Electron-


@dataclass(frozen=True)
class AtomicShells:
    """The atomic shells hold the nodeless `1s` ground mode and the axis-aligned `2p` dipole
    multiplet of an atomic well."""

    energy_1s: Scalar                                                         # [] Scalar+
    energies_2p: Scalar                                                       # [...] Scalar+
    energy_2p: Scalar                                                         # [] Scalar+
    mode_1s: MultiChain
    modes_2p: tuple[MultiChain, ...]


@dataclass(frozen=True)
class HeliumGroundState:
    """The helium ground state holds the self-consistent two-electron Hartree–Maxwell state beside
    the unscreened `He+` baseline, mutual electrostatic field, and effective nuclear charge."""

    energy_unscreened: Scalar                                                 # [] Scalar+
    energy_screened: Scalar                                                   # [] Scalar+
    mode_unscreened: MultiChain
    mode_screened: MultiChain
    rms_radius_unscreened: Scalar                                             # [] Scalar+
    rms_radius_screened: Scalar                                               # [] Scalar+
    effective_charge: Scalar                                                  # [] Scalar+
    mutual_energy: Scalar                                                     # [] Scalar+
    potential_other: Scalar                                                   # Scalar+[N[0]]
    electric_momentum_other: Antiscalar                                       # Antiscalar-[E_interior]
    electric_field_other: Scalar                                              # Scalar+[E_interior]
    probability_unscreened: Scalar                                            # Scalar+[N[0]]
    probability_screened: Scalar                                              # Scalar+[N[0]]
    spatial_half: MultiChain
    temporal_half: MultiChain


# --- plumbing
def solve_chain_eigh(
    operator: ChainMap,
    mass_map: ChainMap,
    template: MultiChain,
    shift: float,
    n_modes: int,
) -> tuple[Scalar, MultiChain]:
    """The lowest `mass_map`-orthonormal eigenmodes of a symmetric scalar `ChainMap` near `shift`
    solve the generalized eigenproblem."""
    counts = tuple(len(template[grade].batch()) for grade in range(len(template)))
    unit = mv.scalar()                                                        # [] Scalar+

    def to_csc(chain_map: ChainMap):
        n_grades = len(counts)
        grid = [[None] * n_grades for _ in range(n_grades)]
        for grade, count in enumerate(counts):
            grid[grade][grade] = coo_matrix((count, count))
        for (dst, src), block in chain_map.blocks.items():
            entries = (block.cells(unit) & unit).to_array() if isinstance(block, SparseExtensor) else block.cells
            grid[dst][src] = coo_matrix(
                (np.asarray(entries, dtype=float).ravel(), (block.rows, block.columns)),
                shape=block.shape,
            )
        return bmat(grid, format="csc")

    values, vectors = eigsh(to_csc(operator), k=n_modes, M=to_csc(mass_map), sigma=shift)
    order = np.argsort(values)
    eigenvalues = mv.scalar(values[order, None])                              # [n_modes] Scalar+
    return eigenvalues, template.unpack(vectors[:, order].T)


# --- math
def barycentric_hodge_weights(
    topology: Simplicial,
    vertices: Point,
    cell_measure: Scalar,
    n_dim: int,
) -> MultiChain:
    """The barycentric Hodge weights measure the dual-to-primal cell ratio across every simplex
    grade of a flat two-dimensional or three-dimensional simplicial topology."""
    edge_steps = topology.d[0] * vertices                                     # Point-[N[1]]
    edge_length = edge_steps.antinorm()                                       # Scalar+[N[1]]
    corners = topology.incidence[n_dim, 0] * vertices                         # [n_dim + 1] Point-[N[-1]]
    barycenter = corners.mean(axis=0)                                         # Point-[N[-1]]

    # Each vertex's dual cell sums an equal share of every incident top simplex's measure.
    weight_0 = (topology.incidence[n_dim, 0].adjugate() * (cell_measure / (n_dim + 1))).sum(axis=0)  # Scalar+[N[0]]

    if n_dim == 2:
        edge_midpoints = corners[topology.corners[2, 1]].mean(axis=0)         # [3] Point-[F]
        dual_leg = (barycenter[None] - edge_midpoints).antinorm()             # [3] Scalar+[F]
        weight_1 = (topology.incidence[2, 1].adjugate() * dual_leg).sum(axis=0) / edge_length   # Scalar+[E]
        weight_2 = 1 / cell_measure                                           # Scalar+[F]
        return MultiChain(weight_0, weight_1, weight_2)

    face_sides = topology.boundary[2, 1] * edge_steps                         # [3] Point-[F]
    face_area = (face_sides[0] & face_sides[1]).antinorm() / 2.0              # Scalar+[F]
    face_centroids = corners[topology.corners[3, 2]].mean(axis=0)             # [4] Point-[T]
    face_dual_leg = (barycenter[None] - face_centroids).antinorm()            # [4] Scalar+[T]
    weight_2 = (topology.incidence[3, 2].adjugate() * face_dual_leg).sum(axis=0) / face_area   # Scalar+[F]

    edge_midpoints = corners[topology.corners[3, 1]].mean(axis=0)             # [6] Point-[T]
    opposite_faces = topology.complements[3, 1]
    first_triangle = ((face_centroids[opposite_faces[0]] - edge_midpoints)
                      & (barycenter[None] - edge_midpoints)).antinorm() / 2.0  # [6] Scalar+[T]
    second_triangle = ((face_centroids[opposite_faces[1]] - edge_midpoints)
                       & (barycenter[None] - edge_midpoints)).antinorm() / 2.0  # [6] Scalar+[T]
    weight_1 = (topology.incidence[3, 1].adjugate() * (first_triangle + second_triangle)).sum(axis=0) / edge_length  # Scalar+[E]
    weight_3 = 1 / cell_measure                                               # Scalar+[T]
    return MultiChain(weight_0, weight_1, weight_2, weight_3)


def simplicial_domain(
    topology: Simplicial,
    coordinates: np.ndarray,
    radius: float,
) -> SimplicialDomain:
    """The simplicial domain packages vertex positions, simplex gradients, cell measures, and
    barycentric Hodge weights in `x+ y+ z+ t- s+ a+`."""
    n_dim = coordinates.shape[-1]
    coords_3d = np.zeros((len(coordinates), 3), dtype=float)
    coords_3d[:, :n_dim] = coordinates
    vertices = mv(Plane, coords_3d).dual().field()                            # Point-[N[0]]

    corners = topology.incidence[n_dim, 0] * vertices                         # [n_dim + 1] Point-[N[-1]]
    facing = topology.off[n_dim, 0] * vertices                                # [n_dim, n_dim + 1] Point-[N[-1]]
    step_in = corners - facing[0]                                             # [n_dim + 1] Point-[N[-1]]

    if n_dim == 2:
        unread = mv.ztsa.dual()                                               # [] Bivector-
        opposite_span = (facing[1] - facing[0]) & unread                      # [3] Vector-[F]
        gradients = (opposite_span / (opposite_span & step_in)).cast(Plane)   # [3] Plane+[F]
        cell_measure = ((facing[1, 0] - facing[0, 0]) & step_in[0]).antinorm() / 2.0  # Scalar+[F]
    else:
        unread = mv.tsa.dual()                                                # [] Trivector-
        opposite_face = (facing[1] - facing[0]) & (facing[2] - facing[0])     # [4] Antibivector-[T]
        opposite_span = opposite_face & unread                                # [4] Vector-[T]
        gradients = (opposite_span / (opposite_span & step_in)).cast(Plane)   # [4] Plane+[T]
        cell_measure = (opposite_face[0] & step_in[0]).antinorm() / 6.0       # Scalar+[T]

    hodge = barycentric_hodge_weights(topology, vertices, cell_measure, n_dim)
    # Positive-definite Hodge duality maps between intrinsic `Electron-` and extrinsic `ChargeReadout+`.
    hodge_map = ChainMap.diagonal(hodge * Electron.dual_inverse())
    hodge_inverse = ChainMap.diagonal((1 / hodge) * ChargeReadout.dual())
    center_index = int(vertices.antinorm().batch().argmin())
    return SimplicialDomain(
        topology=topology,
        n_dim=n_dim,
        vertices=vertices,
        gradients=gradients,
        cell_measure=cell_measure,
        hodge=hodge,
        hodge_map=hodge_map,
        hodge_inverse=hodge_inverse,
        radius=radius,
        center_index=center_index,
    )


def project_cell_scalar_to_vertices(domain: SimplicialDomain, cell_scalar: Scalar) -> Scalar:
    """The vertex projection averages a top-simplex scalar field onto vertices weighted by cell measure."""
    incidence = domain.topology.incidence[domain.n_dim, 0]
    cells = domain.hodge[0]                                                   # Scalar+[N[0]]
    return (incidence.adjugate() * (domain.cell_measure * cell_scalar / (domain.n_dim + 1))).sum(axis=0) / cells


def maxwell_operators(domain: SimplicialDomain) -> MaxwellOperators:
    """The discrete spacetime Maxwell operators pull back the vacuum duality `photon & photon.dual()`
    on a grounded-rim simplicial domain so `magnetic_stiffness(d0_interior) == 0`."""
    topology = domain.topology
    n_dim = domain.n_dim
    gradients = domain.gradients                                              # [n_dim + 1] Plane+[N[-1]]
    cell_measure = domain.cell_measure                                        # Scalar+[N[-1]]
    quadrature = quadrature_2d if n_dim == 2 else quadrature_3d
    n_quad = len(quadrature)

    tails, heads = topology.corners[n_dim, 1]
    # Whitney spatial potential planes wedged with `mv.t` form the temporal electric bivector basis
    # (from `-(mv.t * d_t) ^ potential`), while wedge curls of gradients form the spatial magnetic basis.
    edge_planes_quad = quadrature[:, tails] * gradients[None, heads] - quadrature[:, heads] * gradients[None, tails]  # [n_quad, ...] Plane+[N[-1]]
    edge_planes_center = (gradients[heads] - gradients[tails]) / (n_dim + 1)  # [...] Plane+[N[-1]]
    edge_temporal_quad = edge_planes_quad ^ mv.t                              # [n_quad, ...] Field+[N[-1]]
    edge_temporal_center = edge_planes_center ^ mv.t                          # [...] Field+[N[-1]]
    edge_magnetic = 2.0 * (gradients[tails] ^ gradients[heads])               # [...] Field+[N[-1]]

    oriented = topology.oriented[n_dim, 1]
    magnetic_operator = (spdiag(edge_magnetic * Scalar) * oriented).sum(axis=0)         # (Field+ <- Scalar+)[N[-1] <- N[1]]
    electric_operator = (spdiag(edge_temporal_center * Scalar) * oriented).sum(axis=0)  # (Field+ <- Scalar+)[N[-1] <- N[1]]

    # Temporal bivectors square negatively under `photon & photon.dual()`, so `-` yields positive electric mass.
    local_magnetic = cell_measure * (edge_magnetic[:, None] & edge_magnetic[None, :].dual())  # [..., ...] Scalar+[N[-1]]
    local_electric = -(
        (cell_measure / n_quad) * (edge_temporal_quad[:, :, None] & edge_temporal_quad[:, None, :].dual())
    ).sum(axis=0)                                                             # [..., ...] Scalar+[N[-1]]
    magnetic_stiffness_full = (
        oriented[:, None].adjugate() * spdiag(local_magnetic * Scalar.dual()) * oriented[None, :]
    ).sum(axis=0).sum(axis=0)                                                 # (Antiscalar- <- Scalar+)[N[1] <- N[1]]
    electric_mass_full = (
        oriented[:, None].adjugate() * spdiag(local_electric * Scalar.dual()) * oriented[None, :]
    ).sum(axis=0).sum(axis=0)                                                 # (Antiscalar- <- Scalar+)[N[1] <- N[1]]

    vertex_embed = topology.reading(topology.interior[0], 0).adjugate() * Scalar        # (Scalar+ <- Scalar+)[N[0] <- V_interior]
    edge_select = topology.reading(topology.interior[1], 1) * Scalar                    # (Scalar+ <- Scalar+)[E_interior <- N[1]]
    edge_embed = topology.reading(topology.interior[1], 1).adjugate() * Scalar          # (Scalar+ <- Scalar+)[N[1] <- E_interior]
    d0 = topology.d[0] * Scalar                                                         # (Scalar+ <- Scalar+)[N[1] <- N[0]]
    d0_interior = edge_select(d0(vertex_embed))                                         # (Scalar+ <- Scalar+)[E_interior <- V_interior]
    magnetic_stiffness = edge_embed.adjugate()(magnetic_stiffness_full(edge_embed))     # (Antiscalar- <- Scalar+)[E_interior <- E_interior]
    electric_mass = edge_embed.adjugate()(electric_mass_full(edge_embed))               # (Antiscalar- <- Scalar+)[E_interior <- E_interior]
    laplacian = d0_interior.adjugate()(electric_mass(d0_interior))                      # (Antiscalar- <- Scalar+)[V_interior <- V_interior]

    return MaxwellOperators(
        magnetic_operator=magnetic_operator,
        electric_operator=electric_operator,
        vertex_embed=vertex_embed,
        edge_embed=edge_embed,
        edge_select=edge_select,
        d0_interior=d0_interior,
        magnetic_stiffness=magnetic_stiffness,
        electric_mass=electric_mass,
        laplacian=laplacian,
        cells=domain.hodge[0],
    )


def solve_electrostatic(
    maxwell: MaxwellOperators,
    charge_density: Antiscalar,
) -> tuple[Scalar, Antiscalar, Scalar]:
    """The electrostatic solution gives the grounded-rim scalar potential, canonical electric
    momentum, and interior edge electric field satisfying discrete Gauss's law."""
    charge_interior = maxwell.vertex_embed.adjugate()(charge_density)         # Antiscalar-[V_interior]
    potential_interior = maxwell.laplacian.solve(charge_interior)             # Scalar+[V_interior]
    scalar_potential = maxwell.vertex_embed(potential_interior)               # Scalar+[N[0]]
    electric_field = -maxwell.d0_interior(potential_interior)                 # Scalar+[E_interior]
    electric_momentum = maxwell.electric_mass(electric_field)                 # Antiscalar-[E_interior]
    return scalar_potential, electric_momentum, electric_field


def project_transverse_momentum(maxwell: MaxwellOperators, electric_momentum: Antiscalar) -> Antiscalar:
    """The transverse projection removes the longitudinal gradient component from an interior edge
    electric momentum."""
    divergence = maxwell.d0_interior.adjugate()(electric_momentum)            # Antiscalar-[V_interior]
    gauge_potential = maxwell.laplacian.solve(divergence)                     # Scalar+[V_interior]
    return electric_momentum - maxwell.electric_mass(maxwell.d0_interior(gauge_potential))  # Antiscalar-[E_interior]


def gauss_residual(
    maxwell: MaxwellOperators,
    electric_momentum: Antiscalar,
    charge_density: Antiscalar,
) -> Antiscalar:
    """The discrete Gauss residual measures the mismatch between the interior electric momentum
    divergence and the interior vertex charge density."""
    charge_interior = maxwell.vertex_embed.adjugate()(charge_density)         # Antiscalar-[V_interior]
    return -maxwell.d0_interior.adjugate()(electric_momentum) - charge_interior  # Antiscalar-[V_interior]


def maxwell_energies(
    maxwell: MaxwellOperators,
    vector_potential: Scalar,
    electric_momentum: Antiscalar,
) -> tuple[Scalar, Scalar]:
    """The electric and magnetic field energies equal half the complementary pairings of interior
    edge fields with canonical electric momentum and magnetic stiffness."""
    electric_field = maxwell.electric_mass.solve(electric_momentum)           # Scalar+[E_interior]
    electric_energy = (electric_field & electric_momentum).sites.sum() / 2.0  # [] Scalar+
    magnetic_energy = (vector_potential & maxwell.magnetic_stiffness(vector_potential)).sites.sum() / 2.0  # [] Scalar+
    return electric_energy, magnetic_energy


def mutual_maxwell_energy(
    maxwell: MaxwellOperators,
    potential_1: Scalar,
    momentum_1: Antiscalar,
    potential_2: Scalar,
    momentum_2: Antiscalar,
) -> Scalar:
    """The mutual electromagnetic energy pairs the electric and magnetic fields of two distinct electrons."""
    electric_1 = maxwell.electric_mass.solve(momentum_1)                      # Scalar+[E_interior]
    electric_cross = (electric_1 & momentum_2).sites.sum()                    # [] Scalar+
    magnetic_cross = (potential_1 & maxwell.magnetic_stiffness(potential_2)).sites.sum()  # [] Scalar+
    return electric_cross + magnetic_cross                                    # [] Scalar+


def field_energy_densities(
    domain: SimplicialDomain,
    maxwell: MaxwellOperators,
    vector_potential: Scalar,
    electric_momentum: Antiscalar,
) -> tuple[Scalar, Scalar]:
    """The field energy densities project the temporal electric and spatial magnetic energy
    densities of the spacetime photon bivector onto vertices."""
    electric_full = maxwell.edge_embed(maxwell.electric_mass.solve(electric_momentum))  # Scalar+[N[1]]
    potential_full = maxwell.edge_embed(vector_potential)                     # Scalar+[N[1]]
    electric_field = maxwell.electric_operator(electric_full)                 # Field+[N[-1]]
    magnetic_field = maxwell.magnetic_operator(potential_full)                # Field+[N[-1]]
    electric_density = -(electric_field & electric_field.dual()) / 2.0        # Scalar+[N[-1]]
    magnetic_density = (magnetic_field & magnetic_field.dual()) / 2.0         # Scalar+[N[-1]]
    return (
        project_cell_scalar_to_vertices(domain, electric_density),
        project_cell_scalar_to_vertices(domain, magnetic_density),
    )


def magnetic_xy_component(
    domain: SimplicialDomain,
    maxwell: MaxwellOperators,
    vector_potential: Scalar,
) -> Scalar:
    """The vertex magnetic readout projects the `xy` component of the spatial magnetic bivector onto vertices."""
    potential_full = maxwell.edge_embed(vector_potential)                     # Scalar+[N[1]]
    magnetic_xy_cell = maxwell.magnetic_operator(potential_full) & mv.xy.dual()  # Scalar+[N[-1]]
    return project_cell_scalar_to_vertices(domain, magnetic_xy_cell)          # Scalar+[N[0]]


def outer_sponge_weights(
    domain: SimplicialDomain,
    maxwell: MaxwellOperators,
    inner_radius: float,
    sponge_strength: float,
) -> SparseExtensor:
    """The outer sponge map is a symmetric positive semi-definite electromagnetic absorption
    operator supported beyond `inner_radius`."""
    edge_midpoints = domain.topology.incidence[1, 0].mean(axis=0) * domain.vertices  # Point-[N[1]]
    edge_radii = edge_midpoints.antinorm()                                    # Scalar+[N[1]]
    span = max(domain.radius - inner_radius, 1e-6)
    ramp = ((edge_radii - inner_radius) / span).clip(0.0, 1.0)                # Scalar+[N[1]]
    edge_conductivity = sponge_strength * ramp.squared()                      # Scalar+[N[1]]
    interior_conductivity = maxwell.edge_select(edge_conductivity)            # Scalar+[E_interior]
    root_conductivity = interior_conductivity.square_root()                   # Scalar+[E_interior]
    return spdiag(root_conductivity * Antiscalar)(maxwell.electric_mass(spdiag(root_conductivity * Scalar)))  # (Antiscalar- <- Scalar+)[E_interior <- E_interior]


def electron_operators(
    domain: SimplicialDomain,
    vector_potential: Scalar,
    charge: float,
    mass: float,
) -> ElectronOperators:
    """The gauged simplicial electron operators transport real electron cochains across spatial
    edges through phase rotors in `sa`."""
    edge_rotors = (mv.sa * (0.5 * charge * vector_potential.batch())).exp()   # [N[1]] Rotor+
    edge_transport = edge_rotors.reverse() >> Electron                        # [N[1]] Electron- <- Electron-
    coboundary = ChainMap.coboundary(domain.topology, edge_transport)
    codifferential = domain.hodge_inverse * (domain.hodge_map * coboundary).adjugate()
    derivative = coboundary - codifferential
    return ElectronOperators(
        dirac_plus=derivative + mass * Electron,
        dirac_minus=-derivative + mass * Electron,
        hodge_map=domain.hodge_map,
        edge_transport=edge_transport,
    )


def electron_norm_squared(
    operators: ElectronOperators,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
) -> Scalar:
    """The squared electron norm sums the Hodge-weighted pairings of the spatial and temporal halves."""
    return (operators.hodge_map(spatial_half) & spatial_half) + (operators.hodge_map(temporal_half) & temporal_half)  # [] Scalar+


def electron_energy(
    operators: ElectronOperators,
    potential_chain: MultiChain,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
    charge: float,
) -> Scalar:
    """The variational electron Hamiltonian sums kinetic, mass, and scalar-potential pairings so
    its derivative with respect to edge potential equals minus the discrete Noether current."""
    kinetic_mass = -2.0 * (operators.hodge_map(spatial_half) & operators.dirac_minus(temporal_half).map(phase_turn))  # [] Scalar+
    potential_energy = charge * (
        (operators.hodge_map(spatial_half) & (potential_chain * spatial_half))
        + (operators.hodge_map(temporal_half) & (potential_chain * temporal_half))
    )                                                                         # [] Scalar+
    return kinetic_mass + potential_energy                                    # [] Scalar+


def electron_charge_density(
    domain: SimplicialDomain,
    operators: ElectronOperators,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
    charge: float,
) -> Antiscalar:
    """The conserved vertex electric charge density gathers Hodge-weighted probability across all
    simplex grades anchored at each vertex."""
    dual_spatial = operators.hodge_map(spatial_half)
    dual_temporal = operators.hodge_map(temporal_half)
    local_charge = MultiChain(*(
        charge * ((dual_spatial[grade] & spatial_half[grade]) + (dual_temporal[grade] & temporal_half[grade]))
        for grade in range(domain.n_dim + 1)
    ))
    return domain.topology.anchor.adjugate()(local_charge)[0].dual()          # Antiscalar-[N[0]]


def electron_probability_density(
    domain: SimplicialDomain,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
) -> Scalar:
    """The symmetric probability density projects Hodge-weighted electron density evenly onto vertices."""
    local = MultiChain(*(
        (spatial_half[grade].dual_inverse() & spatial_half[grade])
        + (temporal_half[grade].dual_inverse() & temporal_half[grade])
        for grade in range(domain.n_dim + 1)
    ))
    return domain.topology.vertex_average.adjugate()(domain.hodge * local)[0] / domain.hodge[0]  # Scalar+[N[0]]


def electron_centroid(
    domain: SimplicialDomain,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
) -> Point:
    """The electron centroid is the probability-weighted average vertex position of an electron pulse."""
    vertex_probability = electron_probability_density(domain, spatial_half, temporal_half) * domain.hodge[0]  # Scalar+[N[0]]
    return (vertex_probability * domain.vertices).sites.sum() / vertex_probability.sites.sum()  # [] Point-


def electron_rms_radius(
    domain: SimplicialDomain,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
) -> Scalar:
    """The root-mean-square radius measures the radial spread of an electron state around the origin."""
    vertex_probability = electron_probability_density(domain, spatial_half, temporal_half) * domain.hodge[0]  # Scalar+[N[0]]
    radius_squared = domain.vertices.antinorm().squared()                     # Scalar+[N[0]]
    return ((vertex_probability * radius_squared).sites.sum() / vertex_probability.sites.sum()).square_root()  # [] Scalar+


def electron_noether_current(
    domain: SimplicialDomain,
    operators: ElectronOperators,
    first_state: MultiChain,
    second_state: MultiChain,
    charge: float,
) -> Antiscalar:
    """The variational Noether edge current satisfies discrete charge continuity with the
    anchor-lumped vertex charge density."""
    transport = operators.edge_transport                                      # [N[1]] Electron- <- Electron-
    hodge_map = operators.hodge_map
    flux = (
        ChainMap.coboundary_edge_pairing(domain.topology, hodge_map(first_state), second_state, transport)
        + ChainMap.coboundary_edge_pairing(domain.topology, hodge_map(second_state), first_state, transport)
    )                                                                         # Scalar+[N[1]]
    return (-charge * flux).dual()                                            # Antiscalar-[N[1]]


def midpoint_electron_step(
    domain: SimplicialDomain,
    operators: ElectronOperators,
    potential_chain: MultiChain,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
    charge: float,
    step: float,
    n_iterations: int,
) -> tuple[MultiChain, MultiChain, Antiscalar]:
    """One implicit Gauss–Seidel midpoint step advances the electron state at fixed vector
    potential, conserving norm and returning the midpoint Noether current that satisfies
    finite-step charge continuity."""
    dirac_plus, dirac_minus = operators.dirac_plus, operators.dirac_minus
    half_angle = (0.5 * step * charge) * potential_chain
    # Closed-form Cayley inverse `(1 + alpha * J)^{-1} = (1 - alpha * J) / (1 + alpha^2)` in `s+a+`.
    cayley_scale = half_angle.map(lambda angle: 1 / (1 + angle.squared()))

    mid_spatial, mid_temporal = spatial_half, temporal_half
    for _ in range(n_iterations):
        rhs_spatial = spatial_half - (0.5 * step) * dirac_minus(mid_temporal)
        mid_spatial = cayley_scale * (rhs_spatial - half_angle * rhs_spatial.map(phase_turn))
        rhs_temporal = temporal_half + (0.5 * step) * dirac_plus(mid_spatial)
        mid_temporal = cayley_scale * (rhs_temporal - half_angle * rhs_temporal.map(phase_turn))

    next_spatial = 2.0 * mid_spatial - spatial_half
    next_temporal = 2.0 * mid_temporal - temporal_half
    midpoint_current = electron_noether_current(domain, operators, 2.0 * mid_spatial, mid_temporal, charge)  # Antiscalar-[N[1]]
    return next_spatial, next_temporal, midpoint_current


def bound_electron_modes(
    domain: SimplicialDomain,
    scalar_potential: Scalar,
    charge: float,
    mass: float,
    shift_fraction: float,
    n_modes: int,
) -> tuple[Scalar, MultiChain]:
    """The bound relativistic eigenenergies and Hodge-orthonormal scalar cochain modes solve the
    atomic Hamiltonian near `shift_fraction * mass`."""
    coboundary = domain.topology.coboundary * Scalar
    parity = ChainMap.parity(domain.n_elements)
    hodge_scalar = ChainMap.diagonal(domain.hodge * Scalar.dual())
    half_kinetic = hodge_scalar * parity * coboundary
    potential_chain = domain.topology.vertex_average(MultiChain(scalar_potential))
    hamiltonian = (
        hodge_scalar * (ChainMap.diagonal(charge * potential_chain) + mass * parity)
        + half_kinetic
        + half_kinetic.adjugate()
    )
    template = MultiChain.zeros(ctx, domain.n_elements, Scalar)
    return solve_chain_eigh(hamiltonian, hodge_scalar, template, shift_fraction * mass, n_modes)


def select_ground_1s(
    domain: SimplicialDomain,
    energies: Scalar,
    modes: MultiChain,
    mass: float,
) -> tuple[Scalar, MultiChain]:
    """The nodeless vertex-centred `1s` ground energy and normalized scalar mode are selected from
    bound states below rest mass."""
    center = domain.center_index
    hodge_scalar = ChainMap.diagonal(domain.hodge * Scalar.dual())
    vertex_weights = domain.hodge[0].batch()                                  # [N[0]] Scalar+
    vertex_modes = modes[0].batch()                                           # [..., N[0]] Scalar+
    vertex_share = (hodge_scalar(modes.grade(0)) & modes.grade(0)) / (hodge_scalar(modes) & modes)  # [...] Scalar+
    center_ratio = vertex_modes[:, center].abs() / vertex_modes.abs().max(axis=-1)                  # [...] Scalar+
    center_sign = np.where(vertex_modes[:, center] >= 0, 1.0, -1.0)           # [...]
    same_sign = (vertex_weights * vertex_modes * center_sign[:, None]).sum(axis=-1) / (
        vertex_weights * vertex_modes.abs()
    ).sum(axis=-1)                                                            # [...] Scalar+

    index_1s = int(np.flatnonzero((energies < mass) & (vertex_share > 0.55) & (center_ratio > 0.45) & (same_sign > 0.65))[0])
    mode_1s = modes.map(lambda chain: chain[index_1s])
    mode_1s = mode_1s / (hodge_scalar(mode_1s) & mode_1s).square_root()
    if mode_1s[0].batch()[center] < 0:
        mode_1s = -mode_1s
    return energies[index_1s], mode_1s


def select_atomic_shells(
    domain: SimplicialDomain,
    energies: Scalar,
    modes: MultiChain,
    mass: float,
) -> AtomicShells:
    """The nodeless `1s` ground mode and axis-aligned `2p` dipole multiplet are selected from
    bound states below rest mass."""
    center = domain.center_index
    hodge_scalar = ChainMap.diagonal(domain.hodge * Scalar.dual())
    vertex_weights = domain.hodge[0].batch()                                  # [N[0]] Scalar+
    vertex_modes = modes[0].batch()                                           # [..., N[0]] Scalar+
    vertex_share = (hodge_scalar(modes.grade(0)) & modes.grade(0)) / (hodge_scalar(modes) & modes)  # [...] Scalar+
    center_ratio = vertex_modes[:, center].abs() / vertex_modes.abs().max(axis=-1)                  # [...] Scalar+

    energy_1s, mode_1s = select_ground_1s(domain, energies, modes, mass)

    candidates_2p = np.flatnonzero(
        (energies < mass) & (energies > energy_1s + 1e-4) & (vertex_share > 0.25) & (center_ratio < 0.08)
    )
    indices_2p = candidates_2p[:domain.n_dim]
    energies_2p = energies[indices_2p]                                        # [...] Scalar+
    multiplet_2p = modes.map(lambda chain: chain[indices_2p])
    multiplet_2p = multiplet_2p / (hodge_scalar(multiplet_2p) & multiplet_2p).square_root()

    active_planes = spatial_planes[:domain.n_dim]                             # [...] Plane+
    dipole_coords = active_planes[:, None] & domain.vertices.batch()[None, :]  # [..., N[0]] Scalar+
    overlaps = (vertex_weights[None, None, :] * multiplet_2p[0].batch()[:, None, :] * dipole_coords[None, :, :]).sum(axis=-1)  # [..., ...] Scalar+
    aligned_2p = []
    for axis_index in range(domain.n_dim):
        combined = multiplet_2p.map(lambda chain, ax=axis_index: (overlaps[:, ax, None] * chain.batch()).sum(axis=0).field())
        aligned_2p.append(combined / (hodge_scalar(combined) & combined).square_root())

    return AtomicShells(
        energy_1s=energy_1s,
        energies_2p=energies_2p,
        energy_2p=energies_2p.mean(),
        mode_1s=mode_1s,
        modes_2p=tuple(aligned_2p),
    )


def ground_state_1s(
    domain: SimplicialDomain,
    scalar_potential: Scalar,
    charge: float,
    mass: float,
    shift_fraction: float,
    n_modes: int,
) -> tuple[Scalar, MultiChain]:
    """The nodeless vertex-centred `1s` ground energy and normalized scalar mode lie below rest mass."""
    energies, modes = bound_electron_modes(domain, scalar_potential, charge, mass, shift_fraction, n_modes)
    return select_ground_1s(domain, energies, modes, mass)


def identify_atomic_shells(
    domain: SimplicialDomain,
    scalar_potential: Scalar,
    charge: float,
    mass: float,
    shift_fraction: float,
    n_modes: int,
) -> AtomicShells:
    """The atomic shells give the nodeless `1s` ground mode and axis-aligned `2p` dipole multiplet
    of an atomic well."""
    energies, modes = bound_electron_modes(domain, scalar_potential, charge, mass, shift_fraction, n_modes)
    return select_atomic_shells(domain, energies, modes, mass)


def embed_relativistic_mode(mode_chain: MultiChain, phase_angle: float) -> tuple[MultiChain, MultiChain]:
    """The normalized two-half real electron eigenstate embeds a scalar mode along `phase_angle`
    in `s+ a+` and a quarter turn beyond it."""
    turn = (mv.sa * (0.5 * phase_angle)).exp()                                # [] Rotor+
    scale = 1.0 / np.sqrt(2.0)
    spatial_axis = turn >> phase_direction                                    # [] Electron-
    temporal_axis = quarter_turn >> spatial_axis                              # [] Electron-
    return spatial_axis * (scale * mode_chain), temporal_axis * (scale * mode_chain.involute())


def mode_occupancy(
    operators: ElectronOperators,
    mode_chain: MultiChain,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
) -> Scalar:
    """The real mode occupancy sums the squared overlaps of an electron state with both
    phase-orthogonal embeddings of a scalar eigenmode."""
    spatial_0, temporal_0 = embed_relativistic_mode(mode_chain, 0.0)
    spatial_1, temporal_1 = embed_relativistic_mode(mode_chain, 0.5 * np.pi)
    overlap_0 = (operators.hodge_map(spatial_0) & spatial_half) + (operators.hodge_map(temporal_0) & temporal_half)  # [] Scalar+
    overlap_1 = (operators.hodge_map(spatial_1) & spatial_half) + (operators.hodge_map(temporal_1) & temporal_half)  # [] Scalar+
    return overlap_0.squared() + overlap_1.squared()                          # [] Scalar+


def apply_momentum_kick(
    domain: SimplicialDomain,
    spatial_half: MultiChain,
    temporal_half: MultiChain,
    momentum: Plane,
) -> tuple[MultiChain, MultiChain]:
    """The boosted electron state multiplies every simplex by an anchor-lifted spatial momentum
    phase rotor in `sa`."""
    vertex_rotors = (mv.sa * (0.5 * (momentum & domain.vertices).batch())).exp().field()  # Rotor+[N[0]]
    rotors = domain.topology.anchor(MultiChain(vertex_rotors))
    return rotors >> spatial_half, rotors >> temporal_half


def gaussian_electron(
    domain: SimplicialDomain,
    free_operators: ElectronOperators,
    center: Point,
    momentum: Plane,
    sigma: float,
    mass: float,
) -> tuple[MultiChain, MultiChain]:
    """The normalized positive-energy Gaussian electron pulse starts at `center` with momentum
    `momentum` and a positive-frequency temporal half."""
    distance_squared = (domain.vertices - center).antinorm().squared()        # Scalar+[N[0]]
    envelope = (-distance_squared / (2.0 * sigma * sigma)).exp()              # Scalar+[N[0]]
    rotors = (mv.sa * (0.5 * (momentum & domain.vertices).batch())).exp().field()  # Rotor+[N[0]]
    vertex_state = (rotors >> phase_direction) * envelope                     # Electron-[N[0]]

    zero_template = MultiChain.zeros(ctx, domain.n_elements, Electron)
    spatial_half = MultiChain(vertex_state, *(zero_template[grade] for grade in range(1, domain.n_dim + 1)))
    energy = (momentum.norm().squared() + mass * mass).square_root()          # [] Scalar+
    # Positive-frequency projection `d_t A = -E J(A)`, `d_t B = -E J(B)` yields `B = (1 / E) J((D + m) A)`.
    temporal_half = (1.0 / energy) * free_operators.dirac_plus(spatial_half).map(phase_turn)
    norm = electron_norm_squared(free_operators, spatial_half, temporal_half).square_root()  # [] Scalar+
    return spatial_half / norm, temporal_half / norm


def evolve_radiative_atom(
    domain: SimplicialDomain,
    maxwell: MaxwellOperators,
    phi_nucleus: Scalar,
    initial_spatial: MultiChain,
    initial_temporal: MultiChain,
    charge: float,
    mass: float,
    dt: float,
    n_frames: int,
    n_substeps: int,
    n_picard: int,
    two_way: bool,
    sponge: SparseExtensor,
) -> Iterator[tuple[MultiChain, MultiChain, Scalar, Antiscalar]]:
    """Yields coupled electron and Coulomb-gauge transverse electromagnetic field frames under
    symplectic Strang splitting.

    When `two_way` is true, the live transverse vector potential enters every spatial edge rotor
    so emission reaction drains excited atomic energy into outgoing dipole fields, conserving
    total energy when `sponge` vanishes and decaying from `2p` to `1s` when `sponge` absorbs
    outgoing fields at the rim. When `two_way` is false, the electron evolves at zero vector
    potential while still sourcing the same transverse field.
    """
    potential_chain = domain.topology.vertex_average(MultiChain(phi_nucleus))
    zero_potential = 0.0 * maxwell.edge_select(domain.hodge[1])               # Scalar+[E_interior]
    zero_momentum = zero_potential.dual()                                     # Antiscalar-[E_interior]

    spatial_half, temporal_half = initial_spatial, initial_temporal
    vector_potential, electric_momentum = zero_potential, zero_momentum
    step = dt / n_substeps
    zero_ops = electron_operators(domain, maxwell.edge_embed(zero_potential), charge, mass)

    yield spatial_half, temporal_half, vector_potential, electric_momentum

    for _ in range(n_frames - 1):
        for _ in range(n_substeps):
            # Half-drift of transverse vector potential under electric kinetic energy.
            electric_field = maxwell.electric_mass.solve(electric_momentum)   # Scalar+[E_interior]
            potential_half = vector_potential - (0.5 * step) * electric_field  # Scalar+[E_interior]

            # Full electron midpoint step at fixed `potential_half` plus transverse Ampère–Maxwell kick.
            ops = electron_operators(domain, maxwell.edge_embed(potential_half), charge, mass) if two_way else zero_ops
            spatial_half, temporal_half, midpoint_current = midpoint_electron_step(
                domain, ops, potential_chain, spatial_half, temporal_half, charge, step, n_picard,
            )
            transverse_current = project_transverse_momentum(maxwell, maxwell.edge_embed.adjugate()(midpoint_current))  # Antiscalar-[E_interior]
            damping = project_transverse_momentum(maxwell, sponge(electric_field))  # Antiscalar-[E_interior]
            electric_momentum = project_transverse_momentum(
                maxwell,
                electric_momentum + step * (maxwell.magnetic_stiffness(potential_half) - transverse_current - damping),
            )                                                                 # Antiscalar-[E_interior]

            # Second half-drift of transverse vector potential completes the time-reversible step.
            electric_next = maxwell.electric_mass.solve(electric_momentum)    # Scalar+[E_interior]
            vector_potential = potential_half - (0.5 * step) * electric_next  # Scalar+[E_interior]

        yield spatial_half, temporal_half, vector_potential, electric_momentum


def evolve_two_electrons(
    domain: SimplicialDomain,
    maxwell: MaxwellOperators,
    phi_static_1: Scalar,
    phi_static_2: Scalar,
    e_static_1: Scalar,
    e_static_2: Scalar,
    first_spatial: MultiChain,
    first_temporal: MultiChain,
    second_spatial: MultiChain,
    second_temporal: MultiChain,
    charge_1: float,
    charge_2: float,
    mass: float,
    dt: float,
    n_frames: int,
    n_substeps: int,
    n_picard: int,
) -> Iterator[tuple[MultiChain, MultiChain, MultiChain, MultiChain, Scalar, Antiscalar, Scalar, Antiscalar]]:
    """Yields coupled two-electron states and both retarded discrete Maxwell fields under
    symplectic Strang splitting with strict mutual coupling.

    The first electron moves in its static potential plus the second electron's field, and the
    second electron moves in its static potential plus the first electron's field. Subtracting the
    static equilibrium electric fields in Faraday's law keeps the dynamical vector potentials small
    while full canonical electric momenta preserve discrete Gauss's law at every step directly from
    the local Noether currents after one initial electrostatic solve.
    """
    potential_chain_1 = domain.topology.vertex_average(MultiChain(phi_static_1))
    potential_chain_2 = domain.topology.vertex_average(MultiChain(phi_static_2))
    zero_potential = 0.0 * maxwell.edge_select(domain.hodge[1])               # Scalar+[E_interior]
    zero_ops_1 = electron_operators(domain, maxwell.edge_embed(zero_potential), charge_1, mass)
    zero_ops_2 = electron_operators(domain, maxwell.edge_embed(zero_potential), charge_2, mass)

    charge_1_initial = electron_charge_density(domain, zero_ops_1, first_spatial, first_temporal, charge_1)  # Antiscalar-[N[0]]
    charge_2_initial = electron_charge_density(domain, zero_ops_2, second_spatial, second_temporal, charge_2)  # Antiscalar-[N[0]]
    _, momentum_1, _ = solve_electrostatic(maxwell, charge_1_initial)
    _, momentum_2, _ = solve_electrostatic(maxwell, charge_2_initial)
    potential_1, potential_2 = zero_potential, zero_potential                 # Scalar+[E_interior], Scalar+[E_interior]

    step = dt / n_substeps
    yield first_spatial, first_temporal, second_spatial, second_temporal, potential_1, momentum_1, potential_2, momentum_2

    for _ in range(n_frames - 1):
        for _ in range(n_substeps):
            # Half-drift of both mutual vector potentials under Faraday's law `d_t A_k = -(E_k - E_static_k)`.
            electric_1_dynamic = maxwell.electric_mass.solve(momentum_1) - e_static_1  # Scalar+[E_interior]
            electric_2_dynamic = maxwell.electric_mass.solve(momentum_2) - e_static_2  # Scalar+[E_interior]
            potential_1_half = potential_1 - (0.5 * step) * electric_1_dynamic         # Scalar+[E_interior]
            potential_2_half = potential_2 - (0.5 * step) * electric_2_dynamic         # Scalar+[E_interior]

            # Strict mutual coupling: electron 1 sees `potential_2_half` and electron 2 sees `potential_1_half`.
            ops_1 = electron_operators(domain, maxwell.edge_embed(potential_2_half), charge_1, mass)
            ops_2 = electron_operators(domain, maxwell.edge_embed(potential_1_half), charge_2, mass)
            first_spatial, first_temporal, current_1 = midpoint_electron_step(
                domain, ops_1, potential_chain_1, first_spatial, first_temporal, charge_1, step, n_picard,
            )
            second_spatial, second_temporal, current_2 = midpoint_electron_step(
                domain, ops_2, potential_chain_2, second_spatial, second_temporal, charge_2, step, n_picard,
            )

            # Ampère–Maxwell kick on both full electric momenta preserves exact Gauss's law on interior vertices.
            momentum_1 = momentum_1 + step * (
                maxwell.magnetic_stiffness(potential_1_half) - maxwell.edge_embed.adjugate()(current_1)
            )                                                                 # Antiscalar-[E_interior]
            momentum_2 = momentum_2 + step * (
                maxwell.magnetic_stiffness(potential_2_half) - maxwell.edge_embed.adjugate()(current_2)
            )                                                                 # Antiscalar-[E_interior]

            # Second half-drift completes the reversible symplectic step.
            electric_1_next = maxwell.electric_mass.solve(momentum_1) - e_static_1  # Scalar+[E_interior]
            electric_2_next = maxwell.electric_mass.solve(momentum_2) - e_static_2  # Scalar+[E_interior]
            potential_1 = potential_1_half - (0.5 * step) * electric_1_next         # Scalar+[E_interior]
            potential_2 = potential_2_half - (0.5 * step) * electric_2_next         # Scalar+[E_interior]

        yield first_spatial, first_temporal, second_spatial, second_temporal, potential_1, momentum_1, potential_2, momentum_2


def solve_helium_hartree(
    domain: SimplicialDomain,
    maxwell: MaxwellOperators,
    phi_nucleus: Scalar,
    charge: float,
    mass: float,
    shift_fraction: float,
    n_modes: int,
    n_iterations: int,
    mixing: float,
) -> HeliumGroundState:
    """The self-consistent two-electron Hartree–Maxwell helium ground state pairs the screened
    state in a `Z = +2` nuclear well with its unscreened `He+` baseline, mutual electrostatic
    field, and effective nuclear charge."""
    zero_potential = 0.0 * maxwell.edge_select(domain.hodge[1])               # Scalar+[E_interior]
    ops_zero = electron_operators(domain, maxwell.edge_embed(zero_potential), charge, mass)

    # Unscreened `He+` baseline (`q_ee = 0`): single electron in the bare `Z = +2` nuclear well.
    energy_unscreened, mode_unscreened = ground_state_1s(
        domain, phi_nucleus, charge, mass, shift_fraction, n_modes,
    )
    unscreened_spatial, unscreened_temporal = embed_relativistic_mode(mode_unscreened, 0.0)
    rms_radius_unscreened = electron_rms_radius(domain, unscreened_spatial, unscreened_temporal)  # [] Scalar+
    probability_unscreened = electron_probability_density(domain, unscreened_spatial, unscreened_temporal)  # Scalar+[N[0]]

    # Fixed-point Hartree–Maxwell screening loop: each electron moves in `phi_nucleus + potential_other`.
    potential_other = 0.0 * phi_nucleus                                       # Scalar+[N[0]]
    electric_field_other = zero_potential                                     # Scalar+[E_interior]
    electric_momentum_other = zero_potential.dual()                           # Antiscalar-[E_interior]
    energy_screened, mode_screened = energy_unscreened, mode_unscreened
    for _ in range(n_iterations):
        energy_screened, mode_screened = ground_state_1s(
            domain, phi_nucleus + potential_other, charge, mass, shift_fraction, n_modes,
        )
        spatial_half, temporal_half = embed_relativistic_mode(mode_screened, 0.0)
        electron_charge = electron_charge_density(domain, ops_zero, spatial_half, temporal_half, charge)  # Antiscalar-[N[0]]
        potential_next, electric_momentum_other, electric_field_other = solve_electrostatic(maxwell, electron_charge)
        potential_other = (1.0 - mixing) * potential_other + mixing * potential_next  # Scalar+[N[0]]

    spatial_half, temporal_half = embed_relativistic_mode(mode_screened, 0.0)
    electron_charge = electron_charge_density(domain, ops_zero, spatial_half, temporal_half, charge)  # Antiscalar-[N[0]]
    potential_other, electric_momentum_other, electric_field_other = solve_electrostatic(maxwell, electron_charge)
    energy_screened, mode_screened = ground_state_1s(
        domain, phi_nucleus + potential_other, charge, mass, shift_fraction, n_modes,
    )
    spatial_half, temporal_half = embed_relativistic_mode(mode_screened, 0.0)
    rms_radius_screened = electron_rms_radius(domain, spatial_half, temporal_half)  # [] Scalar+
    probability_screened = electron_probability_density(domain, spatial_half, temporal_half)  # Scalar+[N[0]]
    mutual_energy = (electric_field_other & electric_momentum_other).sites.sum()  # [] Scalar+
    effective_charge = 2.0 * (rms_radius_unscreened / rms_radius_screened)    # [] Scalar+

    return HeliumGroundState(
        energy_unscreened=energy_unscreened,
        energy_screened=energy_screened,
        mode_unscreened=mode_unscreened,
        mode_screened=mode_screened,
        rms_radius_unscreened=rms_radius_unscreened,
        rms_radius_screened=rms_radius_screened,
        effective_charge=effective_charge,
        mutual_energy=mutual_energy,
        potential_other=potential_other,
        electric_momentum_other=electric_momentum_other,
        electric_field_other=electric_field_other,
        probability_unscreened=probability_unscreened,
        probability_screened=probability_screened,
        spatial_half=spatial_half,
        temporal_half=temporal_half,
    )
