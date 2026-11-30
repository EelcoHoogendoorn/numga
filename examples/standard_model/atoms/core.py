"""This module models simplicial electron fields bound to charged nuclear Skyrmions and live spacetime photon fields on a closed three-sphere.

An eight-dimensional spacetime and chiral isospin algebra `x+ y+ z+ w+ t-` joined with `a+ d+ e+` models both a topological `B = 1` proton (`Q = I_3 + B / 2 = +1`) and a hollow cubic `B = 4` alpha (`Q = +2`) nucleus together with electromagnetic fields `(electric ^ t) + magnetic`. Pulling back one vacuum duality map `Field.dual()` yields both magnetic stiffness `magnetic_stiffness` and electric mass `electric_mass` with `magnetic_stiffness(d0) == 0`, so Ampère–Maxwell time-stepping preserves Gauss's law to machine precision.

A separate two-dimensional internal phase algebra `s+ a+` supplies the electromagnetic phase plane `sa`, driving real leapfrog evolution `d_t A = (D_A - m) B` and `d_t B = (D_A + m) A` over graded `MultiChain` cochains and `ChainMap` operators. Edge transport rotors `exp(0.5 * q * a_e * sa)` and vertex voltage rotor chains `exp(-0.5 * q * phi * dt * sa)` preserve local phase covariance and Noether current continuity `(-d0.adjugate() * j_e) + d_t rho_e == 0`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import itertools

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import eigsh

from examples.util import shapes
from numga import Algebra, NumpyContext, stack, where
from numga.chains import ChainMap, MultiChain
from numga.sparse import SparseExtensor, spdiag
from numga.topology import Simplicial, reverse_orientation

# --- algebra setup --------------------------------------------------------------------
# The three-sphere's four directions, time, and internal isospin space `a+d+e+` for nuclei and photon fields.
space = Algebra("x+y+z+w+")
spacetime = Algebra("x+y+z+w+t-")
internal = Algebra("a+d+e+")
ga = spacetime * internal
ctx = NumpyContext(ga)
mv = ctx.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Antiscalar = ga.gatype.antiscalar()                                           # Antiscalar-
Plane = ga.gatype.vector().derive.within(space)                               # Vector+
Point = Plane.derive.dual                                                     # Antivector-
Field = ga.gatype.bivector().derive.within(spacetime)                         # Bivector+
CellVolume = mv.xyzw.dual().gatype                                            # Antiquadrivector-
SpacetimeHanded = (mv.xyzw ^ mv.t).dual_inverse().gatype                      # Antitrivector-
Motor = ga.gatype.rotor().derive.within(space)                                # Rotor+
Chiral = ga.gatype.rotor().derive.within(internal)                            # Rotor+
Rate = ga.gatype.bivector().derive.within(internal)                           # Bivector+

origin = mv.w.dual()                                                          # [] Point-
chiral_unit = -(mv.xyzw ^ mv.t).dual_inverse()                                # [] SpacetimeHanded-
spatial_planes = stack((mv.w, mv.x, mv.y, mv.z))                              # [4] Plane+
tangent_planes = stack((mv.x, mv.y, mv.z))                                    # [3] Plane+
# Symmetric four-point interior tetrahedral quadrature weights.
quadrature = np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4

# The electron's own algebra, two directions `s` and `a`, whose plane `sa` its charge turns it in.
phase_ga = Algebra("s+a+")
phase_ctx = NumpyContext(phase_ga)
pmv = phase_ctx.multivector

PhaseScalar = phase_ga.gatype.scalar()                                        # Scalar+
Electron = phase_ga.gatype.antivector()                                       # Antivector-
PhaseRotor = phase_ga.gatype.rotor()                                          # Rotor+
ElectronTransport = phase_ga.gatype((Electron, Electron))

# Positive-definite complementary duality map on intrinsic electron states: `electron_metric(e) & e == ||e||^2`.
electron_metric = Electron.dual_inverse()                                     # [] Readout+ <- Electron-
electron_metric_inv = electron_metric.inverse()                               # [] Electron- <- Readout+
# Skew-adjoint electric phase-plane generator satisfying `charge_turn(charge_turn(e)) == -e`.
charge_turn = pmv.sa.commutator(Electron)                                     # [] Electron- <- Electron-
real_electron = pmv.s.dual()                                                  # [] Electron-
phase_electron = pmv.a.dual()                                                 # [] Electron-


@dataclass(frozen=True)
class AtomDomain:
    """This record stores an oriented closed tetrahedral topology on a three-sphere together with its primal geometry, barycentric Hodge `MultiChain`, and north and antipode pole indices."""

    topology: Simplicial
    vertices: Point                                                           # Point-[V]
    coframe: Plane                                                            # [4] Plane+[T]
    volumes: Scalar                                                           # Scalar+[T]
    tet_unit_vol: CellVolume                                                  # CellVolume-[T]
    hodge: MultiChain
    radius: float
    north_index: int
    antipode_index: int

    @property
    def n_elements(self) -> tuple[int, int, int, int]:
        """Simplex counts `(V, E, F, T)` give the size of each cochain grade."""
        return self.topology.n_elements

    @property
    def hodge_weights(self) -> tuple[Scalar, Scalar, Scalar, Scalar]:
        """Barycentric Hodge weights span vertices, edges, faces, and tetrahedra."""
        return (self.hodge[0], self.hodge[1], self.hodge[2], self.hodge[3])


@dataclass(frozen=True)
class MaxwellOperators:
    """This record stores spacetime Maxwell operators pulled back from one vacuum duality map `Field.dual()` on a closed three-sphere topology."""

    magnetic_op: SparseExtensor                                               # (Field+ <- Scalar+)[T <- E]
    electric_op: SparseExtensor                                               # (Field+ <- Scalar+)[T <- E]
    magnetic_stiffness: SparseExtensor                                        # (Antiscalar- <- Scalar+)[E <- E]
    electric_mass: SparseExtensor                                             # (Antiscalar- <- Scalar+)[E <- E]
    laplacian: SparseExtensor                                                 # (Antiscalar- <- Scalar+)[V <- V]
    free_embed: SparseExtensor                                                # (Scalar+ <- Scalar+)[V <- V_free]
    free_laplacian: SparseExtensor                                            # (Antiscalar- <- Scalar+)[V_free <- V_free]
    phys_vol: Scalar                                                          # Scalar+[T]
    cells: Scalar                                                             # Scalar+[V]


@dataclass(frozen=True)
class ElectronOperators:
    """This record stores phase-covariant simplicial electron derivative `ChainMap` operators acting on real `Electron` `MultiChain` cochains through edge transport rotors in `s+ a+`."""

    d_a: ChainMap
    d_a_star: ChainMap
    derivative: ChainMap
    mass_derivative: ChainMap
    dirac_plus: ChainMap
    dirac_minus: ChainMap
    hodge_map: ChainMap
    hodge_inverse: ChainMap
    edge_transport: ElectronTransport                                         # [E] Electron- <- Electron-


# --- numeric escape -------------------------------------------------------------------
def solve_chain_eigh(
    operator: ChainMap,
    metric: ChainMap,
    template: MultiChain,
    shift: float,
    n_modes: int,
) -> tuple[Scalar, MultiChain]:
    """Shift-invert generalized diagonalization extracts `n_modes` eigenvalues (`[n_modes] Scalar+`) and eigenmodes (`MultiChain([n_modes])`) of symmetric scalar `ChainMap` `operator` under positive-definite `metric` near `shift`."""
    counts = tuple(len(template[grade].batch()) for grade in range(len(template)))
    unit = mv.scalar()                                                        # [] Scalar+

    def to_csc(chain_map: ChainMap):
        n_grades = len(counts)
        grid = [[None] * n_grades for _ in range(n_grades)]
        for grade, count in enumerate(counts):
            grid[grade][grade] = coo_matrix((count, count))
        for (dst, src), block in chain_map.blocks.items():
            raw = (block.cells(unit) & unit).to_array() if isinstance(block, SparseExtensor) else block.cells
            grid[dst][src] = coo_matrix((np.asarray(raw, dtype=float).ravel(), (block.rows, block.columns)), shape=block.shape)
        return bmat(grid, format="csc")

    values, vectors = eigsh(to_csc(operator), k=n_modes, M=to_csc(metric), sigma=shift)
    order = np.argsort(values)
    return mv.scalar(values[order, None]), template.unpack(vectors[:, order].T)


# --- plumbing -------------------------------------------------------------------------
def barycentric_hodge_weights(
    topology: Simplicial,
    edge_steps: Point,
    volumes: Scalar,
) -> MultiChain:
    """Positive geometric barycentric Hodge weights `|dual_cell| / |primal_simplex|` span vertices, edges, faces, and tetrahedra in one graded `MultiChain`."""
    tet_edges = topology.oriented[3, 1] * edge_steps                          # [6] Point-[T]
    rel = stack((tet_edges[0] * 0, tet_edges[0], tet_edges[1], tet_edges[2])) # [4] Point-[T]
    barycenter_tet = rel.mean(axis=0)                                         # Point-[T]

    edge_length = edge_steps.dual_inverse().norm()                            # Scalar+[E]
    face_sides = topology.boundary[2, 1] * edge_steps                         # [3] Point-[F]
    face_area = (face_sides[0] & face_sides[1]).dual_inverse().norm() / 2     # Scalar+[F]

    # Each vertex's dual three-cell sums one quarter of every incident tetrahedron's volume.
    m0 = (topology.incidence[3, 0].adjugate() * (volumes / 4)).sum(axis=0)    # Scalar+[V]

    # Each face's dual one-cell sums the barycentric legs from incident tetrahedron centers to the face center.
    face_corners = topology.corners[3, 2]
    barycenter_face = (rel[face_corners[0]] + rel[face_corners[1]] + rel[face_corners[2]]) / 3   # [4] Point-[T]
    face_dual_leg = (barycenter_tet[None] - barycenter_face).dual_inverse().norm()   # [4] Scalar+[T]
    m2 = (topology.incidence[3, 2].adjugate() * face_dual_leg).sum(axis=0) / face_area   # Scalar+[F]

    # Each edge's dual two-cell sums the two barycentric triangles inside every incident tetrahedron.
    edge_tails, edge_heads = topology.corners[3, 1]
    barycenter_edge = (rel[edge_tails] + rel[edge_heads]) / 2                 # [6] Point-[T]
    opposite_faces = topology.complements[3, 1]
    tri_first = ((barycenter_face[opposite_faces[0]] - barycenter_edge)
                 & (barycenter_tet[None] - barycenter_edge)).dual_inverse().norm() / 2   # [6] Scalar+[T]
    tri_second = ((barycenter_face[opposite_faces[1]] - barycenter_edge)
                  & (barycenter_tet[None] - barycenter_edge)).dual_inverse().norm() / 2  # [6] Scalar+[T]
    m1 = (topology.incidence[3, 1].adjugate() * (tri_first + tri_second)).sum(axis=0) / edge_length   # Scalar+[E]

    m3 = 1 / volumes                                                          # Scalar+[T]
    return MultiChain(m0, m1, m2, m3)


def build_atom_domain(topology: Simplicial, vertices: Point, radius: float) -> AtomDomain:
    """An `AtomDomain` packages outward-oriented tetrahedral coframes and a barycentric Hodge `MultiChain` on a closed three-sphere topology of geodesic radius `radius`."""
    corners = topology.incidence[3, 0] * vertices                             # [4] Point-[T]
    facing = topology.off[3, 0] * vertices                                    # [3, 4] Point-[T]
    facets = facing[0] & facing[1] & facing[2]                                # [4] Plane-[T]
    det4 = facets[0] & corners[0]                                             # CellVolume-[T]
    if (mv.xyzw & det4).sites.sum() < 0:
        simplices = reverse_orientation(topology.elements[3])
        topology = Simplicial(topology.n_elements[0], simplices)
        corners = topology.incidence[3, 0] * vertices                         # [4] Point-[T]
        facing = topology.off[3, 0] * vertices                                # [3, 4] Point-[T]
        facets = facing[0] & facing[1] & facing[2]                            # [4] Plane-[T]
        det4 = facets[0] & corners[0]                                         # CellVolume-[T]

    coframe = facets / (facets & corners)                                     # [4] Plane+[T]
    edge_steps = (topology.d[0] * vertices) * radius                          # Point-[E]
    radial = coframe.sum(axis=0)                                              # Plane+[T]
    signed_det = mv.xyzw & det4                                               # Scalar+[T]
    volumes = signed_det.abs() * radial.norm() * (radius ** 3 / 6)            # Scalar+[T]
    tet_unit_vol = det4 / signed_det.abs()                                    # CellVolume-[T]
    hodge = barycentric_hodge_weights(topology, edge_steps, volumes)

    height = (mv.w & vertices).batch()                                        # [V] Scalar+
    north_index = int(height.argmax())
    antipode_index = int(height.argmin())

    return AtomDomain(
        topology=topology,
        vertices=vertices,
        coframe=coframe,
        volumes=volumes,
        tet_unit_vol=tet_unit_vol,
        hodge=hodge,
        radius=radius,
        north_index=north_index,
        antipode_index=antipode_index,
    )


def symmetric_sphere_domain(n_axis: int, focus: float, radius: float) -> AtomDomain:
    """A checkerboard-reflected boundary of a four-dimensional hypercube (`n_axis` odd) stereographically focuses toward `origin` on a closed three-sphere with octahedral symmetry."""
    axis = np.linspace(-1.0, 1.0, n_axis)
    grid = np.stack(np.meshgrid(axis, axis, axis, axis, indexing="ij"), axis=-1)
    on_boundary = np.any(np.abs(grid) > 1.0 - 1e-12, axis=-1)
    vertex_ids = np.full((n_axis,) * 4, -1, dtype=np.intp)
    vertex_ids[on_boundary] = np.arange(int(on_boundary.sum()))
    coords = grid[on_boundary]

    # Alternating Kuhn reflections across center planes keep every shared face diagonal conformal and preserve B_4 symmetry.
    perms3 = list(itertools.permutations(range(3)))
    n_cells = n_axis - 1
    simplices = []
    for fixed in range(4):
        free_axes = [axis_idx for axis_idx in range(4) if axis_idx != fixed]
        for side in (0, n_cells):
            for i0, i1, i2 in itertools.product(range(n_cells), repeat=3):
                base = (i0, i1, i2)
                par = ((i0 - n_cells // 2) % 2, (i1 - n_cells // 2) % 2, (i2 - n_cells // 2) % 2)
                for perm in perms3:
                    loc = [0, 0, 0]
                    tet = []
                    for step_idx in range(4):
                        ijk = [0, 0, 0, 0]
                        ijk[fixed] = side
                        for k_idx, ax in enumerate(free_axes):
                            ijk[ax] = base[k_idx] + (1 - loc[k_idx] if par[k_idx] else loc[k_idx])
                        tet.append(vertex_ids[tuple(ijk)])
                        if step_idx < 3:
                            loc[perm[step_idx]] = 1
                    simplices.append(tet)

    tets = np.asarray(simplices, dtype=np.intp)
    tets = np.where((np.linalg.det(coords[tets]) > 0)[:, None], tets, reverse_orientation(tets))
    topology = Simplicial(len(coords), tets)

    raw = mv(Plane, coords).dual().field()                                    # Point-[V]
    raw = raw / raw.dual_inverse().norm()                                     # Point-[V]
    height = mv.w & raw                                                       # Scalar+[V]
    focus_sq = focus * focus
    denom = 1 + focus_sq + (1 - focus_sq) * height                            # Scalar+[V]
    dilated = (origin * ((1 - focus_sq) + (1 + focus_sq) * height) + (2 * focus) * (raw - origin * height)) / denom   # Point-[V]
    vertices = dilated / dilated.dual_inverse().norm()                        # Point-[V]
    return build_atom_domain(topology, vertices, radius)


def polytope_sphere_domain(kind: str, radius: float) -> AtomDomain:
    """Regular four-dimensional polytope boundaries (`16cell` or `600cell`) provide compact closed three-sphere topologies with one vertex aligned to `origin`."""
    builders = {"16cell": shapes.cell_16, "600cell": shapes.cell_600}
    topology, coords = builders[kind]()
    raw = mv(Plane, coords).dual()                                            # [V] Point-
    first = raw[0]                                                            # [] Point-
    if (first - origin).dual_inverse().norm() > 1e-10:
        bisector = (first + origin) / (first + origin).dual_inverse().norm()  # [] Point-
        align = (origin.dual_inverse() * bisector.dual_inverse()).cast(Motor) # [] Motor+
        raw = align >> raw                                                    # [V] Point-
    vertices = (raw / raw.dual_inverse().norm()).field()                      # Point-[V]
    return build_atom_domain(topology, vertices, radius)


def lift_vertex_potential(domain: AtomDomain, phi_vertex: Scalar, symmetric: bool) -> MultiChain:
    """Lifting extends a vertex electrostatic potential onto all four simplex grades as a `MultiChain`, either symmetrically by corner averages (`symmetric=True`) or onto each simplex's anchor vertex."""
    if not symmetric:
        return domain.topology.anchor(MultiChain(phi_vertex))
    return domain.topology.vertex_average(MultiChain(phi_vertex))


def project_simplex_density_to_vertices(domain: AtomDomain, density: MultiChain) -> Scalar:
    """Integral-preserving projection distributes a graded `MultiChain` scalar density evenly from higher-grade simplices onto their incident vertices (`Scalar+[V]`)."""
    return domain.topology.vertex_average.adjugate()(domain.hodge * density)[0] / domain.hodge[0]


# --- math: discrete spacetime Maxwell (photon = (electric ^ t) + magnetic) ------------
def maxwell_operators(domain: AtomDomain) -> MaxwellOperators:
    """Spacetime Maxwell operators pull back one vacuum duality map `Field.dual()` across electric temporal bivectors `edge_plane ^ t` and magnetic spatial curls, with `magnetic_stiffness(d0) == 0` and an antipode-pinned Poisson Laplacian."""
    topology = domain.topology
    coframe = domain.coframe                                                  # [4] Plane+[T]
    corners = topology.incidence[3, 0] * domain.vertices                      # [4] Point-[T]
    s_cent = corners.mean(axis=0).dual_inverse().norm()                       # Scalar+[T]
    phys_vol = domain.volumes / s_cent ** 4                                   # Scalar+[T]
    cells = (topology.incidence[3, 0].adjugate() * (phys_vol / 4)).sum(axis=0)   # Scalar+[V]

    # Subtract each tetrahedron's radial normal so tangential simplex gradients sum identically to zero.
    normal = coframe.sum(axis=0).normalized()                                 # Plane+[T]
    tan_coframe = coframe - (coframe & normal.dual()) * normal                # [4] Plane+[T]

    tails, heads = topology.corners[3, 1]
    scale = s_cent / domain.radius                                            # Scalar+[T]
    edge_planes_q = (quadrature[:, tails] * tan_coframe[None, heads]
                     - quadrature[:, heads] * tan_coframe[None, tails]) * scale   # [4, 6] Plane+[T]
    edge_planes_cent = (tan_coframe[heads] - tan_coframe[tails]) * (scale / 4) # [6] Plane+[T]
    edge_electric_q = (edge_planes_q ^ mv.t).cast(Field)                      # [4, 6] Field+[T]
    edge_electric_cent = (edge_planes_cent ^ mv.t).cast(Field)                # [6] Field+[T]
    edge_curls = (2 * (tan_coframe[tails] ^ tan_coframe[heads]) * scale.squared()).cast(Field)   # [6] Field+[T]

    magnetic_op = (spdiag(edge_curls * Scalar) * topology.oriented[3, 1]).sum(axis=0)   # (Field+ <- Scalar+)[T <- E]
    electric_op = (spdiag(edge_electric_cent * Scalar) * topology.oriented[3, 1]).sum(axis=0)   # (Field+ <- Scalar+)[T <- E]

    vacuum = Field.dual()                                                     # [] Excitation- <- Field+
    magnetic_stiffness = magnetic_op.adjugate()(spdiag(phys_vol * vacuum)(magnetic_op))   # (Antiscalar- <- Scalar+)[E <- E]

    # A bivector through time pairs negatively with its dual, so the sign makes the electric weights positive.
    electric_mass = None
    for q_idx in range(4):
        e_op = (spdiag(edge_electric_q[q_idx] * Scalar) * topology.oriented[3, 1]).sum(axis=0)   # (Field+ <- Scalar+)[T <- E]
        term = -e_op.adjugate()(spdiag((phys_vol / 4) * vacuum)(e_op))        # (Antiscalar- <- Scalar+)[E <- E]
        electric_mass = term if electric_mass is None else (electric_mass + term)

    d0 = topology.d[0] * Scalar                                               # (Scalar+ <- Scalar+)[E <- V]
    laplacian = d0.adjugate()(electric_mass(d0))                              # (Antiscalar- <- Scalar+)[V <- V]

    # Pinning the antipode sets potential to zero at spatial infinity and makes the reduced Laplacian invertible.
    V, E, F, T = domain.n_elements
    free_indices = np.delete(np.arange(V), domain.antipode_index)
    free_embed = topology.reading(free_indices, 0).adjugate() * Scalar        # (Scalar+ <- Scalar+)[V <- V_free]
    free_laplacian = free_embed.adjugate()(laplacian(free_embed))             # (Antiscalar- <- Scalar+)[V_free <- V_free]

    return MaxwellOperators(
        magnetic_op=magnetic_op,
        electric_op=electric_op,
        magnetic_stiffness=magnetic_stiffness,
        electric_mass=electric_mass,
        laplacian=laplacian,
        free_embed=free_embed,
        free_laplacian=free_laplacian,
        phys_vol=phys_vol,
        cells=cells,
    )


def solve_electrostatic(
    domain: AtomDomain,
    maxwell: MaxwellOperators,
    charge_density: Antiscalar,
) -> tuple[Scalar, Antiscalar, Scalar]:
    """The antipode-pinned electrostatic solution `(phi, pi_edge, e_edge)` satisfies Gauss's law for `charge_density` whenever total charge vanishes."""
    phi_free = maxwell.free_laplacian.solve(maxwell.free_embed.adjugate()(charge_density))   # Scalar+[V_free]
    phi = maxwell.free_embed(phi_free)                                        # Scalar+[V]
    e_edge = -(domain.topology.d[0] * phi)                                    # Scalar+[E]
    pi_edge = maxwell.electric_mass(e_edge)                                   # Antiscalar-[E]
    return phi, pi_edge, e_edge


def solve_nuclear_potential(
    domain: AtomDomain,
    maxwell: MaxwellOperators,
    nuclear_charge: Antiscalar,
) -> Scalar:
    """The closed-sphere Green's potential (`Scalar+[V]`) of an isolated nuclear charge subtracts its uniform mean so single-electron bound spectroscopy has no antipode sink."""
    total_charge = nuclear_charge.dual_inverse().sites.sum()                  # [] Scalar+
    uniform = (total_charge / maxwell.cells.sites.sum()) * maxwell.cells * mv.scalar().dual()   # Antiscalar-[V]
    phi, _, _ = solve_electrostatic(domain, maxwell, nuclear_charge - uniform)
    return phi


def gauss_residual(domain: AtomDomain, pi_edge: Antiscalar, charge_density: Antiscalar) -> Antiscalar:
    """The Gauss's law residual `-d0.adjugate() * pi_edge - charge_density` (`Antiscalar-[V]`) measures charge mismatch at every vertex."""
    return -(domain.topology.d[0].adjugate() * pi_edge) - charge_density


def photon_field(maxwell: MaxwellOperators, a_edge: Scalar, pi_edge: Antiscalar) -> Field:
    """The spacetime photon bivector `(electric ^ t) + magnetic` (`Field+[T]`) combines the edge magnetic potential `a_edge` and canonical electric momentum `pi_edge`."""
    e_edge = maxwell.electric_mass.solve(pi_edge)                             # Scalar+[E]
    return maxwell.electric_op(e_edge) + maxwell.magnetic_op(a_edge)


def maxwell_energies(maxwell: MaxwellOperators, a_edge: Scalar, pi_edge: Antiscalar) -> tuple[Scalar, Scalar]:
    """The electric and magnetic field energies (`[] Scalar+`, `[] Scalar+`) are half the complementary pairings of edge fields with canonical electric momentum and magnetic stiffness."""
    e_edge = maxwell.electric_mass.solve(pi_edge)                             # Scalar+[E]
    e_elec = (e_edge & pi_edge).sites.sum() / 2                               # [] Scalar+
    e_mag = (a_edge & maxwell.magnetic_stiffness(a_edge)).sites.sum() / 2     # [] Scalar+
    return e_elec, e_mag


def photon_energy_densities(
    domain: AtomDomain,
    maxwell: MaxwellOperators,
    a_edge: Scalar,
    pi_edge: Antiscalar,
    longitudinal_e_edge: Scalar,
) -> tuple[Scalar, Scalar]:
    """Vertex-averaged transverse electric and magnetic energy densities (`Scalar+[V]`, `Scalar+[V]`) isolate the radiating photon field from `e_edge - longitudinal_e_edge` and `a_edge`."""
    e_edge = maxwell.electric_mass.solve(pi_edge)                             # Scalar+[E]
    e_trans = maxwell.electric_op(e_edge - longitudinal_e_edge)               # Field+[T]
    b_field = maxwell.magnetic_op(a_edge)                                     # Field+[T]
    u_e_tet = -(e_trans & e_trans.dual()) / 2                                 # Scalar+[T]
    u_b_tet = (b_field & b_field.dual()) / 2                                  # Scalar+[T]
    inc = domain.topology.incidence[3, 0]
    u_e_vert = (inc.adjugate() * (maxwell.phys_vol * u_e_tet / 4)).sum(axis=0) / maxwell.cells   # Scalar+[V]
    u_b_vert = (inc.adjugate() * (maxwell.phys_vol * u_b_tet / 4)).sum(axis=0) / maxwell.cells   # Scalar+[V]
    return u_e_vert, u_b_vert


# --- math: 8D charged nuclear Skyrmions (B = 1 proton, B = 4 hollow cubic alpha) ------
def _oriented_rotor_volume(first: Chiral, second: Chiral, third: Chiral, fourth: Chiral) -> Scalar:
    """The oriented tangent volume (`Scalar+[T]`) measures the span of four chiral rotors in `a+ d+ e+`."""
    second_t = (first.reverse() * second).restrict[2]                         # [...] Rate+
    third_t = (first.reverse() * third).restrict[2]                           # [...] Rate+
    fourth_t = (first.reverse() * fourth).restrict[2]                         # [...] Rate+
    return second_t.commutator(third_t) & fourth_t.dual()


def _rational_map_direction(direction: Rate, baryon_number: int) -> Rate:
    """The Houghton–Manton–Sutcliffe homogeneous rational map in the even subalgebra of `a+ d+` produces a spherical `B = 1` hedgehog and an octahedral `B = 4` hollow cube."""
    if baryon_number == 1:
        return direction
    phase = mv.ad                                                             # [] Rate+
    nx = direction & mv.de.dual()                                             # Scalar+[V]
    ny = direction & mv.ea.dual()                                             # Scalar+[V]
    nz = direction & mv.ad.dual()                                             # Scalar+[V]
    # Two-chart stereographic lift into homogeneous `(u, v)` avoids singularities at both poles of S^2.
    south = nz <= 0
    u = where(south, nx + ny * phase, 1 + nz + phase * 0)                     # Chiral+[V]
    v = where(south, 1 - nz + phase * 0, nx - ny * phase)                     # Chiral+[V]
    coeff = 2.0 * np.sqrt(3.0) * phase                                        # [] Rate+
    u2, v2 = u * u, v * v                                                     # Chiral+[V], Chiral+[V]
    p = u2 * u2 + coeff * u2 * v2 + v2 * v2                                   # Chiral+[V]
    q = u2 * u2 - coeff * u2 * v2 + v2 * v2                                   # Chiral+[V]
    p2, q2 = p.scalar_norm_squared(), q.scalar_norm_squared()                 # Scalar+[V], Scalar+[V]
    denom = where(p2 + q2 > 0, p2 + q2, p2 * 0 + 1)                           # Scalar+[V]
    product = 2 * p * q.reverse()                                             # Chiral+[V]
    rx = product.select[0] / denom                                            # Scalar+[V]
    ry = (product.restrict[2] & phase.dual()) / denom                         # Scalar+[V]
    rz = (p2 - q2) / denom                                                    # Scalar+[V]
    return rx * mv.de + ry * mv.ea + rz * mv.ad


def skyrmion_field(domain: AtomDomain, baryon_number: int, core_scale: float) -> Chiral:
    """A rational-map nuclear Skyrmion rotor field (`Chiral+[V]`) on the three-sphere with core power `p = (-1 + sqrt(1 + 8 * B)) / 2` models a solid `B = 1` proton and a hollow cubic `B = 4` alpha core."""
    verts = domain.vertices                                                   # Point-[V]
    height = (mv.w & verts).clip(-1.0, 1.0)                                   # Scalar+[V]
    core_power = 0.5 * (-1.0 + np.sqrt(1.0 + 8.0 * baryon_number))

    # Stereographic half-angle tangent `tan(chi / 2) / core_scale` maps north pole to U = -1 and antipode to U = +1.
    half_sin = ((1 - height) / 2).clip(0.0, None).square_root()               # Scalar+[V]
    half_cos = ((1 + height) / 2).clip(0.0, None).square_root()               # Scalar+[V]
    safe_cos = where(half_cos > 1e-12, half_cos, half_cos * 0 + 1)            # Scalar+[V]
    tan_half = half_sin / safe_cos                                            # Scalar+[V]
    positive = tan_half > 1e-12
    safe_scaled = where(positive, tan_half / core_scale, tan_half * 0 + 1)    # Scalar+[V]
    radial_pow = where(positive, (safe_scaled.log() * core_power).exp(), tan_half * 0)   # Scalar+[V]
    radial_pow2 = radial_pow.squared()                                        # Scalar+[V]
    sigma = where(half_cos > 1e-12, (radial_pow2 - 1) / (radial_pow2 + 1), height * 0 + 1)   # Scalar+[V]
    sin_mag = where(half_cos > 1e-12, (2 * radial_pow) / (radial_pow2 + 1), height * 0)      # Scalar+[V]

    radial_vec = verts - origin * height                                      # Point-[V]
    plane_raw = (mv.x & radial_vec) * mv.de + (mv.y & radial_vec) * mv.ea + (mv.z & radial_vec) * mv.ad   # Rate+[V]
    plane_len = plane_raw.norm()                                              # Scalar+[V]
    direction = plane_raw / where(plane_len > 1e-12, plane_len, plane_len * 0 + 1)   # Rate+[V]
    mapped = _rational_map_direction(direction, baryon_number)                # Rate+[V]
    field = (sigma * mv.scalar() + sin_mag * mapped).normalized()             # Chiral+[V]
    pole_limit = where(height > 0, height * 0 - 1, height * 0 + 1) * mv.scalar()     # Scalar+[V]
    return where(plane_len > 1e-12, field, pole_limit).cast(Chiral)


def skyrmion_winding(domain: AtomDomain, field: Chiral) -> Scalar:
    """The integer topological baryon number `B` (`[] Scalar+`) counts signed tetrahedral preimages of a generic target rotor."""
    target = (mv.ad * 0.71 + mv.de * 0.31 + mv.ea * 0.19).exp()               # [] Chiral+
    corners = domain.topology.incidence[3, 0] * field                         # [4] Chiral+[T]
    det = _oriented_rotor_volume(corners[0], corners[1], corners[2], corners[3])   # Scalar+[T]
    nonzero = det.abs() > 1e-12
    safe_det = where(nonzero, det, det * 0 + 1)                               # Scalar+[T]
    replaced = where(np.eye(4, dtype=bool)[..., None], target + corners[0] * 0, corners[None, :])   # [4, 4] Chiral+[T]
    weights = _oriented_rotor_volume(replaced[:, 0], replaced[:, 1], replaced[:, 2], replaced[:, 3]) / safe_det   # [4] Scalar+[T]
    inside = nonzero & np.all(weights > 0, axis=0)
    signs = where(det > 0, det * 0 + 1, det * 0 - 1)                          # Scalar+[T]
    return where(inside, signs, det * 0).sites.sum()


def baryon_charge_density(
    domain: AtomDomain,
    field: Chiral,
    chiral_coupling: SpacetimeHanded,
) -> Antiscalar:
    """The Callan–Witten topological baryon charge (`Antiscalar-[V]`) weights tetrahedral winding by the handed spacetime coupling `chiral_coupling`."""
    corners = domain.topology.incidence[3, 0] * field                         # [4] Chiral+[T]
    det4 = _oriented_rotor_volume(corners[0], corners[1], corners[2], corners[3])   # Scalar+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)                     # [4] Chiral+[T]
    inv_norm4 = (1 / samples.scalar_norm_squared().squared()).mean(axis=0)    # Scalar+[T]
    # Pairing the oriented unit tetrahedral 4-volume with time and `chiral_coupling` preserves mirror covariance.
    tet_weight = (domain.tet_unit_vol.dual_inverse() ^ mv.t) & chiral_coupling   # Scalar+[T]
    omega_over_2pi2 = tet_weight * det4 * inv_norm4 / (12 * np.pi ** 2)       # Scalar+[T]
    return (domain.topology.incidence[3, 0].adjugate() * (omega_over_2pi2 * mv.scalar().dual() / 4)).sum(axis=0)


def baryon_vertex_density(domain: AtomDomain, field: Chiral) -> Scalar:
    """The vertex baryon density (`Scalar+[V]`) divides topological baryon charge by dual cell volume at each vertex."""
    rho_b = baryon_charge_density(domain, field, chiral_unit)                 # Antiscalar-[V]
    return rho_b.dual_inverse().abs() / domain.hodge[0]


def proton_charge_density(
    domain: AtomDomain,
    field: Chiral,
    e_charge: float,
) -> tuple[Antiscalar, Antiscalar, Antiscalar]:
    """Proton electric charge `Q = e * (I_3 + B / 2) = +e` splits into spin-half isotropic isospin density (`I_3 = +1/2`), Callan–Witten topological baryon charge (`B / 2 = +1/2`), and their sum (`Antiscalar-[V]`)."""
    topology = domain.topology
    corners = topology.incidence[3, 0] * field                                # [4] Chiral+[T]
    derivative = (domain.coframe * corners).sum(axis=0) / domain.radius       # SpatialGradient+[T]
    current = (derivative * corners.reverse()).restrict[3]                    # [4] SpatialCurrent+[T]
    temporal = mv.t ^ Rate                                                    # [] Current+ <- Rate+
    cross = temporal.anticommutator(current).restrict[4]                      # [4] (Quadrivector+ <- Rate+)[T]
    response = 2 * (-temporal + current.anticommutator(cross).cast(temporal.gatype.output_subspace))   # [4] (Current+ <- Rate+)[T]
    local_inertia = Rate.dual()((mv.t | response).cast(Rate))                 # [4] (Momentum- <- Rate+)[T]
    inertia_v = (topology.incidence[3, 0].adjugate() * (domain.volumes * local_inertia / 4)).sum(axis=0)   # (Momentum- <- Rate+)[V]

    # Averaging `I_3 = +1/2` over the three orthogonal isospin planes enforces the zero quadrupole moment of spin 1/2.
    rho_i3_raw = None
    for iso_plane in (0.5 * mv.de, 0.5 * mv.ea, 0.5 * mv.ad):
        unit_rate = iso_plane - (field >> iso_plane)                          # Rate+[V]
        unit_mom = inertia_v(unit_rate)                                       # Momentum-[V]
        unit_i3 = -(unit_rate & unit_mom).sites.sum()                         # [] Scalar+
        term = -(unit_rate & inertia_v((0.5 / unit_i3) * unit_rate)) / 3.0    # Scalar+[V]
        rho_i3_raw = term if rho_i3_raw is None else (rho_i3_raw + term)

    rho_b_raw = baryon_charge_density(domain, field, 0.5 * chiral_unit).dual_inverse()   # Scalar+[V]
    # Match the discrete quadrature baryon sum to exact `B / 2 = +1/2` so proton neutrality holds to machine precision.
    rho_b = (0.5 / rho_b_raw.sites.sum()) * rho_b_raw                         # Scalar+[V]
    rho_i3 = e_charge * rho_i3_raw * mv.scalar().dual()                       # Antiscalar-[V]
    rho_b_ant = e_charge * rho_b * mv.scalar().dual()                         # Antiscalar-[V]
    return rho_i3, rho_b_ant, rho_i3 + rho_b_ant


def alpha_charge_density(domain: AtomDomain, field: Chiral, e_charge: float) -> Antiscalar:
    """Closed-shell `B = 4` alpha electric charge `Q = +2 e` (`Antiscalar-[V]`) comes entirely from Callan–Witten topological baryon density `B / 2`."""
    rho_b_raw = baryon_charge_density(domain, field, 0.5 * chiral_unit).dual_inverse()   # Scalar+[V]
    rho_alpha = (2.0 * e_charge / rho_b_raw.sites.sum()) * rho_b_raw          # Scalar+[V]
    return rho_alpha * mv.scalar().dual()


def nuclear_rms_radius(domain: AtomDomain, charge_density: Antiscalar) -> Scalar:
    """The geodesic root-mean-square charge radius (`[] Scalar+`) measures the spread of `charge_density` around `origin`."""
    weight = charge_density.dual_inverse().abs()                              # Scalar+[V]
    angle = (mv.w & domain.vertices).clip(-1.0, 1.0).arccos()                 # Scalar+[V]
    distance = angle * domain.radius                                          # Scalar+[V]
    return ((weight * distance.squared()).sites.sum() / weight.sites.sum()).square_root()


# --- math: real t- + s+ electron field (MultiChain + ChainMap) ------------------------
def phase_rotor(phase: PhaseScalar) -> PhaseRotor:
    """A phase rotor (`[...] PhaseRotor+`) turns electron states by `phase` in the internal electric phase plane `sa`."""
    return (pmv.sa * (0.5 * phase)).exp().cast(PhaseRotor)


def gauge_rotor_chain(domain: AtomDomain, site_rotors: PhaseRotor) -> MultiChain:
    """A graded rotor `MultiChain` lifts vertex electromagnetic phase rotors onto every simplex via its anchor vertex."""
    site_field = site_rotors if site_rotors.gatype.fields else site_rotors.field()   # PhaseRotor+[V]
    return domain.topology.anchor(MultiChain(site_field))


def gauge_transform_edge_potential(domain: AtomDomain, chi_vertex: Scalar, a_edge: Scalar) -> Scalar:
    """A local gauge transformation shifts the edge potential by the vertex coboundary `a_edge + d0 * chi_vertex`."""
    return a_edge + domain.topology.d[0] * chi_vertex


def electron_operators(
    domain: AtomDomain,
    edge_potential: Scalar,
    charge: float,
    mass: float,
) -> ElectronOperators:
    """Phase-covariant simplicial electron derivative `ChainMap` operators act on real `Electron` `MultiChain` cochains in `s+ a+`."""
    a_phase = phase_ctx.include_from_algebra(edge_potential).batch()          # [E] Scalar+
    edge_rotors = phase_rotor(charge * a_phase)                               # [E] PhaseRotor+
    edge_transport = edge_rotors.reverse() >> Electron                        # [E] Electron- <- Electron-
    d_a = ChainMap.coboundary(domain.topology, edge_transport)

    hodge_p = domain.hodge.map(phase_ctx.include_from_algebra)
    hodge_map = ChainMap.diagonal(hodge_p * electron_metric)
    hodge_inv = ChainMap.diagonal((1 / hodge_p) * electron_metric_inv)
    m_da = hodge_map * d_a
    d_a_star = hodge_inv * m_da.adjugate()
    derivative = d_a - d_a_star
    mass_derivative = m_da - m_da.adjugate()
    dirac_plus = derivative + mass * Electron
    dirac_minus = hodge_inv * (hodge_map * dirac_plus).adjugate()

    return ElectronOperators(
        d_a=d_a,
        d_a_star=d_a_star,
        derivative=derivative,
        mass_derivative=mass_derivative,
        dirac_plus=dirac_plus,
        dirac_minus=dirac_minus,
        hodge_map=hodge_map,
        hodge_inverse=hodge_inv,
        edge_transport=edge_transport,
    )


def gauged_leapfrog_step(
    dirac_plus_start: ChainMap,
    dirac_minus_mid: ChainMap,
    dirac_plus_end: ChainMap,
    transport_first: MultiChain,
    transport_second: MultiChain,
    a_state: MultiChain,
    b_state: MultiChain,
    step: float,
) -> tuple[MultiChain, MultiChain]:
    """One synchronized real leapfrog step advances `(A, B)` across midpoint temporal voltage rotor chains with local phase covariance."""
    b_mid = b_state + (0.5 * step) * dirac_plus_start(a_state)
    a_half = transport_first >> a_state
    b_half = transport_first >> b_mid
    a_half_next = a_half - step * dirac_minus_mid(b_half)
    a_next = transport_second >> a_half_next
    b_pre = transport_second >> b_half
    b_next = b_pre + (0.5 * step) * dirac_plus_end(a_next)
    return a_next, b_next


def electron_charge_density(
    domain: AtomDomain,
    ops: ElectronOperators,
    a_state: MultiChain,
    b_state: MultiChain,
    charge: float,
) -> Antiscalar:
    """The conserved vertex electric charge density (`Antiscalar-[V]`) gathers Hodge-weighted electron probability across all simplex grades anchored at each vertex."""
    ma, mb = ops.hodge_map(a_state), ops.hodge_map(b_state)
    local_charge = MultiChain(*(
        charge * ((ma[grade] & a_state[grade]) + (mb[grade] & b_state[grade]))
        for grade in range(4)
    ))
    return ctx.include_from_algebra(domain.topology.anchor.adjugate()(local_charge)[0]) * mv.scalar().dual()


def electron_symplectic_charge(
    domain: AtomDomain,
    ops: ElectronOperators,
    a_state: MultiChain,
    b_state: MultiChain,
    charge: float,
    step: float,
) -> Antiscalar:
    """The staggered symplectic charge density (`Antiscalar-[V]`) includes the `-(step^2 / 4) ||L A||^2` shadow term conserved identically by explicit real leapfrog at uniform potential."""
    hodge_map = ops.hodge_map
    l_a = ops.dirac_plus(a_state)
    ma, mb, mla = hodge_map(a_state), hodge_map(b_state), hodge_map(l_a)
    shadow = 0.25 * step * step
    local_charge = MultiChain(*(
        charge * ((ma[grade] & a_state[grade]) + (mb[grade] & b_state[grade]) - shadow * (mla[grade] & l_a[grade]))
        for grade in range(4)
    ))
    return ctx.include_from_algebra(domain.topology.anchor.adjugate()(local_charge)[0]) * mv.scalar().dual()


def electron_probability_density(
    domain: AtomDomain,
    a_state: MultiChain,
    b_state: MultiChain,
) -> Scalar:
    """Vertex-projected electron probability density (`Scalar+[V]`) distributes per-grade complementary pairings `(electron_metric(a) & a) + (electron_metric(b) & b)` onto vertices."""
    local = MultiChain(*(
        ctx.include_from_algebra(
            (electron_metric(a_state[grade]) & a_state[grade])
            + (electron_metric(b_state[grade]) & b_state[grade])
        )
        for grade in range(4)
    ))
    return project_simplex_density_to_vertices(domain, local)


def electron_dipole_moment(
    domain: AtomDomain,
    ops: ElectronOperators,
    a_state: MultiChain,
    b_state: MultiChain,
    charge: float,
) -> Scalar:
    """Atomic electric dipole moment components (`[3] Scalar+`) pair vertex electron charge density with the three tangent planes around `origin`."""
    rho_v = electron_charge_density(domain, ops, a_state, b_state, charge).dual_inverse().batch()   # [V] Scalar+
    coords = tangent_planes[:, None] & domain.vertices.batch()[None, :]       # [3, V] Scalar+
    return (rho_v[None, :] * coords).sum(axis=-1) * domain.radius


def electron_noether_current(
    domain: AtomDomain,
    ops: ElectronOperators,
    x_state: MultiChain,
    y_state: MultiChain,
    charge: float,
) -> Antiscalar:
    """The local Noether edge current (`Antiscalar-[E]`) gathers anchor-shifted coboundary pairings so `(-d0.adjugate() * j_e) + d_t rho_e == 0`."""
    hodge_map = ops.hodge_map
    transport = ops.edge_transport
    flux = (
        ChainMap.coboundary_edge_pairing(domain.topology, hodge_map(x_state), y_state, transport)
        + ChainMap.coboundary_edge_pairing(domain.topology, hodge_map(y_state), x_state, transport)
    )                                                                         # Scalar+[E]
    return ctx.include_from_algebra(-charge * flux) * mv.scalar().dual()


def midpoint_leapfrog_step(
    domain: AtomDomain,
    ops: ElectronOperators,
    phi_chain: MultiChain,
    a_state: MultiChain,
    b_state: MultiChain,
    charge: float,
    step: float | Scalar,
    n_iterations: int,
) -> tuple[MultiChain, MultiChain, Antiscalar]:
    """One converged symplectic Gauss–Seidel midpoint step advances `(d_t + q phi J) A = (D_A - m) B` and `(d_t + q phi J) B = (D_A + m) A`, producing `(a_next, b_next, j_half)` with finite-step Noether continuity even in a steep nuclear electrostatic well."""
    dirac_plus, dirac_minus = ops.dirac_plus, ops.dirac_minus
    step_p = phase_ctx.include_from_algebra(step) if isinstance(step, type(mv.scalar())) else step
    half_angle = (0.5 * step_p * charge) * phi_chain
    # Closed-form Cayley inverse `(1 + alpha * J)^{-1} = (1 - alpha * J) / (1 + alpha^2)` in `s+a+`.
    inv_denom = half_angle.map(lambda angle: 1 / (1 + angle.squared()))

    a_mid, b_mid = a_state, b_state
    for _ in range(n_iterations):
        rhs_a = a_state - (0.5 * step_p) * dirac_minus(b_mid)
        a_mid = inv_denom * (rhs_a - half_angle * charge_turn(rhs_a))
        rhs_b = b_state + (0.5 * step_p) * dirac_plus(a_mid)
        b_mid = inv_denom * (rhs_b - half_angle * charge_turn(rhs_b))

    a_next = 2 * a_mid - a_state
    b_next = 2 * b_mid - b_state
    j_half = electron_noether_current(domain, ops, 2 * a_mid, b_mid, charge)  # Antiscalar-[E]
    return a_next, b_next, j_half


# --- math: relativistic bound-state spectroscopy and shell identification -------------
def relativistic_hamiltonian(
    domain: AtomDomain,
    phi_vertex: Scalar,
    charge: float,
    mass: float,
) -> tuple[ChainMap, ChainMap]:
    """The symmetric electron `ChainMap` `M * (q * phi + m * Gamma + Gamma * D)` and its Hodge metric `M` halve the eigensystem under simplicial grade parity `Gamma`."""
    d_op = domain.topology.coboundary * Scalar
    gamma = ChainMap.parity(domain.n_elements)
    m_op = ChainMap.diagonal(domain.hodge * Scalar.dual())
    half_kin = m_op * gamma * d_op
    phi_chain = lift_vertex_potential(domain, phi_vertex, True)
    m_hamiltonian = m_op * (ChainMap.diagonal(charge * phi_chain) + mass * gamma) + half_kin + half_kin.adjugate()
    return m_hamiltonian, m_op


def bound_electron_modes(
    domain: AtomDomain,
    phi_vertex: Scalar,
    charge: float,
    mass: float,
    shift_fraction: float,
    n_modes: int,
) -> tuple[Scalar, MultiChain]:
    """Bound electron energies (`[n_modes] Scalar+`) and `M`-orthonormal `MultiChain` eigenmodes are solved near `shift_fraction * mass`."""
    m_hamiltonian, m_op = relativistic_hamiltonian(domain, phi_vertex, charge, mass)
    template = MultiChain.zeros(ctx, domain.n_elements, Scalar)
    return solve_chain_eigh(m_hamiltonian, m_op, template, shift_fraction * mass, n_modes)


def identify_hydrogenic_shells(
    domain: AtomDomain,
    phi_vertex: Scalar,
    charge: float,
    mass: float,
    low_shift_fraction: float,
    high_shift_fraction: float,
    n_low_modes: int,
    n_high_modes: int,
) -> dict[str, object]:
    """Shell classification identifies the nodeless `1s` ground state, the three-fold degenerate `(2p_x, 2p_y, 2p_z)` dipole triplet, and the radially noded `2s` shell by `MultiChain` Hodge norms, central values, and dipole pairings."""
    north = domain.north_index
    m_op = ChainMap.diagonal(domain.hodge * Scalar.dual())
    w_v = domain.hodge[0].batch()                                             # [V] Scalar+

    def classify_batch(modes: MultiChain):
        verts_m = modes[0].batch()                                            # [...] Scalar+
        total_sq = m_op(modes) & modes                                        # [...] Scalar+
        g0_share = (m_op(modes.grade(0)) & modes.grade(0)) / total_sq         # [...] Scalar+
        v_max = verts_m.abs().max(axis=-1)                                    # [...] Scalar+
        center_ratio = verts_m[:, north].abs() / v_max                        # [...] Scalar+
        center_sign = where(verts_m[:, north] >= 0, verts_m[:, north] * 0 + 1, verts_m[:, north] * 0 - 1)   # [...] Scalar+
        same_sign = (w_v * verts_m * center_sign[:, None]).sum(axis=-1) / (w_v * verts_m.abs()).sum(axis=-1)   # [...] Scalar+
        return g0_share, center_ratio, same_sign

    def normalize_mode(mode: MultiChain, fix_center_sign: bool) -> MultiChain:
        unit_mode = mode / (m_op(mode) & mode).square_root()
        if fix_center_sign and unit_mode[0].batch()[north] < 0:
            unit_mode = -unit_mode
        return unit_mode

    ev_lo, modes_lo = bound_electron_modes(domain, phi_vertex, charge, mass, low_shift_fraction, n_low_modes)
    g0_lo, c_lo, s_lo = classify_batch(modes_lo)
    idx_1s = int(np.flatnonzero((ev_lo < mass) & (g0_lo > 0.70) & (c_lo > 0.50) & (s_lo > 0.70))[0])
    e_1s = ev_lo[idx_1s]                                                      # [] Scalar+
    psi_1s = normalize_mode(modes_lo.map(lambda c: c[idx_1s]), True)

    ev_hi, modes_hi = bound_electron_modes(domain, phi_vertex, charge, mass, high_shift_fraction, n_high_modes)
    g0_hi, c_hi, s_hi = classify_batch(modes_hi)
    cand_2s = np.flatnonzero((ev_hi < mass) & (ev_hi > e_1s + 1e-4) & (g0_hi > 0.70) & (c_hi > 0.25) & (s_hi < 0.65))
    idx_2s = int(cand_2s[0])
    e_2s = ev_hi[idx_2s]                                                      # [] Scalar+
    psi_2s = normalize_mode(modes_hi.map(lambda c: c[idx_2s]), True)

    # Select the lowest-energy three-fold 2p multiplet below the electron rest mass.
    cand_2p = np.flatnonzero((ev_hi < mass) & (ev_hi > e_1s + 1e-4) & (g0_hi > 0.30) & (c_hi < 0.05))
    idx_2p = cand_2p[:3]
    e_2p_triplet = ev_hi[idx_2p]                                              # [3] Scalar+
    p_raw = modes_hi.map(lambda c: c[idx_2p])
    p_raw = p_raw / (m_op(p_raw) & p_raw).square_root()

    # Align the three degenerate 2p eigenmodes directly onto the `(x, y, z)` dipole directions via plane pairings.
    dip_coords = tangent_planes[:, None] & domain.vertices.batch()[None, :]   # [3, V] Scalar+
    overlaps = (w_v[None, None, :] * p_raw[0].batch()[:, None, :] * dip_coords[None, :, :]).sum(axis=-1)   # [3, 3] Scalar+
    aligned_2p = tuple(
        normalize_mode(p_raw.map(lambda c, ax=axis_i: (overlaps[:, ax, None] * c.batch()).sum(axis=0).field()), False)
        for axis_i in range(3)
    )

    r_v = ((mv.w & domain.vertices).clip(-1.0, 1.0).arccos() * domain.radius).batch()   # [V] Scalar+

    def mean_radius(mode: MultiChain) -> Scalar:
        dens = w_v * mode[0].batch().squared()                                # [V] Scalar+
        return (dens * r_v).sum() / dens.sum()

    return dict(
        e_1s=e_1s,
        e_2p_triplet=e_2p_triplet,
        e_2p=e_2p_triplet.mean(),
        e_2s=e_2s,
        psi_1s=psi_1s,
        psi_2p=aligned_2p,
        psi_2s=psi_2s,
        r_1s=mean_radius(psi_1s),
        r_2p=mean_radius(aligned_2p[0]),
        r_2s=mean_radius(psi_2s),
    )


def embed_relativistic_mode(mode_chain: MultiChain, phase_angle: float) -> tuple[MultiChain, MultiChain]:
    """Embedding turns a scalar `MultiChain` eigenmode into a two-component `(A, B)` state at `phase_angle` in `s+ a+`."""
    mode_p = mode_chain.map(phase_ctx.include_from_algebra)
    turn = phase_rotor(pmv.scalar([phase_angle]))                             # [] PhaseRotor+
    scale = 1.0 / np.sqrt(2.0)
    a_state = (turn >> real_electron) * (scale * mode_p)
    b_state = -(turn >> phase_electron) * (scale * mode_p.involute())
    return a_state, b_state


def orbiting_dipole_superposition(
    psi_1s: MultiChain,
    psi_2p: tuple[MultiChain, MultiChain, MultiChain],
) -> tuple[MultiChain, MultiChain]:
    """The orbiting atomic dipole superposition combines `1s` with `2p_x` in phase and `2p_y` quarter-turned in the electric phase plane `sa`."""
    a_1s, b_1s = embed_relativistic_mode(psi_1s, 0.0)
    a_2px, b_2px = embed_relativistic_mode(psi_2p[0], 0.0)
    a_2py, b_2py = embed_relativistic_mode(psi_2p[1], 0.5 * np.pi)
    c_s = 1.0 / np.sqrt(2.0)
    c_p = 0.5
    return c_s * a_1s + c_p * a_2px + c_p * a_2py, c_s * b_1s + c_p * b_2px + c_p * b_2py


def evolve_coupled_atom(
    domain: AtomDomain,
    maxwell: MaxwellOperators,
    phi_nucleus: Scalar,
    rho_static: Antiscalar,
    initial_a: MultiChain,
    initial_b: MultiChain,
    electron_charge: float,
    electron_mass: float,
    dt: float | Scalar,
    n_frames: int,
    n_substeps: int,
    n_picard: int,
) -> Iterator[tuple[MultiChain, MultiChain, Scalar, Antiscalar]]:
    """Each yielded `(A, B, a_edge, pi_edge)` tuple records one frame of coupled electron midpoint leapfrog and spacetime Maxwell evolution on a neutral closed three-sphere.

    The electron evolves in the static nuclear potential `phi_nucleus` while its Noether current `j_half` drives live photon fields `(electric ^ t) + magnetic`, preserving Gauss's law at every step. Subtracting the curl-free initial Coulomb field `e_edge0` when advancing `a_edge` keeps the photon field unchanged while avoiding pure-gauge drift.
    """
    zero_edge = mv.scalar(np.zeros((domain.n_elements[1], 1))).field()        # Scalar+[E]
    ops = electron_operators(domain, zero_edge, electron_charge, electron_mass)
    phi_chain_p = lift_vertex_potential(domain, phi_nucleus, True).map(phase_ctx.include_from_algebra)

    a_state, b_state = initial_a, initial_b
    rho_initial = electron_charge_density(domain, ops, a_state, b_state, electron_charge)   # Antiscalar-[V]
    _, pi_edge, e_edge0 = solve_electrostatic(domain, maxwell, rho_static + rho_initial)
    a_edge = zero_edge                                                        # Scalar+[E]

    step = dt / n_substeps
    a_half = zero_edge                                                        # Scalar+[E]
    yield a_state, b_state, a_edge, pi_edge

    for _ in range(n_frames - 1):
        for _ in range(n_substeps):
            a_state, b_state, j_half = midpoint_leapfrog_step(
                domain, ops, phi_chain_p, a_state, b_state, electron_charge, step, n_picard,
            )
            # Discrete Ampère–Maxwell and Maxwell induction leapfrog: `K_B(d0) == 0` preserves Gauss's law identically.
            pi_edge = pi_edge + step * (maxwell.magnetic_stiffness(a_half) - j_half)   # Antiscalar-[E]
            e_edge = maxwell.electric_mass.solve(pi_edge)                     # Scalar+[E]
            e_dynamic = e_edge - e_edge0                                      # Scalar+[E]
            a_edge = a_half - (0.5 * step) * e_dynamic                        # Scalar+[E]
            a_half = a_half - step * e_dynamic                                # Scalar+[E]
        yield a_state, b_state, a_edge, pi_edge
