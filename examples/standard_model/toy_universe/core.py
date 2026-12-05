"""Fourteen-dimensional toy universe on a focused simplicial three-sphere.

One fourteen-dimensional real geometric algebra spans spacetime alongside weak-mass and colour-lepton internal
directions, holding a complete generation of sixteen fermions inside one minimal left ideal on a closed
simplicial three-sphere. Four bosonic interaction sectors evolve live alongside the fermions on a focused
hypercube-boundary three-sphere, comprising a topological baryon-one Skyrmion proton in the four weak-mass
directions, a discrete Maxwell electromagnetic field, a charged `W` boson field coupled to the left-handed
lepton doublet, and a non-abelian Yang–Mills gluon field acting on triangular faces and coupled two-way to a
three-colour quark packet.

The algebra over `x+ y+ z+ t- s+ a+ d+ e+ r+ g+ b+ u+ v+ w+` forms `ideal_projector` from four commuting
involutions with right-hand phase plane `phase_plane = sa`. One universal electric-charge bivector
`electric_charge = 0.5 * de - (1 / 6) * (ru + gv + bw)` assigns charges `+2/3`, `0`, `-1/3`, and `-1` across
all sixteen states. The Higgs mass operator `lepton_mass_operator = charged_lepton_projector * s` couples
left- and right-handed charged electrons while leaving neutrinos strictly massless. On this simplicial
three-sphere, left and right denote even and odd grades in the ten internal directions, while spatial mirror
reflection under `x >>` is shown in `electroweak_higgs`. Two charged weak ladder bivectors (`weak_ladder`,
`weak_ladder_phase`) rotate into each other under `electric_charge`, annihilate every right-handed state, and
couple dynamically to a charged `W` field in the `de` weak-isospin plane whose action factors into two
commuting simple-plane rotors while conserving total electric charge `Q_lepton + Q_W` and discrete Gauss's
law. Eight gluon bivectors evolve through simplicial Yang–Mills dynamics on the three-sphere's faces using
`ChainMap.coboundary` and `ChainMap.coboundary_edge_pairing`, mix the three colour components of a trapped
quark packet, and annihilate every lepton.

In conventional matrix notation, one Standard Model generation is assembled from separate representations
of $\\mathrm{SU}(3)_C \\times \\mathrm{SU}(2)_L \\times \\mathrm{U}(1)_Y$, electric charge
$Q = T_3 + Y/2$ is assigned per multiplet, and relativistic fermion evolution is written with an explicit
imaginary unit via $i \\partial_t \\psi = H \\psi$.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import reduce
import gc
from operator import add
import time
from typing import NamedTuple

import jax
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from examples.util import shapes
from numga import Algebra, JaxContext, NumpyContext, stack, where
from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor
from numga.sparse import SparseExtensor, spdiag
from numga.topology import Simplicial, reverse_orientation

jax.config.update("jax_enable_x64", True)

# =============================================================================
# Unified 14D real Clifford algebra and companion subalgebras
# =============================================================================

# Spacetime (x+y+z+t-), weak/mass (s+a+d+e+), and colour/lepton (r+g+b+u+v+w+) in Cl(13, 1).
ga = Algebra("x+y+z+t-s+a+d+e+r+g+b+u+v+w+")
ctx = NumpyContext(ga)
jax_ctx = JaxContext(ga)
mv = ctx.multivector
jmv = jax_ctx.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+

# Four-dimensional Euclidean ambient algebra holding the closed simplicial three-sphere.
space_ga = Algebra("x+y+z+w+")
space_ctx = NumpyContext(space_ga)
space_jax_ctx = JaxContext(space_ga)
smv = space_ctx.multivector
jsmv = space_jax_ctx.multivector

SpaceScalar = space_ga.gatype.scalar()                                        # Scalar+
Plane = space_ga.gatype.vector()                                              # Vector+
Point = Plane.derive.dual                                                     # Antivector-
Motor = space_ga.gatype.rotor()                                               # Rotor+

origin = smv.w.dual()                                                         # [] Point-
spatial_planes = stack((smv.w, smv.x, smv.y, smv.z))                          # [4] Plane+
tangent_planes = stack((smv.x, smv.y, smv.z))                                 # [3] Plane+

# Four-dimensional Euclidean weak-mass subalgebra holding the live B = +1 Skyrmion proton field.
sade_ga = Algebra("s+a+d+e+")
sade_ctx = NumpyContext(sade_ga)
sade_jax_ctx = JaxContext(sade_ga)
dmv = sade_ctx.multivector
jdmv = sade_jax_ctx.multivector

SadeScalar = sade_ga.gatype.scalar()                                          # Scalar+
SadeVector = sade_ga.gatype.vector()                                          # Vector+

# Six-dimensional Euclidean colour subalgebra holding live SU(3)_C link rotors and chromoelectric bivectors.
color_ga = Algebra("r+g+b+u+v+w+")
color_ctx = NumpyContext(color_ga)
color_jax_ctx = JaxContext(color_ga)
cmv = color_ctx.multivector
jcmv = color_jax_ctx.multivector

ColorScalar = color_ga.gatype.scalar()                                        # Scalar+
ColorVector = color_ga.gatype.vector()                                        # Vector+
ColorAntivector = ColorVector.derive.dual                                     # Antivector-
ColorBivector = color_ga.gatype.bivector()                                    # Bivector+
ColorRotor = color_ga.gatype.even()                                           # Even+
ColorEndomorphism = color_ga.gatype((ColorVector, ColorVector))
ColorAntivectorMap = color_ga.gatype((ColorAntivector, ColorAntivector))

# =============================================================================
# 14D Standard Model generators, Higgs mass coupling, and 16-state ideal basis
# =============================================================================

# Minimal left ideal projector in the ten internal Euclidean directions and right-hand phase plane.
ideal_projector = (1 - mv.sade) * (1 - mv.rugv) * (1 - mv.rubw) * (1 - mv.deru) * (1 / 16)   # [] Even+
phase_plane = mv.sa                                                           # [] Bivector+
weak_charge_plane = mv.de                                                     # [] Bivector+
higgs_direction = mv.s                                                        # [] Vector+
left_chirality_projector = 0.5 * (1 - mv.sade)                                # [] Even+
WField = (mv.scalar() + weak_charge_plane).gatype                             # Even+

# Electroweak isospin, baryon-minus-lepton number, hypercharge, and universal electric-charge bivector.
weak_isospin_left = 0.25 * (mv.sa + mv.de)                                    # [] Bivector+
weak_isospin_right = -0.25 * (mv.sa - mv.de)                                  # [] Bivector+
baryon_minus_lepton = -(1 / 3) * (mv.ru + mv.gv + mv.bw)                      # [] Bivector+
hypercharge = 2 * weak_isospin_right + baryon_minus_lepton                    # [] Bivector+
electric_charge = 0.5 * mv.de - (1 / 6) * (mv.ru + mv.gv + mv.bw)             # [] Bivector+

# Chiral left-handed weak ladder bivectors satisfying `[electric_charge, W1] == -W2` and `[electric_charge, W2] == +W1`.
weak_ladder = 0.25 * (mv.sd - mv.ae)                                          # [] Bivector+
weak_ladder_phase = 0.25 * (mv.se + mv.ad)                                    # [] Bivector+

# Eight colour-mixing SU(3)_C gluon bivectors annihilating every lepton identically.
gluon_rg = 0.5 * (mv.rg + mv.uv)                                              # [] Bivector+
gluon_gb = 0.5 * (mv.gb + mv.vw)                                              # [] Bivector+
gluon_br = -0.5 * (mv.rb + mv.uw)                                             # [] Bivector+
gluons = stack((
    gluon_rg,
    0.5 * (mv.rv + mv.gu),
    0.5 * (mv.ru - mv.gv),
    -gluon_br,
    0.5 * (mv.rw + mv.bu),
    gluon_gb,
    0.5 * (mv.gw + mv.bv),
    (1 / np.sqrt(12)) * (mv.ru + mv.gv - 2 * mv.bw),
))                                                                            # [8] Bivector+

# Companion 6D SU(3)_C gluon generators, orthogonal Lie-algebra projection extensor, and signed vector basis.
color_gluons = stack(tuple(color_ctx.include_from_algebra(gluons[a]).cast(ColorBivector) for a in range(8)))  # [8] ColorBivector+
su3_project = (2 * color_gluons * color_gluons.scalar_product(ColorBivector)).sum(axis=0)                     # [] ColorBivector+ <- ColorBivector+
color_vec_basis = stack((cmv.r, -cmv.u, -cmv.g, cmv.v, cmv.b, -cmv.w))        # [6] ColorVector+

# Four-blade colour Casimir projector (`1` on all quarks, `0` on all leptons).
colour_casimir = (gluons * gluons).sum(axis=0)                                # [] Even+
quark_projector = (-3.0 / 16.0) * colour_casimir                              # [] Even+
lepton_projector = 1 - quark_projector                                        # [] Even+

# Charged-lepton projector (`1` on e_L and e_R, `0` on massless nu_L and nu_R) and Higgs mass coupling `e_L <-> e_R`.
charged_lepton_projector = -(electric_charge * electric_charge)               # [] Even+
lepton_mass_operator = charged_lepton_projector * higgs_direction             # [] Odd+

# Complete 16-state generation basis, scaled by 4 so every basis state and its phase partner have unit norm.
nu_left = 4 * ideal_projector                                                 # [] Even+
e_left = 4 * mv.sd * ideal_projector                                          # [] Even+
u_red_left = 4 * mv.gb * ideal_projector                                      # [] Even+
u_green_left = 4 * mv.rb * ideal_projector                                    # [] Even+
u_blue_left = 4 * mv.rg * ideal_projector                                     # [] Even+
d_red_left = 4 * mv.sd * mv.gb * ideal_projector                              # [] Even+
d_green_left = 4 * mv.sd * mv.rb * ideal_projector                            # [] Even+
d_blue_left = 4 * mv.sd * mv.rg * ideal_projector                             # [] Even+

nu_right = 4 * mv.s * ideal_projector                                         # [] Odd+
e_right = 4 * mv.d * ideal_projector                                          # [] Odd+
u_red_right = 4 * mv.s * mv.gb * ideal_projector                              # [] Odd+
u_green_right = 4 * mv.s * mv.rb * ideal_projector                            # [] Odd+
u_blue_right = 4 * mv.s * mv.rg * ideal_projector                             # [] Odd+
d_red_right = 4 * mv.d * mv.gb * ideal_projector                              # [] Odd+
d_green_right = 4 * mv.d * mv.rb * ideal_projector                            # [] Odd+
d_blue_right = 4 * mv.d * mv.rg * ideal_projector                             # [] Odd+

# Massive Dirac electron eigenstate of `lepton_mass_operator` (`lepton_mass_operator * e_dirac == +e_dirac`).
e_dirac = (e_left + e_right) / np.sqrt(2.0)                                   # [] Multivector+

generation_states = (
    ("nu_L", nu_left, "L"),
    ("e_L", e_left, "L"),
    ("u_rL", u_red_left, "L"),
    ("u_gL", u_green_left, "L"),
    ("u_bL", u_blue_left, "L"),
    ("d_rL", d_red_left, "L"),
    ("d_gL", d_green_left, "L"),
    ("d_bL", d_blue_left, "L"),
    ("nu_R", nu_right, "R"),
    ("e_R", e_right, "R"),
    ("u_rR", u_red_right, "R"),
    ("u_gR", u_green_right, "R"),
    ("u_bR", u_blue_right, "R"),
    ("d_rR", d_red_right, "R"),
    ("d_gR", d_green_right, "R"),
    ("d_bR", d_blue_right, "R"),
)

# Closed minimal-ideal subspaces: charged leptons (64 blades), Higgs-coupled leptons (96), quark triplet (96), unified atom (160).
charged_lepton_sector = (
    e_left + e_left * phase_plane
    + e_right + e_right * phase_plane
)                                                                             # [] Multivector+
lepton_higgs_sector = (
    charged_lepton_sector
    + nu_left + nu_left * phase_plane
)                                                                             # [] Multivector+
quark_triplet_sector = (
    u_red_left + u_red_left * phase_plane
    + u_green_left + u_green_left * phase_plane
    + u_blue_left + u_blue_left * phase_plane
)                                                                             # [] Even+
unified_atom_sector = (
    quark_triplet_sector
    + charged_lepton_sector
)                                                                             # [] Multivector+

ChargedLepton = charged_lepton_sector.gatype                                  # Multivector+
LeptonHiggs = lepton_higgs_sector.gatype                                      # Multivector+
UnifiedAtom = unified_atom_sector.gatype                                      # Multivector+

quark_basis_six = stack((
    u_red_left, u_red_left * phase_plane,
    u_green_left, u_green_left * phase_plane,
    u_blue_left, u_blue_left * phase_plane,
))                                                                            # [6] Even+
quark_basis_six_rev = stack(tuple(quark_basis_six[i].reverse() for i in range(6)))   # [6] Even+

# Commuting simple-plane factors of `-electric_charge = -0.5 * de + (1/6) * (ru + gv + bw)`.
em_plane_weights = (
    (-0.5, mv.de),
    (1.0 / 6.0, mv.ru),
    (1.0 / 6.0, mv.gv),
    (1.0 / 6.0, mv.bw),
)


@dataclass(frozen=True)
class SphereDomain:
    """Oriented focused closed three-sphere simplicial topology carrying coframes, barycentric Hodge
    weights, geodesic radii, and tetrahedral tangential Gram matrices."""

    topology: Simplicial
    vertices: Point                                                           # Point-[V]
    coframe: Plane                                                            # [4] Plane+[T]
    volumes: SpaceScalar                                                      # SpaceScalar+[T]
    hodge: MultiChain
    radii: SpaceScalar                                                        # SpaceScalar+[V]
    radius: float
    tet_gram: SpaceScalar                                                     # [4, 4] SpaceScalar+[T]
    physical_volumes: SpaceScalar                                             # SpaceScalar+[T]
    north_index: int
    antipode_index: int

    @property
    def n_elements(self) -> tuple[int, int, int, int]:
        """Simplex counts `(V, E, F, T)` across the four grades of the simplicial three-sphere."""
        return self.topology.n_elements

    @property
    def n_grades(self) -> int:
        """Number of simplicial grades (`4` for a three-dimensional tetrahedral topology)."""
        return len(self.topology.n_elements)


class AlgebraChecks(NamedTuple):
    """Commutator, Higgs mass coupling, weak charge-ladder, projector, and annihilation residuals."""

    max_charge_error: Scalar                                                  # [] Scalar+
    max_gluon_lepton_error: Scalar                                            # [] Scalar+
    max_weak_right_error: Scalar                                              # [] Scalar+
    higgs_el_to_er_error: Scalar                                              # [] Scalar+
    higgs_er_to_el_error: Scalar                                              # [] Scalar+
    higgs_nu_massless_error: Scalar                                           # [] Scalar+
    higgs_charge_commutator_error: Scalar                                     # [] Scalar+
    higgs_self_adjoint_error: Scalar                                          # [] Scalar+
    weak_charge_commutator_w1: Scalar                                         # [] Scalar+
    weak_charge_commutator_w2: Scalar                                         # [] Scalar+
    weak_e_to_nu_error: Scalar                                                # [] Scalar+
    gluon_rg_error: Scalar                                                    # [] Scalar+
    gluon_gb_error: Scalar                                                    # [] Scalar+
    projector_error: Scalar                                                   # [] Scalar+


class SkyrmeDynamics(NamedTuple):
    """Compiled pure-GA Skyrme energy, tangent gradient, geodesic velocity-Verlet stepper, and vertex mass."""

    total_energy: Callable[[SadeVector, SadeVector], SadeScalar]
    tangent_gradient: Callable[[SadeVector], SadeVector]
    verlet_step: Callable[[SadeVector, SadeVector, float], tuple[SadeVector, SadeVector]]
    vertex_mass: SadeScalar                                                   # SadeScalar+[V]


class ElectronShells(NamedTuple):
    """Bound relativistic `1s`, `2p` dipole triplet, and `2s` electron shells."""

    e_1s: SpaceScalar                                                         # [] SpaceScalar+
    e_2p_triplet: SpaceScalar                                                 # [3] SpaceScalar+
    e_2p: SpaceScalar                                                         # [] SpaceScalar+
    e_2s: SpaceScalar                                                         # [] SpaceScalar+
    electron_1s: MultiChain
    electron_2p: tuple[MultiChain, MultiChain, MultiChain]


class WScatteringFrame(NamedTuple):
    """One dynamical frame of live `W^+` scattering, Higgs `e_L <-> e_R`, and simplicial Maxwell."""

    a_state: MultiChain
    b_state: MultiChain
    w_field: WField                                                           # WField+[V]
    w_momentum: WField                                                        # WField+[V]
    w_density: SpaceScalar                                                    # SpaceScalar+[V]
    a_em: SpaceScalar                                                         # SpaceScalar+[E]
    pi_em: SpaceScalar                                                        # SpaceScalar+[E]
    q_lepton: Scalar                                                          # [] Scalar+
    q_w: Scalar                                                               # [] Scalar+
    gauss_error: SpaceScalar                                                  # [] SpaceScalar+
    maxwell_e_elec: SpaceScalar                                               # [] SpaceScalar+
    maxwell_e_mag: SpaceScalar                                                # [] SpaceScalar+


class YangMillsGaussCheck(NamedTuple):
    """Max non-abelian covariant Gauss residual and relative energy drift under simplicial gluon leapfrog."""

    max_gauss_residual: ColorScalar                                           # [] ColorScalar+
    max_energy_drift: ColorScalar                                             # [] ColorScalar+


class UnifiedAtomFrame(NamedTuple):
    """One dynamical frame of the unified 160-blade 14D atom, breathing Skyrmion, and live gluons."""

    a_state: MultiChain
    b_state: MultiChain
    mass_direction: SadeVector                                                # SadeVector+[V]
    u_edge: ColorRotor                                                        # ColorRotor+[E]
    e_gluon: ColorBivector                                                    # ColorBivector+[E]
    wilson_curvature: SpaceScalar                                             # SpaceScalar+[V]
    gluon_density: SpaceScalar                                                # SpaceScalar+[V]
    ym_e_elec: ColorScalar                                                    # [] ColorScalar+
    ym_e_mag: ColorScalar                                                     # [] ColorScalar+
    skyrmion_winding: SadeScalar                                              # [] SadeScalar+
    skyrmion_radius: SpaceScalar                                              # [] SpaceScalar+


class GaugeInvarianceCheck(NamedTuple):
    """Local colour gauge-invariance residuals for quark density, baryon singlet, and electron neutrality."""

    quark_density_invariance: Scalar                                          # [] Scalar+
    baryon_singlet_invariance: Scalar                                         # [] Scalar+
    electron_colour_blindness: Scalar                                         # [] Scalar+


class WidthBenchmark(NamedTuple):
    """Measured single-core JAX leapfrog step latency and double-precision state footprint across 14D widths."""

    labels: tuple[str, ...]
    widths: np.ndarray                                                        # [...]
    step_ms: np.ndarray                                                       # [...]
    compile_s: np.ndarray                                                     # [...]
    state_mb: np.ndarray                                                      # [...]
    total_simplices: int


# --- numeric escape -------------------------------------------------------------------
def scalar_gradient(energy: Callable[[Extensor], Extensor]) -> Callable[[Extensor], Extensor]:
    """Differentiates a scalar-valued pure-GA energy functional with respect to its extensor argument."""
    return jax.grad(lambda state: energy(state).to_array().sum())


def solve_chain_eigh(
    operator: ChainMap,
    hodge: ChainMap,
    template: MultiChain,
    shift: float,
    n_modes: int,
) -> tuple[SpaceScalar, MultiChain]:
    """Shift-invert generalized eigensolving of a symmetric scalar `ChainMap` `operator` under
    positive-definite `hodge` near `shift` returns `n_modes` `hodge`-orthonormal eigenmodes in a
    batched `MultiChain` (`[n_modes] SpaceScalar+`, `MultiChain([n_modes])`)."""
    counts = tuple(len(template[grade].batch()) for grade in range(len(template)))
    offsets = np.cumsum((0,) + counts)
    total = int(offsets[-1])
    unit = smv.scalar()                                                       # [] SpaceScalar+

    def to_csc(chain_map: ChainMap):
        rows_parts, cols_parts, vals_parts = [], [], []
        for (dst, src), block in chain_map.blocks.items():
            entries = (block.cells(unit) & unit).to_array() if isinstance(block, SparseExtensor) else block.cells
            rows_parts.append(block.rows + offsets[dst])
            cols_parts.append(block.columns + offsets[src])
            vals_parts.append(np.asarray(entries, dtype=float).ravel())
        rows_all = np.concatenate(rows_parts)
        cols_all = np.concatenate(cols_parts)
        vals_all = np.concatenate(vals_parts)
        return coo_matrix((vals_all, (rows_all, cols_all)), shape=(total, total)).tocsc()

    values, vectors = eigsh(to_csc(operator), k=n_modes, M=to_csc(hodge), sigma=shift)
    order = np.argsort(values)
    return smv.scalar(values[order, None]), template.unpack(vectors[:, order].T)


# --- plumbing -------------------------------------------------------------------------
def barycentric_hodge_weights(
    topology: Simplicial,
    edge_steps: Point,
    volumes: SpaceScalar,
) -> MultiChain:
    """Positive geometric barycentric Hodge weights `m_k = |*sigma_k| / |sigma_k|` spanning vertices,
    edges, faces, and tetrahedra in one graded `MultiChain`."""
    tet_edges = topology.oriented[3, 1] * edge_steps                          # [6] Point-[T]
    rel = stack((tet_edges[0] * 0, tet_edges[0], tet_edges[1], tet_edges[2])) # [4] Point-[T]
    barycenter_tet = rel.mean(axis=0)                                         # Point-[T]

    edge_length = edge_steps.dual_inverse().norm()                            # SpaceScalar+[E]
    face_sides = topology.boundary[2, 1] * edge_steps                         # [3] Point-[F]
    face_area = (face_sides[0] & face_sides[1]).dual_inverse().norm() / 2     # SpaceScalar+[F]

    m0 = (topology.incidence[3, 0].adjugate() * (volumes / 4)).sum(axis=0)    # SpaceScalar+[V]

    face_corners = topology.corners[3, 2]
    barycenter_face = (rel[face_corners[0]] + rel[face_corners[1]] + rel[face_corners[2]]) / 3   # [4] Point-[T]
    face_dual_leg = (barycenter_tet[None] - barycenter_face).dual_inverse().norm()               # [4] SpaceScalar+[T]
    m2 = (topology.incidence[3, 2].adjugate() * face_dual_leg).sum(axis=0) / face_area           # SpaceScalar+[F]

    edge_tails, edge_heads = topology.corners[3, 1]
    barycenter_edge = (rel[edge_tails] + rel[edge_heads]) / 2                 # [6] Point-[T]
    opposite_faces = topology.complements[3, 1]
    tri_first = ((barycenter_face[opposite_faces[0]] - barycenter_edge)
                 & (barycenter_tet[None] - barycenter_edge)).dual_inverse().norm() / 2   # [6] SpaceScalar+[T]
    tri_second = ((barycenter_face[opposite_faces[1]] - barycenter_edge)
                  & (barycenter_tet[None] - barycenter_edge)).dual_inverse().norm() / 2  # [6] SpaceScalar+[T]
    m1 = (topology.incidence[3, 1].adjugate() * (tri_first + tri_second)).sum(axis=0) / edge_length   # SpaceScalar+[E]

    m3 = 1 / volumes                                                          # SpaceScalar+[T]
    return MultiChain(m0, m1, m2, m3)


def build_sphere_domain(topology: Simplicial, vertices: Point, radius: float) -> SphereDomain:
    """Outward-oriented tetrahedral coframes, positive barycentric Hodge weights, geodesic radii, and
    tangential Gram matrices assemble a closed simplicial three-sphere."""
    corners = topology.incidence[3, 0] * vertices                             # [4] Point-[T]
    facing = topology.off[3, 0] * vertices                                    # [3, 4] Point-[T]
    facets = facing[0] & facing[1] & facing[2]                                # [4] Plane-[T]
    simplex_join = facets[0] & corners[0]                                     # SpaceAntiscalar-[T]
    coframe = facets / (facets & corners)                                     # [4] Plane+[T]
    volumes = simplex_join.dual_inverse().norm() * (radius ** 3 / 6)          # SpaceScalar+[T]
    edge_steps = (topology.d[0] * vertices) * radius                          # Point-[E]
    hodge = barycentric_hodge_weights(topology, edge_steps, volumes)
    radii = (smv.w & vertices).clip(-1.0, 1.0).arccos() * radius              # SpaceScalar+[V]

    # Radial projection scales and tangential coframe Gram matrix for pure-GA Skyrme energy on S^3.
    centroid_radius = corners.mean(axis=0).dual_inverse().norm()              # SpaceScalar+[T]
    physical_volumes = volumes / (centroid_radius ** 4)                       # SpaceScalar+[T]
    normal = coframe.sum(axis=0).normalized()                                 # Plane+[T]
    tangent_coframe = (coframe - (coframe & normal.dual()) * normal) * (centroid_radius / radius)   # [4] Plane+[T]
    tet_gram = tangent_coframe[:, None].scalar_product(tangent_coframe[None, :])                    # [4, 4] SpaceScalar+[T]

    heights = smv.w & vertices                                                # SpaceScalar+[V]
    return SphereDomain(
        topology=topology,
        vertices=vertices,
        coframe=coframe,
        volumes=volumes,
        hodge=hodge,
        radii=radii,
        radius=radius,
        tet_gram=tet_gram,
        physical_volumes=physical_volumes,
        north_index=int(heights.argmax()),
        antipode_index=int(heights.argmin()),
    )


def focus_sphere_vertices(unit_points: Point, focus: float) -> Point:
    """Stereographically focuses unit three-sphere points (`Point-[V]`) toward `origin`."""
    unit_points = unit_points / unit_points.dual_inverse().norm()             # Point-[V]
    height = smv.w & unit_points                                              # SpaceScalar+[V]
    focus_sq = focus * focus
    denom = 1 + focus_sq + (1 - focus_sq) * height                            # SpaceScalar+[V]
    dilated = (origin * ((1 - focus_sq) + (1 + focus_sq) * height) + (2 * focus) * (unit_points - origin * height)) / denom   # Point-[V]
    return dilated / dilated.dual_inverse().norm()


def focused_box_sphere(n_axis: int, focus: float, radius: float) -> SphereDomain:
    """Boundary of a four-dimensional hypercube grid (`n_axis` vertices per axis) compacted to its
    boundary vertices, outwardly oriented, and stereographically focused toward `origin`."""
    box_topo, box_coords = shapes.box([np.linspace(-1.0, 1.0, n_axis)] * 4)
    border = box_topo.border
    border_tets = border.incidence[3, 0].columns.reshape(-1, 4)
    used, inverse = np.unique(border_tets, return_inverse=True)
    coords = box_coords[used]
    tets = inverse.reshape(-1, 4)
    tets = np.where((np.linalg.det(coords[tets]) > 0)[:, None], tets, reverse_orientation(tets))
    topology = Simplicial(len(coords), tets)
    vertices = focus_sphere_vertices(smv(Plane, coords).dual().field(), focus)   # Point-[V]
    return build_sphere_domain(topology, vertices, radius)


def focused_16_cell(focus: float, radius: float) -> SphereDomain:
    """Compact 16-tetrahedron closed three-sphere topology for fast coverage tests."""
    topology, coords = shapes.cell_16()
    unit_points = smv(Plane, coords).dual()                                   # [V] Point-
    first = unit_points[0]                                                    # [] Point-
    if (first - origin).dual_inverse().norm() > 1e-10:
        bisector = (first + origin) / (first + origin).dual_inverse().norm()  # [] Point-
        align = (origin.dual_inverse() * bisector.dual_inverse()).cast(Motor) # [] Motor+
        unit_points = align >> unit_points                                    # [V] Point-
    vertices = focus_sphere_vertices(unit_points.field(), focus)              # Point-[V]
    return build_sphere_domain(topology, vertices, radius)


# --- math -----------------------------------------------------------------------------
def verify_14d_algebra_identities() -> AlgebraChecks:
    """Commutator, Higgs mass coupling, weak charge-ladder, projector, and annihilation residuals
    verifying the 14D Standard Model sector."""
    expected_q = {"u": 2 / 3, "d": -1 / 3, "e": -1.0, "nu": 0.0}
    q_errors, g_lepton_errors, w_right_errors = [], [], []
    for name, state, hand in generation_states:
        species = name.split("_")[0]
        q_val = expected_q[species]
        q_errors.append((electric_charge * state - q_val * (state * phase_plane)).scalar_norm_squared().abs().square_root())
        if species in ("e", "nu"):
            g_lepton_errors.append((gluons * state).scalar_norm_squared().abs().square_root().max())
        if hand == "R":
            w_right_errors.append((weak_ladder * state).scalar_norm_squared().abs().square_root())
            w_right_errors.append((weak_ladder_phase * state).scalar_norm_squared().abs().square_root())

    higgs_el_err = (lepton_mass_operator * e_left - e_right).scalar_norm_squared().abs().square_root()                      # [] Scalar+
    higgs_er_err = (lepton_mass_operator * e_right - e_left).scalar_norm_squared().abs().square_root()                      # [] Scalar+
    higgs_nu_err = (lepton_mass_operator * nu_left).scalar_norm_squared().abs().square_root()                               # [] Scalar+
    higgs_q_comm = electric_charge.commutator(lepton_mass_operator).scalar_norm_squared().abs().square_root()               # [] Scalar+
    higgs_self_adj = (lepton_mass_operator - lepton_mass_operator.reverse()).scalar_norm_squared().abs().square_root()      # [] Scalar+

    q_w1_err = (electric_charge * weak_ladder - weak_ladder * electric_charge + weak_ladder_phase).scalar_norm_squared().abs().square_root()   # [] Scalar+
    q_w2_err = (electric_charge * weak_ladder_phase - weak_ladder_phase * electric_charge - weak_ladder).scalar_norm_squared().abs().square_root()  # [] Scalar+
    w_el_err = (weak_ladder * e_left + 0.5 * nu_left).scalar_norm_squared().abs().square_root()                             # [] Scalar+

    g_rg_err = (gluon_rg * u_red_left - u_green_left).scalar_norm_squared().abs().square_root()                             # [] Scalar+
    g_gb_err = (gluon_gb * u_green_left - u_blue_left).scalar_norm_squared().abs().square_root()                            # [] Scalar+
    q_proj_err = stack((
        (quark_projector * u_red_left - u_red_left).scalar_norm_squared().abs().square_root(),
        (quark_projector * e_left).scalar_norm_squared().abs().square_root(),
        (charged_lepton_projector * e_left - e_left).scalar_norm_squared().abs().square_root(),
        (charged_lepton_projector * e_right - e_right).scalar_norm_squared().abs().square_root(),
        (charged_lepton_projector * nu_left).scalar_norm_squared().abs().square_root(),
    )).max()                                                                  # [] Scalar+

    return AlgebraChecks(
        max_charge_error=stack(q_errors).max(),
        max_gluon_lepton_error=stack(g_lepton_errors).max(),
        max_weak_right_error=stack(w_right_errors).max(),
        higgs_el_to_er_error=higgs_el_err,
        higgs_er_to_el_error=higgs_er_err,
        higgs_nu_massless_error=higgs_nu_err,
        higgs_charge_commutator_error=higgs_q_comm,
        higgs_self_adjoint_error=higgs_self_adj,
        weak_charge_commutator_w1=q_w1_err,
        weak_charge_commutator_w2=q_w2_err,
        weak_e_to_nu_error=w_el_err,
        gluon_rg_error=g_rg_err,
        gluon_gb_error=g_gb_err,
        projector_error=q_proj_err,
    )


# =============================================================================
# Live dynamical B = +1 Skyrmion proton in s+a+d+e+ and electrostatic potential
# =============================================================================

def skyrmion_mass_direction(sphere: SphereDomain, core_scale: float) -> SadeVector:
    """Conformal topological `B = +1` Skyrmion proton `mass_direction` in `s+a+d+e+`, mapping
    `origin` toward `-s` and the antipode to the Higgs vacuum `+s` (`SadeVector+[V]`)."""
    height = smv.w & sphere.vertices                                          # SpaceScalar+[V]
    coords = tangent_planes[:, None] & sphere.vertices.batch()[None, :]       # [3, V] SpaceScalar+
    stereo_scale = (1 + height).clip(1e-12, None)                             # SpaceScalar+[V]
    stereo_radius_sq = (1 - height).clip(0.0, None) / stereo_scale            # SpaceScalar+[V]
    scale_sq = core_scale * core_scale
    stereo_denom = stereo_radius_sq + scale_sq                                # SpaceScalar+[V]
    sigma = (stereo_radius_sq - scale_sq) / stereo_denom                      # SpaceScalar+[V]
    tangent_scale = (2 * core_scale) / (stereo_scale * stereo_denom)          # SpaceScalar+[V]

    sigma_comp = sade_ctx.include_from_algebra(sigma)                         # SadeScalar+[V]
    a_comp = sade_ctx.include_from_algebra(tangent_scale * coords[0].field()) # SadeScalar+[V]
    d_comp = sade_ctx.include_from_algebra(tangent_scale * coords[1].field()) # SadeScalar+[V]
    e_comp = sade_ctx.include_from_algebra(tangent_scale * coords[2].field()) # SadeScalar+[V]
    hedgehog = sigma_comp * dmv.s + a_comp * dmv.a + d_comp * dmv.d + e_comp * dmv.e   # SadeVector+[V]
    return hedgehog / hedgehog.norm()


def skyrmion_winding(sphere: SphereDomain, mass_direction: SadeVector) -> SadeScalar:
    """Signed preimage degree counts the integer topological baryon number `B` of a `s+a+d+e+`
    unit `mass_direction` field."""
    # Regular off-pole target point in S^3 avoids hitting vertex/face boundaries on symmetric grids.
    target = (-dmv.s + 0.13 * dmv.a + 0.07 * dmv.d + 0.05 * dmv.e).normalized()   # [] SadeVector+
    c0, c1, c2, c3 = sphere.topology.incidence[3, 0] * mass_direction             # SadeVector+[T], SadeVector+[T], SadeVector+[T], SadeVector+[T]
    vol4 = (c0 ^ c1 ^ c2 ^ c3).scalar_product(~dmv.sade)                          # SadeScalar+[T]
    d0 = (target ^ c1 ^ c2 ^ c3).scalar_product(~dmv.sade)                        # SadeScalar+[T]
    d1 = (c0 ^ target ^ c2 ^ c3).scalar_product(~dmv.sade)                        # SadeScalar+[T]
    d2 = (c0 ^ c1 ^ target ^ c3).scalar_product(~dmv.sade)                        # SadeScalar+[T]
    d3 = (c0 ^ c1 ^ c2 ^ target).scalar_product(~dmv.sade)                        # SadeScalar+[T]
    # Barycentric cone coordinates `c_i = d_i / vol4 > 0` select `+target` (never `-target`).
    pos = (vol4 > 0) & (d0 >= 0) & (d1 >= 0) & (d2 >= 0) & (d3 >= 0)
    neg = (vol4 < 0) & (d0 <= 0) & (d1 <= 0) & (d2 <= 0) & (d3 <= 0)
    signed = where(pos, d0 * 0 + 1.0, where(neg, d0 * 0 - 1.0, d0 * 0))           # SadeScalar+[T]
    return signed.sites.sum()


def skyrmion_baryon_charge(
    sphere: SphereDomain,
    mass_direction: SadeVector,
) -> tuple[SpaceScalar, SpaceScalar]:
    """Callan–Witten topological baryon charge per vertex and physical baryon density per dual
    cell volume computed directly from `mass_direction` in `s+a+d+e+`."""
    c0, c1, c2, c3 = sphere.topology.incidence[3, 0] * mass_direction         # SadeVector+[T], SadeVector+[T], SadeVector+[T], SadeVector+[T]
    vol4 = (c0 ^ c1 ^ c2 ^ c3).scalar_product(~dmv.sade)                      # SadeScalar+[T]
    tet_charge = space_ctx.include_from_algebra(vol4) / (2 * np.pi ** 2)      # SpaceScalar+[T]
    tet_norm = tet_charge / tet_charge.sites.sum()                            # SpaceScalar+[T]
    q_vert = (sphere.topology.incidence[3, 0].adjugate() * (tet_norm / 4)).sum(axis=0)   # SpaceScalar+[V]
    return q_vert, q_vert / sphere.hodge[0]


def skyrmion_core_radius(sphere: SphereDomain, mass_direction: SadeVector) -> SpaceScalar:
    """Mean geodesic radius of the inverted proton core where the component along `s` is negative."""
    sigma = space_ctx.include_from_algebra(mass_direction.scalar_product(dmv.s))   # SpaceScalar+[V]
    weight = (-sigma).clip(0.0, None) * sphere.hodge[0]                            # SpaceScalar+[V]
    total = weight.sites.sum()                                                     # [] SpaceScalar+
    safe = where(total > 1e-12, total, total * 0 + 1.0)                            # [] SpaceScalar+
    return where(total > 1e-12, (weight * sphere.radii).sites.sum() / safe, total * 0)


def skyrme_potential(
    topology: Simplicial,
    tet_gram: SadeScalar,
    physical_volumes: SadeScalar,
    mass_direction: SadeVector,
    skyrme_c4: float,
    pion_mass: float,
) -> SadeScalar:
    """Pure-GA discrete Skyrme potential `E_2 + E_4 + E_pion` with interior length normalization
    preserving the discrete topological barrier against unwinding (`[] SadeScalar+`)."""
    corners = topology.incidence[3, 0] * mass_direction                       # [4] SadeVector+[T]
    u_mean = corners.mean(axis=0)                                             # SadeVector+[T]
    len_sq = u_mean.scalar_norm_squared()                                     # SadeScalar+[T]
    inv_l2 = 1.0 / (len_sq + 1e-8)                                            # SadeScalar+[T]
    u_gram = corners[:, None].scalar_product(corners[None, :])                # [4, 4] SadeScalar+[T]
    # Metric pullback `KM[a, b] = sum_c K[a, c] * M[c, b]` yields `tr(G)` and `tr(G^2)` without arrays.
    km = (tet_gram[:, :, None] * u_gram[None, :, :]).sum(axis=1)              # [4, 4] SadeScalar+[T]
    mk = (u_gram[:, :, None] * tet_gram[None, :, :]).sum(axis=1)              # [4, 4] SadeScalar+[T]
    tr_g = (km[0, 0] + km[1, 1] + km[2, 2] + km[3, 3]) * (inv_l2 * inv_l2)    # SadeScalar+[T]
    tr_g2 = (km * mk).sum(axis=(0, 1)) * (inv_l2 ** 4)                        # SadeScalar+[T]
    e2 = 0.5 * tr_g                                                           # SadeScalar+[T]
    e4 = 0.5 * skyrme_c4 * (tr_g.squared() - tr_g2).clip(0.0, None)           # SadeScalar+[T]
    u_mean_s = u_mean.scalar_product(jdmv.s) / (len_sq + 1e-12).square_root() # SadeScalar+[T]
    e_pi = (pion_mass * pion_mass) * (1.0 - u_mean_s)                         # SadeScalar+[T]
    return (physical_volumes * (e2 + e4 + e_pi)).sites.sum()


def skyrme_dynamics(sphere: SphereDomain, skyrme_c4: float, pion_mass: float) -> SkyrmeDynamics:
    """Compiled pure-GA Skyrme energy, tangent gradient, and geodesic rotor velocity-Verlet stepper."""
    topology = sphere.topology
    tet_gram_j = sade_ctx.include_from_algebra(sphere.tet_gram).materialize(sade_jax_ctx)           # [4, 4] SadeScalar+[T]
    phys_vol_j = sade_ctx.include_from_algebra(sphere.physical_volumes).materialize(sade_jax_ctx)   # SadeScalar+[T]
    mass_v_j = sade_ctx.include_from_algebra(sphere.hodge[0]).materialize(sade_jax_ctx)             # SadeScalar+[V]

    grad_fn = scalar_gradient(lambda u: skyrme_potential(topology, tet_gram_j, phys_vol_j, u, skyrme_c4, pion_mass))

    @jax.jit
    def total_energy(u: SadeVector, v: SadeVector) -> SadeScalar:
        kin = 0.5 * (mass_v_j * v.scalar_norm_squared()).sites.sum()          # [] SadeScalar+
        pot = skyrme_potential(topology, tet_gram_j, phys_vol_j, u, skyrme_c4, pion_mass)   # [] SadeScalar+
        return kin + pot

    @jax.jit
    def tangent_gradient(u: SadeVector) -> SadeVector:
        gradient = grad_fn(u)                                                 # SadeVector+[V]
        return gradient - gradient.scalar_product(u) * u

    @jax.jit
    def verlet_step(u: SadeVector, v: SadeVector, dt: float) -> tuple[SadeVector, SadeVector]:
        f0 = -tangent_gradient(u) / mass_v_j                                  # SadeVector+[V]
        v_half = v + (0.5 * dt) * f0                                          # SadeVector+[V]
        # Geodesic drift turns `(u, v_half)` along their shared great circle by one `s+a+d+e+` rotor.
        step_rotor = ((u ^ v_half) * (-0.5 * dt)).exp()                       # Even+[V]
        u_rot = step_rotor >> u                                               # SadeVector+[V]
        u_next = u_rot / u_rot.norm()                                         # SadeVector+[V]
        v_rot = step_rotor >> v_half                                          # SadeVector+[V]
        f1 = -tangent_gradient(u_next) / mass_v_j                             # SadeVector+[V]
        v_next = v_rot + (0.5 * dt) * f1                                      # SadeVector+[V]
        return u_next, v_next - v_next.scalar_product(u_next) * u_next

    return SkyrmeDynamics(total_energy, tangent_gradient, verlet_step, mass_v_j)


def relax_skyrmion(
    sphere: SphereDomain,
    initial: SadeVector,
    skyrme_c4: float,
    pion_mass: float,
    n_steps: int,
) -> SadeVector:
    """Damped geodesic gradient descent relaxes `initial` to discrete `B = +1` Skyrme equilibrium."""
    dynamics = skyrme_dynamics(sphere, skyrme_c4, pion_mass)

    @jax.jit
    def relax_loop(u_start: SadeVector) -> SadeVector:
        def body(_, u_cur: SadeVector) -> SadeVector:
            g_tan = dynamics.tangent_gradient(u_cur)                          # SadeVector+[V]
            step_v = (-0.003) * g_tan / (dynamics.vertex_mass + 0.05)         # SadeVector+[V]
            spd = step_v.norm()                                               # SadeScalar+[V]
            cap = where(spd > 0.025, 0.025 / (spd + 1e-12), spd * 0 + 1.0)    # SadeScalar+[V]
            u_next = u_cur + cap * step_v                                     # SadeVector+[V]
            return u_next / u_next.norm()

        return jax.lax.fori_loop(0, n_steps, body, u_start)

    return relax_loop(initial.materialize(sade_jax_ctx)).materialize(sade_ctx)


def skyrmion_breathing_velocity(
    sphere: SphereDomain,
    u_eq: SadeVector,
    core_scale: float,
    delta_scale: float,
    scale: float,
) -> SadeVector:
    """Radial tangent breathing velocity on `S^3` orthogonal to `u_eq` at every vertex."""
    u_base = skyrmion_mass_direction(sphere, core_scale)                      # SadeVector+[V]
    u_shift = skyrmion_mass_direction(sphere, core_scale + delta_scale)       # SadeVector+[V]
    radial_shift = scale * (u_shift - u_base)                                 # SadeVector+[V]
    return radial_shift - radial_shift.scalar_product(u_eq) * u_eq


def solve_maxwell_electrostatic(
    sphere: SphereDomain,
    rho_total: SpaceScalar,
) -> tuple[SpaceScalar, SpaceScalar, SpaceScalar]:
    """Closed-sphere discrete Poisson solution `-d0.adjugate() * (hodge[1] * d0 * phi) == rho_total - rho_bg`
    with exact discrete Gauss's law (`SpaceScalar+[V]`, `SpaceScalar+[E]`, `SpaceScalar+[V]`)."""
    V, E, F, T = sphere.n_elements
    net_charge = rho_total.sites.sum()                                        # [] SpaceScalar+
    rho_bg = (net_charge / sphere.hodge[0].sites.sum()) * sphere.hodge[0]     # SpaceScalar+[V]
    rhs = (rho_total - rho_bg) * SpaceScalar.dual()                           # SpaceAntiscalar-[V]

    d0 = sphere.topology.d[0] * SpaceScalar                                   # (SpaceScalar+ <- SpaceScalar+)[E <- V]
    m1_op = spdiag(sphere.hodge[1] * SpaceScalar.dual())                      # (SpaceAntiscalar- <- SpaceScalar+)[E <- E]
    laplacian = d0.adjugate()(m1_op(d0))                                      # (SpaceAntiscalar- <- SpaceScalar+)[V <- V]

    free_mask = np.ones(V, dtype=bool)
    free_mask[sphere.antipode_index] = False
    free_embed = sphere.topology.reading(np.flatnonzero(free_mask), 0).adjugate() * SpaceScalar   # (SpaceScalar+ <- SpaceScalar+)[V <- V_free]
    free_laplacian = free_embed.adjugate()(laplacian(free_embed))             # (SpaceAntiscalar- <- SpaceScalar+)[V_free <- V_free]

    phi = free_embed(free_laplacian.solve(free_embed.adjugate()(rhs)))        # SpaceScalar+[V]
    pi_em = -(sphere.hodge[1] * (sphere.topology.d[0] * phi))                 # SpaceScalar+[E]
    return phi, pi_em, rho_bg


def solve_proton_potential(
    sphere: SphereDomain,
    mass_direction: SadeVector,
    e_charge: float,
) -> SpaceScalar:
    """Electrostatic potential `phi_nuc` solving the antipode-pinned discrete Hodge Laplacian
    `d0.adjugate() * M_1 * d0` for the unit-normalized topological Skyrmion proton charge."""
    q_vert, _ = skyrmion_baryon_charge(sphere, mass_direction)                # SpaceScalar+[V]
    phi, _, _ = solve_maxwell_electrostatic(sphere, e_charge * q_vert)        # SpaceScalar+[V]
    return phi - phi.min()


def maxwell_gauss_residual(
    sphere: SphereDomain,
    pi_em: SpaceScalar,
    rho_total: SpaceScalar,
    rho_bg: SpaceScalar,
) -> SpaceScalar:
    """Discrete Maxwell Gauss residual `-d0.adjugate() * pi_em - (rho_total - rho_bg)` (`SpaceScalar+[V]`)."""
    return -(sphere.topology.d[0].adjugate() * pi_em) - (rho_total - rho_bg)


def maxwell_energies(
    sphere: SphereDomain,
    a_em: SpaceScalar,
    pi_em: SpaceScalar,
) -> tuple[SpaceScalar, SpaceScalar]:
    """Electric and magnetic energies of the live simplicial Maxwell field (`[] SpaceScalar+`, `[] SpaceScalar+`)."""
    e_elec = 0.5 * (pi_em.squared() / sphere.hodge[1]).sites.sum()            # [] SpaceScalar+
    b_face = sphere.topology.d[1] * a_em                                      # SpaceScalar+[F]
    e_mag = 0.5 * (sphere.hodge[2] * b_face.squared()).sites.sum()            # [] SpaceScalar+
    return e_elec, e_mag


def skyrmion_quark_bag_mass(
    sphere: SphereDomain,
    mass_direction: SadeVector,
    mass_vac: float,
    mass_core: float,
) -> SpaceScalar:
    """Chiral condensate bag mass (`SpaceScalar+[V]`) drops from `mass_vac` in the Higgs vacuum (`sigma = +1`)
    to `mass_core` inside the inverted `B = +1` Skyrmion proton core (`sigma = -1`)."""
    sigma = space_ctx.include_from_algebra(mass_direction.scalar_product(dmv.s))   # SpaceScalar+[V]
    blend = (0.5 * (1 + sigma)).clip(0.0, 1.0)                                     # SpaceScalar+[V]
    return mass_core + (mass_vac - mass_core) * blend


# =============================================================================
# Bound relativistic eigenmodes and 14D fermion embeddings
# =============================================================================

def bound_electron_shells(
    sphere: SphereDomain,
    phi_nuc: SpaceScalar,
    e_charge: float,
    mass_e: float,
    shift_fraction: float,
    n_modes: int,
) -> ElectronShells:
    """Solving the symmetric relativistic fermion `ChainMap` eigenproblem isolates the `1s` ground
    state, the three-fold degenerate `(2p_x, 2p_y, 2p_z)` dipole triplet aligned to `(x, y, z)`, and the
    radially noded `2s` shell."""
    topology = sphere.topology
    d_op = topology.coboundary * SpaceScalar
    gamma = ChainMap.parity(sphere.n_elements)
    m_op = ChainMap.diagonal(sphere.hodge * SpaceScalar.dual())
    half_kin = m_op * gamma * d_op
    phi_chain = topology.vertex_average(MultiChain(phi_nuc))
    m_ham = m_op * (ChainMap.diagonal((-e_charge) * phi_chain) + mass_e * gamma) + half_kin + half_kin.adjugate()

    template = MultiChain.zeros(space_ctx, sphere.n_elements, SpaceScalar)
    evals, modes = solve_chain_eigh(m_ham, m_op, template, shift_fraction * mass_e, n_modes)

    # Identify the innermost symmetric vertex ring around `origin` (1 vertex on odd grids, 8 on even grids).
    radii = sphere.radii.batch()                                              # [V] SpaceScalar+
    inner_idx = np.flatnonzero(radii <= (radii.min() + 1e-4))
    w_v = sphere.hodge[0].batch()                                             # [V] SpaceScalar+
    verts_m = modes[0].batch()                                                # [n_modes, V] SpaceScalar+
    total_sq = m_op(modes) & modes                                            # [n_modes] SpaceScalar+
    g0_share = (m_op(modes.grade(0)) & modes.grade(0)) / total_sq             # [n_modes] SpaceScalar+
    center_val = verts_m[:, inner_idx].mean(axis=-1)                          # [n_modes] SpaceScalar+
    center_ratio = center_val.abs() / verts_m.abs().max(axis=-1)              # [n_modes] SpaceScalar+
    center_sign = where(center_val >= 0, center_val * 0 + 1, center_val * 0 - 1)   # [n_modes] SpaceScalar+
    same_sign = (w_v * verts_m * center_sign[:, None]).sum(axis=-1) / (w_v * verts_m.abs()).sum(axis=-1)   # [n_modes] SpaceScalar+

    def normalize_mode(mode: MultiChain, fix_sign: bool) -> MultiChain:
        unit_mode = mode / (m_op(mode) & mode).square_root()
        if fix_sign and unit_mode[0].batch()[inner_idx].mean() < 0:
            unit_mode = -unit_mode
        return unit_mode

    idx_1s = int(np.flatnonzero((evals < mass_e) & (g0_share > 0.70) & (center_ratio > 0.45) & (same_sign > 0.70))[0])
    e_1s = evals[idx_1s]                                                      # [] SpaceScalar+
    electron_1s = normalize_mode(modes.map(lambda c: c[idx_1s]), True)

    idx_2p = np.flatnonzero((evals < mass_e) & (evals > e_1s + 1e-4) & (g0_share > 0.50) & (center_ratio < 0.05))[:3]
    e_2p_triplet = evals[idx_2p]                                              # [3] SpaceScalar+
    dipole_modes = modes.map(lambda c: c[idx_2p])
    dipole_modes = dipole_modes / (m_op(dipole_modes) & dipole_modes).square_root()

    dip_coords = tangent_planes[:, None] & sphere.vertices.batch()[None, :]   # [3, V] SpaceScalar+
    overlaps = (w_v[None, None, :] * dipole_modes[0].batch()[:, None, :] * dip_coords[None, :, :]).sum(axis=-1)   # [3, 3] SpaceScalar+
    aligned_2p = tuple(
        normalize_mode(dipole_modes.map(lambda c, ax=axis_i: (overlaps[:, ax, None] * c.batch()).sum(axis=0).field()), False)
        for axis_i in range(3)
    )

    cand_2s = np.flatnonzero((evals < mass_e) & (evals > e_1s + 1e-4) & (g0_share > 0.70) & (center_ratio > 0.25) & (same_sign < 0.65))
    e_2s = evals[int(cand_2s[0])] if len(cand_2s) else evals[idx_2p[-1]]      # [] SpaceScalar+

    return ElectronShells(
        e_1s=e_1s,
        e_2p_triplet=e_2p_triplet,
        e_2p=e_2p_triplet.mean(),
        e_2s=e_2s,
        electron_1s=electron_1s,
        electron_2p=aligned_2p,
    )


def bound_quark_core_mode(
    sphere: SphereDomain,
    phi_nuc: SpaceScalar,
    quark_bag_mass: SpaceScalar,
    e_charge: float,
    shift_energy: float,
    n_modes: int,
) -> tuple[SpaceScalar, MultiChain]:
    """Lowest relativistic up-quark (`Q = +2/3`) bound eigenmode trapped inside the Skyrmion proton's
    chiral bag mass well `quark_bag_mass`."""
    topology = sphere.topology
    d_op = topology.coboundary * SpaceScalar
    gamma = ChainMap.parity(sphere.n_elements)
    m_op = ChainMap.diagonal(sphere.hodge * SpaceScalar.dual())
    half_kin = m_op * gamma * d_op
    phi_chain = topology.vertex_average(MultiChain(phi_nuc))
    mass_chain = topology.vertex_average(MultiChain(quark_bag_mass))
    m_ham = (
        m_op * (ChainMap.diagonal(((2 / 3) * e_charge) * phi_chain) + ChainMap.diagonal(mass_chain) * gamma)
        + half_kin
        + half_kin.adjugate()
    )
    template = MultiChain.zeros(space_ctx, sphere.n_elements, SpaceScalar)
    evals, modes = solve_chain_eigh(m_ham, m_op, template, shift_energy, n_modes)

    radii = sphere.radii.batch()                                              # [V] SpaceScalar+
    inner_idx = np.flatnonzero(radii <= (radii.min() + 1e-4))
    total_sq = m_op(modes) & modes                                            # [n_modes] SpaceScalar+
    g0_share = (m_op(modes.grade(0)) & modes.grade(0)) / total_sq             # [n_modes] SpaceScalar+
    idx = int(np.flatnonzero(g0_share > 0.50)[0])
    mode = modes.map(lambda c: c[idx])
    mode = mode / (m_op(mode) & mode).square_root()
    if mode[0].batch()[inner_idx].mean() < 0:
        mode = -mode
    return evals[idx], mode


def embed_orbiting_electron(
    electron_1s: MultiChain,
    electron_2p: tuple[MultiChain, MultiChain, MultiChain],
    species: Extensor,
    sector_template: Extensor,
    p_weight: float,
) -> tuple[MultiChain, MultiChain]:
    """Embedding the `1s + 2p_x + (phase_plane) 2p_y` dipole superposition into a 14D fermion species
    builds a unit-norm orbiting atomic electron state `(A_0, B_0)` widened to `sector_template`."""
    c_s = float(np.sqrt(1.0 - p_weight))
    c_p = float(np.sqrt(0.5 * p_weight))
    inv_s2 = 1.0 / np.sqrt(2.0)
    re_part = (c_s * electron_1s + c_p * electron_2p[0]).map(ctx.include_from_algebra)
    im_part = (c_p * electron_2p[1]).map(ctx.include_from_algebra)
    zero_pad = 0 * sector_template                                            # [] Multivector+
    a0 = (re_part * (inv_s2 * species) + im_part * (inv_s2 * (species * phase_plane))).map(lambda x: x + zero_pad)
    b0 = (
        re_part.involute() * (inv_s2 * (species * phase_plane))
        - im_part.involute() * (inv_s2 * species)
    ).map(lambda x: x + zero_pad)
    return a0, b0


def embed_core_quark(
    quark_mode: MultiChain,
    species: Extensor,
    sector_template: Extensor,
) -> tuple[MultiChain, MultiChain]:
    """Embedding a bound Skyrmion-bag eigenmode into a 14D coloured quark species builds `(A_0, B_0)`."""
    inv_s2 = 1.0 / np.sqrt(2.0)
    zero_pad = 0 * sector_template                                            # [] Multivector+
    q_chain = quark_mode.map(ctx.include_from_algebra)
    a0 = (q_chain * (inv_s2 * species)).map(lambda x: x + zero_pad)
    b0 = (q_chain.involute() * (inv_s2 * (species * phase_plane))).map(lambda x: x + zero_pad)
    return a0, b0


# =============================================================================
# Closed-form 14D gauge rotors and free fermion derivatives
# =============================================================================

def electromagnetic_rotor(phase: Scalar) -> Extensor:
    """Universal 14D electromagnetic rotor `exp(phase * electric_charge)` across four commuting planes."""
    return (
        ((0.5 * phase) * mv.de).exp()
        * ((-phase / 6.0) * mv.ru).exp()
        * ((-phase / 6.0) * mv.gv).exp()
        * ((-phase / 6.0) * mv.bw).exp()
    )


def plain_skew_operator(sphere: SphereDomain) -> tuple[ChainMap, ChainMap, ChainMap]:
    """Free skew-adjoint 14D fermion derivative `ChainMap` `D = d - d_star` alongside Hodge `M` and `M_inv`."""
    hodge_14 = sphere.hodge.map(ctx.include_from_algebra)
    m_map = ChainMap.diagonal(hodge_14)
    m_inv = ChainMap.diagonal(1 / hodge_14)
    d_plain = sphere.topology.coboundary
    d_star_plain = m_inv * d_plain.adjugate() * m_map
    return d_plain - d_star_plain, m_map, m_inv


# =============================================================================
# Experiment 1: Live charged W^+ boson scattering + Higgs e_L <-> e_R + live Maxwell
# =============================================================================

def seed_w_boson_packet(
    sphere: SphereDomain,
    r_center: float,
    width: float,
    k_radial: float,
    w_mass: float,
    target_charge: float,
) -> tuple[WField, WField]:
    """Localized spherical incoming positively charged `W^+` packet `(W, Pi)` in the `de`
    weak-isospin plane carrying total electric charge `((W * de) . ~Pi).sites.sum() == target_charge`."""
    r_v = ctx.include_from_algebra(sphere.radii)                              # Scalar+[V]
    w_v = ctx.include_from_algebra(sphere.hodge[0])                           # Scalar+[V]
    omega = float(np.sqrt(k_radial * k_radial + w_mass * w_mass))
    env = (-0.5 * ((r_v - r_center) / width).squared()).exp()                 # Scalar+[V]
    phase = k_radial * (r_v - r_center)                                       # Scalar+[V]
    w_profile = env * (phase * weak_charge_plane).exp()                       # WField+[V]
    sign_q = 1.0 if target_charge >= 0 else -1.0
    pi_profile = w_v * ((sign_q * omega) * (w_profile * weak_charge_plane))   # WField+[V]
    initial_charge = (w_profile * weak_charge_plane).scalar_product(pi_profile.reverse()).sites.sum().abs()   # [] Scalar+
    scale = (abs(target_charge) / initial_charge).square_root()               # [] Scalar+
    w_out = scale * w_profile
    pi_out = scale * pi_profile
    return w_out + 0 * pi_out, pi_out


def lepton_vertex_charge(
    sphere: SphereDomain,
    a_state: MultiChain,
    b_state: MultiChain,
) -> Scalar:
    """Anchor-gathered electric charge density per vertex (`Scalar+[V]`) summing to `-1` for a
    unit-norm electron (`e_L` or `e_R`) and `0` for a neutrino (`nu_L`)."""
    hodge_14 = sphere.hodge.map(ctx.include_from_algebra)
    grades = MultiChain(*(
        hodge_14[grade] * (
            ((-electric_charge * a_state[grade]) * phase_plane).scalar_product(a_state[grade].reverse())
            + ((-electric_charge * b_state[grade]) * phase_plane).scalar_product(b_state[grade].reverse())
        )
        for grade in range(sphere.n_grades)
    ))
    return sphere.topology.anchor.adjugate()(grades)[0]


def evolve_w_boson_scattering(
    sphere: SphereDomain,
    mass_direction: SadeVector,
    phi_nuc: SpaceScalar,
    initial_a: MultiChain,
    initial_b: MultiChain,
    initial_w: tuple[WField, WField],
    e_charge: float,
    electron_mass: float,
    g_weak: float,
    w_mass: float,
    step: float,
    n_frames: int,
    n_substeps: int,
) -> Iterator[WScatteringFrame]:
    """Yields `n_frames` dynamical states of live `W^+` boson scattering off a bound Higgs-coupled
    `e_L <-> e_R` Dirac electron with live simplicial Maxwell evolution conserving total electric
    charge `Q_lepton + Q_W` and discrete Gauss's law."""
    topology = sphere.topology
    w0, pi0 = initial_w
    q_p_vert, _ = skyrmion_baryon_charge(sphere, mass_direction)               # SpaceScalar+[V]
    q_lep0 = space_ctx.include_from_algebra(lepton_vertex_charge(sphere, initial_a, initial_b))                      # SpaceScalar+[V]
    q_w0 = space_ctx.include_from_algebra((w0 * weak_charge_plane).scalar_product(pi0.reverse()))                    # SpaceScalar+[V]
    rho_total0 = e_charge * (q_p_vert + q_lep0 + q_w0)                        # SpaceScalar+[V]
    _, pi_em0, rho_bg = solve_maxwell_electrostatic(sphere, rho_total0)       # SpaceScalar+[E], SpaceScalar+[V]
    a_em0 = pi_em0 * 0                                                        # SpaceScalar+[E]

    hodge_j = sphere.hodge.map(lambda h: ctx.include_from_algebra(h).materialize(jax_ctx))
    m_hodge = ChainMap.diagonal(hodge_j)
    d_plain = topology.coboundary
    skew_j = d_plain - ChainMap.diagonal(1 / hodge_j) * d_plain.adjugate() * m_hodge
    anchor, anchor_adj = topology.anchor, topology.anchor.adjugate()
    d0, d0_adj, d1, d1_adj = topology.d[0], topology.d[0].adjugate(), topology.d[1], topology.d[1].adjugate()
    inc10 = topology.incidence[1, 0]
    phi_v_j = ctx.include_from_algebra(phi_nuc).materialize(jax_ctx)          # Scalar+[V]
    d0_phi_j = d0 * phi_v_j                                                   # Scalar+[E]

    # Precompute static half-step electrostatic rotors across the four commuting simple planes of `electric_charge`.
    ang_half_v = ctx.include_from_algebra((0.5 * step * e_charge) * phi_nuc)  # Scalar+[V]
    ang_half_chain = anchor(MultiChain(ang_half_v))
    em_rotors_half = tuple(
        ang_half_chain.map(lambda ang, f=factor, p=plane: ((f * ang) * p).exp()).materialize(jax_ctx)
        for factor, plane in em_plane_weights
    )
    w_rot_half = ((ang_half_v * weak_charge_plane).exp()).materialize(jax_ctx)   # WField+[V]

    mop_j = (lepton_mass_operator * electron_mass).materialize(jax_ctx)       # [] Odd+
    q_j = electric_charge.materialize(jax_ctx)                                # [] Bivector+
    j_j = phase_plane.materialize(jax_ctx)                                    # [] Bivector+
    w1_op_j = weak_ladder.materialize(jax_ctx)                                # [] Bivector+
    w2_op_j = weak_ladder_phase.materialize(jax_ctx)                          # [] Bivector+
    m_w_sq = w_mass * w_mass
    n_midpoint_iters = 6

    def q_lep_v(a_ch: MultiChain, b_ch: MultiChain) -> Scalar:
        grades = MultiChain(*(
            hodge_j[g] * (
                ((-q_j * a_ch[g]) * j_j).scalar_product(a_ch[g].reverse())
                + ((-q_j * b_ch[g]) * j_j).scalar_product(b_ch[g].reverse())
            )
            for g in range(4)
        ))
        return anchor_adj(grades)[0]

    def rot_em_both(a_ch: MultiChain, b_ch: MultiChain, w: WField, pi: WField):
        for rot in em_rotors_half:
            a_ch, b_ch = rot * a_ch, rot * b_ch
        return a_ch, b_ch, w_rot_half * w, w_rot_half * pi

    def w_int_step(a_ch: MultiChain, b_ch: MultiChain, w: WField, pi: WField, dt_w: float):
        q_old = q_lep_v(a_ch, b_ch)                                           # Scalar+[V]
        j1_grades = MultiChain(*(
            hodge_j[g] * (
                ((w1_op_j * a_ch[g]) * j_j).scalar_product(a_ch[g].reverse())
                + ((w1_op_j * b_ch[g]) * j_j).scalar_product(b_ch[g].reverse())
            )
            for g in range(4)
        ))
        j2_grades = MultiChain(*(
            hodge_j[g] * (
                ((w2_op_j * a_ch[g]) * j_j).scalar_product(a_ch[g].reverse())
                + ((w2_op_j * b_ch[g]) * j_j).scalar_product(b_ch[g].reverse())
            )
            for g in range(4)
        ))
        j_vec = anchor_adj(j1_grades)[0] + anchor_adj(j2_grades)[0] * jmv.de  # WField+[V]
        # Factor `exp(-dt_w * g_weak * (weak_ladder * w))` into two commuting simple-plane rotors.
        r_s = anchor(MultiChain(((-0.25 * dt_w * g_weak) * (jmv.sd * w)).exp()))
        r_a = anchor(MultiChain(((+0.25 * dt_w * g_weak) * (jmv.ae * w)).exp()))
        a_new = (r_a * (r_s * a_ch)).map(lambda x: x.cast(LeptonHiggs))
        b_new = (r_a * (r_s * b_ch)).map(lambda x: x.cast(LeptonHiggs))
        q_new = q_lep_v(a_new, b_new)                                         # Scalar+[V]
        r2 = w.scalar_norm_squared()                                          # Scalar+[V]
        int_par = (dt_w * g_weak) * w.scalar_product(j_vec.reverse())         # Scalar+[V]
        int_perp = -(q_new - q_old)                                           # Scalar+[V]
        safe = r2 > 1e-24
        dp = where(
            safe,
            (w * (int_par + int_perp * jmv.de)) / where(safe, r2, r2 * 0 + 1.0),
            (dt_w * g_weak) * j_vec,
        )                                                                     # WField+[V]
        return a_new, b_new, pi + dp

    def lepton_edge_current(a_mid: MultiChain, b_mid: MultiChain) -> Scalar:
        """Exact midpoint Noether electric edge current satisfying `d_t rho_lep + d0^* j_lep == 0`."""
        # Neutrinos carry zero electric charge, so projecting onto `ChargedLepton` drops the neutral sector.
        qa = ((-q_j * a_mid) * j_j).map(lambda x: x.cast(ChargedLepton))
        qb = ((-q_j * b_mid) * j_j).map(lambda x: x.cast(ChargedLepton))
        a_dual = (jmv.t >> m_hodge(a_mid.map(lambda x: x.cast(ChargedLepton)))).dual_inverse()
        b_dual = (jmv.t >> m_hodge(b_mid.map(lambda x: x.cast(ChargedLepton)))).dual_inverse()
        return 2.0 * (
            ChainMap.coboundary_edge_pairing(topology, b_dual, qa).select[0]
            + ChainMap.coboundary_edge_pairing(topology, a_dual, qb).select[0]
        )

    def w_edge_current(w: WField) -> Scalar:
        """Exact discrete Noether electric edge current of the charged `W` field (`Scalar+[E]`)."""
        w_tail, w_head = inc10 * w                                            # WField+[E], WField+[E]
        return hodge_j[1] * (w_tail * jmv.de).scalar_product(w_head.reverse())

    def fermion_midpoint(a_ch: MultiChain, b_ch: MultiChain, fermion_step: float) -> tuple[MultiChain, MultiChain, Scalar]:
        def it(_, carry):
            am, bm = MultiChain(*carry[0]), MultiChain(*carry[1])
            am = a_ch + (0.5 * fermion_step) * (skew_j(bm) - bm.map(lambda x: (mop_j * x).cast(LeptonHiggs)))
            bm = b_ch + (0.5 * fermion_step) * (skew_j(am) + am.map(lambda x: (mop_j * x).cast(LeptonHiggs)))
            return tuple(am), tuple(bm)

        am_t, bm_t = jax.lax.fori_loop(0, n_midpoint_iters, it, (tuple(a_ch), tuple(b_ch)))
        a_mid, b_mid = MultiChain(*am_t), MultiChain(*bm_t)
        return 2.0 * a_mid - a_ch, 2.0 * b_mid - b_ch, lepton_edge_current(a_mid, b_mid)

    @jax.jit
    def advance(a_t, b_t, w_c, pi_c, a_em, pi_em):
        def body(_, st):
            at, bt, w_s, pi_s, ae, pe = st
            a_ch, b_ch = MultiChain(*at), MultiChain(*bt)
            # First half W Klein-Gordon kick and matching Noether edge current.
            j_w0 = w_edge_current(w_s)                                        # Scalar+[E]
            pi_s = pi_s - (0.5 * step) * (d0_adj * (hodge_j[1] * (d0 * w_s)) + m_w_sq * hodge_j[0] * w_s)
            # Half simultaneous U(1)_EM rotation and half exact W-lepton conversion.
            a_ch, b_ch, w_s, pi_s = rot_em_both(a_ch, b_ch, w_s, pi_s)
            a_ch, b_ch, pi_s = w_int_step(a_ch, b_ch, w_s, pi_s, 0.5 * step)
            # Full W drift and full midpoint fermion + Higgs mass step.
            w_s = w_s + step * (pi_s / hodge_j[0])
            a_ch, b_ch, j_lep = fermion_midpoint(a_ch, b_ch, step)
            # Second half exact W-lepton conversion, half U(1)_EM rotation, and second W kick.
            a_ch, b_ch, pi_s = w_int_step(a_ch, b_ch, w_s, pi_s, 0.5 * step)
            a_ch, b_ch, w_s, pi_s = rot_em_both(a_ch, b_ch, w_s, pi_s)
            j_w1 = w_edge_current(w_s)                                        # Scalar+[E]
            pi_s = pi_s - (0.5 * step) * (d0_adj * (hodge_j[1] * (d0 * w_s)) + m_w_sq * hodge_j[0] * w_s)
            j_tot = e_charge * (j_lep + 0.5 * (j_w0 + j_w1))                  # Scalar+[E]
            # Symplectic DEC Maxwell leapfrog preserving exact discrete Gauss's law.
            ae = ae - (0.5 * step) * (pe / hodge_j[1] + d0_phi_j)
            pe = pe + step * (d1_adj * (hodge_j[2] * (d1 * ae)) + j_tot)
            ae = ae - (0.5 * step) * (pe / hodge_j[1] + d0_phi_j)
            return tuple(a_ch), tuple(b_ch), w_s, pi_s, ae, pe

        return jax.lax.fori_loop(0, n_substeps, body, (a_t, b_t, w_c, pi_c, a_em, pi_em))

    a_t = tuple(initial_a.materialize(jax_ctx))
    b_t = tuple(initial_b.materialize(jax_ctx))
    w_j, pi_j = w0.materialize(jax_ctx), pi0.materialize(jax_ctx)
    a_em_j = ctx.include_from_algebra(a_em0).materialize(jax_ctx)
    pi_em_j = ctx.include_from_algebra(pi_em0).materialize(jax_ctx)

    def pack_frame(at, bt, w_s, pi_s, ae, pe) -> WScatteringFrame:
        a_np = MultiChain(*(piece.materialize(ctx) for piece in at))
        b_np = MultiChain(*(piece.materialize(ctx) for piece in bt))
        w_np, pi_np = w_s.materialize(ctx), pi_s.materialize(ctx)
        a_em_np = space_ctx.include_from_algebra(ae.materialize(ctx))         # SpaceScalar+[E]
        pi_em_np = space_ctx.include_from_algebra(pe.materialize(ctx))        # SpaceScalar+[E]
        q_lep_v = lepton_vertex_charge(sphere, a_np, b_np)                    # Scalar+[V]
        q_w_v = (w_np * weak_charge_plane).scalar_product(pi_np.reverse())    # Scalar+[V]
        rho_tot = e_charge * (q_p_vert + space_ctx.include_from_algebra(q_lep_v + q_w_v))   # SpaceScalar+[V]
        gauss_err = maxwell_gauss_residual(sphere, pi_em_np, rho_tot, rho_bg).abs().max()   # [] SpaceScalar+
        e_elec, e_mag = maxwell_energies(sphere, a_em_np, pi_em_np)
        w_dens = space_ctx.include_from_algebra(w_np.scalar_norm_squared())   # SpaceScalar+[V]
        return WScatteringFrame(
            a_state=a_np,
            b_state=b_np,
            w_field=w_np,
            w_momentum=pi_np,
            w_density=w_dens,
            a_em=a_em_np,
            pi_em=pi_em_np,
            q_lepton=q_lep_v.sites.sum(),
            q_w=q_w_v.sites.sum(),
            gauss_error=gauss_err,
            maxwell_e_elec=e_elec,
            maxwell_e_mag=e_mag,
        )

    yield pack_frame(a_t, b_t, w_j, pi_j, a_em_j, pi_em_j)
    for _ in range(n_frames - 1):
        a_t, b_t, w_j, pi_j, a_em_j, pi_em_j = advance(a_t, b_t, w_j, pi_j, a_em_j, pi_em_j)
        yield pack_frame(a_t, b_t, w_j, pi_j, a_em_j, pi_em_j)


# =============================================================================
# Experiment 2: Live SU(3)_C Yang–Mills + live Skyrmion proton + 160-blade Unified Atom
# =============================================================================

def su3_exp(biv: ColorBivector, identity_rotor: ColorRotor) -> ColorRotor:
    """Fourth-order scaling-and-squaring Lie exponential (`2^4 = 16` scaling) on `ColorBivector` in `color_ga`."""
    scaled = 0.0625 * biv                                                     # [...] ColorBivector+
    b2 = (scaled * scaled).cast(ColorRotor)                                   # [...] ColorRotor+
    b3 = (b2 * scaled).cast(ColorRotor)                                       # [...] ColorRotor+
    b4 = (b2 * b2).cast(ColorRotor)                                           # [...] ColorRotor+
    rotor = identity_rotor + scaled.cast(ColorRotor) + 0.5 * b2 + (1.0 / 6.0) * b3 + (1.0 / 24.0) * b4   # [...] ColorRotor+
    for _ in range(4):
        rotor = (rotor * rotor).cast(ColorRotor)                              # [...] ColorRotor+
    return rotor


def seed_su3_gluon_packet(
    sphere: SphereDomain,
    r_center: float,
    width: float,
    scale_rg: float,
    scale_gb: float,
    scale_rb: float,
) -> tuple[ColorRotor, ColorBivector]:
    """Localized non-abelian magnetic gluon packet `(U_edge, E_gluon)` around the proton core with
    `E_gluon == 0` so non-abelian covariant Gauss's law starts at zero identically."""
    r_mid = sphere.topology.incidence[1, 0].mean(axis=0) * sphere.radii       # SpaceScalar+[E]
    env = color_ctx.include_from_algebra((-0.5 * ((r_mid - r_center) / width).squared()).exp())   # ColorScalar+[E]
    biv = (
        (scale_rg * env) * color_gluons[0]
        + (scale_gb * env) * color_gluons[5]
        + (scale_rb * env) * color_gluons[3]
    ).cast(ColorBivector)                                                     # ColorBivector+[E]
    identity_rotor = (0 * env + 1.0).cast(ColorRotor)                         # ColorRotor+[E]
    return su3_exp(biv, identity_rotor), 0 * biv


def ym_plaquette_force(sphere: SphereDomain, u_edge: ColorRotor) -> ColorBivector:
    """Variational Wilson plaquette force on every oriented edge of `sphere` (`ColorBivector+[E]`)
    satisfying `D_U^* ym_plaquette_force == 0` identically at every vertex."""
    inc21 = sphere.topology.incidence[2, 1]                                   # [3] Scalar+[F <- E]
    # Sorted triangle `(v0 < v1 < v2)` faces have closed boundary loop `e[2] (v0->v1), e[0] (v1->v2), ~e[1] (v2->v0)`.
    e0, e1, e2 = inc21 * u_edge                                               # ColorRotor+[F], ColorRotor+[F], ColorRotor+[F]
    holonomy = (e2 * e0 * e1.reverse()).cast(ColorRotor)                      # ColorRotor+[F]
    b0 = holonomy.select[2]                                                   # ColorBivector+[F]
    b1 = (e2.reverse() >> b0).select[2]                                       # ColorBivector+[F]
    w_f = color_ctx.include_from_algebra(sphere.hodge[2])                     # ColorScalar+[F]
    p0, p1 = su3_project(b0), su3_project(b1)                                 # ColorBivector+[F], ColorBivector+[F]
    return (
        inc21[2].adjugate() * (w_f * p0)
        + inc21[0].adjugate() * (w_f * p1)
        - inc21[1].adjugate() * (w_f * p0)
    )


def ym_covariant_gauss_residual(
    sphere: SphereDomain,
    u_edge: ColorRotor,
    e_gluon: ColorBivector,
) -> ColorBivector:
    """Non-abelian covariant divergence `D_U^* E_gluon` at every vertex of `sphere` (`ColorBivector+[V]`)."""
    tail_inc, head_inc = sphere.topology.incidence[1, 0]                      # Scalar+[E <- V], Scalar+[E <- V]
    e_back = (u_edge.reverse() >> e_gluon).select[2]                          # ColorBivector+[E]
    return tail_inc.adjugate() * e_gluon - head_inc.adjugate() * e_back


def ym_energies(
    sphere: SphereDomain,
    u_edge: ColorRotor,
    e_gluon: ColorBivector,
    g_ym: float,
) -> tuple[ColorScalar, ColorScalar]:
    """Chromoelectric and Wilson magnetic energies of the live simplicial gluon field."""
    e0, e1, e2 = sphere.topology.incidence[2, 1] * u_edge                     # ColorRotor+[F], ColorRotor+[F], ColorRotor+[F]
    holonomy = (e2 * e0 * e1.reverse()).cast(ColorRotor)                      # ColorRotor+[F]
    w_f = color_ctx.include_from_algebra(sphere.hodge[2])                     # ColorScalar+[F]
    w_e = color_ctx.include_from_algebra(sphere.hodge[1])                     # ColorScalar+[E]
    e_mag = (w_f * (1.0 - holonomy.select[0])).sites.sum() / (g_ym * g_ym)    # [] ColorScalar+
    e_el = (0.5 * g_ym * g_ym) * (e_gluon.scalar_norm_squared() / w_e).sites.sum()   # [] ColorScalar+
    return e_el, e_mag


def wilson_curvature_density(sphere: SphereDomain, u_edge: ColorRotor) -> SpaceScalar:
    """Locally gauge-invariant non-abelian Wilson plaquette curvature
    `(2 * (1 - holonomy.select[0])).clip(0.0, None).square_root()` averaged from faces onto vertices."""
    e0, e1, e2 = sphere.topology.incidence[2, 1] * u_edge                     # ColorRotor+[F], ColorRotor+[F], ColorRotor+[F]
    holonomy = (e2 * e0 * e1.reverse()).cast(ColorRotor)                      # ColorRotor+[F]
    face_curv = space_ctx.include_from_algebra((2.0 * (1.0 - holonomy.select[0])).clip(0.0, None).square_root())   # SpaceScalar+[F]
    w_f = sphere.hodge[2] * face_curv                                         # SpaceScalar+[F]
    v_sum = (sphere.topology.incidence[2, 0].adjugate() * (w_f / 3)).sum(axis=0)                  # SpaceScalar+[V]
    w_sum = (sphere.topology.incidence[2, 0].adjugate() * (sphere.hodge[2] / 3)).sum(axis=0)       # SpaceScalar+[V]
    return v_sum / w_sum


def gluon_energy_density(
    sphere: SphereDomain,
    u_edge: ColorRotor,
    e_gluon: ColorBivector,
    g_ym: float,
) -> SpaceScalar:
    """Locally gauge-invariant gluon field density combining Wilson magnetic curvature and
    chromoelectric energy density averaged onto vertices (`SpaceScalar+[V]`)."""
    b_curv = wilson_curvature_density(sphere, u_edge)                         # SpaceScalar+[V]
    e_norm_sq = space_ctx.include_from_algebra(e_gluon.scalar_norm_squared()) # SpaceScalar+[E]
    e_edge_density = ((g_ym * g_ym) * e_norm_sq / sphere.hodge[1].squared()).clip(0.0, None)      # SpaceScalar+[E]
    e_v_sum = (sphere.topology.incidence[1, 0].adjugate() * (sphere.hodge[1] * e_edge_density / 2)).sum(axis=0)
    e_w_sum = (sphere.topology.incidence[1, 0].adjugate() * (sphere.hodge[1] / 2)).sum(axis=0)
    return (b_curv.squared() / (g_ym * g_ym) + e_v_sum / e_w_sum).clip(0.0, None).square_root()


def verify_su3_ym_gauss_conservation(
    sphere: SphereDomain,
    u_edge: ColorRotor,
    e_gluon: ColorBivector,
    g_ym: float,
    step: float,
    n_steps: int,
) -> YangMillsGaussCheck:
    """Max non-abelian covariant Gauss residual `||D_U^* E||` and relative energy drift across
    `n_steps` of pure live simplicial Yang–Mills leapfrog on `sphere`."""
    inc21 = sphere.topology.incidence[2, 1]
    w_f_j = color_ctx.include_from_algebra(sphere.hodge[2]).materialize(color_jax_ctx)     # ColorScalar+[F]
    w_e_j = color_ctx.include_from_algebra(sphere.hodge[1]).materialize(color_jax_ctx)     # ColorScalar+[E]
    su3_proj_j = su3_project.materialize(color_jax_ctx)                                    # [] ColorBivector+ <- ColorBivector+
    one_r_j = (0 * w_e_j + 1.0).cast(ColorRotor)                                           # ColorRotor+[E]

    @jax.jit
    def ym_one_step(u_cur: ColorRotor, e_cur: ColorBivector) -> tuple[ColorRotor, ColorBivector]:
        e0, e1, e2 = inc21 * u_cur
        holonomy = (e2 * e0 * e1.reverse()).cast(ColorRotor)                  # ColorRotor+[F]
        b0 = holonomy.select[2]                                               # ColorBivector+[F]
        p0 = su3_proj_j(b0)                                                   # ColorBivector+[F]
        p1 = su3_proj_j((e2.reverse() >> b0).select[2])                       # ColorBivector+[F]
        force = (
            inc21[2].adjugate() * (w_f_j * p0)
            + inc21[0].adjugate() * (w_f_j * p1)
            - inc21[1].adjugate() * (w_f_j * p0)
        )                                                                     # ColorBivector+[E]
        e_next = e_cur + (step / (g_ym * g_ym)) * force                       # ColorBivector+[E]
        biv = ((step * g_ym * g_ym) / w_e_j) * e_next                         # ColorBivector+[E]
        u_next = (su3_exp(biv, one_r_j) * u_cur).cast(ColorRotor)             # ColorRotor+[E]
        return u_next, e_next

    u_c = u_edge.materialize(color_jax_ctx)
    e_c = e_gluon.materialize(color_jax_ctx)
    ee0, em0 = ym_energies(sphere, u_edge, e_gluon, g_ym)
    e0 = ee0 + em0                                                            # [] ColorScalar+
    max_div = cmv.scalar([0.0])                                               # [] ColorScalar+
    max_ed = cmv.scalar([0.0])                                                # [] ColorScalar+
    for _ in range(n_steps):
        u_c, e_c = ym_one_step(u_c, e_c)
        u_np, e_np = u_c.materialize(color_ctx), e_c.materialize(color_ctx)
        div_n = ym_covariant_gauss_residual(sphere, u_np, e_np).scalar_norm_squared().clip(0.0, None).square_root().max()
        max_div = where(div_n > max_div, div_n, max_div)
        ee, em = ym_energies(sphere, u_np, e_np, g_ym)
        ed = ((ee + em) / e0 - 1.0).abs()
        max_ed = where(ed > max_ed, ed, max_ed)
    return YangMillsGaussCheck(max_gauss_residual=max_div, max_energy_drift=max_ed)


def evolve_unified_atom(
    sphere: SphereDomain,
    initial_skyrmion: SadeVector,
    initial_skyrmion_vel: SadeVector,
    phi_nuc: SpaceScalar,
    initial_u_edge: ColorRotor,
    initial_e_gluon: ColorBivector,
    initial_a: MultiChain,
    initial_b: MultiChain,
    e_charge: float,
    electron_mass: float,
    quark_mass_vac: float,
    quark_mass_core: float,
    skyrme_c4: float,
    pion_mass: float,
    g_ym: float,
    g_strong: float,
    step: float,
    n_frames: int,
    n_substeps: int,
) -> Iterator[UnifiedAtomFrame]:
    """Yields `n_frames` dynamical states of one unified 160-blade 14D fermion field (trapped three-colour
    quark packet plus Higgs-coupled orbiting electron) coupled live to the breathing `B = +1` Skyrmion
    proton and live simplicial Yang–Mills gluon fields."""
    topology = sphere.topology
    dynamics = skyrme_dynamics(sphere, skyrme_c4, pion_mass)

    hodge_14_j = sphere.hodge.map(lambda h: ctx.include_from_algebra(h).materialize(jax_ctx))
    d_plain = topology.coboundary
    skew_j = d_plain - ChainMap.diagonal(1 / hodge_14_j) * d_plain.adjugate() * ChainMap.diagonal(hodge_14_j)

    # 6D colour operators in JAX: Yang–Mills plaquette force, covariant coboundary, and Noether pairing.
    hodge_color_j = sphere.hodge.map(lambda h: color_ctx.include_from_algebra(h).materialize(color_jax_ctx))
    m_color = ChainMap.diagonal(hodge_color_j)
    m_inv_color = ChainMap.diagonal(1 / hodge_color_j)
    skew_plain_color = d_plain - m_inv_color * d_plain.adjugate() * m_color
    inc21 = topology.incidence[2, 1]
    v6_j = color_vec_basis.materialize(color_jax_ctx)                         # [6] ColorVector+
    su3_proj_j = su3_project.materialize(color_jax_ctx)                       # [] ColorBivector+ <- ColorBivector+
    one_r_j = (0 * hodge_color_j[1] + 1.0).cast(ColorRotor)                   # ColorRotor+[E]

    # 14D unified atom (160 blades) static operators and precomputed half-step electrostatic rotors.
    q_rev_j = quark_basis_six_rev.materialize(jax_ctx)                        # [6] Even+
    q_fwd_j = quark_basis_six.materialize(jax_ctx)                            # [6] Even+
    mop_e_j = (lepton_mass_operator * electron_mass).materialize(jax_ctx)     # [] Odd+
    phi_half_chain = topology.vertex_average(MultiChain(ctx.include_from_algebra((0.5 * step * e_charge) * phi_nuc)))
    em_rotors_half = tuple(
        phi_half_chain.map(lambda ang, f=factor, p=plane: ((f * ang) * p).exp()).materialize(jax_ctx)
        for factor, plane in em_plane_weights
    )

    def to_color_vec(fermion_ch: MultiChain) -> MultiChain:
        """Projects the 14D quark triplet onto the six-component `ColorVector` representation."""
        return MultiChain(*(
            (color_jax_ctx.include_from_algebra(fermion_ch[g].scalar_product(q_rev_j)) * v6_j).sum(axis=0)
            for g in range(4)
        ))

    def fermion_deriv(u_cur: ColorRotor, fermion_ch: MultiChain, mq_ch: MultiChain, skew_sign: float) -> MultiChain:
        """Combines the skew fermion derivative, 6D `ChainMap.coboundary` colour transport, quark bag mass, and lepton Higgs mass."""
        q_ch = to_color_vec(fermion_ch)
        d_u = ChainMap.coboundary(topology, (u_cur.reverse() >> ColorVector).cast(ColorEndomorphism))
        diff_c = (d_u - m_inv_color * d_u.adjoint() * m_color)(q_ch) - skew_plain_color(q_ch)
        skew_part = skew_j(fermion_ch)
        return MultiChain(*(
            skew_sign * skew_part[g]
            + (jax_ctx.include_from_algebra((skew_sign * diff_c[g] + mq_ch[g] * q_ch[g]).scalar_product(v6_j)) * q_fwd_j).sum(axis=0)
            + (mop_e_j * fermion_ch[g]).cast(UnifiedAtom)
            for g in range(4)
        ))

    def ym_update(u_cur: ColorRotor, e_cur: ColorBivector, a_h: MultiChain, b_h: MultiChain) -> tuple[ColorRotor, ColorBivector]:
        """Advances Yang–Mills colour links and chromoelectric momenta with two-way quark colour current."""
        e0, e1, e2 = inc21 * u_cur
        holonomy = (e2 * e0 * e1.reverse()).cast(ColorRotor)                  # ColorRotor+[F]
        b0 = holonomy.select[2]                                               # ColorBivector+[F]
        p0, p1 = su3_proj_j(b0), su3_proj_j((e2.reverse() >> b0).select[2])
        f_plaq = (
            inc21[2].adjugate() * (hodge_color_j[2] * p0)
            + inc21[0].adjugate() * (hodge_color_j[2] * p1)
            - inc21[1].adjugate() * (hodge_color_j[2] * p0)
        )                                                                     # ColorBivector+[E]
        a_q, b_q = to_color_vec(a_h), to_color_vec(b_h)
        transport_dual = (u_cur.reverse() >> ColorAntivector).cast(ColorAntivectorMap)
        anti_flux = (
            ChainMap.coboundary_edge_pairing(topology, m_color(a_q).dual(), b_q.dual(), transport_dual)
            + ChainMap.coboundary_edge_pairing(topology, m_color(b_q).dual(), a_q.dual(), transport_dual)
        )                                                                     # ColorAntibivector-[E]
        j_quark = su3_proj_j((-anti_flux.dual_inverse()).cast(ColorBivector)) # ColorBivector+[E]
        e_new = e_cur + step * ((1.0 / (g_ym * g_ym)) * f_plaq - g_strong * j_quark)   # ColorBivector+[E]
        biv_step = ((step * g_ym * g_ym) / hodge_color_j[1]) * e_new          # ColorBivector+[E]
        return (su3_exp(biv_step, one_r_j) * u_cur).cast(ColorRotor), e_new

    def rot_em_half(ch: MultiChain) -> MultiChain:
        for rot in em_rotors_half:
            ch = rot * ch
        return ch

    @jax.jit
    def advance(u_sk, v_sk, u_e, e_g, a_t, b_t):
        def body(_, st):
            us, vs, ue, eg, at, bt = st
            am, bm = MultiChain(*at), MultiChain(*bt)
            # Advance live B = +1 Skyrmion proton and refresh live chiral quark bag mass.
            us, vs = dynamics.verlet_step(us, vs, step)
            sigma = color_jax_ctx.include_from_algebra(us.scalar_product(jdmv.s))   # ColorScalar+[V]
            mq_v = quark_mass_core + (quark_mass_vac - quark_mass_core) * (0.5 * (1.0 + sigma)).clip(0.0, 1.0)
            mq_ch = topology.vertex_average(MultiChain(mq_v))
            # First fermion half-kick, half-EM rotation, and live SU(3)_C Yang-Mills update.
            b_mid = bm + (0.5 * step) * fermion_deriv(ue, am, mq_ch, 1.0)
            a_h, b_h = rot_em_half(am), rot_em_half(b_mid)
            ue_new, eg_new = ym_update(ue, eg, a_h, b_h)
            # Full fermion drift, second half-EM rotation, and second half-kick under live U_edge_new.
            a_h2 = a_h - step * fermion_deriv(ue_new, b_h, mq_ch, -1.0)
            a_n, b_pre = rot_em_half(a_h2), rot_em_half(b_h)
            b_n = b_pre + (0.5 * step) * fermion_deriv(ue_new, a_n, mq_ch, 1.0)
            return us, vs, ue_new, eg_new, tuple(a_n), tuple(b_n)

        return jax.lax.fori_loop(0, n_substeps, body, (u_sk, v_sk, u_e, e_g, a_t, b_t))

    u_sk_j = initial_skyrmion.materialize(sade_jax_ctx)
    v_sk_j = initial_skyrmion_vel.materialize(sade_jax_ctx)
    u_e_j = initial_u_edge.materialize(color_jax_ctx)
    e_g_j = initial_e_gluon.materialize(color_jax_ctx)
    a_t = tuple(initial_a.materialize(jax_ctx))
    b_t = tuple(initial_b.materialize(jax_ctx))

    def pack_frame(us, ue, eg, at, bt) -> UnifiedAtomFrame:
        u_sk_np = us.materialize(sade_ctx)
        u_e_np = ue.materialize(color_ctx)
        e_g_np = eg.materialize(color_ctx)
        a_np = MultiChain(*(piece.materialize(ctx) for piece in at))
        b_np = MultiChain(*(piece.materialize(ctx) for piece in bt))
        ee, em = ym_energies(sphere, u_e_np, e_g_np, g_ym)
        return UnifiedAtomFrame(
            a_state=a_np,
            b_state=b_np,
            mass_direction=u_sk_np,
            u_edge=u_e_np,
            e_gluon=e_g_np,
            wilson_curvature=wilson_curvature_density(sphere, u_e_np),
            gluon_density=gluon_energy_density(sphere, u_e_np, e_g_np, g_ym),
            ym_e_elec=ee,
            ym_e_mag=em,
            skyrmion_winding=skyrmion_winding(sphere, u_sk_np),
            skyrmion_radius=skyrmion_core_radius(sphere, u_sk_np),
        )

    yield pack_frame(u_sk_j, u_e_j, e_g_j, a_t, b_t)
    for _ in range(n_frames - 1):
        u_sk_j, v_sk_j, u_e_j, e_g_j, a_t, b_t = advance(u_sk_j, v_sk_j, u_e_j, e_g_j, a_t, b_t)
        yield pack_frame(u_sk_j, u_e_j, e_g_j, a_t, b_t)


# =============================================================================
# Observables, baryon singlet gauge invariance, and 14D blade-width scaling
# =============================================================================

def species_chain_density(a_state: MultiChain, b_state: MultiChain, species: Extensor) -> MultiChain:
    """Per-simplex probability density of one 14D fermion species summed over its basis and
    `phase_plane` components across both leapfrog halves."""
    sp_j = species * phase_plane                                              # [] Multivector+
    return MultiChain(*(
        space_ctx.include_from_algebra(
            a_state[g].scalar_product(~species).squared()
            + a_state[g].scalar_product(~sp_j).squared()
            + b_state[g].scalar_product(~species).squared()
            + b_state[g].scalar_product(~sp_j).squared()
        )
        for g in range(len(a_state))
    ))


def species_density_vertices(
    sphere: SphereDomain,
    a_state: MultiChain,
    b_state: MultiChain,
    species: Extensor,
) -> SpaceScalar:
    """The density at the vertices of one kind of fermion (`SpaceScalar+[V]`), with the same total as on the cells."""
    density = species_chain_density(a_state, b_state, species)
    return sphere.topology.vertex_average.adjugate()(sphere.hodge * density)[0] / sphere.hodge[0]


def species_probability_and_radius(
    sphere: SphereDomain,
    a_state: MultiChain,
    b_state: MultiChain,
    species: Extensor,
) -> tuple[SpaceScalar, SpaceScalar]:
    """Total Hodge-integrated probability and probability-weighted mean geodesic radius of one 14D
    fermion species."""
    weighted = sphere.hodge * species_chain_density(a_state, b_state, species)
    r_chain = sphere.topology.vertex_average(MultiChain(sphere.radii))
    prob = weighted.sites.sum()                                               # [] SpaceScalar+
    rad_num = (weighted * r_chain).sites.sum()                                # [] SpaceScalar+
    safe_prob = where(prob > 1e-14, prob, prob * 0 + 1.0)                     # [] SpaceScalar+
    return prob, where(prob > 1e-14, rad_num / safe_prob, prob * 0)


def baryon_singlet_determinant(first: Extensor, second: Extensor, third: Extensor) -> Extensor:
    """The combination of three quark states that has no colour, which no turn of colour alters."""
    def components(state: Extensor) -> tuple[Extensor, Extensor, Extensor]:
        return tuple(
            state.scalar_product(~uk) + state.scalar_product(~(uk * phase_plane)) * phase_plane
            for uk in (u_red_left, u_green_left, u_blue_left)
        )

    a0, a1, a2 = components(first)                                            # [...] Even+, Even+, Even+
    b0, b1, b2 = components(second)                                           # [...] Even+, Even+, Even+
    c0, c1, c2 = components(third)                                            # [...] Even+, Even+, Even+
    return a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0)


def verify_baryon_singlet_gauge_invariance(
    sphere: SphereDomain,
    a_state: MultiChain,
    seed: int,
) -> GaugeInvarianceCheck:
    """Random local colour gauge transformations at every vertex verify invariance of the
    quark colour-summed density, three-quark baryon singlet determinant, and Higgs-coupled electron."""
    rng = np.random.default_rng(seed)
    V, E, F, T = sphere.n_elements
    ang_rg = mv.scalar(rng.standard_normal((V, 1)) * 0.9)                     # [V] Scalar+
    ang_gb = mv.scalar(rng.standard_normal((V, 1)) * 0.9)                     # [V] Scalar+
    ang_rb = mv.scalar(rng.standard_normal((V, 1)) * 0.9)                     # [V] Scalar+
    g_site = (
        (0.5 * ang_rg * mv.rg).exp()
        * (0.5 * ang_rg * mv.uv).exp()
        * (0.5 * ang_gb * mv.gb).exp()
        * (0.5 * ang_gb * mv.vw).exp()
        * (0.5 * ang_rb * mv.rb).exp()
        * (0.5 * ang_rb * mv.uw).exp()
    )                                                                         # [V] Even+

    fermion_vertices = a_state[0].batch()                                     # [V] Multivector+
    q_only = quark_projector * fermion_vertices                               # [V] Multivector+
    q_gauge = g_site * q_only                                                 # [V] Multivector+
    rho_before = q_only.scalar_norm_squared()                                 # [V] Scalar+
    rho_after = q_gauge.scalar_norm_squared()                                 # [V] Scalar+
    quark_density_err = (rho_after - rho_before).abs().max() / rho_before.max()   # [] Scalar+

    c1 = mv.scalar(rng.standard_normal((V, 1)))                               # [V] Scalar+
    c2 = mv.scalar(rng.standard_normal((V, 1)))                               # [V] Scalar+
    c3 = mv.scalar(rng.standard_normal((V, 1)))                               # [V] Scalar+
    p1 = c1 * u_red_left + 0.3 * c2 * u_green_left * phase_plane + 0.2 * c3 * u_blue_left                   # [V] Even+
    p2 = -0.25 * c3 * u_red_left * phase_plane + c2 * u_green_left + 0.35 * c1 * u_blue_left * phase_plane  # [V] Even+
    p3 = 0.15 * c2 * u_red_left - 0.2 * c1 * u_green_left + c3 * u_blue_left + 0.25 * c1 * u_blue_left * phase_plane   # [V] Even+
    det_before = baryon_singlet_determinant(p1, p2, p3)                       # [V] Even+
    det_after = baryon_singlet_determinant(g_site * p1, g_site * p2, g_site * p3)   # [V] Even+
    baryon_det_err = (
        (det_after - det_before).scalar_norm_squared().abs().square_root().max()
        / det_before.scalar_norm_squared().abs().square_root().max()
    )                                                                         # [] Scalar+

    e_only = lepton_projector * fermion_vertices                              # [V] Multivector+
    electron_blind_err = (g_site * e_only - e_only).scalar_norm_squared().abs().square_root().max()   # [] Scalar+
    return GaugeInvarianceCheck(
        quark_density_invariance=quark_density_err,
        baryon_singlet_invariance=baryon_det_err,
        electron_colour_blindness=electron_blind_err,
    )


def benchmark_14d_widths(sphere: SphereDomain, n_bench_steps: int) -> WidthBenchmark:
    """Measured single-core JAX leapfrog step latency and double-precision state footprint across
    active 14D blade widths `(32, 96, 160, 256, 512)` on `sphere`."""
    hodge_14_j = sphere.hodge.map(lambda h: ctx.include_from_algebra(h).materialize(jax_ctx))
    d_plain = sphere.topology.coboundary
    skew_j = d_plain - ChainMap.diagonal(1 / hodge_14_j) * d_plain.adjugate() * ChainMap.diagonal(hodge_14_j)
    total_simplices = sum(sphere.n_elements)

    all_left = (nu_left, e_left, u_red_left, u_green_left, u_blue_left, d_red_left, d_green_left, d_blue_left)
    all_right = (nu_right, e_right, u_red_right, u_green_right, u_blue_right, d_red_right, d_green_right, d_blue_right)
    templates = (
        ("1 state", e_left + e_left * phase_plane),
        ("e_L,e_R,nu_L", lepton_higgs_sector),
        ("u_rgbL+e", unified_atom_sector),
        ("all 8 L", reduce(add, (s + s * phase_plane for s in all_left))),
        ("all 16 L+R", reduce(add, (s + s * phase_plane for s in all_left + all_right))),
    )

    labels, widths, step_ms, compile_s, state_mb = [], [], [], [], []
    for label, tmpl in templates:
        n_blades = len(tmpl.gatype.subspaces[0])
        a0 = MultiChain(*(
            (mv.scalar(np.full((count, 1), 0.01)) * tmpl).field().materialize(jax_ctx)
            for count in sphere.n_elements
        ))
        b0 = MultiChain(*(
            (mv.scalar(np.full((count, 1), 0.01)) * tmpl).field().materialize(jax_ctx)
            for count in sphere.n_elements
        ))

        @jax.jit
        def run_steps(a_tuple: tuple, b_tuple: tuple) -> tuple[tuple, tuple]:
            def body(_, carry):
                am, bm = MultiChain(*carry[0]), MultiChain(*carry[1])
                b_half = bm + 0.015 * (skew_j(am) + am)
                a_next = am - 0.03 * (-skew_j(b_half) + b_half)
                b_next = b_half + 0.015 * (skew_j(a_next) + a_next)
                return tuple(a_next), tuple(b_next)

            return jax.lax.fori_loop(0, n_bench_steps, body, (a_tuple, b_tuple))

        at, bt = tuple(a0), tuple(b0)
        t0 = time.perf_counter()
        at, bt = run_steps(at, bt)
        jax.block_until_ready(at)
        t_compile = time.perf_counter() - t0

        t0 = time.perf_counter()
        at, bt = run_steps(at, bt)
        jax.block_until_ready(at)
        t_step = (time.perf_counter() - t0) / n_bench_steps

        mem_mb = 2.0 * total_simplices * n_blades * 8.0 / (1024.0 * 1024.0)
        labels.append(label)
        widths.append(n_blades)
        step_ms.append(t_step * 1000.0)
        compile_s.append(t_compile)
        state_mb.append(mem_mb)

        jax.clear_caches()
        gc.collect()

    return WidthBenchmark(
        labels=tuple(labels),
        widths=np.asarray(widths, dtype=int),
        step_ms=np.asarray(step_ms, dtype=float),
        compile_s=np.asarray(compile_s, dtype=float),
        state_mb=np.asarray(state_mb, dtype=float),
        total_simplices=total_simplices,
    )
