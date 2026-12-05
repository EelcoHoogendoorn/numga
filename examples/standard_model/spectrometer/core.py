"""Fourteen-dimensional fermion dynamics evolve on a planar simplicial magnetic spectrometer.

One real geometric algebra spans spacetime alongside weak, mass, and colour-lepton internal directions, holding
a complete generation of sixteen matter and sixteen antimatter fermions inside a single minimal left ideal.
Every fermion couples to a static applied magnetic field through one universal electric-charge bivector so up
quarks, neutrinos, down quarks, and electrons fan out along cyclotron arcs in the measured charge ratio of
`2/3`, `0`, `-1/3`, and `-1`, while static localized weak and colour barriers flip flavour only on left-handed
states and rotate quark colour along an unchanged magnetic path.

An algebra over `x+ y+ z+ t- s+ a+ d+ e+ r+ g+ b+ u+ v+ w+` joins four-dimensional spacetime with weak-mass
and colour-lepton internal directions. Four commuting involutions form `ideal_projector`, whose right-hand
phase plane `phase_plane` grades sixteen matter states (`matter_grading`), while right-multiplication by
`charge_conjugation` carries them one to one onto sixteen antimatter counterparts and reverses every charge.
Inside the forty-five internal bivectors, the twenty-four planes leaving `su5_symplectic` unchanged and the
twenty-one planes leaving `sade` unchanged intersect in the twelve force planes of the electric, weak, and
colour interactions. One rotor from each force multiplies to the identity with cyclic orders six, two, and
three, and the symmetric vacuum duality map `internal_vacuum = InternalBivector.dual()` fixes the bare
coupling weights `1/8`, `5/24`, and `1/3` and mixing ratio `3/8`. The fourteen-dimensional pseudoscalar
`full_chirality` locks spacetime handedness to internal weak handedness. On a planar simplicial topology, edge
parallel transport factored across the four commuting planes of `electric_charge` and assembled over
`topology.coboundary_edges` builds a skew-adjoint fermion derivative `skew_d = d_a - d_a_star`. Charged
fermions acquire rest mass through the self-adjoint Higgs operator `mass * charged_higgs`, coupling left and
right halves (`s * left == right`) while keeping the neutrino massless (`charged_higgs * nu_left == 0`); the
weak-barrier run uses zero mass so left and right stay separate in flight. On this two-dimensional chamber,
left and right label even and odd grades in the ten internal directions, while spatial mirror reflection is
studied in `electroweak_higgs`.

In conventional matrix and Lie-algebra notation, one Standard Model generation is assembled from separate
representations of $\\mathrm{SU}(3)_C \\times \\mathrm{SU}(2)_L \\times \\mathrm{U}(1)_Y$, the twelve-dimensional
intersection is $\\mathfrak{su}(5) \\cap (\\mathfrak{su}(4) \\oplus \\mathfrak{su}(2)_L \\oplus \\mathfrak{su}(2)_R)$
inside $\\mathfrak{so}(10)$ with $\\mathbb{Z}_6$ kernel closure, electric charge $Q = T_3 + Y/2$ is assigned
per multiplet, and time evolution is written via $i \\partial_t \\psi = H \\psi$.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import jax
import numpy as np

from numga import Algebra, JaxContext, NumpyContext, concatenate, stack
from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor
from numga.sparse import Sparse, SparseExtensor
from numga.topology import Simplicial

jax.config.update("jax_enable_x64", True)

# Spacetime (x+y+z+t-), weak/mass (s+a+d+e+), and colour/lepton (r+g+b+u+v+w+) unified in Cl(13, 1).
ga = Algebra("x+y+z+t-s+a+d+e+r+g+b+u+v+w+")
ctx = NumpyContext(ga)
jax_ctx = JaxContext(ga)
mv = ctx.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
InternalBivector = ga.gatype.bivector().derive.within(Algebra("s+a+d+e+r+g+b+u+v+w+"))   # Bivector+
internal_vacuum = InternalBivector.dual()                                     # [] Antibivector- <- Bivector+

# Planar spatial slice holding chamber vertex positions, simplex areas, and barycentric Hodge weights.
space_ga = Algebra("x+y+")
space_ctx = NumpyContext(space_ga)
smv = space_ctx.multivector

SpaceScalar = space_ga.gatype.scalar()                                        # Scalar+
Point = space_ga.gatype.antivector()                                          # Antivector-

# Minimal left ideal projector in the ten internal directions of positive square and right-hand phase plane.
ideal_projector = (1 - mv.sade) * (1 - mv.rugv) * (1 - mv.rubw) * (1 - mv.deru) * (1 / 16)   # [] Even+
phase_plane = mv.sa                                                           # [] Bivector+
higgs_direction = mv.s                                                        # [] Vector+
# Charged-fermion projector annihilating nu_L and nu_R so charged_higgs couples L <-> R on u, d, e alone.
neutrino_projector = (1 - mv.rugv) * (1 - mv.rubw) * (1 - mv.deru) * (1 / 8)  # [] Even+
charged_projector = 1 - neutrino_projector                                    # [] Even+
charged_higgs = charged_projector * higgs_direction                           # [] Odd+

# Electroweak isospin, baryon-minus-lepton number, hypercharge, and universal electric-charge bivector.
weak_isospin_left = 0.25 * (mv.sa + mv.de)                                    # [] Bivector+
weak_isospin_right = -0.25 * (mv.sa - mv.de)                                  # [] Bivector+
baryon_minus_lepton = -(1 / 3) * (mv.ru + mv.gv + mv.bw)                      # [] Bivector+
hypercharge = 2 * weak_isospin_right + baryon_minus_lepton                    # [] Bivector+
# In the sum of the two weak planes the part in `sa` cancels, leaving `0.5 * mv.de`, so `electric_charge` lies in four planes that commute.
electric_charge = 0.5 * mv.de + 0.5 * baryon_minus_lepton                     # [] Bivector+

# Baez-Huerta five-plane bivector, charge conjugation, gradings, and leptoquark generators in Cl(10, 0) <= Cl(13, 1).
su5_symplectic = -mv.sa + mv.de + mv.ru + mv.gv + mv.bw                       # [] Bivector+
charge_conjugation = mv.sdrgb                                                 # [] Odd+
matter_grading = mv.rgbuvw                                                    # [] Even+
internal_chirality = mv.sadergbuvw                                            # [] Even+
spacetime_chirality = mv.xyzt                                                 # [] Even+
full_chirality = spacetime_chirality * internal_chirality                     # [] Even+
fock_vacuum = 4 * mv.drgb * ideal_projector                                   # [] Even+
pati_salam_leptoquark = 0.5 * (mv.gb - mv.vw)                                 # [] Bivector+
su5_leptoquark = 0.5 * (mv.dg + mv.ev)                                        # [] Bivector+

# Chiral weak-isospin ladder bivectors acting exclusively on left-handed doublets.
weak_ladder = 0.25 * (mv.sd - mv.ae)                                          # [] Bivector+
weak_ladder_phase = 0.25 * (mv.se + mv.ad)                                    # [] Bivector+

# Eight colour-mixing SU(3)_C gluon bivectors commuting with electric_charge, higgs_direction, and weak_ladder.
gluon_rg = 0.5 * (mv.rg + mv.uv)                                              # [] Bivector+
colour_center = mv.ru + mv.gv - 2 * mv.bw                                     # [] Bivector+
gluons = stack((
    gluon_rg,
    0.5 * (mv.rv + mv.gu),
    0.5 * (mv.ru - mv.gv),
    0.5 * (mv.rb + mv.uw),
    0.5 * (mv.rw + mv.bu),
    0.5 * (mv.gb + mv.vw),
    0.5 * (mv.gw + mv.bv),
    (1 / np.sqrt(12)) * colour_center,
))                                                                            # [8] Bivector+

# Twelve mutually orthogonal Standard Model gauge generators spanning u(1)_Y + su(2)_L + su(3)_C.
standard_model_generators = concatenate([
    stack((hypercharge, weak_isospin_left, weak_ladder, weak_ladder_phase)),
    gluons,
])                                                                            # [...] Bivector+

# Complete generation basis scaled by 4 so every basis state and its phase-rotated state have unit norm.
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

left_states = stack((
    nu_left, e_left, u_red_left, u_green_left, u_blue_left, d_red_left, d_green_left, d_blue_left,
))                                                                            # [8] Even+
right_states = stack((
    nu_right, e_right, u_red_right, u_green_right, u_blue_right, d_red_right, d_green_right, d_blue_right,
))                                                                            # [8] Odd+

generation_names = (
    "nu_L", "e_L", "u_rL", "u_gL", "u_bL", "d_rL", "d_gL", "d_bL",
    "nu_R", "e_R", "u_rR", "u_gR", "u_bR", "d_rR", "d_gR", "d_bR",
)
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

# Sixteen antimatter counterpart states spanning F* = F * charge_conjugation inside Cl(10, 0) * P.
antimatter_right = left_states * charge_conjugation                           # [8] Odd+
antimatter_left = right_states * charge_conjugation                           # [8] Even+
antimatter_states = tuple(
    (f"bar_{name[:-1]}{'R' if chirality == 'L' else 'L'}", state * charge_conjugation, "R" if chirality == "L" else "L")
    for name, state, chirality in generation_states
)

# Closed Dirac doublet and mixing sectors for massive charged species, the massless weak doublet, and colour rotation.
u_red_dirac = u_red_left + u_red_left * phase_plane + u_red_right + u_red_right * phase_plane   # [] Multivector+
d_red_dirac = d_red_left + d_red_left * phase_plane + d_red_right + d_red_right * phase_plane   # [] Multivector+
e_dirac = e_left + e_left * phase_plane + e_right + e_right * phase_plane                       # [] Multivector+
weak_doublet_sector = u_red_left + u_red_left * phase_plane + d_red_left + d_red_left * phase_plane   # [] Even+
colour_rg_sector = (
    u_red_dirac + u_green_left + u_green_left * phase_plane + u_green_right + u_green_right * phase_plane
)                                                                             # [] Multivector+


@dataclass(frozen=True)
class SpectrometerChamber:
    """Planar simplicial chamber topology, vertex positions, edge steps, triangle areas, and Hodge weights."""
    topology: Simplicial
    vertices: Point                                                           # Point-[V]
    edge_steps: Point                                                         # Point-[E]
    areas: SpaceScalar                                                        # SpaceScalar+[F]
    hodge: MultiChain                                                         # SpaceScalar+[N[k]]
    length_x: float
    length_y: float

    @property
    def n_elements(self) -> tuple[int, ...]:
        return self.topology.n_elements

    @property
    def n_grades(self) -> int:
        return len(self.topology.n_elements)


class GenerationSpectrum(NamedTuple):
    """Exact `(B - L, I_3L, I_3R, Q)` eigenvalues and eigenstate residuals across the sixteen generation states."""
    names: tuple[str, ...]
    chiralities: tuple[str, ...]
    baryon_minus_lepton: Scalar                                               # [...] Scalar+
    weak_isospin_left: Scalar                                                 # [...] Scalar+
    weak_isospin_right: Scalar                                                # [...] Scalar+
    electric_charge: Scalar                                                   # [...] Scalar+
    residuals: Scalar                                                         # [...] Scalar+


class AlgebraicInvariants(NamedTuple):
    """Commutator and annihilation norms certifying electroweak, colour, and Higgs relations in 14D."""
    projector_idempotent: Scalar                                              # [] Scalar+
    electric_charge_decomposition: Scalar                                     # [] Scalar+
    comm_charge_higgs: Scalar                                                 # [] Scalar+
    comm_charge_spacetime: Scalar                                             # [] Scalar+
    comm_charge_gluons: Scalar                                                # [] Scalar+
    comm_higgs_gluons: Scalar                                                 # [] Scalar+
    comm_weak_gluons: Scalar                                                  # [] Scalar+
    weak_on_right: Scalar                                                     # [] Scalar+
    gluon_on_leptons: Scalar                                                  # [] Scalar+
    higgs_maps_left_to_right: Scalar                                          # [] Scalar+
    charged_higgs_self_adjoint: Scalar                                        # [] Scalar+
    charged_higgs_on_neutrinos: Scalar                                        # [] Scalar+
    charged_higgs_on_charged: Scalar                                          # [] Scalar+
    comm_charged_higgs_charge: Scalar                                         # [] Scalar+
    comm_charged_higgs_gluons: Scalar                                         # [] Scalar+


class ConjugationInvariants(NamedTuple):
    """Residuals for the thirty-two-state `F + F*` ideal, five-plane Fock vacuum, and leptoquark actions."""
    fock_vacuum_match: Scalar                                                 # [] Scalar+
    fock_vacuum_five_planes: Scalar                                           # [] Scalar+
    fock_vacuum_su5_omega: Scalar                                             # [] Scalar+
    phase_anticomm_charge_conj: Scalar                                        # [] Scalar+
    matter_grading_f: Scalar                                                  # [] Scalar+
    matter_grading_f_star: Scalar                                             # [] Scalar+
    f_orth_f_star: Scalar                                                     # [] Scalar+
    eigenvalue_reversal: Scalar                                               # [] Scalar+
    pati_salam_lq_action: Scalar                                              # [] Scalar+
    pati_salam_lq_comm_matter: Scalar                                         # [] Scalar+
    pati_salam_lq_comm_sade: Scalar                                           # [] Scalar+
    pati_salam_lq_comm_su5: Scalar                                            # [] Scalar+
    su5_lq_action: Scalar                                                     # [] Scalar+
    su5_lq_explicit_blade: Scalar                                             # [] Scalar+
    su5_lq_comm_su5: Scalar                                                   # [] Scalar+
    su5_lq_comm_chirality: Scalar                                             # [] Scalar+
    su5_lq_comm_matter: Scalar                                                # [] Scalar+


class IntersectionResult(NamedTuple):
    """Dimensions of the two larger sets of internal rotation planes, their twelve-plane intersection, and span residual."""
    dim_u5: int
    dim_su5: int
    dim_ps: int
    dim_sm: int
    span_residual: Scalar                                                     # [] Scalar+


class ElectroweakMixing(NamedTuple):
    """Tree-level electroweak coupling weights and Weinberg mixing ratio under `internal_vacuum`."""
    adjugate_residual: Scalar                                                 # [] Scalar+
    weak_weight: Scalar                                                       # [] Scalar+
    hypercharge_weight: Scalar                                                # [] Scalar+
    charge_weight: Scalar                                                     # [] Scalar+
    cross_weight: Scalar                                                      # [] Scalar+
    sin2_theta_w: Scalar                                                      # [] Scalar+


class ChiralityLock(NamedTuple):
    """Fourteen-dimensional chirality-lock residuals across all thirty-two states and mixed photon trivector check."""
    full_chirality_square: Scalar                                             # [] Scalar+
    weyl_projector_idempotent: Scalar                                         # [] Scalar+
    chirality_lock_32: Scalar                                                 # [] Scalar+
    mixed_photon_trivector: Scalar                                            # [] Scalar+


class Z6Kernel(NamedTuple):
    """Closure error, nontrivial distances from identity, and cyclic orders `(6, 2, 3)` of the three-force kernel rotors."""
    product_minus_one: Scalar                                                 # [] Scalar+
    hypercharge_distance: Scalar                                              # [] Scalar+
    weak_distance: Scalar                                                     # [] Scalar+
    colour_distance: Scalar                                                   # [] Scalar+
    hypercharge_order_6: Scalar                                               # [] Scalar+
    weak_order_2: Scalar                                                      # [] Scalar+
    colour_order_3: Scalar                                                    # [] Scalar+


class FermionOperators(NamedTuple):
    """Gauge-covariant fermion derivative `ChainMap` operators and 14D Hodge weights on the planar chamber."""
    d_a: ChainMap                                                             # Even+[N[k + 1] <- N[k]]
    d_a_star: ChainMap                                                        # Even+[N[k - 1] <- N[k]]
    skew_d: ChainMap                                                          # Even+[N[k] <- N[j]]
    dirac: ChainMap                                                           # Multivector+[N[k] <- N[j]]
    dirac_star: ChainMap                                                      # Multivector+[N[k] <- N[j]]
    hodge: ChainMap                                                           # Scalar+[N[k] <- N[k]]
    hodge_inverse: ChainMap                                                   # Scalar+[N[k] <- N[k]]
    hodge_weights: MultiChain                                                 # Scalar+[N[k]]


# --- plumbing -------------------------------------------------------------------------
def planar_chamber(n_x: int, n_y: int, length_x: float, length_y: float) -> SpectrometerChamber:
    """A mirror-symmetric (`y -> -y`) planar simplicial chamber spanning `[0, length_x] x [-length_y/2, length_y/2]`
    with positive barycentric Hodge weights across vertices, edges, and triangles."""
    xs = np.linspace(0.0, length_x, n_x)
    ys = np.linspace(-length_y / 2, length_y / 2, n_y)
    # Alternate quad diagonals across adjacent cells so vertical reflection symmetry holds across the midline.
    grid = np.arange(n_x * n_y, dtype=np.intp).reshape(n_y, n_x)              # [n_y, n_x]
    v00, v10 = grid[:-1, :-1], grid[:-1, 1:]                                  # [n_y - 1, n_x - 1], [n_y - 1, n_x - 1]
    v01, v11 = grid[1:, :-1], grid[1:, 1:]                                    # [n_y - 1, n_x - 1], [n_y - 1, n_x - 1]
    even = ((np.arange(n_y - 1)[:, None] + np.arange(n_x - 1)[None, :]) % 2 == 0)[..., None]
    tri_a = np.where(even, np.stack((v00, v10, v11), axis=-1), np.stack((v00, v10, v01), axis=-1))
    tri_b = np.where(even, np.stack((v00, v11, v01), axis=-1), np.stack((v10, v11, v01), axis=-1))
    triangles = np.stack((tri_a, tri_b), axis=2).reshape(-1, 3)               # [F, 3]

    V = n_x * n_y
    topology = Simplicial(V, triangles)
    iy_v, ix_v = np.divmod(np.arange(V), n_x)
    coords = np.stack((xs[ix_v], ys[iy_v]), axis=-1)                          # [V, 2]
    vertices = smv.vector(coords).dual().field()                              # Point-[V]
    edge_steps = topology.d[0] * vertices                                     # Point-[E]
    sides = topology.boundary[2, 1] * edge_steps                              # [3] Point-[F]
    areas = (sides[0] & sides[1]).antinorm() / 2                              # SpaceScalar+[F]

    # Barycentric dual cell areas on vertices, dual edge ratios on edges, and inverse areas on faces.
    face_centres = topology.incidence[2, 0].mean(axis=0) * vertices           # Point-[F]
    edge_midpoints = topology.incidence[1, 0].mean(axis=0) * vertices         # Point-[E]
    dual_legs = (face_centres[None] - topology.incidence[2, 1] * edge_midpoints).antinorm()   # [3] SpaceScalar+[F]
    vertex_weights = (topology.incidence[2, 0].adjugate() * (areas / 3)).sum(axis=0)          # SpaceScalar+[V]
    edge_weights = (topology.incidence[2, 1].adjugate() * dual_legs).sum(axis=0) / edge_steps.antinorm()   # SpaceScalar+[E]
    hodge = MultiChain(vertex_weights, edge_weights, 1 / areas)               # SpaceScalar+[N[k]]

    return SpectrometerChamber(
        topology=topology,
        vertices=vertices,
        edge_steps=edge_steps,
        areas=areas,
        hodge=hodge,
        length_x=length_x,
        length_y=length_y,
    )


def lower_chain_map(chain_map: ChainMap) -> ChainMap:
    """Every sparse block of `chain_map` lowered into `jax_ctx` for JIT-compiled time stepping."""
    blocks = {
        key: (
            SparseExtensor(block.cells.materialize(jax_ctx), block.rows, block.columns, block.shape)
            if isinstance(block, SparseExtensor)
            else Sparse(jax_ctx.xp.asarray(block.cells), block.rows, block.columns, block.shape)
        )
        for key, block in chain_map.blocks.items()
    }
    return ChainMap(blocks, n_grades=chain_map.n_grades)


# --- math -----------------------------------------------------------------------------
def generation_spectrum() -> GenerationSpectrum:
    """Exact `(B - L, I_3L, I_3R, Q)` eigenvalues and maximum eigenstate residuals across all sixteen states."""
    generators = stack((baryon_minus_lepton, weak_isospin_left, weak_isospin_right, electric_charge))   # [4] Bivector+
    # Evaluate all four diagonal generators simultaneously across the eight left (even) and eight right (odd) states.
    left_phase = left_states * phase_plane                                    # [8] Even+
    left_eigs = (generators[:, None] * left_states[None, :]).scalar_product(~left_phase[None, :]) / left_phase.scalar_norm_squared()[None, :]   # [4, 8] Scalar+
    left_res = (generators[:, None] * left_states[None, :] - left_eigs * left_phase[None, :]).scalar_norm_squared().abs().square_root().max(axis=0)   # [8] Scalar+

    right_phase = right_states * phase_plane                                  # [8] Odd+
    right_eigs = (generators[:, None] * right_states[None, :]).scalar_product(~right_phase[None, :]) / right_phase.scalar_norm_squared()[None, :]   # [4, 8] Scalar+
    right_res = (generators[:, None] * right_states[None, :] - right_eigs * right_phase[None, :]).scalar_norm_squared().abs().square_root().max(axis=0)   # [8] Scalar+

    all_eigs = concatenate((left_eigs, right_eigs), axis=1)                   # [4, ...] Scalar+
    return GenerationSpectrum(
        names=generation_names,
        chiralities=("L",) * 8 + ("R",) * 8,
        baryon_minus_lepton=all_eigs[0],
        weak_isospin_left=all_eigs[1],
        weak_isospin_right=all_eigs[2],
        electric_charge=all_eigs[3],
        residuals=concatenate((left_res, right_res)),
    )


def algebraic_invariants() -> AlgebraicInvariants:
    """Commutator and annihilation norms certifying electroweak, colour, and Higgs relations in 14D."""
    spacetime_basis = stack((mv.x, mv.y, mv.z, mv.t))                         # [4] Vector+
    leptons_left, leptons_right = left_states[:2], right_states[:2]           # [2] Even+, [2] Odd+
    charged_left, charged_right = left_states[1:], right_states[1:]           # [7] Even+, [7] Odd+
    gluon_leptons = stack((
        (gluons[:, None] * leptons_left[None, :]).scalar_norm_squared().abs().square_root().max(),
        (gluons[:, None] * leptons_right[None, :]).scalar_norm_squared().abs().square_root().max(),
    )).max()                                                                  # [] Scalar+
    charged_higgs_match = stack((
        (charged_higgs * charged_left - higgs_direction * charged_left).scalar_norm_squared().abs().square_root().max(),
        (charged_higgs * charged_right - higgs_direction * charged_right).scalar_norm_squared().abs().square_root().max(),
    )).max()                                                                  # [] Scalar+
    charged_higgs_nu = stack((
        (charged_higgs * nu_left).scalar_norm_squared().abs().square_root(),
        (charged_higgs * nu_right).scalar_norm_squared().abs().square_root(),
    )).max()                                                                  # [] Scalar+
    charge_sum = weak_isospin_left + weak_isospin_right + 0.5 * baryon_minus_lepton   # [] Bivector+
    return AlgebraicInvariants(
        projector_idempotent=(ideal_projector.squared() - ideal_projector).scalar_norm_squared().abs().square_root(),
        electric_charge_decomposition=(electric_charge - charge_sum).scalar_norm_squared().abs().square_root(),
        comm_charge_higgs=electric_charge.commutator(higgs_direction).scalar_norm_squared().abs().square_root(),
        comm_charge_spacetime=electric_charge.commutator(spacetime_basis).scalar_norm_squared().abs().square_root().max(),
        comm_charge_gluons=electric_charge.commutator(gluons).scalar_norm_squared().abs().square_root().max(),
        comm_higgs_gluons=higgs_direction.commutator(gluons).scalar_norm_squared().abs().square_root().max(),
        comm_weak_gluons=weak_ladder.commutator(gluons).scalar_norm_squared().abs().square_root().max(),
        weak_on_right=(weak_ladder * right_states).scalar_norm_squared().abs().square_root().max(),
        gluon_on_leptons=gluon_leptons,
        higgs_maps_left_to_right=(higgs_direction * left_states - right_states).scalar_norm_squared().abs().square_root().max(),
        charged_higgs_self_adjoint=(charged_higgs.reverse() - charged_higgs).scalar_norm_squared().abs().square_root(),
        charged_higgs_on_neutrinos=charged_higgs_nu,
        charged_higgs_on_charged=charged_higgs_match,
        comm_charged_higgs_charge=charged_higgs.commutator(electric_charge).scalar_norm_squared().abs().square_root(),
        comm_charged_higgs_gluons=charged_higgs.commutator(gluons).scalar_norm_squared().abs().square_root().max(),
    )


def charge_conjugation_and_leptoquarks() -> ConjugationInvariants:
    """Residuals for the thirty-two matter and antimatter states under `charge_conjugation`, the five-plane vacuum, and quark-lepton transitions."""
    five_planes = stack((mv.de, -mv.sa, mv.ru, mv.gv, mv.bw))                 # [5] Bivector+
    vac_five_planes = (five_planes * fock_vacuum + fock_vacuum * phase_plane).scalar_norm_squared().abs().square_root().max()   # [] Scalar+
    matter_res = stack((
        (matter_grading * left_states - left_states * phase_plane).scalar_norm_squared().abs().square_root().max(),
        (matter_grading * right_states - right_states * phase_plane).scalar_norm_squared().abs().square_root().max(),
    )).max()                                                                  # [] Scalar+
    antimatter_res = stack((
        (matter_grading * antimatter_left + antimatter_left * phase_plane).scalar_norm_squared().abs().square_root().max(),
        (matter_grading * antimatter_right + antimatter_right * phase_plane).scalar_norm_squared().abs().square_root().max(),
    )).max()                                                                  # [] Scalar+
    orthogonality = stack((
        left_states[:, None].scalar_product(~antimatter_left[None, :]).abs().max(),
        left_states[:, None].scalar_product(~(antimatter_left * phase_plane)[None, :]).abs().max(),
        right_states[:, None].scalar_product(~antimatter_right[None, :]).abs().max(),
        right_states[:, None].scalar_product(~(antimatter_right * phase_plane)[None, :]).abs().max(),
    )).max()                                                                  # [] Scalar+

    # Right-multiplication by `charge_conjugation` commutes with left Spin(10) actions and anticommutes with `phase_plane`,
    # reversing all five diagonal gauge eigenvalues across all sixteen matter-antimatter pairs.
    diagonal_generators = stack((
        weak_isospin_left, weak_isospin_right, baryon_minus_lepton, hypercharge, electric_charge,
    ))                                                                        # [5] Bivector+
    reversal_checks = []
    for matter, anti in ((left_states, antimatter_right), (right_states, antimatter_left)):
        matter_phase, anti_phase = matter * phase_plane, anti * phase_plane
        matter_eigs = (diagonal_generators[:, None] * matter[None, :]).scalar_product(~matter_phase[None, :]) / matter_phase.scalar_norm_squared()[None, :]   # [5, 8] Scalar+
        anti_eigs = (diagonal_generators[:, None] * anti[None, :]).scalar_product(~anti_phase[None, :]) / anti_phase.scalar_norm_squared()[None, :]           # [5, 8] Scalar+
        reversal_checks.append((matter_eigs + anti_eigs).abs().max())
        reversal_checks.append((diagonal_generators[:, None] * anti[None, :] - anti_eigs * anti_phase[None, :]).scalar_norm_squared().abs().square_root().max())

    return ConjugationInvariants(
        fock_vacuum_match=(fock_vacuum - nu_right * charge_conjugation).scalar_norm_squared().abs().square_root(),
        fock_vacuum_five_planes=vac_five_planes,
        fock_vacuum_su5_omega=(su5_symplectic * fock_vacuum + 5 * fock_vacuum * phase_plane).scalar_norm_squared().abs().square_root(),
        phase_anticomm_charge_conj=(phase_plane * charge_conjugation + charge_conjugation * phase_plane).scalar_norm_squared().abs().square_root(),
        matter_grading_f=matter_res,
        matter_grading_f_star=antimatter_res,
        f_orth_f_star=orthogonality,
        eigenvalue_reversal=stack(reversal_checks).max(),
        pati_salam_lq_action=(pati_salam_leptoquark * u_red_left + nu_left).scalar_norm_squared().abs().square_root(),
        pati_salam_lq_comm_matter=pati_salam_leptoquark.commutator(matter_grading).scalar_norm_squared().abs().square_root(),
        pati_salam_lq_comm_sade=pati_salam_leptoquark.commutator(mv.sade).scalar_norm_squared().abs().square_root(),
        pati_salam_lq_comm_su5=pati_salam_leptoquark.commutator(su5_symplectic).scalar_norm_squared().abs().square_root(),
        su5_lq_action=(su5_leptoquark * u_red_left + u_blue_right * charge_conjugation).scalar_norm_squared().abs().square_root(),
        su5_lq_explicit_blade=(su5_leptoquark * u_red_left - 4 * mv.db * ideal_projector).scalar_norm_squared().abs().square_root(),
        su5_lq_comm_su5=su5_leptoquark.commutator(su5_symplectic).scalar_norm_squared().abs().square_root(),
        su5_lq_comm_chirality=su5_leptoquark.commutator(internal_chirality).scalar_norm_squared().abs().square_root(),
        su5_lq_comm_matter=su5_leptoquark.commutator(matter_grading).scalar_norm_squared().abs().square_root(),
    )


def baez_huerta_intersection() -> IntersectionResult:
    """Intersection of the twenty-four planes fixing `su5_symplectic` and the twenty-one planes fixing `sade`, yielding the twelve force planes."""
    su5_stabilizer = InternalBivector.commutator(su5_symplectic)              # [] Bivector+ <- Bivector+
    u5_obstruction = su5_stabilizer.adjugate()(su5_stabilizer(InternalBivector).dual())   # [] Antibivector- <- Bivector+
    # Adding the projection along `su5_symplectic.dual()` takes that one plane itself out of the first set.
    su5_dual = su5_symplectic.dual()                                          # [] Antibivector-
    su5_obstruction = u5_obstruction + su5_dual * (InternalBivector & su5_dual)           # [] Antibivector- <- Bivector+

    pati_salam_stabilizer = InternalBivector.commutator(mv.sade)              # [] Even+ <- Bivector+
    pati_salam_obstruction = pati_salam_stabilizer.adjugate()(pati_salam_stabilizer(InternalBivector).dual())   # [] Antibivector- <- Bivector+
    standard_model_obstruction = su5_obstruction + pati_salam_obstruction     # [] Antibivector- <- Bivector+

    u5_vals, _ = (InternalBivector & u5_obstruction(InternalBivector)).eigh()             # [...] Scalar+, [...] Bivector+
    su5_vals, _ = (InternalBivector & su5_obstruction(InternalBivector)).eigh()           # [...] Scalar+, [...] Bivector+
    ps_vals, _ = (InternalBivector & pati_salam_obstruction(InternalBivector)).eigh()     # [...] Scalar+, [...] Bivector+
    sm_vals, sm_vecs = (InternalBivector & standard_model_obstruction(InternalBivector)).eigh()   # [...] Scalar+, [...] Bivector+

    dim_u5 = int((u5_vals.abs() < 1e-10).sum())
    dim_su5 = int((su5_vals.abs() < 1e-10).sum())
    dim_ps = int((ps_vals.abs() < 1e-10).sum())
    sm_basis = sm_vecs[sm_vals.abs() < 1e-10]                                 # [...] Bivector+
    dim_sm = int(sm_basis.shape[0])

    # Mutual orthogonal projection confirms the 12D intersection equals span(Y) + su(2)_L + su(3)_C identically.
    sm_unit = standard_model_generators / standard_model_generators.scalar_norm_squared().square_root()   # [...] Bivector+
    proj_onto_sm = (sm_basis[:, None].scalar_product(~sm_unit[None, :]) * sm_unit[None, :]).sum(axis=1)   # [...] Bivector+
    proj_onto_ker = (sm_unit[:, None].scalar_product(~sm_basis[None, :]) * sm_basis[None, :]).sum(axis=1) # [...] Bivector+
    span_residual = stack((
        (sm_basis - proj_onto_sm).scalar_norm_squared().abs().square_root().max(),
        (sm_unit - proj_onto_ker).scalar_norm_squared().abs().square_root().max(),
    )).max()                                                                  # [] Scalar+
    return IntersectionResult(dim_u5, dim_su5, dim_ps, dim_sm, span_residual)


def electroweak_mixing_weights() -> ElectroweakMixing:
    """Tree-level electroweak mixing weights (`1/8`, `5/24`, `1/3`, and `sin^2(theta_W) == 3/8`) under the
    symmetric internal vacuum duality map `internal_vacuum = InternalBivector.dual()`."""
    _, internal_basis = (InternalBivector & internal_vacuum.materialize(ctx)(InternalBivector)).eigh()   # [...] Scalar+, [...] Bivector+
    adjugate_residual = (internal_vacuum - internal_vacuum.adjugate())(internal_basis).scalar_norm_squared().abs().square_root().max()   # [] Scalar+
    weak_weight = weak_isospin_left & internal_vacuum(weak_isospin_left)      # [] Scalar+
    hypercharge_half = hypercharge / 2                                        # [] Bivector+
    hypercharge_weight = hypercharge_half & internal_vacuum(hypercharge_half) # [] Scalar+
    charge_weight = electric_charge & internal_vacuum(electric_charge)        # [] Scalar+
    cross_weight = weak_isospin_left & internal_vacuum(hypercharge_half)      # [] Scalar+
    return ElectroweakMixing(
        adjugate_residual=adjugate_residual,
        weak_weight=weak_weight,
        hypercharge_weight=hypercharge_weight,
        charge_weight=charge_weight,
        cross_weight=cross_weight,
        sin2_theta_w=weak_weight / charge_weight,
    )


def spacetime_chirality_lock() -> ChiralityLock:
    """Spacetime-to-internal handedness residuals across all thirty-two states and mixed grade-three photon potential check."""
    weyl_14 = 0.5 * (1 + full_chirality)                                      # [] Even+
    all_left = concatenate((left_states, antimatter_left))                    # [...] Even+
    all_right = concatenate((right_states, antimatter_right))                 # [...] Odd+
    left_fermions = weyl_14 * all_left                                        # [...] Even+
    right_fermions = weyl_14 * all_right                                      # [...] Odd+
    lock_residual = stack((
        (full_chirality * left_fermions - left_fermions).scalar_norm_squared().abs().square_root().max(),
        (spacetime_chirality * left_fermions - left_fermions * phase_plane).scalar_norm_squared().abs().square_root().max(),
        (internal_chirality * left_fermions + left_fermions * phase_plane).scalar_norm_squared().abs().square_root().max(),
        (full_chirality * right_fermions - right_fermions).scalar_norm_squared().abs().square_root().max(),
        (spacetime_chirality * right_fermions + right_fermions * phase_plane).scalar_norm_squared().abs().square_root().max(),
        (internal_chirality * right_fermions - right_fermions * phase_plane).scalar_norm_squared().abs().square_root().max(),
    )).max()                                                                  # [] Scalar+
    spacetime_basis = stack((mv.x, mv.y, mv.z, mv.t))                         # [4] Vector+
    mixed_photon = (spacetime_basis * electric_charge - (spacetime_basis ^ electric_charge)).scalar_norm_squared().abs().square_root().max()   # [] Scalar+
    return ChiralityLock(
        full_chirality_square=(full_chirality.squared() - 1).scalar_norm_squared().abs().square_root(),
        weyl_projector_idempotent=(weyl_14.squared() - weyl_14).scalar_norm_squared().abs().square_root(),
        chirality_lock_32=lock_residual,
        mixed_photon_trivector=mixed_photon,
    )


def z6_kernel_check() -> Z6Kernel:
    """Closure of the three-force kernel rotor product inside the ten internal directions alongside cyclic orders `(6, 2, 3)`."""
    # Factor each commuting-plane exponential into simple 2-blades so `.exp()` stays on the closed-form 14D fast path.
    rotor_hypercharge = (
        (-0.5 * np.pi * mv.sa).exp()
        * (0.5 * np.pi * mv.de).exp()
        * (-(np.pi / 3) * mv.ru).exp()
        * (-(np.pi / 3) * mv.gv).exp()
        * (-(np.pi / 3) * mv.bw).exp()
    )                                                                         # [] Even+
    rotor_weak = (-0.5 * np.pi * mv.sa).exp() * (-0.5 * np.pi * mv.de).exp()  # [] Even+
    rotor_colour = ((np.pi / 3) * mv.ru).exp() * ((np.pi / 3) * mv.gv).exp() * (-(2 * np.pi / 3) * mv.bw).exp()   # [] Even+
    rotor_hypercharge_sq = rotor_hypercharge.squared()                        # [] Even+
    return Z6Kernel(
        product_minus_one=(rotor_hypercharge * rotor_weak * rotor_colour - 1).scalar_norm_squared().abs().square_root(),
        hypercharge_distance=(rotor_hypercharge - 1).scalar_norm_squared().abs().square_root(),
        weak_distance=(rotor_weak - 1).scalar_norm_squared().abs().square_root(),
        colour_distance=(rotor_colour - 1).scalar_norm_squared().abs().square_root(),
        hypercharge_order_6=(rotor_hypercharge_sq * rotor_hypercharge_sq * rotor_hypercharge_sq - 1).scalar_norm_squared().abs().square_root(),
        weak_order_2=(rotor_weak.squared() - 1).scalar_norm_squared().abs().square_root(),
        colour_order_3=(rotor_colour * rotor_colour * rotor_colour - 1).scalar_norm_squared().abs().square_root(),
    )


def magnetic_edge_rotors(
    chamber: SpectrometerChamber,
    magnetic_strength: float,
    gauge_origin_x: float,
) -> Extensor:
    """Edge parallel-transport rotors `exp(edge_flux * electric_charge)` for a uniform Landau-gauge magnetic field."""
    edge_midpoints = chamber.topology.incidence[1, 0].mean(axis=0) * chamber.vertices   # Point-[E]
    # Evaluating `A_y(x) dy` along each oriented edge assigns uniform magnetic flux `-magnetic_strength * area` per face.
    edge_flux = -magnetic_strength * ((smv.x & edge_midpoints) - gauge_origin_x) * (smv.y & chamber.edge_steps)   # SpaceScalar+[E]
    phase = ctx.include_from_algebra(edge_flux.batch())                       # [E] Scalar+
    return (
        (0.5 * phase * mv.de).exp()
        * (-(1 / 6) * phase * mv.ru).exp()
        * (-(1 / 6) * phase * mv.gv).exp()
        * (-(1 / 6) * phase * mv.bw).exp()
    )                                                                         # [E] Even+


def barrier_profile(
    chamber: SpectrometerChamber,
    center_x: float,
    width_x: float,
) -> Scalar:
    """Unit-integral Gaussian strip profile along `x` supporting localized weak or gluon barriers."""
    x_coord = smv.x & chamber.vertices                                        # SpaceScalar+[V]
    profile = (-0.5 * ((x_coord - center_x) / width_x).squared()).exp() / (np.sqrt(2 * np.pi) * width_x)   # SpaceScalar+[V]
    return ctx.include_from_algebra(profile.batch())                          # [V] Scalar+


def gauged_fermion_operators(
    chamber: SpectrometerChamber,
    edge_rotors: Extensor,
    mass: float,
) -> FermionOperators:
    """Skew-adjoint 14D gauge-covariant fermion derivative `ChainMap` operators and Higgs mass coupling on the chamber."""
    topology = chamber.topology
    n_edges = topology.n_elements[1]
    hodge_14 = chamber.hodge.map(ctx.include_from_algebra)                    # Scalar+[N[k]]
    hodge_map = ChainMap.diagonal(hodge_14)                                   # Scalar+[N[k] <- N[k]]
    hodge_inverse = ChainMap.diagonal(1 / hodge_14)                           # Scalar+[N[k] <- N[k]]

    # Arity-0 rotor blocks keep 16 blades per edge (rather than dense 14D endomorphisms); reversing cell transport on transposed incidences gives the adjoint coboundary.
    identity_rotor = (0 * edge_rotors[:1]) + 1                                # [1] Even+
    transport_pool = concatenate([edge_rotors.reverse(), identity_rotor])     # [E + 1] Even+
    d_blocks = [
        SparseExtensor(
            transport_pool[np.where(edge_idx >= 0, edge_idx, n_edges)] * dk.cells,
            dk.rows, dk.columns, dk.shape,
        )
        for dk, edge_idx in zip(topology.d, topology.coboundary_edges)
    ]
    d_star_blocks = [
        SparseExtensor(block.cells.reverse(), block.columns, block.rows, block.shape[::-1])
        for block in d_blocks
    ]
    d_a = ChainMap.from_shift(d_blocks, shift=1)                              # Even+[N[k + 1] <- N[k]]
    d_a_star = hodge_inverse * ChainMap.from_shift(d_star_blocks, shift=-1) * hodge_map   # Even+[N[k - 1] <- N[k]]
    skew_d = d_a - d_a_star                                                   # Even+[N[k] <- N[j]]
    if mass == 0.0:
        dirac = skew_d                                                        # Even+[N[k] <- N[j]]
        dirac_star = -skew_d                                                  # Even+[N[k] <- N[j]]
    else:
        # Self-adjoint Higgs mass term couples L <-> R on charged fermions while annihilating neutrinos.
        higgs_mass = mass * charged_higgs                                     # [] Odd+
        dirac = skew_d + higgs_mass                                           # Multivector+[N[k] <- N[j]]
        dirac_star = -skew_d + higgs_mass                                     # Multivector+[N[k] <- N[j]]
    return FermionOperators(
        d_a=d_a,
        d_a_star=d_a_star,
        skew_d=skew_d,
        dirac=dirac,
        dirac_star=dirac_star,
        hodge=hodge_map,
        hodge_inverse=hodge_inverse,
        hodge_weights=hodge_14,
    )


def symplectic_invariant(
    ops: FermionOperators,
    step: float,
    a_state: MultiChain,
    b_state: MultiChain,
) -> Scalar:
    """Discrete symplectic invariant conserved by free magnetic leapfrog stepping."""
    dirac_a = ops.dirac(a_state)                                              # Multivector+[N[k]]
    density = (
        a_state.scalar_norm_squared()
        + b_state.scalar_norm_squared()
        - (0.25 * step ** 2) * dirac_a.scalar_norm_squared()
    )                                                                         # Scalar+[N[k]]
    return (ops.hodge_weights * density).sites.sum()                          # [] Scalar+


def fermion_packet(
    chamber: SpectrometerChamber,
    ops: FermionOperators,
    species: Extensor,
    sector_template: Extensor,
    launch_x: float,
    launch_y: float,
    momentum_x: float,
    width: float,
    magnetic_strength: float,
    gauge_origin_x: float,
) -> tuple[MultiChain, MultiChain]:
    """Unit-norm horizontally launched 14D fermion packet `(a_state, b_state)` matched to the discrete Rayleigh frequency."""
    x_coord = smv.x & chamber.vertices                                        # SpaceScalar+[V]
    y_coord = smv.y & chamber.vertices                                        # SpaceScalar+[V]
    envelope = ctx.include_from_algebra(
        (-0.5 * (((x_coord - launch_x).squared() + (y_coord - launch_y).squared()) / width**2)).exp()
    )                                                                         # Scalar+[V]
    plane_phase = ctx.include_from_algebra((momentum_x * (x_coord - launch_x)).batch())   # [V] Scalar+
    carrier = (plane_phase * phase_plane).exp().field()                       # Even+[V]

    # Universal electromagnetic parallel transport along y cancels A_y(launch_x) so initial kinetic p_y vanishes for all species.
    launch_gauge_y = -magnetic_strength * (launch_x - gauge_origin_x)
    launch_phase = ctx.include_from_algebra((launch_gauge_y * (y_coord - launch_y)).batch())   # [V] Scalar+
    launch_transport = (
        (0.5 * launch_phase * mv.de).exp()
        * (-(1 / 6) * launch_phase * mv.ru).exp()
        * (-(1 / 6) * launch_phase * mv.gv).exp()
        * (-(1 / 6) * launch_phase * mv.bw).exp()
    ).field()                                                                 # Even+[V]

    a_vertex = envelope * (launch_transport * (species * carrier)) + (envelope * 0) * sector_template   # Multivector+[V]
    a_vertex_chain = MultiChain.from_grades({0: a_vertex}, n_grades=chamber.n_grades)     # Multivector+[N[k]]
    dirac_a0 = ops.dirac(a_vertex_chain)                                      # Multivector+[N[k]]
    rayleigh_frequency = (
        (ops.hodge_weights * dirac_a0.scalar_norm_squared()).sites.sum()
        / (ops.hodge_weights * a_vertex_chain.scalar_norm_squared()).sites.sum()
    ).square_root()                                                           # [] Scalar+
    b_init = (dirac_a0 * phase_plane) / rayleigh_frequency                    # Multivector+[N[k]]

    zero_edges = b_init[1] * 0                                                # Multivector+[E]
    zero_faces = ops.dirac(b_init)[2] * 0                                     # Multivector+[F]
    a_chain = MultiChain(a_vertex, zero_edges, zero_faces)                    # Multivector+[N[k]]
    b_chain = MultiChain(b_init[0], b_init[1], zero_faces)                    # Multivector+[N[k]]
    # Widen both halves to their closed type under `dirac` so leapfrog carries stay invariant across L <-> R coupling.
    probe = ops.dirac(a_chain)                                                # Multivector+[N[k]]
    a_full = a_chain + probe * 0                                              # Multivector+[N[k]]
    b_full = b_chain + probe * 0                                              # Multivector+[N[k]]
    norm = (ops.hodge_weights * (a_full.scalar_norm_squared() + b_full.scalar_norm_squared())).sites.sum().square_root()   # [] Scalar+
    return a_full / norm, b_full / norm                                       # Multivector+[N[k]], Multivector+[N[k]]


def evolve_magnetic_chamber(
    chamber: SpectrometerChamber,
    jax_ops: tuple[ChainMap, ChainMap],
    initial_a: MultiChain,
    initial_b: MultiChain,
    step: float,
    n_frames: int,
    n_substeps: int,
) -> Iterator[tuple[MultiChain, MultiChain]]:
    """Yields `n_frames` symplectic leapfrog states `(a_state, b_state)` of a 14D fermion packet in the magnetic chamber."""
    dirac_jax, dirac_star_jax = jax_ops

    @jax.jit
    def advance_frame(a_tuple: tuple, b_tuple: tuple) -> tuple[tuple, tuple]:
        def substep(_, carry):
            am, bm = MultiChain(*carry[0]), MultiChain(*carry[1])
            b_half = bm + (0.5 * step) * dirac_jax(am)                        # Multivector+[N[k]]
            a_next = am - step * dirac_star_jax(b_half)                       # Multivector+[N[k]]
            b_next = b_half + (0.5 * step) * dirac_jax(a_next)                # Multivector+[N[k]]
            return (
                tuple(a_next[grade] for grade in range(chamber.n_grades)),
                tuple(b_next[grade] for grade in range(chamber.n_grades)),
            )

        return jax.lax.fori_loop(0, n_substeps, substep, (a_tuple, b_tuple))

    a_cur = initial_a.materialize(jax_ctx)                                    # Multivector+[N[k]]
    b_cur = initial_b.materialize(jax_ctx)                                    # Multivector+[N[k]]
    a_tuple = tuple(a_cur[grade] for grade in range(chamber.n_grades))
    b_tuple = tuple(b_cur[grade] for grade in range(chamber.n_grades))
    yield initial_a, initial_b
    for _ in range(n_frames - 1):
        a_tuple, b_tuple = advance_frame(a_tuple, b_tuple)
        yield (
            MultiChain(*(piece.materialize(ctx) for piece in a_tuple)),
            MultiChain(*(piece.materialize(ctx) for piece in b_tuple)),
        )


def evolve_with_temporal_barrier(
    chamber: SpectrometerChamber,
    jax_ops: tuple[ChainMap, ChainMap],
    temporal_half_vertex_rotors: Extensor,
    initial_a: MultiChain,
    initial_b: MultiChain,
    step: float,
    n_frames: int,
    n_substeps: int,
) -> Iterator[tuple[MultiChain, MultiChain]]:
    """Yields `n_frames` symplectic leapfrog states `(a_state, b_state)` coupled to midpoint temporal gauge rotors."""
    transport = chamber.topology.anchor(MultiChain(temporal_half_vertex_rotors.field()))   # Even+[N[k]]

    # Widen the loop carry to its closed type under left-multiplication by the barrier rotor.
    probe = transport * initial_a                                             # Multivector+[N[k]]
    a_widened = initial_a + probe * 0                                         # Multivector+[N[k]]
    b_widened = initial_b + probe * 0                                         # Multivector+[N[k]]

    dirac_jax, dirac_star_jax = jax_ops
    transport_jax = transport.materialize(jax_ctx)                            # Even+[N[k]]

    @jax.jit
    def advance_frame(a_tuple: tuple, b_tuple: tuple) -> tuple[tuple, tuple]:
        def substep(_, carry):
            am, bm = MultiChain(*carry[0]), MultiChain(*carry[1])
            b_mid = bm + (0.5 * step) * dirac_jax(am)                         # Multivector+[N[k]]
            a_half = transport_jax * am                                       # Multivector+[N[k]]
            b_half = transport_jax * b_mid                                    # Multivector+[N[k]]
            a_next = transport_jax * (a_half - step * dirac_star_jax(b_half)) # Multivector+[N[k]]
            b_next = transport_jax * b_half + (0.5 * step) * dirac_jax(a_next)   # Multivector+[N[k]]
            return (
                tuple(a_next[grade] for grade in range(chamber.n_grades)),
                tuple(b_next[grade] for grade in range(chamber.n_grades)),
            )

        return jax.lax.fori_loop(0, n_substeps, substep, (a_tuple, b_tuple))

    a_cur = a_widened.materialize(jax_ctx)                                    # Multivector+[N[k]]
    b_cur = b_widened.materialize(jax_ctx)                                    # Multivector+[N[k]]
    a_tuple = tuple(a_cur[grade] for grade in range(chamber.n_grades))
    b_tuple = tuple(b_cur[grade] for grade in range(chamber.n_grades))
    yield a_widened, b_widened
    for _ in range(n_frames - 1):
        a_tuple, b_tuple = advance_frame(a_tuple, b_tuple)
        yield (
            MultiChain(*(piece.materialize(ctx) for piece in a_tuple)),
            MultiChain(*(piece.materialize(ctx) for piece in b_tuple)),
        )


def total_density_vertices(chamber: SpectrometerChamber, a_state: MultiChain, b_state: MultiChain) -> SpaceScalar:
    """Vertex-projected total probability density summed over both leapfrog halves and all simplex grades."""
    density = (a_state.scalar_norm_squared() + b_state.scalar_norm_squared()).map(space_ctx.include_from_algebra)   # SpaceScalar+[N[k]]
    return chamber.topology.vertex_average.adjugate()(chamber.hodge * density)[0] / chamber.hodge[0]   # SpaceScalar+[V]


def species_density_vertices(
    chamber: SpectrometerChamber,
    a_state: MultiChain,
    b_state: MultiChain,
    species: Extensor,
) -> SpaceScalar:
    """The density at the vertices of the part of the packet that is one fermion, with that fermion turned in `phase_plane` counted in."""
    rev_species = ~species                                                    # [] Multivector+
    rev_phase = ~(species * phase_plane)                                      # [] Multivector+
    density = (
        a_state.map(lambda field: field.scalar_product(rev_species)).squared()
        + a_state.map(lambda field: field.scalar_product(rev_phase)).squared()
        + b_state.map(lambda field: field.scalar_product(rev_species)).squared()
        + b_state.map(lambda field: field.scalar_product(rev_phase)).squared()
    ).map(space_ctx.include_from_algebra)                                     # SpaceScalar+[N[k]]
    return chamber.topology.vertex_average.adjugate()(chamber.hodge * density)[0] / chamber.hodge[0]   # SpaceScalar+[V]


def species_occupancy(
    chamber: SpectrometerChamber,
    a_state: MultiChain,
    b_state: MultiChain,
    species: Extensor,
) -> SpaceScalar:
    """Normalized total probability share carried by `species` across all simplex grades."""
    rho_species = species_density_vertices(chamber, a_state, b_state, species)   # SpaceScalar+[V]
    rho_total = total_density_vertices(chamber, a_state, b_state)             # SpaceScalar+[V]
    vertex_weights = chamber.hodge[0]                                         # SpaceScalar+[V]
    return (vertex_weights * rho_species).sites.sum() / (vertex_weights * rho_total).sites.sum()   # [] SpaceScalar+


def centroid_point(chamber: SpectrometerChamber, a_state: MultiChain, b_state: MultiChain) -> Point:
    """Probability-weighted spatial centroid of a fermion packet in the planar chamber."""
    weights = chamber.hodge[0] * total_density_vertices(chamber, a_state, b_state)   # SpaceScalar+[V]
    return (weights * chamber.vertices).sites.sum() / weights.sites.sum()     # [] Point-


def arc_curvature(launch_point: Point, endpoint: Point) -> SpaceScalar:
    """Signed circular curvature `2 * dy / (dx^2 + dy^2)` of an arc launched horizontally along `x`."""
    displacement = endpoint - launch_point                                    # [] Point-
    return 2 * (smv.y & displacement) / displacement.antinorm().squared()     # [] SpaceScalar+
