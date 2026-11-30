"""Three fermion generations, exponential mass hierarchies, quark flavour mixing, and relativistic
fermion propagation are modelled in real geometric algebra on a compact internal two-torus
threaded by quantized magnetic flux.

Inside the four-dimensional internal space `s+ a+ d+ e+`, the directions `s` and `a` span the
compact two-torus while the commuting bivector `de` squares to minus one and supplies the
internal magnetic phase plane. On a periodic cubical torus `Cubical.torus(shape)`, a fermion
cochain is modelled as a `MultiChain` carrying `Phase+` values across vertices, edges, and faces.
Edge rotors in `de` thread `n_flux` quanta of magnetic flux evenly through every face, and
subtracting the metric adjugate from the gauged coboundary forms the skew-adjoint Kähler–Dirac
operator. On the even-grade subspace of vertices and faces, `-dirac * dirac` has `abs(n_flux)`
chiral near-zero modes below a finite energy gap, with handedness measured by composing the
two-dimensional Hodge star with `de` and flipping sign with the flux.

On a tilted two-torus with modulus `tau_r + tau_i * de` and Wilson-line shifts `(zeta1, zeta2)`,
the chiral zero modes form localized Gaussian bands around the torus in the `de` phase algebra.
Triple overlaps of left-handed, right-handed, and Higgs zero modes whose flux quanta sum to zero
reduce to a single Jacobi theta sum, generating four to five orders of magnitude of mass
hierarchy from order-unity torus geometry. Offsetting the up-quark and down-quark Wilson lines
and real Higgs directions on the same tilted torus yields the `de`-unitary CKM mixing matrix and
its geometric Jarlskog CP measure. Joining spacetime `x+ t-` with `s+ a+ d+ e+` evolves three
mass-eigenstate fermion packets and a flavour-mixed quark packet under the relativistic Dirac
equation on a periodic ring.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.three_generations import numerical
from examples.util.integrators import evolve_leapfrog
from numga import Algebra, NumpyContext, stack, where
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical, Simplicial

# Internal four-dimensional algebra: compact two-torus directions (s+, a+) and commuting phase plane de.
torus_ga = Algebra("s+a+d+e+")
torus_ctx = NumpyContext(torus_ga)
mv = torus_ctx.multivector

Scalar = torus_ga.gatype.scalar()                                             # Scalar+
Phase = (mv.scalar() + mv.de).gatype                                          # Even+
phase_metric = Phase.dual()                                                   # [] Even- <- Even+
phase_metric_inv = phase_metric.inverse()                                     # [] Even+ <- Even-

# Six-dimensional spacetime-plus-internal algebra for 1+1D relativistic three-generation fermion evolution.
fermion_ga = Algebra("x+t-") * Algebra("s+a+d+e+")
fermion_ctx = NumpyContext(fermion_ga, execution="sparse")
fmv = fermion_ctx.multivector

FermionScalar = fermion_ga.gatype.scalar()                                    # Scalar+
Fermion = (
    fmv.scalar() + fmv.xt + fmv.ts + fmv.xs + fmv.de + fmv.xtde + fmv.tsde + fmv.xsde
).gatype                                                                      # Even+
dirac_adjoint = fmv.t * Fermion.reverse() * fmv.t.inverse()                   # [] Fermion+ <- Fermion+
temporal_parity = fmv.t * Fermion * fmv.t.inverse()                           # [] Fermion+ <- Fermion+


# --- plumbing -------------------------------------------------------------------------
def landau_link_angles(cubical: Cubical, n_flux: int) -> Scalar:
    """Edge phase angles in `de` (`Scalar+[E]`) thread `n_flux` quanta of magnetic flux uniformly
    across `cubical`, turning edges along `a` in proportion to the `s` coordinate while closing
    seam edges along `s` absorb the periodic jump."""
    coords = cubical.coordinates.astype(float)                                # [V, 2]
    positions = (mv.s.dual() * coords[:, 0] + mv.a.dual() * coords[:, 1]).field()  # Point-[V]
    edge_steps = cubical.d[0] * positions                                     # Point-[E]
    tail_positions = cubical.incidence[1, 0][0] * positions                   # Point-[E]
    step_s = mv.s & edge_steps                                                # Scalar+[E]
    tail_s = mv.s & tail_positions                                            # Scalar+[E]
    tail_a = mv.a & tail_positions                                            # Scalar+[E]
    flux = 2.0 * np.pi * n_flux / cubical.n_vertices
    seam_angles = where(step_s < 0, -flux * cubical.shape[0] * tail_a, 0 * tail_a)  # Scalar+[E]
    return where(step_s.abs() > 0.5, seam_angles, flux * tail_s)              # Scalar+[E]


def yukawa_selection_table(m_left: int, m_right: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Flux-conservation selection rules supply the allowed triple-overlap mask
    (`[m_left, m_right, m_left + m_right]`), base torus separation offsets
    (`[m_left, m_right, m_left + m_right]`), and theta-sum period for `m_higgs == m_left + m_right`."""
    m_higgs = m_left + m_right
    flux_gcd = int(np.gcd(m_left, m_right))
    period = m_higgs // flux_gcd
    allowed = np.zeros((m_left, m_right, m_higgs), dtype=float)               # [m_left, m_right, m_higgs]
    base_offset = np.zeros((m_left, m_right, m_higgs), dtype=float)           # [m_left, m_right, m_higgs]
    for i in range(m_left):
        for j in range(m_right):
            for k in range(m_higgs):
                if (i + j - k) % flux_gcd != 0:
                    continue
                rhs = k - i - j
                for candidate in range(m_right // flux_gcd):
                    if (rhs - m_left * candidate) % m_right == 0:
                        a0 = candidate
                        b0 = (rhs - m_left * candidate) // m_right
                        allowed[i, j, k] = 1.0
                        base_offset[i, j, k] = (a0 + i / m_left) - (b0 + j / m_right)
                        break
    return allowed, base_offset, period


# --- math -----------------------------------------------------------------------------
def face_holonomy(cubical: Cubical, links: Phase) -> Phase:
    """The ordered product of the four edge phase rotors around each face measures the face
    holonomy across `cubical` (`[...] Phase+[F]`)."""
    face_edges = cubical.boundary_indices[1]                                  # [F, 4]
    face_signs = cubical.orientation[1]                                       # [F, 4]
    face_links = where(face_signs > 0, links[..., face_edges], links[..., face_edges].reverse())  # [..., F, 4] Phase+
    return face_links[..., 0] * face_links[..., 1] * face_links[..., 2] * face_links[..., 3]


def torus_spectrum(cubical: Cubical, n_flux: int, n_modes: int) -> tuple[Scalar, Scalar, MultiChain]:
    """The squared gauged Kähler–Dirac operator on the unit cubical torus `cubical` threaded by
    `n_flux` quanta has lowest `n_modes` distinct eigenvalues (`[n_modes] Scalar+`), chiralities
    (`[n_modes] Scalar+`), and even-grade cochain modes (`[n_modes] MultiChain`)."""
    angles = landau_link_angles(cubical, n_flux).batch()                      # [E] Scalar+
    links = (angles * mv.de).exp()                                            # [E] Phase+
    covariant = ChainMap.coboundary(cubical, links * Phase)
    codifferential = phase_metric_inv(phase_metric(covariant).adjugate())
    spacing = 1.0 / cubical.shape[0]
    dirac = (covariant - codifferential) / spacing
    laplacian = -(dirac * dirac)

    even_template = MultiChain.zeros(torus_ctx, cubical.n_elements, Phase).even
    doubled_values, doubled_modes = numerical.chain_eigsh(laplacian, even_template, 2 * n_modes)
    # Every mode pairs with its quarter turn in `mv.de` at the same eigenvalue; keep one of each pair.
    eigenvalues = doubled_values[::2]                                         # [n_modes] Scalar+
    modes = doubled_modes.map(lambda chain: chain[::2])
    # The discrete 2D Hodge star swaps grade-0 vertices and grade-2 faces; composing with `mv.de` gives chirality.
    hodge_star = ChainMap({
        (2, 0): cubical.anchor[2, 0] * Phase,
        (0, 2): -cubical.anchor[2, 0].adjugate() * Phase,
    }, n_grades=3)
    chiral_op = hodge_star * mv.de
    chiralities = (
        (modes.reverse() * chiral_op(modes)).select[0].sites.sum()
        / modes.scalar_norm_squared().sites.sum()
    )                                                                         # [n_modes] Scalar+
    return eigenvalues, chiralities, modes


def torus_zero_mode(
    n_flux: int,
    mode: int,
    x1: np.ndarray,
    x2: np.ndarray,
    zeta1: float,
    zeta2: float,
    tau_r: float,
    tau_i: float,
    theta_shifts: np.ndarray,
) -> Phase:
    """A normalized chiral zero mode (`[...] Phase+`) indexed by `mode` in `0 .. n_flux - 1` lives
    on a tilted two-torus of modulus `tau_r + tau_i * de` and Wilson-line shift `(zeta1, zeta2)`."""
    norm = (2.0 * n_flux / tau_i) ** 0.25
    u1 = x1 + zeta1
    u2 = x2 + zeta2
    period_shifts = theta_shifts + mode / n_flux                              # [...]
    u2_shifted = u2[..., None] + period_shifts
    # Completing the Gaussian square localizes each mode around x2 = -mode / n_flux - zeta2 (mod 1).
    real_exponent = -np.pi * n_flux * tau_i * u2_shifted ** 2
    phase_angle = (
        np.pi * n_flux * tau_r * u2_shifted ** 2
        + np.pi * n_flux * (u2[..., None] + 2.0 * period_shifts) * u1[..., None]
    )
    wrapped = (phase_angle + np.pi) % (2.0 * np.pi) - np.pi
    terms = np.exp(real_exponent) * (wrapped * mv.de).exp()                   # [...] Phase+
    return norm * terms.sum(axis=-1)


def torus_zero_mode_basis(
    n_flux: int,
    x1: np.ndarray,
    x2: np.ndarray,
    zeta1: float,
    zeta2: float,
    tau_r: float,
    tau_i: float,
    theta_shifts: np.ndarray,
) -> Phase:
    """The complete orthonormal basis gathers all `n_flux` magnetized two-torus chiral zero modes
    (`[n_flux, ...] Phase+`)."""
    return stack([
        torus_zero_mode(n_flux, mode, x1, x2, zeta1, zeta2, tau_r, tau_i, theta_shifts)
        for mode in range(n_flux)
    ])


def quadrature_yukawa_tensor(
    left_fermions: Phase,
    right_fermions: Phase,
    higgs: Phase,
    tau_i: float,
) -> Phase:
    """Two-dimensional torus quadrature evaluates the triple overlap across left-handed,
    right-handed, and conjugate Higgs zero modes (`[m_left, m_right, m_higgs] Phase+`)."""
    m_left, n_x1, n_x2 = left_fermions.shape
    weight = tau_i / (n_x1 * n_x2)
    product = (
        left_fermions[:, None, None, :, :]
        * right_fermions[None, :, None, :, :]
        * higgs.reverse()[None, None, :, :, :]
    )                                                                         # [m_left, m_right, m_higgs, n_x1, n_x2] Phase+
    return product.sum(axis=(-2, -1)) * weight


def analytic_yukawa_tensor(
    m_left: int,
    m_right: int,
    dz1: float,
    dz2: float,
    tau_r: float,
    tau_i: float,
    theta_shifts: np.ndarray,
) -> Phase:
    """A single Jacobi theta sum evaluates the triple overlap of every left-handed fermion,
    right-handed fermion, and Higgs zero mode (`[m_left, m_right, m_left + m_right] Phase+`)
    shifted against each other by `(dz1, dz2)`."""
    m_higgs = m_left + m_right
    allowed, base_offset, period = yukawa_selection_table(m_left, m_right)
    reduced_flux = (m_left * m_right) / m_higgs
    prefactor = (2.0 * reduced_flux / tau_i) ** 0.25
    # Relative torus separation controls exponential Yukawa suppression across generations.
    separation = dz2 + base_offset[..., None] + period * theta_shifts         # [m_left, m_right, m_higgs, ...]
    real_exponent = -np.pi * reduced_flux * tau_i * separation ** 2
    phase_angle = (
        np.pi * reduced_flux * tau_r * separation ** 2
        + np.pi * reduced_flux * dz1 * (2.0 * separation - dz2)
    )
    wrapped = (phase_angle + np.pi) % (2.0 * np.pi) - np.pi
    terms = np.exp(real_exponent) * (wrapped * mv.de).exp()                   # [m_left, m_right, m_higgs, ...] Phase+
    return allowed * prefactor * terms.sum(axis=-1)                           # [m_left, m_right, m_higgs] Phase+


def ckm_and_masses(
    yukawa_u: Phase,
    yukawa_d: Phase,
) -> tuple[Scalar, Scalar, Phase, Scalar]:
    """Singular value decompositions of `yukawa_u` and `yukawa_d` yield ascending up-quark
    (`[3] Scalar+`) and down-quark (`[3] Scalar+`) singular values, the `de`-unitary CKM mixing
    matrix (`[3, 3] Phase+`), and the rephasing-invariant Jarlskog CP measure (`[] Scalar+`)."""
    u_left_u, masses_u, _ = numerical.phase_svd(yukawa_u)                     # [3, 3] Phase+, [3] Scalar+, [3, 3] Phase+
    u_left_d, masses_d, _ = numerical.phase_svd(yukawa_d)                     # [3, 3] Phase+, [3] Scalar+, [3, 3] Phase+
    v_ckm = (u_left_u.reverse()[:, :, None] * u_left_d[:, None, :]).sum(axis=0)  # [3, 3] Phase+
    # Rephasing-invariant CKM quartet whose mv.de component equals the Jarlskog invariant.
    quartet = v_ckm[0, 1] * v_ckm[1, 2] * v_ckm[0, 2].reverse() * v_ckm[1, 1].reverse()  # [] Phase+
    jarlskog = quartet.scalar_product(mv.de.reverse()).abs()                  # [] Scalar+
    return masses_u, masses_d, v_ckm, jarlskog


# --- 1+1D relativistic three-generation Dirac fermion dynamics ------------------------
def positive_energy_fermions(momentum: float, masses: FermionScalar) -> Fermion:
    """Unit-normalized positive-energy right-moving Dirac fermion eigenstates (`[...] Fermion+`)
    at `momentum` and `masses` are projected from the massless right-moving seed."""
    energy = (momentum ** 2 + masses.squared()).square_root()                 # [...] FermionScalar+
    seed = fmv.scalar() + fmv.xt                                              # [] Fermion+
    hamiltonian_seed = momentum * (fmv.xt * seed) + masses * (fmv.t * (fmv.de * seed) * fmv.s)  # [...] Fermion+
    projected = energy * seed + hamiltonian_seed                              # [...] Fermion+
    return projected / dirac_adjoint(projected).scalar_product(projected).square_root()


def generation_packets(
    envelope: np.ndarray,
    carrier_angles: np.ndarray,
    spacing: float,
    momentum: float,
    masses: Scalar,
) -> Fermion:
    """Three normalized positive-energy Gaussian Dirac fermion packets (`[3] Fermion+[V]`) share
    `momentum` and carry the torus-derived generation `masses`."""
    fermion_masses = fermion_ctx.include_from_algebra(masses)                 # [3] FermionScalar+
    eigenstates = positive_energy_fermions(momentum, fermion_masses)          # [3] Fermion+
    profile = (envelope * (carrier_angles * fmv.de).exp()).field()            # Fermion+[V]
    packets = profile * eigenstates                                           # [3] Fermion+[V]
    norms = (dirac_adjoint(packets).scalar_product(packets).sites.sum() * spacing).square_root()  # [3] FermionScalar+
    return packets / norms


def weak_flavour_fermion(
    envelope: np.ndarray,
    carrier_angles: np.ndarray,
    spacing: float,
    momentum: float,
    reference_mass: Scalar,
    v_ckm: Phase,
) -> Fermion:
    """A pure first-generation weak-flavour quark packet is expressed in the mass eigenbasis
    (`[3] Fermion+[V]`) by rotating with the reverse of the first row of `v_ckm`."""
    eigenstate = positive_energy_fermions(momentum, fermion_ctx.include_from_algebra(reference_mass))  # [] Fermion+
    base = (envelope * (carrier_angles * fmv.de).exp()).field() * eigenstate  # Fermion+[V]
    norm = (dirac_adjoint(base).scalar_product(base).sites.sum() * spacing).square_root()  # [] FermionScalar+
    v_row = fermion_ctx.include_from_algebra(v_ckm[0])                        # [3] Fermion+
    return v_row.reverse() * (base / norm)


def evolve_three_generations(
    loop: Simplicial,
    initial_mass: Fermion,
    initial_flavour: Fermion,
    masses: Scalar,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[Fermion, Fermion]]:
    """Yields `n_frames` synchronized pairs `(mass_packets, flavour_mass_packets)` evolving under
    the real relativistic Dirac rate on periodic `loop` via symplectic staggered leapfrog."""
    # Fourth-order central derivative along the ring from the forward edge shift and its adjugate.
    shift = loop.incidence[1, 0][1]                                           # Scalar+[V <- V]
    double_shift = shift * shift                                              # Scalar+[V <- V]
    gradient_x = (8 * (shift - shift.adjugate()) - (double_shift - double_shift.adjugate())) / (12 * spacing)
    mass_column = fermion_ctx.include_from_algebra(masses)                    # [3] FermionScalar+

    def dirac_rate(fermion: Fermion) -> Fermion:
        return -(fmv.xt * (gradient_x * fermion)) + mass_column * (fmv.t * fermion * fmv.s)

    def pair_rates(pair: tuple[Fermion, Fermion]) -> tuple[Fermion, Fermion]:
        return dirac_rate(pair[0]), dirac_rate(pair[1])

    even = (
        0.5 * (initial_mass + temporal_parity(initial_mass)),
        0.5 * (initial_flavour + temporal_parity(initial_flavour)),
    )
    odd = (
        0.5 * (initial_mass - temporal_parity(initial_mass)),
        0.5 * (initial_flavour - temporal_parity(initial_flavour)),
    )
    for (even_mass, even_flavour), (odd_mass, odd_flavour) in evolve_leapfrog(
        even, odd, pair_rates, pair_rates, step_dt, n_substeps, n_frames,
    ):
        yield even_mass + odd_mass, even_flavour + odd_flavour


def flavour_densities(fermion_mass: Fermion, v_ckm: Phase) -> FermionScalar:
    """Rotating `fermion_mass` by the torus-computed CKM matrix `v_ckm` yields the probability
    densities (`[3] FermionScalar+[V]`) in the weak flavour basis."""
    v_fermion = fermion_ctx.include_from_algebra(v_ckm)                       # [3, 3] Fermion+
    weak_fermion = (v_fermion * fermion_mass[None, :]).sum(axis=1)            # [3] Fermion+[V]
    return dirac_adjoint(weak_fermion).scalar_product(weak_fermion)
