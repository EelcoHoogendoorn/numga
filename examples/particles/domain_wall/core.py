"""This module models chiral fermions bound to opposite walls of a simplicial slab in `Algebra("x+t-s+a+d+e+")`.

Extending `1+1D` spacetime `x+ t-` by a one-dimensional simplicial interval along `s+` gives the
evolution `d_t fermion = -xt * D_x fermion - st * D_s fermion - xs * M_op fermion`, where `D_x` and
`D_s` are skew-adjoint simplicial derivatives assembled from `Simplicial` incidence and coboundary
maps, and `M_op = m(s) + (r_x / 2) * Delta_x + (r_s / 2) * Delta_s` combines the bulk mass profile
with the positive-semidefinite simplicial Laplacian `d^* d`. Under the positive-definite Dirac
adjoint `t * fermion.reverse() * t.inverse()`, every term on the right-hand side is skew-adjoint
and conserves total probability.

At zero spatial momentum, stationary wall modes satisfy `D_s fermion = xt * M_op fermion`, binding
right-moving `xt == +1` fermions exponentially to the `s = 0` wall as `(1 - M)^s` and left-moving
`xt == -1` fermions to the far wall `s = L_s - 1` as `(1 - M)^(L_s - 1 - s)`. At the zone edge
`k_x = pi`, the spatial Laplacian term shifts the bulk mass to `-M + 2 * r_x > 0` for
`0 < M < 2 * r_x`, lifting the high-momentum zone-edge mode into the bulk gap so a single chiral
branch remains on each wall. Coupling the commuting internal weak doublet `Even(a+ d+ e+)` to
gauge-covariant `x`-edge weak rotors `(theta * ad).exp()` localized on the `s = 0` wall half
converts `d_L -> u_L` while keeping `d_R` on the far wall exponentially decoupled. Separating
downward and upward mass kinks produces exponential mass ratios matching the observed charged-lepton
hierarchy from order-unity separations. In `4+1D` `Algebra("x+y+z+t-s+a+")`, the chirality operator
`xyzt * fermion * sa` plays the same algebraic role as `xt`, locking `3+1D` helicity to opposite
walls.

In conventional lattice field theory, this boundary-slab construction corresponds to Kaplan-Shamir
domain-wall fermions with a Wilson term lifting the Nielsen-Ninomiya doubler, and separated mass
kinks correspond to Arkani-Hamed-Schmaltz split-fermion Yukawa hierarchies.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from examples.particles.domain_wall import numerical
from numga import Algebra, NumpyContext, stack
from numga.extensor import Extensor
from numga.sparse.numeric import Sparse
from numga.topology import Simplicial

# Six-dimensional real algebra: 1+1D wall spacetime (x+, t-), extra dimension (s+), and weak doublet/phase (a+, d+, e+).
ga = Algebra("x+t-s+a+d+e+")
context = NumpyContext(ga, execution="sparse")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
WeakRotor = (mv.scalar() + mv.ad).gatype                                      # Even+
SliceFermion = (mv.scalar() + mv.xt + mv.stde + mv.xsde).gatype               # Even+
Fermion = (
    (mv.scalar() + mv.xt + mv.st + mv.xs) * (mv.scalar() + mv.de + mv.ad + mv.ae)
).gatype                                                                      # Even+

# Orthonormal real chiral seed pair spanning one irreducible 2+1D fermion slice on the slab.
chiral_plus_seed = (mv.scalar() + mv.xt) / np.sqrt(2)                         # [] SliceFermion+
chiral_minus_seed = (mv.stde - mv.xsde) / np.sqrt(2)                          # [] SliceFermion+

# Unit-normalized down-type chiral wall seeds inside the sixteen-component weak-isospin doublet Fermion+.
down_left_seed = (mv.scalar() + mv.xt) * mv.ad / np.sqrt(2)                   # [] Fermion+
down_right_seed = (mv.scalar() - mv.xt) * mv.ad / np.sqrt(2)                  # [] Fermion+

# Six-dimensional algebra for the 4+1D Weyl domain-wall chirality check (3+1D spacetime + extra s+ + phase partner a+).
ga_5d = Algebra("x+y+z+t-s+a+")
context_5d = NumpyContext(ga_5d, execution="sparse")
mv5 = context_5d.multivector

Scalar5D = ga_5d.gatype.scalar()                                              # Scalar+
Fermion5D = ga_5d.gatype.even()                                               # Even+


@dataclass(frozen=True)
class IntervalDomain:
    """This dataclass holds a one-dimensional Dirichlet simplicial interval of `n_s` interior sites
    along `s`, its combinatorial `Simplicial` topology, skew-adjoint simplicial derivative `diff_s`,
    and positive-semidefinite Dirichlet Laplacian `lap_s`."""
    topology: Simplicial
    n_s: int
    diff_s: Sparse                                                            # Scalar+[V_s <- V_s]
    lap_s: Sparse                                                             # Scalar+[V_s <- V_s]


@dataclass(frozen=True)
class SlabDomain:
    """This dataclass holds a two-dimensional `(x, s)` simplicial slab combining a periodic ring of
    `n_x` sites along `x` with a Dirichlet interval of `n_s` sites along `s` over the unified vertex
    field `[V]` (`V = n_s * n_x`)."""
    topo_x: Simplicial
    topo_s: Simplicial
    n_x: int
    n_s: int
    tails_x: Sparse                                                           # Scalar+[E_x <- V]
    heads_x: Sparse                                                           # Scalar+[E_x <- V]
    diff_s: Sparse                                                            # Scalar+[V <- V]
    lap_s: Sparse                                                             # Scalar+[V <- V]


# --- plumbing -------------------------------------------------------------------------
def interval_domain(n_s: int) -> IntervalDomain:
    """This one-dimensional simplicial interval spans `n_s` interior sites with two clamped exterior
    wall vertices, providing skew-adjoint `diff_s` and positive-semidefinite `lap_s = d_dir^* d_dir`."""
    topology = Simplicial.chains([n_s + 2])
    interior_read = topology.reading(topology.interior[0], 0)                 # Scalar+[V_s <- V_all]
    d_dir = topology.d[0] * interior_read.adjugate()                          # Scalar+[E_s <- V_s]
    tails, heads = topology.incidence[1, 0]                                   # Scalar+[E_s <- V_all], Scalar+[E_s <- V_all]
    edge_average = 0.5 * (tails + heads)                                      # Scalar+[E_s <- V_all]
    lap_s = d_dir.adjugate() * d_dir                                          # Scalar+[V_s <- V_s]
    diff_s = interior_read * edge_average.adjugate() * d_dir                  # Scalar+[V_s <- V_s]
    return IntervalDomain(topology=topology, n_s=n_s, diff_s=diff_s, lap_s=lap_s)


def slab_domain(n_x: int, n_s: int) -> SlabDomain:
    """This two-dimensional `(x, s)` simplicial slab assembles periodic horizontal `x`-edges and
    Dirichlet vertical `s`-edges directly through `Simplicial` over `V = n_s * n_x` vertices."""
    topo_x = Simplicial.loops([n_x] * n_s)
    tails_x, heads_x = topo_x.incidence[1, 0]                                 # Scalar+[E_x <- V], Scalar+[E_x <- V]

    # Clamped exterior rows at s = -1 (row 0) and s = n_s (row n_s + 1) enforce Shamir wall boundaries.
    ix = np.arange(n_x)
    is_edge = np.arange(n_s + 1)
    s_tail = (is_edge[:, None] * n_x + ix[None, :]).reshape(-1)               # [E_s]
    s_head = ((is_edge + 1)[:, None] * n_x + ix[None, :]).reshape(-1)         # [E_s]
    topo_s = Simplicial((n_s + 2) * n_x, np.stack((s_tail, s_head), axis=-1))
    interior_read = topo_s.reading(topo_s.interior[0], 0)                     # Scalar+[V <- V_all]
    d_dir = topo_s.d[0] * interior_read.adjugate()                            # Scalar+[E_s <- V]
    s_tails, s_heads = topo_s.incidence[1, 0]                                 # Scalar+[E_s <- V_all], Scalar+[E_s <- V_all]
    s_average = 0.5 * (s_tails + s_heads)                                     # Scalar+[E_s <- V_all]
    lap_s = d_dir.adjugate() * d_dir                                          # Scalar+[V <- V]
    diff_s = interior_read * s_average.adjugate() * d_dir                     # Scalar+[V <- V]
    return SlabDomain(
        topo_x=topo_x,
        topo_s=topo_s,
        n_x=n_x,
        n_s=n_s,
        tails_x=tails_x,
        heads_x=heads_x,
        diff_s=diff_s,
        lap_s=lap_s,
    )


# --- math -----------------------------------------------------------------------------
def dirac_adjoint(fermion: Extensor) -> Extensor:
    """The positive-definite Dirac adjoint `t * fermion.reverse() * t.inverse()` induces a
    conserved probability inner product across `SliceFermion+` and `Fermion+`."""
    return mv.t * fermion.reverse() * mv.t.inverse()


def chiral_halves(fermion: Extensor) -> tuple[Extensor, Extensor]:
    """Left multiplication by `xt` (`xt^2 == +1`) splits `fermion` into its right-moving
    left-handed (`xt == +1`) and left-moving right-handed (`xt == -1`) chiral projections."""
    return 0.5 * (fermion + mv.xt * fermion), 0.5 * (fermion - mv.xt * fermion)


def flavour_halves(fermion: Fermion) -> tuple[Fermion, Fermion]:
    """The commuting weak-isospin operator `-de * fermion * de` splits `fermion` into its
    up-type (`{1, de}`) and down-type (`{ad, ae}`) doublet components (`[...] Fermion+`,
    `[...] Fermion+`)."""
    isospin = -mv.de * fermion * mv.de                                        # [...] Fermion+
    return 0.5 * (fermion + isospin), 0.5 * (fermion - isospin)


def slab_spectrum(
    interval: IntervalDomain,
    wavenumber: float,
    mass_profile: np.ndarray,
    wilson_x: float,
    wilson_s: float,
) -> tuple[Scalar, SliceFermion]:
    """The ascending energies (`[2 * n_s] Scalar+`) and normalized eigenmodes
    (`[2 * n_s, n_s] SliceFermion+`) solve the one-dimensional domain-wall Hamiltonian at spatial
    momentum `wavenumber`, bulk profile `mass_profile`, and Laplacian couplings `(wilson_x, wilson_s)`."""
    n_s = interval.n_s
    eye = np.eye(n_s)                                                         # [n_s, n_s]
    basis_field = stack((eye * chiral_plus_seed, eye * chiral_minus_seed)).reshape(2 * n_s, n_s).field()  # [2 * n_s] SliceFermion+[V_s]
    m_eff = ((mass_profile + wilson_x * (1.0 - np.cos(wavenumber))) * mv.scalar()).field()  # Scalar+[V_s]
    # Simplicial Wilson mass operator M_op(k_x) = m(s) + r_x (1 - cos k_x) + (r_s / 2) Delta_s.
    mass_action = m_eff[None] * basis_field + (0.5 * wilson_s) * (interval.lap_s * basis_field)  # [2 * n_s] SliceFermion+[V_s]
    image_field = (
        np.sin(wavenumber) * (mv.xt * basis_field)
        - (mv.st * (interval.diff_s * basis_field)) * mv.de
        - (mv.xs * mass_action) * mv.de
    )                                                                         # [2 * n_s] SliceFermion+[V_s]
    return numerical.slab_eigh(basis_field.batch(), image_field.batch())


def dispersion_bands(
    interval: IntervalDomain,
    wavenumbers: np.ndarray,
    bulk_mass: float,
    wilson_x: float,
    wilson_s: float,
) -> tuple[Scalar, Scalar, Scalar]:
    """The returned triple holds the full energy spectrum, `xt` chiral expectations, and mean
    extra-dimensional coordinates (`[n_wavenumbers, 2 * n_s] Scalar+` each) of a domain-wall slab
    across `wavenumbers`."""
    n_s = interval.n_s
    mass_profile = np.full(n_s, -bulk_mass)                                   # [n_s]
    s_coords = np.arange(n_s, dtype=float)                                    # [n_s]
    all_energies, all_chiralities, all_positions = [], [], []
    for wavenumber in wavenumbers:
        energies, modes = slab_spectrum(interval, float(wavenumber), mass_profile, wilson_x, wilson_s)
        adjoint = dirac_adjoint(modes)                                        # [2 * n_s, n_s] SliceFermion+
        density = adjoint.scalar_product(modes)                               # [2 * n_s, n_s] Scalar+
        chirality = adjoint.scalar_product(mv.xt * modes).sum(axis=-1)        # [2 * n_s] Scalar+
        mean_s = (density * s_coords[None, :]).sum(axis=-1)                   # [2 * n_s] Scalar+
        all_energies.append(energies)
        all_chiralities.append(chirality)
        all_positions.append(mean_s)
    return stack(all_energies), stack(all_chiralities), stack(all_positions)


def shamir_wall_modes(
    interval: IntervalDomain,
    bulk_mass: float,
    wilson_s: float,
) -> tuple[Scalar, SliceFermion, SliceFermion, Scalar]:
    """The returned tuple holds the residual chiral-mixing mass `m_res` (`[] Scalar+`), normalized
    `s = 0` (`chi == +1`) and `s = n_s - 1` (`chi == -1`) wall zero modes (`[n_s] SliceFermion+`
    each), and their wall-to-wall chiral overlap (`[] Scalar+`) at `k_x = 0`."""
    mass_profile = np.full(interval.n_s, -bulk_mass)                          # [n_s]
    energies, modes = slab_spectrum(interval, 0.0, mass_profile, 0.0, wilson_s)
    zero_index = energies.abs().argmin()
    m_res = energies[zero_index].abs()                                        # [] Scalar+
    hybrid = modes[zero_index]                                                # [n_s] SliceFermion+
    left_raw, right_raw = chiral_halves(hybrid)                               # [n_s] SliceFermion+, [n_s] SliceFermion+
    left_fermion = left_raw / dirac_adjoint(left_raw).scalar_product(left_raw).sum().square_root()     # [n_s] SliceFermion+
    right_fermion = right_raw / dirac_adjoint(right_raw).scalar_product(right_raw).sum().square_root() # [n_s] SliceFermion+
    overlap = dirac_adjoint(mv.st * left_fermion * mv.de).scalar_product(right_fermion).sum().abs()    # [] Scalar+
    return m_res, left_fermion, right_fermion, overlap


def residual_mass_scan(
    slab_lengths: tuple[int, ...],
    bulk_mass: float,
    wilson_s: float,
) -> tuple[Scalar, Scalar]:
    """The returned pair holds residual chiral-mixing masses and wall-to-wall overlaps
    (`[n_lengths] Scalar+` each) across slab thicknesses `slab_lengths`."""
    masses, overlaps = [], []
    for n_s in slab_lengths:
        m_res, _, _, overlap = shamir_wall_modes(interval_domain(n_s), bulk_mass, wilson_s)
        masses.append(m_res)
        overlaps.append(overlap)
    return stack(masses), stack(overlaps)


def split_fermion_modes(
    interval: IntervalDomain,
    s_left: float,
    s_right: float,
    kink_mass: float,
    kink_width: float,
    wilson_s: float,
) -> tuple[SliceFermion, SliceFermion, Scalar]:
    """The returned triple holds normalized left-handed (`chi == +1`) and right-handed (`chi == -1`)
    zero modes (`[n_s] SliceFermion+` each) trapped on separated downward (`s_left`) and upward
    (`s_right`) mass kinks, together with their uniform-Higgs Yukawa overlap (`[] Scalar+`)."""
    s_coords = np.arange(interval.n_s, dtype=float)                           # [n_s]
    mass_left = -kink_mass * np.tanh((s_coords - s_left) / kink_width)        # [n_s]
    mass_right = kink_mass * np.tanh((s_coords - s_right) / kink_width)       # [n_s]
    ev_left, modes_left = slab_spectrum(interval, 0.0, mass_left, 0.0, wilson_s)
    ev_right, modes_right = slab_spectrum(interval, 0.0, mass_right, 0.0, wilson_s)
    # Projecting each E ~ 0 doublet onto its kink chirality isolates the interior kink mode from boundary tails.
    left_raw, _ = chiral_halves(modes_left[ev_left.abs().argmin()])           # [n_s] SliceFermion+
    _, right_raw = chiral_halves(modes_right[ev_right.abs().argmin()])        # [n_s] SliceFermion+
    left_fermion = left_raw / dirac_adjoint(left_raw).scalar_product(left_raw).sum().square_root()     # [n_s] SliceFermion+
    right_fermion = right_raw / dirac_adjoint(right_raw).scalar_product(right_raw).sum().square_root() # [n_s] SliceFermion+
    yukawa = dirac_adjoint(mv.st * left_fermion * mv.de).scalar_product(right_fermion).sum().abs()     # [] Scalar+
    return left_fermion, right_fermion, yukawa


def split_fermion_scan(
    interval: IntervalDomain,
    separations: np.ndarray,
    kink_mass: float,
    kink_width: float,
    wilson_s: float,
) -> Scalar:
    """The effective uniform-Higgs Yukawa couplings (`[n_sep] Scalar+`) are evaluated across
    extra-dimensional kink separations `separations` centered symmetrically on `interval`."""
    center = 0.5 * (interval.n_s - 1)
    couplings = []
    for sep in separations:
        _, _, yukawa = split_fermion_modes(
            interval, center - 0.5 * float(sep), center + 0.5 * float(sep),
            kink_mass, kink_width, wilson_s,
        )
        couplings.append(yukawa)
    return stack(couplings)


# --- Live 2D (x, s) gauge-covariant simplicial domain-wall scattering -----------------
def weak_link_profile(
    n_x: int,
    n_s: int,
    barrier_center: float,
    barrier_width: float,
    total_angle: float,
    wall_cutoff: float,
    wall_taper: float,
) -> np.ndarray:
    """This two-dimensional `[n_s, n_x]` weak `W_L` link-angle array is localized around
    `barrier_center` with total line integral `total_angle` on the `s = 0` wall half and tapers
    smoothly to zero across the bulk gap before reaching `s = n_s - 1`."""
    x_mid = np.arange(n_x, dtype=float) + 0.5                                 # [n_x]
    s_coords = np.arange(n_s, dtype=float)                                    # [n_s]
    along_x = np.exp(-0.5 * ((x_mid - barrier_center) / barrier_width) ** 2)  # [n_x]
    along_x = along_x * (total_angle / np.sum(along_x))                       # [n_x]
    along_s = 0.5 * (1.0 - np.tanh((s_coords - wall_cutoff) / wall_taper))    # [n_s]
    return along_s[:, None] * along_x[None, :]


def weak_link_rotors(
    n_x: int,
    n_s: int,
    barrier_center: float,
    barrier_width: float,
    total_angle: float,
    wall_cutoff: float,
    wall_taper: float,
) -> WeakRotor:
    """These gauge-covariant `x`-edge weak-isospin rotors `(theta * ad).exp()` (`WeakRotor+[E_x]`)
    act on the `s = 0` wall half directly in the internal doublet algebra."""
    angles = weak_link_profile(
        n_x, n_s, barrier_center, barrier_width, total_angle, wall_cutoff, wall_taper,
    ).reshape(-1)                                                             # [E_x]
    return (angles * mv.ad).exp().field()


def initial_wall_packets(
    slab: SlabDomain,
    bulk_mass: float,
    launch_left_x: float,
    launch_right_x: float,
    packet_width: float,
) -> Fermion:
    """This paired initial state (`[2] Fermion+[V]`) places a right-moving `d_L` fermion packet
    bound as `(1 - M)^s` on the `s = 0` wall beside a left-moving `d_R` fermion packet bound as
    `(1 - M)^(L_s - 1 - s)` on the far `s = L_s - 1` wall."""
    x_coords = np.arange(slab.n_x, dtype=float)                               # [n_x]
    s_coords = np.arange(slab.n_s, dtype=float)                               # [n_s]
    profile_left = (1.0 - bulk_mass) ** s_coords                              # [n_s]
    profile_left = profile_left / np.sqrt(np.sum(profile_left ** 2))          # [n_s]
    profile_right = (1.0 - bulk_mass) ** (slab.n_s - 1 - s_coords)            # [n_s]
    profile_right = profile_right / np.sqrt(np.sum(profile_right ** 2))       # [n_s]

    env_left = np.exp(-0.5 * ((x_coords - launch_left_x) / packet_width) ** 2)   # [n_x]
    env_left = env_left / np.sqrt(np.sum(env_left ** 2))                      # [n_x]
    env_right = np.exp(-0.5 * ((x_coords - launch_right_x) / packet_width) ** 2) # [n_x]
    env_right = env_right / np.sqrt(np.sum(env_right ** 2))                   # [n_x]

    left_fermion = ((profile_left[:, None] * env_left[None, :]).reshape(-1) * down_left_seed).field()   # Fermion+[V]
    right_fermion = ((profile_right[:, None] * env_right[None, :]).reshape(-1) * down_right_seed).field()  # Fermion+[V]
    return stack((left_fermion, right_fermion))


def evolve_domain_wall(
    slab: SlabDomain,
    initial_fermion: Fermion,
    weak_links: WeakRotor,
    bulk_mass: float,
    wilson_x: float,
    wilson_s: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[Fermion]:
    """Yields `n_frames` synchronized `[2] Fermion+[V]` states advancing under the gauge-covariant
    `2+1D` simplicial domain-wall Dirac equation by real fourth-order Runge–Kutta stepping."""
    links_rev = weak_links.reverse()                                          # WeakRotor+[E_x]

    def derivative(fermion: Fermion) -> Fermion:
        # Gauge-covariant edge difference d_x^U fermion = U_e * fermion_head - fermion_tail on every horizontal x-edge.
        edge_diff = weak_links * (slab.heads_x * fermion) - (slab.tails_x * fermion)             # [2] Fermion+[E_x]
        back_diff = links_rev * edge_diff                                     # [2] Fermion+[E_x]
        # Skew-adjoint covariant x-derivative and positive-semidefinite covariant Wilson Laplacian d_x^{U*} d_x^U.
        dx_fermion = 0.5 * (slab.tails_x.adjugate() * edge_diff + slab.heads_x.adjugate() * back_diff)  # [2] Fermion+[V]
        lap_x_fermion = slab.heads_x.adjugate() * back_diff - slab.tails_x.adjugate() * edge_diff       # [2] Fermion+[V]
        mass_op_fermion = (
            -bulk_mass * fermion
            + (0.5 * wilson_x) * lap_x_fermion
            + (0.5 * wilson_s) * (slab.lap_s * fermion)
        )                                                                     # [2] Fermion+[V]
        return -(mv.xt * dx_fermion) - (mv.st * (slab.diff_s * fermion)) - (mv.xs * mass_op_fermion)

    def advance(fermion: Fermion) -> Fermion:
        k1 = derivative(fermion)                                              # [2] Fermion+[V]
        k2 = derivative(fermion + 0.5 * step_dt * k1)                         # [2] Fermion+[V]
        k3 = derivative(fermion + 0.5 * step_dt * k2)                         # [2] Fermion+[V]
        k4 = derivative(fermion + step_dt * k3)                               # [2] Fermion+[V]
        return fermion + (step_dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    fermion = initial_fermion                                                 # [2] Fermion+[V]
    for frame in range(n_frames):
        yield fermion
        if frame < n_frames - 1:
            for _ in range(n_substeps):
                fermion = advance(fermion)                                    # [2] Fermion+[V]


def slab_observables(
    fermion: Fermion,
    slab: SlabDomain,
) -> tuple[Scalar, Scalar, Scalar, Scalar]:
    """The returned tuple holds total up-type probability, down-type probability, `xt` chiral
    expectation, and mean extra-dimensional wall position (`[2] Scalar+` each) for a
    `[2] Fermion+[V]` domain-wall state."""
    batched = fermion.batch()                                                 # [2, V] Fermion+
    up_part, down_part = flavour_halves(batched)                              # [2, V] Fermion+, [2, V] Fermion+
    u_prob = dirac_adjoint(up_part).scalar_product(up_part).sum(axis=-1)      # [2] Scalar+
    d_prob = dirac_adjoint(down_part).scalar_product(down_part).sum(axis=-1)  # [2] Scalar+
    adjoint = dirac_adjoint(batched)                                          # [2, V] Fermion+
    density = adjoint.scalar_product(batched)                                 # [2, V] Scalar+
    total_norm = density.sum(axis=-1)                                         # [2] Scalar+
    chirality = adjoint.scalar_product(mv.xt * batched).sum(axis=-1) / total_norm  # [2] Scalar+
    s_field = np.repeat(np.arange(slab.n_s, dtype=float), slab.n_x)           # [V]
    mean_s = (density * s_field[None, :]).sum(axis=-1) / total_norm           # [2] Scalar+
    return u_prob, d_prob, chirality, mean_s


# --- 4+1D real Weyl chirality algebraic check in Algebra("x+y+z+t-s+a+") --------------
def verify_5d_chirality_algebra() -> tuple[Scalar5D, Scalar5D, Scalar5D, Scalar5D, Scalar5D, Scalar5D]:
    """This six-tuple of `Scalar5D+` residuals checks the `4+1D` chirality algebra in
    `Algebra("x+y+z+t-s+a+")`, testing the squaring and involution of `xyzt * fermion * sa`, its
    commutation with `3+1D` velocity planes `(xt, yt, zt)`, its anticommutation and factorization
    with the extra-dimensional kinetic and mass operators, and the helicity lock `S_z = -/+ 1/2` on
    `+z` movers of opposite chirality."""
    def norm_5d(fermion: Fermion5D) -> Scalar5D:
        adjoint = mv5.t * fermion.reverse() * mv5.t.inverse()                 # [] Fermion5D+
        return adjoint.scalar_product(fermion).square_root()

    # Pure real extensor maps acting on the 32-dimensional 4+1D even fermion space.
    chi_4 = mv5.xyzt * Fermion5D * mv5.sa                                     # [] Fermion5D+ <- Fermion5D+
    extra_kinetic = mv5.st * Fermion5D                                        # [] Fermion5D+ <- Fermion5D+
    mass_blade = mv5.xyzs * Fermion5D * mv5.sa                                # [] Fermion5D+ <- Fermion5D+
    spin_z = -0.5 * mv5.xy * Fermion5D * mv5.sa                               # [] Fermion5D+ <- Fermion5D+

    # Representative full-rank even test fermion spanning spacetime and extra-dimensional sectors.
    probe = (
        1.3 * mv5.scalar() - 0.7 * mv5.xt + 0.5 * mv5.yt + 0.9 * mv5.zt
        + 0.4 * mv5.xy - 0.6 * mv5.yz + 0.8 * mv5.zx - 1.1 * mv5.xyzt
        + 0.3 * mv5.sa + 0.7 * mv5.xtsa - 0.5 * mv5.st + 0.6 * mv5.xyzs
        - 0.4 * mv5.ta + 0.8 * mv5.xyza
    )                                                                         # [] Fermion5D+
    # Commuting 3+1D fermion sector where left-acting (xyzt * sa) coincides identically with chi_4.
    probe_4d = (
        1.1 * mv5.scalar() + 0.6 * mv5.xt - 0.4 * mv5.yt + 0.8 * mv5.zt
        - 0.5 * mv5.xy + 0.7 * mv5.xyzt + 0.9 * mv5.sa - 0.3 * mv5.ztsa
    )                                                                         # [] Fermion5D+

    pseudo_chi = mv5.xyzt * mv5.sa                                            # [] Fermion5D+
    square_err = (pseudo_chi * pseudo_chi - mv5.scalar()).abs()               # [] Scalar5D+
    involution_err = (
        norm_5d((chi_4(chi_4) - Fermion5D)(probe))
        + norm_5d(chi_4(probe_4d) - pseudo_chi * probe_4d)
    )                                                                         # [] Scalar5D+
    weyl_comm_err = (
        norm_5d((chi_4(mv5.xt * Fermion5D) - mv5.xt * chi_4)(probe))
        + norm_5d((chi_4(mv5.yt * Fermion5D) - mv5.yt * chi_4)(probe))
        + norm_5d((chi_4(mv5.zt * Fermion5D) - mv5.zt * chi_4)(probe))
    )                                                                         # [] Scalar5D+
    anticomm_err = (
        norm_5d((extra_kinetic(mass_blade) + mass_blade(extra_kinetic))(probe))
        + norm_5d((chi_4(extra_kinetic) + extra_kinetic(chi_4))(probe))
        + norm_5d((chi_4(mass_blade) + mass_blade(chi_4))(probe))
    )                                                                         # [] Scalar5D+
    factor_err = norm_5d((extra_kinetic(mass_blade) + chi_4)(probe))          # [] Scalar5D+

    # Positive-velocity (+z) Weyl eigenstates of chi_4 == +1 and chi_4 == -1 lock spin S_z to -1/2 and +1/2.
    right_mover = 0.5 * (probe_4d + mv5.zt * probe_4d)                        # [] Fermion5D+
    weyl_left = 0.5 * (right_mover + chi_4(right_mover))                      # [] Fermion5D+
    weyl_right = 0.5 * (right_mover - chi_4(right_mover))                     # [] Fermion5D+
    helicity_err = (
        norm_5d((spin_z + 0.5 * Fermion5D)(weyl_left)) / norm_5d(weyl_left)
        + norm_5d((spin_z - 0.5 * Fermion5D)(weyl_right)) / norm_5d(weyl_right)
    )                                                                         # [] Scalar5D+
    return square_err, involution_err, weyl_comm_err, anticomm_err, factor_err, helicity_err
