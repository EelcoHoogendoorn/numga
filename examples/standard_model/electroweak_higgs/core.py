"""Electroweak symmetry breaking, massive weak bosons, and mirror-asymmetric fermion interactions
are modelled in real geometric algebra inside spacetime `x+ y+ z+ t-` joined with a
four-dimensional internal space `s+ a+ d+ e+`, matching the observed massive W and Z bosons
beside a massless photon and weak interactions acting only on left-handed fermions.

A four-component scalar Higgs field is modelled as an internal `MassVector+` in `s+ a+ d+ e+`
moving in a quartic potential whose vacuum aligns with `s`. The six internal rotation planes
`MassPlane+` split under the internal Hodge duality map `(-sade * MassPlane).dual()` into two
mutually commuting triples, the three self-dual weak planes (`sd - ae`, `se + ad`, `sa + de`)
and the three anti-self-dual right planes (`sd + ae`, `se - ad`, `de - sa`). Gauge coupling
strengths enter as complementary duality maps between extrinsic connection planes `MassPlane+`
and intrinsic gauge charges `MassCharge-`, while pulling the vacuum shift
`MassPlane.commutator(vev * s)` back across its adjugate forms the Higgs stiffness duality map.
Solving the generalized duality eigenproblem leaves the electric charge plane `de` massless as
the photon, gives `W_1` and `W_2` equal mass, gives `Z` a heavier mass set by the weak mixing
angle, and locks the mass-angle ratio `rho` to one.

An even-grade fermion field `Fermion+` splits under right multiplication by the internal volume
`sade` into left-handed (`fermion * sade == -fermion`) and right-handed
(`fermion * sade == +fermion`) halves. Because `sade` negates every self-dual weak plane on
multiplication, charged weak planes annihilate every right-handed state on the right while
coupling at full strength to left-handed states. Spatial reflection paired with the vacuum
direction `s` reverses spin and handedness and turns off the charged weak coupling, while split
Yukawa couplings and local gauge covariance hold across the doublet. Spatial fields live on
periodic one-dimensional `Cubical` tori, with derivatives, Laplacians, and edge transport built
from `Cubical` incidence and coboundary operators.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.util.integrators import evolve_leapfrog, evolve_strang_leapfrog, evolve_verlet
from numga import Algebra, NumpyContext, stack, where
from numga.sparse.numeric import Sparse
from numga.topology import Cubical

# Spacetime `x+y+z+t-`, and an internal space `s+a+d+e+` of four directions.
spacetime = Algebra("x+y+z+t-")
mass_space = Algebra("s+a+d+e+")
ga = spacetime * mass_space
context = NumpyContext(ga, execution="sparse")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Position = ga.gatype.vector().derive.within(spacetime).derive.dual            # Antivector-
MassVector = ga.gatype.vector().derive.within(mass_space)                     # Vector+
MassPlane = ga.gatype.bivector().derive.within(mass_space)                    # Bivector+
MassCharge = MassPlane.derive.dual                                            # Antibivector-
Fermion = ga.gatype.even()                                                    # Even+
temporal_parity = mv.t * Fermion * mv.t.inverse()                             # [] Fermion+ <- Fermion+
MassRotor = ga.gatype.even().derive.within(mass_space)                        # Even+
GaugeMetric = ga.gatype((MassCharge, MassPlane))
GaugeCompliance = ga.gatype((MassPlane, MassCharge))

# Spacetime and internal volumes, the Higgs vacuum direction, the electric charge plane, and both plane triples.
spacetime_volume = mv.xyzt                                                    # [] Fermion+
internal_volume = mv.sade                                                     # [] Fermion+
vacuum_axis = mv.s                                                            # [] MassVector+
charge_plane = mv.de                                                          # [] MassPlane+
left_planes = stack(((mv.sd - mv.ae) / 2, (mv.se + mv.ad) / 2, (mv.sa + mv.de) / 2))    # [3] MassPlane+
right_planes = stack(((mv.sd + mv.ae) / 2, (mv.se - mv.ad) / 2, (mv.de - mv.sa) / 2))   # [3] MassPlane+
unit_left = np.sqrt(2) * left_planes                                          # [3] MassPlane+
unit_hypercharge = np.sqrt(2) * right_planes[2]                               # [] MassPlane+
unit_ungauged = np.sqrt(2) * right_planes[:2]                                 # [2] MassPlane+

# Hodge self-duality map on internal rotation planes and complementary metric and compliance blocks.
self_duality = (-internal_volume * MassPlane).dual()                          # [] MassCharge- <- MassPlane+
left_metric = (unit_left.dual() * (MassPlane & unit_left.dual())).sum(axis=0) # [] MassCharge- <- MassPlane+
hypercharge_metric = unit_hypercharge.dual() * (MassPlane & unit_hypercharge.dual())    # [] MassCharge- <- MassPlane+
ungauged_metric = (unit_ungauged.dual() * (MassPlane & unit_ungauged.dual())).sum(axis=0)  # [] MassCharge- <- MassPlane+
left_compliance = (unit_left * (unit_left & MassCharge)).sum(axis=0)          # [] MassPlane+ <- MassCharge-
hypercharge_compliance = unit_hypercharge * (unit_hypercharge & MassCharge)   # [] MassPlane+ <- MassCharge-

# Commutator stabilizer of the hypercharge plane R_3 obstructing the two ungauged right planes.
hypercharge_stabilizer = right_planes[2].commutator(MassPlane)                # [] MassPlane+ <- MassPlane+
ungauged_obstruction = hypercharge_stabilizer.adjugate()(
    hypercharge_stabilizer(MassPlane).dual()
)                                                                             # [] MassCharge- <- MassPlane+

# Spacetime boost and rotation planes reading a fermion's motion and spin.
velocity_planes = stack((mv.xt, mv.yt, mv.zt))                                # [3] Fermion+
spin_planes = stack((mv.yz, mv.zx, mv.xy))                                    # [3] Fermion+


# --- plumbing -------------------------------------------------------------------------
def site_positions(topology: Cubical, spacing: float) -> Position:
    """Intrinsic spatial displacements along `z` are centred at the middle of `topology` (`Position-[V]`)."""
    offsets = (topology.coordinates[:, 0] - topology.shape[0] // 2) * spacing # [V]
    return (mv.z.dual() * offsets).field()


# --- math -----------------------------------------------------------------------------
def so4_chiral_split() -> tuple[Scalar, MassPlane, MassPlane]:
    """The six rotation planes of `s+ a+ d+ e+` split under the internal Hodge duality map into
    their eigenvalues (`[6] Scalar+`), three anti-self-dual right planes (`[3] MassPlane+`), and
    three self-dual left weak planes (`[3] MassPlane+`)."""
    values, planes = (MassPlane & self_duality(MassPlane)).eigh()             # [6] Scalar+, [6] MassPlane+
    return values, planes[values < 0], planes[values > 0]


def vacuum_gauge_metric(g_weak: float, g_hyper: float) -> GaugeMetric:
    """The complementary vacuum gauge metric (`[] MassCharge- <- MassPlane+`) assigns inverse
    squared couplings `2 / g_weak ** 2` on the three self-dual weak planes and `2 / g_hyper ** 2`
    on the hypercharge plane."""
    return (2 / g_weak ** 2) * left_metric + (2 / g_hyper ** 2) * hypercharge_metric


def vacuum_gauge_compliance(g_weak: float, g_hyper: float) -> GaugeCompliance:
    """The complementary vacuum gauge compliance (`[] MassPlane+ <- MassCharge-`) inverts
    `vacuum_gauge_metric` across the four gauged electroweak planes and annihilates the two
    ungauged right planes."""
    return (g_weak ** 2 / 2) * left_compliance + (g_hyper ** 2 / 2) * hypercharge_compliance


def gauge_boson_spectrum(
    g_weak: float,
    g_hyper: float,
    vev: float,
) -> tuple[Scalar, MassPlane, Scalar]:
    """The electroweak boson spectrum consists of the four boson masses `(m_gamma, m_W, m_W, m_Z)`
    (`[4] Scalar+`), metric-orthonormal internal connection planes (`[4] MassPlane+`), and the
    mass-angle ratio `rho` (`[] Scalar+`)."""
    ew_metric = vacuum_gauge_metric(g_weak, g_hyper)                          # [] MassCharge- <- MassPlane+
    compliance = vacuum_gauge_compliance(g_weak, g_hyper)                     # [] MassPlane+ <- MassCharge-
    # Restrict the geometric Higgs shift to the four gauged planes through compliance(ew_metric).
    higgs_shift = MassPlane.commutator(vev * vacuum_axis)(compliance(ew_metric))  # [] MassVector+ <- MassPlane+
    higgs_stiffness = higgs_shift.adjugate()(higgs_shift(MassPlane).dual())   # [] MassCharge- <- MassPlane+
    separation = (g_weak ** 2 + g_hyper ** 2) * (vev ** 2) + 1.0
    stiffness = MassPlane & (higgs_stiffness + separation * ungauged_obstruction)(MassPlane)  # [] Scalar+ <- (MassPlane+, MassPlane+)
    gauge_weight = MassPlane & (ew_metric + ungauged_metric)(MassPlane)       # [] Scalar+ <- (MassPlane+, MassPlane+)
    _, all_modes = stiffness.eigh(gauge_weight)                               # [6] Scalar+, [6] MassPlane+
    # Orient the neutral photon and Z modes consistently along mv.de and L_3.
    photon_mode = where((all_modes[0] & charge_plane.dual()) < 0, -all_modes[0], all_modes[0])  # [] MassPlane+
    z_mode = where((all_modes[3] & left_planes[2].dual()) < 0, -all_modes[3], all_modes[3])     # [] MassPlane+
    modes = stack((photon_mode, all_modes[1], all_modes[2], z_mode))          # [4] MassPlane+
    # Evaluating the norm of the vacuum shift directly preserves machine precision on the massless photon.
    masses = higgs_shift(modes).norm()                                        # [4] Scalar+
    cos_sq = g_weak ** 2 / (g_weak ** 2 + g_hyper ** 2)
    rho = masses[1].squared() / (masses[3].squared() * cos_sq)                # [] Scalar+
    return masses, modes, rho


def gauge_higgs_forces(
    boson: MassPlane,
    higgs: MassVector,
    compliance: GaugeCompliance,
    lambda_higgs: float,
    vev: float,
    laplacian: Sparse,
) -> tuple[MassPlane, MassVector]:
    """Coupled nonlinear electroweak gauge boson and Mexican-hat Higgs accelerations
    (`MassPlane+[V]`, `MassVector+[V]`) follow from varying the gauge-Higgs energy with geometric
    connection `boson` and internal Higgs vector `higgs` under the periodic `laplacian`."""
    covariant_higgs = boson.commutator(higgs)                                 # MassVector+[V]
    # Varying (1/2) |D_y H|^2 yields the intrinsic gauge current (D_y H ^ H).dual(), mapped back by compliance.
    gauge_current = (covariant_higgs ^ higgs).dual()                          # MassCharge-[V]
    boson_force = laplacian * boson - compliance(gauge_current)               # MassPlane+[V]
    potential_force = -lambda_higgs * (higgs.scalar_norm_squared() - vev ** 2) * higgs  # MassVector+[V]
    higgs_force = laplacian * higgs + potential_force + boson.commutator(covariant_higgs)
    return boson_force, higgs_force


def gauge_higgs_energy(
    boson: MassPlane,
    boson_rate: MassPlane,
    higgs: MassVector,
    higgs_rate: MassVector,
    metric: GaugeMetric,
    lambda_higgs: float,
    vev: float,
    topology: Cubical,
    spacing: float,
) -> Scalar:
    """The total Hamiltonian energy (`[] Scalar+`) sums metric-paired boson kinetic and gradient
    terms with Higgs kinetic, gradient, covariant interaction, and quartic potential densities
    across `topology`."""
    covariant_higgs = boson.commutator(higgs)                                 # MassVector+[V]
    kinetic = 0.5 * ((boson_rate & metric(boson_rate)) + (higgs_rate & higgs_rate.dual()))  # Scalar+[V]
    d_boson = (topology.d[0] * boson) / spacing                               # MassPlane+[E]
    d_higgs = (topology.d[0] * higgs) / spacing                               # MassVector+[E]
    gradient = 0.5 * ((d_boson & metric(d_boson)) + (d_higgs & d_higgs.dual()))  # Scalar+[E]
    interaction = 0.5 * (covariant_higgs & covariant_higgs.dual())            # Scalar+[V]
    potential = 0.25 * lambda_higgs * (higgs.scalar_norm_squared() - vev ** 2).squared()  # Scalar+[V]
    return spacing * ((kinetic + interaction + potential).sites.sum() + gradient.sites.sum())


def gauge_higgs_evolution(
    initial_boson: MassPlane,
    initial_higgs: MassVector,
    compliance: GaugeCompliance,
    lambda_higgs: float,
    vev: float,
    topology: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[MassPlane, MassVector]]:
    """Yields `n_frames` states of the coupled nonlinear electroweak gauge boson and Higgs fields
    integrated from rest by real symplectic Störmer–Verlet stepping."""
    laplacian = -(topology.d[0].adjugate() * topology.d[0]) / (spacing ** 2)  # Scalar+[V <- V]

    def forces(pair: tuple[MassPlane, MassVector]) -> tuple[MassPlane, MassVector]:
        return gauge_higgs_forces(pair[0], pair[1], compliance, lambda_higgs, vev, laplacian)

    for fields, _ in evolve_verlet(
        (initial_boson, initial_higgs),
        (0.0 * initial_boson, 0.0 * initial_higgs),
        forces, step_dt, n_substeps, n_frames,
    ):
        yield fields


def higgs_line_evolution(
    initial_higgs: MassVector,
    initial_links: MassRotor,
    compliance: GaugeCompliance,
    topology: Cubical,
    spacing: float,
    lambda_higgs: float,
    vev: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[MassVector, MassVector, MassRotor, MassCharge]]:
    """Yields `n_frames` states of a Higgs field and edge link rotors on a periodic line,
    comprising the Higgs field, its momentum, the link rotors, and their momenta
    (`[...] MassVector+[V]`, `[...] MassVector+[V]`, `[...] MassRotor+[E]`, `[...] MassCharge-[E]`),
    stepped from rest by symplectic velocity Verlet."""
    tail, head = topology.incidence[1, 0]                                     # Scalar+[E <- V], Scalar+[E <- V]

    def forces(higgs: MassVector, links: MassRotor) -> tuple[MassVector, MassCharge]:
        # Each edge carries its head value back to its tail and its tail value forward to its head.
        at_tail = tail * higgs                                                # [...] MassVector+[E]
        at_head = head * higgs                                                # [...] MassVector+[E]
        carried = links >> at_head                                            # [...] MassVector+[E]
        from_head = carried - at_tail                                         # [...] MassVector+[E]
        from_tail = (links.reverse() >> at_tail) - at_head                    # [...] MassVector+[E]
        covariant_lap = (tail.adjugate() * from_head + head.adjugate() * from_tail) / spacing ** 2  # [...] MassVector+[V]
        potential_pull = -lambda_higgs * (higgs.scalar_norm_squared() - vev ** 2) * higgs           # [...] MassVector+[V]
        # A link turns in the plane spanned by the Higgs field at its tail and the head value carried there.
        torque = -((carried ^ at_tail) / spacing).dual()                      # [...] MassCharge-[E]
        return covariant_lap + potential_pull, torque

    higgs, links = initial_higgs, initial_links
    higgs_force, torque = forces(higgs, links)
    higgs_momentum = 0.0 * higgs                                              # [...] MassVector+[V]
    link_momentum = 0.0 * torque                                              # [...] MassCharge-[E]
    for frame in range(n_frames):
        yield higgs, higgs_momentum, links, link_momentum
        if frame < n_frames - 1:
            for _ in range(n_substeps):
                higgs_momentum = higgs_momentum + (step_dt / 2) * higgs_force
                link_momentum = link_momentum + (step_dt / 2) * torque
                higgs = higgs + step_dt * higgs_momentum
                links = ((spacing * step_dt / 2) * compliance(link_momentum)).exp() * links
                higgs_force, torque = forces(higgs, links)
                higgs_momentum = higgs_momentum + (step_dt / 2) * higgs_force
                link_momentum = link_momentum + (step_dt / 2) * torque


def neutral_current_evolution(
    initial: Fermion,
    z_boson: MassPlane,
    half_baryon_minus_lepton: np.ndarray,
    mass: float,
    topology: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[Fermion]:
    """Yields `n_frames` states of fermion packets of one `mass` in a static `Z` boson field
    (`[...] Fermion+[V]`), stepped by Strang-split staggered leapfrog pairing spatial motion and
    mass with exact local `Z` and hypercharge rotors."""
    tail, head = topology.incidence[1, 0]                                     # Scalar+[E <- V], Scalar+[E <- V]
    slope = (tail.adjugate() * head - head.adjugate() * tail) / (2.0 * spacing)  # Scalar+[V <- V]
    hypercharge_reading = 2 * (z_boson & right_planes[2].dual())              # Scalar+[V]
    # Commuting half-step rotors for the left hypercharge phase and right Z-boson rotation.
    left_rotor = (0.5 * step_dt * half_baryon_minus_lepton * hypercharge_reading * charge_plane).exp()  # [...] Fermion+[V]
    right_rotor = (0.25 * step_dt * z_boson).exp()                            # MassRotor+[V]

    def off_diagonal(fermion: Fermion) -> Fermion:
        return -mv.zt * (slope * fermion) + mass * (mv.t * fermion * vacuum_axis)

    def half_turn(fermion: Fermion) -> Fermion:
        return left_rotor * fermion * right_rotor

    even = 0.5 * (initial + temporal_parity(initial))                         # [...] Fermion+[V]
    odd = 0.5 * (initial - temporal_parity(initial))                          # [...] Fermion+[V]
    for even_state, odd_state in evolve_strang_leapfrog(
        even, odd, off_diagonal, off_diagonal, half_turn, step_dt, n_substeps, n_frames,
    ):
        yield even_state + odd_state


def free_rate(neutrino: Fermion, masses: np.ndarray, slope: Sparse) -> Fermion:
    """The rate of change of free neutrino packets with `masses` (`[...] Fermion+[V]`) combines
    spatial motion along `slope` with mass mixing between left-handed and right-handed halves."""
    return -mv.zt * (slope * neutrino) + masses * (mv.t * neutrino * vacuum_axis)


def massive_neutrino_evolution(
    initial: Fermion,
    masses: np.ndarray,
    slope: Sparse,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[Fermion]:
    """Yields `n_frames` states of neutrino packets with `masses` moving along the line
    (`[...] Fermion+[V]`), stepped by symplectic staggered leapfrog."""
    def rate(neutrino: Fermion) -> Fermion:
        return free_rate(neutrino, masses, slope)

    even = 0.5 * (initial + temporal_parity(initial))                         # [...] Fermion+[V]
    odd = 0.5 * (initial - temporal_parity(initial))                          # [...] Fermion+[V]
    for even_state, odd_state in evolve_leapfrog(even, odd, rate, rate, step_dt, n_substeps, n_frames):
        yield even_state + odd_state


def positive_energy(fermion: Fermion, rate: Fermion, energies: np.ndarray) -> Fermion:
    """The positive-energy projection of `fermion` (`[...] Fermion+[V]`) selects the component
    whose `rate` equals its turn in the handed plane `xyzt * fermion * sade` at `energies`."""
    return (fermion + spacetime_volume * rate * internal_volume / energies) / 2


def observer_density(fermion: Fermion) -> Scalar:
    """The probability density of `fermion` (`[...] Scalar+`) is the scalar part read by an
    observer at rest along `t`."""
    return (dirac_adjoint(fermion) * fermion).select[0]


def measure_dispersion(
    channel_history: Scalar,
    positions: Position,
    wavenumbers: np.ndarray,
    frame_dt: float,
) -> Scalar:
    """Projecting a symmetric real boson pulse history (`[n_frames] Scalar+[V]`) onto spatial
    cosines at `wavenumbers` and solving the three-frame harmonic recurrence yields live dispersion
    frequencies `omega(k)` (`[n_modes] Scalar+`)."""
    cosines = (wavenumbers * (mv.z & positions)).cos()                        # [n_modes] Scalar+[V]
    modes = (channel_history[:, None] * cosines[None, :]).sites.sum()         # [n_frames, n_modes] Scalar+
    middle = modes[1:-1]                                                      # [n_frames - 2, n_modes] Scalar+
    average_neighbours = 0.5 * (modes[2:] + modes[:-2])                       # [n_frames - 2, n_modes] Scalar+
    cos_step = (middle * average_neighbours).sum(axis=0) / (middle * middle).sum(axis=0)  # [n_modes] Scalar+
    return cos_step.clip(-1.0, 1.0).arccos() / frame_dt


def dirac_adjoint(fermion: Fermion) -> Fermion:
    """The observer reverse `t * fermion.reverse() * t.inverse()` (`[...] Fermion+`) pairs with
    `fermion` so that the scalar part of their product is the positive-definite density."""
    return mv.t * fermion.reverse() * mv.t.inverse()


def chiral_phase(fermion: Fermion) -> Fermion:
    """A quarter turn of `fermion` in the chiral plane `xyzt * fermion * sade` (`[...] Fermion+`)
    commutes with spacetime motion, mass, and every right-acting internal plane."""
    return spacetime_volume * fermion * internal_volume


def baryon_lepton_phase(fermion: Fermion) -> Fermion:
    """Left multiplication by the electric charge plane `de * fermion` (`[...] Fermion+`) supplies
    the baryon-minus-lepton phase commuting with spacetime transport, Yukawa mass, and right-acting
    internal gauges."""
    return charge_plane * fermion


def project_doublet(fermion: Fermion) -> Fermion:
    """The doublet projection (`[...] Fermion+`) isolates one irreducible sixteen-component
    weak-isospin doublet out of `fermion`."""
    internal_half = 0.5 * (fermion - internal_volume * fermion)               # [...] Fermion+
    spin_half = 0.5 * (internal_half + internal_half * mv.zt)                 # [...] Fermion+
    return 0.5 * (spin_half - chiral_phase(baryon_lepton_phase(spin_half)))


def chiral_halves(fermion: Fermion) -> tuple[Fermion, Fermion]:
    """Right multiplication by the internal volume `sade` splits `fermion` into its left-handed
    (`fermion * sade == -fermion`) and right-handed (`fermion * sade == +fermion`) halves
    (`[...] Fermion+`, `[...] Fermion+`)."""
    return 0.5 * (fermion - fermion * internal_volume), 0.5 * (fermion + fermion * internal_volume)


def flavor_halves(fermion: Fermion) -> tuple[Fermion, Fermion]:
    """Right multiplication by the electric charge plane `de` splits both chiral halves of
    `fermion` simultaneously into up-type and down-type doublet members (`[...] Fermion+`,
    `[...] Fermion+`)."""
    turned = baryon_lepton_phase(fermion * charge_plane)                      # [...] Fermion+
    return 0.5 * (fermion - turned), 0.5 * (fermion + turned)


def spatial_mirror(fermion: Fermion) -> Fermion:
    """Reflecting `fermion` across the `x`-plane on the left and pairing with the vacuum axis `s`
    on the right flips spin and helicity (`L <-> R`) while keeping `+z` velocity and flavour fixed
    (`[...] Fermion+`)."""
    return mv.x * fermion * vacuum_axis


def spatial_parity(fermion: Fermion) -> Fermion:
    """Full three-dimensional spatial inversion multiplies `fermion` by `t` on the left and `s` on
    the right, reversing spatial velocity while keeping spin fixed and flipping chirality (`L <-> R`)
    (`[...] Fermion+`)."""
    return mv.t * fermion * vacuum_axis


def yukawa_mass(
    fermion: Fermion,
    higgs: MassVector,
    y_up: float,
    y_down: float,
) -> Fermion:
    """Locally covariant Yukawa mass coupling (`[...] Fermion+`) assigns independent couplings
    `y_up` and `y_down` to the up-type and down-type doublet members using the commuting
    hypercharge plane."""
    y_avg = 0.5 * (y_up + y_down)
    y_diff = 0.5 * (y_down - y_up)
    # Right-handed u_R and d_R carry opposite signs under J_bl * R_3 while fermion_L * R_3 vanishes identically.
    return y_avg * (fermion * higgs) + y_diff * (
        baryon_lepton_phase(fermion) * right_planes[2] * higgs
        + baryon_lepton_phase(fermion * higgs) * right_planes[2]
    )


def fermion_gauge_action(
    fermion: Fermion,
    boson: MassPlane,
    y_bl: float,
) -> Fermion:
    """An infinitesimal electroweak connection `boson` acts on `fermion` (`[...] Fermion+`) by
    combining its right-acting internal rotation with its hypercharge component scaled by `y_bl`
    along the left-acting baryon-minus-lepton phase."""
    hyper_reading = 2 * (boson & right_planes[2].dual())                      # [...] Scalar+
    return -(y_bl * hyper_reading) * baryon_lepton_phase(fermion) - fermion * (0.5 * boson)


def chiral_couplings(
    fermion: Fermion,
    modes: MassPlane,
    g_weak: float,
    g_hyper: float,
    y_bl: float,
) -> tuple[Scalar, Scalar, Scalar]:
    """Evaluating `fermion_gauge_action` directly on the generalized eigenmodes `modes` reads the
    electric charge `Q` (`[] Scalar+`), chiral `Z^0` neutral-current coupling `g_Z` (`[] Scalar+`),
    and normalized charged-current `W_1` coupling (`[] Scalar+`) of a chiral flavour eigenstate."""
    norm_sq = (dirac_adjoint(fermion) * fermion).select[0]                    # [] Scalar+
    phase_adj = dirac_adjoint(baryon_lepton_phase(fermion))                   # [] Fermion+
    g_z = np.sqrt(g_weak ** 2 + g_hyper ** 2)
    e_charge = g_weak * g_hyper / g_z

    photon_act = fermion_gauge_action(fermion, modes[0], y_bl)                # [] Fermion+
    z_act = fermion_gauge_action(fermion, modes[3], y_bl)                     # [] Fermion+
    w_act = fermion_gauge_action(fermion, g_weak * left_planes[0], y_bl)      # [] Fermion+

    electric_charge = -(phase_adj * photon_act).select[0] / (norm_sq * e_charge)         # [] Scalar+
    z_coupling = -(phase_adj * z_act).select[0] / (norm_sq * g_z)                        # [] Scalar+
    w_coupling = ((dirac_adjoint(w_act) * w_act).select[0] / norm_sq).square_root() / (0.5 * g_weak)  # [] Scalar+
    return electric_charge, z_coupling, w_coupling


def chiral_observables(fermion: Fermion) -> tuple[Scalar, Scalar, Scalar]:
    """Positive-definite probability density (`[...] Scalar+`), three-component spatial velocity
    current (`[..., 3] Scalar+`), and three-component spin density (`[..., 3] Scalar+`) follow from
    the Dirac adjoint of `fermion`."""
    adjoint = dirac_adjoint(fermion)                                          # [...] Fermion+
    density = (adjoint * fermion).select[0]                                   # [...] Scalar+
    current = (adjoint[..., None] * (velocity_planes * fermion[..., None])).select[0]      # [..., 3] Scalar+
    spin = (adjoint[..., None] * (-0.5 * chiral_phase(spin_planes * fermion[..., None]))).select[0]  # [..., 3] Scalar+
    return density, current, spin


def flavor_densities(fermion: Fermion) -> tuple[Scalar, Scalar]:
    """Decomposing `fermion` by `flavor_halves` reads positive-definite up-type and down-type
    probability densities (`[...] Scalar+`, `[...] Scalar+`)."""
    up_part, down_part = flavor_halves(fermion)                               # [...] Fermion+, [...] Fermion+
    return (dirac_adjoint(up_part) * up_part).select[0], (dirac_adjoint(down_part) * down_part).select[0]


def down_doublet_seed() -> Fermion:
    """A unit-normalized right-moving (`+z`) left-handed down-type fermion basis state (`[] Fermion+`)
    carries velocity `+1` along `z`, spin `-1/2` along `z`, and full weak coupling to `W`."""
    seed = project_doublet(mv.scalar() + mv.sd)                               # [] Fermion+
    left_seed, _ = chiral_halves(seed)                                        # [] Fermion+
    right_moving = 0.5 * (left_seed + mv.zt * left_seed)                      # [] Fermion+
    _, down_seed = flavor_halves(right_moving)                                # [] Fermion+
    return down_seed / (dirac_adjoint(down_seed) * down_seed).select[0].square_root()


def chiral_barrier_evolution(
    initial_left: Fermion,
    initial_right: Fermion,
    w_boson: MassPlane,
    topology: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[Fermion, Fermion]]:
    """Yields `n_frames` pairs of left-handed and right-handed fermion packets crossing the
    localized charged `W` boson barrier `w_boson`, stepped by Strang-split staggered leapfrog
    with exact local `W` rotors."""
    tail, head = topology.incidence[1, 0]                                     # Scalar+[E <- V], Scalar+[E <- V]
    slope = (tail.adjugate() * head - head.adjugate() * tail) / (2.0 * spacing)  # Scalar+[V <- V]
    right_rotor = (0.25 * step_dt * w_boson).exp()                            # MassRotor+[V]

    def motion(pair: tuple[Fermion, Fermion]) -> tuple[Fermion, Fermion]:
        return -mv.zt * (slope * pair[0]), -mv.zt * (slope * pair[1])

    def half_turn(pair: tuple[Fermion, Fermion]) -> tuple[Fermion, Fermion]:
        return pair[0] * right_rotor, pair[1] * right_rotor

    even = (
        0.5 * (initial_left + temporal_parity(initial_left)),
        0.5 * (initial_right + temporal_parity(initial_right)),
    )
    odd = (
        0.5 * (initial_left - temporal_parity(initial_left)),
        0.5 * (initial_right - temporal_parity(initial_right)),
    )
    for (even_left, even_right), (odd_left, odd_right) in evolve_strang_leapfrog(
        even, odd, motion, motion, half_turn, step_dt, n_substeps, n_frames,
    ):
        yield even_left + odd_left, even_right + odd_right
