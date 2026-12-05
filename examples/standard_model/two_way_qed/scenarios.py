"""This module runs three two-way coupled electron–Maxwell benchmarks in the six-dimensional real
geometric algebra `x+ y+ z+ t- s+ a+` and saves three animations and a diagnostic figure to `plots/`.

Executing this module runs dipole emission damping of an excited `1s + 2p` atom against a one-way
control with closed-cavity energy conservation, mutually coupled two-electron retarded scattering
across repulsion, opposite-charge attraction, and uncoupled flight while conserving discrete
Gauss's law from local Noether currents, and self-consistent three-dimensional helium orbital
screening with correlated anti-phase recoil against an uncoupled control.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.standard_model.two_way_qed import core
from examples.util import shapes
from numga import stack, where
from numga.chains import MultiChain
from numga.topology import Simplicial

# Re-export contained solver escape and shell selectors for downstream callers.
solve_chain_eigh = core.solve_chain_eigh
select_ground_1s = core.select_ground_1s
select_atomic_shells = core.select_atomic_shells

# --- scenario parameters
rad_radius = 9.0
n_rad_divisions = 12
rad_nucleus_sigma = 0.55
rad_charge = 2.2
rad_mass = 2.5
rad_sponge_radius = 5.5
rad_sponge_strength = 1.5
rad_dt_open = 0.50
n_rad_frames_open = 85
n_rad_substeps_open = 8
rad_dt_closed = 0.50
n_rad_frames_closed = 25
n_rad_substeps_closed = 10
n_rad_picard = 8

scat_radius = 9.5
n_scat_rings = 13
scat_mass = 1.6
scat_momentum = 0.95
scat_sigma = 0.90
scat_start_x = 3.6
scat_impact_half = 1.25
scat_charge = 1.75
scat_dt = 0.18
n_scat_frames = 73
n_scat_substeps = 4
n_scat_picard = 7

he_radius = 7.5
he_levels = 1
n_he_layers = 6
he_radial_power = 1.35
he_nucleus_sigma = 0.35
he_alpha_em = 0.32
he_mass = 2.6
n_he_hartree_iters = 12
he_hartree_mixing = 0.50
he_kick_momentum = 0.58
he_dt = 0.28
n_he_frames = 76
n_he_substeps = 8
n_he_picard = 8

frame_duration_ms = 40
n_animation_colours = 128


@dataclass(frozen=True)
class RadiativeDecayRun:
    """The radiative-decay run records closed-cavity energies, open-boundary `1s` and `2p`
    occupancies, and frame tuples comparing two-way dipole emission damping against a one-way control."""

    domain: core.SimplicialDomain
    maxwell: core.MaxwellOperators
    shells: core.AtomicShells
    times_closed: np.ndarray                                                  # [n_frames_closed]
    e_elec_closed: core.Scalar                                                # [n_frames_closed] Scalar+
    e_em_closed: core.Scalar                                                  # [n_frames_closed] Scalar+
    times_open: np.ndarray                                                    # [n_frames_open]
    p1s_two_way: core.Scalar                                                  # [n_frames_open] Scalar+
    p2p_two_way: core.Scalar                                                  # [n_frames_open] Scalar+
    p2p_one_way: core.Scalar                                                  # [n_frames_open] Scalar+
    e_elec_open: core.Scalar                                                  # [n_frames_open] Scalar+
    e_em_open: core.Scalar                                                    # [n_frames_open] Scalar+
    sponge_power: core.Scalar                                                 # [n_frames_open] Scalar+
    two_way_frames: list[tuple[core.Scalar, core.Scalar, core.Point]]
    one_way_frames: list[tuple[core.Scalar, core.Scalar, core.Point]]


@dataclass(frozen=True)
class MollerScatteringRun:
    """The scattering run records trajectories, deflection angles, discrete Gauss residuals, norm
    drifts, and frame tuples across uncoupled flight, like-charge repulsion, and opposite-charge attraction."""

    domain: core.SimplicialDomain
    maxwell: core.MaxwellOperators
    times: np.ndarray                                                         # [n_frames]
    free_centroids_1: core.Point                                              # [n_frames] Point-
    repel_centroids_1: core.Point                                             # [n_frames] Point-
    repel_centroids_2: core.Point                                             # [n_frames] Point-
    attract_centroids_1: core.Point                                           # [n_frames] Point-
    attract_centroids_2: core.Point                                           # [n_frames] Point-
    gauss_free: core.Scalar                                                   # [n_frames] Scalar+
    gauss_repel: core.Scalar                                                  # [n_frames] Scalar+
    gauss_attract: core.Scalar                                                # [n_frames] Scalar+
    norm_drift_repel: core.Scalar                                             # [n_frames] Scalar+
    norm_drift_attract: core.Scalar                                           # [n_frames] Scalar+
    theta_free: core.Scalar                                                   # [] Scalar+
    theta_repel: core.Scalar                                                  # [] Scalar+
    theta_attract: core.Scalar                                                # [] Scalar+
    repel_frames: list[tuple[core.Scalar, core.Scalar, core.Scalar, core.Point, core.Point]]
    attract_frames: list[tuple[core.Scalar, core.Scalar, core.Scalar, core.Point, core.Point]]


@dataclass(frozen=True)
class HeliumDynamicsRun:
    """The helium run records three-dimensional Hartree–Maxwell screening profiles, correlated
    recoil and energy histories, discrete Gauss residuals, and frame tuples."""

    domain: core.SimplicialDomain
    maxwell: core.MaxwellOperators
    hartree: core.HeliumGroundState
    shell_radii: np.ndarray                                                   # [...]
    shell_prob_unscreened: core.Scalar                                        # [...] Scalar+
    shell_prob_screened: core.Scalar                                          # [...] Scalar+
    times: np.ndarray                                                         # [n_frames]
    x1_coupled: core.Scalar                                                   # [n_frames] Scalar+
    x2_coupled: core.Scalar                                                   # [n_frames] Scalar+
    x2_uncoupled: core.Scalar                                                 # [n_frames] Scalar+
    e1_coupled: core.Scalar                                                   # [n_frames] Scalar+
    e2_coupled: core.Scalar                                                   # [n_frames] Scalar+
    e12_coupled: core.Scalar                                                  # [n_frames] Scalar+
    e_total_coupled: core.Scalar                                              # [n_frames] Scalar+
    gauss_coupled: core.Scalar                                                # [n_frames] Scalar+
    coupled_frames: list[tuple[core.Scalar, core.Scalar, core.Scalar, core.Point, core.Point]]
    uncoupled_frames: list[tuple[core.Scalar, core.Scalar, core.Scalar, core.Point, core.Point]]


# --- plumbing
def disk_topology(radius: float, n_divisions: int) -> tuple[Simplicial, np.ndarray]:
    """The planar disk topology pairs a relaxed triangular complex with its vertex coordinates."""
    return shapes.triangular_disk(radius, n_divisions)


def hexagonal_chamber_topology(radius: float, n_rings: int) -> tuple[Simplicial, np.ndarray]:
    """The hexagonal chamber is a regular patch of an equilateral simplicial complex with uniform
    interior dispersion and reflection symmetry for two-electron scattering."""
    spacing = radius / n_rings
    indices = np.arange(-n_rings, n_rings + 1)
    columns, rows = np.meshgrid(indices, indices, indexing="ij")
    inside = np.maximum.reduce((np.abs(columns), np.abs(rows), np.abs(columns + rows))) <= n_rings
    col_vals, row_vals = columns[inside], rows[inside]
    coordinates = np.stack(
        (spacing * (col_vals + 0.5 * row_vals), spacing * (0.5 * np.sqrt(3.0) * row_vals)),
        axis=-1,
    )
    return shapes.delaunay(coordinates)


def graded_ball_topology(
    radius: float,
    levels: int,
    n_layers: int,
    radial_power: float,
) -> tuple[Simplicial, np.ndarray]:
    """The graded tetrahedral ball arranges concentric icosahedral shells radially around vertex `0`."""
    topology, unit_coords = shapes.ball(levels, n_layers)
    unit_radii = np.linalg.norm(unit_coords, axis=-1)
    safe_radii = np.where(unit_radii > 0.0, unit_radii, 1.0)
    radial_scale = np.where(unit_radii > 0.0, radius * (unit_radii ** radial_power) / safe_radii, 0.0)
    return topology, unit_coords * radial_scale[:, None]


def disk_domain(radius: float, n_divisions: int) -> core.SimplicialDomain:
    """The disk domain builds a relaxed planar simplicial domain of `radius` and `n_divisions` radial rings."""
    topology, coordinates = disk_topology(radius, n_divisions)
    return core.simplicial_domain(topology, coordinates, radius)


def hexagonal_chamber_domain(radius: float, n_rings: int) -> core.SimplicialDomain:
    """The hexagonal chamber domain builds a regular equilateral simplicial domain of `radius` and `n_rings` rings."""
    topology, coordinates = hexagonal_chamber_topology(radius, n_rings)
    return core.simplicial_domain(topology, coordinates, radius)


def graded_ball_domain(
    radius: float,
    levels: int,
    n_layers: int,
    radial_power: float,
) -> core.SimplicialDomain:
    """The graded ball domain builds a radially graded three-dimensional icosahedral simplicial domain."""
    topology, coordinates = graded_ball_topology(radius, levels, n_layers, radial_power)
    return core.simplicial_domain(topology, coordinates, radius)


def nuclear_charge_density(
    vertices: core.Point,
    cells: core.Scalar,
    total_charge: float,
    core_sigma: float,
) -> core.Antiscalar:
    """The nuclear charge density is a compact Gaussian distribution centred at the origin whose
    sum equals `total_charge`."""
    radii = vertices.antinorm()                                               # Scalar+[N[0]]
    weights = (-radii.squared() / (2.0 * core_sigma * core_sigma)).exp() * cells  # Scalar+[N[0]]
    return ((total_charge / weights.sites.sum()) * weights).dual()            # Antiscalar-[N[0]]


def helium_shell_radii(radius: float, n_layers: int, radial_power: float) -> np.ndarray:
    """The shell radii list the concentric radial shells from the origin to the outer rim of the graded ball."""
    return np.concatenate(([0.0], radius * (np.arange(1, n_layers + 1) / n_layers) ** radial_power))


def shell_radial_profile(
    vertices: core.Point,
    vertex_weights: core.Scalar,
    probability: core.Scalar,
    shell_radii: np.ndarray,
) -> core.Scalar:
    """The radial profile sums vertex probability over each concentric radial shell."""
    radii = vertices.antinorm().batch()                                       # [V] Scalar+
    weighted = probability.batch() * vertex_weights.batch()                   # [V] Scalar+
    in_shell = (radii[None, :] - shell_radii[:, None]).abs() < 1e-2           # [n_shells, V]
    return where(in_shell, weighted[None, :], 0.0 * weighted[None, :]).sum(axis=-1)  # [n_shells] Scalar+


# --- math
def run_radiative_decay(
    n_frames_open: int,
    n_substeps_open: int,
    n_frames_closed: int,
    n_substeps_closed: int,
    n_divisions: int,
) -> RadiativeDecayRun:
    """The radiative-decay scenario checks closed-cavity energy conservation and compares
    open-boundary dipole emission damping of an excited `1s + 2p` atom against a one-way control."""
    domain = disk_domain(rad_radius, n_divisions)
    maxwell = core.maxwell_operators(domain)
    charge = -rad_charge

    nuclear_charge = nuclear_charge_density(domain.vertices, maxwell.cells, +rad_charge, rad_nucleus_sigma)  # Antiscalar-[V]
    nuclear_potential, _, _ = core.solve_electrostatic(maxwell, nuclear_charge)
    shells = core.identify_atomic_shells(domain, nuclear_potential, charge, rad_mass, 0.45, 16)

    a_1s, b_1s = core.embed_relativistic_mode(shells.mode_1s, 0.0)
    a_2px, b_2px = core.embed_relativistic_mode(shells.modes_2p[0], 0.0)
    a_2py, b_2py = core.embed_relativistic_mode(shells.modes_2p[1], 0.5 * np.pi)
    initial_spatial = (1.0 / np.sqrt(2.0)) * a_1s + 0.5 * a_2px + 0.5 * a_2py
    initial_temporal = (1.0 / np.sqrt(2.0)) * b_1s + 0.5 * b_2px + 0.5 * b_2py

    zero_edge = 0.0 * domain.hodge[1]                                         # Scalar+[E]
    ops_zero = core.electron_operators(domain, zero_edge, charge, rad_mass)
    potential_chain = domain.topology.vertex_average(MultiChain(nuclear_potential))
    zero_sponge = 0.0 * maxwell.electric_mass                                 # (Antiscalar- <- Scalar+)[E_interior <- E_interior]

    # Closed simplicial cavity with zero outer sponge verifies exact `E_electron + E_photon` trade.
    closed_electron_energies, closed_field_energies = [], []
    for spatial, temporal, vec_pot, elec_mom in core.evolve_radiative_atom(
        domain, maxwell, nuclear_potential, initial_spatial, initial_temporal, charge, rad_mass,
        rad_dt_closed, n_frames_closed, n_substeps_closed, n_rad_picard, True, zero_sponge,
    ):
        ops = core.electron_operators(domain, maxwell.edge_embed(vec_pot), charge, rad_mass)
        closed_electron_energies.append(core.electron_energy(ops, potential_chain, spatial, temporal, charge))
        e_elec, e_mag = core.maxwell_energies(maxwell, vec_pot, elec_mom)
        closed_field_energies.append(e_elec + e_mag)

    # Open outer-boundary electromagnetic sponge drives two-way `2p -> 1s` decay beside a flat one-way control.
    sponge = core.outer_sponge_weights(domain, maxwell, rad_sponge_radius, rad_sponge_strength)  # (Antiscalar- <- Scalar+)[E_interior <- E_interior]

    two_way_1s, two_way_2p, open_electron_energies, open_field_energies, sponge_powers, two_way_frames = [], [], [], [], [], []
    for spatial, temporal, vec_pot, elec_mom in core.evolve_radiative_atom(
        domain, maxwell, nuclear_potential, initial_spatial, initial_temporal, charge, rad_mass,
        rad_dt_open, n_frames_open, n_substeps_open, n_rad_picard, True, sponge,
    ):
        ops = core.electron_operators(domain, maxwell.edge_embed(vec_pot), charge, rad_mass)
        two_way_1s.append(core.mode_occupancy(ops_zero, shells.mode_1s, spatial, temporal))
        two_way_2p.append(
            core.mode_occupancy(ops_zero, shells.modes_2p[0], spatial, temporal)
            + core.mode_occupancy(ops_zero, shells.modes_2p[1], spatial, temporal)
        )
        open_electron_energies.append(core.electron_energy(ops, potential_chain, spatial, temporal, charge))
        e_elec, e_mag = core.maxwell_energies(maxwell, vec_pot, elec_mom)
        open_field_energies.append(e_elec + e_mag)
        electric_field = maxwell.electric_mass.solve(elec_mom)                # Scalar+[E_interior]
        sponge_powers.append((electric_field & sponge(electric_field)).sites.sum())
        two_way_frames.append((
            core.electron_probability_density(domain, spatial, temporal),
            core.magnetic_xy_component(domain, maxwell, vec_pot),
            core.electron_centroid(domain, spatial, temporal),
        ))

    one_way_2p, one_way_frames = [], []
    for spatial, temporal, vec_pot, _ in core.evolve_radiative_atom(
        domain, maxwell, nuclear_potential, initial_spatial, initial_temporal, charge, rad_mass,
        rad_dt_open, n_frames_open, n_substeps_open, n_rad_picard, False, sponge,
    ):
        one_way_2p.append(
            core.mode_occupancy(ops_zero, shells.modes_2p[0], spatial, temporal)
            + core.mode_occupancy(ops_zero, shells.modes_2p[1], spatial, temporal)
        )
        one_way_frames.append((
            core.electron_probability_density(domain, spatial, temporal),
            core.magnetic_xy_component(domain, maxwell, vec_pot),
            core.electron_centroid(domain, spatial, temporal),
        ))

    return RadiativeDecayRun(
        domain=domain,
        maxwell=maxwell,
        shells=shells,
        times_closed=np.linspace(0.0, (n_frames_closed - 1) * rad_dt_closed, n_frames_closed),
        e_elec_closed=stack(closed_electron_energies),
        e_em_closed=stack(closed_field_energies),
        times_open=np.linspace(0.0, (n_frames_open - 1) * rad_dt_open, n_frames_open),
        p1s_two_way=stack(two_way_1s),
        p2p_two_way=stack(two_way_2p),
        p2p_one_way=stack(one_way_2p),
        e_elec_open=stack(open_electron_energies),
        e_em_open=stack(open_field_energies),
        sponge_power=stack(sponge_powers),
        two_way_frames=two_way_frames,
        one_way_frames=one_way_frames,
    )


def run_moller_scattering(
    n_frames: int,
    n_substeps: int,
    n_rings: int,
) -> MollerScatteringRun:
    """The scattering scenario compares mutually coupled retarded scattering of two relativistic
    electron pulses across like-charge repulsion, opposite-charge attraction, and uncoupled flight."""
    domain = hexagonal_chamber_domain(scat_radius, n_rings)
    maxwell = core.maxwell_operators(domain)

    zero_edge = 0.0 * domain.hodge[1]                                         # Scalar+[E]
    ops_free = core.electron_operators(domain, zero_edge, 0.0, scat_mass)
    center_1 = (-scat_start_x) * core.mv.x.dual() + (+scat_impact_half) * core.mv.y.dual()  # [] Point-
    center_2 = (+scat_start_x) * core.mv.x.dual() + (-scat_impact_half) * core.mv.y.dual()  # [] Point-
    momentum_1 = (+scat_momentum) * core.mv.x                                 # [] Plane+
    momentum_2 = (-scat_momentum) * core.mv.x                                 # [] Plane+
    e1a_0, e1b_0 = core.gaussian_electron(domain, ops_free, center_1, momentum_1, scat_sigma, scat_mass)
    e2a_0, e2b_0 = core.gaussian_electron(domain, ops_free, center_2, momentum_2, scat_sigma, scat_mass)

    phi_zero = 0.0 * domain.hodge[0]                                          # Scalar+[V]
    e_zero = 0.0 * maxwell.edge_select(domain.hodge[1])                       # Scalar+[E_interior]

    def run_case(charge_1: float, charge_2: float, record_frames: bool):
        r1_list, r2_list, gauss_list, norm_drift_list, frames = [], [], [], [], []
        for e1a, e1b, e2a, e2b, pot_1, mom_1, pot_2, mom_2 in core.evolve_two_electrons(
            domain, maxwell, phi_zero, phi_zero, e_zero, e_zero,
            e1a_0, e1b_0, e2a_0, e2b_0, charge_1, charge_2, scat_mass,
            scat_dt, n_frames, n_substeps, n_scat_picard,
        ):
            ops_1 = core.electron_operators(domain, maxwell.edge_embed(pot_2), charge_1, scat_mass)
            ops_2 = core.electron_operators(domain, maxwell.edge_embed(pot_1), charge_2, scat_mass)
            centroid_1 = core.electron_centroid(domain, e1a, e1b)             # [] Point-
            centroid_2 = core.electron_centroid(domain, e2a, e2b)             # [] Point-
            r1_list.append(centroid_1)
            r2_list.append(centroid_2)
            rho_1 = core.electron_charge_density(domain, ops_1, e1a, e1b, charge_1)  # Antiscalar-[V]
            rho_2 = core.electron_charge_density(domain, ops_2, e2a, e2b, charge_2)  # Antiscalar-[V]
            gauss_1 = core.gauss_residual(maxwell, mom_1, rho_1).antinorm().batch().max()  # [] Scalar+
            gauss_2 = core.gauss_residual(maxwell, mom_2, rho_2).antinorm().batch().max()  # [] Scalar+
            gauss_list.append(where(gauss_1 > gauss_2, gauss_1, gauss_2))
            drift_1 = (core.electron_norm_squared(ops_1, e1a, e1b) - 1.0).abs()  # [] Scalar+
            drift_2 = (core.electron_norm_squared(ops_2, e2a, e2b) - 1.0).abs()  # [] Scalar+
            norm_drift_list.append(where(drift_1 > drift_2, drift_1, drift_2))
            if record_frames:
                frames.append((
                    core.electron_probability_density(domain, e1a, e1b),
                    core.electron_probability_density(domain, e2a, e2b),
                    core.magnetic_xy_component(domain, maxwell, pot_1 + pot_2),
                    centroid_1,
                    centroid_2,
                ))
        r1_all = stack(r1_list)                                               # [n_frames] Point-
        r2_all = stack(r2_list)                                               # [n_frames] Point-
        # Measure outgoing deflection angle over the post-encounter segment via `arcsin` of the unit displacement's y-component.
        i_end = max(len(r1_list) - 1, 1)
        i_prev = max(i_end - max(len(r1_list) // 7, 1), 0)
        delta = r1_all[i_end] - r1_all[i_prev]                                # [] Point-
        sin_theta = (core.mv.y & delta) / delta.antinorm()                    # [] Scalar+
        theta_deg = sin_theta.arcsin() * (180.0 / np.pi)                      # [] Scalar+
        return r1_all, r2_all, stack(gauss_list), stack(norm_drift_list), theta_deg, frames

    free_r1, _, gauss_free, _, theta_free, _ = run_case(0.0, 0.0, record_frames=False)
    repel_r1, repel_r2, gauss_repel, drift_repel, theta_repel, repel_frames = run_case(
        -scat_charge, -scat_charge, record_frames=True,
    )
    attract_r1, attract_r2, gauss_attract, drift_attract, theta_attract, attract_frames = run_case(
        -scat_charge, +scat_charge, record_frames=True,
    )

    return MollerScatteringRun(
        domain=domain,
        maxwell=maxwell,
        times=np.linspace(0.0, (n_frames - 1) * scat_dt, n_frames),
        free_centroids_1=free_r1,
        repel_centroids_1=repel_r1,
        repel_centroids_2=repel_r2,
        attract_centroids_1=attract_r1,
        attract_centroids_2=attract_r2,
        gauss_free=gauss_free,
        gauss_repel=gauss_repel,
        gauss_attract=gauss_attract,
        norm_drift_repel=drift_repel,
        norm_drift_attract=drift_attract,
        theta_free=theta_free,
        theta_repel=theta_repel,
        theta_attract=theta_attract,
        repel_frames=repel_frames,
        attract_frames=attract_frames,
    )


def run_helium_screening_and_dynamics(
    n_frames: int,
    n_substeps: int,
    n_layers: int,
    n_hartree_iters: int,
) -> HeliumDynamicsRun:
    """The helium scenario computes self-consistent three-dimensional Hartree–Maxwell orbital
    screening and compares correlated recoil of a second electron driven by a kicked first electron
    against an unscreened, uncoupled control."""
    domain = graded_ball_domain(he_radius, he_levels, n_layers, he_radial_power)
    maxwell = core.maxwell_operators(domain)

    e_he = float(np.sqrt(4.0 * np.pi * he_alpha_em))
    charge_e = -e_he
    nuclear_charge = nuclear_charge_density(domain.vertices, maxwell.cells, +2.0 * e_he, he_nucleus_sigma)  # Antiscalar-[V]
    nuclear_potential, _, _ = core.solve_electrostatic(maxwell, nuclear_charge)

    hartree = core.solve_helium_hartree(
        domain, maxwell, nuclear_potential, charge_e, he_mass,
        0.72, 8, n_hartree_iters, he_hartree_mixing,
    )

    # Radial shell-binned probability profiles P(r) for unscreened He+ and screened ^4He.
    shell_radii = helium_shell_radii(he_radius, n_layers, he_radial_power)
    shell_prob_unscreened = shell_radial_profile(domain.vertices, domain.hodge[0], hartree.probability_unscreened, shell_radii)
    shell_prob_screened = shell_radial_profile(domain.vertices, domain.hodge[0], hartree.probability_screened, shell_radii)

    # Live two-way coupled 3D ^4He: kick Electron 1 along +x while Electron 2 starts at rest in 1s.
    kick = he_kick_momentum * core.mv.x                                       # [] Plane+
    e1a_0, e1b_0 = core.apply_momentum_kick(domain, hartree.spatial_half, hartree.temporal_half, kick)
    e2a_0, e2b_0 = hartree.spatial_half, hartree.temporal_half
    equilibrium_potential = nuclear_potential + hartree.potential_other       # Scalar+[V]
    equilibrium_chain = domain.topology.vertex_average(MultiChain(equilibrium_potential))
    e_other, pi_other = hartree.electric_field_other, hartree.electric_momentum_other  # Scalar+[E_interior], Antiscalar-[E_interior]

    coupled_x1, coupled_x2, coupled_e1, coupled_e2, coupled_e12, coupled_etot, coupled_gauss = [], [], [], [], [], [], []
    coupled_frames = []
    for e1a, e1b, e2a, e2b, pot_1, mom_1, pot_2, mom_2 in core.evolve_two_electrons(
        domain, maxwell, equilibrium_potential, equilibrium_potential, e_other, e_other,
        e1a_0, e1b_0, e2a_0, e2b_0, charge_e, charge_e, he_mass,
        he_dt, n_frames, n_substeps, n_he_picard,
    ):
        ops_1 = core.electron_operators(domain, maxwell.edge_embed(pot_2), charge_e, he_mass)
        ops_2 = core.electron_operators(domain, maxwell.edge_embed(pot_1), charge_e, he_mass)
        centroid_1 = core.electron_centroid(domain, e1a, e1b)                 # [] Point-
        centroid_2 = core.electron_centroid(domain, e2a, e2b)                 # [] Point-
        coupled_x1.append(core.mv.x & centroid_1)
        coupled_x2.append(core.mv.x & centroid_2)
        energy_1 = core.electron_energy(ops_1, equilibrium_chain, e1a, e1b, charge_e)  # [] Scalar+
        energy_2 = core.electron_energy(ops_2, equilibrium_chain, e2a, e2b, charge_e)  # [] Scalar+
        energy_12 = core.mutual_maxwell_energy(maxwell, pot_1, mom_1 - pi_other, pot_2, mom_2 - pi_other)  # [] Scalar+
        coupled_e1.append(energy_1)
        coupled_e2.append(energy_2)
        coupled_e12.append(energy_12)
        coupled_etot.append(energy_1 + energy_2 + energy_12)
        rho_1 = core.electron_charge_density(domain, ops_1, e1a, e1b, charge_e)  # Antiscalar-[V]
        rho_2 = core.electron_charge_density(domain, ops_2, e2a, e2b, charge_e)  # Antiscalar-[V]
        gauss_1 = core.gauss_residual(maxwell, mom_1, rho_1).antinorm().batch().max()  # [] Scalar+
        gauss_2 = core.gauss_residual(maxwell, mom_2, rho_2).antinorm().batch().max()  # [] Scalar+
        coupled_gauss.append(where(gauss_1 > gauss_2, gauss_1, gauss_2))
        u_e1, u_b1 = core.field_energy_densities(domain, maxwell, pot_1, mom_1 - pi_other)
        u_e2, u_b2 = core.field_energy_densities(domain, maxwell, pot_2, mom_2 - pi_other)
        coupled_frames.append((
            core.electron_probability_density(domain, e1a, e1b),
            core.electron_probability_density(domain, e2a, e2b),
            u_e1 + u_b1 + u_e2 + u_b2,
            centroid_1,
            centroid_2,
        ))

    # Unscreened, uncoupled control (q_ee = 0): bare Z = +2 nuclear well with identical kick on Electron 1.
    unscreened_spatial, unscreened_temporal = core.embed_relativistic_mode(hartree.mode_unscreened, 0.0)
    u1a, u1b = core.apply_momentum_kick(domain, unscreened_spatial, unscreened_temporal, kick)
    u2a, u2b = unscreened_spatial, unscreened_temporal
    zero_edge = 0.0 * domain.hodge[1]                                         # Scalar+[E]
    ops_bare = core.electron_operators(domain, zero_edge, charge_e, he_mass)
    nuclear_chain = domain.topology.vertex_average(MultiChain(nuclear_potential))
    zero_vertex = 0.0 * domain.hodge[0]                                       # Scalar+[V]
    step = he_dt / n_substeps
    uncoupled_x2, uncoupled_frames = [], []
    for frame_idx in range(n_frames):
        if frame_idx > 0:
            for _ in range(n_substeps):
                u1a, u1b, _ = core.midpoint_electron_step(domain, ops_bare, nuclear_chain, u1a, u1b, charge_e, step, n_he_picard)
                u2a, u2b, _ = core.midpoint_electron_step(domain, ops_bare, nuclear_chain, u2a, u2b, charge_e, step, n_he_picard)
        uc1 = core.electron_centroid(domain, u1a, u1b)                        # [] Point-
        uc2 = core.electron_centroid(domain, u2a, u2b)                        # [] Point-
        uncoupled_x2.append(core.mv.x & uc2)
        uncoupled_frames.append((
            core.electron_probability_density(domain, u1a, u1b),
            core.electron_probability_density(domain, u2a, u2b),
            zero_vertex,
            uc1,
            uc2,
        ))

    return HeliumDynamicsRun(
        domain=domain,
        maxwell=maxwell,
        hartree=hartree,
        shell_radii=shell_radii,
        shell_prob_unscreened=shell_prob_unscreened,
        shell_prob_screened=shell_prob_screened,
        times=np.linspace(0.0, (n_frames - 1) * he_dt, n_frames),
        x1_coupled=stack(coupled_x1),
        x2_coupled=stack(coupled_x2),
        x2_uncoupled=stack(uncoupled_x2),
        e1_coupled=stack(coupled_e1),
        e2_coupled=stack(coupled_e2),
        e12_coupled=stack(coupled_e12),
        e_total_coupled=stack(coupled_etot),
        gauss_coupled=stack(coupled_gauss),
        coupled_frames=coupled_frames,
        uncoupled_frames=uncoupled_frames,
    )


def main() -> None:
    """Runs all three two-way QED scenarios, writes all three animations and the four-panel
    diagnostic figure to `plots/`, and checks every physical invariant."""
    from examples.standard_model.two_way_qed import render
    from examples.util.animation import save_animation, save_figure

    radiative = run_radiative_decay(
        n_rad_frames_open, n_rad_substeps_open, n_rad_frames_closed, n_rad_substeps_closed, n_rad_divisions,
    )
    save_animation(
        render.render_radiative_decay_frames(
            radiative.domain,
            radiative.two_way_frames,
            radiative.one_way_frames,
            rad_sponge_radius,
        ),
        "particles_two_way_qed_radiative_decay",
        duration_ms=frame_duration_ms,
        colors=n_animation_colours,
    )

    scattering = run_moller_scattering(n_scat_frames, n_scat_substeps, n_scat_rings)
    save_animation(
        render.render_moller_scattering_frames(
            scattering.domain,
            scattering.repel_frames,
            scattering.attract_frames,
            scat_impact_half,
        ),
        "particles_two_way_qed_moller_scattering",
        duration_ms=frame_duration_ms,
        colors=n_animation_colours,
    )

    helium = run_helium_screening_and_dynamics(n_he_frames, n_he_substeps, n_he_layers, n_he_hartree_iters)
    save_animation(
        render.render_helium_frames(
            helium.domain,
            helium.coupled_frames,
            helium.uncoupled_frames,
        ),
        "particles_two_way_qed_helium_screening",
        duration_ms=frame_duration_ms,
        colors=n_animation_colours,
    )

    fig = render.diagnostics_figure(
        rad_times_open=radiative.times_open,
        p2p_two_way=radiative.p2p_two_way,
        p1s_two_way=radiative.p1s_two_way,
        p2p_one_way=radiative.p2p_one_way,
        rad_times_closed=radiative.times_closed,
        e_elec_closed=radiative.e_elec_closed,
        e_em_closed=radiative.e_em_closed,
        scat_times=scattering.times,
        free_centroids=scattering.free_centroids_1,
        repel_centroids=scattering.repel_centroids_1,
        attract_centroids=scattering.attract_centroids_1,
        theta_repel=scattering.theta_repel,
        theta_attract=scattering.theta_attract,
        gauss_repel=scattering.gauss_repel,
        gauss_attract=scattering.gauss_attract,
        shell_radii=helium.shell_radii,
        shell_prob_unscreened=helium.shell_prob_unscreened,
        shell_prob_screened=helium.shell_prob_screened,
        rms_unscreened=helium.hartree.rms_radius_unscreened,
        rms_screened=helium.hartree.rms_radius_screened,
        effective_charge=helium.hartree.effective_charge,
        he_times=helium.times,
        x1_coupled=helium.x1_coupled,
        x2_coupled=helium.x2_coupled,
        x2_uncoupled=helium.x2_uncoupled,
        e2_coupled=helium.e2_coupled,
        e12_coupled=helium.e12_coupled,
        e_total_coupled=helium.e_total_coupled,
    )
    save_figure(fig, "particles_two_way_qed_diagnostics")

    # checks
    # 1. Dipole emission damping: closed-box energy conservation and open-box 2p -> 1s decay beside a flat control.
    e_total_closed = radiative.e_elec_closed + radiative.e_em_closed          # [n_rad_frames_closed] Scalar+
    assert (e_total_closed - e_total_closed[0]).abs().max() < 1e-4
    assert radiative.e_em_closed.max() > 0.03
    assert radiative.p2p_two_way[-1] < 0.25
    assert radiative.p1s_two_way[-1] > 0.72
    assert (radiative.p2p_one_way - radiative.p2p_one_way[0]).abs().max() < 1e-11

    # 2. Two-electron retarded scattering: opposite-sign deflections, discrete Gauss's law, and norm conservation.
    assert scattering.theta_repel > 10.0
    assert scattering.theta_attract < -10.0
    assert scattering.theta_free.abs() < 5.0
    assert scattering.gauss_repel.max() < 1e-13
    assert scattering.gauss_attract.max() < 1e-13
    assert scattering.norm_drift_repel.max() < 1e-12
    assert scattering.norm_drift_attract.max() < 1e-12

    # 3. 3D ^4He Hartree–Maxwell screening and live correlated energy exchange.
    assert helium.hartree.rms_radius_screened > helium.hartree.rms_radius_unscreened * 1.15
    assert helium.hartree.energy_screened > helium.hartree.energy_unscreened + 0.05
    assert 1.45 < helium.hartree.effective_charge < 1.80
    assert helium.x2_coupled.min() < -0.10
    assert (helium.x2_uncoupled - helium.x2_uncoupled[0]).abs().max() < 1e-3
    assert (helium.e2_coupled - helium.e2_coupled[0]).max() > 0.002
    assert (helium.e_total_coupled - helium.e_total_coupled[0]).abs().max() < 1e-4
    assert helium.gauss_coupled.max() < 1e-13


if __name__ == "__main__":
    main()
