"""This module simulates live `^1H` and `^4He` Skyrmion atoms on a focused closed three-sphere.

Running this module computes `1s / 2p / 2s` bound shells and finite-nuclear-size shifts `E(2s) - E(2p)` across four `B = 1` proton Skyrmion radii, evolves a neutral `^4He` hollow cubic alpha atom (`Q_alpha + Q_core + Q_valence == 0`) with an orbiting `1s + 2p` electron emitting live spacetime photon fields, and writes a diagnostic figure and volumetric three-sphere animation to `plots/`.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from examples.standard_model.atoms import core, numerical
from numga import stack
from numga.chains import MultiChain

n_axis = 5
focus = 0.30
radius = 4.0
electron_mass = 2.75
alpha_em = 0.65
proton_core_scales = (0.05, 0.08, 0.11, 0.14)
alpha_core_scale = 0.22
n_frames = 96
n_substeps = 12
n_picard = 14
n_orbits = 1.0
frame_duration_ms = 40

# Re-export the rational-map nuclear ansatz and contained eigensolver for the notebooks.
skyrmion_field = core.skyrmion_field
solve_chain_eigh = numerical.solve_chain_eigh


class HydrogenSweep(NamedTuple):
    """Bound-shell energies, charge radii, and reference proton across a sweep of `B = 1` core scales."""

    core_scales: core.Scalar
    r_rms: core.Scalar
    e_1s: core.Scalar
    e_2p: core.Scalar
    e_2p_split: core.Scalar
    e_2s: core.Scalar
    r_1s: core.Scalar
    r_2p: core.Scalar
    r_2s: core.Scalar
    proton_ref: core.Chiral
    shells_ref: numerical.HydrogenicShells


class HeliumAtom(NamedTuple):
    """Neutral `^4He` Skyrmion core, screened `1s` core electron, and orbiting `1s + 2p` valence initial state."""

    skyrmion: core.Chiral
    winding: core.Scalar
    hollow_ratio: core.Scalar
    e_core_1s: core.Scalar
    rho_alpha: core.Antiscalar
    rho_core: core.Antiscalar
    rho_ion: core.Antiscalar
    phi_ion: core.Scalar
    shells: numerical.HydrogenicShells
    a_init: MultiChain
    b_init: MultiChain
    net_charge: core.Scalar
    beat_period: core.Scalar
    e_charge: float
    q_e: float
    ops_zero: core.ElectronOperators


class DipoleEmission(NamedTuple):
    """Emitted photon energies, Gauss and Noether conservation residuals, dipole trajectory, and per-frame fields."""

    times: core.Scalar
    dt_frame: core.Scalar
    e_mag: core.Scalar
    e_elec_dyn: core.Scalar
    gauss_residuals: core.Scalar
    continuity_residuals: core.Scalar
    dipoles: core.Scalar
    frame_fields: list[tuple[core.Scalar, core.Scalar, core.Scalar]]


def build_atom_domain(
    n_axis_count: int,
    focus_scale: float,
    sphere_radius: float,
) -> tuple[core.AtomDomain, core.MaxwellOperators]:
    """The domain setup constructs an octahedrally symmetric focused three-sphere topology and its spacetime Maxwell operators."""
    domain = core.symmetric_sphere_domain(n_axis_count, focus_scale, sphere_radius)
    maxwell = core.maxwell_operators(domain)
    return domain, maxwell


def run_hydrogen_fns_sweep(
    domain: core.AtomDomain,
    maxwell: core.MaxwellOperators,
    core_scales: tuple[float, ...],
    mass: float,
    coupling_alpha: float,
) -> HydrogenSweep:
    """The proton core-scale sweep computes bound shell energies, charge radii, and finite-nuclear-size shifts `E(2s) - E(2p)` across `B = 1` Skyrmion radii."""
    e_charge = float(np.sqrt(4.0 * np.pi * coupling_alpha))
    q_e = -e_charge
    r_rms_list, e_1s_list, e_2p_list, e_2p_split_list, e_2s_list = [], [], [], [], []
    r_1s_list, r_2p_list, r_2s_list = [], [], []
    protons, shell_sets = [], []

    for core_scale in core_scales:
        proton = core.skyrmion_field(domain, 1, core_scale)                   # Chiral+[V]
        _, _, rho_nuc = core.proton_charge_density(domain, proton, e_charge)
        phi_nuc = core.solve_nuclear_potential(domain, maxwell, rho_nuc)      # Scalar+[V]
        shells = core.identify_hydrogenic_shells(domain, phi_nuc, q_e, mass, 0.90, 0.97, 8, 22)
        triplet = shells.e_2p_triplet                                         # [3] Scalar+
        r_rms_list.append(core.nuclear_rms_radius(domain, rho_nuc))
        e_1s_list.append(shells.e_1s)
        e_2p_list.append(shells.e_2p)
        e_2p_split_list.append(triplet.max() - triplet.min())
        e_2s_list.append(shells.e_2s)
        r_1s_list.append(shells.r_1s)
        r_2p_list.append(shells.r_2p)
        r_2s_list.append(shells.r_2s)
        protons.append(proton)
        shell_sets.append(shells)

    ref_idx = min(1, len(core_scales) - 1)
    return HydrogenSweep(
        core_scales=core.mv.scalar(np.asarray(core_scales, dtype=float)[:, None]),
        r_rms=stack(r_rms_list),
        e_1s=stack(e_1s_list),
        e_2p=stack(e_2p_list),
        e_2p_split=stack(e_2p_split_list),
        e_2s=stack(e_2s_list),
        r_1s=stack(r_1s_list),
        r_2p=stack(r_2p_list),
        r_2s=stack(r_2s_list),
        proton_ref=protons[ref_idx],
        shells_ref=shell_sets[ref_idx],
    )


def prepare_helium_atom(
    domain: core.AtomDomain,
    maxwell: core.MaxwellOperators,
    core_scale: float,
    mass: float,
    coupling_alpha: float,
) -> HeliumAtom:
    """A neutral `^4He` Skyrmion atom pairs a hollow cubic `B = 4` alpha core (`+2 e`) with a stationary `1s` core electron (`-e`) and an orbiting `1s + 2p` valence electron (`-e`) so total charge vanishes on the closed three-sphere."""
    e_charge = float(np.sqrt(4.0 * np.pi * coupling_alpha))
    q_e = -e_charge
    skyrmion = core.skyrmion_field(domain, 4, core_scale)                     # Chiral+[V]
    winding = core.skyrmion_winding(domain, skyrmion)                         # [] Scalar+
    baryon_vert = core.baryon_vertex_density(domain, skyrmion).batch()        # [V] Scalar+
    hollow_ratio = baryon_vert[domain.north_index] / baryon_vert.max()        # [] Scalar+

    rho_alpha = core.alpha_charge_density(domain, skyrmion, e_charge)         # Antiscalar-[V]
    phi_alpha = core.solve_nuclear_potential(domain, maxwell, rho_alpha)      # Scalar+[V]

    # Solve the deeply bound inner 1s core electron screening half of the alpha nuclear charge.
    ev_c, modes_c = core.bound_electron_modes(domain, phi_alpha, q_e, mass, 0.72, 6)
    e_core_1s, psi_core = numerical.classify_core_shell(domain, ev_c, modes_c, mass)
    a_core, b_core = core.embed_relativistic_mode(psi_core, 0.0)

    zero_edge = core.mv.scalar(np.zeros((domain.n_elements[1], 1))).field()   # Scalar+[E]
    ops_zero = core.electron_operators(domain, zero_edge, q_e, mass)
    rho_core = core.electron_charge_density(domain, ops_zero, a_core, b_core, q_e)   # Antiscalar-[V]
    rho_ion = rho_alpha + rho_core                                            # Antiscalar-[V]

    # Solve valence hydrogenic shells in the screened He+ core well and form the orbiting dipole state.
    phi_ion = core.solve_nuclear_potential(domain, maxwell, rho_ion)          # Scalar+[V]
    shells = core.identify_hydrogenic_shells(domain, phi_ion, q_e, mass, 0.90, 0.97, 8, 22)
    a_init, b_init = core.orbiting_dipole_superposition(shells.psi_1s, shells.psi_2p)
    rho_val0 = core.electron_charge_density(domain, ops_zero, a_init, b_init, q_e)   # Antiscalar-[V]
    net_charge = (rho_ion + rho_val0).dual_inverse().sites.sum()              # [] Scalar+
    beat_period = (2.0 * np.pi) / (shells.e_2p - shells.e_1s)                 # [] Scalar+

    return HeliumAtom(
        skyrmion=skyrmion,
        winding=winding,
        hollow_ratio=hollow_ratio,
        e_core_1s=e_core_1s,
        rho_alpha=rho_alpha,
        rho_core=rho_core,
        rho_ion=rho_ion,
        phi_ion=phi_ion,
        shells=shells,
        a_init=a_init,
        b_init=b_init,
        net_charge=net_charge,
        beat_period=beat_period,
        e_charge=e_charge,
        q_e=q_e,
        ops_zero=ops_zero,
    )


def run_dipole_emission(
    domain: core.AtomDomain,
    maxwell: core.MaxwellOperators,
    atom: HeliumAtom,
    mass: float,
    n_frame_count: int,
    n_substep_count: int,
    n_picard_iters: int,
    orbit_count: float,
) -> DipoleEmission:
    """Coupled evolution records emitted electromagnetic energies, Gauss and charge-continuity residuals, dipole moments, and per-frame three-sphere vertex fields across `orbit_count` dipole beat cycles."""
    ops_zero = atom.ops_zero
    rho_ion = atom.rho_ion                                                    # Antiscalar-[V]
    phi_ion = atom.phi_ion                                                    # Scalar+[V]
    q_e = atom.q_e

    # Set the frame step so `n_frame_count` spans `orbit_count` full 1s-2p dipole orbits inside Maxwell CFL.
    total_time = orbit_count * atom.beat_period                               # [] Scalar+
    dt_frame = total_time / max(n_frame_count - 1, 1)                         # [] Scalar+

    times = core.mv.scalar(np.linspace(0.0, 1.0, n_frame_count)[:, None]) * total_time   # [n_frame_count] Scalar+
    states = list(
        core.evolve_coupled_atom(
            domain,
            maxwell,
            phi_ion,
            rho_ion,
            atom.a_init,
            atom.b_init,
            q_e,
            mass,
            dt_frame,
            n_frame_count,
            n_substep_count,
            n_picard_iters,
        )
    )
    rho_series = [core.electron_charge_density(domain, ops_zero, a_st, b_st, q_e) for a_st, b_st, _, _ in states]
    pi_series = [pi_ed for _, _, _, pi_ed in states]
    cont_list = [core.mv.scalar([0.0])] + [
        (((rho_cur - rho_prev) + (domain.topology.d[0].adjugate() * (pi_cur - pi_prev))) / dt_frame)
        .dual_inverse().abs().batch().max()
        for (rho_prev, pi_prev), (rho_cur, pi_cur) in zip(zip(rho_series[:-1], pi_series[:-1]), zip(rho_series[1:], pi_series[1:]))
    ]

    e_mag_list, e_dyn_list, gauss_list, dip_list, frame_fields = [], [], [], [], []
    for (a_st, b_st, a_ed, pi_ed), rho_e in zip(states, rho_series):
        rho_tot = rho_ion + rho_e                                             # Antiscalar-[V]
        gauss_list.append(core.gauss_residual(domain, pi_ed, rho_tot).dual_inverse().abs().batch().max())
        _, e_mag = core.maxwell_energies(maxwell, a_ed, pi_ed)
        # Helmholtz split: subtract the instantaneous Coulomb field to isolate transverse electric fields.
        _, _, e_long = core.solve_electrostatic(domain, maxwell, rho_tot)
        e_edge = maxwell.electric_mass.solve(pi_ed)                           # Scalar+[E]
        e_trans = e_edge - e_long                                             # Scalar+[E]
        e_dyn = (e_trans & maxwell.electric_mass(e_trans)).sites.sum() / 2    # [] Scalar+
        dip_list.append(core.electron_dipole_moment(domain, ops_zero, a_st, b_st, q_e))
        elec_vert = core.electron_probability_density(domain, a_st, b_st)     # Scalar+[V]
        u_e_vert, u_b_vert = core.photon_energy_densities(domain, maxwell, a_ed, pi_ed, e_long)
        e_mag_list.append(e_mag)
        e_dyn_list.append(e_dyn)
        frame_fields.append((elec_vert, u_e_vert, u_b_vert))

    return DipoleEmission(
        times=times,
        dt_frame=dt_frame,
        e_mag=stack(e_mag_list),
        e_elec_dyn=stack(e_dyn_list),
        gauss_residuals=stack(gauss_list),
        continuity_residuals=stack(cont_list),
        dipoles=stack(dip_list),
        frame_fields=frame_fields,
    )


def main() -> None:
    """This entry point runs both atomic benchmarks, writes the verification figure and volumetric three-sphere animation to `plots/`, and checks the physical invariants."""
    from examples.standard_model.atoms import render
    from examples.util.animation import save_animation, save_figure

    domain, maxwell = build_atom_domain(n_axis, focus, radius)
    fns = run_hydrogen_fns_sweep(domain, maxwell, proton_core_scales, electron_mass, alpha_em)
    atom = prepare_helium_atom(domain, maxwell, alpha_core_scale, electron_mass, alpha_em)
    emission = run_dipole_emission(domain, maxwell, atom, electron_mass, n_frames, n_substeps, n_picard, n_orbits)

    fig = render.physics_tests_figure(
        electron_mass, fns.r_rms, fns.e_1s, fns.e_2p, fns.e_2s,
        emission.times, emission.e_mag, emission.e_elec_dyn, emission.gauss_residuals, emission.continuity_residuals,
    )
    save_figure(fig, "atoms_physics_tests")

    frames = list(render.render_atom_frames(domain, atom.skyrmion, emission.frame_fields))
    save_animation(frames, "atoms_atom", duration_ms=frame_duration_ms)

    # checks
    shifts = fns.e_2s - fns.e_2p                                              # [4] Scalar+
    assert np.all(fns.e_1s < fns.e_2p) and np.all(fns.e_2p < fns.e_2s)
    assert np.all(fns.e_2s < electron_mass)
    assert fns.e_2p_split.max() < 1e-12
    assert np.all(shifts > 0)
    assert np.all(shifts[1:] > shifts[:-1])
    assert (atom.winding - 4).abs() < 1e-9
    assert atom.hollow_ratio < 0.05
    assert atom.net_charge.abs() < 1e-12
    assert emission.gauss_residuals.max() < 1e-12
    assert emission.continuity_residuals.max() < 1e-12
    assert emission.e_mag.max() > 1e-4


if __name__ == "__main__":
    main()
