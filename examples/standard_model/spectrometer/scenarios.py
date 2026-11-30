"""Scenarios and entry point run the fourteen-dimensional magnetic spectrometer and verify its invariants.

The magnetic field, localized weak barrier, and localized gluon barrier act as static applied background fields
on the planar simplicial chamber. Charged fermions evolve in the first and third runs under the Higgs mass
operator `fermion_mass * charged_higgs` coupling left-handed and right-handed halves while keeping the neutrino
massless; the second run uses zero mass so left-handed and right-handed states stay separate in flight. On this
two-dimensional chamber, left and right label even and odd grades in the ten internal directions, while spatial
mirror reflection is shown in `electroweak_higgs`.

Running `main()` writes four outputs to the workspace's shared `plots/` directory. `spectrometer_spectrometer.gif`
animates all three magnetic chamber runs side by side, showing the four fermions fanning out along their charge
ratios, the left-handed down quark turning into an up quark across the weak barrier while the right-handed one
continues unchanged, and the red up quark rotating to green across the gluon barrier along its unchanged magnetic
arc beside an unaffected electron. `spectrometer_diagnostics.png` plots the sixteen-fermion charge spectrum,
internal rotation invariants, measured magnetic curvatures, weak flavour conversion, colour rotation, and
symplectic conservation. `particles_14d_bivector_atlas.png` and `particles_14d_sectors_and_slices.png` draw the
bivector atlas and sector map of the fourteen-dimensional algebra.
"""

from __future__ import annotations

import gc
from collections.abc import Iterable
from typing import NamedTuple

import jax
import numpy as np

from examples.standard_model.spectrometer import core
from numga import stack

# Planar magnetic chamber dimensions and simplicial resolution.
n_x = 49
n_y = 37
length_x = 12.6
length_y = 9.4

# Shared fermion packet launch, uniform magnetic field, and localized barrier geometry.
launch_x = 1.6
launch_y = 0.0
barrier_center_x = 4.0
barrier_width_x = 0.76
magnetic_strength = 0.50
fermion_mass = 0.40
momentum_x = 2.65
packet_width = 0.78

# Smooth 25 fps leapfrog time-stepping parameters (56 frames x 3 substeps = 165 steps).
time_step = 0.048
n_frames = 56
n_substeps = 3
n_animation_colours = 224

# Barrier strengths calibrated to the discrete group velocity for full pi (W_L) and pi/2 (G_rg) flips.
weak_barrier_area = np.pi * 0.895
gluon_barrier_area = 0.5 * np.pi * 0.84

# Compact parameters for responsive notebook execution.
notebook_n_x = 41
notebook_n_y = 31
notebook_n_frames = 88
notebook_n_substeps = 2
notebook_time_step = 0.046

# Setup and JAX-lowering plumbing re-exported for the notebook.
planar_chamber = core.planar_chamber
lower_chain_map = core.lower_chain_map


class SpectrometerResults(NamedTuple):
    """Measured algebraic and dynamical observables across all three 14D spectrometer experiments."""
    spec_res: core.Scalar
    invariants: core.AlgebraicInvariants
    conjugation: core.ConjugationInvariants
    intersection: core.IntersectionResult
    z6: core.Z6Kernel
    mixing: core.ElectroweakMixing
    chirality: core.ChiralityLock
    max_bh_res: core.Scalar
    kg_residual: core.Scalar
    fan_right_max: tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]
    gluon_u_right_max: core.SpaceScalar
    ratios: tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]
    symp_drift: core.Scalar
    weak_dl_pu_end: core.SpaceScalar
    weak_dr_pu_max: core.SpaceScalar
    weak_dr_pd_min: core.SpaceScalar
    weak_hook_y: core.SpaceScalar
    weak_dl_y_end: core.SpaceScalar
    weak_dr_y_end: core.SpaceScalar
    gluon_u_pg_end: core.SpaceScalar
    gluon_e_pe_min: core.SpaceScalar
    gluon_y_diff: core.SpaceScalar


# --- plumbing -------------------------------------------------------------------------
def sum_species_densities(
    chamber: core.SpectrometerChamber,
    a_state: core.MultiChain,
    b_state: core.MultiChain,
    species_group: tuple,
) -> core.SpaceScalar:
    """Vertex-projected probability density summed across all basis states in `species_group`."""
    parts = [core.species_density_vertices(chamber, a_state, b_state, species) for species in species_group]
    return sum(parts[1:], parts[0])                                           # SpaceScalar+[V]


def record_single_species(
    chamber: core.SpectrometerChamber,
    ops: core.FermionOperators,
    stream: Iterable[tuple[core.MultiChain, core.MultiChain]],
    track_symp: bool,
    step: float,
    species_groups: tuple[tuple, ...],
) -> tuple[list[core.SpaceScalar], core.Point, list[core.Scalar], tuple[core.SpaceScalar, ...]]:
    """Consumes one live fermion packet generator, recording vertex densities, centroids, symplectic invariants, and shares."""
    vertex_weights = chamber.hodge[0]                                         # SpaceScalar+[V]
    densities, centroids, symps = [], [], []
    occ_lists = tuple([] for _ in species_groups)
    for a_state, b_state in stream:
        rho_total = core.total_density_vertices(chamber, a_state, b_state)    # SpaceScalar+[V]
        weights = vertex_weights * rho_total                                  # SpaceScalar+[V]
        total_weight = weights.sites.sum()                                    # [] SpaceScalar+
        densities.append(rho_total)
        centroids.append((weights * chamber.vertices).sites.sum() / total_weight)
        if track_symp:
            symps.append(core.symplectic_invariant(ops, step, a_state, b_state))
        for occ_seq, group in zip(occ_lists, species_groups):
            rho_group = sum_species_densities(chamber, a_state, b_state, group)   # SpaceScalar+[V]
            occ_seq.append((vertex_weights * rho_group).sites.sum() / total_weight)
    return densities, stack(centroids), symps, tuple(stack(vals) for vals in occ_lists)


def record_two_species(
    chamber: core.SpectrometerChamber,
    stream: Iterable[tuple[core.MultiChain, core.MultiChain]],
    group_a: tuple,
    group_b: tuple,
    extra_group: tuple,
) -> tuple[list[core.SpaceScalar], list[core.SpaceScalar], core.Point, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]:
    """Consumes one mixing fermion packet generator, recording per-group vertex densities, centroids, and shares."""
    vertex_weights = chamber.hodge[0]                                         # SpaceScalar+[V]
    dens_a, dens_b, centroids, occ_a, occ_b, occ_extra = [], [], [], [], [], []
    for a_state, b_state in stream:
        rho_total = core.total_density_vertices(chamber, a_state, b_state)    # SpaceScalar+[V]
        weights = vertex_weights * rho_total                                  # SpaceScalar+[V]
        total_weight = weights.sites.sum()                                    # [] SpaceScalar+
        density_a = sum_species_densities(chamber, a_state, b_state, group_a) # SpaceScalar+[V]
        density_b = sum_species_densities(chamber, a_state, b_state, group_b) # SpaceScalar+[V]
        dens_a.append(density_a)
        dens_b.append(density_b)
        centroids.append((weights * chamber.vertices).sites.sum() / total_weight)
        occ_a.append((vertex_weights * density_a).sites.sum() / total_weight)
        occ_b.append((vertex_weights * density_b).sites.sum() / total_weight)
        if extra_group:
            density_extra = sum_species_densities(chamber, a_state, b_state, extra_group)   # SpaceScalar+[V]
            occ_extra.append((vertex_weights * density_extra).sites.sum() / total_weight)
        else:
            occ_extra.append(total_weight * 0)
    return dens_a, dens_b, stack(centroids), stack(occ_a), stack(occ_b), stack(occ_extra)


# --- scenarios ------------------------------------------------------------------------
def save_overview_diagrams() -> None:
    """Renders and writes `particles_14d_bivector_atlas.png` and `particles_14d_sectors_and_slices.png`
    directly to the workspace's shared `plots/` directory."""
    from examples.standard_model.spectrometer import render
    from examples.util.animation import save_figure

    save_figure(render.bivector_atlas_figure(), "particles_14d_bivector_atlas")
    save_figure(render.sectors_and_slices_figure(), "particles_14d_sectors_and_slices")


def run_spectrometer_and_diagnostics() -> SpectrometerResults:
    """Runs all three 14D spectrometer experiments sequentially under static applied background fields,
    writes `spectrometer_spectrometer.gif`, `spectrometer_diagnostics.png`,
    and both 14D overview diagrams, and returns measured observables for verification."""
    from examples.standard_model.spectrometer import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    chamber = core.planar_chamber(n_x, n_y, length_x, length_y)
    edge_rotors = core.magnetic_edge_rotors(chamber, magnetic_strength, barrier_center_x)   # [E] Even+
    ops_higgs = core.gauged_fermion_operators(chamber, edge_rotors, fermion_mass)
    jax_higgs = (core.lower_chain_map(ops_higgs.dirac), core.lower_chain_map(ops_higgs.dirac_star))
    profile = core.barrier_profile(chamber, barrier_center_x, barrier_width_x)              # [V] Scalar+

    weak_angle = (-0.5 * time_step * weak_barrier_area) * profile             # [V] Scalar+
    weak_half_rotors = (0.25 * weak_angle * core.mv.sd).exp() * (-0.25 * weak_angle * core.mv.ae).exp()   # [V] Even+
    gluon_angle = (-0.5 * time_step * gluon_barrier_area) * profile           # [V] Scalar+
    gluon_half_rotors = (0.5 * gluon_angle * core.mv.rg).exp() * (0.5 * gluon_angle * core.mv.uv).exp()   # [V] Even+

    def launch(ops_map: core.FermionOperators, species, sector):
        return core.fermion_packet(
            chamber, ops_map, species, sector,
            launch_x, launch_y, momentum_x, packet_width, magnetic_strength, barrier_center_x,
        )

    # Verify Klein-Gordon factorization (-D_A + m * charged_higgs)(D_A + m * charged_higgs) == -D_A^2 + m^2 (charged) / -D_A^2 (nu).
    u_probe, _ = launch(ops_higgs, core.u_red_left, core.u_red_dirac)         # Multivector+[N[k]]
    nu_probe, _ = launch(ops_higgs, core.nu_left, core.nu_left)               # Multivector+[N[k]]
    skew_d = ops_higgs.skew_d
    kg_charged = ops_higgs.dirac_star(ops_higgs.dirac(u_probe)) - (-skew_d(skew_d(u_probe)) + (fermion_mass**2) * u_probe)
    kg_neutrino = ops_higgs.dirac_star(ops_higgs.dirac(nu_probe)) - (-skew_d(skew_d(nu_probe)))
    kg_residual = stack(
        [kg_charged[grade].scalar_norm_squared().abs().square_root().max() for grade in range(chamber.n_grades)]
        + [kg_neutrino[grade].scalar_norm_squared().abs().square_root().max() for grade in range(chamber.n_grades)]
    ).max()                                                                   # [] Scalar+

    # Experiment 1: Magnetic spectrometer fan (u_r, nu_L, d_r, e) with active Higgs L <-> R coupling on charged states.
    fan_dens_list, fan_paths_list, fan_right_list, symp_history = [], [], [], []
    for species, sector, right_species, track_symp in (
        (core.u_red_left, core.u_red_dirac, core.u_red_right, True),
        (core.nu_left, core.nu_left, core.nu_right, False),
        (core.d_red_left, core.d_red_dirac, core.d_red_right, False),
        (core.e_left, core.e_dirac, core.e_right, False),
    ):
        init_a, init_b = launch(ops_higgs, species, sector)                   # Multivector+[N[k]], Multivector+[N[k]]
        stream = core.evolve_magnetic_chamber(chamber, jax_higgs, init_a, init_b, time_step, n_frames, n_substeps)
        dens, path, symps, (right_occ,) = record_single_species(
            chamber, ops_higgs, stream, track_symp, time_step, ((right_species,),),
        )
        fan_dens_list.append(dens)
        fan_paths_list.append(path)
        fan_right_list.append(right_occ.max())
        if track_symp:
            symp_history = symps
        jax.clear_caches()
        gc.collect()
    fan_dens = tuple(fan_dens_list)
    fan_paths = tuple(fan_paths_list)
    fan_right_max = tuple(fan_right_list)

    # Experiment 3: Colour-swapping static G_rg gluon barrier (massive Dirac u_r -> u_g on locked +2/3 arc + e untouched).
    init_a, init_b = launch(ops_higgs, core.u_red_left, core.colour_rg_sector)   # Multivector+[N[k]], Multivector+[N[k]]
    ug_stream = core.evolve_with_temporal_barrier(
        chamber, jax_higgs, gluon_half_rotors, init_a, init_b, time_step, n_frames, n_substeps,
    )
    gluon_u_r, gluon_u_g, gluon_u_path, gluon_u_pr, gluon_u_pg, gluon_u_p_right = record_two_species(
        chamber,
        ug_stream,
        (core.u_red_left, core.u_red_right),
        (core.u_green_left, core.u_green_right),
        (core.u_red_right, core.u_green_right),
    )
    jax.clear_caches()
    gc.collect()

    init_a, init_b = launch(ops_higgs, core.e_left, core.e_dirac)             # Multivector+[N[k]], Multivector+[N[k]]
    eg_stream = core.evolve_with_temporal_barrier(
        chamber, jax_higgs, gluon_half_rotors, init_a, init_b, time_step, n_frames, n_substeps,
    )
    gluon_e_dens, gluon_e_path, _, (gluon_e_pe,) = record_single_species(
        chamber, ops_higgs, eg_stream, False, time_step, ((core.e_left, core.e_right),),
    )
    del jax_higgs
    jax.clear_caches()
    gc.collect()

    # Experiment 2: Static chiral W_L weak barrier in the massless chiral limit (mass = 0, d_rL -> u_rL vs d_rR untouched).
    ops_chiral = core.gauged_fermion_operators(chamber, edge_rotors, 0.0)
    jax_chiral = (core.lower_chain_map(ops_chiral.dirac), core.lower_chain_map(ops_chiral.dirac_star))
    init_a, init_b = launch(ops_chiral, core.d_red_left, core.weak_doublet_sector)   # Multivector+[N[k]], Multivector+[N[k]]
    dl_stream = core.evolve_with_temporal_barrier(
        chamber, jax_chiral, weak_half_rotors, init_a, init_b, time_step, n_frames, n_substeps,
    )
    weak_dl_d, weak_dl_u, weak_dl_path, weak_dl_pd, weak_dl_pu, _ = record_two_species(
        chamber, dl_stream, (core.d_red_left,), (core.u_red_left,), (),
    )
    jax.clear_caches()
    gc.collect()

    init_a, init_b = launch(ops_chiral, core.d_red_right, core.d_red_right)   # Multivector+[N[k]], Multivector+[N[k]]
    dr_stream = core.evolve_with_temporal_barrier(
        chamber, jax_chiral, weak_half_rotors, init_a, init_b, time_step, n_frames, n_substeps,
    )
    weak_dr_dens, weak_dr_path, _, (weak_dr_pu, weak_dr_pd) = record_single_species(
        chamber, ops_chiral, dr_stream, False, time_step,
        ((core.u_red_right,), (core.d_red_right,)),
    )
    del jax_chiral
    jax.clear_caches()
    gc.collect()

    # Render and save the three-panel 25 fps spectrometer animation.
    frames = render.animate_spectrometer(
        chamber,
        launch_x,
        launch_y,
        profile,
        fan_dens,
        fan_paths,
        (weak_dl_d, weak_dl_u),
        weak_dr_dens,
        (weak_dl_path, weak_dr_path),
        weak_dl_pu,
        (gluon_u_r, gluon_u_g),
        gluon_e_dens,
        (gluon_u_path, gluon_e_path),
        gluon_u_pg,
    )
    save_animation(frames, "spectrometer_spectrometer", SMOOTH_DURATION_MS, colors=n_animation_colours)

    launch_pt = core.smv.vector([launch_x, launch_y]).dual()                  # [] Point-
    fan_kappas = tuple(core.arc_curvature(launch_pt, pts[-1]) for pts in fan_paths)
    symp_vals = stack(symp_history)                                           # [n_frames] Scalar+
    symp_drift = (symp_vals / symp_vals[0] - 1).abs().max()                   # [] Scalar+

    spectrum = core.generation_spectrum()
    invariants = core.algebraic_invariants()
    conjugation = core.charge_conjugation_and_leptoquarks()
    intersection = core.baez_huerta_intersection()
    z6 = core.z6_kernel_check()
    mixing = core.electroweak_mixing_weights()
    chirality = core.spacetime_chirality_lock()

    bh_zero_residuals = (
        conjugation.fock_vacuum_match,
        conjugation.fock_vacuum_five_planes,
        conjugation.fock_vacuum_su5_omega,
        conjugation.phase_anticomm_charge_conj,
        conjugation.matter_grading_f,
        conjugation.matter_grading_f_star,
        conjugation.f_orth_f_star,
        conjugation.eigenvalue_reversal,
        conjugation.pati_salam_lq_action,
        conjugation.pati_salam_lq_comm_matter,
        conjugation.pati_salam_lq_comm_sade,
        conjugation.su5_lq_action,
        conjugation.su5_lq_explicit_blade,
        conjugation.su5_lq_comm_su5,
        conjugation.su5_lq_comm_chirality,
        intersection.span_residual,
        z6.product_minus_one,
        z6.hypercharge_order_6,
        z6.weak_order_2,
        z6.colour_order_3,
        mixing.adjugate_residual,
        mixing.cross_weight.abs(),
        (mixing.weak_weight - 1.0 / 8.0).abs(),
        (mixing.hypercharge_weight - 5.0 / 24.0).abs(),
        (mixing.charge_weight - 1.0 / 3.0).abs(),
        chirality.full_chirality_square,
        chirality.weyl_projector_idempotent,
        chirality.chirality_lock_32,
        chirality.mixed_photon_trivector,
    )
    max_bh_res = stack(bh_zero_residuals).max()                               # [] Scalar+
    max_inv_res = stack(invariants).max()                                     # [] Scalar+

    fig = render.diagnostics_figure(
        spectrum.baryon_minus_lepton, spectrum.weak_isospin_left, spectrum.weak_isospin_right,
        spectrum.electric_charge, max_inv_res,
        launch_pt, fan_paths, fan_kappas,
        barrier_center_x, barrier_width_x,
        weak_dl_path, weak_dr_path, weak_dl_pu, weak_dl_pd, weak_dr_pu,
        gluon_u_path, fan_paths[0], gluon_u_pr, gluon_u_pg, gluon_e_pe,
        symp_drift,
        intersection.dim_sm, mixing.sin2_theta_w, z6.product_minus_one, max_bh_res,
    )
    save_figure(fig, "spectrometer_diagnostics")
    save_overview_diagrams()

    electron_curvature = fan_kappas[3].abs()                                  # [] SpaceScalar+
    ratios = tuple(kappa / electron_curvature for kappa in fan_kappas)
    gluon_y_diff = ((core.smv.y & gluon_u_path) - (core.smv.y & fan_paths[0])).abs().max()        # [] SpaceScalar+
    weak_hook_y = (core.smv.y & weak_dl_path[-1]) - (core.smv.y & weak_dr_path[-1])               # [] SpaceScalar+

    print(
        f"[14D Algebra] max_spec_res={spectrum.residuals.max().to_array():.2e}, "
        f"max_comm={max_inv_res.to_array():.2e}",
        flush=True,
    )
    print(
        f"[Baez-Huerta] dims=(u5:{intersection.dim_u5}, su5:{intersection.dim_su5}, "
        f"PS:{intersection.dim_ps}, SM:{intersection.dim_sm}), "
        f"span_res={intersection.span_residual.to_array():.2e}, sin2_tW={mixing.sin2_theta_w.to_array():.6f}, "
        f"weights=({mixing.weak_weight.to_array():.4f}, {mixing.hypercharge_weight.to_array():.4f}, "
        f"{mixing.charge_weight.to_array():.4f}), "
        f"|Z6-1|={z6.product_minus_one.to_array():.2e}, "
        f"chirality_lock={chirality.chirality_lock_32.to_array():.2e}, "
        f"max_bh_res={max_bh_res.to_array():.2e}",
        flush=True,
    )
    print(
        f"[Fan] kappa/|kappa_e|: u={ratios[0].to_array():+.4f} (+0.6667), "
        f"nu={ratios[1].to_array():+.4f} (0), "
        f"d={ratios[2].to_array():+.4f} (-0.3333), "
        f"e={ratios[3].to_array():+.4f} (-1), symp_drift={symp_drift.to_array():.2e}",
        flush=True,
    )
    print(
        f"[Higgs L<->R] kg_res={kg_residual.to_array():.2e}, "
        f"P(R)_max: u={fan_right_max[0].to_array():.4f}, nu={fan_right_max[1].to_array():.2e}, "
        f"d={fan_right_max[2].to_array():.4f}, e={fan_right_max[3].to_array():.4f}, "
        f"u_gluon={gluon_u_p_right.max().to_array():.4f}",
        flush=True,
    )
    print(
        f"[Weak W_L (mass=0)] P(u_rL)={weak_dl_pu[-1].to_array():.4f}, P(u_rR)={weak_dr_pu.max().to_array():.2e}, "
        f"y_end(d_rL)={(core.smv.y & weak_dl_path[-1]).to_array():+.3f}, "
        f"y_end(d_rR)={(core.smv.y & weak_dr_path[-1]).to_array():+.3f}, "
        f"split={weak_hook_y.to_array():+.3f}",
        flush=True,
    )
    print(
        f"[Gluon G_rg] P(u_g)={gluon_u_pg[-1].to_array():.4f}, P(e)_min={gluon_e_pe.min().to_array():.6f}, "
        f"max |y_gluon - y_ctrl|={gluon_y_diff.to_array():.4f}",
        flush=True,
    )

    return SpectrometerResults(
        spec_res=spectrum.residuals.max(),
        invariants=invariants,
        conjugation=conjugation,
        intersection=intersection,
        z6=z6,
        mixing=mixing,
        chirality=chirality,
        max_bh_res=max_bh_res,
        kg_residual=kg_residual,
        fan_right_max=fan_right_max,
        gluon_u_right_max=gluon_u_p_right.max(),
        ratios=ratios,
        symp_drift=symp_drift,
        weak_dl_pu_end=weak_dl_pu[-1],
        weak_dr_pu_max=weak_dr_pu.max(),
        weak_dr_pd_min=weak_dr_pd.min(),
        weak_hook_y=weak_hook_y,
        weak_dl_y_end=core.smv.y & weak_dl_path[-1],
        weak_dr_y_end=core.smv.y & weak_dr_path[-1],
        gluon_u_pg_end=gluon_u_pg[-1],
        gluon_e_pe_min=gluon_e_pe.min(),
        gluon_y_diff=gluon_y_diff,
    )


def main() -> None:
    """Runs the 14D Standard Model magnetic spectrometer suite and checks all algebraic and dynamical invariants."""
    results = run_spectrometer_and_diagnostics()

    # checks
    assert results.spec_res < 1e-14
    assert stack(results.invariants).max() < 1e-14
    assert results.intersection[:4] == (25, 24, 21, 12)
    assert results.intersection.span_residual < 1e-13
    assert results.max_bh_res < 1e-13
    assert results.kg_residual < 1e-14
    assert results.fan_right_max[0] > 0.005
    assert results.fan_right_max[2] > 0.005
    assert results.fan_right_max[3] > 0.005
    assert results.fan_right_max[1] < 1e-14
    assert results.gluon_u_right_max > 0.005
    assert results.mixing.adjugate_residual < 1e-14
    assert (results.mixing.weak_weight - 1.0 / 8.0).abs() < 1e-15
    assert (results.mixing.hypercharge_weight - 5.0 / 24.0).abs() < 1e-15
    assert (results.mixing.charge_weight - 1.0 / 3.0).abs() < 1e-15
    assert results.mixing.cross_weight.abs() < 1e-15
    assert results.conjugation.pati_salam_lq_comm_su5 > 1.0
    assert results.conjugation.su5_lq_comm_matter > 0.5
    assert results.z6.hypercharge_distance > 1.0
    assert results.z6.weak_distance > 1.0
    assert results.z6.colour_distance > 1.0
    assert (results.mixing.sin2_theta_w - 3.0 / 8.0).abs() < 1e-15
    assert results.symp_drift < 1e-12
    assert (results.ratios[0] - 2.0 / 3.0).abs() < 0.04
    assert results.ratios[1].abs() < 1e-6
    assert (results.ratios[2] + 1.0 / 3.0).abs() < 0.04
    assert (results.ratios[3] + 1.0).abs() < 1e-6
    assert results.weak_dl_pu_end > 0.90
    assert results.weak_dr_pu_max < 1e-14
    assert results.weak_dr_pd_min > 0.999999
    assert results.weak_dl_y_end > 0.35
    assert results.weak_dr_y_end < -1.0
    assert results.gluon_u_pg_end > 0.88
    assert results.gluon_e_pe_min > 0.999999
    assert results.gluon_y_diff < 0.05


if __name__ == "__main__":
    main()
