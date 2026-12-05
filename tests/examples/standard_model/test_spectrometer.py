"""Fourteen-dimensional Standard Model algebra, gauged fermion operators, chiral weak and colour
barriers, and pure-GA rendering coverage."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.spectrometer import core, render
from numga import stack


def test_14d_generation_charges_commutators_and_rotors():
    spectrum = core.generation_spectrum()
    assert len(spectrum.names) == 16
    assert spectrum.residuals.max() < 1e-14

    expected_q = (
        0.0, -1.0, 2 / 3, 2 / 3, 2 / 3, -1 / 3, -1 / 3, -1 / 3,
        0.0, -1.0, 2 / 3, 2 / 3, 2 / 3, -1 / 3, -1 / 3, -1 / 3,
    )
    q_arr = spectrum.electric_charge.to_array()
    i3l_arr = spectrum.weak_isospin_left.to_array()
    i3r_arr = spectrum.weak_isospin_right.to_array()
    bl_arr = spectrum.baryon_minus_lepton.to_array()
    for idx, name in enumerate(spectrum.names):
        assert abs(q_arr[idx] - expected_q[idx]) < 1e-14
        if name.endswith("L"):
            assert abs(i3r_arr[idx]) < 1e-14
        else:
            assert abs(i3l_arr[idx]) < 1e-14
        expected_bl = -1.0 if name.startswith(("nu", "e_")) else 1.0 / 3.0
        assert abs(bl_arr[idx] - expected_bl) < 1e-14

    assert stack(core.algebraic_invariants()).max() < 1e-14

    # Single universal electromagnetic rotor rotates each species by its exact electric charge.
    theta = 0.65
    u_em = (
        (0.5 * theta * core.mv.de).exp()
        * (-(1 / 6) * theta * core.mv.ru).exp()
        * (-(1 / 6) * theta * core.mv.gv).exp()
        * (-(1 / 6) * theta * core.mv.bw).exp()
    )
    for (_, state, _), q_val in zip(core.generation_states, expected_q):
        expected = state * (q_val * theta * core.phase_plane).exp()
        assert (u_em * state - expected).scalar_norm_squared().abs().square_root() < 1e-14

    # Chiral W_L rotor flips d_rL into u_rL while leaving d_rR invariant.
    u_w = (-0.25 * np.pi * core.mv.sd).exp() * (0.25 * np.pi * core.mv.ae).exp()
    assert (u_w * core.d_red_left - core.u_red_left).scalar_norm_squared().abs().square_root() < 1e-14
    assert (u_w * core.d_red_right - core.d_red_right).scalar_norm_squared().abs().square_root() < 1e-14

    # Colour G_rg rotor flips red u_rL into green u_gL while leaving e_L invariant.
    u_g = (-0.25 * np.pi * core.mv.rg).exp() * (-0.25 * np.pi * core.mv.uv).exp()
    assert (u_g * core.u_red_left + core.u_green_left).scalar_norm_squared().abs().square_root() < 1e-14
    assert (u_g * core.e_left - core.e_left).scalar_norm_squared().abs().square_root() < 1e-14


def test_baez_huerta_conjugation_intersection_z6_weinberg_and_chirality():
    # Exact 32-state F + F* ideal, five-plane Fock vacuum, charge conjugation, and Pati-Salam vs SU(5) leptoquarks.
    assert len(core.antimatter_states) == 16
    conj = core.charge_conjugation_and_leptoquarks()
    zero_residuals = (
        conj.fock_vacuum_match,
        conj.fock_vacuum_five_planes,
        conj.fock_vacuum_su5_omega,
        conj.phase_anticomm_charge_conj,
        conj.matter_grading_f,
        conj.matter_grading_f_star,
        conj.f_orth_f_star,
        conj.eigenvalue_reversal,
        conj.pati_salam_lq_action,
        conj.pati_salam_lq_comm_matter,
        conj.pati_salam_lq_comm_sade,
        conj.su5_lq_action,
        conj.su5_lq_explicit_blade,
        conj.su5_lq_comm_su5,
        conj.su5_lq_comm_chirality,
    )
    assert stack(zero_residuals).max() < 1e-14
    assert conj.pati_salam_lq_comm_su5 > 1.0
    assert conj.su5_lq_comm_matter > 0.5

    # Baez-Huerta intersection theorem: su(5) (24D) intersect Pati-Salam (21D) == Standard Model (12D).
    intersection = core.baez_huerta_intersection()
    assert intersection[:4] == (25, 24, 21, 12)
    assert intersection.span_residual < 1e-13

    # Exact Z_6 kernel rotor identity in Spin(10) with nontrivial factors of orders 6, 2, and 3.
    z6 = core.z6_kernel_check()
    assert z6.product_minus_one < 1e-14
    assert z6.hypercharge_distance > 1.0
    assert z6.weak_distance > 1.0
    assert z6.colour_distance > 1.0
    assert z6.hypercharge_order_6 < 1e-14
    assert z6.weak_order_2 < 1e-14
    assert z6.colour_order_3 < 1e-14

    # Tree-level sin^2(theta_W) = 3/8 from the symmetric internal vacuum duality map.
    mixing = core.electroweak_mixing_weights()
    assert mixing.adjugate_residual < 1e-14
    assert (mixing.weak_weight - 1.0 / 8.0).abs() < 1e-15
    assert (mixing.hypercharge_weight - 5.0 / 24.0).abs() < 1e-15
    assert (mixing.charge_weight - 1.0 / 3.0).abs() < 1e-15
    assert mixing.cross_weight.abs() < 1e-15
    assert (mixing.sin2_theta_w - 3.0 / 8.0).abs() < 1e-15

    # Spacetime-locked chirality in full 14D Cl(13, 1) and mixed spacetime-by-internal photon trivector.
    assert stack(core.spacetime_chirality_lock()).max() < 1e-14


def test_gauged_operators_symplectic_conservation_and_barriers():
    chamber = core.planar_chamber(9, 7, 4.0, 3.0)
    edge_rotors = core.magnetic_edge_rotors(chamber, 0.45, 2.0)
    mass = 0.4
    ops_higgs = core.gauged_fermion_operators(chamber, edge_rotors, mass)
    ops_chiral = core.gauged_fermion_operators(chamber, edge_rotors, 0.0)
    jax_higgs = (core.lower_chain_map(ops_higgs.dirac), core.lower_chain_map(ops_higgs.dirac_star))
    jax_chiral = (core.lower_chain_map(ops_chiral.dirac), core.lower_chain_map(ops_chiral.dirac_star))

    a_u, b_u = core.fermion_packet(chamber, ops_higgs, core.u_red_left, core.u_red_dirac, 1.0, 0.0, 1.8, 0.5, 0.45, 2.0)
    a_nu, b_nu = core.fermion_packet(chamber, ops_higgs, core.nu_left, core.nu_left, 1.0, 0.0, 1.8, 0.5, 0.45, 2.0)

    # Skew-adjointness of skew_d and adjointness of dirac = skew_d + m * charged_higgs under Hodge weights.
    hodge = ops_higgs.hodge_weights
    lhs_d = (hodge * (ops_higgs.skew_d(a_u) * ~b_u).select[0]).sites.sum()
    rhs_d = (hodge * (a_u * ~ops_higgs.skew_d(b_u)).select[0]).sites.sum()
    assert (lhs_d + rhs_d).abs() < 1e-13
    lhs_l = (hodge * (ops_higgs.dirac(a_u) * ~b_u).select[0]).sites.sum()
    rhs_l = (hodge * (a_u * ~ops_higgs.dirac_star(b_u)).select[0]).sites.sum()
    assert (lhs_l - rhs_l).abs() < 1e-13

    # Exact Klein-Gordon factorization (-D_A + m * charged_higgs)(D_A + m * charged_higgs) == -D_A^2 + m^2 on charged, -D_A^2 on nu.
    skew_d = ops_higgs.skew_d
    kg_u = ops_higgs.dirac_star(ops_higgs.dirac(a_u)) - (-skew_d(skew_d(a_u)) + (mass**2) * a_u)
    kg_nu = ops_higgs.dirac_star(ops_higgs.dirac(a_nu)) - (-skew_d(skew_d(a_nu)))
    for grade in range(chamber.n_grades):
        assert kg_u[grade].scalar_norm_squared().abs().square_root().max() < 1e-14
        assert kg_nu[grade].scalar_norm_squared().abs().square_root().max() < 1e-14

    # Symplectic invariant conservation and live Higgs L <-> R coupling on u_r vs massless nu_L.
    step = 0.05
    u_states = list(core.evolve_magnetic_chamber(chamber, jax_higgs, a_u, b_u, step, 4, 2))
    nu_states = list(core.evolve_magnetic_chamber(chamber, jax_higgs, a_nu, b_nu, step, 4, 2))
    invs = stack([core.symplectic_invariant(ops_higgs, step, a_state, b_state) for a_state, b_state in u_states])
    assert (invs / invs[0] - 1).abs().max() < 1e-12
    assert stack([core.species_occupancy(chamber, a, b, core.u_red_right) for a, b in u_states]).max() > 0.005
    assert stack([core.species_occupancy(chamber, a, b, core.nu_right) for a, b in nu_states]).max() < 1e-14

    # Localized W_L barrier in massless chiral limit (mass = 0) mixes d_rL -> u_rL while leaving d_rR untouched.
    profile = core.barrier_profile(chamber, 1.4, 0.6)
    weak_angle = (-0.5 * step * 2.5) * profile
    weak_rot = (0.25 * weak_angle * core.mv.sd).exp() * (-0.25 * weak_angle * core.mv.ae).exp()
    a_dl, b_dl = core.fermion_packet(
        chamber, ops_chiral, core.d_red_left, core.weak_doublet_sector, 1.0, 0.0, 1.8, 0.5, 0.45, 2.0,
    )
    a_dr, b_dr = core.fermion_packet(
        chamber, ops_chiral, core.d_red_right, core.d_red_right, 1.0, 0.0, 1.8, 0.5, 0.45, 2.0,
    )
    dl_last = list(core.evolve_with_temporal_barrier(chamber, jax_chiral, weak_rot, a_dl, b_dl, step, 3, 2))[-1]
    dr_last = list(core.evolve_with_temporal_barrier(chamber, jax_chiral, weak_rot, a_dr, b_dr, step, 3, 2))[-1]
    assert core.species_occupancy(chamber, *dl_last, core.u_red_left) > 0.01
    assert core.species_occupancy(chamber, *dr_last, core.u_red_right) < 1e-14
    assert core.species_occupancy(chamber, *dr_last, core.d_red_right) > 0.999999

    # Localized G_rg barrier with active Higgs mass rotates massive Dirac u_r -> u_g while leaving massive e untouched.
    gluon_angle = (-0.5 * step * 1.5) * profile
    gluon_rot = (0.5 * gluon_angle * core.mv.rg).exp() * (0.5 * gluon_angle * core.mv.uv).exp()
    a_ug, b_ug = core.fermion_packet(
        chamber, ops_higgs, core.u_red_left, core.colour_rg_sector, 1.0, 0.0, 1.8, 0.5, 0.45, 2.0,
    )
    a_e, b_e = core.fermion_packet(chamber, ops_higgs, core.e_left, core.e_dirac, 1.0, 0.0, 1.8, 0.5, 0.45, 2.0)
    ug_last = list(core.evolve_with_temporal_barrier(chamber, jax_higgs, gluon_rot, a_ug, b_ug, step, 3, 2))[-1]
    eg_last = list(core.evolve_with_temporal_barrier(chamber, jax_higgs, gluon_rot, a_e, b_e, step, 3, 2))[-1]
    assert core.species_occupancy(chamber, *ug_last, core.u_green_left) + core.species_occupancy(chamber, *ug_last, core.u_green_right) > 0.01
    assert core.species_occupancy(chamber, *eg_last, core.e_left) + core.species_occupancy(chamber, *eg_last, core.e_right) > 0.999999


def test_render_spectrometer_and_diagnostics_coverage():
    chamber = core.planar_chamber(9, 7, 4.0, 3.0)
    edge_rotors = core.magnetic_edge_rotors(chamber, 0.4, 2.0)
    ops_higgs = core.gauged_fermion_operators(chamber, edge_rotors, 0.4)
    ops_chiral = core.gauged_fermion_operators(chamber, edge_rotors, 0.0)
    jax_higgs = (core.lower_chain_map(ops_higgs.dirac), core.lower_chain_map(ops_higgs.dirac_star))
    jax_chiral = (core.lower_chain_map(ops_chiral.dirac), core.lower_chain_map(ops_chiral.dirac_star))
    profile = core.barrier_profile(chamber, 2.0, 0.6)
    step = 0.05
    weak_angle = (-0.5 * step * 2.0) * profile
    weak_rot = (0.25 * weak_angle * core.mv.sd).exp() * (-0.25 * weak_angle * core.mv.ae).exp()
    gluon_angle = (-0.5 * step * 1.0) * profile
    gluon_rot = (0.5 * gluon_angle * core.mv.rg).exp() * (0.5 * gluon_angle * core.mv.uv).exp()

    def launch(ops_map, species, sector):
        return core.fermion_packet(chamber, ops_map, species, sector, 1.0, 0.0, 1.6, 0.5, 0.4, 2.0)

    fan_dens_list, fan_paths_list = [], []
    symp_vals = []
    for idx, (species, sector) in enumerate((
        (core.u_red_left, core.u_red_dirac),
        (core.nu_left, core.nu_left),
        (core.d_red_left, core.d_red_dirac),
        (core.e_left, core.e_dirac),
    )):
        states = list(core.evolve_magnetic_chamber(chamber, jax_higgs, *launch(ops_higgs, species, sector), step, 2, 1))
        fan_dens_list.append([core.total_density_vertices(chamber, a, b) for a, b in states])
        fan_paths_list.append(stack([core.centroid_point(chamber, a, b) for a, b in states]))
        if idx == 0:
            symp_vals = [core.symplectic_invariant(ops_higgs, step, a, b) for a, b in states]
    fan_dens = tuple(fan_dens_list)
    fan_paths = tuple(fan_paths_list)

    dl_states = list(core.evolve_with_temporal_barrier(
        chamber, jax_chiral, weak_rot, *launch(ops_chiral, core.d_red_left, core.weak_doublet_sector), step, 2, 1,
    ))
    dr_states = list(core.evolve_with_temporal_barrier(
        chamber, jax_chiral, weak_rot, *launch(ops_chiral, core.d_red_right, core.d_red_right), step, 2, 1,
    ))
    ug_states = list(core.evolve_with_temporal_barrier(
        chamber, jax_higgs, gluon_rot, *launch(ops_higgs, core.u_red_left, core.colour_rg_sector), step, 2, 1,
    ))
    eg_states = list(core.evolve_with_temporal_barrier(
        chamber, jax_higgs, gluon_rot, *launch(ops_higgs, core.e_left, core.e_dirac), step, 2, 1,
    ))

    weak_dl_d = [core.species_density_vertices(chamber, a, b, core.d_red_left) for a, b in dl_states]
    weak_dl_u = [core.species_density_vertices(chamber, a, b, core.u_red_left) for a, b in dl_states]
    weak_dr_dens = [core.total_density_vertices(chamber, a, b) for a, b in dr_states]
    weak_dl_path = stack([core.centroid_point(chamber, a, b) for a, b in dl_states])
    weak_dr_path = stack([core.centroid_point(chamber, a, b) for a, b in dr_states])
    weak_dl_pu = stack([core.species_occupancy(chamber, a, b, core.u_red_left) for a, b in dl_states])
    weak_dl_pd = stack([core.species_occupancy(chamber, a, b, core.d_red_left) for a, b in dl_states])
    weak_dr_pu = stack([core.species_occupancy(chamber, a, b, core.u_red_right) for a, b in dr_states])

    gluon_u_r = [core.species_density_vertices(chamber, a, b, core.u_red_left) for a, b in ug_states]
    gluon_u_g = [core.species_density_vertices(chamber, a, b, core.u_green_left) for a, b in ug_states]
    gluon_e_dens = [core.total_density_vertices(chamber, a, b) for a, b in eg_states]
    gluon_u_path = stack([core.centroid_point(chamber, a, b) for a, b in ug_states])
    gluon_e_path = stack([core.centroid_point(chamber, a, b) for a, b in eg_states])
    gluon_u_pr = stack([core.species_occupancy(chamber, a, b, core.u_red_left) for a, b in ug_states])
    gluon_u_pg = stack([core.species_occupancy(chamber, a, b, core.u_green_left) for a, b in ug_states])
    gluon_e_pe = stack([core.species_occupancy(chamber, a, b, core.e_left) for a, b in eg_states])

    frames = list(render.animate_spectrometer(
        chamber, 1.0, 0.0, profile,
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
        width_px=64, height_px=48,
    ))
    assert len(frames) == 2
    assert frames[0].shape == (48, 3 * 64 + 2 * render.panel_gap_px, 3)
    assert frames[0].dtype == np.uint8

    # Exercise the shared-style verification and notebook charts directly from live smoke-run observables without writing any file.
    spectrum = core.generation_spectrum()
    max_inv = stack(core.algebraic_invariants()).max()
    z6 = core.z6_kernel_check()
    mixing = core.electroweak_mixing_weights()
    launch_pt = core.smv.vector([1.0, 0.0]).dual()
    fan_kappas = tuple(core.arc_curvature(launch_pt, path[-1]) for path in fan_paths)
    symp_drift = (stack(symp_vals) / symp_vals[0] - 1).abs().max()
    for fig in (
        render.spectrum_figure(
            spectrum.baryon_minus_lepton, spectrum.weak_isospin_left, spectrum.weak_isospin_right,
            spectrum.electric_charge, max_inv,
            12, mixing.sin2_theta_w, z6.product_minus_one, max_inv,
        ),
        render.paths_figure(
            launch_pt, fan_paths, fan_kappas,
            2.0, 0.6,
            weak_dl_path, weak_dr_path, weak_dl_pu, weak_dl_pd, weak_dr_pu,
            gluon_u_path, fan_paths[0], gluon_u_pr, gluon_u_pg, gluon_e_pe,
            symp_drift,
        ),
        render.diagnostics_figure(
            spectrum.baryon_minus_lepton, spectrum.weak_isospin_left, spectrum.weak_isospin_right,
            spectrum.electric_charge, max_inv,
            launch_pt, fan_paths, fan_kappas,
            2.0, 0.6,
            weak_dl_path, weak_dr_path, weak_dl_pu, weak_dl_pd, weak_dr_pu,
            gluon_u_path, fan_paths[0], gluon_u_pr, gluon_u_pg, gluon_e_pe,
            symp_drift,
            12, mixing.sin2_theta_w, z6.product_minus_one, max_inv,
        ),
        render.bivector_atlas_figure(),
        render.sectors_and_slices_figure(),
    ):
        fig.canvas.draw()
        plt.close(fig)
