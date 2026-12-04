"""Real geometric-algebra magnetized two-torus generation index, Jacobi theta Yukawa overlaps,
CKM mixing and geometric CP violation, live relativistic fermion propagation, and rendering."""

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.three_generations import core, numerical, render, scenarios
from numga.topology import Cubical


def test_flux_quanta_count_chiral_zero_modes_below_the_landau_gap():
    cubical = Cubical.torus((8, 8))
    for n_flux in (1, 2, 3, 4):
        angles = core.landau_link_angles(cubical, n_flux).batch()
        around = core.face_holonomy(cubical, (angles * core.mv.de).exp())
        quanta = around.log().scalar_product(core.mv.de.reverse()) * cubical.n_vertices / (2 * np.pi)
        assert ((quanta - n_flux).abs() < 1e-11).all()

        eigenvalues, chiralities, modes = core.torus_spectrum(cubical, n_flux, n_flux + 2)
        assert modes.grades == (0, 2)
        magnetic_field = 2.0 * np.pi * n_flux
        assert (eigenvalues[:n_flux] / magnetic_field < 0.12).all()
        assert (chiralities[:n_flux] > 0.85).all()
        assert eigenvalues[n_flux] / magnetic_field > 1.25

    # Flipping magnetic flux M -> -M reverses zero-mode chirality identically.
    eigenvalues_neg, chiralities_neg, _ = core.torus_spectrum(cubical, -3, 5)
    assert (eigenvalues_neg[:3] / (6.0 * np.pi) < 0.12).all()
    assert (chiralities_neg[:3] < -0.85).all()
    assert eigenvalues_neg[3] / (6.0 * np.pi) > 1.25


def test_zero_mode_orthonormality_periodicity_and_yukawa_quadrature():
    n_grid = 28
    shifts = np.arange(-7, 8, dtype=float)
    x1, x2 = scenarios.torus_grid(n_grid, n_grid)
    tau_r, tau_i = 0.20, 1.45
    zeta_left = scenarios.quad_zeta_left
    zeta_right = scenarios.quad_zeta_right
    zeta_higgs = ((3 * zeta_left[0] + 3 * zeta_right[0]) / 6.0, (3 * zeta_left[1] + 3 * zeta_right[1]) / 6.0)

    left_fermions = core.torus_zero_mode_basis(3, x1, x2, zeta_left[0], zeta_left[1], tau_r, tau_i, shifts)
    right_fermions = core.torus_zero_mode_basis(3, x1, x2, zeta_right[0], zeta_right[1], tau_r, tau_i, shifts)
    higgs = core.torus_zero_mode_basis(6, x1, x2, zeta_higgs[0], zeta_higgs[1], tau_r, tau_i, shifts)

    # Orthonormality of the 3 generation zero modes on the two-torus.
    gram = (left_fermions.reverse()[:, None, :, :] * left_fermions[None, :, :, :]).sum(axis=(-2, -1)) * (tau_i / (n_grid ** 2))
    assert (gram - np.eye(3) * core.mv.scalar()).scalar_norm_squared().max().square_root() < 1e-13

    # Exact magnetic-Bloch quasi-periodicity along both torus cycles.
    left_shift_1 = core.torus_zero_mode(3, 1, x1 + 1.0, x2, zeta_left[0], zeta_left[1], tau_r, tau_i, shifts)
    left_shift_2 = core.torus_zero_mode(3, 1, x1, x2 + 1.0, zeta_left[0], zeta_left[1], tau_r, tau_i, shifts)
    angle_1 = (np.pi * 3 * (x2 + zeta_left[1]) + np.pi) % (2.0 * np.pi) - np.pi
    angle_2 = (-np.pi * 3 * (x1 + zeta_left[0]) + np.pi) % (2.0 * np.pi) - np.pi
    assert (left_shift_1 - (angle_1 * core.mv.de).exp() * left_fermions[1]).scalar_norm_squared().max().square_root() < 1e-13
    assert (left_shift_2 - (angle_2 * core.mv.de).exp() * left_fermions[1]).scalar_norm_squared().max().square_root() < 1e-13

    # 2D quadrature of all 54 triple overlaps agrees with the closed-form single-Jacobi-theta formula.
    yukawa_quadrature = core.quadrature_yukawa_tensor(left_fermions, right_fermions, higgs, tau_i)
    yukawa_analytic = core.analytic_yukawa_tensor(
        3, 3, zeta_left[0] - zeta_right[0], zeta_left[1] - zeta_right[1], tau_r, tau_i, shifts,
    )
    assert (yukawa_quadrature - yukawa_analytic).scalar_norm_squared().max().square_root() < 1e-12


def test_phase_svd_standard_model_benchmark_and_geometric_cp():
    shifts = np.arange(-7, 8, dtype=float)
    lepton_ratios, up_ratios, down_ratios, v_ckm, jarlskog = scenarios.standard_model_benchmark(shifts)
    assert ((lepton_ratios / scenarios.pdg_lepton_ratios - 1).abs() < 0.01).all()
    assert ((up_ratios / scenarios.pdg_up_ratios - 1).abs() < 0.02).all()
    assert ((down_ratios / scenarios.pdg_down_ratios - 1).abs() < 0.02).all()

    # Exact de-unitarity and SVD reconstruction on the hierarchical up-quark Yukawa matrix.
    yukawa_up = (
        core.analytic_yukawa_tensor(
            3, 3, scenarios.up_dz1, scenarios.up_dz2,
            scenarios.tau_r_benchmark, scenarios.tau_i_benchmark, shifts,
        ) * scenarios.up_higgs_weights
    ).sum(axis=-1)
    u_left, sigmas, v_right = numerical.phase_svd(yukawa_up)
    reconstructed = (u_left[:, None, :] * sigmas[None, None, :] * v_right.reverse()[None, :, :]).sum(axis=-1)
    assert (yukawa_up - reconstructed).scalar_norm_squared().max().square_root() < 1e-14
    unitarity = (v_ckm.reverse()[:, :, None] * v_ckm[:, None, :]).sum(axis=0)
    assert (unitarity - np.eye(3) * core.mv.scalar()).scalar_norm_squared().max().square_root() < 1e-13

    v_magnitudes = v_ckm.scalar_norm_squared().square_root()
    assert (v_magnitudes[0, 1] - scenarios.pdg_ckm_key[0]).abs() < 0.005
    assert (v_magnitudes[1, 2] - scenarios.pdg_ckm_key[1]).abs() < 0.005
    assert (v_magnitudes[0, 2] - scenarios.pdg_ckm_key[2]).abs() < 0.001
    assert (jarlskog - scenarios.pdg_jarlskog).abs() / scenarios.pdg_jarlskog < 0.02

    # Removing torus tilt and Wilson-line phase turns off CP violation identically.
    yukawa_up_untilted = (
        core.analytic_yukawa_tensor(3, 3, 0.0, scenarios.up_dz2, 0.0, scenarios.tau_i_benchmark, shifts)
        * scenarios.up_higgs_weights
    ).sum(axis=-1)
    yukawa_down_untilted = (
        core.analytic_yukawa_tensor(3, 3, 0.0, scenarios.down_dz2, 0.0, scenarios.tau_i_benchmark, shifts)
        * scenarios.down_higgs_weights
    ).sum(axis=-1)
    _, _, _, jarlskog_untilted = core.ckm_and_masses(yukawa_up_untilted, yukawa_down_untilted)
    assert jarlskog_untilted < 1e-14


def test_fermion_evolution_and_rendering_coverage():
    shifts = np.arange(-6, 7, dtype=float)
    lepton_ratios, up_ratios, down_ratios, v_ckm, jarlskog = scenarios.standard_model_benchmark(shifts)
    masses = scenarios.generation_masses_from_torus(scenarios.fermion_torus_tau_i, scenarios.fermion_mass_scale, shifts)
    ring, places, spacing = scenarios.fermion_ring(48, 18.0)
    mass_envelopes, flavour_envelopes, carrier_angles = scenarios.packet_profiles(
        places, -4.0, 1.4, 1.8, scenarios.launch_momentum,
    )
    initial_mass = core.generation_packets(
        ring, mass_envelopes, carrier_angles, spacing, scenarios.launch_momentum, masses,
    )
    initial_flavour = core.weak_flavour_fermion(
        ring, flavour_envelopes, carrier_angles, spacing, scenarios.launch_momentum, masses[0], v_ckm,
    )
    states = list(core.evolve_three_generations(
        ring, initial_mass, initial_flavour, masses, spacing, 0.04, 2, 3,
    ))

    # The packets keep their weight on the cells, and the initial weak flavour is purely first generation.
    initial_weight = (core.cell_duality(states[0][1]) & states[0][1]).select[0].sum() * spacing
    assert (initial_weight - 1).abs() < 1e-12
    initial_weak = core.flavour_densities(states[0][1], v_ckm, ring)
    assert initial_weak[1].sites.sum() * spacing < 1e-14
    final_weights = (core.cell_duality(states[-1][0]) & states[-1][0]).select[0] * spacing
    assert ((final_weights - 1).abs() < 1e-2).all()

    # Animation frame, 3D GPU torus figure, levels chart, and four-panel chart render cleanly without saving.
    frame = next(render.propagation_frames(ring, places[0], v_ckm, -4.0, 0.08, states[:1]))
    assert frame.shape == (render.propagation_size[1], render.propagation_size[0], 3)
    assert frame.dtype == np.uint8

    x1_surface, x2_surface = scenarios.torus_grid(16, 12)
    left_surface = core.torus_zero_mode_basis(3, x1_surface, x2_surface, 0.0, 0.0, 0.0, 2.0, shifts[:11])
    higgs_surface = core.torus_zero_mode(6, 0, x1_surface, x2_surface, 0.0, -0.08, 0.0, 2.0, shifts[:11])
    fig_torus = render.torus_modes_figure(left_surface, higgs_surface)
    plt.close(fig_torus)

    index_results = scenarios.index_scan(6, (1, 2), 4)
    mini_levels = core.stack([eigenvalues / (2 * np.pi * n_flux) for n_flux, eigenvalues, _ in index_results])
    fig_levels = render.levels_figure(np.array([1, 2]), mini_levels)
    plt.close(fig_levels)

    mini_tau = np.array([0.8, 1.8, 2.62])
    mini_sweep = scenarios.hierarchy_sweep(mini_tau, scenarios.lepton_dz2, scenarios.tau_r_benchmark, shifts[:11])
    fig_chart = render.physics_tests_figure(
        index_results,
        mini_tau, mini_sweep, scenarios.tau_i_benchmark,
        lepton_ratios, up_ratios, down_ratios,
        scenarios.pdg_lepton_ratios, scenarios.pdg_up_ratios, scenarios.pdg_down_ratios,
        v_ckm, jarlskog, scenarios.pdg_ckm_abs, scenarios.pdg_jarlskog,
    )
    plt.close(fig_chart)
