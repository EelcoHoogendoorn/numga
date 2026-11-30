"""Pure-real geometric-algebra Kaplan–Shamir domain-wall chiral fermions, doubler elimination,
exponential chiral protection, live simplicial weak scattering, split-fermion Yukawa hierarchies,
4+1D Weyl chirality algebra, and planar cubical MultiChain domain walls."""

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.domain_wall import core, planar, planar_render, planar_scenarios, render, scenarios
from numga import stack
from numga.topology import Cubical


def test_doubler_elimination_and_exponential_chiral_protection():
    # Naive r_x = 0 retains a Brillouin-zone doubler at k_x = pi, while Kaplan-Shamir r_x = 1 gaps it cleanly.
    wavenumbers = np.array([0.0, 0.5, np.pi])
    interval = core.interval_domain(8)
    naive_e, _, _ = core.dispersion_bands(interval, wavenumbers, 0.55, 0.0, 1.0)
    wilson_e, wilson_chi, wilson_s = core.dispersion_bands(interval, wavenumbers, 0.55, 1.0, 1.0)
    assert naive_e[2].abs().min() < 2e-3
    assert wilson_e[2].abs().min() > 1.40
    assert wilson_e[0].abs().min() < 2e-3

    # At k_x = 0.5, opposite chiral modes localize onto s = 0 and s = L_s - 1.
    low_pos = (wilson_e[1] - np.sin(0.5)).abs().argmin()
    low_neg = (wilson_e[1] + np.sin(0.5)).abs().argmin()
    assert wilson_chi[1, low_pos] > 0.95
    assert wilson_s[1, low_pos] < 1.5
    assert wilson_chi[1, low_neg] < -0.95
    assert wilson_s[1, low_neg] > 5.5

    # Residual chiral-mixing mass decays exponentially as M (2 - M) (1 - M)^{L_s}.
    lengths = (4, 8, 12, 16)
    m_res, overlaps = core.residual_mass_scan(lengths, 0.50, 1.0)
    analytic = 0.50 * 1.50 * (0.50 ** np.asarray(lengths, dtype=float))
    assert ((m_res / analytic - 1).abs() < 0.02).all()
    assert (overlaps[1:] < overlaps[:-1]).all()


def test_split_fermion_hierarchy_and_5d_chirality_algebra():
    # Separated domain-wall kinks suppress uniform-Higgs Yukawa coupling monotonically across decades.
    interval = core.interval_domain(32)
    seps = np.array([0.0, 6.0, 12.0, 16.0])
    yukawas = core.split_fermion_scan(interval, seps, 0.50, 0.80, 1.0)
    assert yukawas[0] > 0.90
    assert yukawas[-1] < 1e-3
    assert (yukawas[1:] < yukawas[:-1]).all()

    # 4+1D real Weyl chirality operator in Algebra("x+y+z+t-s+a+") satisfies all six algebraic identities.
    for residual in core.verify_5d_chirality_algebra():
        assert residual < 1e-13


def test_live_simplicial_weak_scattering_and_rendering_coverage():
    n_x, n_s = 36, 8
    slab = core.slab_domain(n_x, n_s)
    barrier_angles = core.weak_link_profile(n_x, n_s, 18.0, 3.0, 0.5 * np.pi, 3.5, 0.9)
    weak_links = core.weak_link_rotors(n_x, n_s, 18.0, 3.0, 0.5 * np.pi, 3.5, 0.9)
    initial = core.initial_wall_packets(slab, 0.50, 8.0, 28.0, 3.0)
    states = list(core.evolve_domain_wall(slab, initial, weak_links, 0.50, 1.0, 1.0, 0.20, 4, 24))

    u_final, d_final, chi_final, mean_s_final = core.slab_observables(states[-1], slab)
    assert ((u_final + d_final - 1).abs() < 1e-4).all()
    assert u_final[0] > 0.95
    assert u_final[1] < 5e-3
    assert chi_final[0] > 0.95
    assert chi_final[1] < -0.95
    assert mean_s_final[0] < 1.2
    assert mean_s_final[1] > n_s - 2.2

    # Animation frame, profile figure, and four-panel chart render cleanly without saving files.
    frame = next(render.chirality_frames(n_x, n_s, barrier_angles, states[:1]))
    assert frame.shape == (render.chirality_size[1], render.chirality_size[0], 3)
    assert frame.dtype == np.uint8

    _, slab_l, slab_r, _ = core.shamir_wall_modes(core.interval_domain(n_s), 0.50, 1.0)
    split_int = core.interval_domain(24)
    kink_l, kink_r, _ = core.split_fermion_modes(split_int, 9.5, 13.5, 0.50, 0.80, 1.0)
    fig_prof = render.profiles_figure(slab_l, slab_r, 0.50, kink_l, kink_r, 9.5, 13.5, 0.50, 0.80)
    plt.close(fig_prof)

    mini_k = np.linspace(-np.pi, np.pi, 9)
    naive_e, naive_chi, naive_s, wilson_e, wilson_chi, wilson_s = scenarios.dispersion_comparison(6, mini_k, 0.55, 1.0)
    lengths = (4, 6, 8)
    m_res, overlaps = core.residual_mass_scan(lengths, 0.50, 1.0)
    mini_seps = np.array([0.0, 4.0, 8.0])
    mini_y = core.split_fermion_scan(split_int, mini_seps, 0.50, 0.80, 1.0)
    obs = [core.slab_observables(st, slab) for st in states[:3]]
    u_hist = np.arange(3, dtype=float)
    fig_tests = render.physics_tests_figure(
        mini_k, naive_e, naive_chi, naive_s, wilson_e, wilson_chi, wilson_s,
        lengths, m_res, overlaps, 0.50,
        u_hist, stack([o[0][0] for o in obs]), stack([o[0][1] for o in obs]),
        mini_seps, mini_y, 0.50, scenarios.pdg_lepton_ratios,
    )
    plt.close(fig_tests)


def test_pulses_on_two_walls_step_and_draw():
    cubical = Cubical.torus((16, 8))
    positions = planar_scenarios.plane_positions(cubical)
    box_span = (cubical.shape[0] * planar_scenarios.spacing, cubical.shape[1] * planar_scenarios.spacing)
    wall_flip = planar.wall_flip_map(cubical, positions, planar_scenarios.spacing, box_span)
    wall_chirality = planar.wall_chirality_map(cubical, wall_flip)
    wall_masses = planar_scenarios.walls(cubical, positions)
    rate = planar.electron_rate(cubical, wall_masses, planar_scenarios.spacing)
    initial = planar_scenarios.pulses(cubical, positions, wall_chirality)
    states = list(planar.electron_states(cubical, rate, initial, planar_scenarios.step, 1, 1))
    frames = list(planar_render.halves_frames(
        cubical, positions, (planar.half_strengths(cubical, wall_chirality, electron) for electron in states),
    ))
    panel_height = planar_render.grid_camera(positions).shape[0]
    assert len(frames) == 2 and frames[0].shape == (2 * panel_height + planar_render.panel_gap, planar_render.n_pixels, 3)
    plt.close(planar_render.mass_figure(cubical, positions, wall_masses[0], planar_scenarios.mass))


def test_the_bound_mass_falls_with_the_walls_distance():
    energies = planar_scenarios.bound_energies()
    falls = energies[1:] / energies[:-1]
    assert ((falls / np.exp(-planar_scenarios.mass * 2 * planar_scenarios.spacing) - 1).abs() < 0.05).all()
    plt.close(planar_render.distance_figure(planar_scenarios.distances, energies, planar_scenarios.lepton_mass_ratios))
