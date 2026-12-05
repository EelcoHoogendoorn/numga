"""Tests verify algebraic and variational identities, closed-box energy conservation, dipole
emission damping beside a one-way control, two-electron retarded scattering with discrete Gauss
conservation, three-dimensional `^4He` Hartree–Maxwell screening and correlated recoil, planar
`Cubical` `MultiChain` two-charge dynamics, and GPU and chart rendering in memory."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.two_way_qed import core, planar, planar_render, planar_scenarios, render, scenarios
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical


def test_unified_6d_algebra_variational_noether_and_maxwell_identities():
    """On flat 2D and 3D simplicial topologies inside `x+y+z+t-s+a+`, coboundary squares to zero,
    magnetic stiffness annihilates interior vertex gradients, `-dE_electron / d potential` matches
    `electron_noether_current` identically, and midpoint stepping conserves norm and continuity."""
    dom2 = scenarios.disk_domain(radius=4.0, n_divisions=4)
    mx2 = core.maxwell_operators(dom2)
    V2, E2, _ = dom2.n_elements
    assert len(dom2.topology.coboundary * dom2.topology.coboundary) == 0

    rng = np.random.default_rng(19)
    phi_int = core.mv.scalar(rng.standard_normal((len(dom2.topology.interior[0]), 1))).field()  # Scalar+[V_interior]
    assert mx2.magnetic_stiffness(mx2.d0_interior(phi_int)).antinorm().batch().max() < 1e-12

    a_edge = core.mv.scalar(rng.standard_normal((E2, 1)) * 0.25).field()      # Scalar+[E]
    phi_v = core.mv.scalar(rng.standard_normal((V2, 1)) * 0.20).field()       # Scalar+[V]
    phi_chain = dom2.topology.vertex_average(MultiChain(phi_v))
    quarter_direction = core.quarter_turn >> core.phase_direction             # [] Electron-
    electron_a = MultiChain(*(
        (
            core.phase_direction * rng.standard_normal(count)
            + quarter_direction * rng.standard_normal(count)
        ).field()
        for count in dom2.n_elements
    ))
    electron_b = MultiChain(*(
        (
            core.phase_direction * rng.standard_normal(count)
            + quarter_direction * rng.standard_normal(count)
        ).field()
        for count in dom2.n_elements
    ))
    charge, mass, dt = -1.6, 1.8, 0.04
    ops = core.electron_operators(dom2, a_edge, charge, mass)

    # Variational derivative identity: `-d E_electron / d a_edge == electron_noether_current`.
    j_edge = core.electron_noether_current(dom2, ops, 2.0 * electron_a, electron_b, charge)  # Antiscalar-[E]
    da = core.mv.scalar(rng.standard_normal((E2, 1))).field()                 # Scalar+[E]
    eps = 1e-6
    e_p = core.electron_energy(core.electron_operators(dom2, a_edge + eps * da, charge, mass), phi_chain, electron_a, electron_b, charge)  # [] Scalar+
    e_m = core.electron_energy(core.electron_operators(dom2, a_edge - eps * da, charge, mass), phi_chain, electron_a, electron_b, charge)  # [] Scalar+
    fd_deriv = -(e_p - e_m) / (2.0 * eps)                                     # [] Scalar+
    j_pair = (da & j_edge).sites.sum()                                        # [] Scalar+
    assert (fd_deriv - j_pair).abs() / j_pair.abs() < 1e-8

    # Norm preservation and discrete finite-step Noether continuity under midpoint stepping.
    n0 = core.electron_norm_squared(ops, electron_a, electron_b)              # [] Scalar+
    a1, b1, j_half = core.midpoint_electron_step(dom2, ops, phi_chain, electron_a, electron_b, charge, dt, 14)
    n1 = core.electron_norm_squared(ops, a1, b1)                              # [] Scalar+
    assert (n1 - n0).abs() / n0 < 1e-13
    rho0 = core.electron_charge_density(dom2, ops, electron_a, electron_b, charge)  # Antiscalar-[V]
    rho1 = core.electron_charge_density(dom2, ops, a1, b1, charge)            # Antiscalar-[V]
    cont_err = ((rho1 - rho0) / dt - (dom2.topology.d[0].adjugate() * j_half)).antinorm().batch().max()  # [] Scalar+
    assert cont_err / (rho0.antinorm().batch().max() / dt) < 1e-12

    # Three-dimensional graded simplicial ball satisfies gauge invariance and transverse orthogonality.
    dom3 = scenarios.graded_ball_domain(radius=6.0, levels=1, n_layers=3, radial_power=1.3)
    mx3 = core.maxwell_operators(dom3)
    phi3 = core.mv.scalar(rng.standard_normal((len(dom3.topology.interior[0]), 1))).field()  # Scalar+[V_interior]
    assert mx3.magnetic_stiffness(mx3.d0_interior(phi3)).antinorm().batch().max() < 1e-12
    pi_rand = core.mv.scalar(rng.standard_normal((len(dom3.topology.interior[1]), 1))).field().dual()  # Antiscalar-[E_interior]
    pi_trans = core.project_transverse_momentum(mx3, pi_rand)                 # Antiscalar-[E_interior]
    assert (mx3.d0_interior.adjugate()(pi_trans)).antinorm().batch().max() < 1e-12


def test_radiative_damping_closed_box_energy_and_open_decay():
    """Closed-cavity evolution conserves `E_electron + E_photon` to `< 1e-4`, while an outer sponge
    drives two-way `2p` occupancy decay beside a flat one-way control."""
    rad = scenarios.run_radiative_decay(
        n_frames_open=10, n_substeps_open=8, n_frames_closed=8, n_substeps_closed=10, n_divisions=10,
    )
    e_total_closed = rad.e_elec_closed + rad.e_em_closed                      # [...] Scalar+
    assert (e_total_closed - e_total_closed[0]).abs().max() < 1e-4
    assert rad.e_em_closed.max() > 1e-3
    assert rad.p2p_two_way[-1] < rad.p2p_two_way[0] - 0.01
    assert (rad.p2p_one_way - rad.p2p_one_way[0]).abs().max() < 1e-11


def test_two_electron_retarded_scattering_deflection_and_gauss():
    """Mutually coupled electron pulses repel for like charges, attract for opposite charges,
    conserve both discrete Gauss laws directly from local Noether currents, and preserve norms."""
    sc = scenarios.run_moller_scattering(n_frames=14, n_substeps=4, n_rings=8)
    assert sc.theta_repel > sc.theta_free + 1.0
    assert sc.theta_attract < sc.theta_free - 1.0
    assert sc.gauss_repel.max() < 1e-12
    assert sc.gauss_attract.max() < 1e-12
    assert sc.norm_drift_repel.max() < 1e-12
    assert sc.norm_drift_attract.max() < 1e-12


def test_helium_3d_screening_correlated_recoil_and_render_smoke():
    """Self-consistent 3D `^4He` Hartree–Maxwell screening expands `r_rms` and lifts `E_1` below
    `Z = 2`; live coupled evolution drives Electron 2 in anti-phase while conserving Gauss's law and
    total energy; all three GPU renderers and the four-panel diagnostic chart render cleanly in memory."""
    he = scenarios.run_helium_screening_and_dynamics(n_frames=6, n_substeps=8, n_layers=5, n_hartree_iters=6)
    assert he.hartree.rms_radius_screened > he.hartree.rms_radius_unscreened * 1.08
    assert he.hartree.energy_screened > he.hartree.energy_unscreened + 0.02
    assert 1.2 < he.hartree.effective_charge < 1.9
    assert he.x2_coupled[-1] < he.x2_uncoupled[-1]
    assert (he.e_total_coupled - he.e_total_coupled[0]).abs().max() < 5e-4
    assert he.gauss_coupled.max() < 1e-12

    # Smoke-render one frame of all three GPU scenes and the four-panel chart in memory.
    rgb_he = next(render.render_helium_frames(
        he.domain, he.coupled_frames[:1], he.uncoupled_frames[:1], out_shape=(64, 64), samples_per_side=1,
    ))
    assert rgb_he.shape == (64, 64 * 2 + render.panel_gap, 3) and rgb_he.dtype == np.uint8

    rad = scenarios.run_radiative_decay(
        n_frames_open=2, n_substeps_open=4, n_frames_closed=2, n_substeps_closed=4, n_divisions=10,
    )
    rgb_rad = next(render.render_radiative_decay_frames(
        rad.domain, rad.two_way_frames[:1], rad.one_way_frames[:1], scenarios.rad_sponge_radius, n_pixels=64,
    ))
    assert rgb_rad.shape == (64, 64 * 2 + render.panel_gap, 3) and rgb_rad.dtype == np.uint8

    sc = scenarios.run_moller_scattering(n_frames=2, n_substeps=2, n_rings=6)
    rgb_sc = next(render.render_moller_scattering_frames(
        sc.domain, sc.repel_frames[:1], sc.attract_frames[:1], scenarios.scat_impact_half, n_pixels=64,
    ))
    assert rgb_sc.shape == (64, 64 * 2 + render.panel_gap, 3) and rgb_sc.dtype == np.uint8

    fig = render.diagnostics_figure(
        rad_times_open=rad.times_open,
        p2p_two_way=rad.p2p_two_way,
        p1s_two_way=rad.p1s_two_way,
        p2p_one_way=rad.p2p_one_way,
        rad_times_closed=rad.times_closed,
        e_elec_closed=rad.e_elec_closed,
        e_em_closed=rad.e_em_closed,
        scat_times=sc.times,
        free_centroids=sc.free_centroids_1,
        repel_centroids=sc.repel_centroids_1,
        attract_centroids=sc.attract_centroids_1,
        theta_repel=sc.theta_repel,
        theta_attract=sc.theta_attract,
        gauss_repel=sc.gauss_repel,
        gauss_attract=sc.gauss_attract,
        shell_radii=he.shell_radii,
        shell_prob_unscreened=he.shell_prob_unscreened,
        shell_prob_screened=he.shell_prob_screened,
        rms_unscreened=he.hartree.rms_radius_unscreened,
        rms_screened=he.hartree.rms_radius_screened,
        effective_charge=he.hartree.effective_charge,
        he_times=he.times,
        x1_coupled=he.x1_coupled,
        x2_coupled=he.x2_coupled,
        x2_uncoupled=he.x2_uncoupled,
        e2_coupled=he.e2_coupled,
        e12_coupled=he.e12_coupled,
        e_total_coupled=he.e_total_coupled,
    )
    fig.canvas.draw()
    plt.close(fig)


def test_planar_cubical_two_electrons_and_field_step_and_draw():
    """On a small periodic `Cubical` torus, initial electrostatics satisfies discrete Gauss's law,
    coupled `MultiChain` stepping conserves Gauss's law and total energy, and GPU rendering and
    the separation chart execute cleanly in memory."""
    cubical = Cubical.torus((12, 8))
    _, E, _ = cubical.n_elements
    positions = planar_scenarios.torus_positions(cubical, planar_scenarios.spacing)
    first, second, places = planar_scenarios.two_electrons(cubical, planar_scenarios.spacing)
    density = planar.charge_density(cubical, planar_scenarios.spacing, first, second, planar_scenarios.charges)
    potential = planar.mv.scalar(np.zeros((len(planar_scenarios.charges), E, 1))).field()
    electric = planar.initial_electric(cubical, planar_scenarios.spacing, density)

    # Initial electric field satisfies discrete Gauss's law at every vertex.
    net_density = density - density.sites.sum() / cubical.n_vertices
    assert ((planar.enclosed_charge(cubical, planar_scenarios.spacing, electric) - net_density).abs() < 1e-10).all()

    start = (first, second, potential, electric)
    states = list(planar.coupled_states(
        cubical, planar_scenarios.spacing, planar_scenarios.mass, planar_scenarios.charges,
        start, planar_scenarios.step, 1, 2,
    ))
    end_density = planar.charge_density(cubical, planar_scenarios.spacing, states[-1][0], states[-1][1], planar_scenarios.charges)
    end_net = end_density - end_density.sites.sum() / cubical.n_vertices
    assert ((planar.enclosed_charge(cubical, planar_scenarios.spacing, states[-1][3]) - end_net).abs() < 1e-5).all()

    e0 = planar.total_energy(cubical, planar_scenarios.spacing, planar_scenarios.mass, planar_scenarios.charges, states[0])
    e1 = planar.total_energy(cubical, planar_scenarios.spacing, planar_scenarios.mass, planar_scenarios.charges, states[-1])
    assert ((e1 - e0).abs() < 1e-3 * e0.abs().clip(1.0, None)).all()

    drawn = [
        stack((planar.vertex_densities(cubical, st[0]), planar.vertex_densities(cubical, st[1])), axis=1)
        for st in states
    ]
    frames = list(planar_render.electron_frames(cubical, positions, drawn))
    assert len(frames) == 2
    plt.close(planar_render.distances_figure(planar_scenarios.times[:2], planar_scenarios.centre_distances(places, drawn)))
