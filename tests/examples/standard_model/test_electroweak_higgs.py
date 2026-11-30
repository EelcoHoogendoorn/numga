"""Real geometric-algebra electroweak symmetry breaking, Higgs mechanism, custodial symmetry,
chiral Yukawa mass splitting, local gauge covariance, mirror-asymmetric weak scattering, and
rendering."""

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.electroweak_higgs import core, render, scenarios
from numga import stack
from numga.topology import Cubical


def test_so4_chiral_split_higgs_mechanism_and_custodial_symmetry():
    sd_values, su2_r, su2_l = core.so4_chiral_split()
    assert len(su2_l) == 3
    assert len(su2_r) == 3
    assert ((sd_values[:3] + 1).abs() < 1e-12).all()
    assert ((sd_values[3:] - 1).abs() < 1e-12).all()
    assert (su2_l[:, None].commutator(su2_r[None, :]).scalar_norm_squared() < 1e-12).all()
    assert (core.left_planes[0].commutator(core.left_planes[1]) + core.left_planes[2]).scalar_norm_squared() < 1e-28
    assert (core.right_planes[0].commutator(core.right_planes[1]) + core.right_planes[2]).scalar_norm_squared() < 1e-28
    assert ((core.left_planes[2] + core.right_planes[2]) - core.charge_plane).scalar_norm_squared() < 1e-28

    # Verify exact m_gamma == 0, m_W, m_Z = m_W / cos(theta_W), and custodial rho == 1 across Weinberg angles.
    angles = np.array([0.10, scenarios.sin2_theta_w, 0.375, 0.55])
    mass_sweep, rho_sweep = scenarios.weinberg_angle_sweep(angles, scenarios.g_weak, scenarios.higgs_vev)
    m_w_exact = scenarios.g_weak * scenarios.higgs_vev / 2
    for index, sin2_val in enumerate(angles):
        cos_val = np.sqrt(1.0 - sin2_val)
        m_z_exact = m_w_exact / cos_val
        assert mass_sweep[index, 0] < 1e-14
        assert (mass_sweep[index, 1] - m_w_exact).abs() < 1e-14
        assert (mass_sweep[index, 2] - m_w_exact).abs() < 1e-14
        assert (mass_sweep[index, 3] - m_z_exact).abs() < 1e-14
        assert (rho_sweep[index] - 1).abs() < 1e-14

    # Photon connection eigenmode lies directly along charge_plane = mv.de, commutes with mv.s, and is metric-orthonormal.
    _, modes, _ = core.gauge_boson_spectrum(scenarios.g_weak, scenarios.g_hyper, scenarios.higgs_vev)
    ew_metric = core.vacuum_gauge_metric(scenarios.g_weak, scenarios.g_hyper)
    assert modes[0].commutator(scenarios.higgs_vev * core.vacuum_axis).scalar_norm_squared() < 1e-28
    assert ((modes[0].normalized() & core.charge_plane.dual()).abs() - 1).abs() < 1e-14
    gram = modes[:, None] & ew_metric(modes)[None, :]
    assert ((gram - np.eye(4)).abs() < 1e-14).all()


def test_local_electroweak_gauge_covariance_and_split_yukawa_dispersion():
    down_left = core.down_doublet_seed()
    up_left = down_left * core.left_planes[0]
    down_right = core.spatial_mirror(down_left)
    up_right = core.spatial_mirror(up_left)

    # Full local electroweak covariance on covariant derivatives of H and lepton, and split Yukawa masses y_u != y_d.
    y_bl = -0.5
    alpha = np.array([0.37, -0.52, 0.29])
    beta = 0.43
    u_internal = (0.5 * (alpha * core.left_planes).sum(axis=0)).exp() * (0.5 * beta * core.right_planes[2]).exp()
    u_bl = (-y_bl * beta * core.charge_plane).exp()

    w_tan = np.array([-0.41, 0.23, 0.61])
    y_tan = -0.33
    omega_internal = 0.5 * ((w_tan * core.left_planes).sum(axis=0) + y_tan * core.right_planes[2])
    d_u_internal = omega_internal * u_internal
    d_u_internal_rev = -u_internal.reverse() * omega_internal
    d_u_bl = (-y_bl * y_tan * core.charge_plane) * u_bl

    w_field = np.array([0.4, -0.3, 0.7])
    b_field = -0.5
    boson = scenarios.g_weak * (w_field * core.left_planes).sum(axis=0) + scenarios.g_hyper * b_field * core.right_planes[2]
    higgs = 1.3 * core.mv.s - 0.7 * core.mv.a + 0.5 * core.mv.d + 0.9 * core.mv.e
    d_higgs = 0.2 * core.mv.s + 0.6 * core.mv.a - 0.4 * core.mv.d + 0.1 * core.mv.e
    lepton = up_left + 0.7 * down_left - 0.4 * up_right + 1.1 * down_right
    d_lepton = -0.5 * up_left + 0.9 * down_left + 0.8 * up_right - 0.3 * down_right

    cov_higgs = d_higgs + boson.commutator(higgs)
    cov_lepton = d_lepton + core.fermion_gauge_action(lepton, boson, y_bl)

    higgs_p = u_internal >> higgs
    lepton_p = u_bl * lepton * u_internal.reverse()
    boson_p = (u_internal >> boson) - 2 * omega_internal
    d_higgs_p = d_u_internal * higgs * u_internal.reverse() + u_internal * d_higgs * u_internal.reverse() + u_internal * higgs * d_u_internal_rev
    d_lepton_p = d_u_bl * lepton * u_internal.reverse() + u_bl * d_lepton * u_internal.reverse() + u_bl * lepton * d_u_internal_rev

    cov_higgs_p = d_higgs_p + boson_p.commutator(higgs_p)
    cov_lepton_p = d_lepton_p + core.fermion_gauge_action(lepton_p, boson_p, y_bl)

    assert (cov_higgs_p - (u_internal >> cov_higgs)).scalar_norm_squared() < 1e-26
    lepton_cov_err = cov_lepton_p - u_bl * cov_lepton * u_internal.reverse()
    assert (core.dirac_adjoint(lepton_cov_err) * lepton_cov_err).select[0] < 1e-26

    # Split Yukawa covariance (massless neutrino y_u = 0 paired with massive electron y_d = 0.85).
    yuk_lhs = core.yukawa_mass(lepton_p, higgs_p, scenarios.y_neutrino, scenarios.y_electron)
    yuk_rhs = u_bl * core.yukawa_mass(lepton, higgs, scenarios.y_neutrino, scenarios.y_electron) * u_internal.reverse()
    yuk_err = core.mv.t * (yuk_lhs - yuk_rhs)
    assert (core.dirac_adjoint(yuk_err) * yuk_err).select[0] < 1e-26

    # Exact relativistic dispersion before symmetry breaking (H = 0) and after (H = v * s) with split Yukawa masses.
    k_val = 1.3
    h_vev = scenarios.higgs_vev * core.vacuum_axis
    for fermion, h_bg, y_val in (
        (down_left + down_right, 0 * core.vacuum_axis, scenarios.y_electron),
        (up_left + up_right, h_vev, scenarios.y_neutrino),
        (down_left + down_right, h_vev, scenarios.y_electron),
    ):
        dt_1 = -core.mv.zt * (k_val * core.chiral_phase(fermion)) + core.mv.t * core.yukawa_mass(
            fermion, h_bg, scenarios.y_neutrino, scenarios.y_electron,
        )
        dt_2 = -core.mv.zt * (k_val * core.chiral_phase(dt_1)) + core.mv.t * core.yukawa_mass(
            dt_1, h_bg, scenarios.y_neutrino, scenarios.y_electron,
        )
        m_eff = 0.0 if h_bg.scalar_norm_squared() < 1e-12 else y_val * scenarios.higgs_vev
        disp_err = dt_2 + (k_val ** 2 + m_eff ** 2) * fermion
        assert (core.dirac_adjoint(disp_err) * disp_err).select[0] < 1e-26


def test_v_minus_a_parity_violation_and_z_couplings():
    down_left = core.down_doublet_seed()
    down_mirror = core.spatial_mirror(down_left)
    down_parity = core.spatial_parity(down_left)

    # Spatial mirror reverses spin along z while keeping velocity along +z; full parity reverses velocity while keeping spin.
    _, vel_l, spin_l = core.chiral_observables(down_left)
    _, vel_m, spin_m = core.chiral_observables(down_mirror)
    _, vel_p, spin_p = core.chiral_observables(down_parity)
    assert (vel_l[2] - 1).abs() < 1e-14
    assert (spin_l[2] + 0.5).abs() < 1e-14
    assert (vel_m[2] - 1).abs() < 1e-14
    assert (spin_m[2] - 0.5).abs() < 1e-14
    assert (vel_p[2] + 1).abs() < 1e-14
    assert (spin_p[2] + 0.5).abs() < 1e-14

    # Maximal weak parity violation: W couples exclusively to left-handed states and vanishes identically on mirrored states.
    for plane in (core.left_planes[0], core.left_planes[1]):
        assert (core.dirac_adjoint(down_left * plane) * (down_left * plane)).select[0] > 0.99
        assert (core.dirac_adjoint(down_mirror * plane) * (down_mirror * plane)).select[0] < 1e-30
        assert (core.dirac_adjoint(down_parity * plane) * (down_parity * plane)).select[0] < 1e-30

    # Exact Standard Model electric charges Q and chiral Z^0 couplings (g_L, g_R) for (nu, e, u, d).
    _, modes, _ = core.gauge_boson_spectrum(scenarios.g_weak, scenarios.g_hyper, scenarios.higgs_vev)
    charges, g_left, g_right, w_couplings = scenarios.standard_model_z_couplings(modes, scenarios.g_weak, scenarios.g_hyper)
    expected_q = np.array([0.0, -1.0, 2.0 / 3.0, -1.0 / 3.0])
    expected_t3l = np.array([0.5, -0.5, 0.5, -0.5])
    assert ((charges - expected_q).abs() < 1e-14).all()
    assert ((g_left - (expected_t3l - expected_q * scenarios.sin2_theta_w)).abs() < 1e-14).all()
    assert ((g_right - (-expected_q * scenarios.sin2_theta_w)).abs() < 1e-14).all()
    assert (w_couplings[0] - 1).abs() < 1e-14
    assert w_couplings[1] < 1e-14


def test_pdes_and_rendering_coverage():
    # Minimal-size coupled gauge-Higgs step, energy check, and frame render.
    masses, modes, _ = core.gauge_boson_spectrum(scenarios.g_weak, scenarios.g_hyper, scenarios.higgs_vev)
    ew_metric = core.vacuum_gauge_metric(scenarios.g_weak, scenarios.g_hyper)
    compliance = core.vacuum_gauge_compliance(scenarios.g_weak, scenarios.g_hyper)
    boson_topology = Cubical.torus((32,))
    boson_spacing = 12.0 / 32
    boson_positions = core.site_positions(boson_topology, boson_spacing)
    init_boson, init_higgs = scenarios.boson_pulse_initial_state(
        boson_topology, boson_spacing, modes, scenarios.higgs_vev, 0.8, 0.03,
    )
    e_initial = core.gauge_higgs_energy(
        init_boson, 0 * init_boson, init_higgs, 0 * init_higgs,
        ew_metric, scenarios.lambda_higgs, scenarios.higgs_vev, boson_topology, boson_spacing,
    )
    assert e_initial > 0
    boson_states = list(
        core.gauge_higgs_evolution(
            init_boson, init_higgs, compliance, scenarios.lambda_higgs, scenarios.higgs_vev,
            boson_topology, boson_spacing, 0.04, 2, 4,
        )
    )
    boson_frame = next(
        render.boson_pulses_frames(boson_positions, modes, ew_metric, scenarios.higgs_vev, 0.08, 0.03, boson_states[:1])
    )
    assert boson_frame.shape == (render.boson_pulses_size[1], render.boson_pulses_size[0], 3)
    assert boson_frame.dtype == np.uint8

    # Minimal-size chiral weak barrier step and frame render verifying exact zero right-handed flip.
    chiral_topology = Cubical.torus((32,))
    chiral_spacing = 12.0 / 32
    chiral_positions = core.site_positions(chiral_topology, chiral_spacing)
    init_l, init_r, w_boson, w_prof = scenarios.chiral_barrier_setup(
        chiral_topology, chiral_spacing, scenarios.g_weak, -2.0, 0.8, 1.0,
    )
    chiral_states = list(core.chiral_barrier_evolution(init_l, init_r, w_boson, chiral_topology, chiral_spacing, 0.04, 2, 2))
    u_r_final, _ = core.flavor_densities(chiral_states[-1][1])
    assert u_r_final.sites.sum() < 1e-28
    chiral_frame = next(render.chirality_barrier_frames(chiral_positions, w_prof, chiral_states[:1]))
    assert chiral_frame.shape == (render.chirality_size[1], render.chirality_size[0], 3)
    assert chiral_frame.dtype == np.uint8

    # Three-panel verification chart renders cleanly at minimal sweep size without saving to disk.
    mini_angles = np.array([0.05, scenarios.sin2_theta_w, 0.55])
    mass_sweep, rho_sweep = scenarios.weinberg_angle_sweep(mini_angles, scenarios.g_weak, scenarios.higgs_vev)
    ks = np.array([0.0, 1.0, 2.0])
    m_h = np.sqrt(2 * scenarios.lambda_higgs) * scenarios.higgs_vev
    exact_m = stack((masses[0], masses[1], masses[3], core.mv.scalar() * m_h))
    measured = stack([(ks ** 2 + exact_m[k].squared()).square_root() for k in range(4)])
    _, g_left, g_right, _ = scenarios.standard_model_z_couplings(modes, scenarios.g_weak, scenarios.g_hyper)
    flips = core.mv.scalar() * np.array([1.0, 0.0])
    fig = render.physics_tests_figure(
        mini_angles, mass_sweep, rho_sweep, scenarios.sin2_theta_w,
        ks, measured, exact_m, g_left, g_right, flips,
    )
    plt.close(fig)


def test_higgs_line_and_rendering_coverage():
    # A short run of the Higgs field on a small periodic line with edge rotors, a frame, and its chart.
    topology = Cubical.torus((24,))
    tail, head = topology.incidence[1, 0]
    positions = core.site_positions(topology, scenarios.boson_spacing)
    edge_positions = tail * positions
    directions = stack((core.mv.s, core.mv.a, core.mv.d, core.mv.e))
    compliance = (scenarios.line_strengths ** 2)[:, None] * core.vacuum_gauge_compliance(scenarios.g_weak, scenarios.g_hyper)
    states = list(core.higgs_line_evolution(
        scenarios.rippled_higgs(topology, scenarios.boson_spacing, directions),
        scenarios.unturned_links(topology),
        compliance, topology, scenarios.boson_spacing, scenarios.lambda_higgs, scenarios.higgs_vev, scenarios.boson_dt, 2, 2,
    ))
    slopes = [((links >> (head * higgs)) - (tail * higgs)) / scenarios.boson_spacing for higgs, _, links, _ in states]
    frame = next(render.higgs_line_frames(
        edge_positions, directions, scenarios.boson_frame_dt, scenarios.line_slope_scale, slopes,
    ))
    assert frame.shape == (render.boson_pulses_size[1], render.boson_pulses_size[0], 3)
    wavenumbers = np.array([0.5, 1.0])
    rates = core.mv.scalar() * np.ones((2, 4, 2))
    plt.close(render.higgs_masses_figure(wavenumbers, rates, np.array([0.0, 0.8, 0.9, 1.25])))


def test_neutral_currents_and_neutrino_mass_coverage():
    # A short run of four fermions beside a Z boson hill and of three neutrinos on small periodic lines.
    rest_topology = Cubical.torus((16,))
    rest_positions = core.site_positions(rest_topology, scenarios.rest_spacing)
    hill = scenarios.z_hill(rest_topology, scenarios.rest_spacing)
    z_plane = (1 - scenarios.sin2_theta_w) * core.left_planes[2] - scenarios.sin2_theta_w * core.right_planes[2]
    z_boson = hill * z_plane
    seeds = scenarios.left_handed_seeds()
    at_rest = scenarios.rest_envelope(rest_topology, scenarios.rest_spacing) * core.positive_energy(
        seeds, core.mv.t * seeds * core.vacuum_axis, 1.0,
    )
    rest_states = list(core.neutral_current_evolution(
        at_rest, z_boson, scenarios.half_baryon_minus_lepton, 1.0, rest_topology, scenarios.rest_spacing, 0.05, 1, 2,
    ))
    frame = next(render.neutral_current_frames(
        rest_positions, scenarios.rest_view, hill,
        [core.observer_density(fermion) for fermion in rest_states],
    ))
    assert frame.shape == (render.chirality_size[1], render.chirality_size[0], 3)
    plt.close(render.neutral_drift_figure(np.array([0.25, -0.02, 0.1, -0.17]), core.mv.scalar() * np.array([-1.0, 0.1, -0.4, 0.7])))

    moving_topology = Cubical.torus((16,))
    moving_positions = core.site_positions(moving_topology, 0.5)
    tail, head = moving_topology.incidence[1, 0]
    slope = (tail.adjugate() * head - head.adjugate() * tail) / (2.0 * 0.5)
    launched = scenarios.moving_carrier(moving_topology, 0.5) * seeds[0]
    moving = core.positive_energy(launched, core.free_rate(launched, scenarios.neutrino_masses, slope), np.array([1.0, 2.0, 4.0]))
    moving_states = list(core.massive_neutrino_evolution(moving, scenarios.neutrino_masses, slope, 0.05, 1, 2))
    halves = [tuple(core.observer_density(half) for half in core.chiral_halves(neutrino)) for neutrino in moving_states]
    frame = next(render.massive_neutrino_frames(moving_positions, scenarios.moving_view, scenarios.moving_start, 0.2, halves))
    assert frame.shape == (render.chirality_size[1], render.chirality_size[0], 3)
    plt.close(render.right_share_figure(core.mv.scalar() * np.array([1.0, 0.7, 0.45]), core.mv.scalar() * np.array([0.0, 0.15, 0.28])))
