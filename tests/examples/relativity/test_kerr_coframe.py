"""Coframe-connection Kerr formulation against gauge-field and metric descriptions."""

import matplotlib.pyplot as plt
import numpy as np

from numga import stack
from examples.relativity.kerr import coframe, core, disk, metric, plumbing, render, scenarios

mv = coframe.mv
time_axis, x_axis, y_axis, z_axis = coframe.time, mv.x.dual(), mv.y.dual(), mv.z.dual()
directions = stack([time_axis, x_axis, y_axis, z_axis])
slices = stack([mv.t, mv.x, mv.y, mv.z])


def events(coordinates):
    return (directions * np.asarray(coordinates, dtype=float)).sum(axis=-1)


def test_analytic_coframe_connection_matches_gauge_rotation_to_machine_precision():
    rng = np.random.default_rng(11)
    coordinates = rng.normal(size=(6, 4))
    coordinates[:, 1:] += np.array([3.5, -2.5, 1.5])
    positions = events(coordinates)
    headings = events(rng.normal(size=(6, 4)))
    mass = 1.0

    for spin_magnitude in (0.0, 0.5, 0.9, 0.99):
        spin = (spin_magnitude * (0.6 * mv.xy + 0.8 * mv.yz)).dual()
        _, profile, null, profile_grad, null_grad, null_curl = coframe.field_components(positions, spin, mass)
        null_plane = -null.dual()
        null_dyad = profile * null * (null_plane & coframe.Antivector)
        coframe_map = coframe.Antivector - null_dyad
        frame_map = coframe.Antivector + null_dyad

        round_trip = frame_map(coframe_map) - coframe.Antivector
        assert (np.abs(round_trip[..., None](directions).kernel) < 1e-14).all()

        pulled_metric = coframe_map.adjugate()(coframe_map.dual_inverse())
        direct_metric = metric.metric(profile, null)
        # Coframe uses mostly-plus `(-, +, +, +)` matching `STA`, opposite in sign to `metric.metric`'s `(+, -, -, -)`.
        assert (np.abs((pulled_metric + direct_metric)[..., None](directions).kernel) < 1e-14).all()
        assert (np.abs((pulled_metric - pulled_metric.adjugate())[..., None](directions).kernel) < 1e-14).all()

        # Torsion-free first structure identity holds to machine precision.
        weight_grad = profile_grad * (coframe.Vector & null) + profile * null_grad.adjugate()(coframe.Vector)
        field = (-(weight_grad ^ null_plane) - profile * null_curl * (coframe.Vector & null))(frame_map.adjugate())
        connection = coframe.frame_connection(profile, null, profile_grad, null_grad, null_curl)
        torsion_lhs = connection[:, None, None](directions[:, None]) & directions[None, :]
        torsion_rhs = connection[:, None, None](directions[None, :]) & directions[:, None]
        field_pair = pulled_metric[:, None, None](
            field[:, None, None].adjugate()(directions[:, None] & directions[None, :])
        )
        assert (np.abs(((torsion_lhs - torsion_rhs) + field_pair).kernel) < 1e-14).all()

        # Local spin connection matches minus the GTG rotation bivector (coframe acts via `+turn.commutator(...)`).
        coframe_turn = coframe.local_connection(profile, null, profile_grad, null_grad, null_curl)(headings)
        gtg_turn = core.rotation(profile, null, profile_grad, null_grad, null_curl, headings)
        assert (np.abs((coframe_turn + gtg_turn).kernel) < 1e-14).all()


def test_position_heading_and_screen_rates_match_hamiltonian_and_christoffel_flows():
    rng = np.random.default_rng(23)
    coordinates = rng.normal(size=(5, 4))
    coordinates[:, 1:] += np.array([-3.0, 2.5, -1.8])
    positions = events(coordinates)
    momenta = (slices * rng.normal(size=(5, 4))).sum(axis=-1)
    orientation = (0.25 * mv.zx - 0.15 * mv.yz).exp()
    mass = 1.0

    for spin_magnitude in (0.0, 0.6, 0.95):
        spin = (spin_magnitude * (0.8 * mv.xy - 0.6 * mv.zx)).dual()
        _, profile, null, profile_grad, null_grad, _ = coframe.field_components(positions, spin, mass)
        headings = core.local_heading(positions, momenta, spin, mass)
        # Coframe `momentum` uses mostly-plus `(-, +, +, +)`, opposite in sign to GTG's `(+, -, -, -)` momentum.
        recovered_momenta = coframe.momentum(positions, headings, spin, mass)
        assert (np.abs((recovered_momenta + momenta).kernel) < 1e-14).all()

        tangent, turn = coframe.flow(positions, headings, spin, mass)
        heading_rate = turn.commutator(headings)
        gtg_tangent, gtg_momentum_rate = core.rates(positions, momenta, spin, mass)
        metric_tangent, metric_momentum_rate = metric.rates(positions, momenta, spin, mass)
        assert (np.abs((tangent - gtg_tangent).kernel) < 1e-14).all()
        assert (np.abs((tangent - metric_tangent).kernel) < 1e-14).all()
        assert (np.abs((gtg_momentum_rate - metric_momentum_rate).kernel) < 1e-14).all()

        # Push `(gtg_tangent, gtg_momentum_rate)` analytically into `d(local_heading)/dlambda` and compare to `heading_rate`.
        null_plane = -null.dual()
        raw = -momenta.dual()
        frame_map = coframe.Antivector + profile * null * (null_plane & coframe.Antivector)
        frame_rate_on_raw = (
            (profile_grad & gtg_tangent) * null * (null_plane & raw)
            + profile * null_grad(gtg_tangent) * (null_plane & raw)
            + profile * null * (-null_grad(gtg_tangent).dual() & raw)
        )
        expected_heading_rate = frame_rate_on_raw + frame_map(-gtg_momentum_rate.dual())
        assert (np.abs((heading_rate - expected_heading_rate).kernel) < 1e-14).all()

        _, gtg_mom, gtg_screen = core.camera_state(positions[0], orientation, 5, 1, 0.3, spin, mass)
        _, cf_hdg, cf_screen = coframe.camera_state(positions[0], orientation, 5, 1, 0.3, spin, mass)
        assert (np.abs((cf_screen - gtg_screen).kernel) < 1e-14).all()

        cam_pos, cam_turn = coframe.camera_flow(positions[0].broadcast_to(cf_hdg.shape), cf_hdg, spin, mass)
        gtg_pol_pos, _, gtg_pol_scr = core.polarized_rates(positions[0].broadcast_to(gtg_mom.shape), gtg_mom, gtg_screen, spin, mass)
        assert (np.abs((cam_pos - gtg_pol_pos).kernel) < 1e-14).all()
        assert (np.abs((cam_turn.commutator(cf_screen) - gtg_pol_scr).kernel) < 1e-14).all()


def test_lie_rotor_stepping_preserves_exact_nullity_and_matches_three_way_trajectories():
    mass = 1.0
    spin = 0.8 * mv.xy.dual()
    offsets = np.array([-8.0, -6.5, 7.0, 8.0])
    origins = -12.0 * x_axis + y_axis * offsets
    momenta = core.initial_momentum(origins, x_axis, spin, mass)
    headings = coframe.initial_heading(origins, x_axis, spin, mass)

    # Single Lie-rotor step preserves nullity and screen orthonormality to machine roundoff (< 1e-14).
    _, _, screens = coframe.camera_state(origins[0], mv.rotor(), len(offsets), 1, 0.3, spin, mass)
    one_step = plumbing.lie_runge_kutta(
        lambda pos, hdg: coframe.flow(pos, hdg, spin, mass),
        (origins, headings, screens),
        mv.scalar(np.full((len(offsets), 1), 0.2)),
    )
    assert (one_step[1].squared().abs() < 1e-14).all()
    one_sx, one_sy = one_step[2](coframe.camera_right), one_step[2](coframe.camera_up)
    assert ((one_sx.squared() - 1).abs() < 1e-14).all()
    assert ((one_sy.squared() - 1).abs() < 1e-14).all()
    assert ((one_sx | one_sy).abs() < 1e-14).all()

    step_size, n_steps = 0.05, 40
    gtg_paths, _ = plumbing.trace(origins, momenta, spin, mass, step_size, n_steps, 0.8, core.rates)
    metric_paths, _ = plumbing.trace(origins, momenta, spin, mass, step_size, n_steps, 0.8, metric.rates)
    coframe_paths, coframe_headings = plumbing.trace_rotor(
        origins, headings, spin, mass, step_size, n_steps, 0.8, coframe.flow
    )

    assert (coframe_headings.squared().abs() < 1e-12).all()
    assert (np.abs((gtg_paths - metric_paths).kernel) < 1e-13).all()
    assert (np.abs((gtg_paths - coframe_paths).kernel) < 1e-8).all()


def test_polarized_camera_images_and_three_panel_renders_agree_across_all_three_formulations():
    mass = 1.0
    spin = 0.8 * mv.xy.dual()
    orientation = (mv.zx * (-1.2 / 2)).exp()
    eye = (orientation >> z_axis) * 28.0
    n_width, n_height = 6, 4
    half_view = 0.35
    step_fraction, n_steps = 0.1, 180
    inner = disk.innermost_stable_orbit(mv.xy, spin, mass)
    outer, capture, escape = 12.0, 1.68, 60.0

    gtg_pos, gtg_mom, gtg_scr = core.camera_state(eye, orientation, n_width, n_height, half_view, spin, mass)
    # Match initial camera rays across all three integrators by carrying the shared local screen into coordinates for metric GR.
    _, eye_profile, eye_null, _, _, _ = coframe.field_components(eye, spin, mass)
    eye_frame = coframe.Antivector + eye_profile * eye_null * (-eye_null.dual() & coframe.Antivector)
    met_pos, met_mom, met_scr = gtg_pos, gtg_mom, eye_frame(gtg_scr)
    cf_pos, cf_hdg, cf_scr = coframe.camera_state(eye, orientation, n_width, n_height, half_view, spin, mass)

    opacity_mom = lambda event, ray_mom, radius: disk.slant_opacity(
        event, ray_mom, radius, inner, outer, 4.0, mv.z, mv.xy, spin, mass)
    opacity_hdg = lambda event, ray_hdg, radius: disk.slant_opacity(
        event, coframe.momentum(event, ray_hdg, spin, mass), radius, inner, outer, 4.0, mv.z, mv.xy, spin, mass)

    gtg_img, _ = plumbing.resolve((gtg_pos, gtg_mom, gtg_scr), spin, mass, step_fraction, n_steps,
                                  core.polarized_rates, mv.z, inner, outer, opacity_mom, escape, capture)
    met_img, _ = plumbing.resolve((met_pos, met_mom, met_scr), spin, mass, step_fraction, n_steps,
                                  metric.polarized_rates, mv.z, inner, outer, opacity_mom, escape, capture)
    cf_img, cf_end = plumbing.resolve_rotor((cf_pos, cf_hdg, cf_scr), spin, mass, step_fraction, n_steps,
                                            coframe.camera_flow, mv.z, inner, outer, opacity_hdg, escape, capture)

    # Exact nullity and screen orthonormality hold across the full camera trace.
    escaped = cf_img.sky_pixels
    end_hdg, end_scr = cf_end[1][escaped], cf_end[2][escaped]
    assert ((end_hdg.squared() / (mv.t & end_hdg).squared()).abs() < 1e-12).all()
    sx, sy = end_scr(coframe.camera_right), end_scr(coframe.camera_up)
    assert ((sx.squared() - 1).abs() < 1e-12).all()
    assert ((sy.squared() - 1).abs() < 1e-12).all()
    assert ((sx | sy).abs() < 1e-12).all()

    assert np.array_equal(gtg_img.disk_pixels, met_img.disk_pixels)
    assert np.array_equal(gtg_img.disk_pixels, cf_img.disk_pixels)
    assert np.array_equal(gtg_img.sky_pixels, cf_img.sky_pixels)

    cf_disk_mom = coframe.momentum(cf_img.disk[0], cf_img.disk[1], spin, mass)
    gtg_temp = disk.emission_temperature(gtg_img.disk[0], gtg_img.disk_radii, gtg_img.disk[1], eye, mv.xy, spin, mass, scenarios.disk_temperature_scale)
    met_temp = disk.emission_temperature(met_img.disk[0], met_img.disk_radii, met_img.disk[1], eye, mv.xy, spin, mass, scenarios.disk_temperature_scale)
    cf_temp = disk.emission_temperature(cf_img.disk[0], cf_img.disk_radii, cf_disk_mom, eye, mv.xy, spin, mass, scenarios.disk_temperature_scale)
    assert ((gtg_temp - met_temp).abs() < 1e-4).all()
    assert ((gtg_temp - cf_temp).abs() < 20.0).all()

    analyzers = ((mv.xy * (-np.linspace(0, np.pi, 4, endpoint=False) / 2)).exp()) >> mv.x
    gtg_coh = disk.coherency(gtg_img.disk[0], core.local_heading(gtg_img.disk[0], gtg_img.disk[1], spin, mass), gtg_img.disk[2], mv.z, 0.8)
    _, met_dp, met_dn, _, _, _ = coframe.field_components(met_img.disk[0], spin, mass)
    met_disk_coframe = coframe.Antivector - met_dp * met_dn * (-met_dn.dual() & coframe.Antivector)
    met_hdg = core.local_heading(met_img.disk[0], met_img.disk[1], spin, mass)
    met_coh = disk.coherency(met_img.disk[0], met_hdg, met_disk_coframe(met_img.disk[2]), mv.z, 0.8)
    cf_coh = disk.coherency(*cf_img.disk, mv.z, 0.8)
    gtg_tr = analyzers[:, None] & gtg_coh(analyzers[:, None])
    met_tr = analyzers[:, None] & met_coh(analyzers[:, None])
    cf_tr = analyzers[:, None] & cf_coh(analyzers[:, None])
    assert ((gtg_tr - met_tr).abs() < 2e-3).all()
    assert ((gtg_tr - cf_tr).abs() < 5e-3).all()

    # Exercise 3-panel comparison renders without writing to disk.
    shape = (n_height, n_width)
    sky = render.star_texture(32, 16, scenarios.sky_seed)
    horizon = x_axis * np.linspace(1.0, 2.0, 8)
    sample_path = x_axis * np.ones((3, 2))
    plt.close(render.ray_comparison_figure((sample_path, sample_path, sample_path), horizon, scenarios.extent))
    plt.close(render.camera_comparison_figure((gtg_img, met_img, cf_img), (gtg_temp, met_temp, cf_temp),
                                              scenarios.exposure_temperature, shape, sky))
    assert len(list(render.polarizer_comparison_animation(
        (gtg_img, met_img, cf_img), (gtg_temp, met_temp, cf_temp),
        scenarios.exposure_temperature, (gtg_tr[:1], met_tr[:1], cf_tr[:1]), shape, sky))) == 1
