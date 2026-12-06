"""Fast coverage tests for coframe-connection Kerr against gauge-field and metric descriptions."""

import numpy as np

from numga import stack
from examples.relativity.kerr import coframe, core, disk, metric, plumbing, scenarios

mv = coframe.mv
time_axis, x_axis, y_axis, z_axis = coframe.time, mv.x.dual(), mv.y.dual(), mv.z.dual()
directions = stack([time_axis, x_axis, y_axis, z_axis])
slices = stack([mv.t, mv.x, mv.y, mv.z])


def events(coordinates):
    return (directions * np.asarray(coordinates, dtype=float)).sum(axis=-1)


def test_coframe_connection_and_rates_match_gtg_and_metric():
    rng = np.random.default_rng(11)
    coordinates = rng.normal(size=(2, 4))
    coordinates[:, 1:] += np.array([3.5, -2.5, 1.5])
    positions = events(coordinates)
    momenta = (slices * rng.normal(size=(2, 4))).sum(axis=-1)
    mass, spin = 1.0, (0.8 * (0.6 * mv.xy + 0.8 * mv.yz)).dual()

    _, profile, null, profile_grad, null_grad, null_curl = coframe.field_components(positions, spin, mass)
    headings = core.local_heading(positions, momenta, spin, mass)
    assert (np.abs((coframe.momentum(positions, headings, spin, mass) + momenta).kernel) < 1e-12).all()

    coframe_turn = coframe.local_connection(profile, null, profile_grad, null_grad, null_curl)(headings)
    gtg_turn = core.rotation(profile, null, profile_grad, null_grad, null_curl, headings)
    assert (np.abs((coframe_turn + gtg_turn).kernel) < 1e-12).all()

    tangent, _ = coframe.flow(positions, headings, spin, mass)
    gtg_tangent, gtg_mom_rate = core.rates(positions, momenta, spin, mass)
    metric_tangent, metric_mom_rate = metric.rates(positions, momenta, spin, mass)
    assert (np.abs((tangent - gtg_tangent).kernel) < 1e-12).all()
    assert (np.abs((tangent - metric_tangent).kernel) < 1e-12).all()
    assert (np.abs((gtg_mom_rate - metric_mom_rate).kernel) < 1e-12).all()


def test_short_trace_and_camera_step():
    mass, spin = 1.0, 0.8 * mv.xy.dual()
    origins = -12.0 * x_axis + y_axis * np.array([-7.0, 7.0])
    momenta = core.initial_momentum(origins, x_axis, spin, mass)
    headings = coframe.initial_heading(origins, x_axis, spin, mass)

    gtg_paths, _ = plumbing.trace(origins, momenta, spin, mass, 0.05, 1, 0.8, core.rates)
    metric_paths, _ = plumbing.trace(origins, momenta, spin, mass, 0.05, 1, 0.8, metric.rates)
    coframe_paths, coframe_headings = plumbing.trace_rotor(origins, headings, spin, mass, 0.05, 1, 0.8, coframe.flow)
    assert (coframe_headings.squared().abs() < 1e-10).all()
    assert (np.abs((gtg_paths - metric_paths).kernel) < 1e-11).all()
    assert (np.abs((gtg_paths - coframe_paths).kernel) < 1e-6).all()

    orientation = (mv.zx * (-1.2 / 2)).exp()
    eye = (orientation >> z_axis) * 14.0
    inner = disk.innermost_stable_orbit(mv.xy, spin, mass)
    cf_pos, cf_hdg, cf_scr = coframe.camera_state(eye, orientation, 2, 2, 0.35, spin, mass)
    opacity_hdg = lambda event, ray_hdg, r: disk.slant_opacity(event, coframe.momentum(event, ray_hdg, spin, mass), r, inner, 12.0, 4.0, mv.z, mv.xy, spin, mass)
    cf_img, _ = plumbing.resolve_rotor((cf_pos, cf_hdg, cf_scr), spin, mass, 0.2, 2, coframe.camera_flow, mv.z, inner, 12.0, opacity_hdg, 30.0, 1.68)
    _ = disk.coherency(*cf_img.disk, mv.z, 0.8)
