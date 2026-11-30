"""Metric and frame descriptions of the same Kerr rays, observers, and parallel transport."""

import numpy as np

from numga import stack
from examples.relativity.kerr import core, disk, metric, plumbing

mv = metric.mv
time_axis, x_axis, y_axis, z_axis = metric.time, mv.x.dual(), mv.y.dual(), mv.z.dual()
directions = stack([time_axis, x_axis, y_axis, z_axis])
slices = stack([mv.t, mv.x, mv.y, mv.z])
round_off = 1e-11


def events(coordinates):
    return (directions * np.asarray(coordinates, dtype=float)).sum(axis=-1)


def test_metric_and_hamiltonian_agree_with_the_frame_on_general_momenta():
    positions = events([[0., 4., 2., 1.], [3., -3., 1., 2.], [-1., 2., -4., -1.]])
    momenta = (slices * np.array([[1., .8, -.3, .2], [2., .1, .5, -.7], [-1., .4, .2, .9]])).sum(axis=-1)
    spin, mass = (.7 * mv.xy + .2 * mv.yz).dual(), 1.
    _, profile, null, _, _ = metric.field_components(positions, spin, mass)
    tangent = metric.inverse_metric(profile, null)(momenta)
    assert ((metric.metric(profile, null)(tangent) - momenta).scalar_norm_squared() < round_off**2).all()
    assert ((metric.hamiltonian(positions, momenta, spin, mass)
             - core.hamiltonian(positions, momenta, spin, mass)).abs() < round_off).all()
    frame_tangent, _ = core.rates(positions, momenta, spin, mass)
    assert ((tangent - frame_tangent).scalar_norm_squared() < round_off**2).all()
    # Non-null momenta distinguish the Hamiltonian's sign, which a null check cannot.
    assert ((core.hamiltonian(4 * x_axis, mv.t, spin, 0.) - 0.5).abs() < round_off).all()
    assert ((core.hamiltonian(4 * x_axis, mv.x, spin, 0.) + 0.5).abs() < round_off).all()


def test_christoffel_is_symmetric_and_matches_the_changing_local_frame():
    position = events([1., 4., 2., 1.])
    spin, mass = (.7 * mv.xy + .2 * mv.yz).dual(), 1.
    step_direction, direction = events([1., .4, -.2, .3]), events([.2, -.3, .8, -.1])
    _, profile, null, profile_grad, null_grad, null_curl = core.field_components(position, spin, mass)
    null_dyad = profile * null * (-null.dual() & metric.Antivector)
    gauge = metric.Antivector + null_dyad
    gauge_inverse = metric.Antivector - null_dyad
    coordinate_direction = gauge(direction)
    increment = 1e-4
    _, ahead_profile, ahead_null, _, _ = metric.field_components(position + increment * step_direction, spin, mass)
    _, behind_profile, behind_null, _, _ = metric.field_components(position - increment * step_direction, spin, mass)
    ahead_dir = direction + ahead_profile * ahead_null * (-ahead_null.dual() & direction)
    behind_dir = direction + behind_profile * behind_null * (-behind_null.dual() & direction)
    frame_change = (ahead_dir - behind_dir) / (2 * increment)
    local_step = gauge_inverse(step_direction)
    connection = core.rotation(profile, null, profile_grad, null_grad, null_curl, local_step)
    local_rate = -connection.commutator(direction)
    coordinate_rate = frame_change + gauge(local_rate)
    christoffel_step = metric.christoffel(profile, null, profile_grad, null_grad, step_direction, coordinate_direction)
    assert ((christoffel_step + coordinate_rate).scalar_norm_squared() < 4e-18).all()
    sym_a = metric.christoffel(profile, null, profile_grad, null_grad, step_direction, direction)
    sym_b = metric.christoffel(profile, null, profile_grad, null_grad, direction, step_direction)
    assert ((sym_a - sym_b).scalar_norm_squared() < round_off**2).all()
    # The covariant derivative of the metric vanishes.
    variation = metric.metric_change(profile, null, profile_grad, null_grad, step_direction, direction) & direction
    connection_reading = metric.metric(profile, null)(sym_a) & direction
    assert ((variation - 2 * connection_reading).abs() < round_off).all()


def test_both_cameras_use_the_coordinate_static_observer_for_screen_and_frequency():
    spin, mass = .8 * mv.xy.dual(), 1.
    orientation = (mv.zx * (-1.2 / 2)).exp()
    eye = (orientation >> z_axis) * 28
    position, momentum, local_screen = core.camera_state(eye, orientation, 5, 3, .35, spin, mass)
    _, metric_momentum, coordinate_screen = metric.camera_state(eye, orientation, 5, 3, .35, spin, mass)
    _, profile, null, _, _ = metric.field_components(position, spin, mass)
    eye_metric = metric.metric(profile, null)
    observer = time_axis / (eye_metric(time_axis) & time_axis).square_root()
    tangent = metric.inverse_metric(profile, null)(momentum)
    screen_axes = stack([x_axis, y_axis])
    gauge = metric.Antivector + profile * null * (-null.dual() & metric.Antivector)
    carried_screen = gauge[..., None](local_screen[..., None](screen_axes))
    screen_vectors = coordinate_screen[..., None](screen_axes)
    assert ((metric_momentum - momentum).scalar_norm_squared() < round_off**2).all()
    assert ((screen_vectors - carried_screen).scalar_norm_squared() < round_off**2).all()
    assert ((eye_metric(observer)[..., None] & screen_vectors).abs() < round_off).all()
    assert ((momentum[..., None] & screen_vectors).abs() < round_off).all()
    assert ((momentum & tangent).abs() < round_off).all()


def test_the_metric_camera_rays_resolve():
    mass, spin = 1., .8 * mv.xy.dual()
    orientation = (mv.zx * (-1.2 / 2)).exp()
    eye = (orientation >> z_axis) * 28
    position, momentum, screen = metric.camera_state(eye, orientation, 2, 1, .35, spin, mass)
    inner = disk.innermost_stable_orbit(mv.xy, spin, mass)
    outer, capture, escape = 12., 1.68, 60.

    plumbing.resolve(
        (position, momentum, screen), spin, mass, .2, 8, metric.polarized_rates, mv.z, inner, outer,
        lambda event, ray_momentum, radius: disk.slant_opacity(
            event, ray_momentum, radius, inner, outer, 4., mv.z, mv.xy, spin, mass,
        ),
        escape, capture,
    )
