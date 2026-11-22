"""Null propagation, reconstruction from clock readings, and covariance of the radar experiment."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.relativity.radar import core, render, scenarios
from examples.util.panels import image_figure
from numga import dim

tolerance = 1e-9
length_unit = core.mv.scalar(1.0, unit=dim.length)
time_unit = core.mv.scalar(1.0, unit=dim.time)
length_tol = tolerance * length_unit
time_tol = tolerance * time_unit
speed_tol = tolerance * core.light_speed


@pytest.mark.parametrize("beta", [-0.6, 0.0, 0.25, 0.85])
def test_echo_maps_and_reconstruction(beta):
    velocity = beta * core.light_speed
    distance = 2.3 * length_unit
    times = time_unit * np.array([0.2, 0.6, 1.1])
    placement = (core.mv.xw * (distance / 2)).exp() * (core.mv.xt * (np.arctanh(beta) / 2)).exp()
    target = placement >> core.mv.x
    emitted = core.origin + core.time * (core.light_speed * times)
    reflection, echo = core.echo_maps(core.mv.x, target, core.outgoing, core.incoming, core.origin)
    reflected, received = reflection(emitted), echo(emitted)

    # Analytic round-trip times, independently of the homogeneous intersection construction.
    expected_stretch = (1 + beta) / (1 - beta)
    expected_return = 2 * distance / (core.light_speed * (1 - beta)) + expected_stretch * times
    assert (((core.mv.t & received) / core.light_speed - expected_return).abs() < time_tol).all()
    assert (((core.mv.x & reflected) - (distance + velocity * ((core.mv.t & reflected) / core.light_speed))).abs() < length_tol).all()
    assert ((target & reflected).abs() < length_tol).all()
    assert ((core.mv.x & received).abs() < length_tol).all()
    assert ((emitted & reflected).squared().abs() < tolerance * length_unit.squared()).all()
    assert ((reflected & received).squared().abs() < tolerance * length_unit.squared()).all()
    assert ((core.mv.t & (reflected - emitted)) > 0 * length_unit).all()
    assert ((core.mv.t & (received - reflected)) > 0 * length_unit).all()

    located, simultaneous, radar_time, radar_range = core.radar_assignment(
        emitted, received, core.mv.t, core.origin, core.time, core.across)
    assert ((core.mv.x & (located - reflected)).abs() < length_tol).all()
    assert ((core.mv.t & (located - reflected)).abs() < length_tol).all()
    assert ((core.mv.t & (located - simultaneous)).abs() < length_tol).all()
    assert ((radar_time - (core.mv.t & reflected) / core.light_speed).abs() < time_tol).all()
    assert ((radar_range - (core.mv.x & reflected)).abs() < length_tol).all()
    stretch, inferred_velocity, initial_range = core.reflector_motion(emitted, received, core.mv.t)
    assert (stretch - expected_stretch).abs() < tolerance
    assert (inferred_velocity - velocity).abs() < speed_tol
    assert (initial_range - distance).abs() < length_tol


@pytest.mark.parametrize("mirrored", [False, True])
def test_common_frame_change_preserves_events_and_clock_readings(mirrored):
    worldlines, emitted, reflected, received = scenarios.pulse_exchange()
    transform = (core.mv.xw * (0.4 * length_unit) - core.mv.tw * (0.3 * length_unit)).exp() * (core.mv.xt * -0.4).exp()
    if mirrored:
        transform = transform * core.mv.x
    target_placement = (core.mv.xw * length_unit).exp() * (core.mv.xt * (np.arctanh(0.25) / 2)).exp()
    target = transform >> (target_placement >> core.mv.x)
    clock, reference = transform >> core.mv.t, transform >> core.origin
    sent = transform >> emitted
    reflection, echo = core.echo_maps(transform >> core.mv.x, target,
                                      transform >> core.outgoing, transform >> core.incoming, reference)
    hit, returned = reflection(sent), echo(sent)
    expected_hit, expected_returned = transform >> reflected, transform >> received
    assert ((core.mv.x & (hit - expected_hit)).abs() < length_tol).all()
    assert ((core.mv.t & (hit - expected_hit)).abs() < length_tol).all()
    assert ((core.mv.x & (returned - expected_returned)).abs() < length_tol).all()
    assert ((core.mv.t & (returned - expected_returned)).abs() < length_tol).all()
    assert (((clock & returned) - (core.mv.t & received)).abs() < length_tol).all()
    located, simultaneous, radar_time, ranges = core.radar_assignment(
        sent, returned, clock, reference, transform >> core.time, transform >> core.across)
    assert ((core.mv.x & (located - hit)).abs() < length_tol).all()
    assert ((core.mv.t & (located - hit)).abs() < length_tol).all()
    assert ((ranges - (core.mv.x & reflected)).abs() < length_tol).all()
    stretch, velocity, distance = core.reflector_motion(sent, returned, clock)
    assert (stretch - 5 / 3).abs() < tolerance
    assert (velocity - 0.25 * core.light_speed).abs() < speed_tol
    assert (distance - 2 * length_unit).abs() < length_tol

    if not mirrored:
        next(render.exchange_animation(worldlines, emitted, reflected, received, n_frames=1))
        fig = image_figure(render.reconstruction_image(
            worldlines, emitted, reflected, received, located, simultaneous, radar_time, ranges, clock, render.exchange_window))
        plt.close(fig)
        states = core.boosted_frames(worldlines, emitted, reflected, received, -0.65,
                                     0.3 * length_unit, 0.2 * time_unit, n_frames=1)
        next(render.frames_animation(states))
