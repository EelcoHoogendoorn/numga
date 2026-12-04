"""Coverage tests verify Souriau's twisted symplectic map, the Poincaré-Cartan exterior-square flow,
mass-conserving electrostatic two-stream stepping, magnetized diocotron stepping, and rendering."""

import matplotlib.pyplot as plt
import numpy as np

from examples.electromagnetism.vlasov import core, render, scenarios
from numga import stack

mv = core.mv


def test_twisted_symplectic_and_poincare_cartan_flow():
    _, points = scenarios.initial_phase_loop(6)
    probe = points[0]
    field, magnetic = scenarios.graded_trap_field(probe)
    symplectic = core.twisted_symplectic(magnetic, scenarios.charge)
    assert np.allclose((symplectic + symplectic.adjugate()).kernel, 0.0, atol=1e-12)

    velocity = core.phase_velocity(probe, field, magnetic, scenarios.charge)
    u_speed, v_speed = mv.u & probe, mv.v & probe
    d_h = scenarios.charge * (field & core.time) + u_speed * mv.u + v_speed * mv.v
    assert np.allclose((d_h & velocity).to_array(), 0.0, atol=1e-12)

    worldline = core.poincare_cartan_flow(probe, field, scenarios.charge)
    assert np.allclose((worldline - (core.time + velocity)).kernel, 0.0, atol=1e-12)


def test_orbit_loop_runs_and_draws():
    loop, states, twisted, canonical, magnetic_share = scenarios.orbit_scene(8, 3, 1)
    assert ((twisted - twisted[0]).abs() < 1e-2).all()
    frames = list(render.animate_orbits(loop, states))
    assert len(frames) == 3 and frames[0].ndim == 3
    figure = render.draw_symplectic_area(np.arange(3) * scenarios.orbit_dt, twisted, canonical, magnetic_share)
    plt.close(figure)


def test_two_stream_runs_and_draws():
    opened, vertices, opening, ops, stream = scenarios.two_stream_scene(8, 6, 2, 1)
    states = list(stream)
    masses, kinetics, electrics = map(stack, zip(*(core.two_stream_energies(ops, d, e) for d, _, e in states)))
    assert ((masses - masses[0]).abs() / masses[0] < 1e-10).all()
    peak = (1 + scenarios.mode_two_amp + scenarios.mode_one_amp) / (2 * np.sqrt(2 * np.pi) * scenarios.beam_spread)
    frame = next(render.animate_two_stream(opened, vertices, opening, scenarios.two_stream_period, scenarios.u_max, peak, states))
    assert frame.ndim == 3
    figure = render.draw_two_stream_energy(np.arange(2) * scenarios.two_stream_dt, kinetics, electrics)
    plt.close(figure)


def test_diocotron_runs_and_draws():
    topology, vertices, ops, stream = scenarios.diocotron_scene(4, 2, 1)
    states = list(stream)
    charges, energies = map(stack, zip(*(core.trap_energies(ops, d, e) for d, _, e in states)))
    assert charges.isfinite().all() and energies.isfinite().all()
    peak = scenarios.ring_peak * (1 + scenarios.ring_mode_four + scenarios.ring_mode_two)
    frame = next(render.animate_diocotron(topology, vertices, scenarios.trap_radius, peak, states))
    assert frame.ndim == 3
