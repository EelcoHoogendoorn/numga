"""Fast coverage tests for non-metric Pontryagin rocket dynamics, value symmetry, and rendering."""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from numga import stack
from numga.backend.jax import derivative
from examples.estimation.rocket_lander import core, scenarios


def test_autodiff_jacobian_symmetry_and_descent():
    """Checks `derivative(midpoint_step)` against finite differences, Riccati symmetry, and compiled descent."""
    vehicle, objective, initial_state, _ = scenarios.thermal_landing_setup(3)
    control = 0.4 * core.east + 5.5 * core.north
    dt = scenarios.dt

    dynamics, actuation = derivative(lambda pair: core.midpoint_step(pair[0], pair[1], vehicle, dt))((initial_state, control))
    eps = 1e-6
    for axis in (core.east, core.angle_axis, core.mass_axis, core.heat_axis):
        fd = (
            core.midpoint_step(initial_state + eps * axis, control, vehicle, dt)
            - core.midpoint_step(initial_state - eps * axis, control, vehicle, dt)
        ) / (2 * eps)
        assert np.max(np.abs((dynamics(axis) - fd).kernel)) < 1e-7
    for axis in (core.east, core.north):
        fd = (
            core.midpoint_step(initial_state, control + eps * axis, vehicle, dt)
            - core.midpoint_step(initial_state, control - eps * axis, vehicle, dt)
        ) / (2 * eps)
        assert np.max(np.abs((actuation(axis) - fd).kernel)) < 1e-7

    controls = stack([control] * 3)
    zero_feedbacks = 0 * controls * (core.mv.x & core.State)
    _, _, _, initial_cost = core.rollout(initial_state, controls, zero_feedbacks, vehicle, objective, dt)
    states, final_state, opt_controls, _, riccatis = core.optimize_landing(
        initial_state, controls, vehicle, objective, dt, 2, scenarios.initial_damping, scenarios.step_scales,
    )
    _, _, _, final_cost = core.rollout(initial_state, opt_controls, zero_feedbacks, vehicle, objective, dt)
    assert np.max(np.abs(riccatis.kernel - np.swapaxes(riccatis.kernel, -1, -2))) < 1e-9
    assert final_cost < initial_cost


def test_single_step_renders():
    """Exercises all figure builders and one GPU animation frame on a two-step trajectory without writing files."""
    from examples.estimation.rocket_lander import render

    vehicle, objective, initial_state, _ = scenarios.hover_slam_setup(2)
    controls = stack([0.2 * core.east + 6.0 * core.north] * 2)
    zero_feedbacks = 0 * controls * (core.mv.x & core.State)
    states, final_state, _, _ = core.rollout(initial_state, controls, zero_feedbacks, vehicle, objective, scenarios.dt)
    costates, riccatis, _, _ = core.backward_sweep(
        states, final_state, controls, vehicle, objective, scenarios.dt, jnp.asarray(0.0, dtype=jnp.float64),
    )
    times = np.arange(len(states)) * scenarios.dt

    render.draw_setup(initial_state, vehicle.max_thrust, vehicle.thrust_eps)
    render.draw_resources(times, [states, states], [controls, controls], scenarios.labels, scenarios.chart_colours)
    render.draw_costates(times, [costates, costates], scenarios.labels, scenarios.chart_colours)
    case = (states, final_state, controls, riccatis)
    frame = next(
        render.landing_frames(
            [case, case], vehicle.max_thrust, vehicle.thrust_eps, scenarios.heat_scale, scenarios.trail_colours,
        )
    )
    assert frame.ndim == 3
    plt.close("all")
