"""Fast coverage tests for non-metric Pontryagin rocket dynamics, Riccati symmetry, optimization, and rendering."""

import matplotlib.pyplot as plt
import numpy as np

from numga import stack
from examples.estimation.rocket_lander import core, scenarios


def test_linearization_symmetry_and_step_decrease():
    """Checks analytical RK2 Jacobians against finite differences, Riccati symmetry, and optimization descent."""
    state = scenarios.initial_state
    control = 0.4 * core.east + 5.5 * core.north
    dt = scenarios.dt

    f_s, f_c = core.linearize_step(state, control, scenarios.params, dt)
    eps = 1e-6
    state_axes = (
        core.east, core.north, core.angle_axis, core.u_axis,
        core.v_axis, core.rate_axis, core.mass_axis, core.heat_axis,
    )
    for axis in state_axes:
        fd = (
            core.rk2_step(state + eps * axis, control, scenarios.params, dt)
            - core.rk2_step(state - eps * axis, control, scenarios.params, dt)
        ) / (2 * eps)
        assert np.max(np.abs((f_s(axis) - fd).kernel)) < 1e-7
    for axis in (core.east, core.north):
        fd = (
            core.rk2_step(state, control + eps * axis, scenarios.params, dt)
            - core.rk2_step(state, control - eps * axis, scenarios.params, dt)
        ) / (2 * eps)
        assert np.max(np.abs((f_c(axis) - fd).kernel)) < 1e-7

    controls = stack([control] * 3)
    _, initial_cost = core.rollout_cost(state, controls, scenarios.params, scenarios.thermal_limited_weights, dt)
    states, opt_controls, _, riccatis, _ = core.optimize_landing(
        state, controls, scenarios.params, scenarios.thermal_limited_weights,
        dt, 2, scenarios.regularization, scenarios.step_scales,
    )
    final_cost = core.trajectory_cost(states, opt_controls, scenarios.params, scenarios.thermal_limited_weights, dt)
    assert np.max(np.abs((riccatis - riccatis.adjugate()).kernel)) < 1e-9
    assert final_cost < initial_cost


def test_single_step_renders():
    """Exercises all figure builders and one GPU animation frame on a two-step trajectory without writing files."""
    from examples.estimation.rocket_lander import render

    controls = stack([0.2 * core.east + 6.0 * core.north] * 2)
    states, _ = core.rollout_cost(
        scenarios.initial_state, controls, scenarios.params, scenarios.fuel_optimal_weights, scenarios.dt,
    )
    costates, riccatis, _, _, _ = core.pontryagin_backward(
        states, controls, scenarios.params, scenarios.fuel_optimal_weights, scenarios.dt, 0.0,
    )
    times = np.arange(len(states)) * scenarios.dt

    render.draw_setup(scenarios.initial_state, scenarios.params.max_thrust, scenarios.params.thrust_eps)
    render.draw_resources(times, [states, states], [controls, controls], scenarios.labels, scenarios.chart_colours)
    render.draw_costates(times, [costates, costates], scenarios.labels, scenarios.chart_colours)
    frame = next(
        render.landing_frames(
            [states, states], [controls, controls], [riccatis, riccatis],
            scenarios.params.max_thrust, scenarios.params.thrust_eps,
            scenarios.heat_scale, scenarios.trail_colours,
        )
    )
    assert frame.ndim == 3
    plt.close("all")
