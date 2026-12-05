"""Defines the fuel-optimal hover-slam and thermal-limited soft landing scenarios and writes their animation and charts."""

from __future__ import annotations

import numpy as np

from numga import stack
from examples.estimation.rocket_lander import core

mv = core.mv

labels = ("Fuel-optimal", "Thermal-limited")
trail_colours = ("#38bdf8", "#f59e0b")
chart_colours = ("#0284c7", "#d97706")
heat_scale = 3.8
dt = 0.045
n_steps = 75
n_iterations = 25
regularization = 1.0
step_scales = np.array([1.0, 0.5, 0.25, 0.1, 0.03])
frame_duration_ms = 40

params = core.RocketParams(
    dry_mass=1.0,
    dry_inertia=0.32,
    fuel_inertia_factor=0.22,
    lever_arm=0.75,
    gravity=2.6,
    exhaust_speed=24.0,
    heat_rate=0.03,
    cool_rate=1.0,
    min_thrust=0.35,
    max_thrust=15.0,
    gimbal_ratio=0.45,
    thrust_eps=0.1,
)

# High offset belly-flop release: left of pad, tilted sideways, drifting right and descending with full propellant tank.
initial_state = (
    -5.2 * core.east
    + 10.5 * core.north
    - 0.85 * core.angle_axis
    + 2.4 * core.u_axis
    - 1.2 * core.v_axis
    + 0.1 * core.rate_axis
    + 1.3 * core.mass_axis
    + 0.0 * core.heat_axis
)                                                                             # [] State-

initial_controls = stack([0.0 * core.east + 5.5 * core.north for _ in range(n_steps)])   # [n_steps] Control-

fuel_optimal_weights = core.LandingWeights(
    fuel_value=180.0,
    heat_weight=0.0,
    heat_terminal=0.0,
    axial_effort=0.02,
    gimbal_effort=0.25,
    angle_weight=0.02,
    rate_weight=0.12,
    barrier_weight=120.0,
    barrier_sharpness=4.0,
    ground_weight=350.0,
    terminal_pos=700.0,
    terminal_angle=600.0,
    terminal_vel=500.0,
    terminal_rate=350.0,
)

thermal_limited_weights = core.LandingWeights(
    fuel_value=5.0,
    heat_weight=14.0,
    heat_terminal=60.0,
    axial_effort=0.02,
    gimbal_effort=0.25,
    angle_weight=0.02,
    rate_weight=0.12,
    barrier_weight=120.0,
    barrier_sharpness=4.0,
    ground_weight=350.0,
    terminal_pos=700.0,
    terminal_angle=600.0,
    terminal_vel=500.0,
    terminal_rate=350.0,
)

weight_cases = (fuel_optimal_weights, thermal_limited_weights)


def main() -> None:
    """Solves both non-metric Pontryagin landing policies, saves their animation and charts, and checks invariants."""
    from examples.util.animation import save_animation, save_figure
    from examples.estimation.rocket_lander import render

    times = np.arange(n_steps + 1) * dt
    results = [
        core.optimize_landing(
            initial_state, initial_controls, params, weights, dt, n_iterations, regularization, step_scales,
        )
        for weights in weight_cases
    ]
    states_list = [res[0] for res in results]
    controls_list = [res[1] for res in results]
    costates_list = [res[2] for res in results]
    riccatis_list = [res[3] for res in results]

    save_animation(
        render.landing_frames(
            states_list, controls_list, riccatis_list,
            params.max_thrust, params.thrust_eps, heat_scale, trail_colours,
        ),
        "rocket_lander",
        frame_duration_ms,
        colors=64,
    )
    save_figure(render.draw_resources(times, states_list, controls_list, labels, chart_colours), "rocket_lander_resources")
    save_figure(render.draw_costates(times, costates_list, labels, chart_colours), "rocket_lander_costates")

    # checks
    for riccatis, states in zip(riccatis_list, states_list):
        assert np.max(np.abs((riccatis - riccatis.adjugate()).kernel)) < 1e-8
        final = states[-1]
        assert (mv.x & final).abs() < 0.1
        assert (mv.y & final).abs() < 0.15
        assert (mv.a & final).abs() < 0.1
        assert (mv.u & final).abs() < 0.25
        assert (mv.v & final).abs() < 0.25
        assert (mv.m & states).min() > 0.05
    # Fuel-optimal hover-slam finishes with strictly more propellant while thermal-limited stays cooler.
    assert (mv.m & states_list[0][-1]) > (mv.m & states_list[1][-1]) + 0.1
    assert (mv.h & states_list[1]).max() < (mv.h & states_list[0]).max() * 0.75


if __name__ == "__main__":
    main()
