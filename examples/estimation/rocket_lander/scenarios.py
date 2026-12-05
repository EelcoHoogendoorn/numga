"""Defines the belly-flop hover-slam and thermal-limited landing scenarios and saves their animation and charts."""

from __future__ import annotations

import jax.numpy as jnp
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
n_iterations = 40
initial_damping = 1.0
step_scales = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03])
frame_duration_ms = 40


def _belly_flop_release(horizon_steps: int) -> tuple[core.RocketParams, core.State, core.Control]:
    """Variable-mass lander parameters, offset tilted release state, and hover thrust seed over `horizon_steps`."""
    vehicle = core.RocketParams(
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
    initial_state = (
        -5.2 * core.east
        + 10.5 * core.north
        - 0.85 * core.angle_axis
        + 2.4 * core.u_axis
        - 1.2 * core.v_axis
        + 0.1 * core.rate_axis
        + 1.3 * core.mass_axis
        + 0.0 * core.heat_axis
    )                                                                         # [] State-
    initial_controls = stack([0.0 * core.east + 5.5 * core.north for _ in range(horizon_steps)])
    return vehicle, initial_state, initial_controls


def _landing_objective(
    vehicle: core.RocketParams,
    fuel_value: float,
    heat_weight: float,
    heat_terminal: float,
) -> core.LandingObjective:
    """Cost planes, weights, throttle-cone walls, and barrier parameters for one landing objective."""
    return core.LandingObjective(
        state_planes=stack([mv.a, mv.r, mv.h]),
        state_weights=jnp.array([0.02, 0.12, heat_weight]),
        control_planes=stack([mv.x, mv.y]),
        control_weights=jnp.array([0.25, 0.02]),
        terminal_planes=stack([mv.x, mv.y, mv.a, mv.u, mv.v, mv.r, mv.h]),
        terminal_weights=jnp.array([700.0, 700.0, 600.0, 500.0, 500.0, 350.0, heat_terminal]),
        control_walls=stack([
            -mv.y, mv.y, mv.x - vehicle.gimbal_ratio * mv.y, -mv.x - vehicle.gimbal_ratio * mv.y,
        ]),
        control_limits=jnp.array([-vehicle.min_thrust, vehicle.max_thrust, 0.0, 0.0]),
        fuel_value=fuel_value,
        barrier_weight=120.0,
        barrier_sharpness=4.0,
        ground_weight=350.0,
    )


def hover_slam_setup(horizon_steps: int) -> tuple[core.RocketParams, core.LandingObjective, core.State, core.Control]:
    """Vehicle parameters, fuel-preserving objective data, release state, and thrust seed for the hover-slam."""
    vehicle, initial_state, initial_controls = _belly_flop_release(horizon_steps)
    objective = _landing_objective(vehicle, fuel_value=180.0, heat_weight=0.0, heat_terminal=0.0)
    return vehicle, objective, initial_state, initial_controls


def thermal_landing_setup(horizon_steps: int) -> tuple[core.RocketParams, core.LandingObjective, core.State, core.Control]:
    """Vehicle parameters, nozzle-heating objective data, release state, and thrust seed for thermal landing."""
    vehicle, initial_state, initial_controls = _belly_flop_release(horizon_steps)
    objective = _landing_objective(vehicle, fuel_value=5.0, heat_weight=14.0, heat_terminal=60.0)
    return vehicle, objective, initial_state, initial_controls


def main() -> None:
    """Solves both non-metric Pontryagin landing policies, saves their animation and charts, and checks invariants."""
    from examples.util.animation import save_animation, save_figure
    from examples.estimation.rocket_lander import render

    setups = (hover_slam_setup(n_steps), thermal_landing_setup(n_steps))
    times = np.arange(n_steps) * dt
    results = [
        core.optimize_landing(
            initial_state, initial_controls, vehicle, objective, dt, n_iterations, initial_damping, step_scales,
        )
        for vehicle, objective, initial_state, initial_controls in setups
    ]
    states_list = [res[0] for res in results]
    finals_list = [res[1] for res in results]
    controls_list = [res[2] for res in results]
    costates_list = [res[3] for res in results]
    riccatis_list = [res[4] for res in results]
    render_cases = list(zip(states_list, finals_list, controls_list, riccatis_list))
    vehicle = setups[0][0]

    save_animation(
        render.landing_frames(
            render_cases, vehicle.max_thrust, vehicle.thrust_eps, heat_scale, trail_colours,
        ),
        "rocket_lander",
        frame_duration_ms,
        colors=64,
    )
    save_figure(render.draw_resources(times, states_list, controls_list, labels, chart_colours), "rocket_lander_resources")
    save_figure(render.draw_costates(times, costates_list, labels, chart_colours), "rocket_lander_costates")

    # checks
    for riccatis, states, final in zip(riccatis_list, states_list, finals_list):
        assert np.max(np.abs(riccatis.kernel - np.swapaxes(riccatis.kernel, -1, -2))) < 1e-8
        assert (mv.x & final).abs() < 0.1
        assert (mv.y & final).abs() < 0.15
        assert (mv.a & final).abs() < 0.1
        assert (mv.u & final).abs() < 0.25
        assert (mv.v & final).abs() < 0.25
        assert (mv.m & states).min() > 0.05
    # Fuel-optimal hover-slam finishes with strictly more propellant while thermal-limited stays cooler.
    assert (mv.m & finals_list[0]) > (mv.m & finals_list[1]) + 0.1
    assert (mv.h & states_list[1]).max() < (mv.h & states_list[0]).max() * 0.75


if __name__ == "__main__":
    main()
