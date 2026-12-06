"""Fast coverage test for non-metric Pontryagin rocket dynamics, autodiff optimization, and one GPU frame."""

import numpy as np

from numga import stack
from examples.estimation.rocket_lander import core, render, scenarios


def test_rocket_lander_optimize_and_frame():
    """Single two-step horizon covers midpoint derivative, rollout, backward sweep, optimizer pass, and one frame."""
    vehicle, objective, initial_state, _ = scenarios.thermal_landing_setup(2)
    controls = stack([0.4 * core.east + 5.5 * core.north] * 2)
    states, final_state, opt_controls, _, riccatis = core.optimize_landing(
        initial_state, controls, vehicle, objective, scenarios.dt, 1, scenarios.initial_damping, scenarios.step_scales,
    )
    assert np.max(np.abs(riccatis.kernel - np.swapaxes(riccatis.kernel, -1, -2))) < 1e-8
    case = (states, final_state, opt_controls, riccatis)
    frame = next(
        render.landing_frames(
            [case, case], vehicle.max_thrust, vehicle.thrust_eps, scenarios.heat_scale, scenarios.trail_colours,
        )
    )
    assert frame.ndim == 3
