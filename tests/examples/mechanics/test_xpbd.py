"""Coverage tests for XPBD distance and velocity constraint projections, NumPy/JAX stepping, and rendering."""

from __future__ import annotations

import numpy as np

from numga import NumpyContext, dim, stack
from examples.mechanics.xpbd import core, render, scenarios

context = NumpyContext(core.ga, units=True)
mv = context.multivector


def test_position_projection_closes_displaced_joint():
    motors, _, _, _, inverse_inertias, _, partitions = scenarios.curved_chain(
        context, 1, 0.1, scenarios.semi_axes, 0.0, 0.5,
    )
    pairs, anchors = partitions[0]
    assert (core.joint_separations(motors, partitions) < mv.scalar(1e-8, unit=dim.length)).all()

    shift = ((mv.xw * mv.scalar(0.001, unit=dim.length) - mv.yw * mv.scalar(0.0005, unit=dim.length) + mv.zw * mv.scalar(0.0015, unit=dim.length)) * np.array([0, 1])).exp()  # [2] Rotor+
    displaced = motors * shift                                                  # [2] Rotor+
    assert (core.joint_separations(displaced, partitions) > mv.scalar(0.003, unit=dim.length)).all()

    pair_motors = displaced[pairs]                                              # [2, 1] Rotor+
    zero_compliance = mv.scalar(0.0, unit=dim.time ** 2 / dim.mass)
    step = mv.scalar(0.01, unit=dim.time)
    for _ in range(30):
        pair_motors = core.position_projection(pair_motors, anchors, inverse_inertias[pairs], zero_compliance, step)
    world_anchors = pair_motors >> anchors                                      # [2, 1] Point-
    assert ((world_anchors[0] & world_anchors[1]).norm() < mv.scalar(1e-4, unit=dim.length)).all()
    np.testing.assert_allclose(pair_motors[0, 0].kernel, displaced[0].kernel)


def test_velocity_projection_cancels_relative_anchor_velocity():
    motors, rates, _, _, inverse_inertias, _, partitions = scenarios.curved_chain(
        context, 1, 0.1, scenarios.semi_axes, 0.0, 0.5,
    )
    pairs, anchors = partitions[0]
    pair_motors = motors[pairs]                                                 # [2, 1] Rotor+
    pair_rates = rates[pairs] + (mv.xw * mv.scalar(0.5, unit=dim.length / dim.time) + mv.yz * mv.scalar(0.3, unit=1 / dim.time)) * np.array([[0], [1]])  # [2, 1] Rate+

    anchor_velocity = anchors.regressive(anchors.commutator(core.Rate))

    def relative_speed(current_rates: core.Rate) -> core.Scalar:
        velocities = pair_motors >> anchor_velocity(current_rates)              # [2, 1] Forque-
        return (velocities[1] - velocities[0]).scalar_norm_squared().square_root()

    assert (relative_speed(pair_rates) > mv.scalar(0.01, unit=dim.length / dim.time)).all()
    resolved = core.velocity_projection(pair_motors, pair_rates, anchors, inverse_inertias[pairs])
    assert (relative_speed(resolved) < mv.scalar(1e-6, unit=dim.length / dim.time)).all()


def test_one_link_steps_on_numpy_and_jax_and_renders():
    motors, rates, first_moments, inertias, inverse_inertias, gravity, partitions = scenarios.curved_chain(
        context, 1, scenarios.spacing, scenarios.semi_axes, scenarios.curl, scenarios.gravity_acceleration,
    )
    numpy_motors = stack(
        list(
            core.swing_motors(
                motors, rates, first_moments, inertias, inverse_inertias,
                gravity, mv.scalar(scenarios.compliance, unit=dim.time ** 2 / dim.mass),
                mv.scalar(scenarios.damping, unit=1 / dim.time), partitions, 1, 1,
                mv.scalar(scenarios.dt, unit=dim.time),
            )
        )
    )
    jax_motors = stack(list(scenarios.swinging_motors_jax(1, 1, 1, scenarios.dt)))
    np.testing.assert_allclose(numpy_motors.kernel, jax_motors.kernel, atol=1e-6)
    frame = next(render.animate_chain(scenarios.semi_axes, scenarios.spacing, numpy_motors))
    assert frame.dtype == np.uint8 and frame.ndim == 3
