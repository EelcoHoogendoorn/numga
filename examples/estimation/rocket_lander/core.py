"""Non-metric Pontryagin optimal control of a thrust-vectoring rocket lander in planar projective geometry joined with
six degenerate state directions for pitch, velocities, pitch rate, propellant mass, and nozzle temperature.

A descending rocket carries heterogeneous physical quantities that share no Euclidean inner product: spatial position,
pitch angle, linear and angular velocities, propellant mass, and nozzle temperature. Burning propellant lowers total
mass and rotational inertia while engine thrust heats the nozzle quadratically against radiative cooling. Joining
planar projective geometry `x+ y+ w0` with `a0 u0 v0 r0 m0 h0` places the rocket hull and all eight state variables in
one algebra.

Optimal control lives in a non-metric symplectic phase space of intrinsic states paired with extrinsic Pontryagin
costates. Pulling costates and local value curvatures backward across linearized step dynamics by composition
(`costate(dynamics)`, `riccati(dynamics, actuation)`) transports shadow prices across heterogeneous coordinates without
a metric, while evaluating `costate(mass_axis)` and `costate(heat_axis)` reads the marginal costs of fuel and heat.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from numga import Algebra, where
from numga.backend.jax import JaxContext, derivative

# Planar projective geometry `x+ y+ w0` joined with pitch, velocity, pitch-rate, fuel-mass, and nozzle-heat axes.
ga = Algebra("x+y+w0") * Algebra("a0u0v0r0m0h0")
mv = JaxContext(ga).multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Plane = ga.gatype.vector()                                                    # Vector+
Point = ga.gatype.antivector()                                                # Antivector-
Motor = ga.gatype.rotor().derive.within("x y w")                              # Rotor+

# Eight-dimensional rocket state and two-component body-frame thrust control `(gimbal_force, axial_thrust)`.
State = Plane.derive.without("w").derive.dual                                 # Antivector-
Control = Plane.derive.within("x y").derive.dual                              # Antivector-

# Linear tangent maps, Pontryagin costates, local curvatures, and feedback gains.
Dynamics = ga.gatype((State, State))                                          # State- <- State-
Actuation = ga.gatype((State, Control))                                       # State- <- Control-
Costate = ga.gatype((Scalar, State))                                          # Scalar+ <- State-
ControlSlope = ga.gatype((Scalar, Control))                                   # Scalar+ <- Control-
StateCost = ga.gatype((Scalar, State, State))                                 # Scalar+ <- (State-, State-)
ControlCost = ga.gatype((Scalar, Control, Control))                           # Scalar+ <- (Control-, Control-)
Feedback = ga.gatype((Control, State))                                        # Control- <- State-

# Projective origin and intrinsic basis directions of the eight-dimensional rocket state.
origin = mv.w.dual()                                                          # [] Point-
east = mv.x.dual()                                                            # [] State-
north = mv.y.dual()                                                           # [] State-
angle_axis = mv.a.dual()                                                      # [] State-
u_axis = mv.u.dual()                                                          # [] State-
v_axis = mv.v.dual()                                                          # [] State-
rate_axis = mv.r.dual()                                                       # [] State-
mass_axis = mv.m.dual()                                                       # [] State-
heat_axis = mv.h.dual()                                                       # [] State-

# Static linear structure maps shared across dynamics, objective construction, and control damping.
vel_lift = u_axis * (mv.x & State) + v_axis * (mv.y & State)                  # [] State- <- State-
control_metric = (mv.x & Control) * (mv.x & Control) + (mv.y & Control) * (mv.y & Control)
ground_wall = -mv.y                                                           # [] Plane+


class RocketParams(NamedTuple):
    """Physical parameters of the variable-mass thrust-vectoring rocket."""
    dry_mass: float
    dry_inertia: float
    fuel_inertia_factor: float
    lever_arm: float
    gravity: float
    exhaust_speed: float
    heat_rate: float
    cool_rate: float
    min_thrust: float
    max_thrust: float
    gimbal_ratio: float
    thrust_eps: float


class LandingObjective(NamedTuple):
    """Scenario cost planes, weights, throttle walls, and barrier parameters for Pontryagin landing."""
    state_planes: Plane
    state_weights: jnp.ndarray
    control_planes: Plane
    control_weights: jnp.ndarray
    terminal_planes: Plane
    terminal_weights: jnp.ndarray
    control_walls: Plane
    control_limits: jnp.ndarray
    fuel_value: float
    barrier_weight: float
    barrier_sharpness: float
    ground_weight: float


# --- math -----------------------------------------------------------------------------
def pose_motor(state: State) -> Motor:
    """Planar rigid-body motor (`[...] Motor+`) placing the rocket at `(x, y)` with pitch angle `a`."""
    local = state.context.multivector
    x_pos, y_pos, angle = local.x & state, local.y & state, local.a & state   # [...] Scalar+, Scalar+, Scalar+
    translation = ((x_pos * local.xw + y_pos * local.yw) / 2).exp()           # [...] Motor+
    rotation = (local.xy * (-angle / 2)).exp()                                # [...] Motor+
    return translation * rotation


def rocket_rate(state: State, control: Control, params: RocketParams) -> State:
    """Continuous-time rate (`[...] State-`) of the eight-dimensional variable-mass, heated-nozzle rocket."""
    kinematics = (
        east * (mv.u & State) + north * (mv.v & State)
        + angle_axis * (mv.r & State) - params.cool_rate * heat_axis * (mv.h & State)
    )                                                                         # [] State- <- State-
    fuel = mv.m & state                                                       # [...] Scalar+
    total_mass = params.dry_mass + fuel                                       # [...] Scalar+
    total_inertia = params.dry_inertia + params.fuel_inertia_factor * fuel    # [...] Scalar+
    thrust_squared = control_metric(control, control)                         # [...] Scalar+
    thrust_magnitude = (thrust_squared + params.thrust_eps ** 2).square_root()
    turn = (mv.xy * (-(mv.a & state) / 2)).exp()                              # [...] Motor+
    acceleration = (turn >> control) / total_mass - params.gravity * north    # [...] State-
    return (
        kinematics(state)
        + vel_lift(acceleration)
        + (params.lever_arm * (mv.x & control) / total_inertia) * rate_axis
        - (thrust_magnitude / params.exhaust_speed) * mass_axis
        + (params.heat_rate * thrust_squared) * heat_axis
    )


def midpoint_step(state: State, control: Control, params: RocketParams, dt: float) -> State:
    """Explicit midpoint step (`[...] State-`) of the variable-mass rocket over interval `dt`."""
    midpoint = state + (dt / 2) * rocket_rate(state, control, params)         # [...] State-
    return state + dt * rocket_rate(midpoint, control, params)


def softplus_barrier(excess: Scalar, sharpness: float) -> Scalar:
    """Smooth quadratic barrier `softplus(excess)^2 / 2` (`[...] Scalar+`) free of exponential overflow."""
    scaled = sharpness * excess                                               # [...] Scalar+
    positive = (scaled + scaled.abs()) / 2                                    # [...] Scalar+
    soft = (positive + (1 + (-scaled.abs()).exp()).log()) / sharpness         # [...] Scalar+
    return 0.5 * soft ** 2


def stage_cost(state: State, control: Control, objective: LandingObjective, dt: float) -> Scalar:
    """Running stage cost (`[...] Scalar+`) combining attitude, nozzle heat, effort, throttle walls, and ground clearance."""
    state_reads = objective.state_planes & State                              # [3] Scalar+ <- State-
    state_effort = (objective.state_weights * state_reads * state_reads).sum(axis=0)
    control_reads = objective.control_planes & Control                        # [2] Scalar+ <- Control-
    control_effort = (objective.control_weights * control_reads * control_reads).sum(axis=0)
    control_penalty = softplus_barrier(
        (objective.control_walls & control[..., None]) - objective.control_limits,
        objective.barrier_sharpness,
    ).sum(axis=-1)                                                            # [...] Scalar+
    ground_penalty = softplus_barrier(ground_wall & state, objective.barrier_sharpness)
    return dt * (
        0.5 * state_effort(state, state)
        + 0.5 * control_effort(control, control)
        + objective.barrier_weight * control_penalty
        + objective.ground_weight * ground_penalty
    )


def terminal_riccati_cost(objective: LandingObjective) -> StateCost:
    """Symmetric terminal state cost penalizing touchdown error and nozzle temperature."""
    reads = objective.terminal_planes & State                                 # [7] Scalar+ <- State-
    return (objective.terminal_weights * reads * reads).sum(axis=0)


def terminal_cost(state: State, objective: LandingObjective) -> Scalar:
    """Touchdown objective rewarding remaining propellant mass `-fuel_value * (mv.m & state)`."""
    return 0.5 * terminal_riccati_cost(objective)(state, state) - objective.fuel_value * (mv.m & state)


def psd_control(curvature: ControlCost) -> ControlCost:
    """Positive-semidefinite projection of a symmetric control curvature."""
    eigenvalues, directions = curvature.eigh(control_metric)                  # [2] Scalar+, [2] Control-
    clipped = (eigenvalues + eigenvalues.abs()) / 2                           # [2] Scalar+
    dual_directions = control_metric(directions, Control)                     # [2] Scalar+ <- Control-
    return (clipped * dual_directions * dual_directions).sum(axis=0)


def rollout(
    initial: State,
    bias_controls: Control,
    feedbacks: Feedback,
    params: RocketParams,
    objective: LandingObjective,
    dt: float,
) -> tuple[State, State, Control, Scalar]:
    """Forward flight states (`[n_steps] State-`), touchdown state (`[] State-`), controls, and total objective."""
    def step(state: State, policy: tuple[Control, Feedback]) -> tuple[State, tuple[State, Control]]:
        bias_control, feedback = policy
        control = bias_control + feedback(state)                              # [] Control-
        return midpoint_step(state, control, params, dt), (state, control)

    final_state, (states, controls) = jax.lax.scan(step, initial, (bias_controls, feedbacks))
    total_cost = stage_cost(states, controls, objective, dt).sum(axis=0) + terminal_cost(final_state, objective)
    return states, final_state, controls, total_cost


def backward_sweep(
    states: State,
    final_state: State,
    controls: Control,
    params: RocketParams,
    objective: LandingObjective,
    dt: float,
    damping: jnp.ndarray,
) -> tuple[Costate, StateCost, Control, Feedback]:
    """Backward Pontryagin costates, local value curvatures, feedforward steps, and feedback gains."""
    dynamics_all, actuation_all = derivative(lambda pair: midpoint_step(pair[0], pair[1], params, dt))((states, controls))
    stage_state_slopes, stage_control_slopes = derivative(
        lambda pair: stage_cost(pair[0], pair[1], objective, dt),
    )((states, controls))
    stage_state_curvatures = derivative(derivative(lambda state: stage_cost(state, controls, objective, dt)))(states)
    terminal_costate = derivative(lambda state: terminal_cost(state, objective))(final_state)   # [] Scalar+ <- State-
    terminal_riccati = terminal_riccati_cost(objective)                       # [] Scalar+ <- (State-, State-)

    def step(
        carry: tuple[Costate, StateCost],
        step_data: tuple[State, Control, Dynamics, Actuation, Costate, ControlSlope, StateCost],
    ) -> tuple[tuple[Costate, StateCost], tuple[Costate, StateCost, Control, Feedback]]:
        costate, riccati = carry
        state, control, dynamics, actuation, stage_state_slope, stage_control_slope, stage_state_curvature = step_data
        # Pull future costate and local value curvature back by composition without a metric.
        state_slope = stage_state_slope + costate(dynamics)                   # [] Scalar+ <- State-
        control_slope = stage_control_slope + costate(actuation)              # [] Scalar+ <- Control-
        hamiltonian = lambda trial: stage_cost(state, trial, objective, dt) + costate(
            midpoint_step(state, trial, params, dt),
        )
        hamiltonian_curvature = psd_control(derivative(derivative(hamiltonian))(control))
        action_curvature = hamiltonian_curvature + riccati(actuation, actuation)
        cross_curvature = riccati(dynamics, actuation)                        # [] Scalar+ <- (State-, Control-)

        damped_curvature = action_curvature + damping * control_metric        # [] Scalar+ <- (Control-, Control-)
        feedforward = -damped_curvature.solve(control_slope)                  # [] Control-
        feedback = -damped_curvature.solve(cross_curvature)                   # [] Control- <- State-
        # Closed-loop pullback preserves symmetry and positive definiteness of the value curvature.
        closed_loop = dynamics + actuation(feedback)                          # [] State- <- State-
        prev_costate = (
            state_slope
            + (control_slope + action_curvature(Control, feedforward))(feedback)
            + cross_curvature(State, feedforward)
        )                                                                     # [] Scalar+ <- State-
        prev_riccati = (
            stage_state_curvature
            + hamiltonian_curvature(feedback, feedback)
            + riccati(closed_loop, closed_loop)
        )                                                                     # [] Scalar+ <- (State-, State-)
        return (prev_costate, prev_riccati), (prev_costate, prev_riccati, feedforward, feedback)

    step_inputs = (
        states, controls, dynamics_all, actuation_all,
        stage_state_slopes, stage_control_slopes, stage_state_curvatures,
    )
    _, (costates, riccatis, feedforwards, feedbacks) = jax.lax.scan(
        step, (terminal_costate, terminal_riccati), step_inputs, reverse=True,
    )
    return costates, riccatis, feedforwards, feedbacks


@partial(jax.jit, static_argnames=("params", "dt", "n_iterations"))
def optimize_landing(
    initial: State,
    initial_controls: Control,
    params: RocketParams,
    objective: LandingObjective,
    dt: float,
    n_iterations: int,
    initial_damping: float,
    step_scales: jnp.ndarray,
) -> tuple[State, State, Control, Costate, StateCost]:
    """Optimal flight states, touchdown state, controls, Pontryagin costates, and local value curvatures."""
    zero_feedbacks = 0 * initial_controls * (mv.x & State)                    # [n_steps] Control- <- State-
    states, final_state, controls, current_cost = rollout(
        initial, initial_controls, zero_feedbacks, params, objective, dt,
    )
    damping = jnp.asarray(initial_damping, dtype=jnp.float64)

    def iteration(
        _: int,
        carry: tuple[State, State, Control, Scalar, jnp.ndarray],
    ) -> tuple[State, State, Control, Scalar, jnp.ndarray]:
        states, final_state, controls, current_cost, damping = carry
        _, _, feedforwards, feedbacks = backward_sweep(states, final_state, controls, params, objective, dt, damping)
        bias_trials = controls + step_scales[:, None] * feedforwards - feedbacks(states)   # [n_scales, n_steps] Control-
        trial_states, trial_finals, trial_controls, trial_costs = jax.vmap(
            lambda bias: rollout(initial, bias, feedbacks, params, objective, dt),
        )(bias_trials)
        best = trial_costs.argmin()
        improved = trial_costs[best] < current_cost
        return (
            where(improved, trial_states[best], states),
            where(improved, trial_finals[best], final_state),
            where(improved, trial_controls[best], controls),
            where(improved, trial_costs[best], current_cost),
            jnp.where(improved, jnp.clip(damping * 0.4, 1e-7, 1e4), jnp.clip(damping * 5.0, 1e-7, 1e4)),
        )

    states, final_state, controls, _, _ = jax.lax.fori_loop(
        0, n_iterations, iteration, (states, final_state, controls, current_cost, damping),
    )
    costates, riccatis, _, _ = backward_sweep(
        states, final_state, controls, params, objective, dt, jnp.asarray(0.0, dtype=jnp.float64),
    )
    return states, final_state, controls, costates, riccatis
