"""Non-metric Pontryagin optimal control of a thrust-vectoring rocket lander in planar projective geometry joined with
six degenerate state directions for pitch, velocities, pitch rate, propellant mass, and nozzle temperature.

A descending rocket carries heterogeneous physical quantities that share no Euclidean inner product: spatial position
in metres, pitch angle in radians, linear and angular velocities, remaining fuel mass in kilograms, and nozzle thermal
load in kelvin. As the engine burns propellant, total mass and rotational inertia drop dynamically, raising the
thrust-to-weight ratio while heating the nozzle quadratically with thrust. Joining planar projective geometry
`x+ y+ w0` with `a0 u0 v0 r0 m0 h0` places the rigid-body hull geometry and all eight heterogeneous state variables
inside one algebra.

An eight-dimensional state perturbation `State-` pairs without a metric against its extrinsic complement `Costate+`
through the regressive product, so `costate & state_rate` forms the Pontryagin Hamiltonian in units of cost rate,
`costate & mass_axis` reads the shadow price of fuel, and `costate & heat_axis` reads the shadow price of nozzle heat.
Linearizing each discrete rocket step into `State- <- State-` and `State- <- Control-` maps pulls the costate backward
via `f_s.adjugate()` and propagates the Riccati duality map `riccati` (`Costate+ <- State-`, symmetric under
`riccati == riccati.adjugate()`) without a metric anywhere in the sweep.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from numga import Algebra, NumpyContext, stack

# Planar projective geometry `x+ y+ w0` joined with pitch, velocity, pitch-rate, fuel-mass, and nozzle-heat axes.
ga = Algebra("x+y+w0") * Algebra("a0u0v0r0m0h0")
mv = NumpyContext(ga).multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Plane = ga.gatype.vector()                                                    # Vector+
Point = ga.gatype.antivector()                                                # Antivector-
Motor = ga.gatype.rotor().derive.within("x y w")                              # Rotor+

# Eight heterogeneous state directions and their extrinsic Pontryagin costates (shadow prices).
Costate = Plane.derive.without("w")                                           # Vector+
State = Costate.derive.dual                                                   # Antivector-
# Two-component body-frame thrust control `(gimbal_force, axial_thrust)` and its cost slope.
ControlSlope = Plane.derive.within("x y")                                     # Vector+
Control = ControlSlope.derive.dual                                            # Antivector-

StateMap = ga.gatype((State, State))                                          # State- <- State-
ControlMap = ga.gatype((State, Control))                                      # State- <- Control-
RiccatiMap = ga.gatype((Costate, State))                                      # Costate+ <- State-
ControlHessian = ga.gatype((ControlSlope, Control))                           # ControlSlope+ <- Control-
FeedbackMap = ga.gatype((Control, State))                                     # Control- <- State-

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

# Static linear structure maps shared across dynamics, linearization, and objective derivatives.
vel_lift = u_axis * (mv.x & State) + v_axis * (mv.y & State)                  # [] State- <- State-
control_eye = mv.x * (mv.x & Control) + mv.y * (mv.y & Control)               # [] ControlSlope+ <- Control-
ground_wall = -mv.y                                                           # [] Costate+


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


class LandingWeights(NamedTuple):
    """Running and terminal Pontryagin objective weights trading fuel preservation against nozzle heating."""
    fuel_value: float
    heat_weight: float
    heat_terminal: float
    axial_effort: float
    gimbal_effort: float
    angle_weight: float
    rate_weight: float
    barrier_weight: float
    barrier_sharpness: float
    ground_weight: float
    terminal_pos: float
    terminal_angle: float
    terminal_vel: float
    terminal_rate: float


# --- math -----------------------------------------------------------------------------
def pose_motor(state: State) -> Motor:
    """Planar rigid-body motor (`[...] Motor+`) placing the rocket at `(x, y)` with pitch angle `a`."""
    x_pos, y_pos, angle = mv.x & state, mv.y & state, mv.a & state            # [...] Scalar+, Scalar+, Scalar+
    translation = ((x_pos * mv.xw + y_pos * mv.yw) / 2).exp()                 # [...] Motor+
    rotation = (mv.xy * (-angle / 2)).exp()                                   # [...] Motor+
    return translation * rotation


def kinematics_map(params: RocketParams) -> StateMap:
    """Linear drift map (`[] State- <- State-`) advancing positions, pitch angle, and radiative nozzle cooling."""
    return (
        east * (mv.u & State)
        + north * (mv.v & State)
        + angle_axis * (mv.r & State)
        - params.cool_rate * heat_axis * (mv.h & State)
    )


def smooth_hinge(excess: Scalar, sharpness: float) -> tuple[Scalar, Scalar, Scalar]:
    """Twice-differentiable penalty `softplus(excess)^2 / 2` with its first and second derivatives (`[...] Scalar+`)."""
    scaled = sharpness * excess                                               # [...] Scalar+
    # Keep every exponential argument non-positive so large negative margins never overflow.
    positive = (scaled + scaled.abs()) / 2                                    # [...] Scalar+
    negative = (scaled - scaled.abs()) / 2                                    # [...] Scalar+
    decay = (-scaled.abs()).exp()                                             # [...] Scalar+
    soft = (positive + (1 + decay).log()) / sharpness                         # [...] Scalar+
    sigmoid = negative.exp() / (1 + decay)                                    # [...] Scalar+
    return 0.5 * soft ** 2, soft * sigmoid, sigmoid ** 2 + sharpness * soft * sigmoid * (1 - sigmoid)


def rocket_rate(state: State, control: Control, params: RocketParams) -> State:
    """Continuous-time rate (`[...] State-`) of the eight-dimensional variable-mass, heated-nozzle rocket."""
    fuel = mv.m & state                                                       # [...] Scalar+
    total_mass = params.dry_mass + fuel                                       # [...] Scalar+
    total_inertia = params.dry_inertia + params.fuel_inertia_factor * fuel    # [...] Scalar+
    thrust_sq = control_eye(control) & control                                # [...] Scalar+
    thrust_norm = (thrust_sq + params.thrust_eps ** 2).square_root()          # [...] Scalar+

    turn = (mv.xy * (-(mv.a & state) / 2)).exp()                              # [...] Motor+
    accel = (turn >> control) / total_mass - params.gravity * north           # [...] State-
    return (
        kinematics_map(params)(state)
        + vel_lift(accel)
        + (params.lever_arm * (mv.x & control) / total_inertia) * rate_axis
        - (thrust_norm / params.exhaust_speed) * mass_axis
        + (params.heat_rate * thrust_sq) * heat_axis
    )


def linearize_rate(state: State, control: Control, params: RocketParams) -> tuple[StateMap, ControlMap]:
    """Analytical state (`[...] State- <- State-`) and control (`[...] State- <- Control-`) Jacobians of `rocket_rate`."""
    fuel = mv.m & state                                                       # [...] Scalar+
    total_mass = params.dry_mass + fuel                                       # [...] Scalar+
    total_inertia = params.dry_inertia + params.fuel_inertia_factor * fuel    # [...] Scalar+
    thrust_slope = control_eye(control)                                       # [...] ControlSlope+
    thrust_norm = ((thrust_slope & control) + params.thrust_eps ** 2).square_root()

    turn = (mv.xy * (-(mv.a & state) / 2)).exp()                              # [...] Motor+
    world_thrust = turn >> control                                            # [...] State-
    jac_s = (
        kinematics_map(params)
        - vel_lift(mv.xy.commutator(world_thrust) / total_mass) * (mv.a & State)
        - vel_lift(world_thrust / total_mass ** 2) * (mv.m & State)
        - (params.lever_arm * (mv.x & control) * params.fuel_inertia_factor / total_inertia ** 2)
        * rate_axis * (mv.m & State)
    )                                                                         # [...] State- <- State-
    jac_c = (
        vel_lift(turn >> Control) / total_mass
        + (params.lever_arm / total_inertia) * rate_axis * (mv.x & Control)
        - (1 / (params.exhaust_speed * thrust_norm)) * mass_axis * (thrust_slope & Control)
        + (2 * params.heat_rate) * heat_axis * (thrust_slope & Control)
    )                                                                         # [...] State- <- Control-
    return jac_s, jac_c


def rk2_step(state: State, control: Control, params: RocketParams, dt: float) -> State:
    """Explicit midpoint (RK2) step (`[...] State-`) of the variable-mass rocket."""
    k1 = rocket_rate(state, control, params)                                  # [...] State-
    return state + dt * rocket_rate(state + (dt / 2) * k1, control, params)


def linearize_step(state: State, control: Control, params: RocketParams, dt: float) -> tuple[StateMap, ControlMap]:
    """Exact chain-rule state (`[...] State- <- State-`) and control (`[...] State- <- Control-`) Jacobians of `rk2_step`."""
    mid = state + (dt / 2) * rocket_rate(state, control, params)              # [...] State-
    a0, b0 = linearize_rate(state, control, params)
    am, bm = linearize_rate(mid, control, params)
    return State + dt * am(State + (dt / 2) * a0), dt * (bm + (dt / 2) * am(b0))


def stage_cost_derivatives(
    state: State,
    control: Control,
    params: RocketParams,
    weights: LandingWeights,
    dt: float,
) -> tuple[Scalar, Costate, ControlSlope, RiccatiMap, ControlHessian]:
    """Stage cost (`[...] Scalar+`), costate and control slopes, and symmetric duality Hessians."""
    state_effort = (
        weights.angle_weight * mv.a * (mv.a & State)
        + weights.rate_weight * mv.r * (mv.r & State)
        + weights.heat_weight * mv.h * (mv.h & State)
    )                                                                         # [] Costate+ <- State-
    control_effort = (
        weights.gimbal_effort * mv.x * (mv.x & Control)
        + weights.axial_effort * mv.y * (mv.y & Control)
    )                                                                         # [] ControlSlope+ <- Control-
    # Four linear control walls enforce `[min_thrust, max_thrust]` and the gimbal cone `|t_g| <= ratio * t_a`.
    control_walls = stack([
        -mv.y, mv.y, mv.x - params.gimbal_ratio * mv.y, -mv.x - params.gimbal_ratio * mv.y,
    ])                                                                        # [4] ControlSlope+
    control_limits = np.array([-params.min_thrust, params.max_thrust, 0.0, 0.0])

    c_val, c_slope, c_curv = smooth_hinge(
        (control_walls & control[..., None]) - control_limits, weights.barrier_sharpness,
    )
    g_val, g_slope, g_curv = smooth_hinge(ground_wall & state, weights.barrier_sharpness)

    cost = dt * (
        0.5 * (state_effort(state) & state)
        + 0.5 * (control_effort(control) & control)
        + weights.barrier_weight * c_val.sum(axis=-1)
        + weights.ground_weight * g_val
    )                                                                         # [...] Scalar+
    q_s = dt * (state_effort(state) + weights.ground_weight * g_slope * ground_wall)
    r_ss = dt * (state_effort + weights.ground_weight * g_curv * ground_wall * (ground_wall & State))
    q_c = dt * (control_effort(control) + weights.barrier_weight * (c_slope * control_walls).sum(axis=-1))
    r_cc = dt * (
        control_effort + weights.barrier_weight * (c_curv * control_walls * (control_walls & Control)).sum(axis=-1)
    )
    return cost, q_s, q_c, r_ss, r_cc


def terminal_riccati_map(weights: LandingWeights) -> RiccatiMap:
    """Symmetric terminal Riccati duality map (`[] Costate+ <- State-`) penalizing touchdown pose, speed, and heat."""
    return (
        weights.terminal_pos * (mv.x * (mv.x & State) + mv.y * (mv.y & State))
        + weights.terminal_angle * mv.a * (mv.a & State)
        + weights.terminal_vel * (mv.u * (mv.u & State) + mv.v * (mv.v & State))
        + weights.terminal_rate * mv.r * (mv.r & State)
        + weights.heat_terminal * mv.h * (mv.h & State)
    )


def trajectory_cost(
    states: State,
    controls: Control,
    params: RocketParams,
    weights: LandingWeights,
    dt: float,
) -> Scalar:
    """Total running plus terminal objective (`[] Scalar+`) evaluated across a trajectory."""
    stage_costs, _, _, _, _ = stage_cost_derivatives(states[:-1], controls, params, weights, dt)
    riccati_term = terminal_riccati_map(weights)                              # [] Costate+ <- State-
    final = states[-1]                                                        # [] State-
    term_cost = 0.5 * (riccati_term(final) & final) - weights.fuel_value * (mv.m & final)
    return stage_costs.sum(axis=0) + term_cost


def rollout_cost(
    initial: State,
    controls: Control,
    params: RocketParams,
    weights: LandingWeights,
    dt: float,
) -> tuple[State, Scalar]:
    """Forward trajectory (`[n_steps + 1] State-`) and total objective (`[] Scalar+`) for a control sequence."""
    states = [initial]
    for control in controls:
        states.append(rk2_step(states[-1], control, params, dt))
    trajectory = stack(states)                                                # [n_steps + 1] State-
    return trajectory, trajectory_cost(trajectory, controls, params, weights, dt)


def pontryagin_backward(
    states: State,
    controls: Control,
    params: RocketParams,
    weights: LandingWeights,
    dt: float,
    regularization: float,
) -> tuple[Costate, RiccatiMap, Control, FeedbackMap, ControlSlope]:
    """Backward Pontryagin costate and symmetric Riccati sweep across the trajectory."""
    n_steps = len(controls)
    _, q_s_all, q_c_all, r_ss_all, r_cc_all = stage_cost_derivatives(states[:-1], controls, params, weights, dt)
    f_s_all, f_c_all = linearize_step(states[:-1], controls, params, dt)

    riccati_next = terminal_riccati_map(weights)                              # [] Costate+ <- State-
    p_next = riccati_next(states[-1]) - weights.fuel_value * mv.m             # [] Costate+
    reg_map = regularization * control_eye                                    # [] ControlSlope+ <- Control-

    # Precompute control slopes and transverse directions for second-order Hamiltonian curvatures.
    thrust_slopes = control_eye(controls)                                     # [n_steps] ControlSlope+
    perp_slopes = mv.xy.commutator(thrust_slopes)                             # [n_steps] ControlSlope+
    thrust_norms = ((thrust_slopes & controls) + params.thrust_eps ** 2).square_root()
    heat_ddp_factor = 2 * dt * params.heat_rate * (1 - 0.5 * dt * params.cool_rate)

    costates, riccatis, feedforwards, feedbacks, stationarities = [p_next], [riccati_next], [], [], []
    for step in range(n_steps - 1, -1, -1):
        f_s, f_c = f_s_all[step], f_c_all[step]
        bellman_s = q_s_all[step] + f_s.adjugate()(p_next)                    # [] Costate+
        bellman_c = q_c_all[step] + f_c.adjugate()(p_next)                    # [] ControlSlope+

        # Positive-semidefinite control curvatures of `p_next & step` along nozzle heating and propellant burn.
        heat_price = p_next & heat_axis                                       # [] Scalar+
        mass_saving = -(p_next & mass_axis)                                   # [] Scalar+
        perp = perp_slopes[step]                                              # [] ControlSlope+
        dynamics_cc = (
            (heat_ddp_factor * (heat_price + heat_price.abs()) / 2) * control_eye
            + (dt * (mass_saving + mass_saving.abs()) / (2 * params.exhaust_speed * thrust_norms[step] ** 3))
            * (perp * (perp & Control) + params.thrust_eps ** 2 * control_eye)
        )                                                                     # [] ControlSlope+ <- Control-
        bellman_cc = r_cc_all[step] + dynamics_cc + f_c.adjugate()(riccati_next(f_c))
        bellman_cs = f_c.adjugate()(riccati_next(f_s))                        # [] ControlSlope+ <- State-
        bellman_sc = bellman_cs.adjugate()                                    # [] Costate+ <- Control-

        damped_cc = bellman_cc + reg_map                                      # [] ControlSlope+ <- Control-
        feedforward = -damped_cc.solve(bellman_c)                             # [] Control-
        feedback = -damped_cc.solve(bellman_cs)                               # [] Control- <- State-
        # Joseph-form update preserves symmetry `riccati == riccati.adjugate()` and positive definiteness.
        f_cl = f_s + f_c(feedback)                                            # [] State- <- State-
        p_next = (
            bellman_s
            + feedback.adjugate()(bellman_c + bellman_cc(feedforward))
            + bellman_sc(feedforward)
        )                                                                     # [] Costate+
        riccati_next = (
            r_ss_all[step]
            + feedback.adjugate()((r_cc_all[step] + dynamics_cc)(feedback))
            + f_cl.adjugate()(riccati_next(f_cl))
        )                                                                     # [] Costate+ <- State-

        costates.append(p_next)
        riccatis.append(riccati_next)
        feedforwards.append(feedforward)
        feedbacks.append(feedback)
        stationarities.append(bellman_c)

    return (
        stack(costates[::-1]),
        stack(riccatis[::-1]),
        stack(feedforwards[::-1]),
        stack(feedbacks[::-1]),
        stack(stationarities[::-1]),
    )


def optimize_landing(
    initial: State,
    initial_controls: Control,
    params: RocketParams,
    weights: LandingWeights,
    dt: float,
    n_iterations: int,
    regularization: float,
    step_scales: np.ndarray,
) -> tuple[State, Control, Costate, RiccatiMap, ControlSlope]:
    """Converged landing trajectory, controls, Pontryagin costates, Riccati duality maps, and stationarity residuals."""
    controls = initial_controls                                               # [n_steps] Control-
    states, current_cost = rollout_cost(initial, controls, params, weights, dt)
    reg = regularization

    for _ in range(n_iterations):
        _, _, feedforwards, feedbacks, _ = pontryagin_backward(states, controls, params, weights, dt, reg)
        for alpha in step_scales:
            trial_states, trial_controls = [initial], []
            state = initial                                                   # [] State-
            for step in range(len(controls)):
                control = controls[step] + alpha * feedforwards[step] + feedbacks[step](state - states[step])
                state = rk2_step(state, control, params, dt)
                trial_controls.append(control)
                trial_states.append(state)
            trial_traj, trial_ctrl = stack(trial_states), stack(trial_controls)
            trial_cost = trajectory_cost(trial_traj, trial_ctrl, params, weights, dt)
            if trial_cost < current_cost:
                states, controls, current_cost = trial_traj, trial_ctrl, trial_cost
                reg = max(1e-6, reg * 0.4)
                break
        else:
            reg = min(reg * 5.0, 1e4)
            if reg >= 1e4:
                break

    costates, riccatis, _, _, stationarities = pontryagin_backward(states, controls, params, weights, dt, 0.0)
    return states, controls, costates, riccatis, stationarities
