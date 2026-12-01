"""Radial boundary-value solving, cubic Hermite interpolation, zero-mean conjugate gradients, and
arrested-momentum Lie-group relaxation helpers stay isolated from physical equations."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_bvp

from numga import Algebra, Extensor, NumpyContext, where


# --- plumbing -------------------------------------------------------------------------
def equilibrium_profile(
    equation: Callable,
    ga: Algebra,
    radius: float,
    pion_mass: float,
    n_nodes: int,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The equilibrium hedgehog profile connects a central half-turn to the antipodal vacuum on the three-sphere."""
    edge = radius * 1e-4
    distances = np.linspace(edge, np.pi * radius - edge, n_nodes)    # [n_nodes]
    width = 1.5
    angles = np.pi * (1 - distances / np.sqrt(distances ** 2 + width ** 2))   # [n_nodes]
    slopes = -np.pi * width ** 2 / (distances ** 2 + width ** 2) ** 1.5       # [n_nodes]
    mv = NumpyContext(ga).multivector

    def derivative(distance: np.ndarray, state: np.ndarray) -> np.ndarray:
        radial_distance, radial_angle, radial_slope = (
            mv.scalar(value[..., None]) for value in (distance, state[0], state[1])
        )
        curvature = equation(radial_distance, radial_angle, radial_slope, radius, pion_mass)   # [...] Scalar+
        return np.stack((radial_slope.to_array(), curvature.to_array()))

    solved = solve_bvp(
        derivative,
        lambda left, right: np.array([left[0] - edge * left[1] - np.pi, right[0] + edge * right[1]]),
        distances,
        np.stack((angles, slopes)),
        tol=tolerance,
        max_nodes=4 * n_nodes,
    )
    if not solved.success:
        raise RuntimeError(solved.message)
    nodes = np.linspace(0, np.pi * radius, n_nodes)                  # [n_nodes]
    values = solved.sol(np.clip(nodes, distances[0], distances[-1]))
    values[0, 0], values[0, -1] = np.pi, 0
    return nodes, values[0], values[1]


def profile_at(
    distance: Extensor,
    nodes: np.ndarray,
    angles: np.ndarray,
    slopes: np.ndarray,
) -> tuple[Extensor, Extensor]:
    """Cubic Hermite interpolation samples both the radial angle and its derivative as typed scalar extensors."""
    xp = distance.context.xp
    positions = distance.to_array()
    node_values, angle_values, slope_values = (xp.asarray(values) for values in (nodes, angles, slopes))
    index = xp.clip(xp.searchsorted(node_values, positions) - 1, 0, len(node_values) - 2)
    interval = node_values[index + 1] - node_values[index]
    fraction = (positions - node_values[index]) / interval
    start, end = angle_values[index], angle_values[index + 1]
    first, last = interval * slope_values[index], interval * slope_values[index + 1]
    angle = (
        (2 * fraction ** 3 - 3 * fraction ** 2 + 1) * start
        + (-2 * fraction ** 3 + 3 * fraction ** 2) * end
        + (fraction ** 3 - 2 * fraction ** 2 + fraction) * first
        + (fraction ** 3 - fraction ** 2) * last
    )
    slope = (
        (6 * fraction ** 2 - 6 * fraction) * start
        + (-6 * fraction ** 2 + 6 * fraction) * end
        + (3 * fraction ** 2 - 4 * fraction + 1) * first
        + (3 * fraction ** 2 - 2 * fraction) * last
    ) / interval
    return tuple(distance.context.extensor(distance.gatype, value[..., None]) for value in (angle, slope))


def _fori_loop(n_iterations: int, body: Callable, carry, sample: Extensor):
    """Runs `body` for `n_iterations`, using `jax.lax.fori_loop` under `JaxContext`."""
    if getattr(sample.context.xp, "__name__", "") == "jax.numpy":
        import jax

        return jax.lax.fori_loop(0, n_iterations, body, carry)
    for index in range(n_iterations):
        carry = body(index, carry)
    return carry


def zero_mean_conjugate_gradient(
    apply_operator: Callable[[Extensor], Extensor],
    rhs: Extensor,
    initial: Extensor,
    n_iterations: int,
) -> Extensor:
    """Zero-mean solution of `apply_operator(potential) == rhs` by `n_iterations` conjugate-gradient steps from `initial`."""
    unit = initial.context.multivector.scalar()                      # [] Scalar+
    x_init = initial - initial.sites.mean()                          # Scalar+[V]
    r_init = rhs - apply_operator(x_init)                            # Antiscalar-[V]
    p_init = r_init.dual_inverse() - r_init.dual_inverse().sites.mean()   # Scalar+[V]
    rs_init = (p_init & r_init).sites.sum()                          # [] Scalar+

    def body(_, state):
        solution, residual, direction, rs = state
        applied = apply_operator(direction)                          # Antiscalar-[V]
        curvature = (direction & applied).sites.sum()                # [] Scalar+
        alpha = where(curvature > 1e-30, rs / where(curvature > 1e-30, curvature, unit), 0)   # [] Scalar+
        updated = solution + alpha * direction                       # Scalar+[V]
        next_solution = updated - updated.sites.mean()               # Scalar+[V]
        next_residual = residual - alpha * applied                   # Antiscalar-[V]
        preconditioned = next_residual.dual_inverse() - next_residual.dual_inverse().sites.mean()   # Scalar+[V]
        next_rs = (preconditioned & next_residual).sites.sum()       # [] Scalar+
        beta = where(rs > 1e-30, next_rs / where(rs > 1e-30, rs, unit), 0)   # [] Scalar+
        next_direction = preconditioned + beta * direction           # Scalar+[V]
        return next_solution, next_residual, next_direction - next_direction.sites.mean(), next_rs

    solution, _, _, _ = _fori_loop(n_iterations, body, (x_init, r_init, p_init, rs_init), initial)
    return solution


def preconditioned_zero_mean_cg(
    apply_operator: Callable[[Extensor], Extensor],
    rhs: Extensor,
    initial: Extensor,
    volume_share: Extensor,
    inverse_diagonal: Extensor,
    n_iterations: int,
) -> Extensor:
    """Volume-weighted zero-mean solution of `apply_operator(potential) == rhs` by diagonal-preconditioned conjugate gradients."""
    unit = initial.context.multivector.scalar()                      # [] Scalar+
    x_init = initial - (volume_share * initial).sites.sum()          # Scalar+[V]
    r_init = rhs - apply_operator(x_init)                            # Antiscalar-[V]
    scaled_init = inverse_diagonal * r_init.dual_inverse()           # Scalar+[V]
    p_init = scaled_init - (volume_share * scaled_init).sites.sum()  # Scalar+[V]
    inner_init = (p_init & r_init).sites.sum()                       # [] Scalar+

    def body(_, state):
        solution, residual, direction, inner = state
        applied = apply_operator(direction)                          # Antiscalar-[V]
        curvature = (direction & applied).sites.sum()                # [] Scalar+
        step = where(curvature > 1e-30, inner / where(curvature > 1e-30, curvature, unit), 0)   # [] Scalar+
        updated = solution + step * direction                        # Scalar+[V]
        next_solution = updated - (volume_share * updated).sites.sum()   # Scalar+[V]
        next_residual = residual - step * applied                    # Antiscalar-[V]
        scaled = inverse_diagonal * next_residual.dual_inverse()     # Scalar+[V]
        preconditioned = scaled - (volume_share * scaled).sites.sum()   # Scalar+[V]
        next_inner = (preconditioned & next_residual).sites.sum()    # [] Scalar+
        beta = where(inner > 1e-30, next_inner / where(inner > 1e-30, inner, unit), 0)   # [] Scalar+
        combined = preconditioned + beta * direction                 # Scalar+[V]
        next_direction = combined - (volume_share * combined).sites.sum()   # Scalar+[V]
        return next_solution, next_residual, next_direction, next_inner

    solution, _, _, _ = _fori_loop(n_iterations, body, (x_init, r_init, p_init, inner_init), initial)
    return solution


def arrested_flow_step(
    step_time: float,
    field: Extensor,
    rate: Extensor,
    torque: Extensor,
    acceleration: Extensor,
    damping: float,
    max_turn: float,
) -> tuple[Extensor, Extensor]:
    """One arrested-momentum Lie-group relaxation step resetting `rate` whenever `torque` opposes it and clamping local turns to `max_turn`."""
    power = (rate & torque).sites.sum()                              # [] Scalar+
    carried_rate = rate * where(power > 0, power * 0 + 1, 0)         # Rate+[V]
    damped_rate = (carried_rate + step_time * acceleration) * damping   # Rate+[V]
    step_turn = damped_rate * step_time                              # Rate+[V]
    turn_norm = step_turn.norm()                                     # Scalar+[V]
    safe_norm = where(turn_norm > max_turn, turn_norm, turn_norm * 0 + 1)   # Scalar+[V]
    scale = where(turn_norm > max_turn, max_turn / safe_norm, turn_norm * 0 + 1)   # Scalar+[V]
    return ((step_turn * scale).exp() * field).normalized(), damped_rate * scale
