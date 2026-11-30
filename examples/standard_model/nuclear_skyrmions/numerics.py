"""Radial boundary-value solving and cubic Hermite interpolation stay isolated as numerical helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_bvp

from numga import Algebra, Extensor, NumpyContext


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
