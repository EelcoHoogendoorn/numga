"""Simplicial topologies on the three-sphere and fourth-order Munthe-Kaas Lie stepping."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TypeVar

import numpy as np

from numga import Extensor, GAType
from numga.topology import Simplicial
from examples.util import shapes

State = TypeVar("State")


# --- plumbing -------------------------------------------------------------------------
@cache
def spherical_polytope() -> tuple[Simplicial, np.ndarray]:
    """Cached 600-cell simplicial topology and vertex coordinates on the three-sphere."""
    return shapes.polytope((3, 3, 5))


@cache
def cubical_boundary(n_axis: int) -> tuple[Simplicial, np.ndarray]:
    """Cached hypercube boundary simplicial topology and unprojected vertex coordinates."""
    axis = np.linspace(-1, 1, n_axis)
    grid, coordinates = shapes.box([axis] * 4)
    boundary = grid.border
    keep, corners = np.unique(boundary.elements[-1], return_inverse=True)
    topology = Simplicial(len(keep), corners.reshape(boundary.elements[-1].shape))
    return topology, coordinates[keep]


def spherical_universe(mv, plane_type: GAType) -> tuple[Simplicial, Extensor]:
    """The regular 600-cell supplies unit-antinorm sites on the three-sphere and its closed tetrahedral topology."""
    topology, coordinates = spherical_polytope()
    return topology, mv(plane_type, coordinates).dual().field()


def cubical_universe(n_axis: int, focus: float, mv, plane_type: GAType) -> tuple[Simplicial, Extensor]:
    """A stereographically focused hypercube boundary places unit-antinorm sites on the three-sphere near the north pole."""
    topology, coordinates = cubical_boundary(n_axis)
    origin = mv.w.dual()                                             # [] Point-
    vertices = mv(plane_type, coordinates).dual().field()            # Point-[V]
    vertices = vertices / vertices.antinorm()                        # Point-[V]
    height = mv.w & vertices                                         # Scalar+[V]
    focus_squared = focus ** 2
    denominator = 1 + focus_squared + (1 - focus_squared) * height   # Scalar+[V]
    radial = origin * ((1 - focus_squared) + (1 + focus_squared) * height)   # Point-[V]
    transverse = 2 * focus * (vertices - origin * height)            # Point-[V]
    return topology, (radial + transverse) / denominator


def zero_state(state: State) -> State:
    """A zero field or tuple of zero fields matching the layout of `state`."""
    if isinstance(state, tuple):
        return tuple(item * 0 for item in state)
    return state * 0


def add_scaled(base: State, increment: State, scale: float) -> State:
    """Linear combination `base + increment * scale` over a single extensor or a tuple of extensors."""
    if isinstance(base, tuple):
        return tuple(left + right * scale for left, right in zip(base, increment))
    return base + increment * scale


def left_rkmk4(
    motor: Extensor,
    linear: State,
    step_time: float,
    rates: Callable,
    scan: Callable,
) -> tuple[Extensor, State]:
    """Fourth-order Munthe-Kaas Lie stepping advances a unit rotor field together with linear conjugate fields."""
    xp = motor.context.xp
    fractions = xp.asarray([0.0, 0.5, 0.5, 1.0])
    weights = xp.asarray([1.0, 2.0, 2.0, 1.0])
    zero_turn = motor.restrict[2] * 0                                # Rate+[V]
    zero_linear = zero_state(linear)

    def stage(state, coefficients):
        previous_turn, previous_linear, total_turn, total_linear = state
        fraction, weight = coefficients
        turn = previous_turn * (step_time * fraction)                # Rate+[V]
        shifted_motor = (turn.exp() * motor).normalized()            # Chiral+[V]
        shifted_linear = add_scaled(linear, previous_linear, step_time * fraction)
        generator, linear_rate = rates(shifted_motor, shifted_linear)
        # Truncated inverse dexpin map corrects Lie-algebra stages to fourth order on Spin(3).
        change = generator - turn.commutator(generator) + turn.commutator(turn.commutator(generator)) / 3   # Rate+[V]
        return (
            change,
            linear_rate,
            total_turn + weight * change,
            add_scaled(total_linear, linear_rate, weight),
        ), None

    initial = (zero_turn, zero_linear, zero_turn, zero_linear)
    (_, _, total_turn, total_linear), _ = scan(stage, initial, (fractions, weights))
    next_motor = ((total_turn * (step_time / 6)).exp() * motor).normalized()   # Chiral+[V]
    next_linear = add_scaled(linear, total_linear, step_time / 6)
    return next_motor, next_linear
