"""Generic orthogonal time integrators for explicit Runge-Kutta and symplectic Verlet stepping.

Each routine operates on any state supporting linear combinations (`Extensor`, `MultiChain`, or
nested tuples of them) so physics cells stay focused on the equations of motion rather than
stepping boilerplate.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TypeVar

State = TypeVar("State")


def _add(left: State, right: State) -> State:
    if isinstance(left, tuple):
        return tuple(_add(a, b) for a, b in zip(left, right))
    return left + right


def _scale(factor: float, value: State) -> State:
    if isinstance(value, tuple):
        return tuple(_scale(factor, item) for item in value)
    return factor * value


def rk4_step(state: State, derivative: Callable[[State], State], dt: float) -> State:
    """One classical fourth-order Runge-Kutta step advancing `d_t state = derivative(state)` by `dt`."""
    k1 = derivative(state)
    k2 = derivative(_add(state, _scale(0.5 * dt, k1)))
    k3 = derivative(_add(state, _scale(0.5 * dt, k2)))
    k4 = derivative(_add(state, _scale(dt, k3)))
    weighted = _add(_add(k1, _scale(2.0, _add(k2, k3))), k4)
    return _add(state, _scale(dt / 6.0, weighted))


def evolve_rk4(
    initial: State,
    derivative: Callable[[State], State],
    dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[State]:
    """Yields `n_frames` states starting from `initial`, taking `n_substeps` fourth-order
    Runge-Kutta steps of size `dt` between successive frames."""
    state = initial
    for frame in range(n_frames):
        yield state
        if frame < n_frames - 1:
            for _ in range(n_substeps):
                state = rk4_step(state, derivative, dt)


def verlet_step(
    position: State,
    momentum: State,
    force: Callable[[State], State],
    dt: float,
) -> tuple[State, State]:
    """One symplectic velocity-Verlet (kick-drift-kick) step advancing `(position, momentum)` under
    `d_t position = momentum`, `d_t momentum = force(position)` by `dt`."""
    half_momentum = _add(momentum, _scale(0.5 * dt, force(position)))
    next_position = _add(position, _scale(dt, half_momentum))
    next_momentum = _add(half_momentum, _scale(0.5 * dt, force(next_position)))
    return next_position, next_momentum


def evolve_verlet(
    initial_position: State,
    initial_momentum: State,
    force: Callable[[State], State],
    dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[State, State]]:
    """Yields `n_frames` `(position, momentum)` pairs starting from `(initial_position,
    initial_momentum)`, taking `n_substeps` symplectic velocity-Verlet steps of size `dt` between
    successive frames."""
    position, momentum = initial_position, initial_momentum
    for frame in range(n_frames):
        yield position, momentum
        if frame < n_frames - 1:
            for _ in range(n_substeps):
                position, momentum = verlet_step(position, momentum, force, dt)
