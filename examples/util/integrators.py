"""Generic geometric and symplectic time integrators for extensors, chains, and Lie-group rotors.

Each routine operates on any state supporting linear combinations (`Extensor`, `MultiChain`, or
nested tuples of them) so physics cells stay focused on the equations of motion rather than
stepping boilerplate:
- Symplectic velocity-Verlet (`verlet_step`, `evolve_verlet`) for canonical second-order systems
- Symplectic staggered leapfrog (`leapfrog_step`, `evolve_leapfrog`) for coupled first-order pairs
- Symplectic and unitary implicit midpoint (`midpoint_step`, `evolve_midpoint`) for general
  Hamiltonian and skew-adjoint wave equations
- Generalized symplectic Lie-Verlet (`lie_verlet_step`) for `Spin(n)` / `Motor` systems with
  exponential manifold updates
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


def midpoint_step(
    state: State,
    derivative: Callable[[State], State],
    dt: float,
    n_passes: int = 6,
) -> State:
    """One symplectic, time-reversible implicit midpoint step advancing `d_t state = derivative(state)`
    by `dt` via `n_passes` fixed-point refinements; preserves quadratic norms identically on linear
    skew-adjoint wave equations."""
    mid = _add(state, _scale(0.5 * dt, derivative(state)))
    for _ in range(n_passes - 1):
        mid = _add(state, _scale(0.5 * dt, derivative(mid)))
    return _add(state, _scale(dt, derivative(mid)))


def evolve_midpoint(
    initial: State,
    derivative: Callable[[State], State],
    dt: float,
    n_substeps: int,
    n_frames: int,
    n_passes: int = 6,
) -> Iterator[State]:
    """Yields `n_frames` states starting from `initial`, taking `n_substeps` symplectic implicit
    midpoint steps of size `dt` between successive frames."""
    state = initial
    for frame in range(n_frames):
        yield state
        if frame < n_frames - 1:
            for _ in range(n_substeps):
                state = midpoint_step(state, derivative, dt, n_passes=n_passes)


def leapfrog_step(
    first: State,
    second: State,
    rate_first: Callable[[State], State],
    rate_second: Callable[[State], State],
    dt: float,
) -> tuple[State, State]:
    """One symplectic Strang leapfrog step advancing `d_t first = rate_first(second)` and
    `d_t second = rate_second(first)` by `dt`."""
    half = _add(first, _scale(0.5 * dt, rate_first(second)))
    next_second = _add(second, _scale(dt, rate_second(half)))
    next_first = _add(half, _scale(0.5 * dt, rate_first(next_second)))
    return next_first, next_second


def evolve_leapfrog(
    initial_first: State,
    initial_second: State,
    rate_first: Callable[[State], State],
    rate_second: Callable[[State], State],
    dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[State, State]]:
    """Yields `n_frames` `(first, second)` pairs starting from `(initial_first, initial_second)`,
    taking `n_substeps` symplectic leapfrog steps of size `dt` between successive frames."""
    first, second = initial_first, initial_second
    for frame in range(n_frames):
        yield first, second
        if frame < n_frames - 1:
            for _ in range(n_substeps):
                first, second = leapfrog_step(first, second, rate_first, rate_second, dt)


def lie_verlet_step(
    rotor: State,
    momentum: State,
    rate_of: Callable[[State, State], State],
    torque_of: Callable[[State, State, State], State],
    dt: float,
    n_passes: int = 2,
) -> tuple[State, State]:
    """One time-reversible generalized symplectic Störmer–Verlet step on a Lie group (`rotor`
    updated on the manifold via right exponential `rotor * (dt * rate).exp()`) with state-dependent
    inertia map `rate_of(rotor, momentum)` and total torque `torque_of(rotor, rate, momentum)`."""
    half_momentum = momentum
    for _ in range(n_passes):
        half_rate = rate_of(rotor, half_momentum)
        half_momentum = _add(momentum, _scale(0.5 * dt, torque_of(rotor, half_rate, half_momentum)))
    rate_start = rate_of(rotor, half_momentum)
    next_rotor = rotor * (dt * rate_start).exp()
    for _ in range(max(n_passes - 1, 0)):
        rate_end = rate_of(next_rotor, half_momentum)
        next_rotor = rotor * ((0.5 * dt) * (rate_start + rate_end)).exp()
    next_rate = rate_of(next_rotor, half_momentum)
    next_momentum = _add(half_momentum, _scale(0.5 * dt, torque_of(next_rotor, next_rate, half_momentum)))
    return next_rotor, next_momentum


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
