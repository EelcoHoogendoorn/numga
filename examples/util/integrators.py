"""Generic geometric and symplectic time integrators for extensors, chains, and Lie-group rotors.

Each routine operates on any state supporting linear combinations (`Extensor`, `MultiChain`, or
nested tuples of them) and runs identically on `NumpyContext` and `JaxContext` (using
`jax.lax.fori_loop` inside JAX traces so fixed-point passes stay compact in XLA):
- Symplectic velocity-Verlet (`verlet_step`, `evolve_verlet`) for canonical second-order systems
- Symplectic staggered leapfrog (`leapfrog_step`, `evolve_leapfrog`, `strang_leapfrog_step`,
  `evolve_strang_leapfrog`) for bipartite first-order Dirac and wave systems (with optional
  Strang-split local phase/gauge rotors)
- Symplectic and unitary implicit midpoint (`midpoint_step`, `evolve_midpoint`) for general
  Hamiltonian and skew-adjoint wave equations
- Generalized symplectic Lie-Verlet (`lie_verlet_step`) for right-acting `Spin(n)` / `Motor` systems
- Implicit Lie-midpoint (`left_lie_midpoint_step`, `adjoint_lie_midpoint_step`,
  `evolve_adjoint_lie_midpoint`) for left-acting rotors and adjoint-orbit fields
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


def _is_jax(value: object) -> bool:
    if isinstance(value, tuple):
        return any(_is_jax(item) for item in value)
    if hasattr(value, "chains"):
        return _is_jax(value.chains)
    context = getattr(value, "context", None)
    if context is not None:
        return getattr(context.xp, "__name__", "") == "jax.numpy"
    return type(value).__module__.startswith("jax")


def _run_loop(n_iterations: int, body: Callable, carry: State, state: object) -> State:
    if n_iterations <= 0:
        return carry
    if _is_jax(state):
        import jax

        return jax.lax.fori_loop(0, n_iterations, body, carry)
    for iteration in range(n_iterations):
        carry = body(iteration, carry)
    return carry


def _compile_substeps(step_fn: Callable[[State], State], n_substeps: int, sample: object) -> Callable[[State], State]:
    if _is_jax(sample):
        import jax

        @jax.jit
        def advance(state: State) -> State:
            if n_substeps == 1:
                return step_fn(state)
            return jax.lax.fori_loop(0, n_substeps, lambda _, cur: step_fn(cur), state)

        return advance

    def advance(state: State) -> State:
        for _ in range(n_substeps):
            state = step_fn(state)
        return state

    return advance


def yoshida_step(
    state: State,
    step_fn: Callable[[State, float], State],
    dt: float,
) -> State:
    """Fourth-order symplectic Yoshida composition of any time-reversible second-order step
    `step_fn(state, h)`."""
    w1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    w0 = 1.0 - 2.0 * w1
    state = step_fn(state, w1 * dt)
    state = step_fn(state, w0 * dt)
    return step_fn(state, w1 * dt)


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
    mid = _run_loop(
        n_passes - 1,
        lambda _, cur: _add(state, _scale(0.5 * dt, derivative(cur))),
        mid,
        state,
    )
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
    advance = _compile_substeps(
        lambda cur: midpoint_step(cur, derivative, dt, n_passes=n_passes),
        n_substeps,
        initial,
    )
    state = initial
    for frame in range(n_frames):
        yield state
        if frame < n_frames - 1:
            state = advance(state)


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
    taking `n_substeps` symplectic staggered leapfrog steps of size `dt` between successive frames."""
    def advance_frame(pair: tuple[State, State]) -> tuple[State, State]:
        first, second = pair
        first = _add(first, _scale(0.5 * dt, rate_first(second)))
        second = _add(second, _scale(dt, rate_second(first)))

        def inner(_, cur: tuple[State, State]) -> tuple[State, State]:
            cur_first, cur_second = cur
            nxt_first = _add(cur_first, _scale(dt, rate_first(cur_second)))
            nxt_second = _add(cur_second, _scale(dt, rate_second(nxt_first)))
            return nxt_first, nxt_second

        first, second = _run_loop(n_substeps - 1, inner, (first, second), pair)
        first = _add(first, _scale(0.5 * dt, rate_first(second)))
        return first, second

    if _is_jax((initial_first, initial_second)):
        import jax

        advance_frame = jax.jit(advance_frame)

    pair = (initial_first, initial_second)
    for frame in range(n_frames):
        yield pair
        if frame < n_frames - 1:
            pair = advance_frame(pair)


def strang_leapfrog_step(
    first: State,
    second: State,
    rate_first: Callable[[State], State],
    rate_second: Callable[[State], State],
    half_turn: Callable[[State], State],
    dt: float,
) -> tuple[State, State]:
    """One time-reversible Strang-split symplectic leapfrog step combining off-diagonal rates
    `(rate_first, rate_second)` with a commuting diagonal half-step rotor `half_turn`."""
    mid_first = _add(first, _scale(0.5 * dt, rate_first(second)))
    turned_first = half_turn(mid_first)
    turned_second = half_turn(second)
    next_second = half_turn(_add(turned_second, _scale(dt, rate_second(turned_first))))
    next_first = _add(half_turn(turned_first), _scale(0.5 * dt, rate_first(next_second)))
    return next_first, next_second


def evolve_strang_leapfrog(
    initial_first: State,
    initial_second: State,
    rate_first: Callable[[State], State],
    rate_second: Callable[[State], State],
    half_turn: Callable[[State], State],
    dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[State, State]]:
    """Yields `n_frames` `(first, second)` pairs starting from `(initial_first, initial_second)`,
    taking `n_substeps` Strang-split symplectic leapfrog steps of size `dt` between frames."""
    def advance_frame(pair: tuple[State, State]) -> tuple[State, State]:
        first, second = pair
        first = _add(first, _scale(0.5 * dt, rate_first(second)))
        turned_first, turned_second = half_turn(first), half_turn(second)
        second = half_turn(_add(turned_second, _scale(dt, rate_second(turned_first))))
        first = half_turn(turned_first)

        def inner(_, cur: tuple[State, State]) -> tuple[State, State]:
            cur_first, cur_second = cur
            stepped_first = _add(cur_first, _scale(dt, rate_first(cur_second)))
            tf, ts = half_turn(stepped_first), half_turn(cur_second)
            nxt_second = half_turn(_add(ts, _scale(dt, rate_second(tf))))
            return half_turn(tf), nxt_second

        first, second = _run_loop(n_substeps - 1, inner, (first, second), pair)
        first = _add(first, _scale(0.5 * dt, rate_first(second)))
        return first, second

    if _is_jax((initial_first, initial_second)):
        import jax

        advance_frame = jax.jit(advance_frame)

    pair = (initial_first, initial_second)
    for frame in range(n_frames):
        yield pair
        if frame < n_frames - 1:
            pair = advance_frame(pair)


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
    half_momentum = _add(momentum, _scale(0.5 * dt, torque_of(rotor, rate_of(rotor, momentum), momentum)))
    half_momentum = _run_loop(
        n_passes - 1,
        lambda _, cur: _add(momentum, _scale(0.5 * dt, torque_of(rotor, rate_of(rotor, cur), cur))),
        half_momentum,
        rotor,
    )
    rate_start = rate_of(rotor, half_momentum)
    next_rotor = rotor * (dt * rate_start).exp()
    next_rotor = _run_loop(
        n_passes - 1,
        lambda _, cur: rotor * ((0.5 * dt) * (rate_start + rate_of(cur, half_momentum))).exp(),
        next_rotor,
        rotor,
    )
    next_rate = rate_of(next_rotor, half_momentum)
    next_momentum = _add(half_momentum, _scale(0.5 * dt, torque_of(next_rotor, next_rate, half_momentum)))
    return next_rotor, next_momentum


def left_lie_midpoint_step(
    rotor: State,
    linear: State,
    rates: Callable[[State, State], tuple[State, State]],
    dt: float,
    n_passes: int = 5,
) -> tuple[State, State]:
    """One time-reversible implicit Lie-midpoint step advancing a left-trivialized rotor
    `d_t rotor = rate * rotor` and conjugate linear state `d_t linear = linear_rate` by `dt` via
    `n_passes` fixed-point evaluations, staying strictly on the Lie group via `.exp()`."""
    rate, linear_rate = rates(rotor, linear)

    def refine(_, current: tuple[State, State]) -> tuple[State, State]:
        cur_rate, cur_linear_rate = current
        mid_rotor = ((0.5 * dt) * cur_rate).exp() * rotor
        mid_linear = _add(linear, _scale(0.5 * dt, cur_linear_rate))
        return rates(mid_rotor, mid_linear)

    rate, linear_rate = _run_loop(n_passes - 1, refine, (rate, linear_rate), rotor)
    next_rotor = (dt * rate).exp() * rotor
    next_linear = _add(linear, _scale(dt, linear_rate))
    return next_rotor, next_linear


def adjoint_lie_midpoint_step(
    element: State,
    linear: State,
    rates: Callable[[State, State], tuple[State, State]],
    dt: float,
    n_passes: int = 5,
) -> tuple[State, State]:
    """One time-reversible implicit Lie-midpoint step advancing an adjoint-orbit field
    `d_t element = rate.commutator(element)` via `((0.5 * dt) * rate).exp() >> element` and
    conjugate linear state `d_t linear = linear_rate` by `dt` via `n_passes` fixed-point
    evaluations, staying strictly on the adjoint orbit without renormalization."""
    rate, linear_rate = rates(element, linear)

    def refine(_, current: tuple[State, State]) -> tuple[State, State]:
        cur_rate, cur_linear_rate = current
        mid_element = ((0.25 * dt) * cur_rate).exp() >> element
        mid_linear = _add(linear, _scale(0.5 * dt, cur_linear_rate))
        return rates(mid_element, mid_linear)

    rate, linear_rate = _run_loop(n_passes - 1, refine, (rate, linear_rate), element)
    next_element = ((0.5 * dt) * rate).exp() >> element
    next_linear = _add(linear, _scale(dt, linear_rate))
    return next_element, next_linear


def evolve_adjoint_lie_midpoint(
    initial_element: State,
    initial_linear: State,
    rates: Callable[[State, State], tuple[State, State]],
    dt: float,
    n_substeps: int,
    n_frames: int,
    n_passes: int = 5,
) -> Iterator[tuple[State, State]]:
    """Yields `n_frames` `(element, linear)` pairs starting from `(initial_element, initial_linear)`,
    taking `n_substeps` implicit adjoint Lie-midpoint steps of size `dt` between successive frames."""
    advance = _compile_substeps(
        lambda pair: adjoint_lie_midpoint_step(pair[0], pair[1], rates, dt, n_passes=n_passes),
        n_substeps,
        (initial_element, initial_linear),
    )
    pair = (initial_element, initial_linear)
    for frame in range(n_frames):
        yield pair
        if frame < n_frames - 1:
            pair = advance(pair)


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
    advance = _compile_substeps(
        lambda pair: verlet_step(pair[0], pair[1], force, dt),
        n_substeps,
        (initial_position, initial_momentum),
    )
    pair = (initial_position, initial_momentum)
    for frame in range(n_frames):
        yield pair
        if frame < n_frames - 1:
            pair = advance(pair)
