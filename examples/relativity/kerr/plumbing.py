"""Compiled ray-stepping integrators and disk-crossing resolution for Kerr ray tracing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from numga import Algebra, NumpyContext, concatenate, where
from numga.algebras import STA as ga
from numga.extensor import Extensor

mv = NumpyContext(ga).multivector
Scalar = ga.gatype.scalar()                                  # Scalar+
Vector = ga.gatype.vector()                                  # Vector+
Bivector = ga.gatype.bivector()                              # Bivector+
Antivector = ga.gatype.antivector()                          # Antivector-
Spin = Bivector.derive.within(Algebra("x+y+z+")).derive.dual  # Antibivector-
time = -mv.t.dual()                                          # [] Antivector-
space = Antivector - time * (mv.t & Antivector)              # [] Antivector- <- Antivector-

# The crossings of the disk a camera ray keeps: its direct, secondary and tertiary images, and one more.
n_max_crossings = 4


@dataclass(frozen=True)
class Image:
    """Recorded disk crossings by pixel (`disk_pixels`, `disk`, `disk_radii`, `disk_weights`) and escaped sky rays (`sky_pixels`, `sky_directions`, `sky_weights`)."""
    disk_pixels: np.ndarray
    disk: tuple[Extensor, ...]
    disk_radii: Scalar
    disk_weights: Scalar
    sky_pixels: np.ndarray
    sky_directions: Antivector
    sky_weights: Scalar


def oblate_radius(position: Antivector, spin: Spin) -> Scalar:
    """The Kerr–Schild oblate radius (`[...] Scalar+`) from the spatial anticommutator with the turning plane."""
    spatial = space(position)                                                               # [...] Antivector-
    turning = spin.dual_inverse()                                                           # [...] Bivector+
    volume = spatial.anticommutator(turning)                                                # [...] Vector+
    offset = spatial.squared() - spin.squared()                                             # [...] Scalar+
    discriminant = (offset.squared() - 4 * volume.squared()).square_root()                  # [...] Scalar+
    return ((offset + discriminant) / 2).square_root()                                      # [...] Scalar+


def crossing_fraction(start: Antivector, end: Antivector, normal: Vector) -> Scalar:
    """Linear segment fraction (`[...] Scalar+`) at which the chord from `start` to `end` crosses `normal`."""
    return -(normal & start) / (normal & (end - start))                                     # [...] Scalar+


def disk_crossing(start: tuple[Extensor, ...], end: tuple[Extensor, ...], normal: Vector,
                  spin: Spin) -> tuple[tuple[Extensor, ...], Scalar]:
    """Interpolated ray state tuple across `normal` paired with its oblate radius (`[...] Scalar+`) at the crossing."""
    fraction = crossing_fraction(start[0], end[0], normal)                                  # [...] Scalar+
    state = tuple(value + fraction * (stop - value) for value, stop in zip(start, end))     # [...] state
    return state, oblate_radius(state[0], spin)                                             # [...] state, [...] Scalar+


def runge_kutta(rates: Callable[..., tuple[Extensor, ...]], state: tuple[Extensor, ...],
                step: Scalar) -> tuple[Extensor, ...]:
    """State after one fourth-order Runge–Kutta step of size `step`."""
    first = rates(*state)
    second = rates(*(value + rate * step / 2 for value, rate in zip(state, first)))
    third = rates(*(value + rate * step / 2 for value, rate in zip(state, second)))
    fourth = rates(*(value + rate * step for value, rate in zip(state, third)))
    return tuple(value + (a + 2 * b + 2 * c + d) * step / 6
                 for value, a, b, c, d in zip(state, first, second, third, fourth))


def lie_runge_kutta(flow: Callable[[Antivector, Antivector], tuple[Antivector, Bivector]],
                    state: tuple[Extensor, ...], step: Scalar) -> tuple[Extensor, ...]:
    """State after one fourth-order Lie-rotor step of size `step`, turning carried frame elements by Lorentz rotors under `turn.commutator(...)`."""
    position, *carried = state
    first_velocity, first_turn = flow(position, carried[0])
    second_rotor = (0.25 * step * first_turn).exp()
    second_carried = tuple(second_rotor >> value for value in carried)
    second_velocity, second_turn = flow(position + 0.5 * step * first_velocity, second_carried[0])
    third_rotor = (0.25 * step * second_turn).exp()
    third_carried = tuple(third_rotor >> value for value in carried)
    third_velocity, third_turn = flow(position + 0.5 * step * second_velocity, third_carried[0])
    fourth_rotor = (0.5 * step * (third_turn - 0.5 * first_turn)).exp()
    fourth_carried = tuple(fourth_rotor >> value for value in second_carried)
    fourth_velocity, fourth_turn = flow(position + step * third_velocity, fourth_carried[0])
    next_position = position + (first_velocity + 2 * second_velocity + 2 * third_velocity + fourth_velocity) * (step / 6)
    left_turn = (-first_turn + 2 * second_turn + 2 * third_turn + 3 * fourth_turn) * (step / 12)
    right_turn = (3 * first_turn + 2 * second_turn + 2 * third_turn - fourth_turn) * (step / 12)
    rotor = (0.5 * left_turn).exp() * (0.5 * right_turn).exp()
    return (next_position, *(rotor >> value for value in carried))


def trace(position: Antivector, momentum: Vector, spin: Spin, mass: float,
          step_size: float, n_steps: int, stop_fraction: float,
          dynamics: Callable[[Antivector, Vector, Spin, float], tuple[Antivector, Vector]]) -> tuple[Antivector, Vector]:
    """Integrates `n_steps` batched fourth-order steps (`[n_steps + 1, ...] Antivector-`, `[n_steps + 1, ...] Vector+`) while tapering captured rays inside the horizon."""
    import jax
    from numga.backend.jax import JaxContext

    horizon = mass + (mass**2 - spin.squared()).square_root()                               # [...] Scalar+

    def step(state: tuple[Antivector, Vector], _) -> tuple[tuple[Antivector, Vector], tuple[Antivector, Vector]]:
        radius = oblate_radius(state[0], spin)                                              # [...] Scalar+
        clock = ((radius / horizon - stop_fraction) / (1 - stop_fraction)).clip(0, 1)       # [...] Scalar+
        state = runge_kutta(lambda *values: dynamics(*values, spin, mass), state, step_size * clock)
        return state, state

    # Sparse execution spells each product as its nonzero terms, which XLA fuses across the wide batch of rays.
    context = JaxContext(ga, execution="sparse")
    start = (position.retyped(Antivector).materialize(context), momentum.retyped(Vector).materialize(context))
    _, later = jax.jit(lambda initial: jax.lax.scan(step, initial, length=n_steps))(start)  # [n_steps, ...] state
    return tuple(concatenate([first[None], after]).materialize(mv.context) for first, after in zip(start, later))


def resolve(state: tuple[Extensor, ...], spin: Spin, mass: float, step_fraction: float, n_steps: int,
            dynamics: Callable[..., tuple[Extensor, ...]], normal: Vector, inner_radius: Scalar, outer_radius: float,
            opacity: Callable[[Antivector, Vector, Scalar], Scalar], escape_radius: float,
            capture_radius: float) -> tuple[Image, tuple[Extensor, ...]]:
    """Traces camera rays by fourth-order radius-scaled steps in one compiled loop, recording up to `n_max_crossings` disk crossings per ray and escaped sky tangents."""
    import jax
    from numga.backend.jax import JaxContext

    context = JaxContext(ga, execution="sparse")
    n_rays = state[0].shape[0]
    event, *rest = state
    initial_state = tuple(value.materialize(context) for value in (event.retyped(Antivector), *rest))
    remaining = mv.scalar(np.ones((n_rays, 1))).materialize(context)                        # [n_rays] Scalar+
    crossed_states = tuple(value[:, None].broadcast_to((n_rays, n_max_crossings)) for value in initial_state)  # [n_rays, 4] state
    crossed_radii = remaining[:, None] * np.zeros(n_max_crossings)                          # [n_rays, 4] Scalar+
    crossed_weights = remaining[:, None] * np.zeros(n_max_crossings)                        # [n_rays, 4] Scalar+
    crossing_counts = np.zeros(n_rays, dtype=int)                                           # [n_rays]
    sky, sky_weights = initial_state[0], remaining * 0                                      # [n_rays] Antivector-, [n_rays] Scalar+

    def active_mask(current_state: tuple[Extensor, ...], remaining_light: Scalar) -> np.ndarray:
        radius = oblate_radius(current_state[0], spin)                                      # [n_rays] Scalar+
        return (remaining_light > 0) & (radius <= escape_radius) & (radius >= capture_radius)  # [n_rays]

    def step(carry):
        index, current_state, remaining_light, crossed_states, crossed_radii, crossed_weights, crossing_counts, sky, sky_weights = carry
        active = active_mask(current_state, remaining_light)                                # [n_rays]
        size = where(active, step_fraction * oblate_radius(current_state[0], spin), remaining_light * 0)  # [n_rays] Scalar+
        end = runge_kutta(lambda *values: dynamics(*values, spin, mass), current_state, size)
        at_plane, radii = disk_crossing(current_state, end, normal, spin)                   # [n_rays] state, [n_rays] Scalar+
        crossing = active & ((normal & current_state[0]) * (normal & end[0]) <= 0) & (radii >= inner_radius) & (radii <= outer_radius)
        weights = where(crossing, remaining_light * opacity(at_plane[0], at_plane[1], radii), remaining_light * 0)
        remaining_light = remaining_light - weights
        into = crossing[:, None] & (np.arange(n_max_crossings) == crossing_counts[:, None])  # [n_rays, 4]
        crossed_states = tuple(where(into, value[:, None], crossed_value) for value, crossed_value in zip(at_plane, crossed_states))
        crossed_radii = where(into, radii[:, None], crossed_radii)
        crossed_weights = where(into, weights[:, None], crossed_weights)
        crossing_counts = crossing_counts + crossing
        escaping = active & (remaining_light > 0) & (oblate_radius(end[0], spin) > escape_radius)
        past_tangent = dynamics(*end, spin, mass)[0]                                        # [n_rays] Antivector-
        sky = where(escaping, -past_tangent, sky)
        sky_weights = where(escaping, remaining_light, sky_weights)
        return index + 1, end, remaining_light, crossed_states, crossed_radii, crossed_weights, crossing_counts, sky, sky_weights

    def unfinished(carry) -> bool:
        index, current_state, remaining_light = carry[:3]
        return (index < n_steps) & active_mask(current_state, remaining_light).any()

    carry = (0, initial_state, remaining, crossed_states, crossed_radii, crossed_weights, crossing_counts, sky, sky_weights)
    _, *carry = jax.jit(lambda initial_carry: jax.lax.while_loop(unfinished, step, initial_carry))(carry)
    final_state, _, crossed_states, crossed_radii, crossed_weights, _, sky, sky_weights = jax.tree_util.tree_map(
        lambda value: value.materialize(mv.context) if isinstance(value, Extensor) else np.asarray(value), carry,
        is_leaf=lambda value: isinstance(value, Extensor))
    ray_indices, crossing_idx = np.nonzero(crossed_weights > 0)
    escaped_indices = np.flatnonzero(sky_weights > 0)
    image = Image(ray_indices, tuple(value[ray_indices, crossing_idx] for value in crossed_states),
                  crossed_radii[ray_indices, crossing_idx], crossed_weights[ray_indices, crossing_idx],
                  escaped_indices, sky[escaped_indices], sky_weights[escaped_indices])
    return image, final_state


def trace_rotor(position: Antivector, heading: Antivector, spin: Spin, mass: float,
                step_size: float, n_steps: int, stop_fraction: float,
                flow: Callable[[Antivector, Antivector, Spin, float], tuple[Antivector, Bivector]]) -> tuple[Antivector, Antivector]:
    """Integrates `n_steps` batched fourth-order Lie-rotor steps (`[n_steps + 1, ...] Antivector-`, `[n_steps + 1, ...] Antivector-`) on the null cone."""
    import jax
    from numga.backend.jax import JaxContext

    horizon = mass + (mass**2 - spin.squared()).square_root()                               # [...] Scalar+
    flow_step = jax.jit(lambda event, direction: flow(event, direction, spin, mass))

    def step(state: tuple[Antivector, Antivector], _) -> tuple[tuple[Antivector, Antivector], tuple[Antivector, Antivector]]:
        radius = oblate_radius(state[0], spin)                                              # [...] Scalar+
        clock = ((radius / horizon - stop_fraction) / (1 - stop_fraction)).clip(0, 1)       # [...] Scalar+
        state = lie_runge_kutta(flow_step, state, step_size * clock)
        return state, state

    context = JaxContext(ga, execution="sparse")
    start = (position.retyped(Antivector).materialize(context), heading.retyped(Antivector).materialize(context))
    _, later = jax.jit(lambda initial: jax.lax.scan(step, initial, length=n_steps))(start)  # [n_steps, ...] state
    return tuple(concatenate([first[None], after]).materialize(mv.context) for first, after in zip(start, later))


def resolve_rotor(state: tuple[Extensor, ...], spin: Spin, mass: float, step_fraction: float, n_steps: int,
                  flow: Callable[[Antivector, Antivector, Spin, float], tuple[Antivector, Bivector]], normal: Vector,
                  inner_radius: Scalar, outer_radius: float, opacity: Callable[[Antivector, Antivector, Scalar], Scalar],
                  escape_radius: float, capture_radius: float) -> tuple[Image, tuple[Extensor, ...]]:
    """Traces camera rays by fourth-order radius-scaled Lie-rotor steps in one compiled loop, preserving exact nullity and screen orthonormality."""
    import jax
    from numga.backend.jax import JaxContext

    context = JaxContext(ga, execution="sparse")
    n_rays = state[0].shape[0]
    event, heading, *rest = state
    initial_state = tuple(value.materialize(context) for value in (event.retyped(Antivector), heading.retyped(Antivector), *rest))
    remaining = mv.scalar(np.ones((n_rays, 1))).materialize(context)                        # [n_rays] Scalar+
    crossed_states = tuple(value[:, None].broadcast_to((n_rays, n_max_crossings)) for value in initial_state)  # [n_rays, 4] state
    crossed_radii = remaining[:, None] * np.zeros(n_max_crossings)                          # [n_rays, 4] Scalar+
    crossed_weights = remaining[:, None] * np.zeros(n_max_crossings)                        # [n_rays, 4] Scalar+
    crossing_counts = np.zeros(n_rays, dtype=int)                                           # [n_rays]
    sky, sky_weights = initial_state[0], remaining * 0                                      # [n_rays] Antivector-, [n_rays] Scalar+
    flow_step = jax.jit(lambda ray_event, ray_heading: flow(ray_event, ray_heading, spin, mass))
    step_once = jax.jit(lambda current, size: lie_runge_kutta(flow_step, current, size))

    def active_mask(current_state: tuple[Extensor, ...], remaining_light: Scalar) -> np.ndarray:
        radius = oblate_radius(current_state[0], spin)                                      # [n_rays] Scalar+
        return (remaining_light > 0) & (radius <= escape_radius) & (radius >= capture_radius)  # [n_rays]

    def step(carry):
        index, current_state, remaining_light, crossed_states, crossed_radii, crossed_weights, crossing_counts, sky, sky_weights = carry
        active = active_mask(current_state, remaining_light)                                # [n_rays]
        size = where(active, step_fraction * oblate_radius(current_state[0], spin), remaining_light * 0)  # [n_rays] Scalar+
        end = step_once(current_state, size)
        at_plane, radii = disk_crossing(current_state, end, normal, spin)                   # [n_rays] state, [n_rays] Scalar+
        crossing = active & ((normal & current_state[0]) * (normal & end[0]) <= 0) & (radii >= inner_radius) & (radii <= outer_radius)
        weights = where(crossing, remaining_light * opacity(at_plane[0], at_plane[1], radii), remaining_light * 0)
        remaining_light = remaining_light - weights
        into = crossing[:, None] & (np.arange(n_max_crossings) == crossing_counts[:, None])  # [n_rays, 4]
        crossed_states = tuple(where(into, value[:, None], crossed_value) for value, crossed_value in zip(at_plane, crossed_states))
        crossed_radii = where(into, radii[:, None], crossed_radii)
        crossed_weights = where(into, weights[:, None], crossed_weights)
        crossing_counts = crossing_counts + crossing
        escaping = active & (remaining_light > 0) & (oblate_radius(end[0], spin) > escape_radius)
        past_tangent = flow_step(end[0], end[1])[0]                                         # [n_rays] Antivector-
        sky = where(escaping, -past_tangent, sky)
        sky_weights = where(escaping, remaining_light, sky_weights)
        return index + 1, end, remaining_light, crossed_states, crossed_radii, crossed_weights, crossing_counts, sky, sky_weights

    def unfinished(carry) -> bool:
        index, current_state, remaining_light = carry[:3]
        return (index < n_steps) & active_mask(current_state, remaining_light).any()

    carry = (0, initial_state, remaining, crossed_states, crossed_radii, crossed_weights, crossing_counts, sky, sky_weights)
    _, *carry = jax.jit(lambda initial_carry: jax.lax.while_loop(unfinished, step, initial_carry))(carry)
    final_state, _, crossed_states, crossed_radii, crossed_weights, _, sky, sky_weights = jax.tree_util.tree_map(
        lambda value: value.materialize(mv.context) if isinstance(value, Extensor) else np.asarray(value), carry,
        is_leaf=lambda value: isinstance(value, Extensor))
    ray_indices, crossing_idx = np.nonzero(crossed_weights > 0)
    escaped_indices = np.flatnonzero(sky_weights > 0)
    image = Image(ray_indices, tuple(value[ray_indices, crossing_idx] for value in crossed_states),
                  crossed_radii[ray_indices, crossing_idx], crossed_weights[ray_indices, crossing_idx],
                  escaped_indices, sky[escaped_indices], sky_weights[escaped_indices])
    return image, final_state
