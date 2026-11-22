"""Four scenarios evolve fluxons in a planar Josephson junction across a pendulum chain, boosted strips, a collapsing ring, and an open boundary."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.electromagnetism.josephson import core
from numga import dim
from numga.topology import Topology

mv = core.mv
length_unit = core.penetration_depth                                          # [] Scalar+, length
time_unit = 1 / core.plasma_frequency                                         # [] Scalar+, time

# Fluxon-antifluxon collision parameters and pendulum sampling stride along the narrow strip.
collision_offset, collision_rapidity = 8.0 * length_unit, 0.6
n_collision_steps, collision_stride, pendulum_step = 1500, 15, 6
pendulum_reach = 12.0 * length_unit
# Narrow strip dimensions in penetration depths, vertex counts, boost rapidities, and time-stepping parameters.
strip_length, strip_height = 40.0 * length_unit, 0.1 * length_unit
n_strip_columns, n_strip_rows = 801, 3
rapidities = np.array([0.0, 0.4, 0.8, 1.2, 1.6])
n_rapidities = len(rapidities)
strip_origin, strip_dt, n_strip_steps = -12.0 * length_unit, 0.02 * time_unit, 800
# Square junction geometry and stepping parameters for the collapsing fluxon ring.
square_side, n_square_side, ring_radius = 24.0 * length_unit, 97, 8.0 * length_unit
ring_dt, n_ring_steps, ring_stride = 0.1 * time_unit, 240, 2
# Rectangular junction geometry, tilt angle, and stepping parameters for edge reflection.
junction_width, junction_height = 32.0 * length_unit, 16.0 * length_unit
n_wide_columns, n_wide_rows = 129, 65
line_tilt, line_offset, line_rapidity = 0.35, 4.0 * length_unit, 0.9
line_dt, n_line_steps, line_stride = 0.1 * time_unit, 360, 2
frame_duration_ms = 40


def junction_grid(n_columns: int, n_rows: int, width: core.Scalar, height: core.Scalar) -> tuple[Topology, core.Point]:
    """Uniformly spaced planar vertices (`Point-[V]`) pair with a triangulated grid of `n_columns` by `n_rows` vertices centred at the origin."""
    x_grid, y_grid = np.meshgrid(np.linspace(-0.5, 0.5, n_columns), np.linspace(-0.5, 0.5, n_rows))
    vertices = (core.x_step * (width * x_grid.ravel()) + core.y_step * (height * y_grid.ravel())).field()
    return Topology.grid(n_rows, n_columns), vertices


def pendulum_collision(n_columns: int) -> tuple[core.Point, Iterator[core.Phase]]:
    """Opposite phase-plane rotors launch an approaching fluxon and antifluxon along a narrow strip with sampled pivots (`[n_pendula] Point-`)."""
    topology, vertices = junction_grid(n_columns, n_strip_rows, strip_length, strip_height)
    areas, gradients = core.simplex_gradients(topology, vertices)
    tension = core.tension_operator(topology, areas, gradients)
    first_events = vertices + core.time_step * (core.swihart_speed * (0.0 * time_unit))     # Point-[V], length
    next_events = vertices + core.time_step * (core.swihart_speed * strip_dt)               # Point-[V], length
    first_turns = (core.fluxon_turn(first_events + core.x_step * collision_offset, collision_rapidity, 1.0) *
                   core.fluxon_turn(first_events - core.x_step * collision_offset, -collision_rapidity, -1.0))
    next_turns = (core.fluxon_turn(next_events + core.x_step * collision_offset, collision_rapidity, 1.0) *
                  core.fluxon_turn(next_events - core.x_step * collision_offset, -collision_rapidity, -1.0))
    phases = first_turns >> mv.a                                              # Phase+[V]
    rates = (phases ^ (next_turns >> mv.a)) / strip_dt                        # Rate+[V], 1/time
    batch_vertices = vertices.batch()
    middle_mask = ((mv.y & batch_vertices).abs() < 1e-9 * length_unit) & ((mv.x & batch_vertices).abs() <= pendulum_reach)
    pendulum_indices = np.flatnonzero(middle_mask)[::pendulum_step]
    n_pendula = len(pendulum_indices)
    pivots = batch_vertices[pendulum_indices]                                 # [n_pendula] Point-, length
    frames = core.phase_frames(tension, phases, rates, strip_dt, n_collision_steps, collision_stride)
    return pivots, (frame_phases.batch()[pendulum_indices] for frame_phases in frames)


def lorentz_contraction(n_columns: int, n_steps: int) -> tuple[np.ndarray, core.Scalar, core.Scalar]:
    """Straight fluxons evolved across `rapidities` on a narrow strip give speeds (`[n_rapidities]`) with initial and final squared field strengths (`[n_rapidities] Scalar+[F]`)."""
    topology, vertices = junction_grid(n_columns, n_strip_rows, strip_length, strip_height)
    areas, gradients = core.simplex_gradients(topology, vertices)
    tension = core.tension_operator(topology, areas, gradients)
    shifted_vertices = vertices - core.x_step * strip_origin                  # Point-[V], length
    first_turns = core.fluxon_turn(shifted_vertices + core.time_step * (core.swihart_speed * (0.0 * time_unit)), rapidities, 1.0)
    next_turns = core.fluxon_turn(shifted_vertices + core.time_step * (core.swihart_speed * strip_dt), rapidities, 1.0)
    phases = first_turns >> mv.a                                              # [n_rapidities] Phase+[V]
    rates = (phases ^ (next_turns >> mv.a)) / strip_dt                        # [n_rapidities] Rate+[V], 1/time
    snapshots = list(core.phase_frames(tension, phases, rates, strip_dt, n_steps, n_steps))
    initial_strengths = core.field_strengths(topology, gradients, snapshots[0])  # [n_rapidities] Scalar+[F], 1/length^2
    final_strengths = core.field_strengths(topology, gradients, snapshots[-1])   # [n_rapidities] Scalar+[F], 1/length^2
    return np.tanh(rapidities), initial_strengths, final_strengths


def collapsing_ring(n_side: int) -> tuple[Topology, core.Point, Iterator[core.Rate]]:
    """Line tension shrinks a circular fluxon loop initialized at rest on a square junction and streams its tunnelling current (`Rate+[V]`)."""
    topology, vertices = junction_grid(n_side, n_side, square_side, square_side)
    areas, gradients = core.simplex_gradients(topology, vertices)
    tension = core.tension_operator(topology, areas, gradients)
    distances = vertices.antinorm()                                           # Scalar+[V], length
    angles = 4 * ((distances - ring_radius) / core.penetration_depth).exp().arctan()  # Scalar+[V]
    ring_turns = (mv.ab * (-angles / 2)).exp()                                # Turn+[V]
    phases = ring_turns >> mv.a                                               # Phase+[V]
    zero_rates = mv.scalar(0.0, unit=1 / dim.time) * (mv.a ^ phases)          # Rate+[V], 1/time
    frames = core.phase_frames(tension, phases, zero_rates, ring_dt, n_ring_steps, ring_stride)
    return topology, vertices, (mv.a ^ frame_phases for frame_phases in frames)


def edge_reflection(n_columns: int, n_rows: int) -> tuple[Topology, core.Point, Iterator[core.Rate]]:
    """Spatial rotation and a boost launch an oblique fluxon line toward an open junction boundary and stream its tunnelling current (`Rate+[V]`)."""
    topology, vertices = junction_grid(n_columns, n_rows, junction_width, junction_height)
    areas, gradients = core.simplex_gradients(topology, vertices)
    tension = core.tension_operator(topology, areas, gradients)
    tilt_rotor = (mv.xy * (line_tilt / 2)).exp()                              # [] Rotor+
    shifted_vertices = vertices - core.x_step * line_offset                   # Point-[V], length
    first_events = tilt_rotor >> (shifted_vertices + core.time_step * (core.swihart_speed * (0.0 * time_unit)))
    next_events = tilt_rotor >> (shifted_vertices + core.time_step * (core.swihart_speed * line_dt))
    first_turns = core.fluxon_turn(first_events, line_rapidity, 1.0)          # Turn+[V]
    next_turns = core.fluxon_turn(next_events, line_rapidity, 1.0)            # Turn+[V]
    phases = first_turns >> mv.a                                              # Phase+[V]
    rates = (phases ^ (next_turns >> mv.a)) / line_dt                         # Rate+[V], 1/time
    frames = core.phase_frames(tension, phases, rates, line_dt, n_line_steps, line_stride)
    return topology, vertices, (mv.a ^ frame_phases for frame_phases in frames)


def main() -> None:
    from examples.electromagnetism.josephson import render
    from examples.util.animation import save_animation, save_figure

    pivots, pendulum_stream = pendulum_collision(n_strip_columns)
    pendulum_states = list(pendulum_stream)
    save_animation(render.pendulum_frames(pivots, pendulum_states), "josephson_pendula", frame_duration_ms)

    speeds, initial_strengths, final_strengths = lorentz_contraction(n_strip_columns, n_strip_steps)
    save_figure(render.contraction_figure(speeds, initial_strengths, final_strengths), "josephson_contraction")

    ring_topology, ring_vertices, ring_stream = collapsing_ring(n_square_side)
    ring_currents = list(ring_stream)
    save_animation(render.current_frames(ring_topology, ring_vertices, ring_currents),
                   "josephson_ring", frame_duration_ms)

    wide_topology, wide_vertices, line_stream = edge_reflection(n_wide_columns, n_wide_rows)
    line_currents = list(line_stream)
    save_animation(render.current_frames(wide_topology, wide_vertices, line_currents),
                   "josephson_reflection", frame_duration_ms)

    # checks
    assert ((pendulum_states[-1].norm() - 1).abs() < 1e-12).all()
    assert (mv.a | pendulum_states[-1]).min() < -0.9
    lorentz_factors = 1 / np.cosh(rapidities)
    for strengths in (initial_strengths, final_strengths):
        peaks = strengths.batch().max(axis=-1).square_root()
        assert ((peaks[0] / peaks - lorentz_factors).abs() < 0.03 * lorentz_factors).all()
    ring_distances = ring_vertices.antinorm().batch()
    ring_radii = [ring_distances[ring_currents[index].batch().norm() > 0.5].max() for index in (0, 30)]
    assert ring_radii[1] < ring_radii[0] - 2 * length_unit
    middle_mask = (mv.y & wide_vertices.batch()).abs() < 1e-9 * length_unit
    middle_x = mv.x & wide_vertices.batch()[middle_mask]
    current_dual = mv.ab.dual()
    start_current = line_currents[0].batch()[middle_mask] & current_dual
    end_current = line_currents[-1].batch()[middle_mask] & current_dual
    start_span = middle_x[start_current.argmax()] - middle_x[start_current.argmin()]
    end_span = middle_x[end_current.argmax()] - middle_x[end_current.argmin()]
    assert start_span * end_span < 0 * length_unit.squared()


if __name__ == "__main__":
    main()
