"""Opposite-spin launches of an asymmetric hollow spinning top."""
from __future__ import annotations

from itertools import tee

import numpy as np

from numga import dim, stack
from examples.mechanics.hollow_top import core

# Outer shell at the origin, offset tilted cavity breaking through its top, stem, and spherical tip.
metre = core.mv.scalar(1.0, unit=dim.length)                                 # [] Scalar+
shell_semiaxes = metre * np.array([1.05, 0.95, 1.01])                        # [axes] Scalar+
cavity_centre = core.mv.point([-0.05, -0.04, 0.47], unit=dim.length)         # [] Point-
cavity_semiaxes = metre * np.array([0.72, 0.65, 0.59])                       # [axes] Scalar+
cavity_angle = 0.16
cavity_tilt = 0.07
stem_centre = core.mv.point([0, 0, 0.21], unit=dim.length)                   # [] Point-
stem_semiaxes = metre * np.array([0.18, 0.18, 1.02])                         # [axes] Scalar+
tip_centre = core.mv.point([0, 0, 1.23], unit=dim.length)                    # [] Point-
tip_radius = 0.20 * metre                                                    # [] Scalar+
density = core.mv.scalar(1.0, unit=dim.mass / dim.length**3)                 # [] Scalar+
sample_spacing = 0.025
sample_lower = np.array([-1.125, -1.125, -1.125])
sample_upper = np.array([1.125, 1.125, 1.525])

cavity_yaw = (core.mv.xy * (-cavity_angle / 2)).exp()                        # [] Motor+
cavity_pitch = (core.mv.yz * (-cavity_tilt / 2)).exp()                       # [] Motor+
cavity_turn = cavity_pitch * cavity_yaw                                      # [] Motor+
cavity_axes = cavity_turn >> core.axes                                       # [axes] Plane+
shell = core.ellipsoid(core.origin, core.axes, shell_semiaxes)               # [] Plane+ <- Point-
cavity = core.ellipsoid(cavity_centre, cavity_axes, cavity_semiaxes)         # [] Plane+ <- Point-
stem = core.ellipsoid(stem_centre, core.axes, stem_semiaxes)                 # [] Plane+ <- Point-
tip = core.ellipsoid(tip_centre, core.axes, tip_radius * np.ones(3))         # [] Plane+ <- Point-
parts = stack((shell, cavity, stem, tip))                                    # [parts] Plane+ <- Point-
contacts = stack((shell, tip))                                               # [contacts] Plane+ <- Point-

spin_speed = core.mv.scalar(13.0, unit=1 / dim.time)                         # [] Scalar+
spins = spin_speed * np.array([-1, 1])                                       # [launches] Scalar+
lean = 0.1
gravity = core.mv.scalar(1.0, unit=dim.length / dim.time**2)                 # [] Scalar+
dynamic_friction = 0.35
static_friction = 1.2 * dynamic_friction
# Substep, 0.16 s per recorded state over an 80 s run, and the 12 s flip window starting at 53 s.
step = core.mv.scalar(0.004, unit=dim.time)                                  # [] Scalar+
n_steps_per_frame = 40
frame_interval = step * n_steps_per_frame                                    # [] Scalar+
n_states = 501
first_frame = 331
n_frames = 75
frame_duration_ms = 40


# --- plumbing -------------------------------------------------------------------------
def quadrature_grid(spacing: float) -> core.Point:
    """Midpoints of equal-volume boxes `spacing` apart cover the solid's bounding box (`[...] Point-`)."""
    coordinates = [np.arange(low, high, spacing) + spacing / 2
                   for low, high in zip(sample_lower, sample_upper)]
    return core.mv.point(np.stack(np.meshgrid(*coordinates, indexing="ij"), axis=-1).reshape(-1, 3), unit=dim.length)


def main() -> None:
    from examples.mechanics.hollow_top import render
    from examples.util.animation import save_animation, save_figure

    sample_mass = density * core.mv.scalar(sample_spacing**3, unit=dim.length**3)
    mass, inertia = core.mass_distribution(parts, quadrature_grid(sample_spacing), sample_mass)  # [] Point-, Forque- <- Rate+
    save_figure(render.setup_figure(parts, mass), "hollow_top_construction")
    motor, rate = core.release_states(contacts, mass, spins, lean)           # [2] Motor+, Rate+
    shown_stream, recorded_stream = tee(core.motion(
        contacts, mass, inertia, motor, rate, gravity,
        static_friction, dynamic_friction, step, n_states, n_steps_per_frame,
    ))
    save_animation(render.frames(parts, mass, first_frame, n_frames, shown_stream),
                   "hollow_top_opposite_spins", frame_duration_ms)
    placements = stack([placement for placement, _ in recorded_stream])      # [n_states, 2] Motor+
    stem_directions = placements >> core.up                                  # [n_states, 2] Point-
    vertical = core.mv.z & stem_directions                                   # [n_states, 2] Scalar+
    times = np.arange(n_states) * frame_interval                             # [n_states] Scalar+
    save_figure(render.inclination_figure(times, vertical), "hollow_top_inclination")

    # checks
    inertia_tol = core.mv.scalar(1e-12, unit=dim.mass * dim.length**2)
    assert (core.mv.w & mass) > core.mv.scalar(0.0, unit=dim.mass)
    assert ((core.mv.xy & inertia(core.mv.yz)) - (core.mv.yz & inertia(core.mv.xy))).abs() < inertia_tol
    assert ((placements[-1].norm() - 1).abs() < 1e-12).all()
    assert vertical[-1, 0] < -0.8
    assert vertical[-1, 1] > 0.8


if __name__ == "__main__":
    main()
