"""Gravitational waves on a compact circle can spread slowly and change their own rest frequency.

The command `python -m examples.relativity.dynamical_gravity.compact_scenarios packets` compares
the widths of gravitational pulses with and without a standing wave around the circle.
The `collision` scene follows two such waves as they meet. The `radial` scene follows
a family of candidate geons at fixed circumference far from the wave.
"""

from __future__ import annotations

import argparse

import jax
import numpy as np

from numga import stack

from . import compact, compact_collision, geon


def packet_spread() -> None:
    """Two weak pulses and one stronger pulse start with the same normalized profile."""
    from . import compact_render as render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation

    core, mv = compact.core, compact.mv
    n_x, n_w = 60, 12
    length, circle = lengths = (20, 4)
    band = 1.1
    n_steps, n_passes, n_iterations = 90, 4, 4
    duration = 6
    times = np.linspace(0, duration, n_steps + 1, dtype=np.float64)
    strengths = np.array([0.001, 0.001, 0.11], dtype=np.float64)
    harmonics = np.array([0, 1, 1], dtype=np.float64)
    lattice = core.torus_lattice((n_x, n_w), lengths, stack((mv.x, mv.w)))
    x = (mv.x & lattice.positions).batch()                                      # [V] Scalar+
    w = (mv.w & lattice.positions).batch()                                      # [V] Scalar+
    envelope = (-0.5 * (x / band).squared()).exp()                              # [V] Scalar+

    # The compact cosine has half the mean square of the constant harmonic.
    weights = strengths * np.sqrt(1 + harmonics)
    standing = (w * (harmonics[:, None] * (2 * np.pi / circle))).cos()            # [3, V] Scalar+
    impulse = envelope * standing * weights[:, None]                             # [3, V] Scalar+
    positions = x.reshape(n_x, n_w)[:, 0]                                       # [n_x] Scalar+

    prepare = jax.jit(jax.vmap(lambda shear: compact.initial_slice(lattice, lengths, shear, n_iterations)))
    read = jax.jit(jax.vmap(lambda state: compact.shear_profile(lattice, state, lengths)))
    measure = jax.jit(jax.vmap(lambda state: compact.constraints(lattice, state)))
    advance = core.compiled_stepper(lattice, duration / n_steps, 1, n_passes, 0, 0, False, False, 0, 0, 0)
    step = jax.jit(jax.vmap(advance, in_axes=(0, None)))
    state = prepare(impulse)
    profiles, residuals = [], []
    try:
        for index in range(n_steps + 1):
            if index:
                state = step(state, core.zero_scalar)
            profile = read(state)
            if not all(bool(value.isfinite().all()) for value in profile):
                raise ArithmeticError("Nonfinite shear or geometry")
            profiles.append(profile)
            residuals.append(measure(state))
    finally:
        if profiles:
            density = stack(row[0] for row in profiles)                         # [..., 3, n_x] Scalar+
            relative = density / density[0].max(axis=-1, keepdims=True)
            name = "kk_packet_spread_fine"
            if len(profiles) != n_steps + 1:
                name += f"_crashed_f{len(profiles)}of{n_steps + 1}"
            save_animation(render.packet_frames(positions, relative), name, SMOOTH_DURATION_MS)

    width, lapse, circumference = (stack(row[i] for row in profiles) for i in range(1, 4))
    predicted = compact.linear_width(lattice, lengths, envelope, times)
    coordinate_width = ((density * positions.squared()).sum(axis=2) / density.sum(axis=2)).square_root()
    # Fractional boundary cells keep the measured interval fixed.
    coverage = ((band - positions.abs()) * (n_x / length) + 0.5).clip(0, 1)
    retained = (density * coverage).sum(axis=2) / density.sum(axis=2)
    scale = impulse.squared().squared().mean(axis=1).square_root()
    normal, spatial = (stack(row[i] for row in residuals).squared().mean(axis=2).square_root() / scale
                       for i in range(2))
    render.packet_spread(times, coordinate_width, width, predicted, retained, band)
    render.packet_geometry(times, lapse, circumference, normal, spatial)

    # checks
    assert coordinate_width[-1, 0] > 2 * coordinate_width[-1, 1]
    assert (coordinate_width[:, :2] - predicted).abs().max() < 0.2 * band
    assert retained[-1, 0] < 0.05 and retained[-1, 1] > 0.25
    assert normal[0].max() < 0.05 and spatial[0].max() < 0.05


def collision() -> None:
    """A pair of standing waves on the circle approach with a small transverse offset."""
    from . import compact_render as render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation

    core, mv = compact_collision.core, compact_collision.mv
    shape = 48, 48, 6
    lengths = 24, 24, 3
    separation, impact, width = 8.4, 1.4, 1.45
    amplitude, speed = 0.13, 0.24
    time_step, stride, n_passes = 0.052, 6, 4
    n_warmup, n_frames = 4, 92
    dissipation, absorption = 0.015, 0.22
    lattice = core.torus_lattice(shape, lengths, stack((mv.x, mv.y, mv.w)))
    initial = compact_collision.collision_slice(lattice, lengths, separation, impact, width, amplitude, speed)

    # Absorb outgoing waves in the extended plane, keeping the circle periodic.
    x = (mv.x & lattice.positions).batch()                                      # [V] Scalar+
    y = (mv.y & lattice.positions).batch()                                      # [V] Scalar+
    radius = (x.squared() + y.squared()).square_root()
    half = min(lengths[:2]) / 2
    ramp = ((radius / half - 0.72) / (0.98 - 0.72)).clip(0, 1)
    damping = absorption * (ramp.squared() * (3 - 2 * ramp)).squared()
    flat = core.flat_state(lattice)
    absorber = damping.field(), flat.coframe_steps, flat.lapse
    states = core.evolve(lattice, initial, time_step, stride, n_frames + n_warmup, n_passes,
                         0, 0, core.zero_scalar, absorber, dissipation, 0, 0)

    read = jax.jit(lambda state: compact_collision.collision_fields(state, shape))
    readings = []
    try:
        for index, state in enumerate(states):
            if index < n_warmup:
                continue
            fields = read(state)
            if not all(bool(field.isfinite().all()) for field in fields) or state.lapse.batch().min() <= 0:
                raise ArithmeticError(f"Invalid coframe at frame {index - n_warmup}")
            readings.append(fields)
            if len(readings) % 12 == 0:
                print(f"Collision frame {len(readings)} of {n_frames}", flush=True)
    finally:
        if readings:
            name = "kk_geon_2d_collision"
            if len(readings) != n_frames:
                name += f"_crashed_f{len(readings)}of{n_frames}"
            frames = render.collision_frames(readings, lengths[:2])
            save_animation(frames, name, SMOOTH_DURATION_MS, colors=128)

    # checks
    _, clock, stretch, _ = readings[0]
    assert clock.min() < 1 and stretch.max() > 1
    assert len(readings) == n_frames


def radial_family() -> None:
    """The central shear varies while the distant circumference stays fixed."""
    from . import compact_render as render

    circumference, outer_radius = 5, 24
    strengths = (0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                 0.54, 0.57, 0.60, 0.63, 0.66, 0.70, 0.72, 0.76, 0.80, 0.84)
    profiles = [geon.radial_profile(shear, circumference, outer_radius) for shear in strengths]
    render.radial_family(profiles, (strengths.index(0.35), strengths.index(0.72)))

    print("central shear, spatial mass, mass from clocks and circumference, central clock and stretch")
    for profile in profiles:
        print(f"{profile.shear[0]:.2f} {profile.spatial_mass:.5f} {profile.clock_mass:.5f} "
              f"{profile.clock[0]:.3f} {profile.stretch[0]:.3f}")

    # checks
    masses = np.array([profile.spatial_mass for profile in profiles])
    assert 0 < np.argmax(masses) < len(masses) - 1
    assert all(0 < profile.frequency < 2 * np.pi / circumference for profile in profiles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scenes = {"packets": packet_spread, "collision": collision, "radial": radial_family}
    parser.add_argument("scene", choices=scenes)
    arguments = parser.parse_args()
    scenes[arguments.scene]()


if __name__ == "__main__":
    main()
