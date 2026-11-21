"""A displaced mass released on a damped spring hands its mechanical energy to a thermal reservoir."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from numga import dim, stack
from examples.thermodynamics.generic import core

mv = core.mv
mass = mv.scalar(1.0, unit=core.mass_dim)
stiffness = mv.scalar(4.0, unit=core.force_dim / dim.length)
friction = mv.scalar(0.35, unit=core.force_dim * dim.time / dim.length)
thermal_capacity = mv.scalar(2.0, unit=core.entropy_dim)
reference_temperature = mv.scalar(1.0, unit=dim.temperature)
displacement = mv.scalar(2.0, unit=dim.length)

# The mass starts displaced at rest while the reservoir starts at the reference temperature with zero entropy.
initial_state = (
    mv.q.dual() * displacement
    + mv.p.dual() * mv.scalar(0.0, unit=core.momentum_dim)
    + mv.s.dual() * mv.scalar(0.0, unit=core.entropy_dim)
)                                                                                                   # [] State-
initial_energy = core.total_energy(
    initial_state, mass, stiffness, thermal_capacity, reference_temperature
)                                                                                                   # [] Scalar+, energy_dim


# --- math -----------------------------------------------------------------------------
def energies_of(state: core.State) -> tuple[core.Scalar, core.Scalar, core.Scalar]:
    """Kinetic, elastic and reservoir internal energy at each state."""
    return (
        core.kinetic_energy(state, mass),
        core.potential_energy(state, stiffness),
        core.internal_energy(state, thermal_capacity, reference_temperature),
    )


def surface_entropy_of(state: core.State) -> core.Scalar:
    """Reservoir entropy as a function of position and momentum when total energy equals `initial_energy`."""
    internal = initial_energy - core.kinetic_energy(state, mass) - core.potential_energy(state, stiffness)
    return thermal_capacity * (internal / (thermal_capacity * reference_temperature)).log()


def release(n_frames: int, n_steps_per_frame: int, dt: core.Scalar) -> Iterator[core.State]:
    """Yield the oscillator state at each frame, advancing `n_steps_per_frame` Runge-Kutta steps between frames."""
    state = initial_state
    for _ in range(n_frames):
        yield state
        for _ in range(n_steps_per_frame):
            state = core.advance(state, mass, stiffness, friction, thermal_capacity, reference_temperature, dt)


def main() -> None:
    from examples.thermodynamics.generic import render
    from examples.util.animation import save_animation, save_figure

    n_frames, n_steps_per_frame, dt, frame_duration_ms = 150, 2, mv.scalar(0.04, unit=dim.time), 40
    trajectory = list(release(n_frames, n_steps_per_frame, dt))
    save_figure(render.draw(energies_of, surface_entropy_of, trajectory[0]), "generic_thermodynamics")
    save_animation(
        render.damping(energies_of, surface_entropy_of, n_steps_per_frame * dt, iter(trajectory)),
        "generic_thermodynamics",
        frame_duration_ms,
    )

    # checks
    states = stack(trajectory)                                                                      # [n_frames] State-
    kinetic, elastic, internal = energies_of(states)                                                # [n_frames] Scalar+, energy_dim
    entropies = mv.s & states                                                                       # [n_frames] Scalar+, entropy_dim
    assert ((kinetic + elastic + internal - initial_energy).abs() < mv.scalar(1e-4, unit=core.energy_dim)).all()
    assert (entropies[1:] - entropies[:-1] >= mv.scalar(-1e-8, unit=core.entropy_dim)).all()
    poisson_entropy = core.poisson_map(core.entropy_potential)
    assert ((mv.q & poisson_entropy).abs() < 1e-6).all()
    assert ((mv.p & poisson_entropy).abs() < 1e-6).all()
    assert ((mv.s & poisson_entropy).abs() < 1e-6).all()
    sample_mobility = core.friction_mobility(trajectory[1], mass, friction, thermal_capacity, reference_temperature)
    sample_potential = core.energy_potential(trajectory[1], mass, stiffness, thermal_capacity, reference_temperature)
    dissipation_on_energy = sample_mobility(sample_potential)
    assert ((mv.p & dissipation_on_energy).abs() < mv.scalar(1e-6, unit=core.momentum_dim * dim.temperature / dim.time)).all()
    assert ((mv.s & dissipation_on_energy).abs() < mv.scalar(1e-6, unit=core.energy_dim / dim.time)).all()


if __name__ == "__main__":
    main()
