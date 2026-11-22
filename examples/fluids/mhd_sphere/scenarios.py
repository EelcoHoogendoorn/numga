"""Differential solar-like rotation on a unit sphere winds a pole-to-pole magnetic field into azimuthal bands until thin current sheets reconnect into magnetic islands."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import islice, tee

import numpy as np

from numga import dim, stack
from examples.fluids.mhd_sphere import core
from examples.util import shapes

mv = core.mv
unit_length = mv.scalar(1.0, unit=dim.length)
unit_time = mv.scalar(1.0, unit=dim.time)
n_levels = 5
sphere_radius = 1.0 * unit_length
rotation = mv.scalar(1.0, unit=core.diffusivity_dim)                                 # [] Scalar+, length^2/time
field_strength = mv.scalar(0.25, unit=dim.length / dim.time)                         # [] Scalar+, length/time
viscosity = mv.scalar(1e-3, unit=core.diffusivity_dim)                               # [] Scalar+, length^2/time
resistivity = mv.scalar(1e-3, unit=core.diffusivity_dim)                             # [] Scalar+, length^2/time
dt = 0.02 * unit_time
n_steps = 450
stride = 4
frame_duration_ms = 40
n_animation_colours = 32


# --- plumbing -------------------------------------------------------------------------
def sphere(n_levels: int) -> tuple[core.Topology, core.Point]:
    """Subdividing an icosahedron `n_levels` times produces a triangulated sphere with spatial direction vertices (`Point-[V], length`)."""
    topology, coordinates = shapes.sphere(n_levels)
    return topology, (mv(core.Plane, coordinates).dual() * sphere_radius).field()


# --- math -----------------------------------------------------------------------------
def initial_state(surface: core.Surface, vertices: core.Point) -> core.State:
    """A degree-three zonal stream function and an equatorial dipole flux function initialize the vorticity and flux state (`State`)."""
    heights = (mv.z & vertices) / sphere_radius                                      # Scalar+[V]
    stream = rotation * (5 * heights * heights * heights - 3 * heights) / 2          # Scalar+[V], length^2/time
    flux = field_strength * (mv.x & vertices)                                        # Scalar+[V], length^2/time
    return core.State(core.laplacian(surface, stream), flux)


def energies(surface: core.Surface, states: Iterable[core.State]) -> core.Scalar:
    """Pairing stream and flux functions with Dirichlet stiffness integrates kinetic and magnetic energies (`[2, n_frames] Scalar+, length^4/time^2`) for `states`."""
    state_list = list(states)
    vorticity = stack([state.vorticity for state in state_list])                     # [n_frames] Scalar+[V], 1/time
    flux = stack([state.flux for state in state_list])                               # [n_frames] Scalar+[V], length^2/time
    stream = core.stream_function(surface, vorticity)                                # [n_frames] Scalar+[V], length^2/time
    kinetic = (stream & surface.stiffness(stream)).sites.sum() / 2                   # [n_frames] Scalar+, length^4/time^2
    magnetic = (flux & surface.stiffness(flux)).sites.sum() / 2                      # [n_frames] Scalar+, length^4/time^2
    return stack((kinetic, magnetic))                                                # [2, n_frames] Scalar+, length^4/time^2


def frame_channels(surface: core.Surface,
                   states: Iterable[core.State]) -> Iterator[tuple[core.Scalar, core.Scalar, core.Scalar]]:
    """Each vorticity-flux state yields vertex current density (`Scalar+[V], 1/time`), vertex flux (`Scalar+[V], length^2/time`), and triangle field strength (`Scalar+[F], length/time`)."""
    for state in states:
        flux = state.flux                                                            # Scalar+[V], length^2/time
        yield core.laplacian(surface, flux), flux, surface.gradient(flux).norm()


def main() -> None:
    from examples.util.animation import save_animation, save_figure
    from examples.fluids.mhd_sphere import render

    topology, vertices = sphere(n_levels)
    surface = core.surface(topology, vertices)
    initial = initial_state(surface, vertices)
    n_frames = n_steps // stride + 1
    animated_states, recorded_states = tee(
        islice(core.evolution(surface, initial, viscosity, resistivity, dt, n_steps), 0, None, stride)
    )
    save_animation(render.animation(topology, vertices, frame_channels(surface, animated_states)), "mhd_sphere",
                   frame_duration_ms, colors=n_animation_colours)
    states = tuple(recorded_states)
    kinetic, magnetic = energies(surface, states)                                    # [n_frames] Scalar+, [n_frames] Scalar+
    times = (stride * dt) * np.arange(n_frames)                                      # [n_frames] Scalar+, time
    save_figure(render.energy_figure(times, kinetic, magnetic), "mhd_sphere_energies")

    # checks
    # Ideal rates conserve total energy, cross helicity, and mean-square flux via bracket antisymmetry.
    vorticity, flux = states[n_frames // 4]                                          # Scalar+[V], Scalar+[V]
    zero_diffusivity = mv.scalar(0.0, unit=core.diffusivity_dim)
    vorticity_rate, flux_rate = core.rate(surface, core.State(vorticity, flux), zero_diffusivity, zero_diffusivity)
    stream = core.stream_function(surface, vorticity)                                # Scalar+[V], length^2/time
    current = core.laplacian(surface, flux)                                          # Scalar+[V], 1/time
    energy_rate = ((stream & surface.mass(vorticity_rate)) + (current & surface.mass(flux_rate))).sites.sum()          # [] Scalar+, length^4/time^3
    cross_helicity_rate = ((flux & surface.mass(vorticity_rate)) + (vorticity & surface.mass(flux_rate))).sites.sum()  # [] Scalar+, length^4/time^3
    flux_square_rate = (flux & surface.mass(flux_rate)).sites.sum()                                                    # [] Scalar+, length^6/time^3
    exchange_scale = (current & surface.mass(core.bracket(surface, stream, flux))).sites.sum().abs()                   # [] Scalar+, length^4/time^3
    assert (energy_rate.abs() < 1e-11 * exchange_scale).all()
    assert (cross_helicity_rate.abs() < 1e-11 * exchange_scale).all()
    assert (flux_square_rate.abs() < 1e-11 * exchange_scale * sphere_radius.squared()).all()
    total_energy = kinetic + magnetic                                                # [n_frames] Scalar+, length^4/time^2
    assert (total_energy[1:] < total_energy[:-1]).all()


if __name__ == "__main__":
    main()
