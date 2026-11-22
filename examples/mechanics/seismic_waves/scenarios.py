"""Planetary cross-section parameters, shallow oblique impact setup, and cork normal-mode sweep."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import chain, repeat

import numpy as np

from numga import dim, stack, where
from examples.mechanics.seismic_waves import core
from examples.util.shapes import concentric_disk
from numga.topology import Topology

mv = core.mv

core_radius = mv.scalar(0.55, unit=dim.length)
surface_radius = mv.scalar(1.0, unit=dim.length)
radial_boundaries = np.array([0.55, 1.0])
n_radial_divisions = 64

# Region zero is the inviscid-shear liquid core; region one is the viscoelastic solid shell.
layer_densities = mv.scalar(np.array([5.0, 1.0])[:, None], unit=core.density_dim)
layer_lambdas = mv.scalar(np.array([5.0, 1.0])[:, None], unit=core.modulus_dim)
layer_mus = mv.scalar(np.array([0.0, 1.0])[:, None], unit=core.modulus_dim)
layer_viscosities = mv.scalar(np.array([0.001, 0.0])[:, None], unit=core.viscosity_dim)

impact_angle = np.radians(45)
impact_rotor = (mv.xy * (-impact_angle / 2)).exp()                            # [] Rotor+
impact_normal = impact_rotor >> mv.y.dual()                                   # [] Point-
source_depth = mv.scalar(0.05, unit=dim.length)
source_centre = impact_normal * (surface_radius - source_depth)               # [] Point-
source_width = mv.scalar(0.07, unit=dim.length)
source_support = 3.0
source_speed = mv.scalar(0.05, unit=dim.length / dim.time)
damping_time = mv.scalar(3e-4, unit=dim.time)

moon_radius = mv.scalar(0.07, unit=dim.length)
moon_speed = mv.scalar(2.0, unit=dim.length / dim.time)
approach_angle = np.radians(40)
restitution = 0.5
sliding = 0.6
n_approach_frames = 12
dt = mv.scalar(0.00448, unit=dim.time)
n_frames = 100
n_substeps = 8
frame_duration_ms = 40

# Cork has zero first Lamé parameter, giving a low compressional-to-shear speed ratio on a uniform ball.
ball_lambda = mv.scalar(0.0, unit=core.modulus_dim)
ball_mu = mv.scalar(1.0, unit=core.modulus_dim)
ball_density = mv.scalar(1.0, unit=core.density_dim)
n_rigid_motions = 3
n_modes = 40
pair_tolerance = 1e-3
n_travelling_waves = 12
n_cycle_frames = 24
mode_peak = mv.scalar(0.0006, unit=dim.length)
displacement_scale = 80.0
dilation_scale = mv.scalar(0.1, unit=1 / dim.time)
vorticity_scale = mv.scalar(0.3, unit=1 / dim.time)


def planet_geometry(n_divisions: int) -> tuple[Topology, core.Point, np.ndarray]:
    """Triangulated concentric disk partitioned into liquid core and solid shell face regions."""
    topology, coordinates = concentric_disk(radial_boundaries, n_divisions)
    vertices = mv.vector(coordinates, unit=dim.length).dual().field()         # Point-[V]
    centres = topology.incidence[2, 0].mean(axis=0) * vertices                # Point-[F]
    regions = (centres.antinorm() > core_radius).astype(int)                  # [F]
    return topology, vertices, regions


def impact_setup(vertices: core.Point) -> tuple[core.Point, core.Point]:
    """Oblique moon rebound trajectory and compactly tapered initial nodal velocity."""
    approach_rotor = (mv.xy * (approach_angle / 2)).exp()                     # [] Rotor+
    incoming = moon_speed * (approach_rotor >> -impact_normal)                # [] Point-
    normal_part = impact_normal * (incoming | impact_normal)                  # [] Point-
    outgoing = sliding * (incoming - normal_part) - restitution * normal_part  # [] Point-
    blow = (incoming - outgoing).normalized()                                 # [] Point-
    contact = impact_normal * (surface_radius + moon_radius)                  # [] Point-
    times = n_substeps * dt * np.arange(-n_approach_frames, n_frames + 1)     # [n_approach_frames + n_frames + 1] Scalar+
    moon = contact + where(times < 0, incoming * times, outgoing * times)     # [n_approach_frames + n_frames + 1] Point-

    offsets = vertices - source_centre                                        # Point-[V]
    source_radius_squared = offsets.scalar_norm_squared() / source_width**2   # Scalar+[V]
    taper = (1 - source_radius_squared / source_support**2).squared()         # Scalar+[V]
    gaussian = (-source_radius_squared / 2).exp()                             # Scalar+[V]
    envelope = where(source_radius_squared < source_support**2, gaussian * taper, 0 * gaussian)  # Scalar+[V]
    velocity = source_speed * envelope * blow                                 # Point-[V]
    return moon, velocity


def main() -> None:
    import matplotlib.pyplot as plt
    from examples.mechanics.seismic_waves import render
    from examples.util.animation import save_animation, save_figure

    topology, vertices, regions = planet_geometry(n_radial_divisions)
    density = layer_densities[regions].field()                                # Scalar+[F]
    lame_lambda = layer_lambdas[regions].field()                              # Scalar+[F]
    lame_mu = layer_mus[regions].field()                                      # Scalar+[F]
    viscosity_field = layer_viscosities[regions].field()                      # Scalar+[F]

    areas = core.triangle_areas(topology, vertices)                           # Scalar+[F]
    gradients = core.simplex_gradients(topology, vertices)                    # [3] Plane+[F]
    stiffness = core.assembled_stiffness(topology, gradients, areas, core.constitutive_form(lame_lambda, lame_mu))
    damping = core.assembled_stiffness(topology, gradients, areas, core.viscous_form(viscosity_field))
    masses = core.vertex_masses(topology, areas, density)                     # Scalar+[V]
    inverse_inertia = (1 / masses) * core.Force.dual()                        # (Point- <- Force+)[V]
    acceleration_map = -inverse_inertia(stiffness)                            # (Point- <- Point-)[V <- V]
    drag_map = -inverse_inertia(damping)                                      # (Point- <- Point-)[V <- V]
    divergence = core.divergence_operator(topology, gradients)                # (Scalar+ <- Point-)[F <- V]
    rotation = core.rotation_operator(topology, gradients)                    # (Bivector+ <- Point-)[F <- V]

    figure = render.materials_figure(topology, vertices, regions)
    save_figure(figure, "seismic_waves_materials")
    plt.close(figure)

    moon, velocity = impact_setup(vertices)
    displacement = 0 * vertices                                               # Point-[V]
    rest_velocity = 0 * velocity                                              # Point-[V]
    recorded_states = []

    def streamed_states() -> Iterator[tuple[core.Point, core.Point]]:
        for state in core.wave_evolution(acceleration_map, drag_map, displacement, velocity,
                                         damping_time, dt, n_frames, n_substeps):
            recorded_states.append(state)
            yield state

    full_states = chain(repeat((displacement, rest_velocity), n_approach_frames), streamed_states())
    wave_frames = core.wave_readings(divergence, rotation, full_states)
    save_animation(render.waves_animation(topology, vertices, regions, moon, moon_radius,
                                          displacement_scale, dilation_scale, vorticity_scale, wave_frames),
                   "seismic_waves_waves", frame_duration_ms)

    ball_regions = np.ones_like(regions)                                      # [F]
    ball_material = core.constitutive_form(ball_lambda, ball_mu)
    ball_stiffness = core.assembled_stiffness(topology, gradients, areas, ball_material)
    ball_masses = core.vertex_masses(topology, areas, ball_density)           # Scalar+[V]
    squared_frequencies, shapes = core.normal_modes(ball_stiffness, ball_masses, n_rigid_motions + n_modes)
    oscillation_frequencies = squared_frequencies[n_rigid_motions:]           # [n_modes] Scalar+
    oscillation_shapes = shapes[n_rigid_motions:]                             # [n_modes] Point-[V]
    frequency_gaps = oscillation_frequencies[1:] - oscillation_frequencies[:-1]
    pair_indices = np.flatnonzero(frequency_gaps < pair_tolerance * oscillation_frequencies[1:])[:n_travelling_waves]
    mode_frames = core.travelling_waves(divergence, rotation, oscillation_shapes[pair_indices],
                                        oscillation_shapes[pair_indices + 1], mode_peak, n_cycle_frames)
    save_animation(render.modes_animation(topology, vertices, ball_regions, displacement_scale, mode_frames),
                   "seismic_waves_modes", frame_duration_ms)

    # checks
    translations = 0 * vertices + mv.x.dual() * surface_radius                # Point-[V]
    assert (stiffness(translations).norm() < mv.scalar(1e-11, unit=core.force_dim)).all()
    assert (stiffness(vertices.commutator(mv.xy)).norm() < mv.scalar(1e-11, unit=core.force_dim)).all()
    energies = stack(tuple(core.field_energy(masses, stiffness, d, v) for d, v in recorded_states))  # [n_frames + 1] Scalar+
    assert ((energies[1:] - energies[:-1]) < 0).all()
    assert ((energies[-1] / energies[0]) > 0.5).all()
    initial_momentum = (masses * velocity).sites.sum()                        # [] Point-
    initial_angular_momentum = (vertices & (masses * velocity)).sites.sum()   # [] Patch-
    _, final_velocity = recorded_states[-1]
    assert (((masses * final_velocity).sites.sum() - initial_momentum).antinorm() < mv.scalar(1e-11, unit=dim.mass * dim.length / dim.time)).all()
    assert (((vertices & (masses * final_velocity)).sites.sum() - initial_angular_momentum).antinorm() < mv.scalar(1e-11, unit=dim.mass * dim.length ** 2 / dim.time)).all()


if __name__ == "__main__":
    main()
