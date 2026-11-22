"""Moving-triangle and swirling-disk parameters configure the magnetic Lie advection figures, animation, and checks."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice

import numpy as np

from numga import dim, stack
from examples.electromagnetism.lie_advection.core import (
    Scalar, Upright, flux_dim, magnetic_dim, mv, potential_dim, stream_dim,
)
from examples.util import shapes

horizontal, vertical = mv.x.dual(), mv.y.dual()                              # [] Point-, Point-
ribbon_step = mv.scalar(0.55, unit=dim.time)                                 # [] Scalar+
triangle_corners = (stack((horizontal * 0.0 + vertical * 0.0,
                           horizontal * 1.15 + vertical * 0.1,
                           horizontal * 0.34 + vertical * 0.92)) * dim.length).field()   # Point-[3]
corner_potentials = (mv(Upright, [[0.45, -0.65], [1.35, 0.25], [-0.55, 1.15]], unit=potential_dim)
                     + mv.scalar(0.0, unit=dim.voltage) * mv.t).field()      # Plane+[3]
corner_velocities = (stack((0.48 * horizontal + 0.26 * vertical,
                            0.62 * horizontal + 0.34 * vertical,
                            0.38 * horizontal + 0.44 * vertical)) * (dim.length / dim.time)).field()   # Point-[3]

n_disk_divisions = 16
disk_radius = mv.scalar(1.0, unit=dim.length)                                # [] Scalar+
swirl_rate = mv.scalar(5.2, unit=stream_dim)                                 # [] Scalar+
ellipticity = 0.2
n_lobes = 2
lobe_centres = stack((-0.36 * horizontal - 0.06 * vertical,
                      0.36 * horizontal + 0.06 * vertical)) * dim.length     # [n_lobes] Point-
lobe_strengths = mv.scalar(np.array([[1.0], [-0.65]]), unit=magnetic_dim)    # [n_lobes] Scalar+
lobe_radius = mv.scalar(0.28, unit=dim.length)                               # [] Scalar+
n_cases = 2
resistivities = mv.scalar(np.array([[0.0], [0.015]]), unit=stream_dim)       # [n_cases] Scalar+
dt = mv.scalar(0.0027, unit=dim.time)                                        # [] Scalar+
n_steps = 356
n_steps_per_frame = 4
n_frames = n_steps // n_steps_per_frame + 1
frame_duration_ms = 40


def main() -> None:
    """The Cartan ribbon figure, swirling-disk animation, and conservation comparison save to disk before running checks."""
    from examples.electromagnetism.lie_advection import render
    from examples.electromagnetism.lie_advection.core import (
        advection_map, cartan_decomposition, cochain_trajectory,
        curl_laplacian_map, curl_stiffness_map, flux_density_map,
        initial_cochain, swept_edge_patches, time, triangle,
        vortex_streamfunction, whitney_curl,
    )
    from examples.util.animation import save_animation, save_figure

    # 1. Edge world sheets and Cartan's decomposition on a moving triangle.
    endpoint_differences, swept_fluxes, _, face_field = cartan_decomposition(
        triangle_corners, corner_potentials, corner_velocities,
    )
    save_figure(
        render.cartan_ribbon_figure(triangle_corners, corner_potentials, corner_velocities,
                                    ribbon_step, endpoint_differences, swept_fluxes),
        "lie_advection_cartan",
    )

    # 2. Side-by-side ideal and resistive magnetic flux advection on a swirling disk.
    topology, coordinates = shapes.hexagonal_disk(float((disk_radius / dim.length).to_array()), n_disk_divisions)
    vertices = mv(Upright, coordinates, unit=dim.length).dual().field()      # Point-[V]
    stream = vortex_streamfunction(vertices, disk_radius, swirl_rate, ellipticity)   # Scalar+[V]
    start_cochain = initial_cochain(topology, vertices, lobe_centres, lobe_strengths, lobe_radius)  # Scalar+[E]
    curl = whitney_curl(topology, vertices)                                  # (Magnetic+ <- Scalar+)[F <- E]
    swept_patches = swept_edge_patches(topology, vertices, stream)           # Patch-[E]
    advection = advection_map(topology, vertices, curl, swept_patches)       # (Scalar+ <- Scalar+)[E <- E]
    curl_stiffness = curl_stiffness_map(topology, vertices, curl)            # (Antiscalar- <- Scalar+)[E <- E]
    curl_laplacian = curl_laplacian_map(topology, curl_stiffness)            # (Scalar+ <- Scalar+)[E <- E]
    flux_density = flux_density_map(topology, vertices)                      # (Scalar+ <- Scalar+)[F <- E]

    rate = advection - curl_laplacian * resistivities[:, None]               # [n_cases] (Scalar+ <- Scalar+)[E <- E]
    batched_start = stack((start_cochain, start_cochain))                    # [n_cases] Scalar+[E]

    sampled_cochains = []

    def streamed_cochains() -> Iterator[Scalar]:
        for state in islice(cochain_trajectory(batched_start, rate, dt, n_steps), 0, None, n_steps_per_frame):
            sampled_cochains.append(state)
            yield state

    save_animation(
        render.advection_frames(topology, vertices, flux_density, streamed_cochains()),
        "lie_advection_flow",
        frame_duration_ms,
    )

    # 3. Energy dissipation and conserved total flux from the streamed cochains.
    cochain_states = stack(sampled_cochains)                                 # [n_frames, n_cases] Scalar+[E]
    d1 = topology.d[1] * Scalar                                              # (Scalar+ <- Scalar+)[F <- E]
    energies = (cochain_states & curl_stiffness(cochain_states)).sites.sum() / 2  # [n_frames, n_cases] Scalar+
    total_fluxes = d1(cochain_states).sites.sum()                            # [n_frames, n_cases] Scalar+
    final_flux_density = flux_density(cochain_states[-1])                    # [n_cases] Scalar+[F]
    frame_times = np.arange(n_frames) * (n_steps_per_frame * dt)             # [n_frames] Scalar+
    save_figure(
        render.advection_comparison_figure(topology, vertices, final_flux_density,
                                           frame_times, energies, total_fluxes),
        "lie_advection_snapshots",
    )

    # checks
    voltage_tol = mv.scalar(1e-12, unit=dim.voltage)                         # [] Scalar+
    stream_tol = mv.scalar(1e-12, unit=stream_dim)                           # [] Scalar+
    flux_tol = mv.scalar(1e-12, unit=flux_dim)                               # [] Scalar+
    power_tol = mv.scalar(1e-12, unit=flux_dim**2 / (dim.length**2 * dim.time))   # [] Scalar+
    zero_energy = mv.scalar(0.0, unit=flux_dim**2 / dim.length**2)           # [] Scalar+
    # Associativity of the regressive product equates world-sheet flux to the interior-product line integral,
    # and endpoint differences cancel around the closed triangle boundary.
    triangle_sides = triangle.boundary[2, 1] * (triangle.d[0] * triangle_corners)
    edge_motions = triangle.incidence[2, 1] * (triangle.incidence[1, 0].mean(axis=0) * (time + corner_velocities))
    interior_line_integrals = (face_field & edge_motions) & triangle_sides
    assert ((swept_fluxes - interior_line_integrals).abs() < voltage_tol).all()
    assert (endpoint_differences.sum(axis=0).abs() < voltage_tol).all()

    # Across every edge, the swept spatial patch area equals minus the streamfunction difference.
    d0 = topology.d[0] * Scalar
    assert (((mv.xy & swept_patches) + d0(stream)).abs() < stream_tol).all()

    # Ideal advection produces zero instantaneous magnetic power and conserves flux and energy,
    # while interior resistance dissipates magnetic energy monotonically.
    ideal_initial_rate = advection(start_cochain)
    assert ((ideal_initial_rate & curl_stiffness(start_cochain)).sites.sum().abs() < power_tol).all()
    assert ((total_fluxes - total_fluxes[0]).abs() < flux_tol).all()
    assert (((energies[:, 0] / energies[0, 0]) - 1).abs() < 1e-4).all()
    assert ((energies[1:, 1] - energies[:-1, 1]) < zero_energy).all()


if __name__ == "__main__":
    main()
