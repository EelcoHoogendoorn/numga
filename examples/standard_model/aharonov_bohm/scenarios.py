"""This module defines scenario parameters and the entry point for an Aharonov–Bohm electron pulse
in a ring around a magnetic flux tube."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.aharonov_bohm import core
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

mv = core.mv
smv = core.smv

# Sites along each axis of the periodic cubical torus, and the lattice spacing between neighbouring vertices.
n_sites, spacing = 64, 1.0
# Ring radius and channel width in lattice steps, and confining mass away from the ring.
ring_radius, ring_width = 18.0, 3.0
wall_mass = 2.0
# Initial pulse width in lattice steps.
pulse_width = 3.0
# Magnetic fluxes through the central tube from zero to one full quantum, and the two shown side by side.
n_fluxes = 9
fluxes = np.linspace(0.0, 2 * np.pi, n_fluxes)                                # [n_fluxes]
shown = np.array([0, 4])
# Leapfrog step size, total steps, stride between frames, and GIF frame delay in milliseconds.
step, stride = 0.5, 2
n_steps = 220
frame_duration_ms = 40


def ring(cubical: Cubical) -> tuple[core.SpacePoint, MultiChain, MultiChain, core.Scalar, np.ndarray]:
    """The ring setup holds the torus positions, confining mass, initial electron cochain,
    meeting-axis mask and flux cut."""
    middle = (np.array(cubical.shape) // 2) * spacing
    box_span = cubical.shape[0] * spacing
    positions = smv.vector(cubical.coordinates * spacing - middle).dual().field()   # SpacePoint-[V]
    centres = core.cell_centres(cubical, positions, box_span)

    masses = MultiChain(*(
        core.ctx.include_from_algebra(
            wall_mass * (1.0 - (-0.5 * ((centre.antinorm() - ring_radius * spacing) / ring_width).squared()).exp())
        )
        for centre in centres
    ))

    from_start = positions + (ring_radius * spacing) * smv.x.dual()           # SpacePoint-[V]
    pulse_profile = core.ctx.include_from_algebra(
        (-0.5 * (from_start.antinorm() / pulse_width).squared()).exp()
    )                                                                         # Scalar+[V]
    zeros = MultiChain.zeros(core.ctx, cubical.n_elements, core.Electron)
    pulse = MultiChain(
        (pulse_profile * mv.scalar()).retyped(core.Electron).field(),
        zeros[1],
        zeros[2],
    )

    pos_x = smv.x & positions                                                 # SpaceScalar+[V]
    pos_y = smv.y & positions                                                 # SpaceScalar+[V]
    meeting_mask = np.asarray((pos_y.abs() < 0.5 * spacing) & (pos_x > 0.0))  # [V]
    meeting = mv.scalar(meeting_mask[:, None].astype(float)).field()          # Scalar+[V]

    crossing = core.cut_edges(cubical, positions, spacing, box_span)          # [E]
    return positions, masses, pulse, meeting, crossing


def released_pulse() -> tuple[Cubical, core.SpacePoint, core.PhaseRotor, np.ndarray, MultiChain, core.Scalar, Iterator[MultiChain]]:
    """The released-pulse scenario pairs the cubical torus, flux-tube rotors, and ring setup with
    the stream of electron states."""
    cubical = Cubical.torus((n_sites, n_sites))
    positions, masses, pulse, meeting, crossing = ring(cubical)
    links = core.tube_links(crossing, fluxes)                                 # [n_fluxes, E] PhaseRotor+
    states = core.electron_states(cubical, masses, links, pulse, spacing, step, n_steps, stride)
    return cubical, positions, links, crossing, masses, meeting, states


def main() -> None:
    from examples.standard_model.aharonov_bohm import render
    from examples.util.animation import save_animation, save_figure

    cubical, positions, links, crossing, masses, meeting, states = released_pulse()
    save_figure(render.ring_figure(cubical, positions, masses[0], crossing), "aharonov_bohm_ring")
    recorded = list(states)
    save_animation(render.electron_frames(cubical, positions, (electron.map(lambda c: c[shown]) for electron in recorded)),
                   "aharonov_bohm", frame_duration_ms)

    # Vertex density along the far meeting axis across all fluxes.
    meeting_density = [(meeting * (core.electron_metric(electron[0]) & electron[0]).select[0]).sites.sum() for electron in recorded]
    density_series = stack(meeting_density)                                   # [n_frames, n_fluxes] Scalar+
    arrival = int(density_series[:, 0].argmax())
    brightness = density_series[arrival] / density_series[arrival, 0]         # [n_fluxes] Scalar+
    two_arms = ((1 + (mv.sa * fluxes).exp()) / 2).scalar_norm_squared()       # [n_fluxes] Scalar+
    save_figure(render.fringe_figure(fluxes, brightness, two_arms), "aharonov_bohm_fringe")

    # checks
    # Only the solenoid face and its boundary return face carry non-trivial gauge holonomy.
    turns = core.face_holonomy(cubical, links[1:-1])                          # [n_fluxes - 2, F] PhaseRotor+
    assert (((1 - turns.select[0]).abs() > 1e-12).sum(axis=-1) == 2).all()

    # Arrival brightness along the meeting axis reproduces the two-arm interference fringe cos^2(flux / 2).
    assert ((brightness - two_arms).abs() < 0.02).all()

    # Bipartite leapfrog conserves its exact quadratic symplectic invariant across every flux.
    first_electron, last_electron = recorded[0], recorded[-1]
    for flux_index in shown:
        norm0 = core.symplectic_norm(
            cubical, masses, links[flux_index], first_electron.map(lambda c: c[flux_index]), spacing, step
        )
        norm1 = core.symplectic_norm(
            cubical, masses, links[flux_index], last_electron.map(lambda c: c[flux_index]), spacing, step
        )
        assert ((norm1 - norm0).abs() / norm0) < 1e-11


if __name__ == "__main__":
    main()
