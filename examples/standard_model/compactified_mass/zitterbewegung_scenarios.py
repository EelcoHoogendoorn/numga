"""This module defines the periodic cubical torus and scenario entry point for two planar electron
packets starting along `y` with the same velocity, one gliding with the travelling phase lag of that
motion and the other trembling with the uniform phase of an electron at rest."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.compactified_mass import planar
from numga.chains import MultiChain
from numga.topology import Cubical

# Sites across and up the periodic cubical torus, and the length of one step between them.
n_across, n_up, spacing = 64, 128, 1.0
# Electron mass in inverse steps, rapidity of the initial current, and Gaussian packet width in steps.
mass, rapidity = 0.25, 1.0
width = 8.0
# Initial height of both packets above the lower edge of the torus.
start_height = 40
# Time step, steps between animation frames, and resting swings covered by the run.
step, stride = 0.5, 1
n_swings = 3
n_frames = round(n_swings * np.pi / (mass * step * stride)) + 1
n_steps = stride * (n_frames - 1)
frame_duration_ms = 40
times = step * stride * np.arange(n_frames)                                   # [n_frames]


def packet_setup(cubical: Cubical) -> tuple[tuple[planar.SpacePoint, ...], tuple[planar.Scalar, ...]]:
    """The returned pair holds cell-centre positions about the packets' start (`SpacePoint-[V, E, F]`)
    and a round Gaussian envelope across all three cell grades (`Scalar+[V, E, F]`)."""
    start = np.array([cubical.shape[0] // 2, start_height]) * spacing         # [2]
    coords_per_grade = planar.cell_centre_coordinates(cubical, spacing)
    places = tuple(planar.smv.vector(coords - start).dual().field() for coords in coords_per_grade)
    envelope = tuple(
        planar.ctx.include_from_algebra((-0.5 * (centre.antinorm() / width).squared()).exp())
        for centre in places
    )
    return places, envelope


def boosted_packets() -> tuple[Cubical, tuple[planar.SpacePoint, ...], Iterator[MultiChain]]:
    """The returned triple holds the periodic cubical torus, its cell-centre places, and the stream
    of gliding and trembling electron packets (`[2] MultiChain(Electron+)`)."""
    cubical = Cubical.torus((n_across, n_up))
    places, envelope = packet_setup(cubical)
    initial = planar.boosted_packets(cubical, places, envelope, mass, rapidity)
    return cubical, places, planar.electron_states(cubical, spacing, mass, initial, step, n_steps, stride)


def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import planar_render
    from examples.util.animation import save_animation, save_figure

    cubical, places, states = boosted_packets()
    recorded_states: list[MultiChain] = []

    def streaming() -> Iterator[MultiChain]:
        for electron in states:
            recorded_states.append(electron)
            yield electron

    save_animation(planar_render.packet_frames(cubical, places[0], streaming()), "zitterbewegung", frame_duration_ms)
    heights = planar.packet_centres(places, recorded_states)                  # [n_frames, 2] Scalar+
    centres_fig = planar_render.centres_figure(times, heights)
    save_figure(centres_fig, "zitterbewegung_centres")
    plt.close(centres_fig)

    # checks
    speed = np.tanh(rapidity)
    travelled = heights - heights[0]                                          # [n_frames, 2] Scalar+
    # Both packets set off at the velocity of their current.
    assert ((travelled[1] / (speed * times[1]) - 1).abs() < 0.2).all()
    # The gliding packet keeps near that velocity while the trembling packet oscillates near its start.
    assert (travelled[-1, 0] / (speed * times[-1]) - 1).abs() < 0.2
    assert (travelled[:, 1].abs() < 0.2 * travelled[-1, 0]).all()


if __name__ == "__main__":
    main()
