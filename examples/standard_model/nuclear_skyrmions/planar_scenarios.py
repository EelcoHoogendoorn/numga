"""Two nucleons in the plane, released at rest side by side in two relative orientations."""

from __future__ import annotations

import numpy as np

from examples.standard_model.nuclear_skyrmions import planar
from numga import stack
from numga.extensor import Extensor
from numga.topology import Cubical

mv = planar.mv

shape = (48, 32)
spacing = 0.35
pion_mass = 0.5
# The distance from a nucleon's middle over which its field returns to the vacuum, and the nucleons' distance.
width = 1.1
distance = 3.2
# The turn of the second nucleon about the vacuum's plane, by case: none, and half a turn.
orientations = np.array([0.0, np.pi])
case_names = ("as one another", "half a turn apart")

step, n_substeps, n_frames = 0.05, 2, 121
frame_duration_ms = 40
times = step * n_substeps * np.arange(n_frames)                               # [n_frames]


def nucleon_rotors(cubical: Cubical, middles: np.ndarray, turns: np.ndarray) -> Extensor:
    """The rotor (`[...] Even+[V]`) carrying the vacuum plane to a nucleon centred at `middles` (`[..., 2]`,
    in vertices) and rotated about the vacuum plane by `turns` (`[...]`)."""
    extent = np.array(cubical.shape, dtype=float)
    offsets = (cubical.coordinates - middles[..., None, :] + extent / 2) % extent - extent / 2
    radii = np.linalg.norm(offsets, axis=-1) * spacing                        # [..., V]
    # The field tilts by half a turn at the middle and not at all far away, towards the plane its vertex lies along.
    tilts = 4 * np.arctan(np.exp(-radii / width))                             # [..., V]
    towards = (mv.de * offsets[..., 0] + mv.ea * offsets[..., 1]) * (spacing / np.maximum(radii, 1e-12))   # [..., V] Pion+
    about = (mv.ad * (turns[..., None] / 2)).exp()                            # [..., 1] Even+
    return (about >> (towards * (tilts / 2))).exp().field()


def two_nucleons(cubical: Cubical) -> tuple[planar.Pion, planar.Scalar]:
    """For each case the field of two nucleons side by side (`[n_cases] Pion+[V]`), and the distance
    of every face centre from the torus's middle along `x` (`Scalar+[F]`)."""
    middle = (np.array(cubical.shape, dtype=float) - 1) / 2
    apart = np.array([distance / spacing / 2, 0.0])
    first = nucleon_rotors(cubical, middle - apart, np.zeros(len(orientations)))
    second = nucleon_rotors(cubical, middle + apart, orientations)
    face_x = (cubical.coordinates[cubical.anchors[2], 0] + 0.5 - middle[0] + cubical.shape[0] / 2) % cubical.shape[0] - cubical.shape[0] / 2
    aside = (mv.scalar() * (np.abs(face_x) * spacing)).field()                # Scalar+[F]
    return (first * second) >> planar.vacuum, aside


def one_nucleon(cubical: Cubical) -> planar.Pion:
    """The field of one nucleon at the torus's middle (`[1] Pion+[V]`)."""
    return nucleon_rotors(cubical, (np.array(cubical.shape, dtype=float) - 1) / 2, np.zeros(1)) >> planar.vacuum


def main() -> None:
    from examples.standard_model.nuclear_skyrmions import planar_render
    from examples.util.animation import save_animation, save_figure

    cubical = Cubical.torus(shape)
    pion, aside = two_nucleons(cubical)
    states = planar.field_states(cubical, spacing, pion_mass, (pion, (0 * pion).dual()), step, n_substeps, n_frames)
    held = []

    def recorded():
        for state in states:
            held.append(state)
            yield state[0]

    save_animation(planar_render.field_frames(cubical, recorded()), "nuclear_skyrmions_planar", frame_duration_ms)
    winding = stack([planar.windings(cubical, state[0]) for state in held])   # [n_frames, n_cases] Scalar+[F]
    apart = 2 * (winding * aside).sites.sum() / winding.sites.sum()           # [n_frames, n_cases] Scalar+
    save_figure(planar_render.distances_figure(times, apart, case_names), "nuclear_skyrmions_planar_distances")
    energy = stack([planar.energies(cubical, spacing, pion_mass, state) for state in held])   # [n_frames, n_cases] Scalar+
    lone = one_nucleon(cubical)
    lone_energy = planar.energies(cubical, spacing, pion_mass, (lone, (0 * lone).dual()))     # [1] Scalar+

    with np.printoptions(precision=4, suppress=True):
        print("winding, first and last:", np.asarray(winding.sites.sum().to_array())[[0, -1]])
        print("energy over 8 pi, first and last:", np.asarray(energy.to_array())[[0, -1]] / (8 * np.pi))
        print("one nucleon's energy over 8 pi:", np.asarray(lone_energy.to_array()) / (8 * np.pi))
        print("distance, first and last:", np.asarray(apart.to_array())[[0, -1]])

    # checks
    # The winding is two in both cases, at every frame.
    assert ((winding.sites.sum() - 2).abs() < 1e-9).all()
    # The total energy is the same at the end as at the start.
    assert ((energy[-1] - energy[0]).abs() < 1e-3 * energy[0]).all()
    # Nucleons alike end farther apart; half a turn apart they end nearer, and start with less energy.
    assert apart[-1, 0] > 1.5 * apart[0, 0] and apart[-1, 1] < apart[0, 1]
    assert energy[0, 1] < energy[0, 0]


if __name__ == "__main__":
    main()
