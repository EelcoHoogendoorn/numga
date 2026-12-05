"""This module defines scenario parameters and the entry point for two charged relativistic electrons
and their field on a periodic planar cubical torus, comparing opposite charges, like charges, and
uncharged electrons.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.two_way_qed import planar
from numga import stack
from numga.chains import MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

mv = planar.mv
smv = planar.smv

# Vertices across and up the cubical torus, and edge spacing.
n_across, n_up, spacing = 48, 24, 1.0
# Electron rest mass, Gaussian pulse width in spacing units, and initial separation between centres.
mass = 1.5
width, distance = 3.0, 12
# Charges of the two electrons in each case: opposite, alike, and none.
charges = 1.5 * np.array([[1.0, -1.0], [1.0, 1.0], [0.0, 0.0]])               # [3, 2]
# Time step, substeps per frame, frame count, and frame delay in milliseconds.
step, n_substeps = 0.2, 2
n_frames = 61
frame_duration_ms = 40
times = step * n_substeps * np.arange(n_frames)                               # [n_frames]


# --- plumbing -------------------------------------------------------------------------
def free_vertices(cubical: Cubical) -> Sparse:
    """The inclusion map (`Scalar[V <- V_free]`) omits vertex `0` held at zero potential."""
    return cubical.reading(np.arange(1, cubical.n_vertices), 0).adjugate()


def torus_positions(cubical: Cubical, spacing: float) -> planar.SpacePoint:
    """The torus positions place every vertex on the planar torus at uniform spacing."""
    coords = cubical.coordinates.astype(float) * spacing                      # [V, 2]
    return (smv.x.dual() * coords[:, 0] + smv.y.dual() * coords[:, 1]).field()


def two_electrons(cubical: Cubical, spacing: float) -> tuple[MultiChain, MultiChain, planar.Scalar]:
    """The starting electrons are two round positive-energy rest pulses batched across all cases,
    returned with the horizontal position of every vertex."""
    V, E, F = cubical.n_elements
    across, up = (cubical.coordinates.astype(float) * spacing).T              # [V], [V]
    middle = np.array(cubical.shape, dtype=float) * spacing / 2
    centres = middle[0] + np.array([-distance, distance]) * spacing / 2       # [2]
    envelopes = np.exp(-0.5 * (((across - centres[:, None]) ** 2 + (up - middle[1]) ** 2) / width ** 2))  # [2, V]
    zeros_e = mv.scalar(np.zeros((E, 1))).field() * planar.at_rest            # Electron+[E]
    zeros_f = mv.scalar(np.zeros((F, 1))).field() * planar.at_rest            # Electron+[F]
    electrons = []
    for species in range(2):
        vertex_field = mv.scalar(envelopes[species, :, None]).field() * planar.at_rest   # Electron+[V]
        chain = MultiChain(vertex_field, zeros_e, zeros_f)
        norm = (planar.electron_metric(chain) & chain).select[0].square_root()           # [] Scalar+
        normalized = chain / norm
        electrons.append(MultiChain(*(stack([normalized[grade]] * len(charges)) for grade in range(3))))
    return electrons[0], electrons[1], mv.scalar(across[:, None]).field()


# --- math -----------------------------------------------------------------------------
def released() -> tuple[Cubical, planar.SpacePoint, planar.Scalar, planar.State, Iterator[planar.State]]:
    """The released scenario pairs the cubical torus, vertex positions, horizontal coordinates, and
    starting state with the stream of coupled electron and field states."""
    cubical = Cubical.torus((n_across, n_up))
    V, E, F = cubical.n_elements
    positions = torus_positions(cubical, spacing)                             # SpacePoint-[V]
    first, second, places = two_electrons(cubical, spacing)
    density = planar.charge_density(cubical, spacing, first, second, charges)  # [3] Scalar+[V]
    potential = mv.scalar(np.zeros((len(charges), E, 1))).field()             # [3] Scalar+[E]
    electric = planar.initial_electric(cubical, spacing, density)             # [3] Scalar+[E]
    start = (first, second, potential, electric)
    states = planar.coupled_states(cubical, spacing, mass, charges, start, step, n_substeps, n_frames)
    return cubical, positions, places, start, states


def centre_distances(places: planar.Scalar, drawn: list[planar.Scalar]) -> planar.Scalar:
    """The centre distances measure the horizontal separation between the two electrons' centres
    frame by frame."""
    weights = stack(drawn)                                                    # [n_frames, 3, 2] Scalar+[V]
    centres = (weights * places).sites.sum() / weights.sites.sum()            # [n_frames, 3, 2] Scalar+
    return centres[..., 1] - centres[..., 0]


def main() -> None:
    from examples.standard_model.two_way_qed import planar_render
    from examples.util.animation import save_animation, save_figure

    cubical, positions, places, start, states = released()
    drawn: list[planar.Scalar] = []
    last = [start]

    def recorded() -> Iterator[planar.Scalar]:
        for state in states:
            last[0] = state
            densities = stack((
                planar.vertex_densities(cubical, state[0]),
                planar.vertex_densities(cubical, state[1]),
            ), axis=1)                                                        # [3, 2] Scalar+[V]
            drawn.append(densities)
            yield densities

    save_animation(
        planar_render.electron_frames(cubical, positions, recorded()),
        "two_way_qed_planar",
        frame_duration_ms,
    )
    apart = centre_distances(places, drawn)                                   # [n_frames, 3] Scalar+
    save_figure(planar_render.distances_figure(times, apart), "two_way_qed_planar_distances")

    # checks
    # Opposite charges draw closer, like charges move apart, and uncharged electrons stay where they began.
    assert apart[-1, 0] < 0.7 * apart[0, 0] and apart[-1, 1] > 1.3 * apart[0, 1]
    assert (apart[-1, 2] - apart[0, 2]).abs() < 0.05
    # The electric field still encloses the electrons' charge density at every vertex.
    end_density = planar.charge_density(cubical, spacing, last[0][0], last[0][1], charges)  # [3] Scalar+[V]
    surplus = planar.enclosed_charge(cubical, spacing, last[0][3]) - (end_density - end_density.sites.sum() / cubical.n_vertices)
    assert (surplus.abs() < 1e-4).all()
    # Total energy of both electrons and the electromagnetic field together stays conserved.
    energies = stack((
        planar.total_energy(cubical, spacing, mass, charges, start),
        planar.total_energy(cubical, spacing, mass, charges, last[0]),
    ))                                                                        # [2, 3] Scalar+
    assert ((energies[1] - energies[0]).abs() < 1e-2 * energies[0].abs().clip(1.0, None)).all()


if __name__ == "__main__":
    main()
