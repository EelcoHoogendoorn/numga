"""This module defines the scenario parameters and entry point for a planar electron in a round well on a periodic cubical torus, computing its bound levels across weak magnetic fields and stepping a horizontal dumbbell in the first circling shell."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.fine_structure import planar
from numga import stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

mv = planar.mv
smv = planar.smv

# Square periodic cubical torus of unit spacing, and the electron's mass far from the well.
n_sites, spacing = 16, 1.0
mass = 1.0
# Depth and Gaussian radius of the round well, and the energy floor at rest in the well's centre.
depth, width = 0.6, 3.0
floor = mass - depth
# Magnetic field strengths through the plane, and the index where the falling aligned level meets the anti-aligned pair.
n_fields = 13
fields = np.linspace(0.0, 0.033, n_fields)                                    # [n_fields]
still_field_idx = 6
# Ground level and the two first-circling levels, each holding `planar.n_copies` real states.
n_levels = 3
n_states = n_levels * planar.n_copies
# Animation frames over one turn of the zero-field dumbbell, leapfrog substeps per frame, and frame delay.
n_frames, n_substeps = 60, 30
frame_duration_ms = 40


def round_well(cubical: Cubical) -> tuple[planar.SpacePoint, planar.SpaceScalar, MultiChain]:
    """The round well setup supplies vertex positions about the torus centre (`SpacePoint-[V]`), a Gaussian envelope (`SpaceScalar+[V]`), and the well potential (`MultiChain`) evaluated at the unwrapped centres of vertices, edges, and faces."""
    middle = (np.array(cubical.shape) // 2) * spacing
    box_span = cubical.shape[0] * spacing
    positions = smv.vector(cubical.coordinates * spacing - middle).dual().field()   # SpacePoint-[V]
    envelope = (-0.5 * (positions.antinorm() / width).squared()).exp()        # SpaceScalar+[V]
    centres = planar.cell_centres(cubical, positions, box_span)
    well = MultiChain(*(
        planar.ctx.include_from_algebra(-depth * (-0.5 * (centre.antinorm() / width).squared()).exp())
        for centre in centres
    ))
    return positions, envelope, well


def fan() -> tuple[
    Cubical,
    planar.SpacePoint,
    planar.SpaceScalar,
    MultiChain,
    ChainMap,
    planar.Scalar,
    list[MultiChain],
    planar.Scalar,
]:
    """The magnetic-field sweep computes the torus topology, vertex positions, Gaussian envelope, well cochain, Hodge star, bound energies (`[n_fields, n_states] Scalar+`), electron eigenstates per field, and spins (`[n_fields, n_states] Scalar+`)."""
    cubical = Cubical.torus((n_sites, n_sites))
    positions, envelope, well = round_well(cubical)
    box_span = cubical.shape[0] * spacing
    star = planar.hodge_star(cubical, positions, spacing, box_span)
    angles = planar.field_angles(cubical, positions, spacing, box_span, fields)   # [n_fields, E]
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)

    energy_list: list[planar.Scalar] = []
    electrons_list: list[MultiChain] = []
    spin_list: list[planar.Scalar] = []
    for index in range(len(fields)):
        hamiltonian = planar.well_hamiltonian(cubical, spacing, mass, well, angles[index])
        level_energies, level_electrons = planar.bound_levels(hamiltonian, template, floor, n_states)
        energy_list.append(level_energies)
        electrons_list.append(level_electrons)
        spin_list.append(planar.spins(star, level_electrons))
    return cubical, positions, envelope, well, star, stack(energy_list), electrons_list, stack(spin_list)


def dumbbell_run(
    cubical: Cubical,
    positions: planar.SpacePoint,
    envelope: planar.SpaceScalar,
    well: MultiChain,
    star: ChainMap,
    energies: planar.Scalar,
    zero_field_electrons: MultiChain,
) -> Iterator[planar.Scalar]:
    """Each yielded array holds `[2, 2] Scalar+[V]` spin-up and spin-down vertex-lifted densities of a horizontal `x` dumbbell in the first circling shell at zero field and at `fields[still_field_idx]`."""
    box_span = cubical.shape[0] * spacing
    shown = np.array([0, still_field_idx])
    angles = planar.field_angles(cubical, positions, spacing, box_span, fields[shown])   # [2, E]
    hamiltonians = tuple(planar.well_hamiltonian(cubical, spacing, mass, well, angles[i]) for i in range(2))
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    # A positive-energy vertex seed holds both spin senses equally, and `(x & positions)` shapes it into a horizontal dumbbell.
    seed_vertices = planar.ctx.include_from_algebra((smv.x & positions) * envelope) * planar.at_rest   # Electron+[V]
    seed = MultiChain(seed_vertices, template[1], template[2])
    shell = zero_field_electrons.map(lambda chain: chain[planar.n_copies:])
    dumbbell = planar.within(shell, seed)

    splitting = energies[0, 2 * planar.n_copies] - energies[0, planar.n_copies]   # [] Scalar+
    step = float((2 * np.pi / (splitting * n_frames * n_substeps)).to_array())
    for pair in planar.precession_states(hamiltonians, well, dumbbell, step, n_substeps, n_frames):
        yield stack(tuple(planar.spin_densities(cubical, star, state) for state in pair), axis=1)


def main() -> None:
    from examples.standard_model.fine_structure import planar_render
    from examples.util.animation import save_animation, save_figure

    cubical, positions, envelope, well, star, energies, electrons_list, spins = fan()
    save_figure(planar_render.fan_figure(fields, energies, spins), "fine_structure_planar_fan")

    drawn: list[planar.Scalar] = []

    def recorded() -> Iterator[planar.Scalar]:
        for densities in dumbbell_run(cubical, positions, envelope, well, star, energies, electrons_list[0]):
            drawn.append(densities)
            yield densities

    save_animation(planar_render.spin_frames(cubical, positions, recorded()), "fine_structure_planar_precession", frame_duration_ms)

    # checks
    ground, against, along = (energies[:, level * planar.n_copies : (level + 1) * planar.n_copies] for level in range(n_levels))
    # In the weakest field the level that circles with its spin splits, whereas the one that circles against it stays together.
    assert against[1].max() - against[1].min() < 0.1 * (along[1].max() - along[1].min())
    # Without a field both spin dumbbells rotate a quarter turn by half the run; in the field the coral one stands still.
    stretch = planar.ctx.include_from_algebra((smv.x & positions).squared() - (smv.y & positions).squared())   # Scalar+[V]
    first = (drawn[0] * stretch).sites.sum()                                  # [2, 2] Scalar+
    halfway = (drawn[n_frames // 2] * stretch).sites.sum()                    # [2, 2] Scalar+
    assert (first > 0).all()
    assert (halfway[:, 0] < 0).all()
    assert halfway[1, 1] > 0.8 * first[1, 1]


if __name__ == "__main__":
    main()
