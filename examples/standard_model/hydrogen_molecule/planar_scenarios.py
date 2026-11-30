"""This module defines the scenario parameters and entry point for a planar covalent bond where two protons share one relativistic electron on a periodic cubical torus across proton separations."""

from __future__ import annotations

import numpy as np

from examples.standard_model.hydrogen_molecule import planar
from numga import stack
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

mv = planar.mv
smv = planar.smv

# Vertices along each axis of the periodic cubical torus, and the edge spacing between them.
n_sites, spacing = 64, 1.0
# Single-proton orbital radius in grid steps and orbital speed relative to light set mass and charge.
orbit_size, orbit_speed = 9.0, 0.25
mass = 1.0 / (orbit_size * orbit_speed)
charge = float(np.sqrt(2.0 * np.pi * orbit_speed / orbit_size))
# Proton separations in steps, the separation shown in the orbital animation, and bound levels kept.
separations = np.array([2, 4, 6, 8, 10, 12, 16, 20])                          # [n_separations]
shown = 3
n_levels = 2
# Animation frames over one full phase turn, leapfrog substeps per frame, smooth 25 fps delay, and GIF palette.
n_orbital_frames, n_orbital_substeps = 50, 8
frame_duration_ms = 40
n_animation_colours = 256


# --- plumbing -------------------------------------------------------------------------
def vertex_positions(cubical: Cubical) -> planar.SpacePoint:
    """Intrinsic vertex positions (`SpacePoint-[V]`) centre on the middle of `cubical`."""
    middle = (np.array(cubical.shape) // 2) * spacing
    return smv.vector(cubical.coordinates * spacing - middle).dual().field()


def free_vertices(cubical: Cubical) -> Sparse:
    """The inclusion map (`Scalar[V <- V_free]`) omits the far corner vertex held at zero potential."""
    return Sparse.selection(np.arange(1, cubical.n_vertices), cubical.n_vertices).adjugate()


def proton_indices(cubical: Cubical, steps_apart: np.ndarray) -> np.ndarray:
    """Vertex indices (`[n_separations, 2]`) place the two protons symmetrically along `x`."""
    middle = np.array(cubical.shape) // 2
    offsets = np.stack((-(steps_apart // 2), steps_apart - steps_apart // 2), axis=-1)   # [n_separations, 2]
    return np.ravel_multi_index((middle[0] + offsets, np.full_like(offsets, middle[1])), cubical.shape)


def proton_charges(cubical: Cubical, steps_apart: np.ndarray) -> planar.Charge:
    """Intrinsic vertex charges (`[n_separations, 2] Charge-[V]`) place each proton's charge at its site across `steps_apart`."""
    places = proton_indices(cubical, steps_apart)                             # [n_separations, 2]
    held = charge * (np.arange(cubical.n_vertices) == places[..., None])      # [n_separations, 2, V]
    return (mv.scalar().dual() * held).field()


def standing_orbital_seeds(cubical: Cubical, positions: planar.SpacePoint, steps_apart: int) -> tuple[planar.Electron, planar.Electron]:
    """Symmetric bonding and antisymmetric antibonding vertex trials (`Electron+[V]`, `Electron+[V]`) centre on the two protons separated by `steps_apart`."""
    places = proton_indices(cubical, np.array([steps_apart]))[0]              # [2]
    proton_places = positions.batch()[places]                                 # [2] SpacePoint-
    r_left = (positions - proton_places[0]).antinorm()                        # SpaceScalar+[V]
    r_right = (positions - proton_places[1]).antinorm()                       # SpaceScalar+[V]
    left_env = planar.ctx.include_from_algebra((-r_left / orbit_size).exp())  # Scalar+[V]
    right_env = planar.ctx.include_from_algebra((-r_right / orbit_size).exp())  # Scalar+[V]
    return (left_env + right_env) * planar.at_rest, (left_env - right_env) * planar.at_rest


# --- math -----------------------------------------------------------------------------
def bond_levels(
    cubical: Cubical,
    steps_apart: np.ndarray,
) -> tuple[planar.Scalar, list[MultiChain], planar.Scalar, list[ChainMap], list[MultiChain]]:
    """The separation sweep computes the lowest two bound electron energies (`[n_separations, 2] Scalar+`), their degenerate eigenstate multiplets, proton-proton electrostatic repulsions (`[n_separations] Scalar+`), planar Hamiltonians, and lifted cell potentials across `steps_apart`."""
    charges = proton_charges(cubical, steps_apart)                            # [n_separations, 2] Charge-[V]
    potentials = planar.proton_potentials(cubical, free_vertices(cubical), charges)  # [n_separations, 2] Scalar+[V]
    potential = potentials.sum(axis=1)                                        # [n_separations] Scalar+[V]
    repulsion = (potentials[:, 0] & charges[:, 1]).sites.sum()                # [n_separations] Scalar+
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)

    level_rows, states_list, hamiltonians, cell_potentials = [], [], [], []
    for index in range(len(steps_apart)):
        hamiltonian = planar.bond_hamiltonian(cubical, spacing, mass, charge, potential[index])
        floor = mass - charge * potential[index].batch().max()                # [] Scalar+
        level_energies, level_states = planar.bound_levels(hamiltonian, template, floor, n_levels)
        level_rows.append(level_energies)
        states_list.append(level_states)
        hamiltonians.append(hamiltonian)
        cell_potentials.append(cubical.vertex_average(MultiChain(potential[index])))
    return stack(level_rows), states_list, repulsion, hamiltonians, cell_potentials


def main() -> None:
    from examples.standard_model.hydrogen_molecule import planar_render
    from examples.util.animation import save_animation, save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    positions = vertex_positions(cubical)                                     # SpacePoint-[V]
    levels, states_list, repulsion, hamiltonians, cell_potentials = bond_levels(cubical, separations)
    energies = levels + repulsion[:, None]                                    # [n_separations, 2] Scalar+

    shown_steps = int(separations[shown])
    bonding_seed, antibonding_seed = standing_orbital_seeds(cubical, positions, shown_steps)
    shown_states = states_list[shown]
    bonding_orbital = planar.project_standing_orbital(shown_states.map(lambda c: c[:planar.n_copies]), bonding_seed)
    antibonding_orbital = planar.project_standing_orbital(shown_states.map(lambda c: c[planar.n_copies:]), antibonding_seed)

    proton_places = positions.batch()[proton_indices(cubical, np.array([shown_steps]))[0]]   # [2] SpacePoint-
    states = planar.orbital_states(
        hamiltonians[shown], cell_potentials[shown], charge, (bonding_orbital, antibonding_orbital), levels[shown],
        n_orbital_frames, n_orbital_substeps,
    )
    save_animation(
        planar_render.orbital_frames(cubical, positions, proton_places, states),
        "hydrogen_molecule_planar_orbitals",
        frame_duration_ms,
        colors=n_animation_colours,
    )
    save_figure(
        planar_render.energies_figure(separations * spacing, energies, mass),
        "hydrogen_molecule_planar_energies",
    )
    with np.printoptions(precision=4, suppress=True):
        print("levels", levels.to_array().T, "repulsion", repulsion.to_array(), sep="\n")

    # checks
    # The bonding level lies strictly below the antibonding level at every separation.
    assert (levels[:, 0] < levels[:, 1]).all()
    # The bonding energy has an interior minimum and the antibonding energy falls monotonically.
    lowest = int(energies[:, 0].argmin())
    assert 0 < lowest < len(separations) - 1
    assert (energies[1:, 1] < energies[:-1, 1]).all()
    # The antibonding orbital has a midpoint node while the bonding orbital bridges the two protons.
    mid = int(np.ravel_multi_index(np.array(cubical.shape) // 2, cubical.shape))
    antibonding_mid = antibonding_orbital[0].batch()[mid]
    bonding_mid = bonding_orbital[0].batch()[mid]
    assert (planar.electron_metric(antibonding_mid) & antibonding_mid).select[0] < 1e-10
    assert (planar.electron_metric(bonding_mid) & bonding_mid).select[0] > 1e-4


if __name__ == "__main__":
    main()
