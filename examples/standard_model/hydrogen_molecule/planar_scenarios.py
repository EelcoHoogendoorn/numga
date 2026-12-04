"""This module defines the scenario parameters and entry point for a planar covalent bond where two protons share one relativistic electron on a periodic cubical torus, the exact modes of its bonding and antibonding levels carried along the protons' separation.

The modes are carried by `examples.util.mode_flow`, the continuation of `geometric_calculus/discrete/halide/flow.py`: each mode keeps its index from the start on, at the closest separation, where the two levels lie well apart, and each step along the separation carries it by its own continuity, as the reference pulls its double well apart. So that the separation can change continuously, each proton's charge is shared between the two vertices along `x` nearest its place, in proportion to how near each lies.

The protons are charges on the vertices, and their potential is the lattice's own solution of Poisson's equation for those charges on the vertices, the same potential whose pairing with the other proton's charge gives their repulsion. The electron reads that potential at the middle of each of its cells, where its components sit, brought there from the vertices by a shift of half a step along each axis the cell spans in the torus's Fourier basis. The bonding and antibonding orbitals are standing states of the lowest and the next level, each picked for display from the exact modes of the leapfrog for its level (`planar.looping_modes`, the two levels solved together), at the step at which that level closes its turn in the animation's steps, so that each orbital's run closes on itself. The pick follows `constrained_pick` of `geometric_calculus/discrete/numpy/exact_modes.py`: among the states with the least flow along the lattice's links that the level allows, it is the one whose three shown components span the most colour with the steadiest brightness over a turn of its phase. A standing state of one spin alone shows one component of the charge pair on the vertices, which goes dark everywhere at once twice a turn, whereas the pick, free over every state of the level, finds one whose three components take turns.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import numpy as np

from examples.standard_model.hydrogen_molecule import planar
from examples.util import exact_modes, mode_flow, staggered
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
# Proton separations in steps, along which the modes are carried, and the separation shown in the orbital animation.
n_separations = 37
separations = np.linspace(2.0, 20.0, n_separations)                           # [n_separations]
shown_separation = 8.0
# The solve asks for more states than the bonding and antibonding levels hold together, so that both lie whole below
# the highest level it finds.
n_states = 24
# The gap in energy that separates one level from the next. The states of one level lie far closer together than this,
# because they differ only by how the potential varies across a cell, and neighbouring levels lie far further apart.
level_gap = 1e-4
# Animation frames over one full phase turn, leapfrog substeps per frame, smooth 25 fps delay, and GIF palette.
n_orbital_frames, n_orbital_substeps = 50, 4
frame_duration_ms = 40
n_animation_colours = 256
# The rounds of filtering by a rollout of the step and Rayleigh–Ritz that make the exact modes, and the rollout's length
# in steps. The rollout cannot tell apart two levels closer than about `2 * pi / (n_filter * step)`, which the bonding
# and the antibonding level are, so the two are solved together.
n_rounds, n_filter = 2, 200
# The flow along the separation: the leapfrog's step, the turns of the phase against the nearest state above the carried
# levels over which the start's rollout runs, its rounds, the settings of the reference's newest runs
# (`save_double_well_3d_sweep.py`) but for the weight of the modes' orthonormality, and the frames of its animation,
# one for every separation of the sweep, forward and back. Under the protons' potential on the time links the step keeps
# its inner product only nearly, so its exact modes are not quite orthonormal in it, and the weight is that of the
# reference's own Zeeman run in a field (`zeeman_axial_2d.py`), low enough that each mode's residual decides.
flow_step = 0.3
n_gap_turns, n_start_rounds = 3.0, 3
flow_settings = mode_flow.Settings(
    span=8.0, span_limit=32.0, margin=0.1, step_tol=2e-6, passes=8, rounds=8, progress=0.1, patience=1, rank_tol=1e-3, orth=1e-2,
    heading=0.0025, fit_iterations=3000, fit_target=0.01, residual_limit=2e-5, orthogonality_limit=1e-3, coupling_floor=1e-3,
    trend=10.0, trend_floor=1e-4, start_step=0.25, level_tol=1e-4, guard_limit=1e-2,
)
flow_frame_ms = 40


# --- plumbing -------------------------------------------------------------------------
def vertex_positions(cubical: Cubical) -> planar.SpacePoint:
    """Intrinsic vertex positions (`SpacePoint-[V]`) centre on the middle of `cubical`."""
    middle = (np.array(cubical.shape) // 2) * spacing
    return smv.vector(cubical.coordinates * spacing - middle).dual().field()


def free_vertices(cubical: Cubical) -> Sparse:
    """The inclusion map (`Scalar[V <- V_free]`) omits the far corner vertex held at zero potential."""
    return Sparse.selection(np.arange(1, cubical.n_vertices), cubical.n_vertices).adjugate()


def proton_charges(cubical: Cubical, steps_apart: np.ndarray) -> planar.Charge:
    """Intrinsic vertex charges (`[n_separations, 2] Charge-[V]`) of two protons `steps_apart` apart along `x` about the middle of `cubical`, each proton's charge shared between the two vertices along `x` nearest its place in proportion to how near each lies, so that the charges move continuously with the separation."""
    middle = np.array(cubical.shape) // 2
    places = middle[0] + 0.5 * np.stack((-steps_apart, steps_apart), axis=-1)  # [n_separations, 2], in steps along `x`
    below = np.floor(places)
    share = places - below
    along = np.arange(cubical.shape[0])
    on_column = (1 - share)[..., None] * (along == below[..., None]) + share[..., None] * (along == below[..., None] + 1)   # [n_separations, 2, shape[0]]
    on_row = np.arange(cubical.shape[1]) == middle[1]                         # [shape[1]]
    held = charge * (on_column[..., :, None] * on_row).reshape(places.shape + (cubical.n_vertices,))   # [n_separations, 2, V]
    return (mv.scalar().dual() * held).field()


def at_cell_middles(potential: planar.Scalar, cubical: Cubical) -> MultiChain:
    """The vertex field `potential` (`[...] Scalar+[V]`) read at the middle of every cell of `cubical` (`[...] Scalar+` on the cells of each grade), brought there from the vertices by a shift of half a step along each axis a cell spans, in the torus's Fourier basis."""
    samples = np.asarray(potential.batch().to_array(), dtype=np.float64)      # [..., V]
    gridded = samples.reshape(samples.shape[:-1] + cubical.shape)             # [..., *shape]
    chains = []
    for grade in range(cubical.n_dim + 1):
        kinds = []
        for spans in staggered.cell_kinds(cubical, grade):
            values = gridded
            for place in np.flatnonzero(spans):
                # Samples at the vertices, read half a step forward of them along an axis the cell spans.
                values = staggered.at_sites(values, values.ndim - cubical.n_dim + int(place), -0.5, 1)
            kinds.append(values.reshape(samples.shape[:-1] + (-1,)))
        chains.append(mv.scalar(np.concatenate(kinds, axis=-1)[..., None]).field())
    return MultiChain(*chains)


# --- math -----------------------------------------------------------------------------
def bond_field(cubical: Cubical, steps_apart: np.ndarray) -> tuple[MultiChain, planar.Scalar, planar.Scalar]:
    """The protons' potential across `steps_apart` read at the middle of every cell (`[n_separations] Scalar+` on the cells of each grade), their electrostatic repulsion (`[n_separations] Scalar+`), and the potential at the vertices (`[n_separations] Scalar+[V]`)."""
    charges = proton_charges(cubical, steps_apart)                            # [n_separations, 2] Charge-[V]
    potentials = planar.proton_potentials(cubical, free_vertices(cubical), charges)  # [n_separations, 2] Scalar+[V]
    potential = potentials.sum(axis=1)                                        # [n_separations] Scalar+[V]
    repulsion = (potentials[:, 0] & charges[:, 1]).sites.sum()                # [n_separations] Scalar+
    return at_cell_middles(potential, cubical), repulsion, potential


def bond_problem(cubical: Cubical, separation: float) -> tuple[ChainMap, MultiChain, planar.Scalar]:
    """At one separation the planar Hamiltonian, the protons' potential energy of the electron on the cells (`Scalar+` on the cells of each grade, the well the leapfrog turns each cell by), and the energy floor at the bottom of the well (`[] Scalar+`)."""
    cell_potentials, _, potential = bond_field(cubical, np.array([separation]))
    cell_potential = cell_potentials.map(lambda cells: cells[0])
    floor = mass - charge * potential[0].batch().max()                        # [] Scalar+
    return planar.bond_hamiltonian(cubical, spacing, mass, charge, cell_potential), -charge * cell_potential, floor


def bond_flow(cubical: Cubical) -> tuple[mode_flow.Flowed, int]:
    """The exact modes of the bonding and the antibonding level carried along `separations` from the closest (`mode_flow.flow`), and how many of the modes are those of the bonding level, the first ones."""
    split = ChainMap.parity(cubical.n_elements) * (mv.t * planar.Electron * mv.t.inverse())
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)

    def step_of(electron: MultiChain, cell_potential: MultiChain) -> MultiChain:
        # One step with the protons' potential on the cells `cell_potential`, compiled once for every separation.
        hamiltonian = planar.bond_hamiltonian(cubical, spacing, mass, charge, cell_potential)
        return planar.leapfrog_step(hamiltonian, -charge * cell_potential, split, electron, flow_step)

    def potential_at(separation: float) -> MultiChain:
        return bond_field(cubical, np.array([separation]))[0].map(lambda cells: cells[0])

    first = float(separations[0])
    hamiltonian, _, floor = bond_problem(cubical, first)
    energies, states = planar.bound_levels(hamiltonian, template, floor, n_states)
    levels = planar.levels(energies, level_gap)
    n_carried = len(levels[0]) + len(levels[1])
    # The level spacing sets the flow's band filter and the pull of its heading: from the bonding level to the nearest
    # state above the antibonding one.
    level_spacing = float((energies[n_carried] - energies[levels[0]].mean()).to_array())
    gap = float((energies[n_carried] - energies[n_carried - 1]).to_array())
    # The two levels at the start, made exact modes of the step by rollouts that turn a few times against the nearest
    # state above them; the block holds each mode beside its turn, and the flow carries one field for each.
    _, block, _ = exact_modes.step_modes(
        states.map(lambda chain: chain[:n_carried]), energies[:n_carried], partial(step_of, cell_potential=potential_at(first)), split, mv.sa, flow_step,
        int(np.ceil(n_gap_turns * 2 * np.pi / (flow_step * gap))), n_start_rounds,
    )
    modes = block.map(lambda chain: chain[::2])
    flowed = mode_flow.flow(step_of, potential_at, separations, 0, modes, split, mv.sa, lambda separation: flow_step, lambda separation: level_spacing, flow_settings)
    return flowed, len(levels[0]) // 2


def main() -> None:
    from examples.standard_model.hydrogen_molecule import planar_render
    from examples.util.animation import save_animation, save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    positions = vertex_positions(cubical)                                     # SpacePoint-[V]
    flowed, n_bonding = bond_flow(cubical)
    taken, flow_residuals = flowed.values, flowed.residuals
    _, repulsion, _ = bond_field(cubical, taken)                              # [n_taken] Scalar+
    energies = flowed.energies + repulsion[:, None]                           # [n_taken, k] Scalar+
    # The bounces in the molecule's energy: each mark, at a separation the flow took, raised by the repulsion there.
    bounce_repulsion = np.asarray(repulsion.to_array()).reshape(-1)[np.searchsorted(taken, flowed.bounces[:, 0])]
    bounces = flowed.bounces + np.stack([0 * bounce_repulsion, bounce_repulsion], axis=-1)
    save_figure(planar_render.energies_figure(taken * spacing, energies, n_bonding, bounces, mass), "hydrogen_molecule_planar_energies" + flowed.crash_label)
    requested = np.isin(taken, separations)
    # The state shown for each line: picked from the line's modes at the closest separation, the same combination after.
    shown = staggered.displayed_lines(
        flowed.modes.map(lambda chain: chain[requested]), flowed.energies[requested][0], level_gap, 0,
        mv.sa, staggered.reflection_pullback(cubical, (0, 1)), lambda states: planar_render.blade_readings(states, cubical, 1), cubical, False,
    )                                                                         # [n_requested, n_lines] MultiChain
    save_animation(
        planar_render.flow_frames(cubical, shown, 1, 4),
        "hydrogen_molecule_planar_bond_modes" + flowed.crash_label, flow_frame_ms, forward_then_back=True, stepped=True,
    )

    # The exact modes of the bonding and the antibonding level at the shown separation, solved together, at the step at
    # which the bonding level closes its turn in the animation's steps and at the step at which the antibonding level does.
    split = ChainMap.parity(cubical.n_elements) * (mv.t * planar.Electron * mv.t.inverse())
    hamiltonian, well, floor = bond_problem(cubical, shown_separation)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    shown_energies, shown_states = planar.bound_levels(hamiltonian, template, floor, n_states)
    bonding, antibonding = planar.levels(shown_energies, level_gap)[:2]
    block = shown_states.map(lambda chain: chain[np.concatenate((bonding, antibonding))])
    block_energies = (planar.electron_metric(block) & hamiltonian(block)).select[0]   # [...] Scalar+
    middle = 0.5 * (shown_energies[bonding].mean() + shown_energies[antibonding].mean())   # [] Scalar+
    exact = planar.looping_modes(
        hamiltonian, well, split, block, block_energies, middle,
        n_orbital_frames * n_orbital_substeps, n_filter, n_rounds,
    )
    # The standing state of each of the two lowest levels whose shown components span the most colour with the
    # steadiest brightness, picked from the exact modes of its level.
    orbitals = [
        staggered.displayed_state(modes, mv.sa, lambda copies: planar_render.blade_readings(copies, cubical, 1), cubical, False)
        for _, modes, _, _ in exact
    ]
    # One compiled step serves both orbitals, each at its own step.
    stepped = planar.leapfrog(hamiltonian, well, split)
    steppers = [partial(stepped, step=step) for *_, step in exact]

    drawn: list[tuple[MultiChain, MultiChain]] = []

    def recorded() -> Iterator[tuple[MultiChain, MultiChain]]:
        for pair in zip(*(exact_modes.evolve(orbital, stepped, n_orbital_substeps, n_orbital_frames) for orbital, stepped in zip(orbitals, steppers))):
            drawn.append(pair)
            yield pair

    save_animation(
        planar_render.orbital_frames(cubical, positions, recorded()),
        "hydrogen_molecule_planar_orbitals",
        frame_duration_ms,
        colors=n_animation_colours,
    )
    # The frame that would follow the last, one turn on from the first.
    following = tuple(list(exact_modes.evolve(state, stepped, n_orbital_substeps, 2))[-1] for state, stepped in zip(drawn[-1], steppers))
    runs = [[pair[case] for pair in drawn] + [following[case]] for case in range(2)]
    save_figure(
        planar_render.exact_modes_figure([found for found, *_ in exact], [residuals for _, _, residuals, _ in exact], runs),
        "hydrogen_molecule_planar_exact_modes",
    )
    with np.printoptions(precision=6, suppress=True, linewidth=200):
        print("separations taken", taken, "largest residual of the flow", float(flow_residuals.max().to_array()))
        for note in flowed.notes:
            print("flow:", note)
        print("states of the shown levels", block_energies.to_array().ravel())
        print("exact modes of the shown levels", [found.to_array().ravel() for found, _, _, _ in exact])
        print("steps", [step for *_, step in exact], "largest residuals", [float(residuals.max().to_array()) for _, _, residuals, _ in exact])

    # checks
    # The flow kept every mode an exact mode of the step from the closest separation to the widest.
    assert taken[0] == separations[0] and taken[-1] == separations[-1]
    assert (flow_residuals < flow_settings.residual_limit).all()
    # Every mode carried from the bonding level lies below every mode carried from the antibonding level, at every separation.
    assert (energies[:, :n_bonding].max(axis=1) < energies[:, n_bonding:].min(axis=1)).all()
    # The energy of every bonding mode has an interior minimum, and that of every antibonding mode falls all the way.
    lowest = energies[:, :n_bonding].argmin(axis=0)                           # [n_bonding]
    assert ((lowest > 0) & (lowest < len(taken) - 1)).all()
    assert (energies[1:, n_bonding:] < energies[:-1, n_bonding:]).all()
    # The span of the two shown levels is closed under the quarter turn in the charge plane, which the exact modes need.
    turned = (planar.electron_metric(block.map(lambda chain: chain[:, None])) & (mv.sa * block).map(lambda chain: chain[None, :])).select[0]
    assert ((turned.squared().sum(axis=0) - 1).abs() < 1e-6).all()
    # The exact modes are modes of the step: one step turns each in the plane of its phase and leaves too little else
    # to move a mode visibly over a loop.
    for _, _, residuals, _ in exact:
        assert (residuals < 1e-5).all()
    # Each orbital is a sum of exact modes of one level, whose turn closes over the run: the frame that would follow the
    # last is the first frame again, its colours included, and the animation loops.
    for start, after in zip(drawn[0], following):
        change = after - start
        assert ((planar.electron_metric(change) & change).select[0] / (planar.electron_metric(start) & start).select[0]).square_root() < 1e-2


if __name__ == "__main__":
    main()
