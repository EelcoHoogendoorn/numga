"""This module defines the scenario parameters and entry point for a planar electron in a round well on a periodic cubical torus, carrying the exact modes of its lowest levels along a growing magnetic field and stepping a horizontal dumbbell in the first circling shell.

The modes are carried by `examples.util.mode_flow`, the continuation of `geometric_calculus/discrete/halide/flow.py`: a mode keeps its index from the start on, and each step along the field carries it by its own continuity. The flow starts at the weakest field, where the field has told the levels apart, and goes up to the strongest field and from the start down to none, as `zeeman_axial_2d.py` of the reference walks its start back to no field so that the modes without a field are the field's own.

The dumbbell is a state of the first circling shell, its two levels together, picked from the exact modes of the leapfrog without a field (`planar.beating_modes`), at the step at which the shell's two levels beat once in the run's steps. Without a field it is therefore a sum of exact modes of the step, and its run over one beat closes on itself. It is picked by readouts, as `vwxyt_precession.py` of `geometric_calculus/discrete` picks its precessing dumbbell: for each spin the standing state of that spin, the one with the least flow along the lattice's links, and the dumbbell holds the two picks together. A standing state of one spin can still be a ring, a dumbbell along `x` in one of the lattice's copies of the electron beside one along `y` in another. The reference rules the ring out by asking for a definite reading of right multiplication by `xy`, which picks one of those copies. The pick here leaves the copies free and asks instead for the dumbbell's stretch along `x`, read at the middle of every cell.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial

import numpy as np

from examples.standard_model.fine_structure import planar
from examples.util import exact_modes, mode_flow, staggered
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
# The magnetic flux through the torus in flux quanta, as a field uniform over the whole torus would carry it, and the
# index of the flux at which the falling aligned level meets the anti-aligned pair.
n_fields = 13
fluxes = np.linspace(0.0, 1.32, n_fields)                                     # [n_fields]
still_field_idx = 6
# Where the field's taper ends and how wide it is, in shares of the torus's length from its middle.
taper_edge, taper_width = 0.45, 0.1
# The solve asks for more states than the ground level and the two circling levels hold, so that those three lie whole
# below the highest level it finds.
n_states = 32
# The gap in energy that separates one level from the next. The states of one level lie far closer together than this,
# because they differ only by how the well varies across a cell, and neighbouring levels lie far further apart.
level_gap = 2e-3
# How strongly a pick asks for the least flow along the links, against its spin and its stretch along `x`.
flow_weight, stretch_weight = 1e2, 1.0
# Animation frames over one beat of the shell's two levels without a field, leapfrog steps per frame, and frame delay.
n_frames, n_substeps = 60, 30
frame_duration_ms = 40
# The rollout that makes the exact modes spans `n_gap_turns` turns of the phase between the shell and the nearest solved
# state outside it, over `n_rounds` rounds of filtering and Rayleigh–Ritz (`n_start_rounds` for the flow's start).
n_gap_turns, n_rounds, n_start_rounds = 3.0, 1, 3
# The flow along the field: the flux it starts at, the strongest, where the field holds the levels furthest apart, the
# leapfrog's step, and the settings of the reference's newest runs (`save_even_cavity_2d_sweep.py`) but for the weight
# of the modes' orthonormality. Under a well on the time links the step keeps its inner product only nearly, and its
# exact modes lie apart from orthonormal in it by about 4e-4, so the weight is that of the reference's own Zeeman run in
# a field (`zeeman_axial_2d.py`), low enough that each mode's residual decides.
flow_start = n_fields - 1
flow_step = 0.3
flow_settings = mode_flow.Settings(
    span=8.0, span_limit=32.0, margin=0.1, step_tol=2e-6, passes=8, rounds=8, progress=0.1, patience=1, rank_tol=1e-3, orth=1e-2,
    heading=0.0025, fit_iterations=3000, fit_target=0.01, residual_limit=2e-5, orthogonality_limit=1e-3, coupling_floor=1e-3,
    trend=10.0, trend_floor=1e-4, start_step=0.25, level_tol=1e-4, guard_limit=1e-2,
)
# The flow's animation: one frame for every flux of `fluxes`, forward and back, each shown this long.
flow_frame_ms = 40


def round_well(cubical: Cubical) -> tuple[planar.SpacePoint, MultiChain]:
    """The round well setup supplies vertex positions about the torus centre (`SpacePoint-[V]`) and the well potential (`MultiChain`) evaluated at the unwrapped centres of vertices, edges, and faces."""
    middle = (np.array(cubical.shape) // 2) * spacing
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    positions = smv.vector(cubical.coordinates * spacing - middle).dual().field()   # SpacePoint-[V]
    centres = planar.cell_centres(cubical, positions, box)
    well = MultiChain(*(
        planar.ctx.include_from_algebra(-depth * (-0.5 * (centre.antinorm() / width).squared()).exp())
        for centre in centres
    ))
    return positions, well


def zero_field(cubical: Cubical, positions: planar.SpacePoint, well: MultiChain) -> tuple[planar.Scalar, MultiChain]:
    """The `n_states` bound states nearest `floor` without a field: their energies (`[n_states] Scalar+`, ascending) and states (`[n_states] MultiChain`)."""
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    angles = planar.tapered_field_angles(cubical, positions, spacing, box, fluxes[:1], taper_edge, taper_width)[0]   # [E]
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    return planar.bound_levels(planar.well_hamiltonian(cubical, spacing, mass, well, angles), template, floor, n_states)


def zeeman_flow(
    cubical: Cubical,
    positions: planar.SpacePoint,
    well: MultiChain,
    zero_field_energies: planar.Scalar,
) -> mode_flow.Flowed:
    """The exact modes of the ground level and the two circling levels, carried along `fluxes` from `fluxes[flow_start]` (`mode_flow.flow`). The states carried are as many as those three levels hold without a field (`zero_field_energies`, `[n_states] Scalar+`), each pair of a state and its turn in `sa` one mode."""
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    split = ChainMap.parity(cubical.n_elements) * (mv.t * planar.Electron * mv.t.inverse())
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)

    def step_of(electron: MultiChain, angles: object) -> MultiChain:
        # One step in the field whose edge angles are `angles`, compiled once for every field.
        return planar.leapfrog_step(planar.well_hamiltonian(cubical, spacing, mass, well, angles), well, split, electron, flow_step)

    def angles_at(flux: float) -> object:
        return planar.ctx.xp.asarray(planar.tapered_field_angles(cubical, positions, spacing, box, np.array([flux]), taper_edge, taper_width)[0])   # [E]

    levels = planar.levels(zero_field_energies, level_gap)
    n_carried = sum(len(level) for level in levels[:3])
    # The level spacing sets the flow's band filter and the pull of its heading: from the ground level to the circling ones.
    level_spacing = float((zero_field_energies[levels[1]].mean() - zero_field_energies[levels[0]].mean()).to_array())
    # At the start the Hamiltonian's lowest states, made exact modes of the step by rollouts that turn a few times against
    # the nearest state above them.
    angles = angles_at(float(fluxes[flow_start]))                             # [E]
    energies, electrons = planar.bound_levels(planar.well_hamiltonian(cubical, spacing, mass, well, angles), template, floor, n_states)
    gap = energies[n_carried] - energies[n_carried - 1]                     # [] Scalar+
    found, block, _ = exact_modes.step_modes(
        electrons.map(lambda chain: chain[:n_carried]), energies[:n_carried], partial(step_of, angles=angles), split, mv.sa,
        flow_step, planar.rollout_length(gap, flow_step, n_gap_turns), n_start_rounds,
    )
    # The block holds each mode beside its turn; the flow carries one field for each.
    modes = block.map(lambda chain: chain[::2])
    return mode_flow.flow(step_of, angles_at, fluxes, flow_start, modes, split, mv.sa, lambda flux: flow_step, lambda flux: level_spacing, flow_settings)


def shell_modes(
    hamiltonian: ChainMap,
    well: MultiChain,
    split: ChainMap,
    energies: planar.Scalar,
    electrons: MultiChain,
) -> tuple[planar.Scalar, MultiChain, planar.Scalar, float]:
    """The exact modes of the leapfrog under the zero-field `hamiltonian` for the first circling shell, its two levels together, at the step at which they beat once in the run's `n_frames * n_substeps` steps (`planar.beating_modes`), from the zero-field energies (`[n_states] Scalar+`) and states (`[n_states] MultiChain`) of the sweep: the modes' energies (`[k] Scalar+`), the modes (`[k] MultiChain`), their residuals (`[k] Scalar+`) and the step."""
    against, along = planar.levels(energies, level_gap)[1:3]
    shell = np.concatenate((against, along))
    others = np.setdiff1d(np.arange(n_states), shell)
    middle = 0.5 * (energies[against].mean() + energies[along].mean())        # [] Scalar+
    # How far the nearest solved state outside the shell lies from either of its levels.
    gap = stack([(energies[others] - energies[level].mean()).abs().min() for level in (against, along)]).min()   # [] Scalar+
    return planar.beating_modes(
        hamiltonian, well, split, electrons.map(lambda chain: chain[shell]), energies[shell], middle, gap,
        n_frames * n_substeps, n_gap_turns, n_rounds,
    )


def dumbbell(cubical: Cubical, positions: planar.SpacePoint, star: ChainMap, shell: MultiChain) -> MultiChain:
    """The horizontal dumbbell of the first circling shell (`MultiChain`, of unit norm) is the standing state of spin up beside the standing state of spin down, each picked from the whole span of the shell (`[k] MultiChain`, closed under `sa * state`) with the most stretch along `x`."""
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    centres = planar.cell_centres(cubical, positions, box)
    # A cell's stretch along `x` is `(x ** 2 - y ** 2) / (x ** 2 + y ** 2)` at its middle, softened within a cell of the well's centre.
    stretch = ChainMap.diagonal(tuple(
        planar.ctx.include_from_algebra(
            ((smv.x & centre).squared() - (smv.y & centre).squared()) / (centre.antinorm().squared() + spacing ** 2)
        ) * planar.Electron
        for centre in centres
    ))
    spin = -0.5 * (mv.sa * star)
    up, down = (
        staggered.representative_state(shell, mv.sa, ((spin, sense), (stretch, stretch_weight)), cubical, False, flow_weight)
        for sense in (1.0, -1.0)
    )
    both = up + down
    return both / (planar.electron_metric(both) & both).select[0].square_root()


def main() -> None:
    from examples.standard_model.fine_structure import planar_render, shell_render
    from examples.util.animation import save_animation, save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    positions, well = round_well(cubical)
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    star = planar.hodge_star(cubical, positions, spacing, box)
    zero_energies, zero_electrons = zero_field(cubical, positions, well)
    zero_field_levels = planar.levels(zero_energies, level_gap)

    flowed = zeeman_flow(cubical, positions, well, zero_energies)
    taken, flow_energies, flow_residuals = flowed.values, flowed.energies, flowed.residuals
    flow_spins = planar.spins(star, flowed.modes / (planar.electron_metric(flowed.modes) & flowed.modes).select[0].square_root())   # [n_taken, k] Scalar+
    save_figure(planar_render.flow_figure(taken, flow_energies, flow_spins, flowed.bounces), "fine_structure_planar_zeeman_flow" + flowed.crash_label)
    requested = np.isin(taken, fluxes)
    # The state shown for each line: picked from the line's modes where the flow started, the same combination after.
    start = int(np.flatnonzero(taken[requested] == fluxes[flow_start])[0])
    shown = staggered.displayed_lines(
        flowed.modes.map(lambda chain: chain[requested]), flow_energies[requested][start], level_gap, start,
        mv.sa, planar.magnetic_half_turn(cubical, planar.tapered_field_angles(cubical, positions, spacing, box, np.array([fluxes[flow_start]]), taper_edge, taper_width)[0]),
        lambda states: shell_render.blade_readings(states, cubical, 1), cubical, False,
    )                                                                         # [n_requested, n_lines] MultiChain
    save_animation(
        planar_render.flow_frames(cubical, shown, 4, 4), "fine_structure_planar_zeeman_modes" + flowed.crash_label,
        flow_frame_ms, forward_then_back=True, stepped=True,
    )

    # The dumbbell is stepped without a field and at the field where the aligned level meets the anti-aligned pair.
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    angles = planar.tapered_field_angles(cubical, positions, spacing, box, fluxes[[0, still_field_idx]], taper_edge, taper_width)   # [2, E]
    hamiltonians = tuple(planar.well_hamiltonian(cubical, spacing, mass, well, link_angles) for link_angles in angles)
    split = ChainMap.parity(cubical.n_elements) * (mv.t * planar.Electron * mv.t.inverse())
    shell_energies, shell, residuals, step = shell_modes(hamiltonians[0], well, split, zero_energies, zero_electrons)
    initial = dumbbell(cubical, positions, star, shell)
    steppers = tuple(partial(planar.leapfrog(hamiltonian, well, split), step=step) for hamiltonian in hamiltonians)

    drawn: list[tuple[MultiChain, MultiChain]] = []

    def recorded() -> Iterator[tuple[tuple[MultiChain, MultiChain], ...]]:
        for pair in zip(*(exact_modes.evolve(initial, stepped, n_substeps, n_frames) for stepped in steppers)):
            drawn.append(pair)
            yield tuple(planar.spin_parts(star, state) for state in pair)

    save_animation(planar_render.spin_frames(cubical, positions, recorded()), "fine_structure_planar_precession", frame_duration_ms)
    # The frame that would follow the last, one beat on from the first.
    following = tuple(list(exact_modes.evolve(state, stepped, n_substeps, 2))[-1] for state, stepped in zip(drawn[-1], steppers))
    runs = [[pair[case] for pair in drawn] + [following[case]] for case in range(2)]
    save_figure(planar_render.exact_modes_figure(shell_energies, residuals, runs), "fine_structure_planar_exact_modes")
    with np.printoptions(precision=5, suppress=True, linewidth=200):
        print("zero-field states", np.sort(np.asarray(zero_energies.to_array()).ravel()))
        print("flow: fluxes taken", taken, "largest residual", float(flow_residuals.max().to_array()))
        for note in flowed.notes:
            print("flow:", note)
        print("exact modes of the shell", shell_energies.to_array().ravel(), "at the step", step)
        print("largest residual of the exact modes", float(residuals.max().to_array()))

    # checks
    # The shell's span is closed under the quarter turn in the charge plane, which the exact modes need.
    hamiltonian_shell = zero_electrons.map(lambda chain: chain[np.concatenate(zero_field_levels[1:3])])
    turned = (planar.electron_metric(hamiltonian_shell.map(lambda chain: chain[:, None])) & (mv.sa * hamiltonian_shell).map(lambda chain: chain[None, :])).select[0]
    assert ((turned.squared().sum(axis=0) - 1).abs() < 1e-6).all()
    # The flow kept every mode an exact mode of the step all the way, from no field to the strongest.
    assert taken[0] == fluxes[0] and taken[-1] == fluxes[-1]
    assert (flow_residuals < flow_settings.residual_limit).all()
    # In the weakest field the modes that continue the level circling with its spin spread, whereas those that continue the
    # one circling against it stay together; which modes continue which level is read without a field, by index.
    order = flow_energies[0].argsort()                                        # [k]
    ascending = flow_energies[0, order]                                       # [k] Scalar+
    levels_without_field = np.split(order, np.flatnonzero((ascending[1:] - ascending[:-1]) > level_gap) + 1)
    weakest = int(np.flatnonzero(taken == fluxes[1])[0])
    against, along = (flow_energies[weakest, level] for level in levels_without_field[1:3])   # [...] Scalar+, [...] Scalar+
    assert against.max() - against.min() < 0.1 * (along.max() - along.min())
    # Without a field both spin dumbbells rotate a quarter turn by half the run; in the field the coral one stands still.
    centres = planar.cell_centres(cubical, positions, box)
    stretch = MultiChain(*(planar.ctx.include_from_algebra((smv.x & centre).squared() - (smv.y & centre).squared()) for centre in centres))
    first, halfway = (
        stack([stack([(part.map(lambda cells: (planar.electron_metric(cells) & cells).select[0]) * stretch).sites.sum()
                      for part in planar.spin_parts(star, state)]) for state in drawn[frame]], axis=-1)
        for frame in (0, n_frames // 2)
    )                                                                         # [2, 2] Scalar+ each
    assert (first > 0).all()
    assert (halfway[:, 0] < 0).all()
    assert halfway[1, 1] > 0.8 * first[1, 1]
    # The exact modes are modes of the step: one step turns each in the plane of its phase and leaves too little else to
    # move a mode visibly over the run.
    assert (residuals < 1e-5).all()
    # Without a field the dumbbell is a sum of exact modes whose two levels beat once over the run, so the frame that would
    # follow the last has the first frame's density, and the animation loops.
    start, after = (state.map(lambda cells: (planar.electron_metric(cells) & cells).select[0]) for state in (drawn[0][0], following[0]))
    assert ((after - start).squared().sites.sum() / start.squared().sites.sum()).square_root() < 1e-2


if __name__ == "__main__":
    main()
