"""This module defines the scenario of a planar electron in two round wells of its mass on a periodic cubical torus in a weak magnetic field, and carries the exact modes of its lowest shells along the separation of the wells, as `electron_double_well_2d.py` of `geometric_calculus/discrete/numpy/examples/canonical/` does.

The electron's mass dips below the background in two Gaussian wells, their centres `separation` apart along the long side of a box twice as long as it is wide, and a field of `flux` quanta over the whole box, tapered to nothing at its edge, tells apart states that circle in opposite senses. At a separation of 5 the two wells have merged into one, whose three lowest shells hold 4 + 8 + 12 modes; once the wells are apart these become the two lowest shells of each well, 8 + 16, so the carried set is whole at both ends. The modes are carried by `examples.util.mode_flow`, the continuation of `geometric_calculus/discrete/halide/flow.py`: each keeps its index from the start on and is carried by its own continuity, up to a separation of 32 and from the start down to none.

Running `python -m examples.standard_model.fine_structure.double_well_scenarios` keeps the carried modes where `NUMGA_STATES` names, and draws every level against the separation (`plots/fine_structure_double_well_levels.png`), the same lines coloured by each mode's parity under the half turn about the middle of the box (`plots/fine_structure_double_well_parities.png`), every mode along the separation (`plots/fine_structure_double_well_modes.gif`), and the panels of the lowest levels as the wells pull apart, standing and travelling (`plots/fine_structure_double_well_standing.gif`, `plots/fine_structure_double_well_travelling.gif`), red, green and blue the sizes of three real combinations of a site's components turned from `xt`, `yt` and `sa`; running it with `pictures <name> <flux>` draws them all again from the modes kept under that name, `lines <name>` the lines alone from the states picked for them, and `characters <name>` a chart of each panel line's character.

Running it with `grid <flux>` solves the exact modes of one decoupled lattice copy (`planar.rest_parity == +1`) from scratch at every separation in a field of `<flux>` quanta, split into its two physical parity sectors (`gerade` and `ungerade` under the half turn about the middle of the box), and records the same-parity avoided crossings alongside them; `grid_sweep <margin>` draws from those the level chart of every whole band below a cutoff as the field grows, each line the n-th lowest state of its physical parity so opposite-parity levels cross freely while same-parity levels repel. `slice <separation>` and `field_modes <separation>` draw the lowest lines' states at one separation as the field grows, and `shown_slice <name> <separation>` and `bound_states <name> <separation>` a still of the lowest lines' standing states at one separation.

Running it with `blocks <flux>` carries the modes of the four lowest shells, one more than the pictures show, in a field of `<flux>` quanta, by `examples.util.block_flow` instead: at every separation the flow visits, the exact modes of the six lowest shells are solved from the ground up, and the carried modes continue into them toward their headings, a step halved where it is ambiguous, with a block solved at its middle. It draws the same pictures under names ending in `_blocks`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from examples.standard_model.compactified_mass import numerical as chain_numerical
from examples.standard_model.fine_structure import planar
from examples.standard_model.fine_structure.shell_scenarios import n_filter, n_rounds
from examples.util import block_flow, exact_modes, mode_flow, staggered
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

smv = planar.smv

# The box of the torus, twice as long as it is wide, in the reference's cells, the spacing of the cells it is cut into,
# twice the reference's while the flow is being made robust, and the magnetic flux over its whole face in flux quanta,
# tapered to nothing between `taper_edge - taper_width` and `taper_edge` of each side from the middle.
box_size, spacing = (64.0, 32.0), 2.0
box_shape = tuple(int(side / spacing) for side in box_size)
flux = 2.0
taper_edge, taper_width = 0.45, 0.1
# The electron's mass far from the wells, and the depth and Gaussian width of each well's dip; the level spacing of one
# well, its `omega`, sets the flow's band filter and the pull of its heading. These are the reference's, so that its
# run's record checks this one's.
background_mass, depth, width = 1.2, 0.4, 6.0
omega = float(np.sqrt(depth / ((background_mass - depth) * width ** 2)))
# The separations of the wells' centres, along the box's long side, and the one the flow starts from.
n_separations = 129
separations = np.linspace(0.0, 32.0, n_separations)                           # [n_separations]
separation_start = 20
# The states carried: the three lowest shells of the merged well, each mode a state beside its quarter turn in `sa`.
shell_sizes = (4, 8, 12)
n_states = 2 * sum(shell_sizes)
# The leapfrog's step, `most_courant` cells and at most `stability` over the background mass, and the flow's settings,
# those of the reference's canonical sweep.
most_courant, stability = 0.3, 0.5
flow_step = min(most_courant * spacing, stability / background_mass)
flow_settings = mode_flow.Settings(
    span=8.0, span_limit=32.0, margin=0.1, step_tol=2e-6, passes=8, rounds=8, progress=0.1, patience=1, rank_tol=1e-3, orth=1.0,
    heading=0.0025, fit_iterations=3000, fit_target=0.01, residual_limit=2e-5, orthogonality_limit=1e-3, coupling_floor=1e-3,
    trend=10.0, trend_floor=1e-4, start_step=0.25, level_tol=1e-4, guard_limit=1e-2,
)
# The levels at the start: modes whose energies lie within this many `omega` of each other, as the reference groups them.
level_tol = 1e-4
# The animation: one frame for every separation of the sweep, forward and back, each shown this long, four tiles across.
flow_frame_ms = 40
flow_columns = 4
# Each tile read this many times as finely as the cells: one pixel for each of the reference's cells.
mode_tile_factor = int(spacing)
# The panels: the lowest lines of the level tree, a tile each, `n_panel_columns` tiles across, read `panel_factor` times
# as finely as the vertices, the frames running through the separations.
n_panel_lines, n_panel_columns, panel_factor = 6, 2, 5
# The block flow: the modes it carries, the merged well's four lowest shells of one decoupled copy (`planar.rest_parity == +1`),
# one more than the level charts show, so that the highest shown never trade places with modes the flow does not carry;
# per physical parity sector (`gerade`, `ungerade`), the real states solved at every separation cover all six lowest shells
# (18 gerade levels = 36 real states, 24 ungerade levels = 48 real states, plus margin).
block_shell_sizes = (2, 4, 6, 8)
n_sector_solved = 52
n_solved = 2 * (4 + 8 + 12 + 16 + 20 + 24)
# The block flow: a block of exact modes, solved from scratch, every half a step of the sweep, the walk's frames; the
# start the same as the glide's.
block_separations = separations[::2]                                          # [n_separations // 2 + 1]
block_start = separation_start // 2
block_settings = block_flow.Settings(level_tol=1e-4, least_overlap=0.5, residual_limit=2e-5, coupling_floor=1e-3, trend=10.0, trend_floor=1e-4)
# The level chart swept over the field: the block flows at these fields, in flux quanta, each its own run of `blocks`,
# and the frames of the sweep, every frame between two computed fields read off the straight line between them once
# those lines are checked against the fields they leave out (`field_sweep`).
swept_fluxes = np.arange(0.0, 6.5, 0.5)                                       # [n_fluxes]
# The states shown as the field grows at one separation: as many lines, half of each sector, each frame a computed field
# shown this long.
n_field_lines, field_frame_ms = 8, 300
# Two bounces at neighbouring computed fields are one avoided crossing moving with the field when they lie within this
# of each other, in separation steps and in units of `omega` alike.
bounce_reach = 1.0
# An avoided crossing found by identity: the states compared this many walked separations to either side of it, a
# swap that sudden.
swap_reach = 1
# Two lines meet where their gap is under this, in units of `omega`.
swap_gap = 0.08
# Mutual repulsion acceleration `min(-lower'', +upper'')` in `omega / step^2` below which a close encounter has no
# visible bend and above which its avoided-crossing ring reaches full strength.
bounce_acc_floor = 0.020
bounce_acc_full = 0.070
n_field_frames = 61
# The still of the bound states at one separation: the lowest lines, standing, in tiles `n_still_columns` across of the
# middle `still_window` cells of the box along x and y, read `still_factor` times as finely as the vertices.
n_still_lines, n_still_columns = 6, 2
still_window, still_factor = (20, 12), 8


def double_well_masses(cubical: Cubical, centres: tuple[planar.SpacePoint, ...], separation: float) -> MultiChain:
    """The electron's mass at the middle of every cell (`Scalar+` on the cells of each grade, `centres` the cells' middles): the background, less a Gaussian dip of `depth` and width `width` about each of two places `separation` apart along `x` about the middle of the box."""
    left, right = (smv.vector([sign * 0.5 * separation, 0.0]).dual() for sign in (-1.0, 1.0))   # [] SpacePoint-, [] SpacePoint-
    return MultiChain(*(
        planar.ctx.include_from_algebra(
            background_mass
            - depth * (-0.5 * ((centre - left).antinorm() / width).squared()).exp()
            - depth * (-0.5 * ((centre - right).antinorm() / width).squared()).exp()
        )
        for centre in centres
    ))


def double_well_steps(cubical: Cubical, flux: float) -> tuple[tuple[planar.SpacePoint, ...], np.ndarray, ChainMap, Callable[[MultiChain, tuple], MultiChain]]:
    """The middles of the cells, the coboundary that carries the field of `flux` quanta through the box with every cell held in the frame of its middle (`planar.half_link_coboundary`), the split of the leapfrog, and its step as a function of the electron (`MultiChain`) and of the masses on the cells and the step's size together. The mass well has no potential on the time links, so the leapfrog's rotors there are none."""
    middle = (np.array(cubical.shape) // 2) * spacing
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    positions = smv.vector(cubical.coordinates * spacing - middle).dual().field()   # SpacePoint-[V]
    angles = planar.tapered_field_angles(cubical, positions, spacing, box, np.array([flux]), taper_edge, taper_width)[0]   # [E]
    # Each cell held in the frame of its middle, so that the half turn about the middle of the box is exact in the field.
    covariant = planar.half_link_coboundary(cubical, angles)
    split = ChainMap.parity(cubical.n_elements) * (planar.mv.t * planar.Electron * planar.mv.t.inverse())
    no_well = MultiChain(*(planar.mv.scalar(np.zeros((count, 1))).field() for count in cubical.n_elements))

    def step_of(electron: MultiChain, parameter: tuple) -> MultiChain:
        # One step of the wells whose masses on the cells and step are `parameter`, compiled once for every value of both.
        masses, step = parameter
        return planar.leapfrog_step(planar.mass_well_hamiltonian(cubical, spacing, masses, covariant), no_well, split, electron, step)

    return planar.cell_centres(cubical, positions, box), covariant, split, step_of


def double_well_flow(cubical: Cubical) -> tuple[mode_flow.Flowed, planar.Scalar]:
    """The exact modes of the merged well's three lowest shells carried along `separations` from `separations[separation_start]` (`mode_flow.flow`), and their energies above the background mass in units of `omega` (`[n_taken, k] Scalar+`)."""
    centres, covariant, split, step_of = double_well_steps(cubical, flux)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)

    def parameter_at(separation: float) -> tuple:
        return double_well_masses(cubical, centres, separation), planar.ctx.xp.asarray(flow_step)

    first = float(separations[separation_start])
    masses = double_well_masses(cubical, centres, first)
    # No state lies below the lowest mass, so the states nearest it are the lowest of the wells; made exact modes of the
    # step by filtered rollouts and Rayleigh–Ritz, each pair of a state and its turn in `sa` one mode.
    lowest = min(float(cells.batch().min().to_array()) for cells in masses)
    energies, states = chain_numerical.chain_eigsh(planar.mass_well_hamiltonian(cubical, spacing, masses, covariant), template, n_states, lowest)
    _, block, _ = exact_modes.step_modes(
        states, energies, partial(step_of, parameter=parameter_at(first)), split, planar.mv.sa, flow_step, n_filter, n_rounds,
    )
    flowed = mode_flow.flow(step_of, parameter_at, separations, separation_start, block, split, planar.mv.sa, lambda separation: flow_step, lambda separation: omega, flow_settings)
    return flowed, (flowed.energies - background_mass) / omega


def rest_parity_map(cubical: Cubical) -> ChainMap:
    """The electron's internal parity (`planar.rest_parity`) applied across every cell grade of `cubical`: commutes
    identically with the Hamiltonian and separates the staggered lattice's two decoupled identical copies (`+1` on
    vertices and faces, `-1` on edges)."""
    return ChainMap.identity(cubical.n_elements) * planar.rest_parity


def sector_bases(cubical: Cubical, template: MultiChain) -> dict[float, object]:
    """Exact sparse orthonormal bases (`[dof, dof_sector]` CSC matrices) for the `gerade` (`+1.0`) and `ungerade`
    (`-1.0`) physical parity sectors of the single `planar.rest_parity == +1` copy on `cubical`."""
    from scipy.sparse import csc_matrix, hstack

    rest = chain_numerical._chainmap_to_csc(rest_parity_map(cubical), template).astype(np.float64)
    turn = chain_numerical._chainmap_to_csc(staggered.reflection_pullback(cubical, (0, 1)), template).astype(np.float64)
    identity = csc_matrix(np.eye(rest.shape[0]))
    bases = {}
    for parity in (1.0, -1.0):
        projector = (0.25 * (identity + rest) @ (identity + parity * turn)).tocsc()
        seen: set[int] = set()
        columns = []
        for column in range(projector.shape[1]):
            entry = projector.getcol(column)
            if entry.nnz == 0 or int(entry.indices[0]) in seen:
                continue
            seen.update(entry.indices.tolist())
            columns.append(entry / np.sqrt(float((entry.data ** 2).sum())))
        bases[parity] = hstack(columns, format="csc")
    return bases


def physical_parities(cubical: Cubical, template: MultiChain, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The copy sign (`planar.rest_parity`, `+1` on vertices/faces and `-1` on edges) and physical orbital parity
    (`half_turn * sign(copy_sign)`, `+1` gerade and `-1` ungerade on either copy) of packed mode rows (`[m, dof]`)."""
    xp = planar.ctx.xp
    states = template.unpack(xp.asarray(flat))
    half_turn = staggered.reflection_pullback(cubical, (0, 1))
    mirrored = np.asarray(half_turn(states).pack(), dtype=np.float64)
    rest = np.asarray(rest_parity_map(cubical)(states).pack(), dtype=np.float64)
    rows = flat.astype(np.float64)
    norms = (rows * rows).sum(axis=-1)
    copy_values = (rows * rest).sum(axis=-1) / norms                          # [m]
    turn_values = (rows * mirrored).sum(axis=-1) / norms                      # [m]
    return copy_values, turn_values * np.sign(copy_values)


def block_double_well(cubical: Cubical, flux: float) -> tuple[mode_flow.Flowed, planar.Scalar]:
    """The exact modes of the merged well's four lowest shells of the `planar.rest_parity == +1` copy carried along
    `block_separations` from `block_start` through blocks of the six lowest shells (`block_flow.flow`), each parity
    sector solved from scratch, and their energies above the background mass in units of `omega` (`[n_taken, k] Scalar+`)."""
    from scipy.sparse.linalg import eigsh

    centres, covariant, split, step_of = double_well_steps(cubical, flux)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    bases = sector_bases(cubical, template)

    def parameter_at(separation: float) -> tuple:
        return double_well_masses(cubical, centres, separation), planar.ctx.xp.asarray(flow_step)

    # One solver of exact modes for every separation, its step compiled once.
    solve = exact_modes.mode_solver(step_of, split, planar.mv.sa, flow_step)

    def solved_at(separation: float) -> tuple[planar.Scalar, MultiChain]:
        # Solve gerade (+1) and ungerade (-1) of the single copy separately, drop each top incomplete degenerate set,
        # polish each sector to exact leapfrog modes, and merge in ascending order of energy.
        began = time.perf_counter()
        masses = double_well_masses(cubical, centres, separation)
        lowest = min(float(cells.batch().min().to_array()) for cells in masses)
        hamiltonian = chain_numerical._chainmap_to_csc(planar.mass_well_hamiltonian(cubical, spacing, masses, covariant), template).astype(np.float64)
        sector_energies, sector_modes = [], []
        for parity, basis in bases.items():
            v0 = np.random.default_rng(0).standard_normal(basis.shape[1])
            values, vectors = eigsh(basis.T @ hamiltonian @ basis, k=n_sector_solved, sigma=lowest, which="LM", v0=v0)
            order = np.argsort(values)
            values, vectors = values[order], vectors[:, order]
            whole = np.concatenate(block_flow.degenerate_sets(values, block_settings.level_tol * omega)[:-1])
            packed = (basis @ vectors[:, whole]).T
            exact, modes, _ = solve(
                template.unpack(xp.asarray(packed, dtype=xp.float32)),
                planar.mv.scalar(xp.asarray(values[whole, None], dtype=xp.float32)),
                parameter_at(separation), n_filter, n_rounds,
            )
            sector_energies.append(np.asarray(exact.to_array()).ravel())
            sector_modes.append(np.asarray(modes.pack()))
        solved = time.perf_counter()
        all_energies = np.concatenate(sector_energies)                        # [2 K]
        all_modes = np.concatenate(sector_modes, axis=0)                      # [2 K, dof]
        # Sort by pair energy so every mode stays beside its quarter turn `sa * mode`.
        pair_order = np.argsort(all_energies[::2])
        interleaved = np.stack([2 * pair_order, 2 * pair_order + 1], axis=1).ravel()
        print(f"   {separation:.4f}: sector solve + exact modes in {solved - began:.1f} s", flush=True)
        return planar.mv.scalar(xp.asarray(all_energies[interleaved, None], dtype=xp.float32)), template.unpack(xp.asarray(all_modes[interleaved], dtype=xp.float32))

    flowed = block_flow.flow(
        solved_at, block_separations, block_start, sum(block_shell_sizes), template, step_of, parameter_at, split, planar.mv.sa,
        staggered.reflection_pullback(cubical, (0, 1)),
        lambda separation: flow_step, lambda separation: omega, block_settings,
    )
    return flowed, (flowed.energies - background_mass) / omega


def drawn(cubical: Cubical, flowed: mode_flow.Flowed, levels: planar.Scalar, name: str, flux: float) -> None:
    """Keeps the carried modes under `name` where `NUMGA_STATES` names, on the machine that ran the flow, and draws every picture of them (`pictures`)."""
    np.savez(
        Path(os.environ["NUMGA_STATES"]) / f"{name}.npz",
        values=flowed.values, energies=np.asarray(flowed.energies.to_array()), residuals=np.asarray(flowed.residuals.to_array()),
        modes=np.asarray(flowed.modes.pack()), bounces=flowed.bounces, notes=np.array(flowed.notes, dtype=object),
        crash_label=flowed.crash_label,
    )
    for note in flowed.notes:
        print("flow:", note)
    pictures(name, flux)


def pictures(name: str, flux: float) -> None:
    """Draws, from the modes a flow kept under `name` (`NUMGA_STATES`), every level against the separation, every mode's line coloured by its parity under the half turn about the middle of the box, and the lines as the wells pull apart: every line small, and the `n_panel_lines` lowest larger, standing and travelling. Each line shows the state picked for it where the flow started, the same coefficients on the same carried modes at every separation (`staggered.displayed_lines`); the frames are the separations, not time."""
    from examples.standard_model.fine_structure import planar_render, shell_render
    from examples.util.animation import save_figure

    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"{name}.npz", allow_pickle=True)
    taken, label, rows = stored["values"], str(stored["crash_label"]), stored["modes"]   # [n_taken], [n_taken, k, dof]
    above = (stored["energies"].reshape(len(taken), -1) - background_mass) / omega   # [n_taken, k]
    levels = planar.mv.scalar(above[..., None])                               # [n_taken, k] Scalar+
    # Keep the single `planar.rest_parity > 0` copy when a stored flow holds both copies, so every shell holds `2 * n`
    # distinct physical levels and every tile shows the vertices-and-faces copy whose half-turn sign is physical parity.
    flat = rows.reshape(-1, rows.shape[-1])                                   # [n_taken * k, dof]
    copy_values, parity_values = physical_parities(cubical, template, flat)
    copy_signs = copy_values.reshape(rows.shape[:2])                          # [n_taken, k]
    parities = parity_values.reshape(rows.shape[:2])                          # [n_taken, k]
    start_index = int(np.argmin(np.abs(taken - separations[separation_start])))
    single_copy = copy_signs[start_index] > 0                                 # [k]
    if single_copy.any() and not single_copy.all():
        rows, above, parities = rows[:, single_copy], above[:, single_copy], parities[:, single_copy]
        levels = planar.mv.scalar(above[..., None])
    at_start = above[start_index]                                             # [k]
    # The levels at the start, as sets of modes within `level_tol` of each other, and the merged well's shells as sets of
    # levels, the shell `n` holding the next `2 * n` physical modes in ascending order.
    order_start = np.argsort(at_start)
    start_levels = np.split(order_start, np.flatnonzero(np.diff(at_start[order_start]) > level_tol) + 1)
    ends = np.cumsum(2 * np.arange(1, len(at_start) + 1))
    shell_of_level = np.searchsorted(ends, [int(np.flatnonzero(order_start == level[0])[0]) for level in start_levels], side="right")
    shells = [np.flatnonzero(shell_of_level == shell) for shell in range(len(ends))]
    bounces = np.stack([stored["bounces"][:, 0], (stored["bounces"][:, 1] - background_mass) / omega], axis=-1).reshape(-1, 2)
    save_figure(planar_render.level_tree_figure(taken, levels, start_levels, shells, bounces, "separation of the wells, in steps"), f"{name}_levels" + label)
    save_figure(planar_render.parity_tree_figure(taken, levels, parities, bounces, "separation of the wells, in steps"), f"{name}_parities" + label)
    # The walk shows every other separation of the sweep, the halved steps between them left out.
    requested = np.isin(taken, separations[::2])
    start = int(np.argmin(np.abs(taken[requested] - separations[separation_start])))
    # The state shown for each line, picked for the most colour in the sizes of the `xt`, `yt` and `sa` components, the
    # readout the colouring turns from; kept beside the modes so that the pictures are drawn again without picking.
    half_turn = staggered.reflection_pullback(cubical, (0, 1))
    modes_at = template.unpack(xp.asarray(rows[requested]))
    readings = lambda states: shell_render.blade_readings(states, cubical, 1)[:, :, None]
    shown = {
        f"{kind}_components": staggered.displayed_lines(modes_at, levels[requested][start], level_tol, start, planar.mv.sa, half_turn, readings, cubical, travelling)
        for travelling, kind in ((False, "standing"), (True, "travelling"))
    }                                                                         # [n_requested, n_lines] MultiChain each
    np.savez(Path(os.environ["NUMGA_STATES"]) / f"{name}_shown.npz", crash_label=label, **{kind: np.asarray(lines.pack()) for kind, lines in shown.items()})
    line_pictures(name)


def line_pictures(name: str) -> None:
    """Draws the lines a flow kept under `name` shows (`pictures` keeps them in `NUMGA_STATES`), each the state picked
    for the most colour in the sizes of the field's own `xt`, `yt` and `sa` components: every line small, and the
    `n_panel_lines` lowest larger, standing and travelling, red, green and blue the sizes of three real combinations
    of all of a site's components turned from those three, one choice for every tile (`planar_render.flow_frames`)."""
    from examples.standard_model.fine_structure import planar_render
    from examples.util.animation import save_animation

    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"{name}_shown.npz", allow_pickle=True)
    label = str(stored["crash_label"])
    shown = {kind: template.unpack(xp.asarray(stored[f"{kind}_components"])) for kind in ("standing", "travelling")}   # [n_requested, n_lines] MultiChain each
    save_animation(planar_render.flow_frames(cubical, shown["standing"], mode_tile_factor, flow_columns), f"{name}_modes" + label, flow_frame_ms, forward_then_back=True, stepped=True)
    for kind, lines in shown.items():
        panels = lines.map(lambda chain: chain[:, :n_panel_lines])            # [n_requested, n_panel_lines] MultiChain
        save_animation(planar_render.flow_frames(cubical, panels, panel_factor, n_panel_columns), f"{name}_{kind}" + label, flow_frame_ms, forward_then_back=True, stepped=True)


def line_characters(name: str) -> None:
    """Charts the character of the `n_panel_lines` lowest lines a flow kept under `name` shows (`pictures` keeps them in
    `NUMGA_STATES`), standing and travelling, a chart a tile laid out as the panels are
    (`planar_render.line_character_figure`): against the separation, how the shown state's density sits on the kinds
    of cell and its spin, titled by how many carried modes share the line's level at the start and the state's parity
    under the half turn about the middle of the box."""
    from examples.standard_model.fine_structure import planar_render
    from examples.util.animation import save_figure

    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    flowed = np.load(Path(os.environ["NUMGA_STATES"]) / f"{name}.npz", allow_pickle=True)
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"{name}_shown.npz", allow_pickle=True)
    label = str(stored["crash_label"])
    taken = flowed["values"]                                                  # [n_taken]
    requested = np.isin(taken, separations[::2])
    # The lines as `staggered.displayed_lines` makes them: the carried modes of the single `rest_parity > 0` copy
    # within `level_tol` of each other at the start, each mode a state whose quarter turn in `sa` is the same mode.
    start_index = int(np.argmin(np.abs(taken - separations[separation_start])))
    start_rows = flowed["modes"][start_index]
    copy_values, _ = physical_parities(cubical, template, start_rows)
    single_copy = copy_values > 0 if (copy_values > 0).any() and (copy_values < 0).any() else np.ones(len(copy_values), dtype=bool)
    at_start = ((flowed["energies"].reshape(len(taken), -1) - background_mass) / omega)[start_index, single_copy]
    order = np.argsort(at_start)
    multiplicities = [len(line) for line in np.split(order, np.flatnonzero(np.diff(at_start[order]) > level_tol) + 1)]
    for kind in ("standing", "travelling"):
        rows = stored[f"{kind}_components"][:, :n_panel_lines]                # [n_requested, n_panel_lines, dof]
        flat = rows.reshape(-1, rows.shape[-1])                               # [n_requested * n_panel_lines, dof]
        _, parity_values = physical_parities(cubical, template, flat)
        parities = parity_values.reshape(rows.shape[:2])                      # [n_requested, n_panel_lines]
        lines = template.unpack(xp.asarray(rows))                             # [n_requested, n_panel_lines] MultiChain
        save_figure(
            planar_render.line_character_figure(taken[requested], lines, cubical, parities, multiplicities, n_panel_columns, "separation of the wells, in steps"),
            f"{name}_{kind}_characters" + label,
        )



def detect_swaps(
    cubical: Cubical,
    template: MultiChain,
    walked: np.ndarray,
    sector_energies: dict[float, np.ndarray],
    sector_modes: dict[float, np.ndarray],
    flux: float,
) -> np.ndarray:
    """Finds same-parity avoided crossings (`[n_swaps, 5]`: `(flux, separation, energy, parity, line)`) directly on
    each physical parity sector's ascending exact modes (`sector_energies[p]` `[n_walked, m]`, `sector_modes[p]`
    `[n_walked, m, dof]`). At zero field, where reflection across the wells' axis (`mirror_y`) is also exact,
    opposite-mirror (`σ × π`) crossings are exact allowed crossings and skipped."""
    xp = planar.ctx.xp
    mirror_y = staggered.reflection_pullback(cubical, (1,)) if flux == 0.0 else None
    found = []
    for parity in (1.0, -1.0):
        energies = sector_energies[parity]                                    # [n_walked, m]
        rows = sector_modes[parity].astype(np.float64)                        # [n_walked, m, dof]
        n_walked, n_lines, dof = rows.shape
        turned = np.asarray(
            (planar.mv.sa * template.unpack(xp.asarray(rows.reshape(-1, dof), dtype=sector_modes[parity].dtype))).pack(),
            dtype=np.float64,
        ).reshape(rows.shape)
        if mirror_y is not None:
            reflected = np.asarray(
                mirror_y(template.unpack(xp.asarray(rows.reshape(-1, dof), dtype=sector_modes[parity].dtype))).pack(),
                dtype=np.float64,
            ).reshape(rows.shape)
            mirror_values = (rows * reflected).sum(axis=-1) / (rows * rows).sum(axis=-1)   # [n_walked, m]
        else:
            mirror_values = None

        def level_span(at: int, line: int) -> np.ndarray:
            partners = np.flatnonzero(np.abs(energies[at] - energies[at, line]) < level_tol)
            return np.concatenate([rows[at, partners], turned[at, partners]])

        def held(state: np.ndarray, span: np.ndarray) -> float:
            coefficients = np.linalg.lstsq(span.T, state, rcond=None)[0]
            return float(np.linalg.norm(span.T @ coefficients) ** 2)

        for line in range(n_lines - 1):
            lower, upper = energies[:, line], energies[:, line + 1]
            gaps = upper - lower
            swapping = np.zeros(n_walked, dtype=bool)
            for at in range(swap_reach, n_walked - swap_reach):
                before, after = at - swap_reach, at + swap_reach
                meeting = gaps[at] <= gaps[at - 1] and gaps[at] <= gaps[at + 1] and gaps[at] < swap_gap
                bending = lower[at - 1] - 2 * lower[at] + lower[at + 1] < 0 < upper[at - 1] - 2 * upper[at] + upper[at + 1]
                if not (meeting and bending):
                    continue
                lower_after, upper_after = level_span(after, line), level_span(after, line + 1)
                if lower_after.shape == upper_after.shape and np.allclose(lower_after, upper_after):
                    continue                                                  # (one degenerate level, not two lines)
                if mirror_values is not None:
                    # At zero field, mirror_y commutes with H: σ (+1) and π (-1) cross cleanly without avoiding.
                    lo_partners = np.flatnonzero(np.abs(energies[before] - energies[before, line]) < level_tol)
                    hi_partners = np.flatnonzero(np.abs(energies[before] - energies[before, line + 1]) < level_tol)
                    if abs(float(mirror_values[before, lo_partners].mean()) - float(mirror_values[before, hi_partners].mean())) > 1.0:
                        continue
                lower_state, upper_state = rows[before, line], rows[before, line + 1]
                lower_state, upper_state = lower_state / np.linalg.norm(lower_state), upper_state / np.linalg.norm(upper_state)
                swapping[at] = (
                    held(lower_state, upper_after) > held(lower_state, lower_after)
                    and held(upper_state, lower_after) > held(upper_state, upper_after)
                )
            runs = np.split(np.flatnonzero(swapping), np.flatnonzero(np.diff(np.flatnonzero(swapping)) > 1) + 1)
            for run in runs:
                if len(run) == 0:
                    continue
                closest = run[np.argmin(gaps[run])]
                middle = 0.5 * (energies[closest, line] + energies[closest, line + 1])
                found.append((flux, walked[closest], middle, parity, line))
    return np.array(found, dtype=np.float64).reshape(-1, 5)


def level_grid(name: str, flux: float, walked: np.ndarray) -> None:
    """Solves, at every separation `walked` in a field of `flux` quanta, the exact single-copy (`planar.rest_parity == +1`)
    modes of the merged well's six lowest shells from scratch, each physical parity sector (`+1` gerade, `-1` ungerade)
    projected and solved independently, and keeps in `NUMGA_STATES` (`<name>_flux_<flux>.npz`) their energies above the
    mass in units of `omega`, their physical parities, and the same-parity avoided crossings detected directly on those
    modes (`grid_sweep`)."""
    from scipy.sparse.linalg import eigsh

    cubical = Cubical.torus(box_shape)
    centres, covariant, split, step_of = double_well_steps(cubical, flux)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    bases = sector_bases(cubical, template)
    # One solver of exact modes for every separation, its step compiled once.
    solve = exact_modes.mode_solver(step_of, split, planar.mv.sa, flow_step)
    by_parity_energies: dict[float, list[np.ndarray]] = {1.0: [], -1.0: []}
    by_parity_modes: dict[float, list[np.ndarray]] = {1.0: [], -1.0: []}
    for separation in walked:
        began = time.perf_counter()
        masses = double_well_masses(cubical, centres, separation)
        lowest = min(float(cells.batch().min().to_array()) for cells in masses)
        hamiltonian = chain_numerical._chainmap_to_csc(planar.mass_well_hamiltonian(cubical, spacing, masses, covariant), template).astype(np.float64)
        for parity, basis in bases.items():
            v0 = np.random.default_rng(0).standard_normal(basis.shape[1])
            values, vectors = eigsh(basis.T @ hamiltonian @ basis, k=n_sector_solved, sigma=lowest, which="LM", v0=v0)
            order = np.argsort(values)
            values, vectors = values[order], vectors[:, order]
            whole = np.concatenate(block_flow.degenerate_sets(values, block_settings.level_tol * omega)[:-1])
            packed = (basis @ vectors[:, whole]).T
            exact, modes, _ = solve(
                template.unpack(xp.asarray(packed, dtype=xp.float32)),
                planar.mv.scalar(xp.asarray(values[whole, None], dtype=xp.float32)),
                (masses, xp.asarray(flow_step)), n_filter, n_rounds,
            )
            by_parity_energies[parity].append((np.asarray(exact.to_array()).ravel()[::2] - background_mass) / omega)
            by_parity_modes[parity].append(np.asarray(modes.map(lambda chain: chain[::2]).pack()))
        print(
            f"   {separation:.4f}: {len(by_parity_energies[1.0][-1])} gerade, {len(by_parity_energies[-1.0][-1])} ungerade, in {time.perf_counter() - began:.1f} s",
            flush=True,
        )
    trimmed_energies = {
        parity: np.stack([row[:min(len(r) for r in rows)] for row in rows])
        for parity, rows in by_parity_energies.items()
    }
    trimmed_modes = {
        parity: np.stack([row[:trimmed_energies[parity].shape[1]] for row in rows])
        for parity, rows in by_parity_modes.items()
    }
    swaps = detect_swaps(cubical, template, walked, trimmed_energies, trimmed_modes, flux)
    print(f"   {flux:g} quanta: {len(swaps)} same-parity avoided crossings", flush=True)
    # Merge both physical parity sectors in ascending energy order at each separation.
    merged_energies = np.concatenate([trimmed_energies[1.0], trimmed_energies[-1.0]], axis=1)
    merged_sectors = np.concatenate([
        np.ones_like(trimmed_energies[1.0]), -np.ones_like(trimmed_energies[-1.0]),
    ], axis=1)
    order = np.argsort(merged_energies, axis=1)
    np.savez(
        Path(os.environ["NUMGA_STATES"]) / f"{name}_flux_{flux:g}.npz",
        separations=walked,
        energies=np.take_along_axis(merged_energies, order, axis=1),
        sectors=np.take_along_axis(merged_sectors, order, axis=1),
        swaps=swaps,
    )


def character_swaps() -> None:
    """Recomputes avoided crossings from the stored block flows (`blocks <flux>` in `NUMGA_STATES`) on the single
    `planar.rest_parity > 0` copy split by physical parity (`gerade` / `ungerade`), saving
    `fine_structure_double_well_swaps.npz`."""
    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    found = []
    for flux in swept_fluxes:
        flow = np.load(Path(os.environ["NUMGA_STATES"]) / f"fine_structure_double_well_blocks_flux_{flux:g}.npz", allow_pickle=True)
        kept = np.isin(flow["values"], block_separations)
        walked_separations = flow["values"][kept]                             # [n_walked]
        rows = flow["modes"][kept]                                            # [n_walked, k, dof]
        energies = ((flow["energies"].reshape(len(flow["values"]), -1) - background_mass) / omega)[kept]   # [n_walked, k]
        start = int(np.argmin(np.abs(walked_separations - separations[separation_start])))
        copy_values, parity_values = physical_parities(cubical, template, rows[start])
        single = copy_values > 0 if (copy_values > 0).any() and (copy_values < 0).any() else np.ones(len(copy_values), dtype=bool)
        parities = np.sign(parity_values)
        sector_energies, sector_modes = {}, {}
        for parity in (1.0, -1.0):
            members = np.flatnonzero(single & (parities == parity))
            order = members[np.argsort(energies[:, members], axis=1)]         # [n_walked, m]
            sector_energies[parity] = np.take_along_axis(energies, order, axis=1)
            sector_modes[parity] = np.take_along_axis(rows, order[..., None], axis=1)
        swaps = detect_swaps(cubical, template, walked_separations, sector_energies, sector_modes, flux)
        found.append(swaps)
        print(f"   {flux:g} quanta: {len(swaps)} same-parity avoided crossings", flush=True)
    np.savez(Path(os.environ["NUMGA_STATES"]) / "fine_structure_double_well_swaps.npz", swaps=np.concatenate(found, axis=0) if found else np.zeros((0, 5)))


def grid_sweep(name: str, separation_window: tuple[float, float], flux_window: tuple[float, float], margin: float) -> None:
    """Draws the level chart of every whole band below a cutoff from the single-copy (`planar.rest_parity == +1`)
    states `level_grid` solved at `swept_fluxes` within `flux_window` (`NUMGA_STATES`), over `separation_window`, as
    the field grows: at every separation and field each line is the n-th lowest state of its physical parity (`+1`
    gerade, `-1` ungerade), so opposite-parity lines cross freely while same-parity lines repel. Each line is coloured
    by the merged-well shell it starts in without a field (cool blue/green for gerade shells 1 and 3, warm orange/red
    for ungerade shells 2 and 4), shaded by its order there. Same-parity avoided crossings found directly on those
    modes (`level_grid`) are ringed thin and faint."""
    from examples.standard_model.fine_structure import planar_render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    fluxes = swept_fluxes[(swept_fluxes >= flux_window[0]) & (swept_fluxes <= flux_window[1])]   # [n_fluxes]
    stored = [np.load(Path(os.environ["NUMGA_STATES"]) / f"fine_structure_double_well_grid_flux_{flux:g}.npz") for flux in fluxes]
    inside = (stored[0]["separations"] >= separation_window[0]) & (stored[0]["separations"] <= separation_window[1])
    grid_separations = stored[0]["separations"][inside]                       # [n_walked]
    signs = (1.0, -1.0)
    # Each physical parity sector's states in ascending order, truncated to the fewest solved for that sector anywhere.
    per_sector = []
    cutoffs = []
    for sign in signs:
        count = min(int((grid["sectors"][inside] == sign).sum(axis=1).min()) for grid in stored)
        sector_e = np.stack([
            np.sort(np.where(grid["sectors"][inside] == sign, grid["energies"][inside], np.inf), axis=1)[:, :count]
            for grid in stored
        ])                                                                    # [n_fluxes, n_walked, count]
        cutoffs.append(float(sector_e[:, :, -1].min()))
        per_sector.append(sector_e)
    cutoff = min(cutoffs)
    lines = np.concatenate(per_sector, axis=2)                                # [n_fluxes, n_walked, n_lines]
    kinds = np.repeat(np.arange(len(signs)), [block.shape[2] for block in per_sector])   # [n_lines]
    # Whole lines only: those at least `margin` below the cutoff everywhere.
    whole = (lines <= cutoff - margin).all(axis=(0, 1))                       # [n_lines]
    lines, kinds = lines[..., whole], kinds[whole]
    # Each line's band: the merged well's shell it starts in without a field, the shell `n` holding the next `2 * n`
    # physical states in ascending order (2 gerade, 4 ungerade, 6 gerade, 8 ungerade, ...); keep the complete bands up
    # to `len(block_shell_sizes)`.
    ranks = np.argsort(np.argsort(lines[0, 0]))                               # [n_lines]
    ends = np.cumsum(2 * np.arange(1, len(ranks) + 1))
    groups = np.searchsorted(ends, ranks, side="right")                       # [n_lines]
    complete = (np.bincount(groups)[groups] == 2 * (groups + 1)) & (groups < len(block_shell_sizes))   # [n_lines]
    lines, kinds, ranks, groups = lines[..., complete], kinds[complete], ranks[complete], groups[complete]
    starts = np.concatenate([[0], ends])[groups]
    shades = (ranks - starts) / np.maximum(2 * (groups + 1) - 1, 1)           # [n_lines], 0 to 1 within the band
    limits = (float(lines.min()), float(lines.max()))
    label = "separation of the wells, in steps"
    # The check: every other field read off the straight line between its neighbours, against what was computed there.
    left_out = np.arange(1, len(fluxes) - 1, 2)
    misses = np.abs(0.5 * (lines[left_out - 1] + lines[left_out + 1]) - lines[left_out]).max(axis=-1)   # [n_left_out, n_walked]
    save_figure(planar_render.interpolation_figure(grid_separations, fluxes[left_out], misses, limits, label), f"{name}_field_interpolation")
    places = np.round(np.linspace(0, len(grid_separations) - 1, 3)).astype(int)
    save_figure(
        planar_render.field_fan_figure(fluxes, np.moveaxis(lines[:, places], 1, 0), grid_separations[places], groups, shades),
        f"{name}_field_fans",
    )
    frame_fields = np.linspace(fluxes[0], fluxes[-1], n_field_frames)         # [n_field_frames]
    below = np.clip(np.searchsorted(fluxes, frame_fields, side="right") - 1, 0, len(fluxes) - 2)
    weights = (frame_fields - fluxes[below]) / (fluxes[below + 1] - fluxes[below])   # [n_field_frames]
    frames = (1 - weights)[:, None, None] * lines[below] + weights[:, None, None] * lines[below + 1]   # [n_field_frames, n_walked, n_lines]
    # Same-parity avoided crossings from `level_grid` (or fallback file), restricted to the drawn bands and window.
    if all("swaps" in grid for grid in stored):
        all_swaps = np.concatenate([grid["swaps"].reshape(-1, 5) for grid in stored], axis=0)
    else:
        all_swaps = np.load(Path(os.environ["NUMGA_STATES"]) / "fine_structure_double_well_swaps.npz")["swaps"].reshape(-1, 5)
    sector_lines = {sign: np.flatnonzero(kinds == kind) for kind, sign in enumerate(signs)}
    at_field = []
    for flux in fluxes:
        rows_f = all_swaps[all_swaps[:, 0] == flux, 1:]                       # [n_at_field, 4]: sep, E, parity, line
        in_window = (rows_f[:, 0] >= separation_window[0]) & (rows_f[:, 0] <= separation_window[1])
        in_bands = np.array([int(row[3]) + 1 < len(sector_lines[float(row[2])]) for row in rows_f], dtype=bool)
        at_field.append(rows_f[in_window & in_bands])
    def bounce_place(frame: np.ndarray, separation: float, sign: float, line: int, fade: float) -> tuple[float, float, float] | None:
        members = sector_lines[sign]
        if line + 1 >= len(members):
            return None
        lower, upper = members[int(line)], members[int(line) + 1]
        near = np.flatnonzero(np.abs(grid_separations - separation) <= bounce_reach)
        gaps = frame[:, upper] - frame[:, lower]                              # [n_walked]
        middles = 0.5 * (frame[:, upper] + frame[:, lower])
        closest = int(np.clip(near[np.argmin(gaps[near])], 1, len(gaps) - 2))
        step = grid_separations[closest + 1] - grid_separations[closest]
        # Mutual opposite-sign acceleration: large only when both lines genuinely bend away from each other.
        acc_lower = -(frame[closest - 1, lower] - 2 * frame[closest, lower] + frame[closest + 1, lower]) / step ** 2
        acc_upper = +(frame[closest - 1, upper] - 2 * frame[closest, upper] + frame[closest + 1, upper]) / step ** 2
        strength = fade * float(np.clip((min(acc_lower, acc_upper) - bounce_acc_floor) / (bounce_acc_full - bounce_acc_floor), 0.0, 1.0))
        if strength <= 0.0:
            return None
        # Between the walked separations: the least of the parabola through the gap at the closest and its two
        # neighbours, so that the ring slides with the lines rather than stepping from separation to separation.
        curvature = gaps[closest - 1] - 2 * gaps[closest] + gaps[closest + 1]
        shift = float(np.clip(0.5 * (gaps[closest - 1] - gaps[closest + 1]) / curvature, -0.5, 0.5)) if curvature > 0 else 0.0
        beside = closest + (1 if shift > 0 else -1)
        return (grid_separations[closest] + shift * step, middles[closest] + abs(shift) * (middles[beside] - middles[closest]), strength)

    rings = []
    for frame, field, weight in zip(frames, below, weights):
        places = []
        before, after = at_field[field], at_field[field + 1]
        same_lines = (before[:, None, 2:] == after[None, :, 2:]).all(axis=-1)
        matched = same_lines & (np.abs(before[:, None, 0] - after[None, :, 0]) <= bounce_reach)
        chosen = [(before[one, 0] + weight * (after[other, 0] - before[one, 0]), before[one, 2], before[one, 3], 1.0) for one, other in zip(*np.nonzero(matched))]
        chosen += [(separation, sign, line, 1 - weight) for separation, _, sign, line in before[~matched.any(axis=1)]]
        chosen += [(separation, sign, line, weight) for separation, _, sign, line in after[~matched.any(axis=0)]]
        for separation, sign, line, fade in chosen:
            placed = bounce_place(frame, separation, float(sign), int(line), fade)
            if placed is not None:
                places.append(placed)
        rings.append(np.array(places).reshape(-1, 3))
    # The rings checked still, at the weakest, a middle and the strongest computed field.
    shown_fields = [0, len(fluxes) // 2, len(fluxes) - 1]
    still_rings = [
        np.array([p for sep, _, sign, line in at_field[field]
                  if (p := bounce_place(lines[field], sep, float(sign), int(line), 1.0)) is not None]).reshape(-1, 3)
        for field in shown_fields
    ]
    save_figure(
        planar_render.ring_figure(grid_separations, [(lines[field], ring) for field, ring in zip(shown_fields, still_rings)], groups, shades, limits, [f"{fluxes[field]:g} quanta" for field in shown_fields]),
        f"{name}_field_rings",
    )
    # The sweep without rings, and with them.
    save_animation(planar_render.field_sweep_frames(grid_separations, frames, groups, shades, limits, "separation of the wells", ("merged", "apart"), [np.zeros((0, 3))] * len(frames), fields=frame_fields), f"{name}_field_sweep", SMOOTH_DURATION_MS)
    save_animation(planar_render.field_sweep_frames(grid_separations, frames, groups, shades, limits, "separation of the wells", ("merged", "apart"), rings, fields=frame_fields), f"{name}_field_sweep_rings", SMOOTH_DURATION_MS)


def field_slice(separation: float) -> None:
    """Keeps, from the block flows at `swept_fluxes` (`blocks <flux>` keeps them in `NUMGA_STATES`), the carried modes
    and their energies at the walked separation nearest `separation`, every field's, in one file
    (`fine_structure_double_well_slice_<separation>.npz`): small enough to carry to the machine that draws them
    (`field_modes`), where the flows themselves are not."""
    rows, energies = [], []
    for flux in swept_fluxes:
        flow = np.load(Path(os.environ["NUMGA_STATES"]) / f"fine_structure_double_well_blocks_flux_{flux:g}.npz", allow_pickle=True)
        index = int(np.argmin(np.abs(flow["values"] - separation)))
        rows.append(flow["modes"][index])
        energies.append(flow["energies"].reshape(len(flow["values"]), -1)[index])
    np.savez(
        Path(os.environ["NUMGA_STATES"]) / f"fine_structure_double_well_slice_{separation:g}.npz",
        fluxes=swept_fluxes, modes=np.stack(rows), energies=np.stack(energies),
    )


def field_modes(separation: float) -> None:
    """Draws, at one separation of the wells, the states of the lowest lines of the level chart as the field grows,
    from the states computed at `swept_fluxes` (`field_slice` keeps them in `NUMGA_STATES`): each sector's
    `n_field_lines // 2` lowest states of the half turn about the middle of the box, a tile each, red, green and blue
    the sizes of three real combinations of all of a site's components, one for every tile and frame
    (`shell_render.shared_components`). The frames between two computed fields read every state off the straight line
    between the two fields' states, renormalized, checked first against every other computed field read off its
    neighbours, as the largest change of a pixel's colour. At the strongest field each tile shows its mode as the flow
    carries it;
    at each weaker field it shows the state of its line, with its quarter turn and its partners of one degenerate set
    of the same sector, nearest the stronger field's state, so that a line's state changes as little from field to
    field as the field lets it, down to none, where a degenerate level allows any mixture of its partners."""
    from examples.standard_model.fine_structure import planar_render, shell_render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"fine_structure_double_well_slice_{separation:g}.npz")
    fluxes = stored["fluxes"]                                                 # [n_fluxes]
    rows, energies = stored["modes"], stored["energies"]                     # [n_fluxes, k, dof], [n_fluxes, k]
    n_fluxes, k, dof = rows.shape
    flat = rows.reshape(-1, dof)                                              # [n_fluxes * k, dof]
    turned = np.asarray((planar.mv.sa * template.unpack(xp.asarray(flat))).pack()).reshape(rows.shape)
    copy_values, parity_values = physical_parities(cubical, template, flat)
    copy_signs = copy_values.reshape(n_fluxes, k)                             # [n_fluxes, k]
    sectors = np.sign(parity_values).reshape(n_fluxes, k)                     # [n_fluxes, k], +1 gerade / -1 ungerade
    # Restrict to the single `planar.rest_parity > 0` copy when a stored slice carries both decoupled copies.
    single = copy_signs > 0 if (copy_signs > 0).any() and (copy_signs < 0).any() else np.ones((n_fluxes, k), dtype=bool)
    per_sector = n_field_lines // 2
    # Each line's mode at every field: the n-th lowest of its physical parity sector in the single copy.
    lines = np.concatenate([
        np.argsort(np.where(single & (sectors == sign), energies, np.inf), axis=1)[:, :per_sector] for sign in (1.0, -1.0)
    ], axis=1)                                                                # [n_fluxes, n_field_lines]
    tolerance = block_settings.level_tol * omega
    shown = np.zeros((n_fluxes, n_field_lines, dof))
    for line in range(n_field_lines):
        state = rows[-1, lines[-1, line]]
        shown[-1, line] = state
        for field in range(n_fluxes - 2, -1, -1):
            mode = lines[field, line]
            # The line's mode with its quarter turn and its degenerate partners of the same sector, and the state in
            # their span nearest the stronger field's, by the plain product of the components.
            partners = np.flatnonzero(single[field] & (sectors[field] == sectors[field, mode]) & (np.abs(energies[field] - energies[field, mode]) < tolerance))
            basis = np.concatenate([rows[field, partners], turned[field, partners]])   # [2 m, dof]
            state = np.linalg.solve(basis @ basis.T, basis @ state) @ basis
            state = state / np.linalg.norm(state)
            shown[field, line] = state
    computed = template.unpack(xp.asarray(shown.astype(rows.dtype)))         # [n_fluxes, n_field_lines] MultiChain
    # One combination of all of a site's components for every tile and frame, chosen over the computed fields.
    rotations = shell_render.shared_components(shell_render.real_components(computed, cubical, 1))   # [n_field_lines, 16, 16]
    # The check: every other computed field's states read off the straight lines between its neighbours', each
    # renormalized, against the states computed there, as the largest change of a pixel's colour in the picture's
    # 256 levels, at the exposure of the computed states.
    left_out = np.arange(1, n_fluxes - 1, 2)
    between = 0.5 * (shown[left_out - 1] + shown[left_out + 1])              # [n_left_out, n_field_lines, dof]
    between = between / np.linalg.norm(between, axis=-1, keepdims=True)
    read = shell_render.rotated_sizes(shell_render.real_components(template.unpack(xp.asarray(between.astype(rows.dtype))), cubical, 1), rotations)
    truth = shell_render.rotated_sizes(shell_render.real_components(computed.map(lambda chain: chain[list(left_out)]), cubical, 1), rotations)
    exposures = np.percentile(truth, shell_render.exposure_percentile, axis=(0, 2, 3, 4), keepdims=True)
    changes = 255 * np.abs(np.clip(read / exposures, 0, 1) - np.clip(truth / exposures, 0, 1)).max(axis=(2, 3, 4))   # [n_left_out, n_field_lines]
    save_figure(planar_render.state_interpolation_figure(fluxes[left_out], changes), f"fine_structure_double_well_field_modes_{separation:g}_interpolation")
    # The sweep: at each frame's field, every line's state read off the straight line between the two nearest computed
    # fields' states, renormalized.
    frame_fields = np.linspace(fluxes[0], fluxes[-1], n_field_frames)         # [n_field_frames]
    below = np.clip(np.searchsorted(fluxes, frame_fields, side="right") - 1, 0, n_fluxes - 2)
    weights = ((frame_fields - fluxes[below]) / (fluxes[below + 1] - fluxes[below]))[:, None, None]
    frames = (1 - weights) * shown[below] + weights * shown[below + 1]       # [n_field_frames, n_field_lines, dof]
    frames = frames / np.linalg.norm(frames, axis=-1, keepdims=True)
    panels = template.unpack(xp.asarray(frames.astype(rows.dtype)))         # [n_field_frames, n_field_lines] MultiChain
    save_animation(
        planar_render.coloured_frames(shell_render.rotated_sizes(shell_render.real_components(panels, cubical, panel_factor), rotations), n_panel_columns),
        f"fine_structure_double_well_field_modes_{separation:g}", SMOOTH_DURATION_MS,
    )


def shown_slice(name: str, separation: float) -> None:
    """Keeps, from the states picked for the lines of a flow kept under `name` (`pictures` keeps them in
    `NUMGA_STATES`), the standing ones at the walked separation nearest `separation`, in one file
    (`<name>_shown_<separation>.npz`): small enough to carry to the machine that draws them (`bound_states`), where the
    flows themselves are not."""
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"{name}_shown.npz", allow_pickle=True)
    index = int(np.argmin(np.abs(block_separations - separation)))
    np.savez(
        Path(os.environ["NUMGA_STATES"]) / f"{name}_shown_{separation:g}.npz",
        separation=block_separations[index], standing_components=stored["standing_components"][index],
    )


def bound_states(name: str, separation: float) -> None:
    """Draws the bound states of the two wells at one separation, from the standing states picked for the lines of a
    flow kept under `name` (`shown_slice` keeps them in `NUMGA_STATES`): the `n_still_lines` lowest lines, each in its
    own tile of the middle of the box, red, green and blue the sizes of three real combinations of all of a site's
    components, one choice for every tile (`planar_render.mode_still`)."""
    from examples.standard_model.fine_structure import planar_render
    from examples.util.animation import save_figure
    from examples.util.panels import image_figure

    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"{name}_shown_{separation:g}.npz")
    lines = template.unpack(planar.ctx.xp.asarray(stored["standing_components"][:n_still_lines]))   # [n_still_lines] MultiChain
    still = planar_render.mode_still(cubical, lines, still_factor, n_still_columns, still_window)
    save_figure(image_figure(still), f"{name}_bound_states_{separation:g}")


def main() -> None:
    cubical = Cubical.torus(box_shape)
    flowed, levels = double_well_flow(cubical)
    drawn(cubical, flowed, levels, "fine_structure_double_well", flux)

    # checks
    # The flow kept every mode an exact mode of the step from no separation to the widest.
    assert flowed.values[0] == separations[0] and flowed.values[-1] == separations[-1]
    assert (flowed.residuals < flow_settings.residual_limit).all()
    # Far apart, each well holds a copy of every level: the merged well's 4 + 8 + 12 modes regroup into the two lowest
    # shells of each well, 8 and 16, the widest gap between ascending energies falling after the eighth.
    apart = np.sort(np.asarray(levels[-1].to_array()).ravel())               # [k]
    assert int(np.argmax(np.diff(apart))) == 7


def blocks(flux: float) -> None:
    cubical = Cubical.torus(box_shape)
    flowed, levels = block_double_well(cubical, flux)
    drawn(cubical, flowed, levels, f"fine_structure_double_well_blocks_flux_{flux:g}", flux)

    # checks
    # The flow carried every mode from no separation to the widest, an exact mode of the step throughout.
    assert flowed.values[0] == separations[0] and flowed.values[-1] == separations[-1]
    assert (flowed.residuals < block_settings.residual_limit).all()


if __name__ == "__main__":
    import sys

    arguments = sys.argv[1:]
    {
        "blocks": lambda: blocks(float(arguments[1])),
        "pictures": lambda: pictures(arguments[1], float(arguments[2])),
        "lines": lambda: line_pictures(arguments[1]),
        "characters": lambda: line_characters(arguments[1]),
        "grid": lambda: level_grid("fine_structure_double_well_grid", float(arguments[1]), block_separations),
        "grid_test": lambda: level_grid("fine_structure_double_well_grid_test", float(arguments[1]), block_separations[:9:2]),
        "grid_sweep": lambda: grid_sweep(f"fine_structure_double_well_bands_margin_{arguments[1]}", (0.0, 32.0), (0.0, 6.0), float(arguments[1])),
        "swaps": character_swaps,
        "slice": lambda: field_slice(float(arguments[1])),
        "field_modes": lambda: field_modes(float(arguments[1])),
        "shown_slice": lambda: shown_slice(arguments[1], float(arguments[2])),
        "bound_states": lambda: bound_states(arguments[1], float(arguments[2])),
    }.get(arguments[0] if arguments else "", main)()
