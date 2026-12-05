"""This module defines the scenario of a planar electron in two round wells of its mass on a periodic cubical torus in a weak magnetic field, and carries the exact modes of its lowest shells along the separation of the wells, as `electron_double_well_2d.py` of `geometric_calculus/discrete/numpy/examples/canonical/` does.

The electron's mass dips below the background in two Gaussian wells, their centres `separation` apart along the long side of a box twice as long as it is wide, and a field of `flux` quanta over the whole box, tapered to nothing at its edge, tells apart states that circle in opposite senses. At a separation of 5 the two wells have merged into one, whose three lowest shells hold 4 + 8 + 12 modes; once the wells are apart these become the two lowest shells of each well, 8 + 16, so the carried set is whole at both ends. The modes are carried by `examples.util.mode_flow`, the continuation of `geometric_calculus/discrete/halide/flow.py`: each keeps its index from the start on and is carried by its own continuity, up to a separation of 32 and from the start down to none.

Running `python -m examples.standard_model.fine_structure.double_well_scenarios` keeps the carried modes where `NUMGA_STATES` names, and draws every level against the separation (`plots/fine_structure_double_well_levels.png`), the same lines coloured by each mode's parity under the half turn about the middle of the box (`plots/fine_structure_double_well_parities.png`), every mode along the separation (`plots/fine_structure_double_well_modes.gif`), and the panels of the lowest levels as the wells pull apart, standing and travelling (`plots/fine_structure_double_well_standing.gif`, `plots/fine_structure_double_well_travelling.gif`), each line in the sizes of the field's own `xt`, `yt` and `sa` components as red, green and blue; running it with `pictures <name> <flux>` draws them all again from the modes kept under that name, `lines <name>` the lines alone from the states picked for them, and `colourings <name>` the lines in projections of all of a cell's components, for comparison.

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
# The block flow: the modes it carries, the merged well's four lowest shells, one more than the level charts show, so
# that the highest shown never trade places with modes the flow does not carry; the states solved at every separation
# it visits, the six lowest shells of the merged well less the highest level found, which may be incomplete; and the
# settings of its steps, those of the ported flow.
block_shell_sizes = (4, 8, 12, 16)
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
# An avoided crossing: a dip of the gap between two neighbouring lines of one sector narrower than `avoid_sharpness`
# times their gap `avoid_reach` walked separations to either side, where the two trade slopes.
avoid_sharpness, avoid_reach = 0.3, 4
# The corner of separations and fields a change to the sweep is tried on first, quickly.
corner_separations, corner_fluxes = (3.0, 9.0), (0.0, 2.0)
n_field_frames = 61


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


def block_double_well(cubical: Cubical, flux: float) -> tuple[mode_flow.Flowed, planar.Scalar]:
    """The exact modes of the merged well's three lowest shells carried along `block_separations` from `block_start` through blocks of the five lowest shells (`block_flow.flow`), each solved from scratch, and their energies above the background mass in units of `omega` (`[n_taken, k] Scalar+`)."""
    centres, covariant, split, step_of = double_well_steps(cubical, flux)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)

    def parameter_at(separation: float) -> tuple:
        return double_well_masses(cubical, centres, separation), planar.ctx.xp.asarray(flow_step)

    # One solver of exact modes for every separation, its step compiled once.
    solve = exact_modes.mode_solver(step_of, split, planar.mv.sa, flow_step)

    def solved_at(separation: float) -> tuple[planar.Scalar, MultiChain]:
        # The lowest states from scratch, the highest level found left out, made exact modes of the step.
        began = time.perf_counter()
        masses = double_well_masses(cubical, centres, separation)
        lowest = min(float(cells.batch().min().to_array()) for cells in masses)
        energies, states = chain_numerical.chain_eigsh(planar.mass_well_hamiltonian(cubical, spacing, masses, covariant), template, n_solved, lowest)
        whole = np.concatenate(block_flow.degenerate_sets(np.asarray(energies.to_array()).ravel(), block_settings.level_tol * omega)[:-1])
        solved = time.perf_counter()
        found, block, _ = solve(states.map(lambda chain: chain[whole]), energies[whole], parameter_at(separation), n_filter, n_rounds)
        print(f"   {separation:.4f}: eigensolve {solved - began:.1f} s, exact modes {time.perf_counter() - solved:.1f} s", flush=True)
        return found, block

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
    at_start = above[int(np.argmin(np.abs(taken - separations[separation_start])))]   # [k]
    # The levels at the start, as sets of modes within `level_tol` of each other, and the merged well's shells as sets of
    # levels, the shell `n` holding the next `4 * n` modes in ascending order.
    start_levels = np.split(np.arange(len(at_start)), np.flatnonzero(np.diff(at_start) > level_tol) + 1)
    ends = np.cumsum(4 * np.arange(1, len(at_start) + 1))
    shell_of_level = np.searchsorted(ends, [level[0] for level in start_levels], side="right")
    shells = [np.flatnonzero(shell_of_level == shell) for shell in range(len(ends))]
    bounces = np.stack([stored["bounces"][:, 0], (stored["bounces"][:, 1] - background_mass) / omega], axis=-1).reshape(-1, 2)
    save_figure(planar_render.level_tree_figure(taken, levels, start_levels, shells, bounces, "separation of the wells, in steps"), f"{name}_levels" + label)
    # Each mode's parity under the half turn, read in the plain product of its components: plus or minus one for a mode
    # of one sector, between them for a mixture of the two.
    # The half turn about the middle: with each cell held in the frame of its middle, a plain reflection of the cells.
    half_turn = staggered.reflection_pullback(cubical, (0, 1))
    flat = rows.reshape(-1, rows.shape[-1])                                   # [n_taken * k, dof]
    mirrored = np.asarray(half_turn(template.unpack(xp.asarray(flat))).pack())   # [n_taken * k, dof], one application
    parities = ((flat * mirrored).sum(axis=-1) / (flat * flat).sum(axis=-1)).reshape(rows.shape[:2])   # [n_taken, k]
    save_figure(planar_render.parity_tree_figure(taken, levels, parities, bounces, "separation of the wells, in steps"), f"{name}_parities" + label)
    # The walk shows every other separation of the sweep, the halved steps between them left out.
    requested = np.isin(taken, separations[::2])
    start = int(np.argmin(np.abs(taken[requested] - separations[separation_start])))
    # The state shown for each line, picked for the most colour in the readout that shows it: all of a cell's components
    # grouped by kind for the projections, and the sizes of the `xt`, `yt` and `sa` components alone for the picture of
    # those; kept beside the modes so that every colouring is drawn from them without picking again (`colourings`).
    modes_at = template.unpack(xp.asarray(rows[requested]))
    density_readings = lambda states: shell_render.density_components(states, cubical, 1)
    component_readings = lambda states: shell_render.blade_readings(states, cubical, 1)[:, :, None]
    shown = {
        key: staggered.displayed_lines(modes_at, levels[requested][start], level_tol, start, planar.mv.sa, half_turn, readings, cubical, travelling)
        for travelling, kind in ((False, "standing"), (True, "travelling"))
        for key, readings in ((kind, density_readings), (f"{kind}_components", component_readings))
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
    # The lines as `staggered.displayed_lines` makes them: the carried modes within `level_tol` of each other at the
    # start, each mode a state whose quarter turn in `sa` is the same mode.
    at_start = ((flowed["energies"].reshape(len(taken), -1) - background_mass) / omega)[int(np.argmin(np.abs(taken - separations[separation_start])))]   # [k]
    order = np.argsort(at_start)
    multiplicities = [len(line) for line in np.split(order, np.flatnonzero(np.diff(at_start[order]) > level_tol) + 1)]
    half_turn = staggered.reflection_pullback(cubical, (0, 1))
    for kind in ("standing", "travelling"):
        rows = stored[f"{kind}_components"][:, :n_panel_lines]                # [n_requested, n_panel_lines, dof]
        flat = rows.reshape(-1, rows.shape[-1])                               # [n_requested * n_panel_lines, dof]
        mirrored = np.asarray(half_turn(template.unpack(xp.asarray(flat))).pack())
        parities = ((flat * mirrored).sum(axis=-1) / (flat * flat).sum(axis=-1)).reshape(rows.shape[:2])   # [n_requested, n_panel_lines]
        lines = template.unpack(xp.asarray(rows))                             # [n_requested, n_panel_lines] MultiChain
        save_figure(
            planar_render.line_character_figure(taken[requested], lines, cubical, parities, multiplicities, n_panel_columns, "separation of the wells, in steps"),
            f"{name}_{kind}_characters" + label,
        )

def field_sweep(name: str, separation_window: tuple[float, float], flux_window: tuple[float, float]) -> None:
    """Draws the level chart of the block flows at the `swept_fluxes` within `flux_window` (`blocks <flux>` keeps them
    in `NUMGA_STATES`) over the separations within `separation_window`, as the field grows: at every separation and
    field each line is the n-th lowest state of one sector of the half turn about the middle of the box, coloured by
    its sector. States of one symmetry never cross and states of the two cross freely, the rule of correlation
    diagrams; a crossing of two states of one symmetry without a field opens into a gap as the field grows, and no line
    depends on where a flow chose to cross or bounce. Between two computed fields each frame reads every line off the
    straight line between them. Checked and charted beside: every other computed field read off the straight lines
    between its neighbours, against one pixel of the sweep; the sharpest bend of the lines drawn at each computed field
    against that of the field's own flow; and every line's energy against the field at a few separations."""
    from examples.standard_model.fine_structure import planar_render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    half_turn = staggered.reflection_pullback(cubical, (0, 1))
    fluxes = swept_fluxes[(swept_fluxes >= flux_window[0]) & (swept_fluxes <= flux_window[1])]   # [n_fluxes]
    stored = [np.load(Path(os.environ["NUMGA_STATES"]) / f"fine_structure_double_well_blocks_flux_{flux:g}.npz", allow_pickle=True) for flux in fluxes]
    # The separations of the walk within the window, which every flow visits.
    walked = [np.isin(flow["values"], block_separations) & (flow["values"] >= separation_window[0]) & (flow["values"] <= separation_window[1]) for flow in stored]
    walked_separations = stored[0]["values"][walked[0]]                      # [n_walked]
    energies = np.stack([
        ((flow["energies"].reshape(len(flow["values"]), -1) - background_mass) / omega)[kept] for flow, kept in zip(stored, walked)
    ])                                                                        # [n_fluxes, n_walked, k], each flow's own order
    # Each carried state's sector of the half turn, the sign of its parity read in the plain product of its components.
    sectors = []
    for flow, kept in zip(stored, walked):
        rows = flow["modes"][kept]                                            # [n_walked, k, dof]
        flat = rows.reshape(-1, rows.shape[-1])                               # [n_walked * k, dof]
        mirrored = np.asarray(half_turn(template.unpack(xp.asarray(flat))).pack())
        sectors.append(np.sign((flat * mirrored).sum(axis=-1)).reshape(rows.shape[:2]))
    sectors = np.stack(sectors)                                               # [n_fluxes, n_walked, k]
    # In each sector its lowest states, as many as the merged well's lowest `shell_sizes` hold of that sector everywhere
    # in the windows. Those are the states that end, with the wells apart, in the separated wells' two lowest levels, a
    # set complete at both ends: no state outside it lies among or below its lines at any separation or field. A set
    # of four shells is not: on the left its 40 states end inside the separated wells' third level, which also holds
    # states of the fifth shell, so lines drawn among the carried states alone pass states the chart leaves out.
    lowest = np.argsort(np.argsort(energies, axis=2), axis=2) < sum(shell_sizes)   # [n_fluxes, n_walked, k]
    signs = (1.0, -1.0)
    counts = [int(((sectors == sign) & lowest).sum(axis=2).min()) for sign in signs]
    lines = np.concatenate([
        np.sort(np.where(sectors == sign, energies, np.inf), axis=2)[..., :count] for sign, count in zip(signs, counts)
    ], axis=2)                                                                # [n_fluxes, n_walked, n_lines]
    groups = np.repeat(np.arange(len(signs)), counts)                         # [n_lines], the sector of each line
    limits = (float(lines.min()), float(lines.max()))
    label = "separation of the wells, in steps"
    # The check: every other field read off the straight line between its neighbours, against what was computed there.
    left_out = np.arange(1, len(fluxes) - 1, 2)
    misses = np.abs(0.5 * (lines[left_out - 1] + lines[left_out + 1]) - lines[left_out]).max(axis=-1)   # [n_left_out, n_walked]
    save_figure(planar_render.interpolation_figure(walked_separations, fluxes[left_out], misses, limits, label), f"{name}_field_interpolation")
    # The second check: a line that jumps between states bends sharply. At each computed field, the sharpest bend of
    # the lines drawn, against that of the field's own flow, whose modes keep their identity along the separations.
    drawn_bends = np.abs(np.diff(lines, n=2, axis=1)).max(axis=(1, 2))        # [n_fluxes]
    flow_bends = np.abs(np.diff(energies, n=2, axis=1)).max(axis=(1, 2))      # [n_fluxes]
    save_figure(planar_render.bend_figure(fluxes, drawn_bends, flow_bends), f"{name}_field_bends")
    # Every line's energy against the field at the window's two ends and its middle, through the computed fields.
    places = np.round(np.linspace(0, len(walked_separations) - 1, 3)).astype(int)
    save_figure(
        planar_render.field_fan_figure(fluxes, np.moveaxis(lines[:, places], 1, 0), walked_separations[places], groups, np.zeros(len(groups))),
        f"{name}_field_fans",
    )
    frame_fields = np.linspace(fluxes[0], fluxes[-1], n_field_frames)         # [n_field_frames]
    below = np.clip(np.searchsorted(fluxes, frame_fields, side="right") - 1, 0, len(fluxes) - 2)
    weights = (frame_fields - fluxes[below]) / (fluxes[below + 1] - fluxes[below])   # [n_field_frames]
    frames = (1 - weights)[:, None, None] * lines[below] + weights[:, None, None] * lines[below + 1]   # [n_field_frames, n_walked, n_lines]
    save_animation(planar_render.field_sweep_frames(walked_separations, frames, groups, np.zeros(len(groups)), limits, "separation of the wells", ("merged", "apart"), [np.zeros((0, 2))] * len(frames)), f"{name}_field_sweep", SMOOTH_DURATION_MS)


def level_grid(name: str, flux: float, walked: np.ndarray) -> None:
    """Solves, at every separation `walked` in a field of `flux` quanta, the exact modes of the merged well's six
    lowest shells from scratch, less the highest level found, with no flow carrying any of them, and keeps in
    `NUMGA_STATES` (`<name>_flux_<flux>.npz`) their energies above the mass in units of `omega` and their sectors of
    the half turn about the middle of the box, as many at every separation as the fewest found at any: the states of
    the level chart of every state below a cutoff (`grid_sweep`)."""
    cubical = Cubical.torus(box_shape)
    centres, covariant, split, step_of = double_well_steps(cubical, flux)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    half_turn = staggered.reflection_pullback(cubical, (0, 1))
    # One solver of exact modes for every separation, its step compiled once.
    solve = exact_modes.mode_solver(step_of, split, planar.mv.sa, flow_step)
    energies, sectors = [], []
    for separation in walked:
        began = time.perf_counter()
        masses = double_well_masses(cubical, centres, separation)
        lowest = min(float(cells.batch().min().to_array()) for cells in masses)
        found, states = chain_numerical.chain_eigsh(planar.mass_well_hamiltonian(cubical, spacing, masses, covariant), template, n_solved, lowest)
        whole = np.concatenate(block_flow.degenerate_sets(np.asarray(found.to_array()).ravel(), block_settings.level_tol * omega)[:-1])
        exact, modes, _ = solve(states.map(lambda chain: chain[whole]), found[whole], (masses, xp.asarray(flow_step)), n_filter, n_rounds)
        # The sectors: a mode of a degenerate set is any mixture of its partners, so its own parity says nothing; the
        # half turn on the whole set, each mode beside its quarter turn, read in the set's own basis (its plain Gram's
        # inverse times its pairings with the turned set), has the values plus and minus one, as many of each as the
        # set holds of each sector.
        rows = np.asarray(modes.pack())                                       # [2 K, dof], each mode beside its quarter turn
        mirrored = np.asarray(half_turn(template.unpack(xp.asarray(rows))).pack())
        values = np.asarray(exact.to_array()).ravel()                        # [2 K], ascending
        signs = np.zeros(len(values))
        for members in block_flow.degenerate_sets(values, block_settings.level_tol * omega):
            on_set = np.linalg.solve(rows[members] @ rows[members].T, rows[members] @ mirrored[members].T)
            signs[members] = np.sort(np.sign(np.linalg.eigvals(on_set).real))
        energies.append((values[::2] - background_mass) / omega)
        sectors.append(signs[::2])
        print(f"   {separation:.4f}: {len(values) // 2} modes, {int((signs[::2] > 0).sum())} even, {int((signs[::2] < 0).sum())} odd, in {time.perf_counter() - began:.1f} s", flush=True)
    kept = min(len(energy) for energy in energies)
    np.savez(
        Path(os.environ["NUMGA_STATES"]) / f"{name}_flux_{flux:g}.npz",
        separations=walked, energies=np.stack([energy[:kept] for energy in energies]), sectors=np.stack([sector[:kept] for sector in sectors]),
    )


def avoided_crossings(lines: np.ndarray, kinds: np.ndarray, groups: np.ndarray) -> set[tuple[int, int, int]]:
    """The avoided crossings between bands in one field's level chart (`lines`, `[n_walked, n_lines]`, each line's
    energies, `kinds` `[n_lines]` its sector, `groups` `[n_lines]` its band), as the walked separation and the two
    lines, lower first: where two neighbouring lines of one sector from different bands come closest in a sharp dip of
    their gap, narrower than `avoid_sharpness` times their gap `avoid_reach` separations to either side, and trade
    their slopes there, the lower leaving at about the slope the upper arrived with and the other way round. Lines of
    one band, the partners of a multiplet the field splits, are left out."""
    found = set()
    for kind in np.unique(kinds):
        members = np.flatnonzero(kinds == kind)                               # the sector's lines, in ascending order
        sector = lines[:, members]                                            # [n_walked, n_of_sector]
        gaps = np.diff(sector, axis=1)                                        # [n_walked, n_of_sector - 1]
        between = groups[members[:-1]] != groups[members[1:]]
        for at in range(avoid_reach, len(lines) - avoid_reach):
            lowest = (gaps[at] <= gaps[at - 1]) & (gaps[at] <= gaps[at + 1])
            sharp = gaps[at] < avoid_sharpness * np.minimum(gaps[at - avoid_reach], gaps[at + avoid_reach])
            lower_in, upper_in = sector[at, :-1] - sector[at - avoid_reach, :-1], sector[at, 1:] - sector[at - avoid_reach, 1:]
            lower_out, upper_out = sector[at + avoid_reach, :-1] - sector[at, :-1], sector[at + avoid_reach, 1:] - sector[at, 1:]
            swing = np.abs(upper_in - lower_in)
            traded = (np.abs(lower_out - upper_in) < 0.5 * swing) & (np.abs(upper_out - lower_in) < 0.5 * swing)
            for pair in np.flatnonzero(lowest & sharp & traded & between):
                found.add((at, int(members[pair]), int(members[pair + 1])))
    return found


def grid_sweep(name: str, separation_window: tuple[float, float], flux_window: tuple[float, float], margin: float) -> None:
    """Draws the level chart of every state below a cutoff from the states `level_grid` solved at the `swept_fluxes`
    within `flux_window` (`NUMGA_STATES`), over the separations within `separation_window`, as the field grows: at every
    separation and field each line is the n-th lowest state of one sector of the half turn, as `field_sweep` draws
    them, coloured by the band of the merged well it starts in without a field, a shade of the band's colour for each
    of its lines in ascending order there. The cutoff is the lowest energy the highest state solved reaches anywhere,
    so that no state below it is missing; the lines drawn are those at least `margin` (in units of `omega`) below it
    at every separation and field, whole lines that never come near the states left out, and of those only whole
    bands, every line of the band kept. Each avoided crossing (`avoided_crossings`) is ringed, thin and faint. Between two computed fields each frame
    reads every line off the straight line between them, checked by reading every other computed field off its
    neighbours against one pixel of the sweep; charted beside, every line's energy against the field at a few
    separations."""
    from examples.standard_model.fine_structure import planar_render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    fluxes = swept_fluxes[(swept_fluxes >= flux_window[0]) & (swept_fluxes <= flux_window[1])]   # [n_fluxes]
    stored = [np.load(Path(os.environ["NUMGA_STATES"]) / f"fine_structure_double_well_grid_flux_{flux:g}.npz") for flux in fluxes]
    inside = (stored[0]["separations"] >= separation_window[0]) & (stored[0]["separations"] <= separation_window[1])
    grid_separations = stored[0]["separations"][inside]                       # [n_walked]
    kept = min(grid["energies"].shape[1] for grid in stored)
    energies = np.stack([grid["energies"][inside, :kept] for grid in stored])   # [n_fluxes, n_walked, K]
    sectors = np.stack([grid["sectors"][inside, :kept] for grid in stored])    # [n_fluxes, n_walked, K]
    cutoff = float(energies.max(axis=2).min())
    # Each sector's states in ascending order, a line each, as many as any point has of the sector.
    signs = (1.0, -1.0)
    counts = [int((sectors == sign).sum(axis=2).max()) for sign in signs]
    lines = np.concatenate([
        np.sort(np.where(sectors == sign, energies, np.inf), axis=2)[..., :count] for sign, count in zip(signs, counts)
    ], axis=2)                                                                # [n_fluxes, n_walked, n_lines]
    kinds = np.repeat(np.arange(len(signs)), counts)                          # [n_lines], the sector of each line
    # Whole lines only: those at least `margin` below the cutoff everywhere.
    whole = (lines <= cutoff - margin).all(axis=(0, 1))                       # [n_lines]
    lines, kinds = lines[..., whole], kinds[whole]
    # Each line's band: the merged well's shell it starts in without a field, the shell `n` holding the next `4 * n`
    # states of both sectors in ascending order; and its shade within the band, by its order there.
    ranks = np.argsort(np.argsort(lines[0, 0]))                               # [n_lines]
    ends = np.cumsum(4 * np.arange(1, len(ranks) + 1))
    groups = np.searchsorted(ends, ranks, side="right")                       # [n_lines]
    # Whole bands only: a band of which a line came near the cutoff is left out entirely.
    complete = np.bincount(groups)[groups] == 4 * (groups + 1)                # [n_lines]
    lines, kinds, ranks, groups = lines[..., complete], kinds[complete], ranks[complete], groups[complete]
    starts = np.concatenate([[0], ends])[groups]
    shades = (ranks - starts) / np.maximum(4 * (groups + 1) - 1, 1)           # [n_lines], 0 to 1 within the band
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
    # The rings: an avoided crossing found at both computed fields a frame lies between, the same two lines within
    # `avoid_reach` separations of each other, ringed where the frame's gap between them is narrowest thereabouts.
    found = [avoided_crossings(lines[field], kinds, groups) for field in range(len(fluxes))]
    rings = []
    for frame, field in zip(frames, below):
        places = []
        for at, lower, upper in found[field]:
            for later, *pair in found[field + 1]:
                if tuple(pair) == (lower, upper) and abs(later - at) <= avoid_reach:
                    window = np.arange(min(at, later) - 1, max(at, later) + 2)
                    narrowest = window[np.argmin(frame[window, upper] - frame[window, lower])]
                    places.append((grid_separations[narrowest], 0.5 * (frame[narrowest, lower] + frame[narrowest, upper])))
        rings.append(np.array(places).reshape(-1, 2))
    print("avoided crossings per frame:", [len(places) for places in rings], flush=True)
    save_animation(planar_render.field_sweep_frames(grid_separations, frames, groups, shades, limits, "separation of the wells", ("merged", "apart"), rings), f"{name}_field_sweep", SMOOTH_DURATION_MS)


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
    half_turn = staggered.reflection_pullback(cubical, (0, 1))
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"fine_structure_double_well_slice_{separation:g}.npz")
    fluxes = stored["fluxes"]                                                 # [n_fluxes]
    rows, energies = stored["modes"], stored["energies"]                     # [n_fluxes, k, dof], [n_fluxes, k]
    n_fluxes, k, dof = rows.shape
    flat = rows.reshape(-1, dof)                                              # [n_fluxes * k, dof]
    turned = np.asarray((planar.mv.sa * template.unpack(xp.asarray(flat))).pack()).reshape(rows.shape)
    mirrored = np.asarray(half_turn(template.unpack(xp.asarray(flat))).pack())
    # The flows keep every mode within one sector of the half turn.
    sectors = np.sign((flat * mirrored).sum(axis=-1)).reshape(n_fluxes, k)    # [n_fluxes, k]
    per_sector = n_field_lines // 2
    # Each line's mode at every field: the n-th lowest of its sector.
    lines = np.concatenate([
        np.argsort(np.where(sectors == sign, energies, np.inf), axis=1)[:, :per_sector] for sign in (1.0, -1.0)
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
            partners = np.flatnonzero((sectors[field] == sectors[field, mode]) & (np.abs(energies[field] - energies[field, mode]) < tolerance))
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


def combined(name: str) -> None:
    """Draws the `n_panel_lines` lowest lines a flow kept under `name` shows, standing and travelling, each the state
    picked for the most colour in the sizes of `xt`, `yt` and `sa` (`pictures` keeps them in `NUMGA_STATES`), in three
    colourings side by side: those three sizes (the default, `line_pictures`), and the sizes of three real combinations
    of all of a site's components turned from them for the most colours in every frame at a steady brightness
    (`staggered.component_rotation`), one for all tiles together and one for each tile."""
    from examples.standard_model.fine_structure import planar_render, shell_render
    from examples.util.animation import save_animation

    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"{name}_shown.npz", allow_pickle=True)
    label = str(stored["crash_label"])
    choices = (shell_render.default_components, shell_render.shared_components, shell_render.panel_components)
    for kind in ("standing", "travelling"):
        panels = template.unpack(xp.asarray(stored[f"{kind}_components"])).map(lambda chain: chain[:, :n_panel_lines])   # [n_requested, n_panel_lines] MultiChain
        shown = shell_render.real_components(panels, cubical, panel_factor)   # [n_requested, n_panel_lines, 16, nx, ny]
        # Each colouring is chosen over every frame from the components at the vertices alone.
        picked = shell_render.real_components(panels, cubical, 1)             # [n_requested, n_panel_lines, 16, nx, ny]
        grid = [[planar_render.coloured_frames(shell_render.rotated_sizes(shown, chooser(picked)), n_panel_columns) for chooser in choices]]
        save_animation(planar_render.gridded_frames(grid), f"{name}_{kind}_combined" + label, flow_frame_ms, forward_then_back=True, stepped=True)

def colourings(name: str) -> None:
    """Draws the `n_panel_lines` lowest lines a flow kept under `name` shows, standing and travelling, each the state
    picked for the most colour in all of a cell's components grouped by kind (`pictures` keeps them in `NUMGA_STATES`),
    in five projections of those components, for comparison with the default pictures (`line_pictures`). Four make a
    grid of two choices, whether each colour is one of a site's basis pairs or any combination of all of them (rows) and
    whether the choice is made for each tile or for all tiles together (columns); the fifth respects spin. Each frame's
    components are read once and every colouring is drawn from them."""
    from examples.standard_model.fine_structure import planar_render, shell_render
    from examples.util.animation import save_animation

    cubical = Cubical.torus(box_shape)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    xp = planar.ctx.xp
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"{name}_shown.npz", allow_pickle=True)
    label = str(stored["crash_label"])
    shown = {kind: template.unpack(xp.asarray(stored[kind])) for kind in ("standing", "travelling")}   # [n_requested, n_lines] MultiChain each
    choices = (
        (shell_render.shared_blades, shell_render.panel_blades),
        (shell_render.shared_rotation, shell_render.panel_rotations),
    )
    for kind, lines in shown.items():
        panels = lines.map(lambda chain: chain[:, :n_panel_lines])            # [n_requested, n_panel_lines] MultiChain
        pairs = shell_render.frame_pairs(panels, cubical, panel_factor)       # [n_requested, n_panel_lines, 8, nx, ny]
        # Each colouring is chosen over every frame, from the pairs at the vertices alone: a choice weighs moments over
        # the sites, which the finer reading only interpolates.
        picked = shell_render.frame_pairs(panels, cubical, 1)                 # [n_requested, n_panel_lines, 8, nx, ny]
        grid = [[planar_render.coloured_frames(shell_render.projected_colours(pairs, chooser(picked)), n_panel_columns) for chooser in row] for row in choices]
        save_animation(planar_render.gridded_frames(grid), f"{name}_{kind}_colourings" + label, flow_frame_ms, forward_then_back=True, stepped=True)
        save_animation(
            planar_render.coloured_frames(shell_render.projected_colours(pairs, shell_render.spin_rotations(picked)), n_panel_columns),
            f"{name}_{kind}_spin" + label, flow_frame_ms, forward_then_back=True, stepped=True,
        )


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
    {"blocks": lambda: blocks(float(arguments[1])), "pictures": lambda: pictures(arguments[1], float(arguments[2])), "lines": lambda: line_pictures(arguments[1]), "characters": lambda: line_characters(arguments[1]), "fields": lambda: field_sweep("fine_structure_double_well", (0.0, 32.0), (0.0, 6.0)), "corner": lambda: field_sweep("fine_structure_double_well_corner", corner_separations, corner_fluxes),
     "slice": lambda: field_slice(float(arguments[1])), "field_modes": lambda: field_modes(float(arguments[1])),
     "grid": lambda: level_grid("fine_structure_double_well_grid", float(arguments[1]), block_separations),
     "grid_test": lambda: level_grid("fine_structure_double_well_grid_test", float(arguments[1]), block_separations[:9:2]), "grid_sweep": lambda: grid_sweep(f"fine_structure_double_well_bands_margin_{arguments[1]}", (0.0, 32.0), (0.0, 6.0), float(arguments[1])), "combined": lambda: combined(arguments[1]), "colourings": lambda: colourings(arguments[1])}.get(arguments[0] if arguments else "", main)()
