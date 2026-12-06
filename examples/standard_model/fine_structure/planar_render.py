"""This module draws the exact modes of the planar electron carried along a growing magnetic field, as lines coloured by spin and as tiles of every mode, GPU-rendered spin-up and spin-down densities on the cubical torus, and a chart of the exact modes of the leapfrog beside how far a stepped state's density moves over its run.

The electron's components sit on the cells of the torus, half a step apart along the axes their cells span. Every component of a spin part is brought from its cell to common places `refinement` times as fine as the vertices by a shift in the torus's Fourier basis (`examples.util.staggered.brought_to_sites`) before it is squared into the density.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.standard_model.fine_structure import planar
from examples.util import charts, staggered
from numga import stack
from numga.chains import MultiChain
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

mv = planar.mv
smv = planar.smv
# One sense of spin in cyan and the other in coral.
spin_inks = np.array([to_rgb("#0891b2"), to_rgb("#ea580c")])                  # [2, 3]
# Per-panel pixel width, gap between side-by-side panels, and the flow chart's pixel size.
n_pixels, panel_gap = 220, 8
flow_size = (380, 300)
# How many times as finely as the vertices the densities are read.
refinement = 2
# The four internal blades an even element of `t- s+ a+` has a component on.
internal_blades = stack((mv.scalar(), mv.ts, mv.ta, mv.sa))                   # [4] Electron+
# The chart of the shells' modes holds many close lines, so it takes most of the column.
shells_size = (640, 420)
level_ink = "#0f172a"
# One ink for each shell a level of a level tree started in, as `tab10` gives them.
shell_inks = [to_rgb(f"C{index}") for index in range(10)]
# The chart of the exact modes and the dumbbell's loop, two panels side by side, one ink for the run without a field and
# one for the run in the field, the residuals drawn from round-off to the size of a mode itself.
exact_size = (640, 260)
run_inks = ("#0f172a", "#ea580c")
run_labels = ("without a field", "in the field")
residual_range = (1e-16, 1.0)


# --- plumbing -------------------------------------------------------------------------
def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA image (`[n_pixels, n_pixels, 4]`) to `uint8` RGB bytes."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def well_camera(positions: planar.SpacePoint) -> Camera:
    """An orthographic camera centres on the round well at the origin and frames the open vertex grid."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]    # [2, V] Scalar+
    half_span = np.minimum(-readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array())
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, np.zeros(2), half_span, n_pixels)


def sample_places(cubical: Cubical, positions: planar.SpacePoint) -> planar.SpacePoint:
    """The places `refinement` times as fine as the vertices of `cubical` along each axis, from its first vertex on and in the order `staggered.brought_to_sites` reads them (`[n_samples] SpacePoint-`)."""
    vertices = positions.batch()                                              # [V] SpacePoint-
    # The steps to the next vertex along the first axis and along the second, in the vertices' `'ij'` order.
    across, up = vertices[cubical.shape[1]] - vertices[0], vertices[1] - vertices[0]   # [] SpacePoint-, [] SpacePoint-
    steps_across, steps_up = np.meshgrid(*(np.arange(n * refinement) / refinement for n in cubical.shape), indexing="ij")
    return vertices[0] + steps_across.ravel() * across + steps_up.ravel() * up


def density(electron: MultiChain, cubical: Cubical) -> np.ndarray:
    """The probability density of `electron` (`[*shape * refinement]`), every component brought from its cell to places `refinement` times as fine as the vertices of `cubical` before it is squared."""
    total = 0.0
    for grade, chain in electron.items():
        components = np.asarray(
            (planar.electron_metric(internal_blades)[:, None] & chain.batch()[None]).select[0].to_array(), dtype=np.float64,
        )                                                                     # [4, N[grade]]
        total = total + (staggered.brought_to_sites(components, cubical, grade, refinement) ** 2).sum(axis=(0, 1))
    return total


@charts.style()
def flow_figure(fluxes: np.ndarray, energies: planar.Scalar, spins: planar.Scalar, bounces: np.ndarray) -> Figure:
    """The energy of every carried mode against the magnetic flux through the torus in flux quanta (`[n_taken]`, `[n_taken, k] Scalar+`), one line for each mode, coloured along its length by its spin (`[n_taken, k] Scalar+`): positive spin cyan, negative spin coral, mixtures of the two grey. A ring marks each place where two modes bounce off each other (`[n_marks, 2]`, the flux and the energy), as `write_level_tree` of `geometric_calculus/discrete/plotting.py` marks them."""
    figure, axis = charts.subplots(*flow_size, layout="constrained")
    values, senses = np.asarray(energies.to_array()), np.asarray(spins.to_array())   # [n_taken, k] each
    # Scale the relativistic spin expectation value into `[0, 1]` so pure spin-up and spin-down saturate.
    scale = max(float(np.abs(senses).max()), 1e-6)
    share = np.clip(0.5 + 0.5 * senses / scale, 0, 1)[..., None]              # [n_taken, k, 1]
    mixed = 1 - np.abs(2 * share - 1)
    colours = (1 - mixed) * (share * spin_inks[0] + (1 - share) * spin_inks[1]) + mixed * 0.6   # [n_taken, k, 3]
    for mode in range(values.shape[1]):
        points = np.stack((fluxes, values[:, mode]), axis=-1)                 # [n_taken, 2]
        segments = np.stack((points[:-1], points[1:]), axis=1)                # [n_taken - 1, 2, 2]
        axis.add_collection(LineCollection(segments, colors=0.5 * (colours[:-1, mode] + colours[1:, mode]), linewidths=charts.LINE_WIDTH))
    axis.plot(bounces[:, 0], bounces[:, 1], "o", markersize=2 * charts.MARKER_SIZE, markerfacecolor="none", markeredgecolor=level_ink, markeredgewidth=charts.FRAME_WIDTH)
    axis.autoscale_view()
    axis.set_xlabel("flux quanta through the torus")
    axis.set_ylabel("energy")
    axis.spines[["top", "right"]].set_visible(False)
    return figure


# The four orthonormal positive-energy `V+F` directions out of `shell_render.real_components` (`Ex`, `Ey`, `V`, `F` of
# `1, ts, ta, sa`): `(1 - ta) / sqrt(2)` and `(sa - ts) / sqrt(2)` on vertices and faces, carrying > 92% of every bound
# `planar.rest_parity == +1` orbital and keeping each tile's nodal structure free of the 4% relativistic edge part.
positive_vf_basis = np.zeros((4, 16))
positive_vf_basis[0, 8], positive_vf_basis[0, 10] = 1 / np.sqrt(2), -1 / np.sqrt(2)
positive_vf_basis[1, 11], positive_vf_basis[1, 9] = 1 / np.sqrt(2), -1 / np.sqrt(2)
positive_vf_basis[2, 12], positive_vf_basis[2, 14] = 1 / np.sqrt(2), -1 / np.sqrt(2)
positive_vf_basis[3, 15], positive_vf_basis[3, 13] = 1 / np.sqrt(2), -1 / np.sqrt(2)


def orbital_colours(cubical: Cubical, modes: MultiChain, factor: int) -> np.ndarray:
    """RGB magnitudes (`[n_taken, n_lines, 3, nx, ny]`) of `modes` read inside the four-dimensional positive-energy
    `V+F` subspace (`positive_vf_basis`), rotated once over the whole run for maximum colour contrast."""
    from examples.standard_model.fine_structure.shell_render import line_pairs, real_components
    from examples.util import staggered

    coarse = np.einsum("ai,tlixy->tlaxy", positive_vf_basis, real_components(modes, cubical, 1))
    rotation = staggered.component_rotation(line_pairs(coarse), np.eye(4), np.ones((4, 4)))
    fine = np.einsum("ai,tlixy->tlaxy", positive_vf_basis, real_components(modes, cubical, factor))
    return np.abs(np.einsum("ca,tlaxy->tlcxy", rotation[:3], fine))


def flow_frames(cubical: Cubical, modes: MultiChain, factor: int, columns: int) -> Iterator[np.ndarray]:
    """One frame for each value a flow took, of the state shown for each of its lines (`[n_taken, n_lines] MultiChain`, `staggered.displayed_lines`), each line in its own tile, read `factor` times as finely as the vertices inside the positive-energy `V+F` orbital subspace (`orbital_colours`)."""
    return coloured_frames(orbital_colours(cubical, modes, factor), columns)


def mode_still(cubical: Cubical, lines: MultiChain, factor: int, columns: int, window: tuple[int, int]) -> np.ndarray:
    """One picture of the state shown for each of a flow's lines at one value it took (`[n_lines] MultiChain`), each
    line in its own tile of the middle `window` cells of the torus along x and y, read `factor` times as finely as the
    vertices, in the colours of `flow_frames`."""
    taken = lines.map(lambda chain: chain[None])                              # [1, n_lines] MultiChain
    colours = orbital_colours(cubical, taken, factor)                         # [1, n_lines, 3, nx, ny]
    # The window about the middle vertex, from which the places read run.
    middles = np.array(cubical.shape) // 2 * factor
    halves = np.array(window) * factor // 2
    framed = colours[..., middles[0] - halves[0]:middles[0] + halves[0], middles[1] - halves[1]:middles[1] + halves[1]]
    return next(coloured_frames(framed, columns))


def coloured_frames(colours: np.ndarray, columns: int) -> Iterator[np.ndarray]:
    """One frame for each value a flow took, from the colours of each of its lines there (`[n_taken, n_lines, 3, nx, ny]`, non-negative), each line in its own tile with one exposure for all its frames, `columns` tiles across, x across and y up."""
    from examples.standard_model.fine_structure.shell_render import exposure_percentile, tile_gap

    exposures = np.percentile(colours, exposure_percentile, axis=(0, 2, 3, 4), keepdims=True)
    levels = np.clip(colours / np.maximum(exposures, 1e-12), 0.0, 1.0)
    pixels = (255 * np.moveaxis(levels, 2, -1)).round().astype(np.uint8)     # [n_taken, k, nx, ny, 3]
    pixels = np.swapaxes(pixels, 2, 3)[:, :, ::-1]                             # [n_taken, k, ny, nx, 3], y up
    n_taken, k, height, width, _ = pixels.shape
    n_rows = -(-k // columns)
    for frame in range(n_taken):
        canvas = np.zeros((n_rows * height + (n_rows - 1) * tile_gap, columns * width + (columns - 1) * tile_gap, 3), np.uint8)
        for mode in range(k):
            row, column = divmod(mode, columns)
            top, left = row * (height + tile_gap), column * (width + tile_gap)
            canvas[top:top + height, left:left + width] = pixels[frame, mode]
        yield canvas


@charts.style()
def parity_tree_figure(parameters: np.ndarray, energies: planar.Scalar, parities: np.ndarray, bounces: np.ndarray, parameter_label: str) -> Figure:
    """Every carried mode's energy above the mass in units of the well's `omega` against the parameter (`[n_taken]`, `[n_taken, k] Scalar+`), each line coloured along its length by the mode's parity under the half turn (`[n_taken, k]`, red for plus one, blue for minus one, pale between for a mixture), with a ring where two modes bounce (`[n_marks, 2]`, the parameter and the energy)."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    figure, axis = charts.subplots(*shells_size, layout="constrained")
    values = np.asarray(energies.to_array()).reshape(len(parameters), -1)    # [n_taken, k]
    for mode in range(values.shape[1]):
        points = np.stack([parameters, values[:, mode]], axis=-1)            # [n_taken, 2]
        lines = LineCollection(np.stack([points[:-1], points[1:]], axis=1), cmap="coolwarm", norm=Normalize(-1.0, 1.0), linewidths=0.5 * charts.LINE_WIDTH)
        lines.set_array(0.5 * (parities[:-1, mode] + parities[1:, mode]))
        axis.add_collection(lines)
    axis.autoscale_view()
    axis.plot(bounces[:, 0], bounces[:, 1], "o", markersize=2 * charts.MARKER_SIZE, markerfacecolor="none", markeredgecolor=level_ink, markeredgewidth=charts.FRAME_WIDTH)
    axis.set_xlabel(parameter_label)
    axis.set_ylabel("energy above the mass / omega")
    return figure


# Each line's character chart: its size, and the inks of the kinds of cell, those of the colours that read them, and of
# the spin.
character_size = (300, 190)
cell_inks = ("#2563eb", "#dc2626", "#16a34a", "#94a3b8")
cell_labels = ("vertices", "edges along x", "edges along y", "faces")
character_spin_ink = "#0f172a"


@charts.style()
def line_character_figure(parameters: np.ndarray, lines: MultiChain, cubical: Cubical, parities: np.ndarray, multiplicities: list[int], columns: int, parameter_label: str) -> Figure:
    """For each line shown (`[n_taken, n_lines] MultiChain`, the electron on the cells), a chart of its state's
    character against the parameter (`[n_taken]`), `columns` across in the order of the tiles of its animation: the
    share of its density on the vertices, the edges along `x`, the edges along `y` and the faces, and its spin read at
    every site (`shell_render.site_spin`), between minus one and one. Each chart is titled by its line, the number of
    carried modes the line holds (`multiplicities`) and its parity under the half turn (`[n_taken, n_lines]`), the
    same at every value."""
    from examples.standard_model.fine_structure.shell_render import density_components, phase_pairs, site_spin

    red, green, blue = np.moveaxis(density_components(lines, cubical, 1), -4, 0)   # [n_taken, n_lines, 8, nx, ny] each
    by_kind = np.stack([
        (blue[:, :, :4] ** 2).sum(axis=(2, 3, 4)), (red ** 2).sum(axis=(2, 3, 4)),
        (green ** 2).sum(axis=(2, 3, 4)), (blue[:, :, 4:] ** 2).sum(axis=(2, 3, 4)),
    ], axis=-1)                                                               # [n_taken, n_lines, 4]
    shares = by_kind / by_kind.sum(axis=-1, keepdims=True)
    pairs = phase_pairs(lines, cubical, 1)                                    # [n_taken, n_lines, 8, nx, ny]
    spins = np.einsum("tlixy,ij,tljxy->tl", pairs.conj(), site_spin(), pairs).real / (np.abs(pairs) ** 2).sum(axis=(2, 3, 4))
    n_lines = shares.shape[1]
    n_rows = -(-n_lines // columns)
    figure, axes = charts.subplots(columns * character_size[0], n_rows * character_size[1], nrows=n_rows, ncols=columns, sharex=True, sharey=True, layout="constrained")
    for line, axis in enumerate(axes.ravel()):
        axis.axhline(0.0, color=level_ink, linewidth=charts.FRAME_WIDTH)
        for kind in range(len(cell_inks)):
            axis.plot(parameters, shares[:, line, kind], color=cell_inks[kind], label=cell_labels[kind])
        axis.plot(parameters, spins[:, line], color=character_spin_ink, linestyle="--", label="spin")
        parity = "even" if parities[0, line] > 0 else "odd"
        axis.set_title(f"line {line}: {multiplicities[line]} mode{'s' if multiplicities[line] > 1 else ''}, {parity}")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylim(-1.05, 1.05)
    axes[0, 0].legend(loc="lower left", frameon=False, ncols=2)
    figure.supxlabel(parameter_label)
    return figure


# The sweep of the level chart over the field: the size of its frames, and of the chart of its check.
sweep_size = (640, 420)
# The room below the sweep's lowest line and above its highest, as a share of its range of energies.
sweep_floor = 0.04
interpolation_size = (640, 300)


@charts.style()
def interpolation_figure(parameters: np.ndarray, fields: np.ndarray, misses: np.ndarray, limits: tuple[float, float], parameter_label: str) -> Figure:
    """How far each left-out field's energies (`fields`, `[n_left_out]` flux quanta) lie from the straight lines between
    its neighbours' (`misses`, `[n_left_out, n_taken]`, the largest over the modes, in units of the well's `omega`),
    against the parameter (`[n_taken]`), beside the energy one pixel of the sweep's chart spans (its `limits`)."""
    figure, axis = charts.subplots(*interpolation_size, layout="constrained")
    for field, miss in zip(fields, misses):
        axis.plot(parameters, miss, label=f"{field:g} quanta")
    pixel = (limits[1] - limits[0]) / sweep_size[1]
    axis.axhline(pixel, color=level_ink, linestyle="--", linewidth=charts.FRAME_WIDTH, label="one pixel of the sweep")
    axis.set_yscale("log")
    axis.set_xlabel(parameter_label)
    axis.set_ylabel("largest miss / omega")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    return figure


bend_size = (640, 300)


state_check_size = (640, 300)


@charts.style()
def state_interpolation_figure(fields: np.ndarray, changes: np.ndarray) -> Figure:
    """For each left-out field (`fields`, `[n_left_out]` quanta), how far each line's picture read off the straight
    line between its neighbours' states lies from the picture of the state computed there (`changes`, `[n_left_out,
    n_lines]`, the largest change of a pixel's colour, in the picture's 256 levels), a line per tile."""
    figure, axis = charts.subplots(*state_check_size, layout="constrained")
    for line in range(changes.shape[1]):
        axis.plot(fields, changes[:, line], "o-", color=shell_inks[line % len(shell_inks)], label=f"tile {line}")
    axis.set_xlabel("left-out field, in flux quanta")
    axis.set_ylabel("largest colour change, of 255")
    axis.set_ylim(0, None)
    axis.legend(frameon=False, ncols=4)
    axis.spines[["top", "right"]].set_visible(False)
    return figure


fan_size = (260, 300)


@charts.style()
def field_fan_figure(fluxes: np.ndarray, energies: np.ndarray, places: np.ndarray, groups: np.ndarray, shades: np.ndarray) -> Figure:
    """Every line's energy above the mass in units of the well's `omega` against the field (`fluxes`, `[n_fluxes]`
    quanta) at each of a few separations (`energies`, `[n_places, n_fluxes, k]`, at `places`, `[n_places]`), a panel
    a separation, each line drawn through the computed fields, in its group's colour at its shade (`band_ink`)."""
    figure, axes = charts.subplots(len(places) * fan_size[0], fan_size[1], ncols=len(places), sharey=True, layout="constrained")
    for axis, place, fan in zip(axes, places, energies):
        for mode in range(fan.shape[1]):
            axis.plot(fluxes, fan[:, mode], color=band_ink(groups[mode], shades[mode]), linewidth=0.5 * charts.LINE_WIDTH)
        axis.set_title(f"separation {place:g}")
        axis.set_xlabel("field, in flux quanta")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("energy above the mass / omega")
    return figure


def band_ink(group: int, shade: float) -> np.ndarray:
    """The colour of a line of the group `group` (an index into `shell_inks`) at the shade `shade` within it, from 0,
    the group's colour lightened a quarter of the way to white, to 1, darkened to six tenths of its own: every shade
    still reads as the group's colour on white."""
    ink = np.asarray(shell_inks[group % len(shell_inks)])
    light, dark = ink + 0.25 * (1 - ink), 0.6 * ink
    return light + shade * (dark - light)


def _band_legend_handles(groups: np.ndarray, has_rings: bool) -> list:
    """Compact legend handles naming each merged-well shell and its parity (`even` / `odd`), plus the avoided-crossing
    ring where drawn."""
    from matplotlib.lines import Line2D

    handles = []
    for group in sorted(int(g) for g in np.unique(groups)):
        parity = "even (g)" if group % 2 == 0 else "odd (u)"
        handles.append(Line2D([], [], color=band_ink(group, 0.5), linewidth=charts.LINE_WIDTH, label=f"shell {group + 1} · {parity}"))
    if has_rings:
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=2 * charts.MARKER_SIZE, markerfacecolor="none", markeredgecolor=level_ink, markeredgewidth=0.6 * charts.FRAME_WIDTH, alpha=0.7, label="avoided crossing"))
    return handles


def field_sweep_frames(parameters: np.ndarray, energies: np.ndarray, groups: np.ndarray, shades: np.ndarray, limits: tuple[float, float], parameter_label: str, ends: tuple[str, str], rings: list[np.ndarray], fields: np.ndarray | None = None) -> Iterator[np.ndarray]:
    """One frame of the level chart for each field of a sweep: every line's energy above the mass in units of the
    well's `omega` against the parameter (`energies`, `[n_frames, n_taken, k]`, `parameters` `[n_taken]`), in its
    group's colour at its shade (`groups`, `shades`, `[k]` each, `band_ink`), on the same axes in every frame, the
    parameter's two ends named (`ends`) instead of numbered: the parameter's whole
    range edge to edge, and the energies `limits` with a little room below and above; and each frame's avoided
    crossings (`rings`, `[n_frames]` of `[n_rings, 3]`, the parameter, the energy and the ring's strength from 0 to 1)
    ringed thin and faint, wide enough to leave the gap inside in view."""
    from examples.util.animation import capture

    with charts.style():
        figure, axis = charts.subplots(*sweep_size, layout="constrained")
        lines = [axis.plot(parameters, energies[0, :, mode], color=band_ink(groups[mode], shades[mode]), linewidth=0.75 * charts.LINE_WIDTH)[0] for mode in range(energies.shape[2])]
        axis.set_xlim(parameters[0], parameters[-1])
        axis.set_xticks([parameters[0], parameters[-1]], list(ends))
        room = sweep_floor * (limits[1] - limits[0])
        axis.set_ylim(limits[0] - room, limits[1] + room)
        ringed = axis.scatter([], [], s=(3 * charts.MARKER_SIZE) ** 2, facecolors="none", edgecolors=[], linewidths=0.75 * charts.FRAME_WIDTH)
        ink = np.array(to_rgb(level_ink))
        has_rings = any(len(places) > 0 for places in rings)
        axis.legend(handles=_band_legend_handles(groups, has_rings), loc="lower right", frameon=False)
        field_text = axis.text(0.02, 0.96, "", transform=axis.transAxes, ha="left", va="top", color=level_ink) if fields is not None else None
        axis.set_xlabel(parameter_label)
        axis.set_ylabel("energy above the mass / omega")
        axis.spines[["top", "right"]].set_visible(False)
        for index, (frame, places) in enumerate(zip(energies, rings)):
            for mode, line in enumerate(lines):
                line.set_ydata(frame[:, mode])
            ringed.set_offsets(places[:, :2])
            ringed.set_edgecolors(np.concatenate([np.broadcast_to(ink, (len(places), 3)), 0.85 * places[:, 2:3]], axis=1))
            if field_text is not None:
                field_text.set_text(f"{fields[index]:.1f} flux quanta")
            yield capture(figure)


ring_panel_size = (400, 420)


@charts.style()
def ring_figure(parameters: np.ndarray, panels: list[tuple[np.ndarray, np.ndarray]], groups: np.ndarray, shades: np.ndarray, limits: tuple[float, float], titles: list[str]) -> Figure:
    """The level chart at a few fields side by side, each panel's lines (`[n_taken, n_lines]` energies above the mass
    in units of the well's `omega`, against `parameters`) in their group's colour at their shade (`band_ink`) and its
    avoided crossings ringed (`[n_rings, 3]`, the parameter, the energy and the ring's strength from 0 to 1), on the
    same axes, a title per panel."""
    figure, axes = charts.subplots(len(panels) * ring_panel_size[0], ring_panel_size[1], ncols=len(panels), sharey=True, layout="constrained")
    room = sweep_floor * (limits[1] - limits[0])
    ink = np.array(to_rgb(level_ink))
    for index, (axis, (lines, rings), title) in enumerate(zip(axes, panels, titles)):
        for line in range(lines.shape[1]):
            axis.plot(parameters, lines[:, line], color=band_ink(groups[line], shades[line]), linewidth=0.75 * charts.LINE_WIDTH)
        if len(rings) > 0:
            strengths = rings[:, 2:3] if rings.shape[1] >= 3 else np.ones((len(rings), 1))
            edgecolors = np.concatenate([np.broadcast_to(ink, (len(rings), 3)), 0.85 * strengths], axis=1)
            axis.scatter(rings[:, 0], rings[:, 1], s=(3 * charts.MARKER_SIZE) ** 2, facecolors="none", edgecolors=edgecolors, linewidths=0.75 * charts.FRAME_WIDTH)
        axis.set_xlim(parameters[0], parameters[-1])
        axis.set_ylim(limits[0] - room, limits[1] + room)
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
        if index == 0:
            axis.legend(handles=_band_legend_handles(groups, True), loc="lower right", frameon=False)
    axes[0].set_ylabel("energy above the mass / omega")
    return figure


@charts.style()
def level_tree_figure(parameters: np.ndarray, energies: planar.Scalar, levels: list[np.ndarray], shells: list[np.ndarray], bounces: np.ndarray, parameter_label: str) -> Figure:
    """Every level against the parameter its modes were carried along (`[n_taken]`), as `write_level_tree` of `geometric_calculus/discrete/plotting.py` draws it: a level is a set of carried modes (`levels`, indices into the modes), its line the mean of their energies above the mass in units of the well's `omega` (`[n_taken, k] Scalar+`), coloured by the shell it started in (`shells`, sets of levels), and a ring marks each place where two modes bounce off each other (`[n_marks, 2]`, the parameter and the energy)."""
    figure, axis = charts.subplots(*shells_size, layout="constrained")
    values = np.asarray(energies.to_array())                                  # [n_taken, k]
    for shell, members in enumerate(shells):
        for level in members:
            axis.plot(parameters, values[:, levels[level]].mean(axis=1), color=shell_inks[shell % len(shell_inks)], linewidth=0.5 * charts.LINE_WIDTH)
    axis.plot(bounces[:, 0], bounces[:, 1], "o", markersize=2 * charts.MARKER_SIZE, markerfacecolor="none", markeredgecolor=level_ink, markeredgewidth=charts.FRAME_WIDTH)
    axis.set_xlabel(parameter_label)
    axis.set_ylabel("energy above the mass / omega")
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def density_distances(run: list[MultiChain]) -> np.ndarray:
    """How far the density of each field of `run` (`[n_frames]` of `MultiChain`), read on every cell, lies from the first field's, over the size of the first (`[n_frames]`)."""
    densities = np.stack([
        np.concatenate([
            np.asarray((planar.electron_metric(cells) & cells).select[0].batch().to_array(), dtype=np.float64).ravel()
            for _, cells in electron.items()
        ])
        for electron in run
    ])                                                                        # [n_frames, n_cells]
    return np.linalg.norm(densities - densities[0], axis=1) / np.linalg.norm(densities[0])


@charts.style()
def exact_modes_figure(energies: planar.Scalar, residuals: planar.Scalar, runs: list[list[MultiChain]]) -> Figure:
    """On the left, what one step of the leapfrog leaves outside each exact mode's turning, over the mode's size, against the mode's energy (`[k] Scalar+` each). On the right, how far the density of each run (`[2][n_frames + 1]` of `MultiChain`, one loop and the field that would follow it; without a field in black, in the field in orange) lies from its first frame's, over the size of the first, frame by frame. Both are on logarithmic scales."""
    figure, (modes_axis, loop_axis) = charts.subplots(*exact_size, ncols=2, layout="constrained")
    modes_axis.semilogy(np.asarray(energies.to_array()).ravel(), np.asarray(residuals.to_array()).ravel(), "o", color=level_ink)
    modes_axis.set_ylim(residual_range)
    modes_axis.set_xlabel("energy of the exact mode")
    modes_axis.set_ylabel("residual of one step")
    for run, ink, label in zip(runs, run_inks, run_labels):
        loop_axis.semilogy(np.arange(1, len(run)), density_distances(run)[1:], color=ink, label=label)
    loop_axis.set_xlabel("frame")
    loop_axis.set_ylabel("change of the density")
    loop_axis.legend(frameon=False)
    for axis in (modes_axis, loop_axis):
        axis.spines[["top", "right"]].set_visible(False)
    return figure


def spin_frames(
    cubical: Cubical,
    positions: planar.SpacePoint,
    states: Iterable[tuple[tuple[MultiChain, MultiChain], ...]],
) -> Iterator[np.ndarray]:
    """Each yielded native RGB frame places side-by-side panels, one for each case of a state (a pair of its spin-up and spin-down parts for each case), of the spin-up (cyan) and spin-down (coral) densities, exposed against the peak of the first frame."""
    places = sample_places(cubical, positions)                                # [n_samples] SpacePoint-
    display_topology = Simplicial.grid(tuple(n * refinement for n in cubical.shape))
    camera = well_camera(positions)
    spacer = np.full((n_pixels, panel_gap, 3), 255, dtype=np.uint8)
    exposure = None
    for cases in states:
        samples = np.array([[density(part, cubical).ravel() for part in parts] for parts in cases])   # [n_cases, 2, n_samples]
        if exposure is None:
            exposure = max(float(samples.max()), 1e-12)
        scaled = np.clip(samples / exposure, 0, 1)                            # [n_cases, 2, n_samples]
        rgb = np.clip(np.einsum("csv,sk->cvk", scaled, spin_inks), 0, 1)      # [n_cases, n_samples, 3]
        panels = [
            black_composite(drawing.composited([contours.picture(places, display_topology, np.zeros(places.shape[0]), panel_rgb, camera)]))
            for panel_rgb in rgb
        ]
        yield np.concatenate([piece for panel in panels for piece in (panel, spacer)][:-1], axis=1)
