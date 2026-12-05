"""This module draws GPU-rendered bonding and antibonding orbitals over the cubical torus in the blade colours of `geometric_calculus/discrete/plotting.py`, alongside the molecule's Morse energy curve against proton separation and a chart of the exact modes of the leapfrog beside how far each orbital's run moves from its first frame.

Red, green and blue are the magnitudes of the electron's components through `xt`, `yt` and the charge plane `sa`, which sit on the edges along `x`, the edges along `y` and the vertices. Each is brought from its cells to common places `refinement` times as fine as the vertices by a shift in the torus's Fourier basis (`examples.util.staggered.brought_to_sites`) before its magnitude is taken, and the whole recording shares one exposure, the `exposure_percentile`th percentile of its readings, on a black background.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.hydrogen_molecule import planar
from examples.util import charts, staggered
from numga import stack
from numga.chains import MultiChain
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

mv = planar.mv
smv = planar.smv

# Per-panel pixel size, viewport share framing the molecule tightly, and the gap between panels.
n_pixels, view_share, panel_gap = 256, 0.62, 8
# How many times as finely as the vertices the components are read, and the percentile of the recording's readings
# that sets its exposure.
refinement = 2
exposure_percentile = 99.3
# The four internal blades an even element of `t- s+ a+` has a component on.
internal_blades = stack((mv.scalar(), mv.ts, mv.ta, mv.sa))                   # [4] Electron+
# Chart dimensions and curve colours, and the gap between the tiles of the flow's modes.
tile_gap = 4
chart_size = (380, 250)
bonding_colour, antibonding_colour = "#1d4ed8", "#c2410c"
# The chart of the exact modes and the orbitals' loops, two panels side by side, the residuals drawn from round-off to
# the size of a mode itself.
exact_size = (640, 260)
residual_range = (1e-16, 1.0)


# --- plumbing -------------------------------------------------------------------------
def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA render (`[n_pixels, n_pixels, 4]`) to `uint8` RGB."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def bond_camera(positions: planar.SpacePoint) -> Camera:
    """An orthographic camera centres on the molecule midpoint and frames the orbitals tightly."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]    # [2, V] Scalar+
    half_span = view_share * np.minimum(-readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array())
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, np.zeros(2), half_span, n_pixels)


def sample_places(cubical: Cubical, positions: planar.SpacePoint) -> planar.SpacePoint:
    """The places `refinement` times as fine as the vertices of `cubical` along each axis, from its first vertex on and in the order `staggered.brought_to_sites` reads them (`[n_samples] SpacePoint-`)."""
    vertices = positions.batch()                                              # [V] SpacePoint-
    # The steps to the next vertex along the first axis and along the second, in the vertices' `'ij'` order.
    across, up = vertices[cubical.shape[1]] - vertices[0], vertices[1] - vertices[0]   # [] SpacePoint-, [] SpacePoint-
    steps_across, steps_up = np.meshgrid(*(np.arange(n * refinement) / refinement for n in cubical.shape), indexing="ij")
    return vertices[0] + steps_across.ravel() * across + steps_up.ravel() * up


def components(cells: planar.Electron) -> np.ndarray:
    """The coefficients of the electron's values on cells (`[...] Electron+[N]`) on the internal blades `1`, `ts`, `ta` and `sa` (`[4, ..., N]`)."""
    return np.stack([
        np.asarray((planar.electron_metric(internal_blades[index]) & cells.batch()).select[0].to_array(), dtype=np.float64)
        for index in range(internal_blades.shape[0])
    ])


def blade_readings(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The signed components of `electron` (`[...] MultiChain`) through `xt`, `yt` and `sa` (`[..., 3, *shape * factor]`), which are its scalar parts on the edges along `x` and along `y` and its `sa` parts on the vertices, brought from their cells to places `factor` times as fine as the vertices of `cubical`."""
    along_edges = staggered.brought_to_sites(components(electron[1])[0], cubical, 1, factor)   # [..., 2, *shape * factor]
    at_vertices = staggered.brought_to_sites(components(electron[0])[3], cubical, 0, factor)   # [..., 1, *shape * factor]
    return np.concatenate((along_edges, at_vertices), axis=-cubical.n_dim - 1)


def real_components(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The real components of `electron` (`[...] MultiChain`) at the vertices, read `factor` times as finely
    (`[..., 16, *shape * factor]`): the four of the edges along `x`, the four of the edges along `y`, the four of the
    vertices and the four of the faces, each through `1`, `ts`, `ta` and `sa` (`components`), in the order of
    `fine_structure.shell_render.real_components`."""
    edges = staggered.brought_to_sites(components(electron[1]), cubical, 1, factor)   # [4, ..., 2, *shape * factor]
    vertices = staggered.brought_to_sites(components(electron[0]), cubical, 0, factor)[..., 0, :, :]   # [4, ..., *shape * factor]
    faces = staggered.brought_to_sites(components(electron[2]), cubical, 2, factor)[..., 0, :, :]
    parts = (edges[..., 0, :, :], edges[..., 1, :, :], vertices, faces)
    return np.concatenate([np.moveaxis(part, 0, -cubical.n_dim - 1) for part in parts], axis=-cubical.n_dim - 1)


def orbital_frames(
    cubical: Cubical,
    positions: planar.SpacePoint,
    states: Iterable[tuple[MultiChain, MultiChain]],
) -> Iterator[np.ndarray]:
    """Each yielded native RGB frame places the bonding orbital on the left beside the antibonding orbital on the right, red, green and blue the magnitudes of their components through `xt`, `yt` and `sa`, under one exposure for the whole recording of `states`."""
    recording = np.abs(np.array([[blade_readings(electron, cubical, refinement) for electron in pair] for pair in states]))   # [n_frames, 2, 3, *shape * refinement]
    exposure = max(float(np.percentile(recording, exposure_percentile)), 1e-12)
    places = sample_places(cubical, positions)                                # [n_samples] SpacePoint-
    display_topology = Simplicial.grid(tuple(n * refinement for n in cubical.shape))
    camera = bond_camera(positions)
    spacer = np.zeros((n_pixels, panel_gap, 3), dtype=np.uint8)
    for frame in recording:
        panels = []
        for readings in frame:
            colours = np.clip(readings.reshape(3, -1).T / exposure, 0.0, 1.0)  # [n_samples, 3]
            picture = contours.picture(places, display_topology, np.zeros(places.shape[0]), colours, camera)
            panels.append(black_composite(drawing.composited([picture])))
        yield np.concatenate((panels[0], spacer, panels[1]), axis=1)


def loop_distances(run: list[MultiChain]) -> tuple[np.ndarray, np.ndarray]:
    """How far each field of `run` (`[n_frames]` of `MultiChain`) lies from the first field, and how far its density, read on every cell, lies from the first field's density, each over the size of the first (`[n_frames]`, `[n_frames]`)."""
    first = run[0]
    fields = np.array([
        float((planar.electron_metric(electron - first) & (electron - first)).select[0].to_array()) for electron in run
    ]) / float((planar.electron_metric(first) & first).select[0].to_array())
    densities = np.stack([
        np.concatenate([
            np.asarray((planar.electron_metric(cells) & cells).select[0].batch().to_array(), dtype=np.float64).ravel()
            for _, cells in electron.items()
        ])
        for electron in run
    ])                                                                        # [n_frames, n_cells]
    return np.sqrt(fields), np.linalg.norm(densities - densities[0], axis=1) / np.linalg.norm(densities[0])


@charts.style()
def exact_modes_figure(energies: list[planar.Scalar], residuals: list[planar.Scalar], runs: list[list[MultiChain]]) -> Figure:
    """On the left, what one step of the leapfrog leaves outside each exact mode's turning, over the mode's size, against the mode's energy (`[k] Scalar+` each, one pair for the bonding level in blue and one for the antibonding level in orange). On the right, how far each orbital's run (`[2][n_frames + 1]` of `MultiChain`, one loop and the field that would follow it) lies from its first frame, over the size of the first, frame by frame: the field as solid lines, and its density, read on every cell, as dashed lines. Both are on logarithmic scales."""
    figure, (modes_axis, loop_axis) = charts.subplots(*exact_size, ncols=2, layout="constrained")
    for level_energies, level_residuals, run, colour, label in zip(
        energies, residuals, runs, (bonding_colour, antibonding_colour), ("bonding", "antibonding"),
    ):
        modes_axis.semilogy(np.asarray(level_energies.to_array()).ravel(), np.asarray(level_residuals.to_array()).ravel(), "o", color=colour)
        fields, densities = loop_distances(run)
        loop_axis.semilogy(np.arange(1, len(run)), fields[1:], color=colour, label=f"{label}, field")
        loop_axis.semilogy(np.arange(1, len(run)), densities[1:], color=colour, linestyle="--", label=f"{label}, density")
    modes_axis.set_ylim(residual_range)
    modes_axis.set_xlabel("energy of the exact mode")
    modes_axis.set_ylabel("residual of one step")
    loop_axis.set_xlabel("frame")
    loop_axis.set_ylabel("change from the first frame")
    loop_axis.legend(frameon=False)
    for axis in (modes_axis, loop_axis):
        axis.spines[["top", "right"]].set_visible(False)
    return figure


@charts.style()
def energies_figure(separations: np.ndarray, energies: planar.Scalar, n_bonding: int, bounces: np.ndarray, mass: float) -> Figure:
    """This chart plots the molecule's energy in every carried mode (`[n_taken, k] Scalar+`, the first `n_bonding` modes those of the bonding level at the closest separation) against the proton separation, one line for each mode, in units of `mass` above the lowest energy the chart holds, and a ring marks each place where two modes bounce off each other (`[n_marks, 2]`, the separation and the energy), as `write_level_tree` of `geometric_calculus/discrete/plotting.py` marks them."""
    figure, axis = charts.subplots(*chart_size, layout="constrained")
    values = np.asarray(energies.to_array()) / mass                           # [n_taken, k]
    lowest = values.min()
    relative = values - lowest
    for mode in range(values.shape[1]):
        axis.plot(separations, relative[:, mode], color=bonding_colour if mode < n_bonding else antibonding_colour, linewidth=charts.LINE_WIDTH)
    axis.plot(bounces[:, 0], bounces[:, 1] / mass - lowest, "o", markersize=2 * charts.MARKER_SIZE, markerfacecolor="none", markeredgecolor="#0f172a", markeredgewidth=charts.FRAME_WIDTH)
    for mode, colour, label in ((0, bonding_colour, "bonding"), (n_bonding, antibonding_colour, "antibonding")):
        axis.annotate(label, (separations[1], relative[1, mode]), xytext=(8, 0), textcoords="offset points", color=colour, va="center")
    axis.set_xlabel("separation of the protons, in steps")
    axis.set_ylabel("energy over mass")
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def flow_frames(cubical: Cubical, modes: MultiChain, factor: int, columns: int) -> Iterator[np.ndarray]:
    """One frame for each separation the flow took, of the state shown for each of its lines (`[n_taken, n_lines] MultiChain`, `staggered.displayed_lines`), read `factor` times as finely as the vertices: red, green and blue the sizes of three real combinations of all of a site's components read at one phase, one choice for every tile, turned from `xt`, `yt` and `sa` for the most colours in every frame at a steady brightness (`fine_structure.shell_render.shared_components`), each mode in its own tile with one exposure for all its frames, `columns` tiles across, x across and y up."""
    from examples.standard_model.fine_structure.shell_render import rotated_sizes, shared_components

    # The choice weighs moments over the sites of every frame, which the vertices give without the finer reading.
    samples = rotated_sizes(real_components(modes, cubical, factor), shared_components(real_components(modes, cubical, 1)))   # [n_taken, k, 3, nx, ny]
    exposures = np.percentile(samples, exposure_percentile, axis=(0, 2, 3, 4), keepdims=True)
    levels = np.clip(samples / np.maximum(exposures, 1e-12), 0.0, 1.0)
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
