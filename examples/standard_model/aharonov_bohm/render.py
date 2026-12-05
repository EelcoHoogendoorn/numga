"""This module renders the Aharonov–Bohm ring setup, the electron across the ring, and the meeting-axis
interference fringe against magnetic flux.

The electron is drawn in the colours of the planar electrons on the cells: every one of its sixteen real components at
a site, the four of the edges along `x`, of the edges along `y`, of the vertices and of the faces, is brought from its
cell to places `refinement` times as fine as the vertices by a shift in the torus's Fourier basis
(`examples.util.staggered.brought_to_sites`), and red, green and blue are the sizes of three real combinations of
them, one choice for the whole run and both fluxes (`staggered.component_rotation`), turned for the most colours in
every frame at a steady brightness. Red reads only the components the mirror across the meeting axis keeps, those of
the vertices and of the edges along `x`, and green and blue only those it turns over, those of the edges along `y` and
of the faces, so that where the two arms meet the colour says which of them add up on the axis: red at zero flux, and
at half a flux quantum a dark node between red lobes, where green and blue carry what is left. The panel of the second flux is seen in a mirror across the meeting axis's normal, so that the
two meeting places face each other across the gap."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.aharonov_bohm import core
from examples.util import charts, staggered
from examples.util.panels import image_figure
from numga import stack
from numga.chains import MultiChain
from numga.render import Camera, contours, drawing, simplices
from numga.topology import Cubical, Simplicial

smv = core.smv
mv = core.mv
# Per-panel pixel width, gap between side-by-side panels, stroke width for cut links, and brightness percentile.
n_pixels, panel_gap = 260, 8
cut_width = 2.5
exposure_percentile = 99.3
fringe_size = (340, 250)
# How many times as finely as the vertices the electron's components are read, and the four internal blades an even
# element of `t- s+ a+` has a component on.
refinement = 2
internal_blades = stack((mv.scalar(), mv.ts, mv.ta, mv.sa))                   # [4] Electron+
# The rotation of a site's sixteen real components (`real_components`) the colouring turns from: its first three rows
# pick the scalar parts of the vertices, where the pulse starts, of the edges along `y` and of the faces.
shown_components = (8, 4, 12)
first_components = np.eye(16)[list(shown_components) + [index for index in range(16) if index not in shown_components]]   # [16, 16]
# The components the mirror across the meeting axis keeps, those of the edges along `x` and of the vertices, and those it
# turns over, of the edges along `y` and of the faces: the colouring turns each set only within itself.
kept = np.isin(np.arange(16) // 4, (0, 2))                                    # [16]
mixing = (kept[:, None] == kept[None, :]).astype(float)                       # [16, 16]


def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA image into `uint8` RGB pixels."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def grid_camera(positions: core.SpacePoint, across: core.SpacePlane) -> Camera:
    """The orthographic camera reading `across` and `y` frames the periodic vertex grid flush to its boundary; read
    across `-x`, it sees the grid in a mirror."""
    readings = stack((across, smv.y))[:, None] & positions.batch()[None, :]   # [2, V] Scalar+
    low, high = readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array()
    centre = 0.5 * (low + high)
    half_span = 0.5 * (high - low)
    return Camera(across, smv.y, 0 * smv.x, 0 * smv.x, 1.0, centre, half_span, n_pixels)


def sample_places(cubical: Cubical, positions: core.SpacePoint) -> core.SpacePoint:
    """The places `refinement` times as fine as the vertices of `cubical` along each axis, from its first vertex on and
    in the order `staggered.brought_to_sites` reads them (`[n_samples] SpacePoint-`)."""
    vertices = positions.batch()                                              # [V] SpacePoint-
    # The steps to the next vertex along the first axis and along the second, in the vertices' `'ij'` order.
    across, up = vertices[cubical.shape[1]] - vertices[0], vertices[1] - vertices[0]   # [] SpacePoint-, [] SpacePoint-
    steps_across, steps_up = np.meshgrid(*(np.arange(n * refinement) / refinement for n in cubical.shape), indexing="ij")
    return vertices[0] + steps_across.ravel() * across + steps_up.ravel() * up


def real_components(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The real components of `electron` (`[...] MultiChain`) at the vertices, read `factor` times as finely
    (`[..., 16, *shape * factor]`): the four of the edges along `x`, the four of the edges along `y`, the four of the
    vertices and the four of the faces, each through `1`, `ts`, `ta` and `sa`, in the order of
    `fine_structure.shell_render.real_components`."""

    def components(cells: core.Electron) -> np.ndarray:
        # The coefficients on the internal blades (`[4, ..., N]`), read by pairing through the positive duality.
        return np.stack([
            np.asarray((core.electron_metric(internal_blades[index]) & cells.batch()).select[0].to_array(), dtype=np.float64)
            for index in range(internal_blades.shape[0])
        ])

    edges = staggered.brought_to_sites(components(electron[1]), cubical, 1, factor)   # [4, ..., 2, *shape * factor]
    vertices = staggered.brought_to_sites(components(electron[0]), cubical, 0, factor)[..., 0, :, :]   # [4, ..., *shape * factor]
    faces = staggered.brought_to_sites(components(electron[2]), cubical, 2, factor)[..., 0, :, :]
    kinds = staggered.cell_kinds(cubical, 1)                                  # [2, 2]
    along_x, along_y = (int(np.flatnonzero((kinds == axis).all(axis=1))[0]) for axis in ([1, 0], [0, 1]))
    parts = (edges[..., along_x, :, :], edges[..., along_y, :, :], vertices, faces)
    return np.concatenate([np.moveaxis(part, 0, -cubical.n_dim - 1) for part in parts], axis=-cubical.n_dim - 1)


def ring_figure(cubical: Cubical, positions: core.SpacePoint, vertex_masses: core.Scalar, crossing: np.ndarray) -> Figure:
    """Draws the confining vertex mass beside the flux-cut edges."""
    V = cubical.n_vertices
    display_topology = Simplicial.grid(cubical.shape)
    camera = grid_camera(positions, smv.x)
    points = positions.batch()
    grey = np.asarray(vertex_masses.batch().to_array()) / max(float(vertex_masses.batch().max().to_array()), 1e-12)
    mass_colours = np.broadcast_to(grey[:, None], (V, 3))
    mass_panel = black_composite(drawing.composited([
        contours.picture(points, display_topology, np.zeros(V), mass_colours, camera)
    ]))
    cut_topology = Simplicial(V, cubical.elements[1][crossing])
    cut_panel = black_composite(drawing.composited([
        simplices.strokes(points, cut_topology, np.ones(3), cut_width, camera)
    ]))
    spacer = np.full((n_pixels, panel_gap, 3), 255, dtype=np.uint8)
    return image_figure(np.concatenate((mass_panel, spacer, cut_panel), axis=1))


def electron_frames(cubical: Cubical, positions: core.SpacePoint, electrons: Iterable[MultiChain]) -> Iterator[np.ndarray]:
    """Yields side-by-side RGB frames of the electron at the two shown fluxes (each of `electrons` a `[2] MultiChain`),
    the second seen in a mirror, red, green and blue the sizes of three real combinations of all of a site's
    components, one choice for the whole run and both fluxes (`staggered.component_rotation`, turned from
    `first_components` within the sets `mixing` keeps apart), under one exposure for each colour for the whole run."""
    from examples.standard_model.fine_structure.shell_render import line_pairs, rotated_sizes

    recording = list(electrons)
    # The choice weighs moments over the sites of every frame, which the vertices give without the finer reading.
    rotation = staggered.component_rotation(line_pairs(np.stack([real_components(electron, cubical, 1) for electron in recording])), first_components, mixing)   # [16, 16]
    rotations = np.stack((rotation, rotation))                                # [2, 16, 16]
    sizes = np.stack([rotated_sizes(real_components(electron, cubical, refinement)[None], rotations)[0] for electron in recording])   # [n_frames, 2, 3, *shape * refinement]
    # One exposure for each colour, so that the components the mirror turns over read as brightly as those it keeps.
    exposures = np.maximum(np.percentile(sizes, exposure_percentile, axis=(0, 1, 3, 4), keepdims=True)[0, 0], 1e-12)   # [3, 1, 1]
    places = sample_places(cubical, positions)                                # [n_samples] SpacePoint-
    display_topology = Simplicial.grid(tuple(n * refinement for n in cubical.shape))
    cameras = (grid_camera(positions, smv.x), grid_camera(positions, -smv.x))
    spacer = np.full((n_pixels, panel_gap, 3), 255, dtype=np.uint8)
    for frame in sizes:
        panels = [
            black_composite(drawing.composited([contours.picture(
                places, display_topology, np.zeros(places.shape[0]), np.clip((colours / exposures).reshape(3, -1).T, 0, 1), camera,
            )]))
            for colours, camera in zip(frame, cameras)
        ]
        yield np.concatenate((panels[0], spacer, panels[1]), axis=1)


@charts.style()
def fringe_figure(fluxes: np.ndarray, brightness: core.Scalar, two_arms: core.Scalar) -> Figure:
    """Draws the meeting-axis arrival brightness against magnetic flux in turns over the two-arm
    interference curve."""
    figure, axis = charts.subplots(*fringe_size, layout="constrained")
    turns = fluxes / (2 * np.pi)
    axis.plot(turns, np.asarray(two_arms.to_array()), color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    axis.plot(turns, np.asarray(brightness.to_array()), linestyle="none", marker="o", markersize=charts.MARKER_SIZE)
    axis.set_ylim(0, None)
    axis.set_xticks([0, 0.5, 1])
    axis.set_yticks([0, 0.5, 1])
    axis.set_xlabel("flux through the tube, in turns")
    axis.set_ylabel("brightness at the meeting")
    axis.spines[["top", "right"]].set_visible(False)
    return figure
