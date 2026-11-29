"""This module renders the Aharonov–Bohm ring setup, electron grade strengths across the ring, and
the meeting-axis interference fringe against magnetic flux."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.particles.aharonov_bohm import core
from examples.util import charts
from examples.util.panels import image_figure
from numga import stack
from numga.render import Camera, contours, drawing, simplices
from numga.topology import Cubical, Simplicial

smv = core.smv
# Per-panel pixel width, gap between side-by-side panels, stroke width for cut links, and brightness percentile.
n_pixels, panel_gap = 260, 8
cut_width = 2.5
exposure_percentile = 99.3
fringe_size = (340, 250)


def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA image into `uint8` RGB pixels."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def grid_camera(positions: core.SpacePoint) -> Camera:
    """The orthographic camera frames the periodic vertex grid flush to its boundary."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]     # [2, V] Scalar+
    low, high = readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array()
    centre = 0.5 * (low + high)
    half_span = 0.5 * (high - low)
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, centre, half_span, n_pixels)


def ring_figure(cubical: Cubical, positions: core.SpacePoint, vertex_masses: core.Scalar, crossing: np.ndarray) -> Figure:
    """Draws the confining vertex mass beside the flux-cut edges."""
    V, _, _ = cubical.n_elements
    display_topology = Simplicial.grid(cubical.shape)
    camera = grid_camera(positions)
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


def electron_frames(cubical: Cubical, positions: core.SpacePoint, strengths: Iterable[core.Scalar]) -> Iterator[np.ndarray]:
    """Yields side-by-side RGB frames mapping x-edges to red, y-edges to green, vertices to blue,
    and faces to amber against the exposure of the first frame."""
    V, _, _ = cubical.n_elements
    display_topology = Simplicial.grid(cubical.shape)
    camera = grid_camera(positions)
    points = positions.batch()
    spacer = np.full((n_pixels, panel_gap, 3), 255, dtype=np.uint8)
    exposure = None
    for state in strengths:
        x_part, y_part, vertex_part, face_part = np.asarray(state.batch().to_array())   # [n_cases, V] each
        rgb = np.stack((x_part + 0.35 * face_part, y_part + 0.35 * face_part, vertex_part), axis=-1)   # [n_cases, V, 3]
        if exposure is None:
            exposure = max(float(np.percentile(rgb, exposure_percentile)), 1e-12)
        colours = np.clip(rgb / exposure, 0, 1)                               # [n_cases, V, 3]
        panels = [
            black_composite(drawing.composited([contours.picture(points, display_topology, np.zeros(V), panel_rgb, camera)]))
            for panel_rgb in colours
        ]
        yield np.concatenate([piece for panel in panels for piece in (panel, spacer)][:-1], axis=1)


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
