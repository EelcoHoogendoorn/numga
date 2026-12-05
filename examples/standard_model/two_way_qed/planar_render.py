"""This module renders GPU frames and a separation chart for two charged relativistic electrons on a
periodic planar cubical torus."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.standard_model.two_way_qed import planar
from examples.util import charts
from numga import stack
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

smv = planar.smv

# First electron in cyan and second electron in coral, with gamma lift keeping dispersing clouds legible.
electron_inks = np.array([to_rgb("#06b6d4"), to_rgb("#f97316")])              # [2, 3]
density_gamma = 0.55
# Horizontal resolution per panel in pixels and white divider height between stacked cases.
panel_width, panel_gap = 240, 8
chart_size = (360, 240)


def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA image into `uint8` RGB pixels."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def grid_camera(positions: planar.SpacePoint) -> Camera:
    """The orthographic camera frames the torus vertex positions at `panel_width`."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]    # [2, V] Scalar+
    low, high = readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array()
    centre = 0.5 * (low + high)
    half_span = 0.5 * (high - low)
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, centre, half_span, panel_width)


def electron_frames(
    cubical: Cubical,
    positions: planar.SpacePoint,
    densities: Iterable[planar.Scalar],
) -> Iterator[np.ndarray]:
    """Yields one vertically stacked RGB frame per state's lifted vertex densities, drawing the first
    electron in cyan and the second in coral against the initial peak density."""
    V = cubical.n_vertices
    display_topology = Simplicial.grid(cubical.shape)
    camera = grid_camera(positions)
    points = positions.batch()                                                # [V] SpacePoint-
    spacer = np.full((panel_gap, camera.shape[1], 3), 255, dtype=np.uint8)
    exposure = None
    for state in densities:
        samples = np.asarray(state.batch().to_array())                        # [n_cases, 2, V]
        if exposure is None:
            exposure = max(float(samples.max()), 1e-12)
        levels = np.clip(samples / exposure, 0, 1) ** density_gamma           # [n_cases, 2, V]
        colours = np.clip(np.einsum("csv,sk->cvk", levels, electron_inks), 0, 1)  # [n_cases, V, 3]
        panels = [
            black_composite(drawing.composited([contours.picture(points, display_topology, np.zeros(V), panel_rgb, camera)]))
            for panel_rgb in colours
        ]
        yield np.concatenate([piece for panel in panels for piece in (panel, spacer)][:-1], axis=0)


@charts.style()
def distances_figure(times: np.ndarray, distances: planar.Scalar) -> Figure:
    """Draws the horizontal distance between the two electrons' centres against time for opposite
    charges, like charges, and uncharged electrons."""
    figure, axis = charts.subplots(*chart_size, layout="constrained")
    for apart, name in zip(np.asarray(distances.to_array()).T, ("opposite charges", "like charges", "no charge")):
        axis.plot(times, apart, label=name)
    axis.set_ylim(0, None)
    axis.set_xlabel("time")
    axis.set_ylabel("distance between centres")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    return figure
