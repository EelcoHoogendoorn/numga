"""This module draws figures and animations of an electron on two mass-sign walls, showing the wall
mass across the periodic torus, the two chiral halves in red and blue, and the bound fermion's
energy against wall separation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.domain_wall import planar
from examples.util import charts
from examples.util.panels import image_figure
from numga import stack
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

smv = planar.smv
# The lower wall's bound half in red and the upper wall's bound half in blue.
half_inks = np.array([[1.0, 0.25, 0.1], [0.1, 0.45, 1.0]])                    # [2, 3]
# Positive mass in orange and negative mass in blue, around mid-grey at zero mass.
mass_ink = 0.45 * np.array([1.0, 0.0, -1.0])                                  # [3]
# Panel width in pixels and vertical gap between stacked panels.
n_pixels, panel_gap = 256, 8
distance_size = (360, 260)


def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA image (`[rows, cols, 4]`) into `uint8` RGB bytes."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def grid_camera(positions: planar.SpacePoint) -> Camera:
    """This orthographic camera frames the periodic vertex grid (`SpacePoint-[V]`) tightly."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]    # [2, V] SpaceScalar+
    low, high = readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array()
    centre = 0.5 * (low + high)
    half_span = 0.5 * (high - low)
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, centre, half_span, n_pixels)


def mass_figure(
    cubical: Cubical,
    positions: planar.SpacePoint,
    vertex_masses: planar.Scalar,
    mass: float,
) -> Figure:
    """Draws the vertex mass across the planar torus (`Scalar+[V]`), shaded orange where positive,
    blue where negative, and grey along the two zero-mass walls."""
    V, _, _ = cubical.n_elements
    display_topology = Simplicial.grid(cubical.shape)
    camera = grid_camera(positions)
    values = np.asarray(vertex_masses.batch().to_array()) / mass              # [V]
    colours = np.clip(0.5 + values[:, None] * mass_ink[None, :], 0, 1)        # [V, 3]
    rendered = black_composite(drawing.composited([
        contours.picture(positions.batch(), display_topology, np.zeros(V), colours, camera)
    ]))
    return image_figure(rendered)


def halves_frames(
    cubical: Cubical,
    positions: planar.SpacePoint,
    strengths: Iterable[planar.Scalar],
) -> Iterator[np.ndarray]:
    """Yields stacked RGB frames for `[2, n_cases] Scalar+[V]`, showing the lower wall's bound half
    in red and the upper wall's bound half in blue, with cases stacked vertically and exposed
    against the first frame's peak strength."""
    V, _, _ = cubical.n_elements
    display_topology = Simplicial.grid(cubical.shape)
    camera = grid_camera(positions)
    points = positions.batch()
    spacer = np.full((panel_gap, n_pixels, 3), 255, dtype=np.uint8)
    exposure = None
    for state in strengths:
        samples = np.asarray(state.batch().to_array())                        # [2, n_cases, V]
        if exposure is None:
            exposure = max(float(samples.max()), 1e-12)
        colours = np.clip(np.einsum("hcv,hk->cvk", np.clip(samples / exposure, 0, 1), half_inks), 0, 1)
        panels = [
            black_composite(drawing.composited([contours.picture(points, display_topology, np.zeros(V), panel_rgb, camera)]))
            for panel_rgb in colours
        ]
        yield np.concatenate([piece for panel in panels for piece in (panel, spacer)][:-1], axis=0)


@charts.style()
def distance_figure(distances: np.ndarray, energies: planar.Scalar, ratios: np.ndarray) -> Figure:
    """Draws the lowest bound fermion energy (`[n_distances] Scalar+`) against wall separation,
    normalized to the closest pair on a logarithmic scale, with observed charged-lepton mass
    `ratios` as horizontal reference lines."""
    figure, axis = charts.subplots(*distance_size, layout="constrained")
    values = np.asarray(energies.to_array())                                  # [n_distances]
    for ratio in ratios:
        axis.axhline(ratio, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    axis.semilogy(
        distances - distances[0],
        values / values[0],
        linestyle="none",
        marker="o",
        markersize=charts.MARKER_SIZE,
    )
    axis.set_xlabel("further distance between the walls")
    axis.set_ylabel("mass, as a share")
    axis.spines[["top", "right"]].set_visible(False)
    return figure
