"""Pictures of planar nucleons drawing the pion field's internal plane in colour across the periodic grid via
`numga.render`, case by case, together with the separation between two nucleons against time."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.nuclear_skyrmions import planar
from examples.util import charts, panels
from numga import NumpyContext, stack
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

smv = NumpyContext(planar.space).multivector

# The internal planes the field is read along: the vacuum's, and the two it tilts towards.
read_planes = stack((planar.mv.ad, planar.mv.de, planar.mv.ea)).reverse()     # [3] Pion+
# The colour of the vacuum's plane is white and of its opposite black; the planes between them take the hues.
inks = np.array([[0.5, 0.5, 0.5], [0.45, -0.1, -0.35], [-0.06, 0.4, -0.34]])  # [3, 3]
# Horizontal pixels per panel, vertical divider height between stacked cases, and chart dimensions.
panel_width, gap = 240, 8
chart_size = (360, 250)


def on_white(picture: np.ndarray) -> np.ndarray:
    """RGBA colour and coverage composited over white as `uint8` RGB."""
    shown = picture[..., :3] + (1.0 - picture[..., 3:])
    return np.round(np.clip(shown, 0.0, 1.0) * 255.0).astype(np.uint8)


def grid_geometry(cubical: Cubical) -> tuple[Simplicial, object, Camera]:
    """Simplicial display topology, intrinsic vertex places, and orthographic camera framing `cubical`."""
    display_topology = Simplicial.grid(cubical.shape)
    points = smv.vector(cubical.coordinates.astype(float)).dual()             # [V] Point-
    centre = (np.array(cubical.shape, dtype=float) - 1.0) / 2.0
    camera = Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, centre, centre, panel_width)
    return display_topology, points, camera


def field_frames(cubical: Cubical, fields: Iterable[planar.Pion]) -> Iterator[np.ndarray]:
    """Yields one picture for each state's field (`[n_cases] Pion+[V]`), the cases one above the other."""
    V = cubical.n_vertices
    display_topology, points, camera = grid_geometry(cubical)
    spacer = np.full((gap, camera.shape[1], 3), 255, dtype=np.uint8)
    zeros = np.zeros(V, dtype=np.float32)
    for field in fields:
        samples = np.asarray(read_planes.scalar_product(field.batch()[..., None]).to_array())   # [n_cases, V, 3]
        colours = np.clip(0.5 + samples @ inks, 0.0, 1.0).astype(np.float32)  # [n_cases, V, 3]
        rendered = [
            on_white(drawing.composited([contours.picture(points, display_topology, zeros, panel_rgb, camera)]))
            for panel_rgb in colours
        ]
        yield np.concatenate([piece for panel in rendered for piece in (panel, spacer)][:-1], axis=0)


def field_figure(cubical: Cubical, field: planar.Pion) -> Figure:
    """One picture of a field (`[n_cases] Pion+[V]`), the cases one above the other."""
    return panels.image_figure(next(field_frames(cubical, [field])))


@charts.style()
def distances_figure(times: np.ndarray, distances: planar.Scalar, names: tuple[str, ...]) -> Figure:
    """The distance between two nucleons against time, case by case (`[n_frames, n_cases] Scalar+`)."""
    figure, axis = charts.subplots(*chart_size, layout="constrained")
    for apart, name in zip(np.asarray(distances.to_array()).T, names):
        axis.plot(times, apart, label=name)
    axis.set_ylim(0, None)
    axis.set_xlabel("time")
    axis.set_ylabel("distance")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    return figure
