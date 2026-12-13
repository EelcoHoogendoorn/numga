"""This module draws GPU-rendered planar field panels and the energy-level comparison chart for the
winding-versus-folding mass experiment on a periodic cubical torus."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.compactified_mass import planar
from examples.util import charts
from examples.util.panels import image_figure
from numga import stack
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

mv = planar.mv
smv = planar.smv

# Internal mass colour basis: orange/blue along `s` and green/purple along `a` around mid-grey.
mass_axes = stack((mv.s, mv.a))                                               # [2] MassVector+
mass_inks = 0.45 * np.array([[1.0, 0.0, -1.0], [-0.5, 1.0, -0.5]])           # [2, 3]
panel_pixels = 256
panel_gap = 8
chart_width, chart_height = 340, 260


def _black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA render to `uint8` RGB bytes."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def _torus_display(cubical: Cubical) -> tuple[Simplicial, planar.SpacePoint, np.ndarray]:
    """A periodic `(nx + 1, ny + 1)` display grid and vertex index map frame `cubical` shifted by a
    quarter period so all four zero cores sit symmetrically inside each square panel."""
    nx, ny = cubical.shape
    display_cubical = Cubical.grid((nx + 1, ny + 1))
    display_topology = Simplicial.grid((nx + 1, ny + 1))
    display_coords = display_cubical.coordinates                              # [(nx + 1) * (ny + 1), 2]
    display_points = smv.vector(display_coords.astype(float)).dual()          # [(nx + 1) * (ny + 1)] SpacePoint-
    shifted = (display_coords - np.array([nx // 4, ny // 4])) % np.array([nx, ny])
    source_index = shifted[:, 0] * ny + shifted[:, 1]                         # [(nx + 1) * (ny + 1)]
    return display_topology, display_points, source_index


def _render_panels(cubical: Cubical, colours: np.ndarray, n_pixels: int) -> Figure:
    """Draws side-by-side GPU-rendered vertex colour fields (`[..., V, 3]`) over `cubical`."""
    display_topology, points, source_index = _torus_display(cubical)
    n_display = display_topology.n_vertices
    readings = stack((smv.x, smv.y))[:, None] & points[None, :]               # [2, n_display] SpaceScalar+
    low, high = readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array()
    camera = Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, 0.5 * (low + high), 0.5 * (high - low), n_pixels)
    zeros = np.zeros(n_display)
    spacer = np.full((n_pixels, panel_gap, 3), 255, dtype=np.uint8)
    rendered = [
        _black_composite(drawing.composited([contours.picture(points, display_topology, zeros, panel_rgb[source_index], camera)]))
        for panel_rgb in colours
    ]
    strip = np.concatenate([piece for panel in rendered for piece in (panel, spacer)][:-1], axis=1)
    return image_figure(strip)


def masses_figure(
    cubical: Cubical,
    vertex_masses: planar.MassVector,
    mass: float,
    n_pixels: int = panel_pixels,
) -> Figure:
    """Draws the internal mass vector at every vertex for each case (`[...] MassVector+[V]`),
    shaded grey where zero, orange and blue along `+s` and `-s`, and green and purple along `+a` and `-a`."""
    parts = np.asarray(mass_axes[:, None, None].scalar_product(vertex_masses.batch()).to_array())  # [2, ..., V]
    colours = np.clip(0.5 + np.einsum("icv,ik->cvk", parts / mass, mass_inks), 0, 1)
    return _render_panels(cubical, colours, n_pixels)


def densities_figure(
    cubical: Cubical,
    densities: planar.Scalar,
    n_pixels: int = panel_pixels,
) -> Figure:
    """Draws positive lifted vertex probability densities for each case (`[...] Scalar+[V]`),
    white at the overall maximum."""
    values = np.asarray(densities.batch().to_array())                         # [..., V]
    peak = max(float(values.max()), 1e-12)
    colours = np.repeat(np.clip(values / peak, 0, 1)[..., None], 3, axis=-1)
    return _render_panels(cubical, colours, n_pixels)


@charts.style()
def levels_figure(case_names: tuple[str, ...], energies: planar.Scalar, mass: float) -> Figure:
    """Draws the energies nearest zero for each mass configuration (`[n_cases, ...] Scalar+`),
    with zero and the peak mass gap edges drawn as reference lines."""
    n_cases = len(case_names)
    figure, axis = charts.subplots(chart_width, chart_height, layout="constrained")
    for edge in (-mass, 0.0, mass):
        axis.axhline(edge, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    values = np.asarray(energies.to_array())                                  # [n_cases, ...]
    positions = np.arange(n_cases)                                            # [n_cases]
    axis.plot(
        np.repeat(positions, values.shape[1]),
        values.ravel(),
        linestyle="none",
        marker="_",
        markersize=3 * charts.MARKER_SIZE,
    )
    axis.set_xticks(positions, list(case_names))
    axis.set_xlim(-0.5, n_cases - 0.5)
    axis.set_ylabel("energy")
    axis.spines[["top", "right"]].set_visible(False)
    return figure
