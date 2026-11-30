"""This module draws charts and GPU-rendered planar field panels for the planar compactified-mass
electron, covering magnetic link angles, Landau levels, mixed potential and mass wells, winding
mass vortices with their bound gap modes, and Zitterbewegung electron packets."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.compactified_mass import planar
from examples.util import charts
from examples.util.panels import image_figure
from numga import stack
from numga.chains import MultiChain
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

mv = planar.mv
smv = planar.smv

# Internal mass colour basis: orange/blue along `s` and green/purple along `a` around mid-grey.
mass_axes = stack((mv.s, mv.a))                                               # [2] MassVector+
mass_inks = 0.45 * np.array([[1.0, 0.0, -1.0], [-0.5, 1.0, -0.5]])           # [2, 3]
panel_pixels = 128
link_pixels = 160
panel_gap = 8
exposure_percentile = 99.3


def _black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA render to `uint8` RGB bytes."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def _grid_camera(positions: planar.SpacePoint, n_pixels: int) -> Camera:
    """An orthographic camera frames vertex places `positions` (`SpacePoint-[V]`) cleanly at `n_pixels`."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]    # [2, V] SpaceScalar+
    low, high = readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array()
    centre = 0.5 * (low + high)
    half_span = 0.5 * (high - low)
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, centre, half_span, n_pixels)


def _render_panels(
    cubical: Cubical,
    positions: planar.SpacePoint,
    colours: np.ndarray,
    n_pixels: int,
) -> Figure:
    """Draws side-by-side GPU-rendered vertex colour fields (`[n_cases, V, 3]`) over `cubical`."""
    V = cubical.n_vertices
    display_topology = Simplicial.grid(cubical.shape)
    camera = _grid_camera(positions, n_pixels)
    points = positions.batch()
    spacer = np.full((n_pixels, panel_gap, 3), 255, dtype=np.uint8)
    rendered = [
        _black_composite(drawing.composited([contours.picture(points, display_topology, np.zeros(V), panel_rgb, camera)]))
        for panel_rgb in colours
    ]
    strip = np.concatenate([piece for panel in rendered for piece in (panel, spacer)][:-1], axis=1)
    return image_figure(strip)


def links_figure(
    cubical: Cubical,
    positions: planar.SpacePoint,
    spacing: float,
    angles: planar.SpaceScalar,
) -> Figure:
    """Draws link phase angles on `x`-edges (left) and `y`-edges (right), lifted to their tail
    vertices and scaled from least angle (dark) to greatest (light)."""
    box_span = cubical.shape[0] * spacing
    x_read, y_read, x_tail, y_tail = planar.edge_selectors(cubical, positions, spacing, box_span)
    x_vals = np.asarray((x_tail.adjugate() * (x_read * angles)).batch().to_array())   # [V]
    y_vals = np.asarray((y_tail.adjugate() * (y_read * angles)).batch().to_array())   # [V]
    panels = []
    for values in (x_vals, y_vals):
        span = max(float(values.max() - values.min()), 1e-12)
        grey = (values - values.min()) / span
        panels.append(np.repeat(grey[:, None], 3, axis=-1))
    return _render_panels(cubical, positions, np.stack(panels, axis=0), link_pixels)


def masses_figure(
    cubical: Cubical,
    positions: planar.SpacePoint,
    vertex_masses: planar.MassVector,
    mass: float,
) -> Figure:
    """Draws the internal mass vector at every vertex for each case (`[n_cases] MassVector+[V]`),
    shaded grey where zero, orange and blue along `+s` and `-s`, and green and purple along `+a` and `-a`."""
    parts = np.asarray(mass_axes[:, None, None].scalar_product(vertex_masses.batch()).to_array())  # [2, n_cases, V]
    colours = np.clip(0.5 + np.einsum("icv,ik->cvk", parts / mass, mass_inks), 0, 1)
    return _render_panels(cubical, positions, colours, panel_pixels)


def densities_figure(
    cubical: Cubical,
    positions: planar.SpacePoint,
    densities: planar.Scalar,
) -> Figure:
    """Draws positive lifted vertex probability densities for each case (`[n_cases] Scalar+[V]`),
    white at the overall maximum."""
    values = np.asarray(densities.batch().to_array())                         # [n_cases, V]
    peak = max(float(values.max()), 1e-12)
    colours = np.repeat(np.clip(values / peak, 0, 1)[..., None], 3, axis=-1)
    return _render_panels(cubical, positions, colours, panel_pixels)


@charts.style()
def levels_figure(energies: planar.Scalar, mass: float, field: float) -> Figure:
    """Draws the energies of the lowest electron states (`[n_states] Scalar+`) against the
    relativistic Landau levels `sqrt(mass**2 + 2 * n * field)`."""
    figure, axis = charts.subplots(380, 250, layout="constrained")
    values = np.asarray(energies.to_array())
    n_lines = int(np.ceil((values.max() ** 2 - mass ** 2) / (2 * field))) + 1
    for level in range(n_lines):
        axis.axhline(np.sqrt(mass ** 2 + 2 * level * field), color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    axis.plot(np.arange(1, len(values) + 1), values, linestyle="none", marker="o", markersize=charts.MARKER_SIZE)
    axis.set_ylim(0, None)
    axis.set_xlabel("state, lowest first")
    axis.set_ylabel("energy")
    axis.spines[["top", "right"]].set_visible(False)
    return figure


@charts.style()
def gap_figure(windings: np.ndarray, energies: planar.Scalar, mass: float) -> Figure:
    """Draws the energies nearest zero for each mass winding (`[n_windings, n_states] Scalar+`),
    with the uniform-mass gap edges drawn as reference lines."""
    figure, axis = charts.subplots(300, 250, layout="constrained")
    for edge in (-mass, 0.0, mass):
        axis.axhline(edge, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    values = np.asarray(energies.to_array())
    axis.plot(
        np.repeat(windings, values.shape[1]),
        values.ravel(),
        linestyle="none",
        marker="_",
        markersize=3 * charts.MARKER_SIZE,
    )
    axis.set_xticks(windings)
    axis.set_xlim(windings.min() - 0.5, windings.max() + 0.5)
    axis.set_xlabel("winding of the mass")
    axis.set_ylabel("energy")
    axis.spines[["top", "right"]].set_visible(False)
    return figure


@charts.style()
def splittings_figure(fractions: np.ndarray, splittings: planar.Scalar) -> Figure:
    """Draws the energy difference between the state orbiting with its spin and the state orbiting
    against it (`[n_fractions] Scalar+`), as a share of the well's level spacing, against the mass share."""
    figure, axis = charts.subplots(340, 250, layout="constrained")
    axis.axhline(0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    axis.plot(fractions, np.asarray(splittings.to_array()), marker="o", markersize=charts.MARKER_SIZE)
    axis.set_xticks([0, 0.5, 1])
    axis.set_xlabel("share of the well that is mass")
    axis.set_ylabel("splitting")
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def packet_frames(
    cubical: Cubical,
    positions: planar.SpacePoint,
    electrons: Iterable[MultiChain],
) -> Iterator[np.ndarray]:
    """Yields side-by-side RGB frames for `[n_packets] MultiChain(Electron+)`, showing the vertex
    `ts` part in red, the `y`-edge scalar part averaged onto vertices in green, and the vertex
    scalar part in blue, exposed against the first frame."""
    V, _, _ = cubical.n_elements
    display_topology = Simplicial.grid(cubical.shape)
    camera = _grid_camera(positions, panel_pixels)
    points = positions.batch()
    is_y = planar.y_edge_indicator(cubical)                                   # Scalar+[E]
    # Averaging the two incident `y`-edges at each vertex lifts edge values cleanly onto vertices.
    lift_edges = cubical.incidence[1, 0].mean(axis=0).adjugate()              # Scalar+[V <- E]
    spacer = np.full((camera.shape[0], panel_gap, 3), 255, dtype=np.uint8)
    exposure = None
    for electron in electrons:
        red = np.asarray(mv.ts.scalar_product(electron[0]).abs().batch().to_array())
        green = np.asarray((lift_edges * (is_y * mv.scalar().scalar_product(electron[1]).abs())).batch().to_array())
        blue = np.asarray(mv.scalar().scalar_product(electron[0]).abs().batch().to_array())
        rgb = np.stack((red, green, blue), axis=-1)                           # [n_packets, V, 3]
        if exposure is None:
            exposure = max(float(np.percentile(rgb, exposure_percentile)), 1e-12)
        colours = np.clip(rgb / exposure, 0, 1)                               # [n_packets, V, 3]
        panels = [
            _black_composite(drawing.composited([contours.picture(points, display_topology, np.zeros(V), panel_rgb, camera)]))
            for panel_rgb in colours
        ]
        yield np.concatenate([piece for panel in panels for piece in (panel, spacer)][:-1], axis=1)


@charts.style()
def centres_figure(times: np.ndarray, heights: planar.Scalar) -> Figure:
    """Draws the mean heights of the gliding and trembling electron centres above their start
    (`[n_frames, 2] Scalar+`) against time."""
    figure, axis = charts.subplots(360, 240, layout="constrained")
    values = np.asarray(heights.to_array())                                   # [n_frames, 2]
    axis.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    axis.plot(times, values[:, 0])
    axis.plot(times, values[:, 1])
    axis.set_xlim(times[0], times[-1])
    axis.set_xlabel("time")
    axis.set_ylabel("height of the centre")
    axis.spines[["top", "right"]].set_visible(False)
    return figure
