"""Rendering for Vlasov kinetics draws the `(x, u)` electrostatic two-stream phase plane, the `(x, y)` magnetized
diocotron electron ring inside its circular conducting trap, side-by-side `(x, y)` and `(u, v)` projections of a
four-dimensional charged-particle phase loop, and diagnostic charts of energy and twisted symplectic area.

Every phase-space and spatial scene is drawn on the GPU through `Camera` reading the five-dimensional algebra directly
by pairing with `x`, `y`, `u`, and `v` at unit `t` weight.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.figure import Figure

from examples.electromagnetism.vlasov import core
from examples.util import charts
from examples.util.panels import image_figure
from numga import stack
from numga.extensor import Extensor
from numga.render import Camera, contours, drawing, simplices
from numga.sparse import Sparse
from numga.topology import Simplicial

mv = core.mv

# Luminous deep-indigo to sunlit-gold palette for the `(x, u)` two-stream phase space.
two_stream_map = LinearSegmentedColormap.from_list(
    "vlasov_two_stream",
    ["#060918", "#161b4f", "#451e72", "#922670", "#dc5444", "#f8a035", "#fff1ad"],
)
# Deep-navy to electric-cyan and gold phosphor palette for the circular `(x, y)` Penning trap.
diocotron_map = LinearSegmentedColormap.from_list(
    "vlasov_diocotron",
    ["#050a14", "#0c2348", "#125780", "#18a0b2", "#67dcb9", "#f8d462", "#fff9de"],
)

# Viewport widths, margins, contour styling, and colours.
strip_pixels, strip_aspect, strip_contour_width = 380, 0.56, 0.65
trap_pixels, trap_margin, wall_width, trap_contour_width = 320, 1.04, 1.8, 0.65
orbit_pixels, orbit_margin, orbit_gap = 280, 1.18, 10
wall_colour = np.array(to_rgb("#8ca4bd"))
contour_tint = np.array(to_rgba("#ffffff", 0.22))
trail_colour = np.array(to_rgb("#234b8a"))
loop_colour = np.array(to_rgb("#d9483b"))
lead_colour = np.array(to_rgb("#f59e0b"))
guide_colour = np.array(to_rgb("#94a3b8"))
trail_width, loop_width, guide_width, lead_radius = 1.4, 2.0, 0.9, 3.8

# Chart sizes and curve colours.
energy_chart_size = (340, 210)
area_chart_size = (340, 210)
kinetic_colour, electric_colour, total_colour = "#1d4ed8", "#d9483b", "#111827"
twisted_colour, canonical_colour, magnetic_colour = "#111827", "#1d4ed8", "#0f766e"
axis_colour = "#6b7280"


# --- plumbing -------------------------------------------------------------------------
def on_white(picture: np.ndarray) -> np.ndarray:
    """RGBA coverage composited over a white background as uint8 RGB."""
    shown = picture[..., :3] + (1 - picture[..., 3:])
    return np.round(np.clip(shown, 0, 1) * 255).astype(np.uint8)


def strip_camera(period: float, u_max: float) -> Camera:
    """Orthographic camera reading `x` across and scaled `u` upward at unit `t` weight."""
    scale_u = strip_aspect * period / (2 * u_max)
    return Camera(
        mv.x,
        scale_u * mv.u,
        0 * mv.x,
        mv.t,
        0.0,
        np.array([period / 2, 0.0]),
        np.array([period / 2, scale_u * u_max]),
        strip_pixels,
    )


def trap_camera(radius: float) -> Camera:
    """Orthographic camera framing the circular conducting trap in `(x, y)` at unit `t` weight."""
    half = trap_margin * radius
    return Camera(mv.x, mv.y, 0 * mv.x, mv.t, 0.0, np.zeros(2), np.array([half, half]), trap_pixels)


def plane_camera(across: Extensor, up: Extensor, center: np.ndarray, half: np.ndarray, pixels: int) -> Camera:
    """Orthographic camera reading any two phase-space planes at unit `t` weight."""
    return Camera(across, up, 0 * across, mv.t, 0.0, center, half, pixels)


def field_colours(values: np.ndarray, peak: float, palette: LinearSegmentedColormap) -> np.ndarray:
    """Linearly map non-negative density samples against fixed peak `peak` onto RGB colours."""
    return palette(np.clip(values / peak, 0.0, 1.0))[:, :3]


# --- drawing --------------------------------------------------------------------------
def animate_two_stream(
    opened: Simplicial,
    vertices: Extensor,
    opening: Sparse,
    period: float,
    u_max: float,
    peak: float,
    states: Iterable[tuple[Extensor, Extensor, Extensor]],
) -> Iterator[np.ndarray]:
    """Yields RGB frames of the `(x, u)` phase-space density across the electrostatic two-stream instability."""
    points = vertices.batch()
    camera = strip_camera(period, u_max)
    contour_lines = contours.Lines(peak / 8, peak / 16, contour_tint, strip_contour_width)
    for density, _, _ in states:
        values = np.asarray((opening * density).to_array())
        colours = field_colours(values, peak, two_stream_map)
        layer = contours.picture(points, opened, values, colours, camera, lines=(contour_lines,))
        yield on_white(drawing.composited([layer]))


def draw_two_stream(
    opened: Simplicial,
    vertices: Extensor,
    opening: Sparse,
    period: float,
    u_max: float,
    peak: float,
    density: Extensor,
) -> Figure:
    """Still figure of one `(x, u)` phase-space state."""
    frame = next(animate_two_stream(opened, vertices, opening, period, u_max, peak, [(density, density, density)]))
    return image_figure(frame)


def animate_diocotron(
    topology: Simplicial,
    vertices: Extensor,
    radius: float,
    peak: float,
    states: Iterable[tuple[Extensor, Extensor, Extensor]],
) -> Iterator[np.ndarray]:
    """Yields RGB frames of the `(x, y)` electron-column density inside the grounded circular trap."""
    points = vertices.batch()
    camera = trap_camera(radius)
    rim = simplices.strokes(points, topology.border, wall_colour, wall_width, camera)
    contour_lines = contours.Lines(peak / 7, peak / 14, contour_tint, trap_contour_width)
    for density, _, _ in states:
        values = np.asarray(density.to_array())
        colours = field_colours(values, peak, diocotron_map)
        fill = contours.picture(points, topology, values, colours, camera, lines=(contour_lines,))
        yield on_white(drawing.composited([fill, rim]))


def draw_diocotron(
    topology: Simplicial,
    vertices: Extensor,
    radius: float,
    peak: float,
    density: Extensor,
) -> Figure:
    """Still figure of one `(x, y)` electron-column state inside the circular trap."""
    frame = next(animate_diocotron(topology, vertices, radius, peak, [(density, density, density)]))
    return image_figure(frame)


def animate_orbits(
    loop: Simplicial,
    states: Iterable[Extensor],
) -> Iterator[np.ndarray]:
    """Yields side-by-side `(x, y)` spatial and `(u, v)` velocity frames of an evolving four-dimensional phase loop."""
    recorded = list(states)
    # Read all frames once to hold both cameras dead still across the animation.
    all_x = np.stack([(mv.x & state.batch()).to_array() for state in recorded])
    all_y = np.stack([(mv.y & state.batch()).to_array() for state in recorded])
    all_u = np.stack([(mv.u & state.batch()).to_array() for state in recorded])
    all_v = np.stack([(mv.v & state.batch()).to_array() for state in recorded])

    xy_center = np.array([(all_x.min() + all_x.max()) / 2, (all_y.min() + all_y.max()) / 2])
    xy_half = orbit_margin * max((all_x.max() - all_x.min()) / 2, (all_y.max() - all_y.min()) / 2, 1e-3)
    uv_center = np.array([(all_u.min() + all_u.max()) / 2, (all_v.min() + all_v.max()) / 2])
    uv_half = orbit_margin * max((all_u.max() - all_u.min()) / 2, (all_v.max() - all_v.min()) / 2, 1e-3)

    xy_cam = plane_camera(mv.x, mv.y, xy_center, np.array([xy_half, xy_half]), orbit_pixels)
    uv_cam = plane_camera(mv.u, mv.v, uv_center, np.array([uv_half, uv_half]), orbit_pixels)

    # Static horizontal reference lines of constant `y` (magnetic-field contours) on the `(x, y)` panel.
    y_levels = np.linspace(xy_center[1] - xy_half * 0.75, xy_center[1] + xy_half * 0.75, 5)
    guide_x0, guide_x1 = xy_center[0] - xy_half, xy_center[0] + xy_half
    guide_points = (
        core.time
        + np.repeat([guide_x0, guide_x1], len(y_levels)) * core.east
        + np.tile(y_levels, 2) * core.north
    )
    guide_edges = Simplicial(2 * len(y_levels), [[i, i + len(y_levels)] for i in range(len(y_levels))])
    xy_guides = simplices.strokes(guide_points, guide_edges, guide_colour, guide_width, xy_cam, opacity=0.7)

    # Build lead-particle trajectory chain once for progressive trail display.
    lead_points = [state.batch()[0] for state in recorded]
    spacer = np.full((orbit_pixels, orbit_gap, 3), 255, dtype=np.uint8)
    for index, state in enumerate(recorded):
        points = state.batch()
        lead = points[0:1]
        xy_layers = [xy_guides]
        uv_layers = []
        if index > 0:
            trail_topo = Simplicial.chains([index + 1])
            trail_points = stack(lead_points[: index + 1])
            xy_layers.append(simplices.strokes(trail_points, trail_topo, trail_colour, trail_width, xy_cam, opacity=0.75))
            uv_layers.append(simplices.strokes(trail_points, trail_topo, trail_colour, trail_width, uv_cam, opacity=0.75))
        xy_layers.append(simplices.strokes(points, loop, loop_colour, loop_width, xy_cam))
        xy_layers.append(simplices.markers(lead, lead_colour, lead_radius, xy_cam))
        uv_layers.append(simplices.strokes(points, loop, loop_colour, loop_width, uv_cam))
        uv_layers.append(simplices.markers(lead, lead_colour, lead_radius, uv_cam))
        left = on_white(drawing.composited(xy_layers))
        right = on_white(drawing.composited(uv_layers))
        yield np.concatenate([left, spacer, right], axis=1)


def draw_orbits_setup(loop: Simplicial, initial: Extensor) -> Figure:
    """Still side-by-side `(x, y)` and `(u, v)` figure of the initial four-dimensional phase ring."""
    return image_figure(next(animate_orbits(loop, [initial])))


@charts.style()
def draw_two_stream_energy(times: np.ndarray, kinetic: Extensor, electric: Extensor) -> Figure:
    """Chart of kinetic, electrostatic, and total energy changes across the two-stream instability."""
    figure, axis = charts.subplots(*energy_chart_size, layout="constrained")
    kinetic_values = kinetic.to_array()
    electric_values = electric.to_array()
    total = kinetic_values + electric_values
    axis.plot(times, kinetic_values - kinetic_values[0], color=kinetic_colour, label="kinetic")
    axis.plot(times, electric_values - electric_values[0], color=electric_colour, label="electric")
    axis.plot(times, total - total[0], color=total_colour, linestyle="--", label="total")
    axis.axhline(0.0, color=axis_colour, linewidth=charts.FRAME_WIDTH)
    axis.set(xlim=(times[0], times[-1]), xlabel="time", ylabel="energy change")
    axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, columnspacing=1.0, handlelength=1.4)
    axis.spines[["top", "right"]].set_visible(False)
    return figure


@charts.style()
def draw_symplectic_area(
    times: np.ndarray,
    twisted: Extensor,
    canonical: Extensor,
    magnetic_flux: Extensor,
) -> Figure:
    """Chart showing the constant twisted symplectic area beside the exchanging canonical and magnetic shares."""
    figure, axis = charts.subplots(*area_chart_size, layout="constrained")
    axis.plot(times, twisted.to_array(), color=twisted_colour, label="twisted")
    axis.plot(times, canonical.to_array(), color=canonical_colour, label="canonical")
    axis.plot(times, magnetic_flux.to_array(), color=magnetic_colour, label="magnetic")
    axis.set(xlim=(times[0], times[-1]), xlabel="time", ylabel="loop circulation")
    axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, columnspacing=1.0, handlelength=1.4)
    axis.spines[["top", "right"]].set_visible(False)
    return figure
