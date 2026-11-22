"""This module renders sound-speed and fountain-pressure charts together with triangulated cavity views and temperature-pressure animations for superfluid helium.

Cavity vertices are projected onto the horizontal and vertical coordinate planes and normalized by their projective weight. Positive and negative temperature perturbations map to warm red and cool blue bands, pressure perturbations map to orange and purple bands, and the porous powder wall appears as pale tan fill beneath triangle strokes or grey border strokes over the fields.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from numga import dim, stack
from numga.render import Camera, contours, drawing, simplices
from numga.topology import Topology
from examples.fluids.superfluid import core
from examples.util.charts import style, subplots
from examples.util.panels import image_figure

mv = core.mv
wall_colour = np.array(to_rgb("#3b4a57"))
wire_colour = np.array(to_rgb("#9aa5ae"))
powder_colour = np.array(to_rgb("#e8d9b5"))
edge_colour = np.array(to_rgb("#7d7466"))
temperature_map, pressure_map = colormaps["RdBu_r"], colormaps["PuOr_r"]
second_colour, fourth_colour, first_colour = (np.array(to_rgb(colour)) for colour in ("#c2410c", "#1d4ed8", "#6b7280"))
chart_width, chart_height = 320, 240
n_pixels, margin = 320, 0.3
wall_width, wire_width, edge_width = 2.0, 0.75, 1.5
gap_pixels = 6


# --- plumbing -------------------------------------------------------------------------
def white_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha compositing over a white background converts premultiplied RGBA into uint8 RGB."""
    shown = picture[..., :3] + (1 - picture[..., 3:])
    return np.round(np.clip(shown, 0, 1) * 255).astype(np.uint8)


def cavity_camera(vertices: core.Point) -> Camera:
    """An orthographic camera frames the cavity vertices weighed by the projective coordinate plane."""
    points = vertices.batch()
    readings = stack((mv.x, mv.y)) & (points / (mv.w & points))[..., None]    # [V, 2] Scalar+
    low, high = readings.min(axis=0), readings.max(axis=0)                    # [2] Scalar+, Scalar+
    middle = (high + low) / 2                                                 # [2] Scalar+
    half = (high - low) / 2 + mv.scalar([margin], unit=dim.length)            # [2] Scalar+
    scale = mv.scalar([n_pixels / 2], unit=dim.pixel) / half[0]               # [] Scalar+
    return Camera(scale * mv.x, scale * mv.y, 0 * scale * mv.x, mv.w, 0.0, scale * middle, scale * half)


def wall_strokes(vertices: core.Point, topology: Topology, camera: Camera) -> np.ndarray:
    """Boundary strokes mark the outer walls of the triangulated cavity."""
    return simplices.strokes(vertices.batch(), topology.border, wall_colour, wall_width, camera)


def powder_border(vertices: core.Point, topology: Topology, powder_triangles: np.ndarray, camera: Camera) -> np.ndarray:
    """Border strokes outline the porous-wall triangles where they meet the open chambers."""
    return simplices.strokes(vertices.batch(), topology.subset(powder_triangles, 2).border, edge_colour, edge_width, camera)


# --- drawing --------------------------------------------------------------------------
@style()
def sounds_figure(
    temperatures: core.Scalar,
    bulk_sounds: core.Scalar,
    powder_sounds: core.Scalar,
    first_sounds: core.Scalar,
    second_sounds: core.Scalar,
    fourth_sounds: core.Scalar,
) -> Figure:
    """Logarithmic speed curves compare the computed squared sound speeds in open liquid and clamped liquid against measured first, second, and fourth sound speeds."""
    temperature_values = temperatures.to_array()
    figure, ax = subplots(chart_width, chart_height)
    curves = (
        (first_sounds.to_array(), None, first_colour, "first"),
        (np.sqrt(np.abs(powder_sounds.to_array()[:, 1])), fourth_sounds.to_array(), fourth_colour, "fourth"),
        (np.sqrt(bulk_sounds.to_array()[:, 0]), second_sounds.to_array(), second_colour, "second"),
    )
    for computed, measured, colour, name in curves:
        ax.plot(temperature_values, computed, color=colour)
        if measured is not None:
            ax.plot(temperature_values, measured, "o", color=colour, fillstyle="none")
        ax.annotate(name, (temperature_values[0], computed[0]), xytext=(2, 5), textcoords="offset pixels", color=colour)
    ax.set_yscale("log")
    ax.set_yticks([20, 50, 100, 200])
    ax.set_yticklabels(["20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel("speed (m/s)")
    figure.tight_layout(pad=0.4)
    return figure


def cavity_figure(topology: Topology, vertices: core.Point, powder_triangles: np.ndarray) -> Figure:
    """Triangle edge strokes and outer wall strokes overlay the pale-tan porous wall of the cavity."""
    V, E, F = topology.n_elements
    camera = cavity_camera(vertices)
    points = vertices.batch()
    layers = [
        contours.picture(points, topology.subset(powder_triangles, 2), np.zeros(V), powder_colour, camera),
        simplices.strokes(points, topology, wire_colour, wire_width, camera),
        wall_strokes(vertices, topology, camera),
    ]
    return image_figure(white_composite(drawing.composited(layers)))


# Odd band count keeps a neutral central band around zero perturbation.
n_bands = 9


def cavity_animation(
    topology: Topology,
    vertices: core.Point,
    powder_triangles: np.ndarray,
    thermometer: core.Potential,
    barometer: core.Potential,
    temperature_scale: core.Scalar,
    pressure_scale: core.Scalar,
    n_bands: int | None,
    states: Iterable[core.State],
) -> Iterator[np.ndarray]:
    """Yields stacked RGB frames pairing each cavity state against `thermometer` above and `barometer` below, quantized into `n_bands` colour bands or shaded continuously when `n_bands` is `None`."""
    camera = cavity_camera(vertices)
    points = vertices.batch()
    overlays = [powder_border(vertices, topology, powder_triangles, camera), wall_strokes(vertices, topology, camera)]
    gap = np.full((gap_pixels, camera.shape[1], 3), 255, dtype=np.uint8)
    panels = ((thermometer, temperature_scale, temperature_map), (barometer, pressure_scale, pressure_map))
    spacing = 0.0 if n_bands is None else 2 / (n_bands - 1)
    middles = None if n_bands is None else np.linspace(-1, 1, n_bands)
    for state in states:
        batch_state = state.batch()
        pictures = []
        for plane, scale, shades in panels:
            shares = np.clip(((plane & batch_state) / scale).to_array(), -1, 1)
            bands = () if middles is None else (contours.Bands(-1 - spacing / 2, spacing, shades(0.5 + middles / 2)),)
            base = contours.picture(points, topology, shares, shades(0.5 + shares / 2)[:, :3], camera, bands=bands)
            pictures.append(white_composite(drawing.composited([base] + overlays)))
        yield np.concatenate([pictures[0], gap, pictures[1]])


@style()
def fountain_figure(times: core.Scalar, pressures: core.Scalar, fountain: core.Scalar) -> Figure:
    """Time-series curves compare the mean chamber pressure difference against London's fountain pressure in pascals."""
    time_values = times.to_array()
    figure, ax = subplots(chart_width, chart_height)
    ax.axhline(0, color=first_colour, linewidth=0.8)
    ax.plot(time_values, pressures.to_array(), color=fourth_colour)
    ax.plot(time_values, fountain.to_array(), color=second_colour)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("pressure (Pa)")
    figure.tight_layout(pad=0.4)
    return figure
