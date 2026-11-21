"""Rendering for Meissner expulsion in a superconducting rod and flux quantization in a superconducting ring.

Cross-section points are read by the `x` and `y` planes at unit weight. Level contours of the axial potential trace
magnetic field lines across the rod, red and blue shading marks supercurrent flowing out of and into the cross-section,
and purple shading with current contours depicts quantized axial magnetic fields trapped in a superconducting ring.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.electromagnetism.superconductor import core
from examples.util.charts import style, subplots
from examples.util.panels import image_figure
from numga import dim, stack
from numga.extensor import Extensor
from numga.render import Camera, contours, drawing, simplices
from numga.topology import Topology

mv = core.mv
grid_colour = np.array(to_rgb("#9aa5ae"))
rod_colour = np.array(to_rgb("#e3e0da"))
edge_colour = np.array(to_rgb("#7d7466"))
line_colour = np.array(to_rgb("#2b2f33"))
current_map, strength_map = colormaps["RdBu_r"], colormaps["Purples"]
measured_colour, london_colour = np.array(to_rgb("#1d4ed8")), np.array(to_rgb("#c2410c"))

chart_width, chart_height = 300, 220
ring_pixels, current_spacing = 130, 0.25
strongest_field = mv.scalar(3.0, unit=core.field_dim)
n_pixels = 200
grid_width = mv.scalar(0.75, unit=dim.pixel)
edge_width = mv.scalar(1.5, unit=dim.pixel)
line_width = 1.2
line_spacing = 0.2
current_share = mv.scalar(1.5, unit=core.field_dim / core.permeability_dim)
gap_pixels = 6


# --- plumbing -------------------------------------------------------------------------
def white_image(picture: np.ndarray) -> np.ndarray:
    """Alpha compositing over a white background converts RGBA floats (`[..., 4]`) into uint8 RGB bytes (`[..., 3]`)."""
    rgb_image = picture[..., :3] + (1 - picture[..., 3:])
    return np.round(np.clip(rgb_image, 0, 1) * 255).astype(np.uint8)


def disk_camera(vertices: Extensor, pixels: int = n_pixels) -> Camera:
    """Orthographic pairing with the `x` and `y` planes frames the cross-section disk at `pixels` across."""
    local_mv = vertices.context.multivector
    half_extent = (local_mv.x & vertices.batch()).abs().max()                 # [] Scalar+, length
    half_pixels = local_mv.scalar(pixels / 2, unit=dim.pixel)
    scale = half_pixels / half_extent                                         # [] Scalar+, pixel/length
    middle = local_mv.scalar([[0.0], [0.0]], unit=dim.pixel)
    return Camera(scale * local_mv.x, scale * local_mv.y, scale * local_mv.z,
                  local_mv.zeros(local_mv.x.gatype.derive.unchecked), 1.0,
                  middle, stack((half_pixels, half_pixels)))


def region_border(vertices: Extensor, topology: Topology, region_mask: np.ndarray, camera: Camera) -> drawing.Draw:
    """Border edges of triangles contained in `region_mask` (`[V]`) form the region outline strokes."""
    region_faces = region_mask[topology.elements[2]].all(axis=-1)
    return simplices.strokes(vertices.batch(), topology.subset(region_faces, -1).border, edge_colour, edge_width, camera)


# --- drawing --------------------------------------------------------------------------
def rod_figure(topology: Topology, vertices: Extensor, in_rod: np.ndarray) -> Figure:
    """Pale grey shading and triangle strokes depict the cross-section disk around the superconducting rod."""
    V, E, F = topology.n_elements
    camera = disk_camera(vertices)
    points = vertices.batch()
    rod_faces = in_rod[topology.elements[2]].all(axis=-1)
    layers = [
        contours.picture(points, topology.subset(rod_faces, -1), np.zeros(V), rod_colour, camera),
        simplices.strokes(points, topology, grid_colour, grid_width, camera),
        region_border(vertices, topology, in_rod, camera),
    ]
    return image_figure(white_image(drawing.composited(layers)))


def cooling_animation(
    topology: Topology,
    vertices: Extensor,
    in_rod: np.ndarray,
    penetration_depth: Extensor,
    states: Iterable[tuple[Extensor, Extensor]],
) -> Iterator[np.ndarray]:
    """Yields side-by-side RGB frames of the superconductor and the perfect conductor (`[2] Scalar+[V]`)."""
    camera = disk_camera(vertices)
    points = vertices.batch()
    border = region_border(vertices, topology, in_rod, camera)
    field_lines = contours.Lines(line_spacing, line_spacing / 2, np.append(line_colour, 1.0), line_width)
    gap = np.full((camera.shape[0], gap_pixels, 3), 255, dtype=np.uint8)
    for potentials, currents in states:
        scaled_currents = (currents.batch() * penetration_depth / current_share).to_array().reshape(2, -1)
        panels = []
        for potential, scaled_current in zip(
            potentials.batch().to_array().reshape(2, -1),
            scaled_currents,
        ):
            colours = current_map(0.5 + np.clip(scaled_current, -1, 1) / 2)[:, :3]
            panels.append(white_image(drawing.composited([
                contours.picture(points, topology, scaled_current, colours, camera),
                contours.picture(points, topology, potential, colours, camera, lines=(field_lines,), opacity=0.0),
                border,
            ])))
        yield np.concatenate([panels[0], gap, panels[1]], axis=1)


@style()
def penetration_figure(depths: Extensor, strengths: Extensor, penetration_depth: Extensor) -> Figure:
    """Logarithmic field strength (`[...] Scalar+`) against depth compares simulated screening with London decay."""
    figure, ax = subplots(chart_width, chart_height)
    order = depths.argsort()
    scaled_depths = (depths[order] / penetration_depth).to_array()
    ordered_strengths = strengths[order].to_array()
    ax.plot(scaled_depths, ordered_strengths, "o", color=measured_colour, fillstyle="none")
    ax.plot(scaled_depths, ordered_strengths[0] * np.exp(-(scaled_depths - scaled_depths[0])), color=london_colour)
    ax.set_yscale("log")
    ax.set_xlabel("depth / penetration depth")
    ax.set_ylabel("field / applied field")
    figure.tight_layout(pad=0.4)
    return figure


def trapped_figure(topology: Topology, vertices: Extensor, in_hole: np.ndarray, fields: Extensor) -> Figure:
    """Side-by-side ring panels (`[...] Scalar+[V]`) display purple axial field strength beneath current contours."""
    camera = disk_camera(vertices, ring_pixels)
    points = vertices.batch()
    hole_border = region_border(vertices, topology, in_hole, camera)
    current_lines = contours.Lines(current_spacing, current_spacing / 2, np.append(line_colour, 1.0), line_width)
    gap = np.full((camera.shape[0], gap_pixels, 3), 255, dtype=np.uint8)
    panels = []
    field_batches = fields.batch()
    for field, scaled_field in zip(
        field_batches.to_array().reshape(len(field_batches), -1),
        (field_batches / strongest_field).to_array().reshape(len(field_batches), -1),
    ):
        colours = strength_map(np.clip(scaled_field, 0, 1) * 0.85)[:, :3]
        panels.append(white_image(drawing.composited([
            contours.picture(points, topology, field, colours, camera),
            contours.picture(points, topology, field, colours, camera, lines=(current_lines,), opacity=0.0),
            hole_border,
        ])))
    return image_figure(np.concatenate([part for panel in panels for part in (panel, gap)][:-1], axis=1))


@style()
def staircase_figure(cooling_fields: Extensor | np.ndarray, retained_flux: Extensor) -> Figure:
    """Stepwise curves show retained ring flux (`[...] Scalar+`) in flux quanta across cooling fields (`[...]`)."""
    figure, ax = subplots(chart_width, chart_height)
    cooling_values = np.asarray(cooling_fields.to_array()) if isinstance(cooling_fields, Extensor) else np.asarray(cooling_fields)
    flux_values = retained_flux.to_array()
    n_levels = int(np.ceil(flux_values.max())) + 1
    for level in range(n_levels):
        ax.axhline(level, color=grid_colour, linewidth=0.6)
    ax.plot(cooling_values, flux_values, color=measured_colour, drawstyle="steps-post")
    ax.set_yticks(range(n_levels))
    ax.set_xlabel("cooling field")
    ax.set_ylabel("kept flux / flux quantum")
    figure.tight_layout(pad=0.4)
    return figure
