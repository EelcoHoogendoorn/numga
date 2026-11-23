"""Symmetric grain along the molecular axes renders the nematic alignment, shortening where order vanishes."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from functools import cache

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from examples.fluids.liquid_crystals import core
from examples.util import charts
from examples.util.panels import image_figure
from numga import dim, stack
from numga.render import contours, flow, simplices
from numga.render.camera import Camera, placing, reading
from numga.render.drawing import Draw, composited, drawn
from numga.topology import Topology
from numga.wgsl import Shader, samples_per_side

gap, defect_radius = 8, 4.0
# A fixed palette reserves both defect colours while limiting the texture's shades.
film_colours = np.array([
    [26, 51, 71], [66, 87, 103], [108, 128, 143], [152, 169, 181],
    [192, 204, 213], [224, 231, 237], [255, 255, 255],
    [153, 194, 240], [183, 213, 243], [213, 230, 248],
    [204, 77, 31], [31, 92, 184],
], dtype=np.uint8)
n_colours = len(film_colours)
film_palette = Image.new("P", (1, 1))
film_palette.putpalette(film_colours.ravel().tolist())
grain_pixels, speck_pixels, streak_pixels = 11.0, 1.1, 64.0
ink = np.array([0.10, 0.20, 0.28])
colours = ("#274d70", "#c46a30", "#40836e")
mv = core.mv


def film_camera(centre: tuple[float, float], half_extents: tuple[float, float], pixels: int) -> Camera:
    """Top-down pixel-mapped `Camera` over a 2D nematic film framed around `centre` and `half_extents` in length units."""
    length = mv.scalar(1.0, unit=dim.length)
    scale = mv.scalar(float(pixels), unit=dim.pixel) / (2 * half_extents[0] * length)
    zero_plane = 0 * scale * mv.x
    middle = stack((scale * (centre[0] * length), scale * (centre[1] * length)))
    half = stack((scale * (half_extents[0] * length), scale * (half_extents[1] * length)))
    return Camera(scale * mv.x, scale * mv.y, zero_plane, zero_plane, 1.0, middle, half)


setup_camera = film_camera((0.03, 0.07), (2.7, 1.4), 280)
turn_camera = film_camera((-1.15, 0.6), (1.65, 1.65), 280)
# The same fixed window in every case keeps translation visible, with room for the driven pair's whole path.
defect_camera = film_camera((-0.5, 0.05), (2.6, 1.35), 300)
dense_camera = film_camera((0.0, 0.0), (7.8, 7.8), 300)


alignment_source = """
var<storage, read> points: array<Point>;
var<storage, read> faces: array<vec3<u32>>;
var<storage, read> alignment: array<Order>;
var<uniform> across_direction: Point;

struct Corner {
    @builtin(position) position: vec4<f32>,
    across: Point,
    place: Point,
}
struct Shade {
    @location(0) colour: vec4<f32>,
    @location(1) flow: vec4<f32>,
    @location(2) grain: vec4<f32>,
}

@vertex
fn place(@builtin(vertex_index) index: u32) -> Corner {
    let face = faces[index / 3];
    let vertex = face[index % 3];
    return Corner(clip(points[vertex]), alignment[vertex](across_direction), points[vertex]);
}

@fragment
fn shade(corner: Corner) -> Shade {
    // Reading this traceless map gives a doubled-angle image: opposite molecular ends have the same value.
    // Only here, where the image is written, does the map become pixel components, with rows counted down.
    let doubled = 2.0 * vec2<f32>(across_of(corner.across) / screen_scale, -(up_of(corner.across) / screen_scale));
    return Shade(vec4<f32>(1.0), vec4<f32>(doubled, 0, 0), vec4<f32>(seed(corner.place)));
}
"""


@cache
def alignment_shader(
    Point, AcrossPlane, UpPlane, TowardPlane, WeightPlane, Screen, Depth, Weight, RawScreen, RawDepth, Order,
) -> Shader:
    """Compiles and caches the doubled-angle alignment grain shader."""
    return Shader(
        placing(AcrossPlane) + flow.planar_grain + alignment_source,
        Point.algebra,
        dict(Point=Point, AcrossPlane=AcrossPlane, UpPlane=UpPlane, TowardPlane=TowardPlane,
             WeightPlane=WeightPlane, Screen=Screen, Depth=Depth, Weight=Weight,
             RawScreen=RawScreen, RawDepth=RawDepth, Order=Order),
        {},
    )


def texture(topology: Topology, points: core.Point, camera: Camera, order: core.Order) -> np.ndarray:
    """Symmetric line-integral convolution traces fixed grain along `order` into an RGBA overlay
    (`[rows, columns, 4]`)."""
    V, E, F = topology.n_elements
    # One horizontal pixel step in scene length units pairs back through `camera.across` to 1 pixel.
    across_step = camera.across.dual() / camera.across.scalar_norm_squared() * mv.scalar(1.0, unit=dim.pixel)
    shader = alignment_shader(**reading(points, camera), Order=order.gatype)
    pixel = camera.pixel
    pixel_size = float(pixel.to_array()) if hasattr(pixel, "to_array") else pixel
    surface, flow_field, grains = drawn([Draw(shader, camera.shape, 3 * F, dict(
        points=points, faces=topology.elements[2], alignment=order, across_direction=across_step,
        noise_scale=pixel * grain_pixels,
        speck=speck_pixels / grain_pixels, **camera.uniforms(1.0, points=points)))],
        flow.seeding, samples_per_side())
    result = flow.trace_shader(True)(
        camera.shape, surface=surface, flow=flow_field, grains=grains, background=np.ones(3),
        step_pixels=streak_pixels / flow.n_trace_steps, reference_speed=1.0,
        downstream_fraction=0.5, depth_limit=6 * pixel_size, ink_opacity=0.92)
    rgba = np.empty(camera.shape + (4,))
    rgba[..., :3] = ink
    rgba[..., 3] = result["coverage"][..., 0]
    return rgba


def frame(topology: Topology, vertices: core.Point, camera: Camera, order: core.Order,
          defects: Sequence[tuple[core.Point, core.Scalar]], marker_radius: float = defect_radius) -> np.ndarray:
    """Order tint, alignment grain, and signed defect markers composite into a quantized RGB frame
    (`[rows, columns, 3]`) stacking one row per film."""
    points = vertices.batch()
    panels = []
    for state, (zeros, charges) in zip(order, defects):
        state = state.batch()
        strength = (2 * state(state).trace()).square_root()
        order_strength = np.clip(strength.to_array(), 0, 1)
        tint = 1 - (1 - order_strength[:, None]) * np.array([0.40, 0.24, 0.06])
        defect_colours = np.where((charges > 0)[:, None], np.array([0.80, 0.30, 0.12]),
                                  np.array([0.12, 0.36, 0.72]))
        layers = [contours.picture(points, topology, order_strength, tint, camera),
                  texture(topology, points, camera, state)]
        if marker_radius > 0 and len(zeros):
            layers.append(simplices.markers(zeros, defect_colours, marker_radius, camera))
        picture = composited(layers)
        panels.append(np.round(255 * np.clip(picture[..., :3] + 1 - picture[..., 3:], 0, 1)).astype(np.uint8))
    spacer = np.full((gap, camera.shape[1], 3), 255, dtype=np.uint8)
    picture = np.concatenate([part for index, panel in enumerate(panels)
                              for part in ((spacer, panel) if index else (panel,))], axis=0)
    return np.asarray(Image.fromarray(picture).quantize(palette=film_palette, dither=Image.Dither.NONE).convert("RGB"))


def animate(topology: Topology, vertices: core.Point, camera: Camera,
            states: Iterable[tuple[core.Order, Sequence[tuple[core.Point, core.Scalar]]]],
            marker_radius: float = defect_radius) -> Iterator[np.ndarray]:
    """Yields quantized RGB frames (`[rows, columns, 3]`) along a stream of alignment states and their
    defect readouts."""
    for order, defects in states:
        yield frame(topology, vertices, camera, order, defects, marker_radius)


def draw_setup(topology: Topology, vertices: core.Point, order: core.Order,
               defects: tuple[core.Point, core.Scalar]) -> Figure:
    """The setup camera frames the initial defect-pair alignment and its half-charge markers."""
    return image_figure(frame(topology, vertices, setup_camera, order[None], [defects]))


def draw_dense_setup(topology: Topology, vertices: core.Point, order: core.Order,
                     defects: tuple[core.Point, core.Scalar]) -> Figure:
    """The wide camera frames the initial disordered alignment and both signs of half-charge defect."""
    return image_figure(frame(topology, vertices, dense_camera, order[None], [defects]))


@charts.style()
def draw_energy(times: core.Scalar, energies: core.Scalar) -> Figure:
    """Free-energy trajectories (`[n_frames, n_films] Scalar+`) trace passive relaxation and active
    driving over `times` (`[n_frames] Scalar+`)."""
    time_values = times.to_array()
    figure, axis = charts.subplots(360, 190, layout="constrained")
    for values, colour in zip(energies.to_array().T, colours):
        axis.plot(time_values, values, color=colour)
    axis.axhline(0, color="0.55", linewidth=charts.FRAME_WIDTH)
    axis.set(xlim=(time_values[0], time_values[-1]), ylim=(0, None), xticks=[], yticks=[], xlabel="time", ylabel="free energy")
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    return figure


@charts.style()
def draw_derivative(angles: np.ndarray, energies: core.Scalar, baseline: core.Scalar, slope: core.Scalar) -> Figure:
    """Energy change (`[n_turn_frames] Scalar+`) across virtual `angles` (`[n_turn_frames]`) compares
    against the tangent line of `slope` (`[] Scalar+`)."""
    figure, axis = charts.subplots(300, 190, layout="constrained")
    axis.plot(angles, (energies - baseline).to_array(), color=colours[0])
    axis.plot(angles, (angles * slope).to_array(), color=colours[1], linestyle="--")
    axis.axhline(0, color="0.65", linewidth=charts.FRAME_WIDTH)
    axis.axvline(0, color="0.85", linewidth=charts.FRAME_WIDTH)
    axis.set(xlim=(angles[0], angles[-1]), xticks=[0], yticks=[0], xlabel="local turn", ylabel="energy change")
    axis.spines[["top", "right", "bottom", "left"]].set_visible(False)
    return figure


@charts.style()
def draw_release(times: core.Scalar, energies: core.Scalar) -> Figure:
    """Orientational relaxation traces the cumulative free energy released (`[n_frames] Scalar+`) from
    the initial state over `times` (`[n_frames] Scalar+`)."""
    time_values = times.to_array()
    figure, axis = charts.subplots(300, 180, layout="constrained")
    axis.plot(time_values, (energies[0] - energies).to_array(), color=colours[0])
    axis.axhline(0, color="0.55", linewidth=charts.FRAME_WIDTH)
    axis.set(xlim=(time_values[0], time_values[-1]), ylim=(0, None), xticks=[], yticks=[], xlabel="time", ylabel="energy released")
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    return figure
