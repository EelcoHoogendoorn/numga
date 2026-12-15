"""Top-down planar views and convergence animations draw multi-camera sight cones, fused landmark splats, camera wedges, and pose uncertainty regions on the GPU.

Each pixel of a figure samples a point in the plane. Implicit quadric regions with soft edges shade each sight cone where `cone(point) & point` stays below the squared pixel angle scaled by squared depth beyond the camera's sensor, and shade each fused splat around its reconstructed landmark, while triangulated wedges and polyline strokes draw the cameras, optical axes, and pose covariance fans.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache
from itertools import chain

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from numga import concatenate, stack
from numga.algebras import PGA2D
from numga.render import Camera, Cap, contours, quadrics, simplices
from numga.topology import Simplicial
from numga.wgsl import Shader, supersampled_pixels

from examples import instantiate
from examples.util.panels import overlay, panel

# Planar figures instantiate the multiview algebra in 2D and view the rig from above.
core = instantiate("examples.estimation.multiview.core", PGA2D)
Motor, Point, Quadric, Scalar = core.Motor, core.Point, core.Quadric, core.Scalar
mv = core.mv
# Dyad on the plane at infinity evaluating to one on every unit-weight point.
unit_weight = mv.w * (mv.w & Point)                                             # [] Plane+ <- Point-

camera_colours = np.array([mcolors.to_rgb(colour) for colour in ("#0284c7", "#ec4899", "#8b5cf6")])
splat_colour = np.array([0.98, 0.48, 0.04])
scene_x_range = (-1.25, 1.25)
scene_y_range = (-0.30, 2.95)
n_pixels = 300
# Fractional margin around the first state's cameras and landmarks in convergence animations.
frame_margin = 0.1
# Angular half-width of one pixel in radians, setting the drawn sight-cone opening per unit depth.
pixel_angle = 0.035
wedge_depth, half_field, axis_reach = 0.28, np.radians(38.0), 1.15
point_px = 60 / 72
edge_width, ray_width, sensor_width, axis_width = 1.0 * point_px, 1.1 * point_px, 2.0 * point_px, 1.2 * point_px
outline_width, arc_width, spoke_width = 1.6 * point_px, 1.3 * point_px, 1.1 * point_px
arc_radius = 0.38
dash_pattern, dot_pattern = np.array([3.7, 1.6]), np.array([1.0, 1.65])
n_curve_segments = 96
# The edges of the sight cones and splats fade over a sigmoid of this scale in pixels.
edge_softness = 0.75


# --- plumbing -------------------------------------------------------------------------
def coordinates(points: Point) -> np.ndarray:
    """Cartesian `(x, y)` coordinates (`[..., 2]`) come from pairing unit-weight `points` (`[...] Point-`) with the coordinate planes."""
    # Dividing by point weight rather than Euclidean norm preserves sign when reading signed projective points.
    return (stack((mv.x, mv.y)) & (points / (mv.w & points))[..., None]).to_array()


def scene_canvas(
    x_range: tuple[float, float], y_range: tuple[float, float] = scene_y_range,
) -> tuple[plt.Figure, plt.Axes, Camera]:
    """A borderless figure spanning `n_pixels` along the longer side of `x_range` and `y_range` pairs its axes with a planar camera."""
    spans = np.array([x_range[1] - x_range[0], y_range[1] - y_range[0]])
    n_columns, n_rows = np.round(n_pixels * spans / spans.max()).astype(int)
    figure = plt.figure(figsize=(n_columns / 100, n_rows / 100), dpi=100)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=x_range, ylim=y_range)
    return figure, ax, panel(ax, mv.x, mv.y, mv.w)


def polylines(
    points: Point, width: float, colour: np.ndarray, opacity: float, camera: Camera,
    dashes: tuple[float, float] = (1.0, 0.0), cap: Cap = Cap.PROJECTING,
) -> np.ndarray:
    """Open polyline strokes of pixel `width` connect each chain of points in `points` (`[n_chains, n_points] Point-`)."""
    n_chains, n_points = points.shape
    return simplices.strokes(
        points.reshape(-1), Simplicial.chains([n_points] * n_chains), colour, width, camera,
        dashes=dashes, cap=cap, opacity=opacity,
    )


def cone_layers(motors: Motor, world_cones: Quadric, camera: Camera) -> list[np.ndarray]:
    """Translucent quadric regions shade each camera's sight cones beyond its sensor where the cone value stays within `pixel_angle` per unit depth."""
    n_cameras = motors.shape[0]
    focal_planes = motors >> mv.y                                                # [n_cameras] Plane+
    # A dyad on each focal plane measures squared pixel reach as a function of depth.
    reaches = (focal_planes * pixel_angle) * ((focal_planes * pixel_angle) & Point)  # [n_cameras] Plane+ <- Point-
    # Half-plane form negative beyond each camera's sensor, where the sensor's plane pairs positively with a point.
    sensors = motors >> (mv.y - wedge_depth * mv.w)                              # [n_cameras] Plane+
    beyond = -(sensors * (mv.w & Point) + mv.w * (sensors & Point)) / 2          # [n_cameras] Plane+ <- Point-
    sights = world_cones - reaches                                               # [..., n_cameras] Plane+ <- Point-
    return [quadrics.regions(stack((sights[:, index], beyond[index].broadcast_to(sights.shape[:1])), axis=-1),
                             colour, camera, 0.30, edge_softness)
            for index, colour in enumerate(camera_colours[:n_cameras])]


def splat_levels(motors: Motor, fused_splats: Quadric, points: Point) -> Scalar:
    """The value of each fused splat at its drawn edge (`[...] Scalar+`): a pixel's reach at the landmark's mean depth, over twice the residual cost left at its centre in `points` (`[...] Point-`)."""
    residual_floor = (fused_splats(points) & points).clip(0, np.inf)             # [...] Scalar+
    mean_depth = ((motors >> mv.y)[..., None, :] & points[..., None]).mean(axis=-1)  # [...] Scalar+
    return 2 * residual_floor + (pixel_angle * mean_depth.clip(0.2, np.inf)).squared()  # [...] Scalar+


def splat_layers(motors: Motor, fused_splats: Quadric, points: Point, camera: Camera) -> list[np.ndarray]:
    """Quadric regions draw the fused landmark splats around `points` (`[...] Point-`) out to their `splat_levels`."""
    edges = fused_splats - unit_weight * splat_levels(motors, fused_splats, points)  # [...] Plane+ <- Point-
    return [quadrics.regions(edges[:, None], splat_colour, camera, 0.95, edge_softness)]


def camera_marks(motors: Motor) -> Point:
    """Pinhole, left and right sensor ends, and optical-axis tip in the world (`[..., 4] Point-`) for each camera pose in `motors`."""
    pinhole, axis = mv.point([0, 0]), mv.direction([0, 1])                       # [] Point-, Direction-
    sensor = mv.y - wedge_depth * mv.w                                           # [] Plane+
    half_fields = np.array([-half_field, half_field])
    sight_turns = (mv.xy * (-half_fields / 2)).exp()                             # [2] Motor+
    turned_axes = sight_turns >> axis                                            # [2] Direction-
    sensor_ends = (sensor ^ (pinhole & turned_axes)).normalized()                # [2] Point-
    axis_end = pinhole + axis * (wedge_depth * axis_reach)                       # [] Point-
    local_marks = concatenate((pinhole[None], sensor_ends, axis_end[None]))      # [4] Point-
    return motors[:, None] >> local_marks                                        # [..., 4] Point-


def camera_layers(motors: Motor, camera: Camera) -> list[np.ndarray]:
    """Field-of-view wedge, bounding sight lines, sensor bar, and dashed optical axis for each camera in `motors`."""
    n_cameras = motors.shape[0]
    marks = camera_marks(motors)                                                 # [n_cameras, 4] Point-
    colours = camera_colours[:n_cameras]
    wedge = Simplicial(3, [[0, 1, 2]])
    wedges = [[contours.picture(marks[index, :3], wedge, np.zeros(3), colour, camera, opacity=0.18),
               simplices.strokes(marks[index, :3], Simplicial.loops([3]), colour, edge_width, camera, opacity=0.18),
               polylines(marks[index][np.array([[0, 1], [0, 2]])], ray_width, colour, 0.6, camera)]
              for index, colour in enumerate(colours)]
    sensors = [[polylines(marks[index:index + 1, [1, 2]], sensor_width, colour, 1.0, camera),
                polylines(marks[index:index + 1, [0, 3]], axis_width, colour, 1.0, camera, axis_width * dash_pattern,
                          Cap.BUTT)]
               for index, colour in enumerate(colours)]
    return [picture for pictures in wedges + sensors for picture in pictures]


def covariance_layers(motors: Motor, ellipsoids: Quadric, spreads: Scalar, camera: Camera) -> list[np.ndarray]:
    """Shaded position uncertainty ellipsoids, dashed ellipsoid outlines, and dotted heading-spread fans for each camera."""
    n_cameras = motors.shape[0]
    # Trace each ellipsoid's boundary radially from its unit-weight centre to where the quadric vanishes.
    raw_centres = ellipsoids.solve(mv.w)                                         # [n_cameras] Point-
    centres = raw_centres / (mv.w & raw_centres)                                 # [n_cameras] Point-
    angles = np.linspace(0.0, 2 * np.pi, n_curve_segments, endpoint=False)
    turns = (mv.xy * (-angles / 2)).exp()                                        # [n_curve_segments] Motor+
    headings = (turns >> mv.direction([1, 0]))[:, None]                          # [n_curve_segments, 1] Direction-
    reach = (-(ellipsoids(centres) & centres) / (ellipsoids(headings) & headings)).square_root()  # [n_curve_segments, n_cameras] Scalar+
    outlines = centres + headings * reach                                        # [n_curve_segments, n_cameras] Point-
    pictures = []
    for index, colour in enumerate(camera_colours[:n_cameras]):
        fan_angles = spreads[index] * np.linspace(-1, 1, n_curve_segments + 1)   # [n_curve_segments + 1] Scalar+
        fan_motors = motors[index] * (mv.xy * (-fan_angles / 2)).exp()           # [n_curve_segments + 1] Motor+
        fan = fan_motors >> mv.point([0, arc_radius])                            # [n_curve_segments + 1] Point-
        pinhole = motors[index] >> mv.point([0, 0])                              # [] Point-
        spokes = stack((pinhole.broadcast_to((2,)), fan[[0, -1]]), axis=1)       # [2, 2] Point-
        pictures += [quadrics.regions(ellipsoids[index:index + 1, None], colour, camera, 0.28),
                     simplices.strokes(outlines[:, index], Simplicial.loops([n_curve_segments]), colour, outline_width,
                                       camera, dashes=outline_width * dash_pattern, cap=Cap.BUTT, opacity=0.28),
                     polylines(fan[None], arc_width, colour, 1.0, camera, arc_width * dot_pattern, Cap.BUTT),
                     polylines(spokes, spoke_width, colour, 1.0, camera, spoke_width * dot_pattern, Cap.BUTT)]
    return pictures


def rig_figure(motors: Motor) -> plt.Figure:
    """Top-down figure of the camera rig at `motors` (`[...] Motor+`)."""
    figure, ax, camera = scene_canvas(scene_x_range)
    overlay(ax, camera_layers(motors, camera))
    return figure


def cones_figure(motors: Motor, world_cones: Quadric) -> plt.Figure:
    """Top-down figure of the cameras at `motors` together with their world sight cones."""
    figure, ax, camera = scene_canvas(scene_x_range)
    overlay(ax, cone_layers(motors, world_cones, camera) + camera_layers(motors, camera))
    return figure


def reconstruction_figure(motors: Motor, world_cones: Quadric, fused_splats: Quadric, points: Point) -> plt.Figure:
    """Top-down figure of sight cones fused into splats around the reconstructed landmarks `points`."""
    figure, ax, camera = scene_canvas(scene_x_range)
    overlay(ax, cone_layers(motors, world_cones, camera) + splat_layers(motors, fused_splats, points, camera)
            + camera_layers(motors, camera))
    return figure


def covariance_figure(
    motors: Motor, world_cones: Quadric, fused_splats: Quadric, points: Point, ellipsoids: Quadric, spreads: Scalar,
) -> plt.Figure:
    """Top-down figure of the reconstructed scene overlaid with each camera's position ellipsoid and heading spread."""
    figure, ax, camera = scene_canvas(scene_x_range)
    overlay(ax, cone_layers(motors, world_cones, camera) + splat_layers(motors, fused_splats, points, camera)
            + camera_layers(motors, camera) + covariance_layers(motors, ellipsoids, spreads, camera))
    return figure


# Everything a camera carries, its sight cones, wedge, sensor and axis, rests in that camera's own frame, so the shader
# pulls each sample of the picture back into every camera's frame by its pose and reads it against what rests there.
alignment_wgsl = """
alias Sample = vec3<f32>;

// What a frame brings: the cameras' poses, and the value of each splat at its drawn edge.
var<storage, read> poses: array<Motor>;
var<storage, read> levels: array<f32>;
// What rests on the GPU: each landmark's sight cone in each camera's frame, landmark by landmark, and the colours.
var<storage, read> cones: array<Quadric>;
var<storage, read> inks: array<vec4<f32>>;
// The middle of the picture, half its height, and the width in the scene that strokes and soft edges count as one.
var<uniform> middle: Point;
var<uniform> half_height: f32;
var<uniform> stroke_unit: f32;

// The cover of a sample `inside` an edge by so much: a sigmoid across the edge.
fn soft(inside: f32) -> f32 {
    return 1.0 / (1.0 + exp(clamp(-inside / (edge_softness * stroke_unit), -30.0, 30.0)));
}

// How far a sample lies inside the edge where a quadric's `value` vanishes, by the value over its slope; half the slope
// is the quadric's polar plane, read along the two directions of the plane.
fn within(value: f32, half_slope: vec2<f32>) -> f32 {
    return -value / max(2.0 * length(half_slope), 1e-9);
}

fn sample(place: vec2<f32>) -> Sample {
    let offset = screen(place) * half_height;
    let point = middle + right * offset.x + ahead * offset.y;
    let n_cameras = arrayLength(&poses);
    let n_landmarks = arrayLength(&levels);
    var colour = vec3<f32>(1.0);

    // Each camera's sight cones beyond its sensor, a pixel's angle wide at every depth.
    for (var camera = 0u; camera < n_cameras; camera++) {
        let seen = poses[camera] << point;
        let depth = mv.y & seen;
        let beyond = soft(sensor & seen);
        for (var landmark = 0u; landmark < n_landmarks; landmark++) {
            let polar = cones[landmark * n_cameras + camera](seen);
            let reach = pixel_angle * pixel_angle * depth;
            let inside = within((polar & seen) - reach * depth, vec2<f32>(polar & right, (polar & ahead) - reach));
            colour = mix(colour, inks[camera].rgb, 0.30 * min(soft(inside), beyond));
        }
    }

    // Each landmark's splat, the sum of its sight cones over the cameras.
    for (var landmark = 0u; landmark < n_landmarks; landmark++) {
        var polar = poses[0] >> cones[landmark * n_cameras](poses[0] << point);
        for (var camera = 1u; camera < n_cameras; camera++) {
            polar += poses[camera] >> cones[landmark * n_cameras + camera](poses[camera] << point);
        }
        let inside = within((polar & point) - levels[landmark], vec2<f32>(polar & right, polar & ahead));
        colour = mix(colour, splat_ink, 0.95 * soft(inside));
    }

    // Each camera: its wedge between the two sides of its view and its sensor, the sides, the sensor, the dashed axis.
    for (var camera = 0u; camera < n_cameras; camera++) {
        let seen = poses[camera] << point;
        let ink = inks[camera].rgb;
        let depth = mv.y & seen;
        let beyond = sensor & seen;
        let side = min(left_side & seen, right_side & seen);
        let on_side = abs(side) < 0.5 * ray_width * stroke_unit && depth > 0.0 && beyond < 0.0;
        let on_sensor = abs(beyond) < 0.5 * sensor_width * stroke_unit && side > -0.5 * sensor_width * stroke_unit;
        let on_axis = abs(mv.x & seen) < 0.5 * axis_width * stroke_unit && depth > 0.0 && depth < axis_length
            && fract(depth / (dash_period * stroke_unit)) < dash_share;
        colour = mix(colour, ink, select(0.0, 0.18, side > 0.0 && beyond < 0.0));
        colour = mix(colour, ink, select(0.0, 0.67, on_side));
        colour = mix(colour, ink, select(0.0, 1.0, on_sensor || on_axis));
    }
    return colour;
}
"""


@cache
def alignment_shader() -> Shader:
    """Compiles the shader that draws a rig of cameras, their sight cones and the splats they fuse into."""
    side_turns = (mv.xy * (np.array([-half_field, half_field]) / 2)).exp()       # [2] Motor+
    sides = side_turns >> mv.x                                                   # [2] Plane+
    # Both sides of the view read the axis ahead as positive.
    sides = sides * np.sign((sides & mv.direction([0, 1])).to_array())           # [2] Plane+
    dash, gap = axis_width * dash_pattern
    return Shader(supersampled_pixels() + alignment_wgsl, core.ga, dict(Point=Point, Motor=Motor, Quadric=Quadric), dict(
        right=mv.direction([1, 0]), ahead=mv.direction([0, 1]), sensor=mv.y - wedge_depth * mv.w,
        left_side=sides[0], right_side=sides[1], splat_ink=splat_colour, pixel_angle=pixel_angle,
        edge_softness=edge_softness, ray_width=ray_width, sensor_width=sensor_width, axis_width=axis_width,
        axis_length=wedge_depth * axis_reach, dash_period=float(dash + gap), dash_share=float(dash / (dash + gap)),
    ))


def convergence_animation(
    states: Iterable[tuple], room: float = frame_margin, pixels: int = n_pixels,
) -> Iterator[np.ndarray]:
    """Yields square RGB frames, `pixels` a side, of an alignment trajectory `states`, framed by the first state's cameras and landmarks with fractional margin `room`; strokes and soft edges keep their share of the picture at every size."""
    states = iter(states)
    first = next(states)
    motors, world_cones, _, points, *_ = first
    framed = coordinates(concatenate((camera_marks(motors).reshape(-1), points)))  # [..., 2]
    low, high = framed.min(axis=0), framed.max(axis=0)
    half_height = (0.5 + room) * (high - low).max()
    # The cameras stand the margin above the bottom of the picture, and their sight cones run out of its top.
    middle = mv.point([(low[0] + high[0]) / 2, low[1] - room * (high - low).max() + half_height])  # [] Point-
    shader = alignment_shader()
    resting = dict(
        cones=shader.resident("cones", (motors << world_cones(motors >> Point)).reshape(-1)),
        inks=shader.resident("inks", np.append(camera_colours, np.ones((len(camera_colours), 1)), axis=1)),
        middle=middle, half_height=half_height, stroke_unit=2 * half_height / n_pixels,
    )
    for motors, _, fused_splats, points, *_ in chain([first], states):
        levels = splat_levels(motors, fused_splats, points).to_array()
        image = shader((pixels, pixels), poses=motors, levels=levels, **resting)["image"]  # [pixels, pixels, 1]
        yield image.view(np.uint8)[..., :3]
