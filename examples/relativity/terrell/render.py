"""Stereographic GPU ray casting renders relativistic photographs of a passing sphere and cube across speeds."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.colors import to_rgb

from examples.relativity.terrell import core
from numga import dim, stack
from numga.wgsl import Shader, supersampled

mv = core.mv
_, line_of_sight, _ = core.space
face_colours = ["#fde68a", "#a8a29e", "#fca5a5", "#93c5fd", "#c4b5fd", "#86efac"]
sky_colour = "#ffffff"
sphere_colour = "#e0f2fe"
grid_colour = "#0369a1"
outline_colour = "#0c4a6e"
edge_colour = "#334155"
face_slices = stack((mv.z, -mv.z, mv.x, -mv.x, -mv.y, mv.y))                 # [6] Plane+
axes = stack((mv.x, mv.z))                                                   # [2] Plane+
window = ((-0.61, 0.61), (-0.39, 0.34))
n_pixels = 400
lane_gap = 5
edge_width, grid_width, outline_width = 1.1, 0.6, 1.0
far_distance = mv.scalar(1e6, unit=dim.length)
zero_length = mv.scalar(0.0, unit=dim.length)
zero_area = mv.scalar(0.0, unit=dim.length**2)


source = '''
alias Sample = vec3<f32>;
var<uniform> frame: Rotor;
var<uniform> camera: Event;
var<uniform> sphere: Event;
var<uniform> radius: Length;
var<uniform> cube: Event;
var<uniform> half_width: Length;
var<uniform> meridians: f32;
var<uniform> parallels: f32;
var<uniform> parallel_reach: f32;
var<uniform> middle: vec2<f32>;
var<uniform> half_height: f32;
var<uniform> pixel: f32;

struct Face {
    slice: Plane,
    colour: vec3<f32>,
}

var<storage, read> faces: array<Face>;

// Unit spatial direction backward along the arriving ray in the body's rest frame.
fn backward(at: vec2<f32>) -> Direction {
    let chart = (axes.dual() * at).sum();
    let arriving = (chart - behind) >> (time - behind);
    let seen = frame << arriving;
    return time - seen / (mv.t & seen);
}

fn sphere_hit(back: Direction) -> Length {
    let offset = camera - sphere;
    let b = offset | back;
    let discriminant = b * b - (offset | offset) + radius * radius;
    if (discriminant < zero_area) {
        return far;
    }
    let distance = -b - sqrt(discriminant);
    return select(far, distance, distance > zero_length);
}

struct Entry {
    distance: Length,
    face: u32,
}

fn cube_hit(back: Direction) -> Entry {
    let offset = camera - cube;
    var entry = -far;
    var exit = far;
    var entering = 0u;
    for (var index = 0u; index < arrayLength(&faces); index++) {
        let slice = faces[index].slice;
        let b = slice & back;
        let c = (slice & offset) - half_width;
        if (b == 0) {
            if (c > zero_length) {
                return Entry(far, 0u);
            }
            continue;
        }
        let crossing = -c / b;
        if (b < 0 && crossing > entry) {
            entry = crossing;
            entering = index;
        }
        if (b > 0 && crossing < exit) {
            exit = crossing;
        }
    }
    return Entry(select(far, entry, entry < exit && entry > zero_length), entering);
}

fn sample(place_on_map: vec2<f32>) -> Sample {
    let at = middle + screen(place_on_map) * half_height;
    let back = backward(at);
    let spread = (backward(at + vec2<f32>(pixel, 0)) - back).squared().square_root();
    let to_sphere = sphere_hit(back);
    let to_cube = cube_hit(back);
    var colour = sky;
    if (to_cube.distance < to_sphere) {
        let local = camera + back * to_cube.distance - cube;
        colour = faces[to_cube.face].colour;
        var gap = far;
        for (var index = 0u; index < arrayLength(&faces); index++) {
            if (index != to_cube.face) {
                gap = min(gap, half_width - (faces[index].slice & local));
            }
        }
        if (gap < edge_width / 2 * spread * to_cube.distance) {
            colour = edge;
        }
    } else if (to_sphere < far) {
        let unit = (camera + back * to_sphere - sphere) / radius;
        let latitude = asin(clamp(mv.z & unit, -1.0, 1.0));
        let longitude = atan2(mv.y & unit, mv.x & unit);
        let off_meridian = abs(longitude - round(longitude / meridians) * meridians) * cos(latitude);
        let nearest = clamp(round(latitude / parallels) * parallels, -parallel_reach, parallel_reach);
        let off_parallel = abs(latitude - nearest);
        let half_line = grid_width / 2 * spread * to_sphere / radius;
        colour = select(fill, grid, min(off_meridian, off_parallel) < half_line);
    }
    let offset = camera - sphere;
    let closest = -(offset | back);
    let passing = sqrt(max((offset | offset) - closest * closest, zero_area));
    if (abs(passing - radius) < outline_width / 2 * spread * closest && closest < to_cube.distance) {
        colour = rim;
    }
    return colour;
}
'''


def photograph_shader() -> Shader:
    """Supersampled WGSL shader configuration compiles the stereographic sky camera for Terrell photographs."""
    return Shader(
        supersampled() + source,
        core.ga,
        dict(
            Rotor=core.Rotor.derive.unit(dim.none),
            Event=core.Event,
            Direction=core.Direction,
            Length=core.Length,
            Plane=core.Plane.derive.unit(dim.none),
        ),
        dict(
            axes=axes, behind=-line_of_sight, time=core.time, far=far_distance,
            zero_length=zero_length, zero_area=zero_area,
            sky=to_rgb(sky_colour), fill=to_rgb(sphere_colour), grid=to_rgb(grid_colour),
            rim=to_rgb(outline_colour), edge=to_rgb(edge_colour),
            edge_width=edge_width, grid_width=grid_width, outline_width=outline_width,
        ),
        units=True,
    )


def photographs_animation(
    frame: core.Rotor, sphere: core.Antivector, radius: core.Scalar, cube: core.Antivector, half_width: core.Scalar,
    meridians: float, parallels: float, parallel_reach: float, cameras: Iterable[core.Antivector],
) -> Iterator[np.ndarray]:
    """Yields stacked stereographic sky photographs across speed lanes (`[...] Rotor+`) for each streamed camera state."""
    shader = photograph_shader()
    faces = dict(slice=face_slices, colour=np.array([to_rgb(colour) for colour in face_colours]))
    (left, right), (bottom, top) = window
    shape = (round(n_pixels * (top - bottom) / (right - left)), n_pixels)
    gap = np.full((lane_gap, n_pixels, 3), 255, dtype=np.uint8)
    for camera in cameras:
        lanes = []
        for index in range(frame.shape[0]):
            image = shader(
                shape, frame=frame[index], camera=camera[index], sphere=sphere, radius=radius, cube=cube,
                half_width=half_width, meridians=meridians, parallels=parallels, parallel_reach=parallel_reach,
                middle=np.array([(left + right) / 2, (bottom + top) / 2]), half_height=(top - bottom) / 2,
                pixel=(right - left) / n_pixels, faces=faces,
            )["image"]
            lanes += [np.round(np.clip(image, 0, 1) * 255).astype(np.uint8), gap]
        yield np.concatenate(lanes[:-1])
