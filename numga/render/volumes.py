"""A field that fills a closed space, seen by an eye inside it: `torus` for a periodic lattice and `sphere` for a
three-sphere of tetrahedra.

Both pictures are made the same way. A ray leaves the eye for each sample of the picture and runs on through the space,
around the torus or along a great circle of the sphere from one tetrahedron into the next, as far as the view's reach.
What a ray meets shows less the farther along its reach it lies, hardly less at first and down to nothing at the end:
the far distance dims into the dark, which tells it from what is near, and with a reach of about one period nothing
on a torus shows a second time.
Along it the field's `readings`, up to four numbers at every site or vertex, are interpolated, between the sites of the
lattice or across each tetrahedron by its corners' weights, and every stretch of the ray adds light and hides what lies
behind it. Only how a ray runs on and how a reading is interpolated differ between the two spaces.

What a stretch of the ray does with the readings it finds is one function of the shader, `gathered`, and a picture is
free to write its own: `trace_torus` and `trace_sphere` take that function as a `Gathering`, with the values of
whatever it declares. Beside the readings it is given the `relief` there, a number at every site or vertex whose level sets are the
field's surfaces, and how that relief falls off: towards a lamp behind the eye, over its left shoulder, along the ray,
and so as to mirror the lamp. Two such functions are here, with one colouring and one lighting between them. `glow`,
which `torus` and `sphere` use, shows the field as a volume, and `skin`, which `torus_surface` and `sphere_surface`
use, as the surface on which a relief of the caller's choosing, an energy density say, crosses a level. Both show
each reading by its size in the colour of its ink in a `Look`: three blades of the field as red, green and blue, an energy and a rate of change in two
inks, or any other combination of the field's components. A reading is interpolated with its sign, so two neighbours
of opposite sign leave a dark sheet between them; one at the `exposure` shows at full strength, and one below the
`floor` not at all.

Thin lines through the space, a `Web`, show where the eye is and which way it faces when nothing else is in view: on
the torus a grid along its axes, every so many of the lattice's own cubes (`grid_spacing`), on the sphere a set of
great circles, such as `six_hundred_cell`'s. A line hides what lies behind it and is hidden by what lies before it, as
the field is. It is drawn a fixed number of pixels wide however near or far, and dims with distance as the field does,
so the lines never crowd the far distance; nothing is cut away near the eye.

`torus` works in this module's own algebra of space, in which `looking` places a `View`; lengths are the caller's,
through the torus's `periods`. `sphere` works in the algebra of the points it is given, which lie on the unit sphere of
their four directions, and its `View` is four points a quarter turn apart: the eye and the three it faces. A view's
picture is a plane before the eye, in which a straight path is a straight line, unless it asks for the `fisheye`, in
which a direction lies as far from the picture's middle as its angle from the one the eye faces.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, NamedTuple

import numpy as np

from numga import Algebra, NumpyContext, stack
from numga.extensor import Extensor
from numga.gatype import GAType
from numga.topology import Simplicial
from numga.wgsl import Shader, supersampled

ga = Algebra("x+y+z+")
mv = NumpyContext(ga).multivector
Plane = ga.gatype.vector()                                                    # Vector+
Point = ga.gatype.antivector()                                                # Antivector-
planes = stack((mv.x, mv.y, mv.z))                                            # [3] Plane+
# The eye's own directions before it is turned: the one it faces, the one to its right, and the one over its head.
facing = stack((mv.x, -mv.y, mv.z)).dual()                                    # [3] Point-

# The inks of three readings shown as red, green and blue.
blade_inks = np.eye(3)                                                        # [3, 3]
# The colour of empty space.
dark = np.array([0.012, 0.016, 0.03])                                         # [3]
# How many times a ray on the torus reads the field in the width of one site.
readings_per_site = 2.0
# The tetrahedra a ray on the sphere may cross, and its readings within each.
n_portals, n_cell_readings = 256, 4
# A torus's grid has about as many cells along a ray's reach as a 600-cell has along a ray of the sphere.
cells_along_reach = 5
# The lines a ray keeps of those it passes, and the grid planes it looks for them on along each axis of the torus.
n_kept_lines, n_grid_crossings = 12, 24


class Look(NamedTuple):
    """How `glow` and `skin` turn readings into light: each reading's `inks` colour (`[n_readings, 3]`), the size of a reading
    at full strength (`exposure`), the share of it below which a reading shows nothing (`floor`), how much of what
    lies behind a unit length at full strength hides (`opacity`), the share of its light a place loses where its readings fall off away from the lamp (`shading`), the
    light added where they fall off across the ray (`rim`) and where they mirror the lamp to the eye (`gloss`), and
    the colour of empty space (`background`)."""
    inks: np.ndarray
    exposure: float
    floor: float = 0.0
    opacity: float = 1.0
    shading: float = 0.6
    rim: float = 0.0
    gloss: float = 0.0
    background: np.ndarray = dark


class Web(NamedTuple):
    """Lines through a space for the eye to place itself by: how wide a line is drawn, in pixels of the picture
    however far off it is (`width`), the share of what lies behind its middle that it hides (`strength`), and its
    `ink`, a grey: colour is the field's."""
    width: float = 1.2
    strength: float = 0.28
    ink: np.ndarray = np.full(3, 0.55)


class View(NamedTuple):
    """An eye inside a space: where it is (`eye`), the direction it faces (`toward`), the ones to its right
    (`across`) and over its head (`up`), half the angle its picture spans from bottom to top (`half_angle`), how far
    its rays run (`reach`), its picture's `shape` in rows and columns, and whether the picture is a `fisheye`'s.
    What lies far along a ray's reach dims, to nothing at its end; on a torus a reach of about one period from an eye
    a good half period from its subject shows that subject once."""
    eye: Extensor
    toward: Extensor
    across: Extensor
    up: Extensor
    half_angle: float
    reach: float
    shape: tuple[int, int]
    fisheye: bool = False


@dataclass(frozen=True, eq=False)
class Gathering:
    """What a stretch of a ray does with the field there: WGSL `source` that defines `gathered` as `glow` does and
    declares the uniforms it needs, with the types and the constants of the tracer's algebra that it names (`types`,
    `constants`). A tracer is compiled once for each `Gathering`."""
    source: str
    types: dict
    constants: dict


class Cells(NamedTuple):
    """A three-sphere's tetrahedra as a ray crosses them: at each corner the plane that reads a point's weight there
    (`weights`, `[4] Plane+[T]`), the corners' vertices (`corners`, `[T, 4]`) and their incidence
    (`[4] Scalar+[T <- V]`), and across each face the tetrahedron beyond, four times its number, plus the corner of
    it that faces back (`beyond`, `[4 * T]`)."""
    weights: Extensor
    corners: np.ndarray
    incidence: Any
    beyond: np.ndarray


# What both tracers share whatever gathers the light: the light itself, the eye's lens, and the web's lines.
shared = """
var<uniform> background: vec3<f32>;
var<uniform> line_ink: vec3<f32>;
var<uniform> line_width: f32;
var<uniform> line_strength: f32;
var<uniform> half_height: f32;
var<uniform> fisheye: u32;
var<uniform> reach: f32;
// The angle one pixel of the picture spans.
var<uniform> grain: f32;

alias Sample = vec3<f32>;

// The light that has reached the eye along a ray so far, and the share of what lies further on that still passes.
struct Light {
    colour: vec3<f32>,
    passing: f32,
}

// A place of the picture as shares of the directions the eye faces, has to its right and has over its head: on a
// plane a unit length before the eye, or, for a fisheye, as far from the middle as its angle from the one it faces.
fn through(pixel: vec2<f32>) -> vec3<f32> {
    let aim = screen(pixel) * half_height;
    if (fisheye == 1u) {
        let angle = max(length(aim), 1e-6);
        return vec3<f32>(cos(angle), aim * (sin(angle) / angle));
    }
    return vec3<f32>(1.0, aim) / sqrt(1.0 + dot(aim, aim));
}

// How much of what lies `depth` from the eye shows: nearly all of it over the nearer part of the rays' reach, and
// less and less, down to nothing, towards their end. What is far dims into the dark, which tells it from what is
// near, and on a torus nothing shows a second time.
fn near(depth: f32) -> f32 {
    let far = clamp(depth / reach, 0.0, 1.0);
    return 1.0 - far * far;
}

// How much of what lies behind it a line hides where the ray passes `away` from its middle, `depth` from the eye,
// `spread` being the width one pixel of the picture spans there: a line is as many pixels wide wherever it is.
fn line_cover(away: f32, spread: f32, depth: f32) -> f32 {
    let half = 0.5 * line_width * spread;
    return line_strength * near(depth) * (1.0 - smoothstep(0.5 * half, 1.5 * half, away));
}

// A line the ray passes adds its ink and hides its share of what lies behind.
fn lined(light: Light, cover: f32) -> Light {
    return Light(light.colour + light.passing * cover * line_ink, light.passing * (1.0 - cover));
}

// How a relief falls off at a place, from its slope's readings of the lamp's direction and of the ray's as shares
// of its steepest, and the length of the lamp's direction less the ray's: towards the lamp (one) or away from it
// (nothing), along the ray (one) or across it (nothing), and how nearly it mirrors the lamp to the eye.
fn surface_of(to_lamp: f32, to_ray: f32, mirrored: f32) -> vec3<f32> {
    let lit = clamp(to_lamp, -1.0, 1.0);
    let ray = clamp(to_ray, -1.0, 1.0);
    return vec3<f32>(0.5 - 0.5 * lit, abs(ray), clamp((ray - lit) / mirrored, 0.0, 1.0));
}
"""

# The function a picture may write for itself is `gathered`: what a stretch of the ray, `depth` from the eye and
# `stretch` long, adds to the light from the `reading` and the relief's `height` there, the relief's `surface` being
# as `surface_of` gives it. The two this module has share how readings are coloured and how a place is lit.
inking = """
var<uniform> ink_0: vec3<f32>;
var<uniform> ink_1: vec3<f32>;
var<uniform> ink_2: vec3<f32>;
var<uniform> ink_3: vec3<f32>;
var<uniform> exposure: f32;
var<uniform> floor_share: f32;
var<uniform> opacity: f32;
var<uniform> shading: f32;
var<uniform> rim: f32;
var<uniform> gloss: f32;

// The inks in the proportions of their readings' strengths, the strongest at its ink's own brightness.
fn inked(strength: vec4<f32>) -> vec3<f32> {
    let mixed = ink_0 * strength.x + ink_1 * strength.y + ink_2 * strength.z + ink_3 * strength.w;
    return mixed / max(max(max(strength.x, strength.y), max(strength.z, strength.w)), 1e-6);
}

// A colour as the lamp shows it on a surface.
fn lighted(colour: vec3<f32>, surface: vec3<f32>) -> vec3<f32> {
    let shade = 1.0 - shading * (1.0 - surface.x) + rim * (1.0 - surface.y) * (1.0 - surface.y);
    return colour * shade + vec3<f32>(gloss * pow(surface.z, 24.0));
}
"""

# The field as a volume: every reading shows by its size, in its ink, all the way through.
glow = Gathering(inking + """
fn gathered(light: Light, reading: vec4<f32>, height: f32, surface: vec3<f32>, stretch: f32, depth: f32) -> Light {
    // A reading shows by its size: nothing below the floor, full strength at the exposure.
    let strength = max(abs(reading) / exposure - vec4<f32>(floor_share), vec4<f32>(0.0)) / (1.0 - floor_share);
    let hidden = 1.0 - exp(-opacity * (strength.x + strength.y + strength.z + strength.w) * stretch);
    return Light(light.colour + light.passing * hidden * lighted(inked(strength), surface), light.passing * (1.0 - hidden));
}
""", {}, {})

# The field as a surface: where the relief stands above a level the ray stops, on the colour of the readings there.
skin = Gathering(inking + """
var<uniform> level: f32;
var<uniform> band: f32;

fn gathered(light: Light, reading: vec4<f32>, height: f32, surface: vec3<f32>, stretch: f32, depth: f32) -> Light {
    // Nothing below the level, everything a short band above it.
    let inside = smoothstep(level, level + band, height);
    if (inside <= 0.0) { return light; }
    let hidden = 1.0 - exp(-opacity * inside * stretch);
    return Light(light.colour + light.passing * hidden * lighted(inked(abs(reading) / exposure), surface), light.passing * (1.0 - hidden));
}
""", {}, {})
# The band above its level over which a surface closes, as a share of the level.
skin_band = 0.08

# Of more lines than a ray keeps, the nearest are kept: a nearer one takes the farthest's place.
keeping = """
                var slot = n_lines;
                if (n_lines == n_kept_lines) {
                    slot = 0u;
                    for (var kept = 1u; kept < n_kept_lines; kept++) {
                        if (line_depths[kept] > line_depths[slot]) { slot = kept; }
                    }
                    if (line_depths[slot] <= met) { slot = n_kept_lines; }
                } else {
                    n_lines++;
                }
                if (slot < n_kept_lines) {
                    line_depths[slot] = met;
                    line_covers[slot] = cover;
                }
"""

torus_source = """
var<storage, read> readings: array<vec4<f32>>;
var<storage, read> relief: array<f32>;
var<uniform> sites: vec3<u32>;
var<uniform> periods: vec3<f32>;
var<uniform> eye: Point;
var<uniform> toward: Point;
var<uniform> across: Point;
var<uniform> up: Point;
var<uniform> n_steps: u32;
var<uniform> slope_step: f32;
var<uniform> line_spacing: vec3<f32>;
// A site's place in the lattice's arrays, the lattice closing on itself along every axis.
fn held(site: vec3<i32>) -> u32 {
    let n = vec3<i32>(sites);
    let within = ((site % n) + n) % n;
    return u32((within.x * n.y + within.y) * n.z + within.z);
}

// A place as steps along the lattice's axes.
fn steps_to(place: Point) -> vec3<f32> {
    return (planes & place) / periods * vec3<f32>(sites);
}

// The readings at a place, between the eight sites around it.
fn read_at(place: Point) -> vec4<f32> {
    let steps = steps_to(place);
    let low = floor(steps);
    let site = vec3<i32>(low);
    let share = steps - low;
    let near = mix(mix(readings[held(site)], readings[held(site + vec3<i32>(1, 0, 0))], share.x),
                   mix(readings[held(site + vec3<i32>(0, 1, 0))], readings[held(site + vec3<i32>(1, 1, 0))], share.x), share.y);
    let far = mix(mix(readings[held(site + vec3<i32>(0, 0, 1))], readings[held(site + vec3<i32>(1, 0, 1))], share.x),
                  mix(readings[held(site + vec3<i32>(0, 1, 1))], readings[held(site + vec3<i32>(1, 1, 1))], share.x), share.y);
    return mix(near, far, share.z);
}

// The relief at a place, between the eight sites around it.
fn height_at(place: Point) -> f32 {
    let steps = steps_to(place);
    let low = floor(steps);
    let site = vec3<i32>(low);
    let share = steps - low;
    let near = mix(mix(relief[held(site)], relief[held(site + vec3<i32>(1, 0, 0))], share.x),
                   mix(relief[held(site + vec3<i32>(0, 1, 0))], relief[held(site + vec3<i32>(1, 1, 0))], share.x), share.y);
    let far = mix(mix(relief[held(site + vec3<i32>(0, 0, 1))], relief[held(site + vec3<i32>(1, 0, 1))], share.x),
                  mix(relief[held(site + vec3<i32>(0, 1, 1))], relief[held(site + vec3<i32>(1, 1, 1))], share.x), share.y);
    return mix(near, far, share.z);
}

// How fast the relief rises along each axis at a place, as the plane that reads a step's share of it.
fn slope_at(place: Point, step: f32) -> Plane {
    let rise = vec3<f32>(
        height_at(place + (directions * vec3<f32>(step, 0, 0)).sum()) - height_at(place - (directions * vec3<f32>(step, 0, 0)).sum()),
        height_at(place + (directions * vec3<f32>(0, step, 0)).sum()) - height_at(place - (directions * vec3<f32>(0, step, 0)).sum()),
        height_at(place + (directions * vec3<f32>(0, 0, step)).sum()) - height_at(place - (directions * vec3<f32>(0, 0, step)).sum()));
    return (planes * rise).sum();
}

fn sample(pixel: vec2<f32>) -> Sample {
    let shares = through(pixel);
    let direction = toward * shares.x + across * shares.y + up * shares.z;
    // The lamp stands behind the eye, over its left shoulder.
    let lamp = (up * 0.6 - across * 0.5 - toward * 0.62) / lamp_reach;
    let mirrored = sqrt(max(2.0 - 2.0 * (lamp.dual_inverse() & direction), 1e-6));

    // The grid's lines the ray passes. Lines along one axis stand on a lattice in the plane of the other two, where
    // the ray is a straight line: at each grid plane it crosses along the axis it runs further along, the nearest
    // line of that plane is the only one it can pass within a line's width.
    var line_depths: array<f32, n_kept_lines>;
    var line_covers: array<f32, n_kept_lines>;
    var n_lines = 0u;
    let from = planes & eye;
    let heading = planes & direction;
    for (var axis = 0u; axis < 3u; axis++) {
        let first = (axis + 1u) % 3u;
        let second = (axis + 2u) % 3u;
        let further = abs(heading[first]) >= abs(heading[second]);
        let a = select(second, first, further);
        let b = select(first, second, further);
        let run = heading[a] * heading[a] + heading[b] * heading[b];
        if (line_strength <= 0.0 || run < 1e-8) { continue; }
        let start = from[a] / line_spacing[a];
        let onward = sign(heading[a]);
        // The first grid plane is the one just behind the eye: a line on it may still be nearest the ray ahead of it.
        let nearest = select(ceil(start), floor(start), onward < 0.0) - onward;
        for (var crossing = 0u; crossing < n_grid_crossings; crossing++) {
            let on_a = (nearest + onward * f32(crossing)) * line_spacing[a];
            if ((on_a - from[a]) / heading[a] > reach) { break; }
            let on_b = round((from[b] + heading[b] * (on_a - from[a]) / heading[a]) / line_spacing[b]) * line_spacing[b];
            let to_line = vec2<f32>(on_a - from[a], on_b - from[b]);
            let met = (to_line.x * heading[a] + to_line.y * heading[b]) / run;
            let away = abs(to_line.x * heading[b] - to_line.y * heading[a]) / sqrt(run);
            if (met <= 0.0 || met >= reach) { continue; }
            let cover = line_cover(away, met * grain, met);
            if (cover > 0.0) {""" + keeping + """            }
        }
    }

    let stride = reach / f32(n_steps);
    var light = Light(vec3<f32>(0.0), 1.0);
    for (var index = 0u; index < n_steps; index++) {
        for (var line = 0u; line < n_lines; line++) {
            if (line_depths[line] >= f32(index) * stride && line_depths[line] < f32(index + 1u) * stride) {
                light = lined(light, line_covers[line]);
            }
        }
        let depth = (f32(index) + 0.5) * stride;
        let place = eye + direction * depth;
        let height = height_at(place);
        var surface = vec3<f32>(1.0, 1.0, 0.0);
        if (abs(height) > 1e-6) {
            let slope = slope_at(place, slope_step);
            let steepest = max(slope.norm(), 1e-6);
            surface = surface_of((slope & lamp) / steepest, (slope & direction) / steepest, mirrored);
        }
        // Towards the end of the rays' reach a stretch counts for less and less of its length.
        light = gathered(light, read_at(place), height, surface, stride * near(depth), depth);
        if (light.passing < 0.004) { break; }
    }
    return light.colour + light.passing * background;
}
"""

sphere_source = """
var<storage, read> readings: array<vec4<f32>>;
var<storage, read> relief: array<f32>;
var<storage, read> weights: array<Plane>;
var<storage, read> slopes: array<Plane>;
var<storage, read> corners: array<vec4<u32>>;
var<storage, read> beyond: array<u32>;
var<storage, read> circles: array<Point>;
var<uniform> n_circles: u32;
var<uniform> eye: Point;
var<uniform> toward: Point;
var<uniform> across: Point;
var<uniform> up: Point;
var<uniform> first: u32;

fn sample(pixel: vec2<f32>) -> Sample {
    let shares = through(pixel);
    var place = eye;
    var direction = toward * shares.x + across * shares.y + up * shares.z;
    // The lamp stands behind the eye, over its left shoulder.
    let lamp = (eye + up * 0.6 - across * 0.5 - toward * 0.62) / sqrt(1.0 + 0.36 + 0.25 + 0.3844);

    // The great circles the ray passes. Between a circle's two points the ray's place weighs as a pair of numbers
    // that turn with it; where that pair is longest the ray is nearest the circle, once in every half turn.
    var line_depths: array<f32, n_kept_lines>;
    var line_covers: array<f32, n_kept_lines>;
    var n_lines = 0u;
    for (var circle = 0u; circle < n_circles; circle++) {
        if (line_strength <= 0.0) { break; }
        let one = circles[2u * circle].dual_inverse();
        let other = circles[2u * circle + 1u].dual_inverse();
        let at_eye = vec2<f32>(one & eye, other & eye);
        let ahead = vec2<f32>(one & direction, other & direction);
        let even = 0.5 * (dot(at_eye, at_eye) - dot(ahead, ahead));
        let odd = dot(at_eye, ahead);
        let nearest = 0.5 * atan2(odd, even);
        let within = 0.5 * (dot(at_eye, at_eye) + dot(ahead, ahead)) + sqrt(even * even + odd * odd);
        let away = asin(sqrt(clamp(1.0 - within, 0.0, 1.0)));
        for (var turn = 0u; turn < 3u; turn++) {
            let met = nearest + select(0.0, 3.14159265, nearest <= 0.0) + 3.14159265 * f32(turn);
            if (met >= reach) { break; }
            let cover = line_cover(away, abs(sin(met)) * grain, met);
            if (cover > 0.0) {""" + keeping + """            }
        }
    }

    var cell = first;
    var entered = 4u;
    var depth = 0.0;
    var light = Light(vec3<f32>(0.0), 1.0);

    for (var portal = 0u; portal < n_portals; portal++) {
        let base = cell * 4u;
        // Along the chord `place + direction * run` each corner's weight changes evenly; the ray leaves through the
        // face whose corner's weight vanishes first.
        let held = vec4<f32>(weights[base] & place, weights[base + 1u] & place,
                             weights[base + 2u] & place, weights[base + 3u] & place);
        let rate = vec4<f32>(weights[base] & direction, weights[base + 1u] & direction,
                             weights[base + 2u] & direction, weights[base + 3u] & direction);
        var run = 1e30;
        var left = 0u;
        for (var face = 0u; face < 4u; face++) {
            if (face != entered && rate[face] < -1e-7) {
                let reached = max(0.0, -held[face] / rate[face]);
                if (reached < run) {
                    run = reached;
                    left = face;
                }
            }
        }
        if (run > 1e20) { break; }
        // The chord's run is the tangent of the angle the ray turns through on the sphere.
        let crossed = min(atan(run), reach - depth);
        for (var line = 0u; line < n_lines; line++) {
            if (line_depths[line] >= depth && line_depths[line] < depth + crossed) {
                light = lined(light, line_covers[line]);
            }
        }
        let vertices = corners[cell];
        let stretch = crossed / f32(n_cell_readings);
        for (var index = 0u; index < n_cell_readings; index++) {
            let angle = (f32(index) + 0.5) * stretch;
            let share = (held + rate * tan(angle));
            let whole = share.x + share.y + share.z + share.w;
            let reading = (readings[vertices.x] * share.x + readings[vertices.y] * share.y
                           + readings[vertices.z] * share.z + readings[vertices.w] * share.w) / whole;
            let height = (relief[vertices.x] * share.x + relief[vertices.y] * share.y
                          + relief[vertices.z] * share.z + relief[vertices.w] * share.w) / whole;
            // The relief's slope here, between the corners' own, and its part along the sphere at this place, read
            // by the lamp's direction and by the ray's as shares of its steepest.
            let slope = (slopes[vertices.x] * share.x + slopes[vertices.y] * share.y
                         + slopes[vertices.z] * share.z + slopes[vertices.w] * share.w);
            let here = (place + direction * tan(angle)) * cos(angle);
            let onward = (direction - place * tan(angle)) * cos(angle);
            let along = here.dual_inverse() & lamp;
            let aside_of = sqrt(max(1.0 - along * along, 1e-6));
            let outward = slope & here;
            let steepest = sqrt(max(slope.scalar_norm_squared() - outward * outward, 1e-12));
            let mirrored = sqrt(max(2.0 - 2.0 * (onward.dual_inverse() & lamp) / aside_of, 1e-6));
            let surface = surface_of(((slope & lamp) - outward * along) / (steepest * aside_of), (slope & onward) / steepest, mirrored);
            light = gathered(light, reading, height, surface, stretch * near(depth + angle), depth + angle);
        }
        depth += crossed;
        if (light.passing < 0.004 || depth >= reach - 1e-5) { break; }
        // On the sphere again where the chord leaves, the direction turned along with the place.
        let shrink = inverseSqrt(1.0 + run * run);
        let arrived = (place + direction * run) * shrink;
        direction = (direction - place * run) * shrink;
        place = arrived;
        let over = beyond[base + left];
        entered = over % 4u;
        cell = over / 4u;
    }
    return light.colour + light.passing * background;
}
"""


@cache
def torus_shader(gathering: Gathering) -> Shader:
    """Compile and cache the tracer of a periodic lattice in this module's algebra of space, its light gathered by
    `gathering`."""
    return Shader(supersampled() + shared + gathering.source + torus_source, ga,
                  dict(Point=Point, Plane=Plane) | gathering.types,
                  dict(planes=planes, directions=planes.dual(), lamp_reach=np.float32(np.sqrt(0.36 + 0.25 + 0.3844)),
                       n_kept_lines=np.uint32(n_kept_lines), n_grid_crossings=np.uint32(n_grid_crossings))
                  | gathering.constants)


@cache
def sphere_shader(Point: GAType, Plane: GAType, gathering: Gathering) -> Shader:
    """Compile and cache the tracer of a three-sphere of tetrahedra whose vertices are `Point` and whose corner
    weights are read by `Plane`, its light gathered by `gathering`."""
    return Shader(supersampled() + shared + gathering.source + sphere_source, Point.algebra,
                  dict(Point=Point, Plane=Plane) | gathering.types,
                  dict(n_portals=np.uint32(n_portals), n_cell_readings=np.uint32(n_cell_readings),
                       n_kept_lines=np.uint32(n_kept_lines)) | gathering.constants)


def looking(at: Extensor, distance: float, azimuth: float, elevation: float, half_angle: float, reach: float,
            shape: tuple[int, int]) -> View:
    """A view of the torus facing the place `at` (`[] Point-` of this module's algebra) from `distance` away, along
    the direction `azimuth` around from `x` towards `y` and `elevation` up from their plane towards `z`."""
    turn = (mv.xy * (-azimuth / 2)).exp() * (mv.zx * (elevation / 2)).exp()   # [] Rotor+
    toward, across, up = turn >> facing
    return View(at - toward * distance, toward, across, up, half_angle, reach, shape)


def lit(look: Look) -> dict:
    """The values `glow` declares, for a `look`, its inks filled up to four with black."""
    inks = np.zeros((4, 3))
    inks[:len(look.inks)] = look.inks
    return dict(ink_0=inks[0], ink_1=inks[1], ink_2=inks[2], ink_3=inks[3], exposure=np.float32(look.exposure),
                floor_share=np.float32(look.floor), opacity=np.float32(look.opacity),
                shading=np.float32(look.shading), rim=np.float32(look.rim), gloss=np.float32(look.gloss),
                background=np.asarray(look.background, dtype=float))


def strength(readings: np.ndarray, look: Look) -> np.ndarray:
    """All of each place's readings together as `glow` shows them (`[...]` from `[..., n_readings]`): the relief
    that shades it."""
    return np.maximum(np.abs(readings) / look.exposure - look.floor, 0).sum(axis=-1) / (1 - look.floor)


def four(readings: np.ndarray) -> np.ndarray:
    """Readings (`[n_places, n_readings]`) filled up to four to a place with nothing."""
    filled = np.zeros((len(readings), 4), dtype=np.float32)
    filled[:, :readings.shape[-1]] = readings
    return filled


def framed(view: View, web: Web) -> dict:
    """The values `shared` and a tracer's eye declare, for a `view` and a `web`."""
    half_height = view.half_angle if view.fisheye else np.tan(view.half_angle)
    return dict(eye=view.eye, toward=view.toward, across=view.across, up=view.up, reach=np.float32(view.reach),
                half_height=np.float32(half_height), fisheye=np.uint32(view.fisheye),
                grain=np.float32(2 * half_height / view.shape[0]), line_ink=np.asarray(web.ink, dtype=float),
                line_width=np.float32(web.width), line_strength=np.float32(web.strength))


def trace_torus(readings: np.ndarray, relief: np.ndarray, periods: np.ndarray, view: View, web: Web,
                spacing: np.ndarray, gathering: Gathering, values: dict) -> np.ndarray:
    """The picture (`uint8` RGB `[rows, columns, 3]`) of a field filling a torus, from `readings` at its lattice's
    sites (`[n_x, n_y, n_z, n_readings]`) and a `relief` there (`[n_x, n_y, n_z]`), its light gathered by
    `gathering`; `values` binds the uniforms that declares, and the `background`. The torus closes after `periods` (`[3]`) along its axes, the lengths in which `view` is
    placed, and `web`'s lines run along the axes every `spacing` (`[3]`) of them."""
    sites = readings.shape[:3]
    site = (np.asarray(periods) / sites).min()
    n_steps = np.ceil(readings_per_site * view.reach / site)
    image = torus_shader(gathering)(
        view.shape, readings=four(readings.reshape(-1, readings.shape[-1])),
        relief=np.asarray(relief, dtype=np.float32).reshape(-1), sites=np.array(sites, dtype=np.uint32),
        periods=np.asarray(periods, dtype=float), n_steps=np.uint32(n_steps), slope_step=np.float32(site),
        line_spacing=np.asarray(spacing, dtype=float),
        **framed(view, web), **values)["image"]
    return np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)


def torus(readings: np.ndarray, periods: np.ndarray, look: Look, view: View, web: Web, spacing: np.ndarray) -> np.ndarray:
    """The picture (`uint8` RGB `[rows, columns, 3]`) of a field filling a torus, each of its signed `readings` at
    the lattice's sites (`[n_x, n_y, n_z, n_readings]`) shown by its size in its ink of `look`. The torus closes
    after `periods` (`[3]`) along its axes, the lengths in which `view` is placed, and `web`'s lines run along the
    axes every `spacing` (`[3]`) of them, which `grid_spacing` sets from the lattice the field was computed on."""
    return trace_torus(readings, strength(readings, look), periods, view, web, spacing, glow, lit(look))


def skinned(look: Look, level: float) -> dict:
    """The values `skin` declares, for a `look` and the `level` its surface stands at."""
    return lit(look) | dict(level=np.float32(level), band=np.float32(skin_band * level))


def torus_surface(readings: np.ndarray, relief: np.ndarray, level: float, periods: np.ndarray, look: Look, view: View,
                  web: Web, spacing: np.ndarray) -> np.ndarray:
    """The picture (`uint8` RGB `[rows, columns, 3]`) of the surface on which a `relief` at a torus's sites
    (`[n_x, n_y, n_z]`) crosses `level`, coloured by the signed `readings` there (`[n_x, n_y, n_z, n_readings]`),
    each by its size in its ink of `look`; the surface is as crisp as the look's opacity is high. The rest is as
    for `torus`."""
    return trace_torus(readings, relief, periods, view, web, spacing, skin, skinned(look, level))


def upsample(readings: np.ndarray, factor: int) -> np.ndarray:
    """Periodic trigonometric interpolation of `readings` (`[n_x, n_y, n_z, ...]`) to `factor`
    times as many sites along each of the first three axes."""
    if factor == 1:
        return readings
    for axis in range(3):
        n = readings.shape[axis]
        spectrum = np.moveaxis(np.fft.rfft(readings, axis=axis), axis, -1)
        padded = np.zeros(spectrum.shape[:-1] + (n * factor // 2 + 1,), dtype=complex)
        padded[..., :spectrum.shape[-1]] = spectrum
        if n % 2 == 0:
            padded[..., n // 2] *= 0.5
        readings = np.moveaxis(np.fft.irfft(padded, n=n * factor, axis=-1) * factor, -1, axis)
    return readings


def grid_spacing(sites: tuple[int, int, int], periods: np.ndarray, reach: float) -> np.ndarray:
    """How far apart a torus's grid lines stand along each axis (`[3]`), for a lattice of `sites` closing after
    `periods`: a power of two of the lattice's own steps that divides its period, the one that puts nearest to
    `cells_along_reach` cells along a ray's `reach`."""
    steps = np.asarray(periods) / sites
    wanted = reach / cells_along_reach
    doublings = [[2 ** power for power in range(count.bit_length()) if count % 2 ** power == 0] for count in sites]
    return np.array([step * min(choices, key=lambda cubes: abs(np.log(cubes * step / wanted)))
                     for step, choices in zip(steps, doublings)])


def six_hundred_cell(frame: Extensor) -> Extensor:
    """The seventy-two great circles on which the edges of a 600-cell lie, each as two of its points a quarter turn
    apart (`[n_circles, 2] Point-`), on the unit sphere of the four points `frame` (`[4] Point-`), themselves a
    quarter turn apart."""
    golden = (1 + np.sqrt(5)) / 2
    signs = np.array(np.meshgrid(*[(-1.0, 1.0)] * 4, indexing="ij")).reshape(4, -1).T   # [16, 4]
    even = [(0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2), (1, 0, 3, 2), (1, 2, 0, 3), (1, 3, 2, 0),
            (2, 0, 1, 3), (2, 1, 3, 0), (2, 3, 0, 1), (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0)]
    mixed = (signs * np.array([golden, 1, 1 / golden, 0]) / 2)[:, even].reshape(-1, 4)
    vertices = np.unique(np.round(np.concatenate([np.eye(4), -np.eye(4), signs / 2, mixed]), 9), axis=0)   # [120, 4]
    # Two vertices a tenth of a turn apart share an edge; every edge's great circle holds ten of them.
    first, second = np.nonzero(np.triu(np.isclose(vertices @ vertices.T, golden / 2)))
    aside = vertices[second] - (golden / 2) * vertices[first]
    aside /= np.linalg.norm(aside, axis=-1, keepdims=True)
    # A circle's plane, whichever of its edges gives it and either way round: its six areas, the first that is
    # not nothing made positive.
    pairs = np.triu_indices(4, 1)
    areas = vertices[first][:, pairs[0]] * aside[:, pairs[1]] - vertices[first][:, pairs[1]] * aside[:, pairs[0]]
    leading = np.take_along_axis(areas, np.argmax(np.abs(areas) > 1e-6, axis=-1)[:, None], axis=-1)
    _, kept = np.unique(np.round(areas * np.sign(leading), 6), axis=0, return_index=True)
    coordinates = np.stack((vertices[first][kept], aside[kept]), axis=1)      # [n_circles, 2, 4]
    return (frame * coordinates).sum(axis=-1)


def crossed(topology: Simplicial, weights: Extensor) -> Cells:
    """The tetrahedra of `topology`, a closed three-sphere, as a ray crosses them, from the plane at each corner that
    reads one there and nothing on the face opposite (`weights`, `[4] Plane+[T]`)."""
    beyond, back = topology.neighbours                                        # [T, 4], [T, 4]
    return Cells(weights, topology.elements[3].astype(np.uint32), topology.incidence[3, 0],
                 (4 * beyond + back).astype(np.uint32).reshape(-1))


def cells(topology: Simplicial, points: Extensor) -> Cells:
    """The tetrahedra of `topology`, a closed three-sphere whose vertices `points` (`Point-[V]`) lie on the unit
    sphere of their four directions, as a ray crosses them."""
    own = topology.incidence[3, 0] * points                                   # [4] Point-[T]
    others = topology.off[3, 0] * points                                      # [3, 4] Point-[T]
    # The plane through a tetrahedron's other three corners and the sphere's centre reads nothing on that face, and
    # is scaled to read one at the corner itself.
    faces = others[0] & others[1] & others[2]                                 # [4] Plane-[T]
    return crossed(topology, faces / (faces & own))


def trace_sphere(cells: Cells, readings: np.ndarray, relief: np.ndarray, view: View, web: Web, circles: Extensor,
                 gathering: Gathering, values: dict) -> np.ndarray:
    """The picture (`uint8` RGB `[rows, columns, 3]`) of a field filling a three-sphere, from `readings` at its
    vertices (`[V, n_readings]`) and a `relief` there (`[V]`), its light gathered by `gathering`, which may declare
    uniforms but no storage arrays; `values` binds those uniforms, and the `background`. `view`'s four points lie on the unit sphere a quarter turn apart, and its reach is an
    angle. `web`'s lines are the great circles through the pairs of points `circles` (`[n_circles, 2] Point-`), each
    pair a quarter turn apart."""
    flat = stack(tuple(cells.weights.batch()), axis=-1).reshape(-1)           # [4 * T] Plane+
    Plane = flat.gatype
    # The eye is inside the tetrahedron all of whose corners weigh it positively.
    first = int(np.asarray((flat.reshape(-1, 4) & view.eye).to_array()).min(axis=-1).argmax())
    # The relief changes evenly across a tetrahedron, by its corners' weights; a vertex takes the slopes of the
    # tetrahedra around it together, which shades the sphere without showing them.
    height = cells.weights.context.multivector.scalar(np.asarray(relief)[:, None]).field()   # Scalar+[V]
    slopes = (cells.incidence.adjugate() * (cells.weights * (cells.incidence * height)).sum(axis=0)).sum(axis=0)   # Plane+[V]
    image = sphere_shader(Plane.derive.dual, Plane, gathering)(
        view.shape, readings=four(readings), relief=np.asarray(relief, dtype=np.float32), weights=flat,
        slopes=slopes.batch(), corners=cells.corners, beyond=cells.beyond, circles=circles.reshape(-1),
        n_circles=np.uint32(len(circles)), first=np.uint32(first), **framed(view, web), **values)["image"]
    return np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)


def sphere(cells: Cells, readings: np.ndarray, look: Look, view: View, web: Web, circles: Extensor) -> np.ndarray:
    """The picture (`uint8` RGB `[rows, columns, 3]`) of a field filling a three-sphere, each of its signed
    `readings` at the vertices (`[V, n_readings]`) shown by its size in its ink of `look`. `view`'s four points lie
    on the unit sphere a quarter turn apart, and its reach is an angle. `web`'s lines are the great circles through
    the pairs of points `circles` (`[n_circles, 2] Point-`), each pair a quarter turn apart."""
    return trace_sphere(cells, readings, strength(readings, look), view, web, circles, glow, lit(look))


def sphere_surface(cells: Cells, readings: np.ndarray, relief: np.ndarray, level: float, look: Look, view: View,
                   web: Web, circles: Extensor) -> np.ndarray:
    """The picture (`uint8` RGB `[rows, columns, 3]`) of the surface on which a `relief` at a three-sphere's vertices
    (`[V]`) crosses `level`, coloured by the signed `readings` there (`[V, n_readings]`), each by its size in its ink
    of `look`; the surface is as crisp as the look's opacity is high. The rest is as for `sphere`."""
    return trace_sphere(cells, readings, relief, view, web, circles, skin, skinned(look, level))
