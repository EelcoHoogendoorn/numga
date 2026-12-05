"""Pictures of Skyrmions on the three-sphere, seen by an eye inside it, in two readings of the same state.

Both panels are traced by `numga.render.volumes` along great circles through the sphere's tetrahedra. The left panel
draws each nucleus as glass wherever its baryon density lies above a threshold, tinted by the direction of the chiral
field's pion bivector `(de, ea, ad)` through `pion_glass`. The right panel renders static potential energy in blue
and turning rate in gold through `glow`. `colourings_figure` sets a third reading beside them showing the three pion
planes as red, green and blue. The eye stays fixed in every animation.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache

import numpy as np
from matplotlib.figure import Figure

from numga import stack
from numga.render import volumes as tracing
from numga.topology import Simplicial
from numga.wgsl import Shader, supersampled
from examples.standard_model.nuclear_skyrmions import universe as core
from examples.util import shapes
from examples.util.panels import image_figure

shape = (300, 300)
notebook_panel_shape = (180, 240)
default_alpha_scale = 7.4
default_baryon_floor_share = 0.50
# The share of a full turn away from the vacuum below which the field's pion planes show nothing.
pion_floor_share = 0.7
default_potential_floor_share = 0.48
# How much of what lies behind it a unit angle of a surface hides: enough to close it within a tetrahedron.
surface_opacity = 60.0
equator_distance = float(np.pi / 2.0)
equator_fov = float(np.radians(110.0))
view_distance = 2.95
# The colour of empty space, which the example's web page shares.
background = np.array([0.014, 0.019, 0.034], dtype=np.float32)      # [3]
# The chiral field's three pion planes, and the inks of the potential energy and the turning rate.
pion_planes = stack((core.mv.de, core.mv.ea, core.mv.ad))                     # [3] Rate+
energy_inks = np.array([[0.10, 0.40, 1.00], [1.00, 0.66, 0.12]])              # [2, 3]

# What a stretch of a ray gathers in the left panel. A reading holds the baryon density and the chiral field's three
# pion components; the relief is the baryon density, so the glass's surfaces are its level sets.
pion_glass = tracing.Gathering("""
var<uniform> level: f32;
var<uniform> depth_of_glass: f32;
var<uniform> opacity: f32;

// The direction of the pion bivector as a colour: around the `ad` axis a wheel of hues, towards it and away from it
// two colours of their own, so that opposite directions never share one.
fn pion_colour(pion: Turning) -> vec3<f32> {
    let unit = pion / max(pion.norm(), 1e-6);
    let on_de = unit & patch_de;
    let on_ea = unit & patch_ea;
    let on_ad = unit & patch_ad;
    let around = 1.0 / max(sqrt(max(1.0 - on_ad * on_ad, 0.0)), 0.14);
    let wheel = 0.5 + 0.5 * clamp(vec3<f32>(on_de, -0.5 * on_de + 0.8660254 * on_ea, -0.5 * on_de - 0.8660254 * on_ea) * around,
                                  vec3<f32>(-1.0), vec3<f32>(1.0));
    let pole = select(vec3<f32>(1.00, 0.34, 0.20), vec3<f32>(0.36, 0.94, 1.00), on_ad >= 0.0);
    return mix(pow(wheel, vec3<f32>(0.80)), pole, pow(abs(on_ad), 1.25) * 0.72);
}

fn gathered(light: Light, reading: vec4<f32>, height: f32, surface: vec3<f32>, stretch: f32, depth: f32) -> Light {
    // How far above the level the baryon density stands, in the depths over which the glass thickens.
    let excess = max(height - level, 0.0) / depth_of_glass;
    if (excess <= 1e-4) { return light; }
    // The pion bivector again, from its three components.
    let tint = pion_colour((turning_planes * reading.yzw).sum());
    let rim = pow(1.0 - surface.y, 2.3);
    let lit = tint * (0.36 + 0.56 * surface.x + 0.44 * rim) + vec3<f32>(0.96, 0.98, 1.0) * (0.38 * pow(surface.z, 24.0));
    // A thin skin just above the level, and a glow of its own where the density stands high.
    let skin = 0.58 * exp(-20.0 * (excess - 0.42) * (excess - 0.42));
    let inner = tint * (0.56 * smoothstep(0.50, 1.55, excess)) + vec3<f32>(0.16) * smoothstep(1.15, 2.25, excess);
    let hidden = 1.0 - exp(-opacity * (pow(excess, 1.45) + skin) * stretch);
    return Light(light.colour + light.passing * hidden * (lit + inner) * exp(-0.14 * depth), light.passing * (1.0 - hidden));
}
""", dict(Turning=core.Rate), dict(turning_planes=pion_planes, patch_de=core.mv.de.dual(), patch_ea=core.mv.ea.dual(),
                                   patch_ad=core.mv.ad.dual()))

# Crisp supersampled `S^3` portal tracer with two locked-view readings:
# mode 0 = exact analytic linear-rational baryon isosurface hit coloured by the full `S^2` pion bivector;
# mode 1 = 12-sample dual-lit Derrick virial pressure (molten amber-gold outward core inside glassy sapphire skin).
sculpted_pressure_source = """
var<storage, read> coframe: array<Plane>;
var<storage, read> beyond: array<u32>;
var<storage, read> corners: array<vec4<u32>>;
var<storage, read> spins: array<Chiral>;
var<storage, read> slopes: array<Plane>;
var<storage, read> readings: array<vec2<f32>>;
var<uniform> eye_frame: Motor;
var<uniform> start_tet: u32;
var<uniform> half_height: f32;
var<uniform> render_mode: u32;
var<uniform> b_iso: f32;
var<uniform> p_floor: f32;
var<uniform> p_scale: f32;

alias Sample = vec3<f32>;

fn p_dot(a: Point, b: Point) -> f32 {
    return a.dual_inverse() & b;
}

fn p_unit(a: Point) -> Point {
    return a / max(a.dual_inverse().norm(), 1e-7);
}

fn along(place: Point, toward: Point) -> Point {
    let tangent = toward - place * p_dot(place, toward);
    return p_unit(tangent);
}

fn vivid_bivector_colour(turning: Rate) -> vec3<f32> {
    let unit = turning / max(turning.norm(), 1e-6);
    let nx = unit & axis_de;
    let ny = unit & axis_ea;
    let nz = unit & axis_ad;
    let eq_scale = 1.0 / max(sqrt(max(1.0 - nz * nz, 0.0)), 0.14);
    let c0 = nx * eq_scale;
    let c1 = (-0.5 * nx + 0.8660254 * ny) * eq_scale;
    let c2 = (-0.5 * nx - 0.8660254 * ny) * eq_scale;
    let wheel = 0.5 + 0.5 * clamp(vec3<f32>(c0, c1, c2), vec3<f32>(-1.0), vec3<f32>(1.0));
    let vivid = pow(wheel, vec3<f32>(1.12));
    let north = vec3<f32>(0.10, 0.94, 1.00);
    let south = vec3<f32>(1.00, 0.22, 0.24);
    let pole = select(south, north, nz >= 0.0);
    return mix(vivid, pole, pow(abs(nz), 1.08) * 0.78);
}

fn signed_pressure_colour(reading: f32, exc: f32) -> vec3<f32> {
    // Positive = outward quartic Skyrme core pressure (molten amber -> warm gold);
    // negative = inward confining pion tension (deep sapphire -> electric cyan).
    let t = clamp(exc / 1.45, 0.0, 1.0);
    let pos = mix(vec3<f32>(0.98, 0.42, 0.06), vec3<f32>(1.00, 0.92, 0.56), t);
    let neg = mix(vec3<f32>(0.08, 0.30, 0.96), vec3<f32>(0.34, 0.96, 1.00), t);
    return select(neg, pos, reading >= 0.0);
}

fn tonemap(col: vec3<f32>) -> vec3<f32> {
    let lum = 0.2126 * col.x + 0.7152 * col.y + 0.0722 * col.z;
    let mapped = col * ((lum / (1.0 + 0.24 * lum)) / max(lum, 1e-6));
    return clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample(pixel: vec2<f32>) -> Sample {
    let across = screen(pixel) * half_height;
    var pos = eye_frame >> origin;
    let tangent = (frame * vec3<f32>(0.0, across.x, across.y)).sum();
    var dir = eye_frame >> p_unit(forward + tangent);
    let key_light = eye_frame >> lamp_local;
    let fill_light = eye_frame >> fill_local;

    var tet = start_tet;
    var entry_face = 4u;
    var total_angle = 0.0;
    var colour = vec3<f32>(0.0);
    var transmission = 1.0;

    for (var step = 0u; step < n_portal_steps; step++) {
        let base = tet * 4u;
        let c0 = coframe[base];
        let c1 = coframe[base + 1u];
        let c2 = coframe[base + 2u];
        let c3 = coframe[base + 3u];
        let l = vec4<f32>(c0 & pos, c1 & pos, c2 & pos, c3 & pos);
        let dl = vec4<f32>(c0 & dir, c1 & dir, c2 & dir, c3 & dir);
        var u_exit = 1e30;
        var exit_face = 0u;
        for (var face = 0u; face < 4u; face++) {
            if (face != entry_face && dl[face] < -1e-7) {
                let d_f = max(0.0, -l[face] / dl[face]);
                if (d_f < u_exit) {
                    u_exit = d_f;
                    exit_face = face;
                }
            }
        }
        if (u_exit > 1e20) { break; }
        let interval = clamp(min(atan(u_exit), view_distance - total_angle), 0.0, 1.50);
        let u_max = tan(interval);
        let verts = corners[tet];
        let r0 = readings[verts.x];
        let r1 = readings[verts.y];
        let r2 = readings[verts.z];
        let r3 = readings[verts.w];

        if (render_mode == 0u) {
            let bmax = max(max(r0.x, r1.x), max(r2.x, r3.x));
            if (bmax >= b_iso && interval > 1e-6) {
                let sum_c = c0 + c1 + c2 + c3;
                let b0 = r0.x * l.x + r1.x * l.y + r2.x * l.z + r3.x * l.w;
                let db = r0.x * dl.x + r1.x * dl.y + r2.x * dl.z + r3.x * dl.w;
                let s0 = sum_c & pos;
                let ds = sum_c & dir;
                let f_in = b0 - b_iso * s0;
                let f_out = (b0 + db * u_max) - b_iso * (s0 + ds * u_max);
                var hit_iso = false;
                var u_hit = u_max;
                if (f_in >= 0.0) {
                    hit_iso = true;
                    u_hit = 0.0;
                } else if (f_out >= 0.0) {
                    let denom = db - b_iso * ds;
                    if (abs(denom) > 1e-8) {
                        let uh = -f_in / denom;
                        if (uh >= 0.0 && uh <= u_max) {
                            hit_iso = true;
                            u_hit = uh;
                        }
                    }
                }
                if (hit_iso) {
                    let w = l + dl * u_hit;
                    let place = p_unit(pos + dir * u_hit);
                    let spin = spins[verts.x] * w.x + spins[verts.y] * w.y + spins[verts.z] * w.z + spins[verts.w] * w.w;
                    let tint = vivid_bivector_colour(spin.cast(Rate));
                    let sl = slopes[verts.x] * w.x + slopes[verts.y] * w.y + slopes[verts.z] * w.z + slopes[verts.w] * w.w;
                    let normal = along(place, sl.dual());
                    let to_eye = -((dir - pos * u_hit) / sqrt(1.0 + u_hit * u_hit));
                    let facing = normal * select(-1.0, 1.0, p_dot(normal, to_eye) >= 0.0);
                    let to_key = along(place, key_light);
                    let to_fill = along(place, fill_light);
                    let key_diff = max(p_dot(facing, to_key), 0.0);
                    let fill_diff = max(p_dot(facing, to_fill), 0.0);
                    let ndv = max(p_dot(facing, to_eye), 0.0);
                    let fresnel = pow(max(1.0 - ndv, 0.0), 2.5);
                    let half_k = along(place, to_key + to_eye);
                    let half_f = along(place, to_fill + to_eye);
                    let spec_k = pow(max(p_dot(facing, half_k), 0.0), 48.0);
                    let spec_kb = pow(max(p_dot(facing, half_k), 0.0), 14.0);
                    let spec_f = pow(max(p_dot(facing, half_f), 0.0), 24.0);
                    // Subtle depth darkening separates front ribs from interior back walls seen through the holes.
                    let dist_hit = total_angle + atan(u_hit);
                    let depth = exp(-0.22 * max(dist_hit - 0.65, 0.0));
                    let lit = tint * (0.20 + 0.78 * key_diff + 0.28 * fill_diff)
                            + mix(tint, vec3<f32>(0.94, 0.97, 1.0), 0.45) * (0.36 * fresnel)
                            + vec3<f32>(1.00, 0.99, 0.97) * (0.56 * spec_k + 0.14 * spec_kb)
                            + mix(tint, vec3<f32>(1.0, 0.96, 0.92), 0.40) * (0.18 * spec_f);
                    return tonemap(lit * depth);
                }
            }
        } else {
            let pmax_pos = max(max(r0.y, r1.y), max(r2.y, r3.y));
            let pmax_neg = max(max(-r0.y, -r1.y), max(-r2.y, -r3.y));
            if ((pmax_pos >= p_scale || pmax_neg > p_floor) && interval > 1e-6) {
                let sum_c = c0 + c1 + c2 + c3;
                let s0 = sum_c & pos;
                let ds = sum_c & dir;
                // Exact analytic linear-rational hit on the positive outward Skyrme core (`p_raw == p_scale`).
                var hit_gold = false;
                var u_gold = u_max;
                if (pmax_pos >= p_scale) {
                    let p0 = r0.y * l.x + r1.y * l.y + r2.y * l.z + r3.y * l.w;
                    let dp = r0.y * dl.x + r1.y * dl.y + r2.y * dl.z + r3.y * dl.w;
                    let f_in = p0 - p_scale * s0;
                    let f_out = (p0 + dp * u_max) - p_scale * (s0 + ds * u_max);
                    if (f_in >= 0.0) {
                        hit_gold = true;
                        u_gold = 0.0;
                    } else if (f_out >= 0.0) {
                        let denom = dp - p_scale * ds;
                        if (abs(denom) > 1e-8) {
                            let uh = -f_in / denom;
                            if (uh >= 0.0 && uh <= u_max) {
                                hit_gold = true;
                                u_gold = uh;
                            }
                        }
                    }
                }
                // Integrate translucent sapphire-cyan confining pion tension (`P < 0`) strictly in front of the gold core.
                let int_neg = atan(u_gold);
                if (pmax_neg > p_floor && int_neg > 1e-6) {
                    let spacing = int_neg / f32(n_volume_samples);
                    for (var s_idx = 0u; s_idx < n_volume_samples; s_idx++) {
                        let ang = (f32(s_idx) + 0.5) * spacing;
                        let u = tan(ang);
                        let w = l + dl * u;
                        let inv_s = 1.0 / max(sum_c & (pos + dir * u), 1e-6);
                        let p_raw = (r0.y * w.x + r1.y * w.y + r2.y * w.z + r3.y * w.w) * inv_s;
                        if (p_raw >= -p_floor) { continue; }
                        let exc = (-p_raw - p_floor) / 0.42;
                        if (exc <= 1e-4) { continue; }
                        let sigma = 10.5 * pow(exc, 1.55);
                        let alpha = 1.0 - exp(-sigma * spacing);
                        if (alpha <= 1e-5) { continue; }
                        let place = p_unit(pos + dir * u);
                        let tint = signed_pressure_colour(p_raw, exc);
                        let sl = slopes[verts.x] * w.x + slopes[verts.y] * w.y + slopes[verts.z] * w.z + slopes[verts.w] * w.w;
                        let normal = along(place, sl.dual());
                        let to_eye = -((dir - pos * u) / sqrt(1.0 + u * u));
                        let facing = normal * select(-1.0, 1.0, p_dot(normal, to_eye) >= 0.0);
                        let to_key = along(place, key_light);
                        let to_fill = along(place, fill_light);
                        let key_diff = max(p_dot(facing, to_key), 0.0);
                        let fill_diff = max(p_dot(facing, to_fill), 0.0);
                        let ndv = max(p_dot(facing, to_eye), 0.0);
                        let fresnel = pow(max(1.0 - ndv, 0.0), 2.2);
                        let half_k = along(place, to_key + to_eye);
                        let spec_k = pow(max(p_dot(facing, half_k), 0.0), 28.0);
                        let lit = tint * (0.20 + 0.80 * key_diff + 0.24 * fill_diff)
                                + mix(tint, vec3<f32>(0.76, 0.96, 1.0), 0.45) * (0.42 * fresnel)
                                + vec3<f32>(0.88, 0.96, 1.00) * (0.34 * spec_k);
                        let emit = tint * (0.44 * smoothstep(0.10, 0.95, exc));
                        let depth = exp(-0.14 * (total_angle + ang));
                        colour = colour + transmission * alpha * (lit + emit) * depth;
                        transmission = transmission * (1.0 - alpha);
                        if (transmission < 0.004) { break; }
                    }
                }
                if (hit_gold) {
                    let w = l + dl * u_gold;
                    let place = p_unit(pos + dir * u_gold);
                    let sl = slopes[verts.x] * w.x + slopes[verts.y] * w.y + slopes[verts.z] * w.z + slopes[verts.w] * w.w;
                    let normal = along(place, sl.dual());
                    let to_eye = -((dir - pos * u_gold) / sqrt(1.0 + u_gold * u_gold));
                    let facing = normal * select(-1.0, 1.0, p_dot(normal, to_eye) >= 0.0);
                    let to_key = along(place, key_light);
                    let to_fill = along(place, fill_light);
                    let key_diff = max(p_dot(facing, to_key), 0.0);
                    let fill_diff = max(p_dot(facing, to_fill), 0.0);
                    let ndv = max(p_dot(facing, to_eye), 0.0);
                    let fresnel = pow(max(1.0 - ndv, 0.0), 2.4);
                    let half_k = along(place, to_key + to_eye);
                    let half_f = along(place, to_fill + to_eye);
                    let spec_k = pow(max(p_dot(facing, half_k), 0.0), 44.0);
                    let spec_kb = pow(max(p_dot(facing, half_k), 0.0), 12.0);
                    let spec_f = pow(max(p_dot(facing, half_f), 0.0), 22.0);
                    // Rich burnished 24k amber-gold metallic core (`P > 0`).
                    let gold_base = vec3<f32>(1.00, 0.72, 0.18);
                    let dist_hit = total_angle + int_neg;
                    let depth = exp(-0.22 * max(dist_hit - 0.65, 0.0));
                    let lit = gold_base * (0.20 + 0.84 * key_diff + 0.28 * fill_diff)
                            + vec3<f32>(1.00, 0.88, 0.44) * (0.38 * fresnel)
                            + vec3<f32>(1.00, 0.98, 0.84) * (0.66 * spec_k + 0.22 * spec_kb)
                            + vec3<f32>(1.00, 0.78, 0.32) * (0.20 * spec_f);
                    colour = colour + transmission * lit * depth;
                    transmission = 0.0;
                    break;
                }
            }
        }

        total_angle = total_angle + interval;
        if (transmission < 0.004 || total_angle >= view_distance - 1e-5) { break; }
        let inv_len = inverseSqrt(1.0 + u_exit * u_exit);
        let next_pos = (pos + dir * u_exit) * inv_len;
        dir = (dir - pos * u_exit) * inv_len;
        pos = next_pos;
        let over = beyond[base + exit_face];
        entry_face = over % 4u;
        tet = over / 4u;
    }
    return tonemap(colour + transmission * background);
}
"""


@cache
def sculpted_and_pressure_shader() -> Shader:
    """Compiles and caches the 4x-SSAA `S^3` portal tracer for hard pion isosurfaces and blue-gold virial pressure."""
    lamp_raw = core.origin + core.mv.y.dual() * 0.50 + core.mv.z.dual() * 0.48 + core.mv.x.dual() * 0.24
    fill_raw = core.origin - core.mv.y.dual() * 0.46 - core.mv.z.dual() * 0.40 - core.mv.x.dual() * 0.18
    return Shader(
        supersampled() + sculpted_pressure_source,
        core.ga,
        dict(Point=core.Point, Plane=core.Plane, Chiral=core.Chiral, Rate=core.Rate, Motor=core.Motor),
        dict(
            origin=core.origin,
            frame=stack((core.mv.x, core.mv.y, core.mv.z)).dual(),
            forward=core.mv.x.dual(),
            axis_de=core.mv.de.dual(),
            axis_ea=core.mv.ea.dual(),
            axis_ad=core.mv.ad.dual(),
            lamp_local=lamp_raw / lamp_raw.antinorm(),
            fill_local=fill_raw / fill_raw.antinorm(),
            background=background,
            view_distance=np.float32(view_distance),
            n_portal_steps=np.uint32(384),
            n_volume_samples=np.uint32(12),
        ),
    )


def tangential_coframe(coframe: core.Plane) -> core.Plane:
    """Projects each tetrahedron's coframe planes tangent to `S^3` (`[4] Plane+[T]`) for smooth surface normals."""
    radial = coframe.sum(axis=0)                                     # Plane+[T]
    radial_dual = radial.dual()                                      # Point-[T]
    radial_norm2 = radial & radial_dual                              # Scalar+[T]
    return coframe - radial * ((coframe & radial_dual) / radial_norm2)


def smooth_slopes(
    topology: Simplicial,
    tangential: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    scalar_field: core.Scalar,
) -> core.Plane:
    """Volume-weighted tangential gradient averaged onto each vertex (`Plane+[V]`) for crisp Phong shading."""
    incidence = topology.incidence[3, 0]                             # [4] Scalar+[T <- V]
    cell_slope = (tangential * (incidence * scalar_field)).sum(axis=0)   # Plane+[T]
    return (incidence.adjugate() * (volumes * cell_slope / 4)).sum(axis=0) / cells


# --- plumbing -------------------------------------------------------------------------
@cache
def build_600_cell_web() -> tuple[core.Point, core.Point, core.Point]:
    """Symmetry-broken regular 600-cell vertices and edges supply a crisp curved-space reference web on `S^3`."""
    topology, coordinates = shapes.polytope((3, 3, 5))
    vertices = core.mv(core.Plane, coordinates).dual()               # [V] Point-
    vertices = vertices / vertices.antinorm()                        # [V] Point-
    # Generic Spin(4) tilt prevents 600-cell geodesic arcs from stacking directly onto canonical camera axes.
    tilt = ((core.mv.xw * 0.17 + core.mv.yz * 0.23).exp() * (core.mv.xy * 0.13).exp()).normalized()   # [] Motor+
    vertices = tilt >> vertices                                      # [V] Point-
    edges = topology.elements[1]                                     # [E, 2]
    return vertices, vertices[edges[:, 0]], vertices[edges[:, 1]]


def camera_frame(eye_distance: float, azimuth: float, elevation: float) -> tuple[core.Motor, core.Point]:
    """Fixed `Spin(4)` observer placed at `eye_distance` looking toward `origin` with a soft key lamp."""
    orbit = (core.mv.xy * (azimuth / 2)).exp() * (core.mv.xz * (elevation / 2)).exp()   # [] Motor+
    eye = orbit * (core.mv.xw * (-eye_distance / 2)).exp()           # [] Motor+
    lamp_local = core.origin + core.mv.y.dual() * 0.48 + core.mv.z.dual() * 0.44 + core.mv.x.dual() * 0.12   # [] Point-
    lamp = eye >> (lamp_local / lamp_local.antinorm())               # [] Point-
    return eye, lamp


def view_of(eye: core.Motor, field_of_view: float, panel_shape: tuple[int, int]) -> tracing.View:
    """The observer's place on the sphere and the three directions it faces along, across and up."""
    place, toward, across, up = eye >> stack((core.origin, core.mv.x.dual(), core.mv.y.dual(), core.mv.z.dual()))
    # These views span more than a quarter turn, which only a fisheye shows without stretching its edges.
    return tracing.View(place, toward, across, up, field_of_view / 2, view_distance, panel_shape, fisheye=True)


@cache
def reference_circles() -> core.Point:
    """The great circles of a 600-cell's edges (`[n_circles, 2] Point-`), tilted so that none lies along the eye's
    own directions."""
    tilt = ((core.mv.xw * 0.17 + core.mv.yz * 0.23).exp() * (core.mv.xy * 0.13).exp()).normalized()   # [] Motor+
    frame = tilt >> stack((core.mv.w, core.mv.x, core.mv.y, core.mv.z)).dual()   # [4] Point-
    return tracing.six_hundred_cell(frame)


def at_vertices(topology: Simplicial, volumes: core.Scalar, cells: core.Scalar, per_cell: core.Scalar) -> core.Scalar:
    """A density held on the tetrahedra (`Scalar+[T]`, or `[4] Scalar+[T]` at their corners), shared out to their
    vertices by volume (`Scalar+[V]`)."""
    incidence = topology.incidence[3, 0]                                      # [4] Scalar+[T <- V]
    return (incidence.adjugate() * (volumes * per_cell / 4)).sum(axis=0) / cells


def traced_panels(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    field: core.Chiral,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
    field_of_view: float,
    scales: tuple[float, float, float],
    panel_shape: tuple[int, int],
    alpha_scale: float,
    baryon_floor_share: float,
    potential_floor_share: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Four locked-view panels of one state showing pion-tinted baryon glass, baryon-surface pion colours,
    volumetric pion planes, and potential and kinetic energy."""
    crossed = tracing.crossed(topology, coframe)
    view = view_of(eye, field_of_view, panel_shape)
    web, circles = tracing.Web(), reference_circles()
    baryon_ref, potential_ref, kinetic_ref = scales
    # The field's components on its three pion planes: nothing in the vacuum and at a Skyrmion's centre.
    pion = np.stack([np.asarray(plane.reverse().scalar_product(field).batch().to_array()) for plane in pion_planes], axis=-1)   # [V, 3]
    signed_baryon = baryon & core.mv.xyzw.dual()                              # [4] Scalar+[T]
    density = np.asarray(at_vertices(topology, volumes, cells, signed_baryon).abs().batch().to_array())   # [V]
    glass = tracing.trace_sphere(
        crossed, np.concatenate((density[:, None], pion), axis=-1), density, view, web, circles, pion_glass,
        dict(level=np.float32(baryon_floor_share * baryon_ref), depth_of_glass=np.float32(0.18 * baryon_ref),
             opacity=np.float32(alpha_scale), background=background))
    finish = dict(opacity=alpha_scale, background=background)
    planes = tracing.sphere(crossed, pion, tracing.Look(
        tracing.blade_inks, exposure=1.0, floor=pion_floor_share, **finish), view, web, circles)
    surface = tracing.sphere_surface(crossed, pion, density, baryon_floor_share * baryon_ref, tracing.Look(
        tracing.blade_inks, exposure=1.0, **(finish | dict(opacity=surface_opacity))), view, web, circles)
    potential = np.asarray(at_vertices(topology, volumes, cells, potential_cell).abs().batch().to_array())   # [V]
    kinetic = np.sqrt(np.asarray(kinetic_vertex.abs().batch().to_array()))    # [V]
    energy = np.stack((potential / potential_ref, kinetic / np.sqrt(kinetic_ref)), axis=-1)   # [V, 2]
    energies = tracing.sphere(crossed, energy, tracing.Look(
        energy_inks, exposure=1.0, floor=potential_floor_share, **finish), view, web, circles)
    return glass, surface, planes, energies


def side_by_side(panels: tuple[np.ndarray, ...]) -> np.ndarray:
    """Panels of one height in a row, a strip of empty space between them."""
    gap = np.full((panels[0].shape[0], 4, 3), np.round(background * 255.0).astype(np.uint8), dtype=np.uint8)
    return np.concatenate([part for panel in panels for part in (panel, gap)][:-1], axis=1)


def render_dual_modes(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    field: core.Chiral,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
    field_of_view: float,
    scales: tuple[float, float, float],
    panel_shape: tuple[int, int] = shape,
    alpha_scale: float = default_alpha_scale,
    baryon_floor_share: float = default_baryon_floor_share,
    potential_floor_share: float = default_potential_floor_share,
) -> np.ndarray:
    """Renders side by side the pion glass (left) and the potential and kinetic energy (right) from one locked view."""
    glass, _, _, energies = traced_panels(
        topology, coframe, volumes, cells, eye, field, baryon, potential_cell, kinetic_vertex, field_of_view, scales,
        panel_shape, alpha_scale, baryon_floor_share, potential_floor_share)
    return side_by_side((glass, energies))


def colourings_figure(*state, panel_shape: tuple[int, int], alpha_scale: float, baryon_floor_share: float,
                      potential_floor_share: float) -> Figure:
    """Four-panel comparison figure showing pion glass, baryon-surface pion colours, volumetric pion planes,
    and field energies from left to right."""
    return image_figure(side_by_side(traced_panels(*state, panel_shape, alpha_scale, baryon_floor_share, potential_floor_share)))


def draw_dual_modes(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    field: core.Chiral,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
    field_of_view: float,
    scales: tuple[float, float, float],
    panel_shape: tuple[int, int] = shape,
    alpha_scale: float = default_alpha_scale,
    baryon_floor_share: float = default_baryon_floor_share,
    potential_floor_share: float = default_potential_floor_share,
) -> Figure:
    """Wraps a side-by-side dual-mode Skyrmion render into a native-pixel borderless figure."""
    return image_figure(render_dual_modes(
        topology, coframe, volumes, cells, eye, field, baryon, potential_cell, kinetic_vertex,
        field_of_view, scales, panel_shape=panel_shape, alpha_scale=alpha_scale,
        baryon_floor_share=baryon_floor_share, potential_floor_share=potential_floor_share,
    ))


def animate_dual_modes(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    frames: Iterator[tuple[core.Chiral, core.FourVolume, core.Scalar, core.Scalar]],
    field_of_view: float,
    scales: tuple[float, float, float],
    panel_shape: tuple[int, int] = (280, 280),
    alpha_scale: float = default_alpha_scale,
    baryon_floor_share: float = default_baryon_floor_share,
    potential_floor_share: float = default_potential_floor_share,
) -> Iterator[np.ndarray]:
    """Yields side-by-side locked-camera native-pixel RGB frames of `(field, baryon, potential, kinetic)` states."""
    for field, baryon, potential_cell, kinetic_vertex in frames:
        yield render_dual_modes(
            topology, coframe, volumes, cells, eye, field, baryon, potential_cell, kinetic_vertex,
            field_of_view, scales, panel_shape=panel_shape, alpha_scale=alpha_scale,
            baryon_floor_share=baryon_floor_share, potential_floor_share=potential_floor_share,
        )


def animate_surface_and_pressure(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    frames: Iterator[tuple[core.Chiral, core.FourVolume, core.Scalar]],
    field_of_view: float,
    baryon_ref: float,
    pressure_refs: tuple[float, float],
    panel_shape: tuple[int, int] = (280, 280),
    baryon_floor_share: float = default_baryon_floor_share,
    p_pos_gain: float = 1.60,
    p_neg_gain: float = 0.62,
    p_floor: float = 0.14,
    p_scale: float = 0.42,
) -> Iterator[np.ndarray]:
    """Yields locked-camera 4x-SSAA side-by-side frames pairing a crisp hard pion-coloured baryon isosurface (left)
    with crisp molten-gold core + glassy sapphire-cyan Derrick virial pressure (right)."""
    from numga import where

    crossed = tracing.crossed(topology, coframe)
    flat_coframe = stack(tuple(coframe.batch()), axis=-1).reshape(-1)   # [4 * T] Plane+
    start_tet = int(np.asarray((flat_coframe.reshape(-1, 4) & (eye >> core.origin)).to_array()).min(axis=-1).argmax())
    tangential = tangential_coframe(coframe)                         # [4] Plane+[T]
    shader = sculpted_and_pressure_shader()
    half_height = np.float32(np.tan(field_of_view / 2.0))
    p_pos_ref, p_neg_ref = max(pressure_refs[0], 1e-6), max(pressure_refs[1], 1e-6)
    b_scale = max(baryon_ref, 1e-6)

    for field, baryon, pressure_vertex in frames:
        signed_baryon = baryon & core.mv.xyzw.dual()                 # [4] Scalar+[T]
        density_field = at_vertices(topology, volumes, cells, signed_baryon).abs() / b_scale   # Scalar+[V]
        bal_pressure = where(
            pressure_vertex >= 0,
            pressure_vertex * (p_pos_gain / p_pos_ref),
            pressure_vertex * (p_neg_gain / p_neg_ref),
        )                                                            # Scalar+[V]
        baryon_slopes = smooth_slopes(topology, tangential, volumes, cells, density_field)     # Plane+[V]
        pressure_slopes = smooth_slopes(topology, tangential, volumes, cells, bal_pressure)    # Plane+[V]

        dens_arr = np.asarray(density_field.batch().to_array(), dtype=np.float32).ravel()      # [V]
        pres_arr = np.asarray(bal_pressure.batch().to_array(), dtype=np.float32).ravel()       # [V]
        readings = np.stack((dens_arr, pres_arr), axis=-1)           # [V, 2]
        common = dict(
            coframe=flat_coframe,
            beyond=crossed.beyond,
            corners=crossed.corners,
            spins=field.batch(),
            readings=readings,
            eye_frame=eye,
            start_tet=np.uint32(start_tet),
            half_height=half_height,
            b_iso=np.float32(baryon_floor_share),
            p_floor=np.float32(p_floor),
            p_scale=np.float32(p_scale),
        )
        left_f = shader(panel_shape, slopes=baryon_slopes.batch(), render_mode=np.uint32(0), **common)["image"]
        right_f = shader(panel_shape, slopes=pressure_slopes.batch(), render_mode=np.uint32(1), **common)["image"]
        left = np.round(np.clip(left_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        right = np.round(np.clip(right_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        yield side_by_side((left, right))


def animate_pion_glass_views(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eyes: tuple[core.Motor, ...],
    frames: Iterator[tuple[core.Chiral, core.FourVolume]],
    field_of_view: float,
    baryon_ref: float,
    panel_shape: tuple[int, int] = (260, 260),
    alpha_scale: float = default_alpha_scale,
    baryon_floor_share: float = default_baryon_floor_share,
    web_strength: float = 0.0,
) -> Iterator[np.ndarray]:
    """Yields locked-camera pion-glass RGB frames of `(field, baryon)` states from one or more fixed views."""
    crossed = tracing.crossed(topology, coframe)
    views = tuple(view_of(eye, field_of_view, panel_shape) for eye in eyes)
    web, circles = tracing.Web(strength=web_strength), reference_circles()
    params = dict(
        level=np.float32(baryon_floor_share * baryon_ref),
        depth_of_glass=np.float32(0.18 * baryon_ref),
        opacity=np.float32(alpha_scale),
        background=background,
    )
    for field, baryon in frames:
        pion = np.stack(
            [np.asarray(plane.reverse().scalar_product(field).batch().to_array()) for plane in pion_planes],
            axis=-1,
        )                                                            # [V, 3]
        signed_baryon = baryon & core.mv.xyzw.dual()                 # [4] FourVolume+
        density = np.asarray(at_vertices(topology, volumes, cells, signed_baryon).abs().batch().to_array())   # [V]
        readings = np.concatenate((density[:, None], pion), axis=-1)   # [V, 4]
        panels = tuple(
            tracing.trace_sphere(crossed, readings, density, view, web, circles, pion_glass, params)
            for view in views
        )
        yield panels[0] if len(panels) == 1 else side_by_side(panels)


def draw_equator_view(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    field: core.Chiral,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
) -> Figure:
    """Dual-mode figure of a three-sphere state framed from the locked equatorial observer."""
    scales = read_scales(topology, volumes, cells, baryon, potential_cell, kinetic_vertex)
    eye, _ = camera_frame(equator_distance, 0.0, 0.0)
    return draw_dual_modes(
        topology, coframe, volumes, cells, eye, field, baryon, potential_cell, kinetic_vertex,
        equator_fov, scales, panel_shape=notebook_panel_shape, alpha_scale=default_alpha_scale,
    )


def animate_equator_view(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    states: Iterable[tuple[core.Chiral, core.Rate, core.FourVolume, core.Scalar]],
) -> Iterator[np.ndarray]:
    """Yields locked-camera dual-mode RGB frames across `(field, rate, baryon, potential)` states."""
    stream = iter(states)
    first_field, first_rate, first_baryon, first_potential = next(stream)
    first_kinetic = first_rate & first_rate.dual()                   # Scalar+[V]
    scales = read_scales(topology, volumes, cells, first_baryon, first_potential, first_kinetic)
    eye, _ = camera_frame(equator_distance, 0.0, 0.0)

    def unpacked() -> Iterator[tuple[core.Chiral, core.FourVolume, core.Scalar, core.Scalar]]:
        yield first_field, first_baryon, first_potential, first_kinetic
        for field, rate, baryon, potential_cell in stream:
            yield field, baryon, potential_cell, rate & rate.dual()

    return animate_dual_modes(
        topology, coframe, volumes, cells, eye, unpacked(),
        equator_fov, scales, panel_shape=notebook_panel_shape, alpha_scale=default_alpha_scale,
    )


def read_scales(
    topology: Simplicial,
    volumes: core.Scalar,
    cells: core.Scalar,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
) -> tuple[float, float, float]:
    """Reads robust reference normalization scales `(baryon_ref, potential_ref, kinetic_ref)` at the visualization boundary."""
    signed_baryon = baryon & core.mv.xyzw.dual()                     # [4] Scalar+[T]
    vertex_baryon = at_vertices(topology, volumes, cells, signed_baryon).abs().to_array()
    vertex_potential = at_vertices(topology, volumes, cells, potential_cell).abs().to_array()
    vertex_kinetic = kinetic_vertex.abs().to_array()
    baryon_ref = max(float(np.percentile(vertex_baryon, 99.9)), 1e-4)
    potential_ref = max(float(np.percentile(vertex_potential, 99.9)), 1e-4)
    kinetic_ref = max(float(np.percentile(vertex_kinetic, 99.5)), 0.04 * potential_ref)
    return baryon_ref, potential_ref, kinetic_ref
