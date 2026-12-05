"""GPU rendering (`numga.render` and `numga.wgsl`) visualizes all three two-way electron–Maxwell
experiments and draws a four-panel quantitative diagnostic chart in the shared `charts.py` style.

Two-dimensional dipole emission damping and two-electron scattering panels composite simplicial
vertex fields, iso-contours, chamber outlines, and centroid trails directly on the GPU through
`Camera`, `contours`, `simplices`, and `drawing` in `core.ga`. Three-dimensional two-electron
helium frames trace flat-space rays through a graded tetrahedral ball directly in `core.ga` with
`numga.wgsl`, volumetrically integrating both electron probability clouds around a central nucleus
from locked cameras.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache

from matplotlib.figure import Figure
import numpy as np

from examples.standard_model.two_way_qed import core
from examples.util import charts
from numga import stack
from numga.render import Camera, contours, drawing, simplices
from numga.topology import Simplicial
from numga.wgsl import Shader, sampled

# --- plumbing
mv = core.mv
panel_size = 264
panel_gap = 2
gap_rgb = np.array([18, 22, 36], dtype=np.uint8)
dark_bg = np.array([0.016, 0.026, 0.058], dtype=np.float32)

# Colour palette shared across scenes and diagnostic charts.
blue = "#0072B2"
cyan = "#00B4D8"
orange = "#D55E00"
teal = "#009E73"
purple = "#882255"
muted = "#6E7681"


@dataclass(frozen=True)
class BallGpuGeometry:
    """The GPU ball geometry packs tetrahedral simplex gradients, neighbour portals, and
    outer-shell boundary triangles for volumetric ray-tracing in `core.ga`."""

    tet_corners: np.ndarray
    tet_gradients: core.Plane                                                 # [...] Plane+
    tet_v0: core.Point                                                        # [T] Point-
    tet_neighbours: np.ndarray
    tet_entries: np.ndarray
    bnd_verts: core.Point                                                     # [...] Point-
    bnd_normals: core.Plane                                                   # [...] Plane+
    bnd_tets: np.ndarray
    ball_radius: float


def scalar_array(value: core.Scalar) -> np.ndarray:
    """The scalar array reads a `float64` array from a `Scalar` extensor at the plotting boundary."""
    return np.asarray(value.batch().to_array(), dtype=np.float64)


def xy_coordinates(points: core.Point) -> np.ndarray:
    """The planar coordinates read Cartesian x and y values from intrinsic points by pairing against basis planes."""
    xy_planes = stack((mv.x, mv.y))                                           # [2] Plane+
    coords = xy_planes[:, None] & points.batch()[None, :]                     # [2, ...] Scalar+
    return np.moveaxis(coords.to_array(), 0, -1)


def dark_composite(picture: np.ndarray) -> np.ndarray:
    """The dark composite blends a straight-RGBA layer over `dark_bg` into `uint8` RGB pixels."""
    alpha = picture[..., 3:]
    rgb = picture[..., :3] * alpha + dark_bg[None, None, :] * (1.0 - alpha)
    return np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def compose_pair(left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
    """The composed pair joins two equal-height RGB panels across a two-pixel dark divider."""
    divider = np.broadcast_to(gap_rgb, (left_rgb.shape[0], panel_gap, 3))
    return np.concatenate((left_rgb, divider, right_rgb), axis=1)


def camera_2d(half_extent: float, n_pixels: int = panel_size) -> Camera:
    """The locked orthographic 2D camera reads x and y on flat points in `core.ga`."""
    return Camera(mv.x, mv.y, 0 * mv.x, 0 * mv.x, 1.0, np.zeros(2), np.array([half_extent, half_extent]), n_pixels)


def circle_points(radius: float, n_segments: int = 96) -> tuple[core.Point, Simplicial]:
    """The circle geometry generates points and a closed loop topology around a circle of `radius`
    using rotors in `xy`."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_segments, endpoint=False)
    rotors = (mv.xy * (-0.5 * angles)).exp()                                  # [n_segments] Rotor+
    pts = rotors >> (radius * mv.x.dual())                                    # [n_segments] Point-
    return pts, Simplicial.loops([n_segments])


def boundary_ring_topology(domain: core.SimplicialDomain) -> Simplicial:
    """The boundary ring topology collects the exterior edges of a two-dimensional domain."""
    ext_edges = domain.topology.elements[1][domain.topology.exterior[1]]
    return Simplicial(domain.n_elements[0], ext_edges)


def trail_draw(
    trail: list[core.Point],
    colour: np.ndarray,
    width: float,
    camera: Camera,
    opacity: float = 0.85,
) -> drawing.Draw | np.ndarray:
    """The trail draw call builds a GPU stroke chain along a sequence of intrinsic centroid points."""
    if len(trail) < 2:
        return np.zeros(camera.shape + (4,), dtype=np.float32)
    pts = stack(trail)                                                        # [...] Point-
    widths = np.linspace(width * 0.45, width, len(trail))
    return simplices.strokes(pts, Simplicial.chains([len(trail)]), colour, widths, camera, opacity=opacity)


def render_radiative_decay_frames(
    domain: core.SimplicialDomain,
    two_way_frames: Iterable[tuple[core.Scalar, core.Scalar, core.Point]],
    one_way_frames: Iterable[tuple[core.Scalar, core.Scalar, core.Point]],
    sponge_radius: float,
    n_pixels: int = panel_size,
) -> Iterator[np.ndarray]:
    """Yields side-by-side frames of two-way dipole emission damping on the left and a one-way
    control on the right over a 2D simplicial disk."""
    tw_list = list(two_way_frames)
    ow_list = list(one_way_frames)
    points = domain.vertices.batch()                                          # [V] Point-
    camera = camera_2d(domain.radius * 1.04, n_pixels)
    rim_topology = boundary_ring_topology(domain)
    sponge_pts, sponge_top = circle_points(sponge_radius, 96)
    origin_pt = stack((0.0 * mv.x.dual(),))                                   # [1] Point-

    # Calibrate shared colour scales from the one-way reference so decay on the left reads directly.
    prob_scale = max(float(scalar_array(ow_list[0][0].batch().max())), 1e-12)
    tail_ow = ow_list[2:] if len(ow_list) > 2 else ow_list
    b_peaks = [float(scalar_array(frame[1].abs().batch().max())) for frame in tail_ow]
    b_scale = max(float(np.percentile(b_peaks, 85)) * 1.05, 1e-9)

    r_arr = scalar_array(domain.vertices.antinorm()).ravel()
    # Mildly boost outer field contrast beyond the core so outgoing dipole ripples stay crisp to the sponge.
    outer_boost = 0.65 + 1.10 * np.clip((r_arr - 1.5) / max(domain.radius - 1.5, 1.0), 0.0, 1.0)

    rim_col = np.array([0.28, 0.36, 0.52], dtype=np.float32)
    sponge_col = np.array([0.45, 0.52, 0.66], dtype=np.float32)
    nuc_col = np.array([1.00, 0.86, 0.36], dtype=np.float32)
    trail_tw_col = np.array([0.30, 0.96, 1.00], dtype=np.float32)
    trail_ow_col = np.array([1.00, 0.72, 0.34], dtype=np.float32)
    cloud_level = contours.Level(0.16, np.array([0.75, 0.98, 1.00, 0.78], dtype=np.float32), 1.3)

    def draw_panel(
        prob: core.Scalar,
        b_xy: core.Scalar,
        trail: list[core.Point],
        trail_col: np.ndarray,
    ) -> np.ndarray:
        p_norm = np.clip(scalar_array(prob).ravel() / prob_scale, 0.0, 1.4)
        b_norm = np.tanh((scalar_array(b_xy).ravel() * outer_boost) / b_scale)

        # Signed EM dipole ripples: amber (+B) and sapphire-indigo (-B) over deep dark space.
        b_pos = np.clip(b_norm, 0.0, 1.0)
        b_neg = np.clip(-b_norm, 0.0, 1.0)
        photon_rgb = (
            dark_bg[None, :]
            + b_pos[:, None] ** 0.90 * np.array([[0.96, 0.48, 0.06]], dtype=np.float32)
            + b_neg[:, None] ** 0.90 * np.array([[0.08, 0.40, 0.94]], dtype=np.float32)
        )
        # Luminous cyan-to-white electron probability cloud in the core.
        p_vis = np.clip(p_norm, 0.0, 1.0) ** 0.58
        elec_rgb = (
            p_vis[:, None] * np.array([[0.04, 0.76, 1.00]], dtype=np.float32)
            + (p_vis[:, None] ** 2.2) * np.array([[0.82, 0.96, 1.00]], dtype=np.float32)
        )
        vertex_rgb = np.clip(photon_rgb * (1.0 - 0.65 * p_vis[:, None]) + elec_rgb, 0.0, 1.0).astype(np.float32)
        head_pt = stack((trail[-1],))                                         # [1] Point-

        layers = [
            contours.picture(points, domain.topology, p_norm.astype(np.float32), vertex_rgb, camera, levels=(cloud_level,)),
            simplices.strokes(sponge_pts, sponge_top, sponge_col, 0.9, camera, dashes=(4.0, 4.0), opacity=0.42),
            simplices.strokes(points, rim_topology, rim_col, 1.4, camera, opacity=0.75),
            trail_draw(trail, trail_col, 2.0, camera, opacity=0.92),
            simplices.markers(origin_pt, nuc_col, 3.0, camera, opacity=0.95),
            simplices.markers(head_pt, np.array([0.96, 0.99, 1.00], dtype=np.float32), 2.4, camera, opacity=0.98),
        ]
        return dark_composite(drawing.composited(layers))

    tw_trail: list[core.Point] = []
    ow_trail: list[core.Point] = []
    for (p_tw, b_tw, c_tw), (p_ow, b_ow, c_ow) in zip(tw_list, ow_list):
        tw_trail.append(c_tw)
        ow_trail.append(c_ow)
        yield compose_pair(
            draw_panel(p_tw, b_tw, tw_trail, trail_tw_col),
            draw_panel(p_ow, b_ow, ow_trail, trail_ow_col),
        )


def render_moller_scattering_frames(
    domain: core.SimplicialDomain,
    repel_frames: Iterable[tuple[core.Scalar, core.Scalar, core.Scalar, core.Point, core.Point]],
    attract_frames: Iterable[tuple[core.Scalar, core.Scalar, core.Scalar, core.Point, core.Point]],
    impact_half: float,
    n_pixels: int = panel_size,
) -> Iterator[np.ndarray]:
    """Yields side-by-side frames of like-charge repulsion on the left and opposite-charge
    attraction on the right over a 2D simplicial chamber."""
    rep_list = list(repel_frames)
    att_list = list(attract_frames)
    points = domain.vertices.batch()                                          # [V] Point-
    camera = camera_2d(domain.radius * 1.02, n_pixels)
    rim_topology = boundary_ring_topology(domain)

    # Straight horizontal guide rails at y = +/-impact_half show the uncoupled `q = 0` trajectory baseline.
    guide_x = domain.radius * 0.78
    top_rail = stack((
        (-guide_x) * mv.x.dual() + impact_half * mv.y.dual(),
        (+guide_x) * mv.x.dual() + impact_half * mv.y.dual(),
    ))                                                                        # [2] Point-
    bot_rail = stack((
        (-guide_x) * mv.x.dual() - impact_half * mv.y.dual(),
        (+guide_x) * mv.x.dual() - impact_half * mv.y.dual(),
    ))                                                                        # [2] Point-
    rail_top = Simplicial.chains([2])

    p_scale = max(float(scalar_array(rep_list[0][0].batch().max())), 1e-12)
    tail_rep = rep_list[2:] if len(rep_list) > 2 else rep_list
    tail_att = att_list[2:] if len(att_list) > 2 else att_list
    b_peaks = [
        max(float(scalar_array(frame[2].abs().batch().max())), 1e-9)
        for frame in tail_rep + tail_att
    ]
    b_scale = max(float(np.percentile(b_peaks, 85)) * 1.15, 1e-9)

    rim_col = np.array([0.28, 0.36, 0.52], dtype=np.float32)
    rail_col = np.array([0.48, 0.54, 0.68], dtype=np.float32)
    cyan_col = np.array([0.12, 0.92, 1.00], dtype=np.float32)
    amber_col = np.array([1.00, 0.62, 0.14], dtype=np.float32)
    rose_col = np.array([1.00, 0.34, 0.66], dtype=np.float32)
    pkt1_level = contours.Level(0.22, np.array([0.55, 0.96, 1.00, 0.65], dtype=np.float32), 1.1)

    def draw_panel(
        prob1: core.Scalar,
        prob2: core.Scalar,
        b_xy: core.Scalar,
        trail1: list[core.Point],
        trail2: list[core.Point],
        col2_tint: np.ndarray,
        col2_core: np.ndarray,
    ) -> np.ndarray:
        density_1 = scalar_array(prob1).ravel()
        density_2 = scalar_array(prob2).ravel()
        # Gently track mild free dispersion so both electron pulses stay crisp glowing clouds beside the faint EM ripple.
        scale1 = 0.55 * p_scale + 0.45 * max(float(density_1.max()), 1e-12)
        scale2 = 0.55 * p_scale + 0.45 * max(float(density_2.max()), 1e-12)
        p1 = np.clip(density_1 / scale1, 0.0, 1.2)
        p2 = np.clip(density_2 / scale2, 0.0, 1.2)
        b_val = np.tanh(scalar_array(b_xy).ravel() / b_scale)

        # Retarded EM magnetic ripples (`B_xy`) glowing in indigo-violet (+) and deep teal (-).
        bp = np.clip(b_val, 0.0, 1.0)
        bn = np.clip(-b_val, 0.0, 1.0)
        bg_photon = (
            dark_bg[None, :]
            + bp[:, None] ** 1.05 * np.array([[0.30, 0.14, 0.48]], dtype=np.float32)
            + bn[:, None] ** 1.05 * np.array([[0.06, 0.30, 0.36]], dtype=np.float32)
        )
        v1 = np.clip(p1, 0.0, 1.0) ** 0.54
        v2 = np.clip(p2, 0.0, 1.0) ** 0.54
        c1_rgb = v1[:, None] * np.array([[0.06, 0.84, 1.00]], dtype=np.float32) + (v1[:, None] ** 2.0) * np.array([[0.78, 0.98, 1.00]], dtype=np.float32)
        c2_rgb = v2[:, None] * col2_tint[None, :] + (v2[:, None] ** 2.0) * col2_core[None, :]
        fade = np.clip(1.0 - 0.72 * np.maximum(v1, v2), 0.12, 1.0)[:, None]
        vertex_rgb = np.clip(bg_photon * fade + c1_rgb + c2_rgb, 0.0, 1.0).astype(np.float32)
        head1 = stack((trail1[-1],))                                          # [1] Point-
        head2 = stack((trail2[-1],))                                          # [1] Point-

        layers = [
            contours.picture(points, domain.topology, np.maximum(p1, p2).astype(np.float32), vertex_rgb, camera, levels=(pkt1_level,)),
            simplices.strokes(top_rail, rail_top, rail_col, 1.0, camera, dashes=(4.0, 4.0), opacity=0.48),
            simplices.strokes(bot_rail, rail_top, rail_col, 1.0, camera, dashes=(4.0, 4.0), opacity=0.48),
            simplices.strokes(points, rim_topology, rim_col, 1.4, camera, opacity=0.75),
            trail_draw(trail1, cyan_col, 2.0, camera, opacity=0.95),
            trail_draw(trail2, col2_tint, 2.0, camera, opacity=0.95),
            simplices.markers(head1, np.array([0.92, 0.99, 1.00], dtype=np.float32), 2.8, camera, opacity=0.98),
            simplices.markers(head2, np.array([1.00, 0.95, 0.88], dtype=np.float32), 2.8, camera, opacity=0.98),
        ]
        return dark_composite(drawing.composited(layers))

    r_t1, r_t2 = [], []
    a_t1, a_t2 = [], []
    for (rp1, rp2, rb, rc1, rc2), (ap1, ap2, ab, ac1, ac2) in zip(rep_list, att_list):
        r_t1.append(rc1)
        r_t2.append(rc2)
        a_t1.append(ac1)
        a_t2.append(ac2)
        left_rgb = draw_panel(
            rp1, rp2, rb, r_t1, r_t2,
            amber_col, np.array([1.00, 0.92, 0.72], dtype=np.float32),
        )
        right_rgb = draw_panel(
            ap1, ap2, ab, a_t1, a_t2,
            rose_col, np.array([1.00, 0.82, 0.92], dtype=np.float32),
        )
        yield compose_pair(left_rgb, right_rgb)


# --- 3D volumetric two-electron helium ray-tracer (numga.wgsl)
helium_3d_shader_source = """
var<storage, read> tet_corners: array<u32>;
var<storage, read> tet_gradients: array<Plane>;
var<storage, read> tet_v0: array<Point>;
var<storage, read> tet_neighbours: array<u32>;
var<storage, read> tet_entries: array<u32>;
var<storage, read> bnd_verts: array<Point>;
var<storage, read> bnd_normals: array<Plane>;
var<storage, read> bnd_tets: array<u32>;
var<storage, read> v_e1: array<f32>;
var<storage, read> v_e2: array<f32>;
var<storage, read> v_em: array<f32>;
var<uniform> eye_pos: Point;
var<uniform> forward: Point;
var<uniform> right_dir: Point;
var<uniform> up_dir: Point;
var<uniform> c1_pos: Point;
var<uniform> c2_pos: Point;
var<uniform> half_height: f32;
var<uniform> ball_radius: f32;
var<uniform> em_gain: f32;

alias Sample = vec3<f32>;

fn p_dot(a: Point, b: Point) -> f32 {
    return a.dual_inverse() & b;
}

fn p_unit(a: Point) -> Point {
    return a / max(a.dual_inverse().norm(), 1e-7);
}

fn sample(pixel: vec2<f32>) -> Sample {
    let across = screen(pixel) * half_height;
    let ray_d = p_unit(forward + right_dir * across.x + up_dir * across.y);

    // Analytic intersection with the outer bounding sphere of the 3D ball.
    let b_sph = p_dot(eye_pos, ray_d);
    let c_sph = p_dot(eye_pos, eye_pos) - ball_radius * ball_radius;
    let disc = b_sph * b_sph - c_sph;
    var colour = scene_bg;

    // Equatorial reference circle in the xy plane (z = 0) at r = ball_radius * 0.52.
    let dz = ray_d.dual_inverse() & axis_z;
    let oz = eye_pos.dual_inverse() & axis_z;
    if (abs(dz) > 1e-5) {
        let t_eq = -oz / dz;
        if (t_eq > 0.0) {
            let p_eq = eye_pos + ray_d * t_eq;
            let r_eq = p_eq.dual_inverse().norm();
            let ring_r = ball_radius * 0.52;
            let dr = abs(r_eq - ring_r);
            if (dr < 0.08) {
                let ring_cov = 1.0 - smoothstep(0.015, 0.075, dr);
                colour = colour + vec3<f32>(0.16, 0.22, 0.34) * (0.45 * ring_cov);
            }
            // Subtle x-axis tick line along the dipole recoil axis inside the ring.
            let y_eq = abs(p_eq.dual_inverse() & axis_y);
            if (r_eq < ring_r && y_eq < 0.045) {
                let ax_cov = 1.0 - smoothstep(0.01, 0.045, y_eq);
                colour = colour + vec3<f32>(0.15, 0.20, 0.30) * (0.28 * ax_cov);
            }
        }
    }

    if (disc <= 0.0) {
        return colour;
    }

    // Outer boundary triangle hit to enter the tetrahedral portal graph.
    let n_bnd = arrayLength(&bnd_tets);
    var t_hit = 1e30;
    var start_tet = 0xffffffffu;
    for (var fi = 0u; fi < n_bnd; fi++) {
        let a = bnd_verts[3u * fi];
        let b = bnd_verts[3u * fi + 1u];
        let c = bnd_verts[3u * fi + 2u];
        let e1 = b - a;
        let e2 = c - a;
        let n_vec = bnd_normals[fi];
        let denom = n_vec & ray_d;
        if (abs(denom) < 1e-7) { continue; }
        let t_f = -(n_vec & (eye_pos - a)) / denom;
        if (t_f <= 0.0 || t_f >= t_hit) { continue; }
        let p_f = eye_pos + ray_d * t_f;
        let rel = p_f - a;
        let d00 = p_dot(e1, e1);
        let d01 = p_dot(e1, e2);
        let d11 = p_dot(e2, e2);
        let d20 = p_dot(rel, e1);
        let d21 = p_dot(rel, e2);
        let inv_det = 1.0 / max(d00 * d11 - d01 * d01, 1e-12);
        let u = (d11 * d20 - d01 * d21) * inv_det;
        let v = (d00 * d21 - d01 * d20) * inv_det;
        if (u >= -1e-3 && v >= -1e-3 && (u + v) <= 1.001) {
            t_hit = t_f;
            start_tet = bnd_tets[fi];
        }
    }

    if (start_tet == 0xffffffffu) {
        return colour;
    }

    // Ray-sphere test for the glowing compact Z = +2 central nucleus at origin.
    let nuc_r = 0.24;
    let c_nuc = p_dot(eye_pos, eye_pos) - nuc_r * nuc_r;
    let disc_nuc = b_sph * b_sph - c_nuc;
    var t_nuc = 1e30;
    if (disc_nuc > 0.0) {
        let tn = -b_sph - sqrt(disc_nuc);
        if (tn > 0.0) { t_nuc = tn; }
    }

    // Volumetric marching through the 3D tetrahedral ball using simplex gradients.
    var tet = start_tet;
    var entry_face = 4u;
    var t_cur = t_hit;
    var accum = vec3<f32>(0.0);
    var trans = 1.0;
    var hit_nucleus = false;

    for (var step = 0u; step < n_portal_steps; step++) {
        let base = tet * 4u;
        let c1 = tet_gradients[base + 1u];
        let c2 = tet_gradients[base + 2u];
        let c3 = tet_gradients[base + 3u];
        let v0 = tet_v0[tet];
        let pos = eye_pos + ray_d * t_cur;
        let rel = pos - v0;
        let l1 = c1 & rel;
        let l2 = c2 & rel;
        let l3 = c3 & rel;
        let l0 = 1.0 - l1 - l2 - l3;
        let dl1 = c1 & ray_d;
        let dl2 = c2 & ray_d;
        let dl3 = c3 & ray_d;
        let dl0 = -(dl1 + dl2 + dl3);
        let l = vec4<f32>(l0, l1, l2, l3);
        let dl = vec4<f32>(dl0, dl1, dl2, dl3);

        var dt_exit = 1e30;
        var exit_face = 0u;
        for (var f = 0u; f < 4u; f++) {
            if (f != entry_face && dl[f] < -1e-7) {
                let d = max(0.0, -l[f] / dl[f]);
                if (d < dt_exit) {
                    dt_exit = d;
                    exit_face = f;
                }
            }
        }
        if (dt_exit > 1e20) { break; }

        var span = dt_exit;
        if (t_nuc >= t_cur && t_nuc <= t_cur + dt_exit) {
            span = t_nuc - t_cur;
            hit_nucleus = true;
        }

        let i0 = tet_corners[base];
        let i1 = tet_corners[base + 1u];
        let i2 = tet_corners[base + 2u];
        let i3 = tet_corners[base + 3u];
        let e1v = vec4<f32>(v_e1[i0], v_e1[i1], v_e1[i2], v_e1[i3]);
        let e2v = vec4<f32>(v_e2[i0], v_e2[i1], v_e2[i2], v_e2[i3]);
        let emv = vec4<f32>(v_em[i0], v_em[i1], v_em[i2], v_em[i3]);

        if (span > 1e-5) {
            let ds = span / f32(n_vol_samples);
            for (var s_i = 0u; s_i < n_vol_samples; s_i++) {
                let u = (f32(s_i) + 0.5) * ds;
                let w = clamp(l + dl * u, vec4<f32>(0.0), vec4<f32>(1.0));
                let val1 = max(e1v.x * w.x + e1v.y * w.y + e1v.z * w.z + e1v.w * w.w, 0.0);
                let val2 = max(e2v.x * w.x + e2v.y * w.y + e2v.z * w.z + e2v.w * w.w, 0.0);
                let vem = max(emv.x * w.x + emv.y * w.y + emv.z * w.z + emv.w * w.w, 0.0);

                // Translucent cyan cloud for Electron 1 and amber-gold cloud for Electron 2 keeping the core unsaturated.
                let s1 = pow(clamp(val1, 0.0, 1.2), 1.12);
                let s2 = pow(clamp(val2, 0.0, 1.2), 1.12);
                let sm = pow(clamp(vem * em_gain, 0.0, 1.1), 1.20);
                let density = 0.22 * s1 + 0.22 * s2 + 0.12 * sm;
                if (density > 1e-4) {
                    let emit = s1 * vec3<f32>(0.04, 0.78, 1.00) * 0.22
                             + s2 * vec3<f32>(1.00, 0.48, 0.05) * 0.22
                             + sm * vec3<f32>(0.64, 0.28, 1.00) * 0.20;
                    let alpha = 1.0 - exp(-density * ds);
                    accum = accum + trans * emit * ds;
                    trans = trans * (1.0 - 0.56 * alpha);
                }
            }
        }

        if (hit_nucleus) {
            let p_n = eye_pos + ray_d * t_nuc;
            let n_n = p_unit(p_n);
            let ndv = clamp(-p_dot(n_n, ray_d), 0.0, 1.0);
            let fres = pow(1.0 - ndv, 2.0);
            let nuc_lit = mix(vec3<f32>(1.00, 0.86, 0.42), vec3<f32>(1.00, 0.98, 0.92), 0.35 + 0.5 * ndv)
                        + vec3<f32>(1.00, 0.94, 0.72) * (0.45 * fres);
            accum = accum + trans * nuc_lit;
            trans = 0.0;
            break;
        }

        t_cur = t_cur + dt_exit;
        if (trans < 0.01) { break; }
        let next_tet = tet_neighbours[base + exit_face];
        if (next_tet == 0xffffffffu) { break; }
        entry_face = tet_entries[base + exit_face];
        tet = next_tet;
    }

    // Crisp 3D centroid markers for Electron 1 (cyan) and Electron 2 (gold) showing anti-phase recoil.
    for (var mi = 0u; mi < 2u; mi++) {
        let cp = select(c2_pos, c1_pos, mi == 0u);
        let rel_c = eye_pos - cp;
        let bc = p_dot(rel_c, ray_d);
        let cc = p_dot(rel_c, rel_c) - 0.21 * 0.21;
        let dc = bc * bc - cc;
        if (dc > 0.0 && (-bc - sqrt(dc)) > 0.0) {
            let dot_col = select(vec3<f32>(1.00, 0.68, 0.08), vec3<f32>(0.15, 0.96, 1.00), mi == 0u);
            accum = mix(accum, dot_col, 0.96);
        }
    }

    let final_col = accum + trans * colour;
    let mapped = (final_col * (2.51 * final_col + 0.03)) / (final_col * (2.43 * final_col + 0.59) + 0.14);
    return pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 1.05));
}
"""


@cache
def helium_3d_shader(samples_per_side: int = 2) -> Shader:
    """The compiled flat-space 3D tetrahedral volumetric helium shader runs in `core.ga`."""
    return Shader(
        sampled(samples_per_side) + helium_3d_shader_source,
        core.ga,
        {"Point": core.Point, "Plane": core.Plane},
        {
            "axis_y": mv.y.dual(),
            "axis_z": mv.z.dual(),
            "scene_bg": dark_bg,
            "n_portal_steps": np.uint32(48),
            "n_vol_samples": np.uint32(5),
        },
    )


def prepare_ball_gpu_geometry(domain: core.SimplicialDomain) -> BallGpuGeometry:
    """The prepared ball geometry packs tetrahedral simplex gradients, neighbour portals, and
    outer-shell boundary triangles for volumetric ray-tracing in `core.ga`."""
    topology = domain.topology
    tets = topology.elements[3]
    T = len(tets)
    tet_corners = tets.astype(np.uint32).reshape(-1)
    gradients_b = domain.gradients.batch()                                    # [4, T] Plane+
    flat_gradients = stack(tuple(gradients_b), axis=-1).reshape(-1)           # [...] Plane+
    verts_b = domain.vertices.batch()                                         # [V] Point-
    tet_v0 = verts_b[tets[:, 0]]                                              # [T] Point-

    tet_neighbours, tet_entries = topology.neighbours
    on_border = tet_neighbours == np.arange(T)[:, None]
    neighbours = np.where(on_border, 0xFFFFFFFF, tet_neighbours).astype(np.uint32)
    entries = np.where(on_border, 4, tet_entries).astype(np.uint32)

    bnd_tets, bnd_faces = np.nonzero(on_border)
    face_corners = topology.corners[3, 2][:, bnd_faces].T
    bnd_verts = verts_b[tets[bnd_tets[:, None], face_corners].reshape(-1)]    # [...] Point-
    bnd_normals = -gradients_b[bnd_faces, bnd_tets]                           # [...] Plane+
    return BallGpuGeometry(
        tet_corners=tet_corners,
        tet_gradients=flat_gradients,
        tet_v0=tet_v0,
        tet_neighbours=neighbours.reshape(-1),
        tet_entries=entries.reshape(-1),
        bnd_verts=bnd_verts,
        bnd_normals=bnd_normals,
        bnd_tets=bnd_tets.astype(np.uint32),
        ball_radius=float(domain.radius),
    )


def locked_3d_camera(distance: float, azimuth: float, elevation: float) -> tuple[core.Point, core.Point, core.Point, core.Point]:
    """The locked 3D camera holds the eye position and orthonormal view directions facing the
    origin as intrinsic points."""
    turn = (mv.xy * (-0.5 * azimuth)).exp() * (mv.xz * (0.5 * elevation)).exp()  # [] Rotor+
    eye_pos = distance * (turn >> mv.x.dual())                                # [] Point-
    forward = -(turn >> mv.x.dual())                                          # [] Point-
    right_dir = turn >> mv.y.dual()                                           # [] Point-
    up_dir = turn >> mv.z.dual()                                              # [] Point-
    return eye_pos, forward, right_dir, up_dir


def render_helium_frames(
    domain: core.SimplicialDomain,
    coupled_frames: Iterable[tuple[core.Scalar, core.Scalar, core.Scalar, core.Point, core.Point]],
    uncoupled_frames: Iterable[tuple[core.Scalar, core.Scalar, core.Scalar, core.Point, core.Point]],
    out_shape: tuple[int, int] = (panel_size, panel_size),
    samples_per_side: int = 2,
) -> Iterator[np.ndarray]:
    """Yields side-by-side 3D volumetric helium frames from a locked oblique camera comparing the
    screened, two-way coupled atom on the left against an unscreened, uncoupled control on the right."""
    cp_list = list(coupled_frames)
    uc_list = list(uncoupled_frames)
    geom = prepare_ball_gpu_geometry(domain)
    shader = helium_3d_shader(samples_per_side)

    # Dead-still camera angled to display both the +x/-x dipole recoil axis and 3D depth cleanly.
    eye_pos, forward, right_dir, up_dir = locked_3d_camera(domain.radius * 1.85, azimuth=1.18, elevation=0.46)
    half_h = float(np.tan(np.deg2rad(22.0)))

    # Shared volumetric normalization from the coupled atom so expanded and compact orbitals compare directly.
    e_scale = max(float(scalar_array(cp_list[0][1].batch().max())) * 0.62, 1e-12)
    tail_cp = cp_list[2:] if len(cp_list) > 2 else cp_list
    em_peaks = [float(scalar_array(frame[2].batch().max())) for frame in tail_cp]
    em_scale = max(float(np.percentile(em_peaks, 85)) * 0.85, 1e-9)

    def trace_one(
        p1: core.Scalar,
        p2: core.Scalar,
        u_em: core.Scalar,
        c1: core.Point,
        c2: core.Point,
        em_gain: float,
    ) -> np.ndarray:
        v1 = np.ascontiguousarray(np.clip(scalar_array(p1).ravel() / e_scale, 0.0, 2.5), dtype=np.float32)
        v2 = np.ascontiguousarray(np.clip(scalar_array(p2).ravel() / e_scale, 0.0, 2.5), dtype=np.float32)
        vm = np.ascontiguousarray(np.clip(scalar_array(u_em).ravel() / em_scale, 0.0, 2.0), dtype=np.float32)
        pixels = shader(
            out_shape,
            tet_corners=geom.tet_corners,
            tet_gradients=geom.tet_gradients,
            tet_v0=geom.tet_v0,
            tet_neighbours=geom.tet_neighbours,
            tet_entries=geom.tet_entries,
            bnd_verts=geom.bnd_verts,
            bnd_normals=geom.bnd_normals,
            bnd_tets=geom.bnd_tets,
            v_e1=v1,
            v_e2=v2,
            v_em=vm,
            eye_pos=eye_pos,
            forward=forward,
            right_dir=right_dir,
            up_dir=up_dir,
            c1_pos=c1,
            c2_pos=c2,
            half_height=np.float32(half_h),
            ball_radius=np.float32(geom.ball_radius),
            em_gain=np.float32(em_gain),
        )["image"]
        return np.round(np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8)

    for (cp1, cp2, cem, cc1, cc2), (up1, up2, uem, uc1, uc2) in zip(cp_list, uc_list):
        yield compose_pair(
            trace_one(cp1, cp2, cem, cc1, cc2, em_gain=1.0),
            trace_one(up1, up2, uem, uc1, uc2, em_gain=0.0),
        )


@charts.style()
def diagnostics_figure(
    *,
    rad_times_open: np.ndarray,
    p2p_two_way: core.Scalar,
    p1s_two_way: core.Scalar,
    p2p_one_way: core.Scalar,
    rad_times_closed: np.ndarray,
    e_elec_closed: core.Scalar,
    e_em_closed: core.Scalar,
    scat_times: np.ndarray,
    free_centroids: core.Point,
    repel_centroids: core.Point,
    attract_centroids: core.Point,
    theta_repel: core.Scalar,
    theta_attract: core.Scalar,
    gauss_repel: core.Scalar,
    gauss_attract: core.Scalar,
    shell_radii: np.ndarray,
    shell_prob_unscreened: core.Scalar,
    shell_prob_screened: core.Scalar,
    rms_unscreened: core.Scalar,
    rms_screened: core.Scalar,
    effective_charge: core.Scalar,
    he_times: np.ndarray,
    x1_coupled: core.Scalar,
    x2_coupled: core.Scalar,
    x2_uncoupled: core.Scalar,
    e2_coupled: core.Scalar,
    e12_coupled: core.Scalar,
    e_total_coupled: core.Scalar,
) -> Figure:
    """Draws a four-panel diagnostic chart showing dipole emission damping and closed-box energy
    conservation, scattering trajectories with discrete Gauss residuals, three-dimensional helium
    radial screening, and correlated helium recoil with total energy conservation."""
    fig, axes = charts.subplots(800, 560, nrows=2, ncols=2, layout="constrained")
    ax_a_cell, ax_b_cell = axes[0]
    ax_c, ax_d_cell = axes[1]

    # Panel (a): dipole emission decay P_2p(t) and closed-box energy exchange.
    gs_a = ax_a_cell.get_subplotspec().subgridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.18)
    ax_a_cell.remove()
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    ax_a1.plot(rad_times_open, scalar_array(p2p_two_way), color=blue, label=r"$P_{2p}$ (2-way)")
    ax_a1.plot(rad_times_open, scalar_array(p1s_two_way), color=teal, label=r"$P_{1s}$ (2-way)")
    ax_a1.plot(rad_times_open, scalar_array(p2p_one_way), color=muted, linestyle="--", label=r"$P_{2p}$ (1-way)")
    ax_a1.set_ylim(0.0, 1.12)
    ax_a1.set_yticks([0.0, 0.5, 1.0])
    ax_a1.set_ylabel("Occupancy")
    ax_a1.set_title("(a) Dipole damping & closed-box trade")
    ax_a1.legend(frameon=False, loc="upper left", ncol=3, handlelength=0.85, handletextpad=0.35, columnspacing=0.55, borderaxespad=0.15)

    de_el = scalar_array(e_elec_closed)
    de_el = de_el - de_el[0]
    e_em = scalar_array(e_em_closed)
    de_tot = de_el + e_em
    ax_a2.plot(rad_times_closed, -de_el * 1e2, color=blue, label=r"$-\Delta E_e$")
    ax_a2.plot(rad_times_closed, e_em * 1e2, color=orange, linestyle="--", label=r"$E_{\mathrm{EM}}$")
    ax_a2.plot(rad_times_closed, de_tot * 1e2, color=purple, label=r"$\Delta E_{\mathrm{tot}}$")
    ax_a2.axhline(0.0, color=muted, linewidth=0.7)
    ax_a2.set_ylim(-0.8, max(float(e_em.max()) * 1e2 * 1.45, 2.0))
    ax_a2.set_xlabel("Time $t$")
    ax_a2.set_ylabel(r"$\Delta E \times 10^2$")
    ax_a2.legend(frameon=False, loc="upper left", ncol=3, handlelength=0.9, columnspacing=0.6, borderaxespad=0.15)

    # Panel (b): retarded scattering trajectories and discrete Gauss residuals.
    gs_b = ax_b_cell.get_subplotspec().subgridspec(2, 1, height_ratios=[1.35, 0.9], hspace=0.28)
    ax_b_cell.remove()
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])

    rep_xy = xy_coordinates(repel_centroids)
    att_xy = xy_coordinates(attract_centroids)
    free_xy = xy_coordinates(free_centroids)
    th_rep = float(scalar_array(theta_repel))
    th_att = float(scalar_array(theta_attract))
    ax_b1.plot(free_xy[:, 0], free_xy[:, 1], color=muted, linestyle="--", label=r"$q=0$")
    ax_b1.plot(rep_xy[:, 0], rep_xy[:, 1], color=orange, label=rf"$e^-e^-$ ({th_rep:+.0f}°)")
    ax_b1.plot(att_xy[:, 0], att_xy[:, 1], color=blue, label=rf"$e^-e^+$ ({th_att:+.0f}°)")
    ax_b1.set_ylim(-0.05, max(float(rep_xy[:, 1].max()) + 0.35, 2.3))
    ax_b1.set_xlabel("$x_1$")
    ax_b1.set_ylabel("$y_1$")
    ax_b1.set_title("(b) Retarded scattering & Gauss's law")
    ax_b1.legend(frameon=False, loc="lower left", ncol=2, handlelength=0.9, handletextpad=0.35, columnspacing=0.6, borderaxespad=0.15)

    g_rep = np.maximum(scalar_array(gauss_repel), 1e-17)
    g_att = np.maximum(scalar_array(gauss_attract), 1e-17)
    ax_b2.semilogy(scat_times, g_rep, color=orange, label=r"Gauss $e^-e^-$")
    ax_b2.semilogy(scat_times, g_att, color=blue, linestyle=":", label=r"Gauss $e^-e^+$")
    ax_b2.set_ylim(1e-16, 2e-11)
    ax_b2.set_yticks([1e-15, 1e-13])
    ax_b2.set_xlabel("Time $t$")
    ax_b2.set_ylabel("Residual")
    ax_b2.legend(frameon=False, loc="upper left", ncol=2, handlelength=0.9, columnspacing=0.6, borderaxespad=0.1)

    # Panel (c): 3D ^4He Hartree–Maxwell radial screening profile.
    p_unscr = scalar_array(shell_prob_unscreened)
    p_scr = scalar_array(shell_prob_screened)
    r_u = float(scalar_array(rms_unscreened))
    r_s = float(scalar_array(rms_screened))
    z_eff = float(scalar_array(effective_charge))
    ax_c.plot(shell_radii, p_unscr, marker="o", color=orange, linestyle="--", label=rf"$\mathrm{{He}}^+$ ($r_{{\mathrm{{rms}}}}={r_u:.2f}$)")
    ax_c.plot(shell_radii, p_scr, marker="s", color=blue, label=rf"$^4\mathrm{{He}}$ ($r_{{\mathrm{{rms}}}}={r_s:.2f}$)")
    ax_c.fill_between(shell_radii, 0.0, p_scr, color=blue, alpha=0.14)
    ax_c.axvline(r_u, color=orange, linestyle=":", linewidth=1.0)
    ax_c.axvline(r_s, color=blue, linestyle=":", linewidth=1.0)
    ax_c.text(
        0.96, 0.56, rf"$Z_{{\mathrm{{eff}}}} = {z_eff:.2f}$" + "\n(HF 1.59, Slater 1.69)",
        transform=ax_c.transAxes, ha="right", va="center", color=blue,
    )
    ax_c.set_xlim(0.0, float(shell_radii.max()) * 0.92)
    ax_c.set_ylim(0.0, max(float(p_unscr.max()), float(p_scr.max())) * 1.18)
    ax_c.set_xlabel("Shell radius $r$")
    ax_c.set_ylabel("Shell probability $P(r)$")
    ax_c.set_title(r"(c) 3D $^4$He Hartree–Maxwell screening")
    ax_c.legend(frameon=False, loc="upper right", handlelength=1.1)

    # Panel (d): live 3D ^4He anti-phase recoil and energy exchange.
    gs_d = ax_d_cell.get_subplotspec().subgridspec(2, 1, height_ratios=[1.1, 1.1], hspace=0.22)
    ax_d_cell.remove()
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1], sharex=ax_d1)

    x1 = scalar_array(x1_coupled)
    x2 = scalar_array(x2_coupled)
    x2_uc = scalar_array(x2_uncoupled)
    ax_d1.plot(he_times, x1, color=cyan, label=r"$x_1$ (kicked)")
    ax_d1.plot(he_times, x2, color=orange, label=r"$x_2$ (2-way)")
    ax_d1.plot(he_times, x2_uc, color=muted, linestyle="--", label=r"$x_2$ ($q_{ee}=0$)")
    ax_d1.axhline(0.0, color=muted, linewidth=0.7)
    ax_d1.set_ylim(min(float(x2.min()) - 0.12, -0.35), max(float(x1.max()) + 0.55, 1.55))
    ax_d1.set_ylabel("Centroid $x$")
    ax_d1.set_title(r"(d) Correlated $^4$He recoil & energy trade")
    ax_d1.legend(frameon=False, loc="upper left", ncol=3, handlelength=0.85, handletextpad=0.3, columnspacing=0.45, borderaxespad=0.15)
    ax_d1.tick_params(labelbottom=False)

    e2_arr = scalar_array(e2_coupled)
    de2 = (e2_arr - float(e2_arr[0])) * 1e3
    de12 = scalar_array(e12_coupled) * 1e3
    etot_arr = scalar_array(e_total_coupled)
    de_tot_he = (etot_arr - float(etot_arr[0])) * 1e3
    ax_d2.plot(he_times, de2, color=orange, label=r"$\Delta E_2$")
    ax_d2.plot(he_times, de12, color=teal, linestyle="--", label=r"$E_{12}$")
    ax_d2.plot(he_times, de_tot_he, color=purple, label=r"$\Delta E_{\mathrm{tot}}$")
    ax_d2.axhline(0.0, color=muted, linewidth=0.7)
    ax_d2.set_xlabel("Time $t$")
    ax_d2.set_ylabel(r"$\Delta E \times 10^3$")
    ax_d2.legend(frameon=False, loc="lower left", ncol=3, handlelength=0.9, columnspacing=0.6)

    for ax in (ax_a1, ax_a2, ax_b1, ax_b2, ax_c, ax_d1, ax_d2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    return fig
