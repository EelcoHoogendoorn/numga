"""Visualization and curved-space null-geodesic rendering for dimension-agnostic symplectic gravity.

2D and 3D vacuum wave slices render through the GPU contour pipeline (`numga.render.contours`), and
2.5D gravitating baby-Skyrmion binaries render purely top-down as side-by-side zoomed core and
exterior gravitational-wave panels. All array extraction (`.to_array()`) lives strictly in this module.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba

from examples.util import charts
from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure
from numga import Algebra, NumpyContext, concatenate, stack
from numga.topology import Simplicial

ga3 = Algebra("x+y+z+")
mv3 = NumpyContext(ga3).multivector
planes3 = stack((mv3.x, mv3.y, mv3.z))                                          # [3] Plane+
facing3 = stack((mv3.x, -mv3.y, mv3.z)).dual()                                  # [3] Point-

dark_bg = np.array([0.010, 0.014, 0.026], dtype=np.float32)
web_ink = np.full(3, 0.54, dtype=np.float32)
star_inks = np.array([
    [1.00, 0.72, 0.18],                                                         # primary star (warm solar gold)
    [0.72, 0.88, 1.00],                                                         # companion star (pale ice-silver)
], dtype=np.float32)

strain_cmap = LinearSegmentedColormap.from_list(
    "gravity_strain",
    ["#0c4a6e", "#0284c7", "#7dd3fc", "#f8fafc", "#fdba74", "#ea580c", "#7c2d12"],
)
volume_cmap = LinearSegmentedColormap.from_list(
    "gravity_volume",
    ["#12081f", "#1d4e89", "#6baed6", "#f4f3ef", "#fdae6b", "#d94801", "#7f2704"],
)

contour_colour = np.array(to_rgba("#1e293b")) * np.array([1.0, 1.0, 1.0, 0.28])
zero_colour = np.array(to_rgba("#334155")) * np.array([1.0, 1.0, 1.0, 0.60])
border_rgb = np.array(to_rgba("#cbd5e1")[:3])


class CurvedView(NamedTuple):
    """Locked perspective camera for curved-space null-geodesic ray tracing."""

    eye: np.ndarray                                                             # [3] camera origin
    toward: np.ndarray                                                          # [3] forward unit vector
    across: np.ndarray                                                          # [3] right unit vector
    up: np.ndarray                                                              # [3] up unit vector
    half_angle: float                                                           # vertical half-FOV (rad)
    reach: float                                                                # maximum geodesic length
    shape: tuple[int, int]                                                      # (height, width) pixels


def locked_view(
    target: tuple[float, float, float],
    distance: float,
    azimuth: float,
    elevation: float,
    half_angle: float,
    reach: float,
    shape: tuple[int, int],
) -> CurvedView:
    """Locked camera constructed by GA rotors in `Algebra('x+y+z+')`, read out once for tracing."""
    turn = (mv3.xy * (-azimuth / 2.0)).exp() * (mv3.zx * (elevation / 2.0)).exp()
    toward_pt, across_pt, up_pt = turn >> facing3
    toward = np.asarray((planes3 & toward_pt).to_array(), dtype=np.float32)
    across = np.asarray((planes3 & across_pt).to_array(), dtype=np.float32)
    up = np.asarray((planes3 & up_pt).to_array(), dtype=np.float32)
    at = np.asarray(target, dtype=np.float32)
    return CurvedView(at - toward * np.float32(distance), toward, across, up, half_angle, reach, shape)


def _arr(ext) -> np.ndarray:
    arr = np.asarray(ext.to_array(), dtype=np.float64)
    return arr[..., 0] if (arr.ndim > 0 and arr.shape[-1] == 1) else arr


def extract_metric_components(core_mod, optical_metric, shape: tuple[int, ...]) -> np.ndarray:
    """Reads symmetric 3x3 spatial optical metric `[nx, ny, nz, 3, 3] float32` by pairing basis blades."""
    bp = core_mod.basis_planes                                                  # [3] Vector+
    # Apply `optical_metric: [V] Antivector- <- Vector+` to each basis plane and pair with `basis_planes`.
    cols = optical_metric[:, None](bp)                                          # [V, 3] Antivector-
    mat = bp[None, :, None] & cols[:, None, :]                                  # [V, 3, 3] Scalar+
    return _arr(mat).reshape(shape + (3, 3)).astype(np.float32)


def extract_tidal_strain(core_mod, state, shape: tuple[int, ...]) -> np.ndarray:
    """Reads trace-free diagonal tidal strain `log(s_xx / s_yy)` (`shape` float64) from vertex `coframe_steps`."""
    bp = core_mod.basis_planes
    s_xx = _arr(bp[0] & state.coframe_steps[0]).reshape(shape)
    s_yy = _arr(bp[1] & state.coframe_steps[1]).reshape(shape)
    return np.log(np.clip(s_xx, 1e-4, 1e4) / np.clip(s_yy, 1e-4, 1e4))


# --- 2D slice contour rendering (2+1D & 3+1D vacuum waves) ----------------------------
def _unwrapped_grid(nx: int, ny: int) -> tuple[Simplicial, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    stride = nx + 1
    n_v = (nx + 1) * (ny + 1)
    ix = np.arange(n_v) % stride
    iy = np.arange(n_v) // stride
    coords = np.stack((ix / nx, iy / ny), axis=-1)
    faces = []
    for jy in range(ny):
        for jx in range(nx):
            v00 = jx + stride * jy
            v10 = (jx + 1) + stride * jy
            v01 = jx + stride * (jy + 1)
            v11 = (jx + 1) + stride * (jy + 1)
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    return Simplicial(n_v, np.asarray(faces, dtype=int)), coords, (ix % nx, iy % ny)


def _render_contour_panel(
    values_2d: np.ndarray,
    cmap,
    vmin: float,
    vmax: float,
    pixels: int,
    step: float,
) -> np.ndarray:
    from numga.render import Camera, contours, drawing, simplices

    nx, ny = values_2d.shape
    topo, coords, (ix, iy) = _unwrapped_grid(nx, ny)
    places = mv3.vector(np.column_stack((coords, np.ones(len(coords))))).dual()
    camera = Camera(mv3.x, mv3.y, 0 * mv3.x, mv3.z, 0.0, np.array([0.5, 0.5]), np.array([0.5, 0.5]), pixels)
    border_pts = mv3.vector(np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)).dual()
    border_topo = Simplicial(4, np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=int))

    vals = values_2d[ix, iy]
    norm = np.clip((vals - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    rgb = cmap(norm)[:, :3]
    is_flat = float(np.ptp(vals)) < 1e-6
    lines = () if is_flat else (contours.Lines(step, 0.0, contour_colour, 0.8),)
    marks = () if is_flat else (contours.Level(0.0, zero_colour, 1.2),)
    layers = [
        contours.picture(places, topo, vals, rgb, camera, lines=lines, levels=marks),
        simplices.strokes(border_pts, border_topo, border_rgb, 1.2, camera, opacity=0.8),
    ]
    pic = drawing.composited(layers)
    shown = pic[..., :3] + (1.0 - pic[..., 3:])
    return np.round(np.clip(shown, 0.0, 1.0) * 255).astype(np.uint8)


def wave_slice_frames_2d(
    shape: tuple[int, int],
    coframe_steps_seq,
    volumes_seq,
    pixels: int = 220,
) -> list[np.ndarray]:
    """Side-by-side 2+1D panels from vertex `Antivector-[V]` coframe steps and `Scalar+[V]` volumes."""
    mv2 = coframe_steps_seq[0].context.multivector
    strains = []
    for steps in coframe_steps_seq:
        s_xx = _arr(mv2.x & steps[0]).reshape(shape)
        s_yy = _arr(mv2.y & steps[1]).reshape(shape)
        strains.append(np.log(np.clip(s_xx, 1e-4, 1e4) / np.clip(s_yy, 1e-4, 1e4)))
    vols = [np.log2(np.clip(_arr(v).reshape(shape), 1e-3, 1e3)) for v in volumes_seq]
    s_lim = max(0.05, float(np.percentile(np.abs(np.asarray(strains)), 99.5)) * 1.15)
    v_lim = max(0.03, float(np.percentile(np.abs(np.asarray(vols)), 99.5)) * 1.15)
    gap = np.full((pixels, 8, 3), 255, dtype=np.uint8)
    frames = []
    for st_arr, v_arr in zip(strains, vols):
        left = _render_contour_panel(st_arr, strain_cmap, -s_lim, s_lim, pixels, s_lim / 4.0)
        right = _render_contour_panel(v_arr, volume_cmap, -v_lim, v_lim, pixels, v_lim / 4.0)
        frames.append(np.concatenate((left, gap, right), axis=1))
    return frames


def wave_states_2d(
    shape: tuple[int, int],
    volume_of: Callable,
    states: Iterable,
    pixels: int = 220,
) -> Iterator[np.ndarray]:
    """Yields side-by-side 2+1D tidal-shear and volume frames from a stream of canonical states."""
    steps_seq = []
    volumes_seq = []
    for state in states:
        steps_seq.append(state[0])
        volumes_seq.append(volume_of(state))
    yield from wave_slice_frames_2d(shape, steps_seq, volumes_seq, pixels=pixels)


def wave_frames_2d(core_mod, shape: tuple[int, int], states, diags, pixels: int = 220) -> list[np.ndarray]:
    """Side-by-side 2+1D panels: tidal shear (left) and local volume curvature `log2(det)` (right)."""
    del core_mod
    return wave_slice_frames_2d(shape, [st.coframe_steps for st in states], [dg.volume for dg in diags], pixels=pixels)


def wave_frames_3d(core_mod, shape: tuple[int, int, int], states, diags, pixels: int = 180) -> list[np.ndarray]:
    """2x3 orthogonal slice panels (`xy | xz | yz`): tidal shear (top) and local volume contrast `log2(det / mean)` (bottom)."""
    strains = [extract_tidal_strain(core_mod, st, shape) for st in states]
    vols = []
    for dg in diags:
        v = np.clip(_arr(dg.volume).reshape(shape), 1e-3, 1e3)
        vols.append(np.log2(v / max(float(np.mean(v)), 1e-3)))
    mid = tuple(n // 2 for n in shape)
    s_lim = max(0.05, float(np.percentile(np.abs(np.asarray(strains)), 99.5)) * 1.15)
    v_lim = max(0.03, float(np.percentile(np.abs(np.asarray(vols)), 99.5)) * 1.15)
    vgap = np.full((pixels, 6, 3), 255, dtype=np.uint8)
    hgap = np.full((6, 3 * pixels + 12, 3), 255, dtype=np.uint8)
    frames = []
    for st_arr, v_arr in zip(strains, vols):
        top = np.concatenate((
            _render_contour_panel(st_arr[:, :, mid[2]], strain_cmap, -s_lim, s_lim, pixels, s_lim / 4.0),
            vgap,
            _render_contour_panel(st_arr[:, mid[1], :], strain_cmap, -s_lim, s_lim, pixels, s_lim / 4.0),
            vgap,
            _render_contour_panel(st_arr[mid[0], :, :], strain_cmap, -s_lim, s_lim, pixels, s_lim / 4.0),
        ), axis=1)
        bot = np.concatenate((
            _render_contour_panel(v_arr[:, :, mid[2]], volume_cmap, -v_lim, v_lim, pixels, v_lim / 4.0),
            vgap,
            _render_contour_panel(v_arr[:, mid[1], :], volume_cmap, -v_lim, v_lim, pixels, v_lim / 4.0),
            vgap,
            _render_contour_panel(v_arr[mid[0], :, :], volume_cmap, -v_lim, v_lim, pixels, v_lim / 4.0),
        ), axis=1)
        frames.append(np.concatenate((top, hgap, bot), axis=0))
    return frames


# --- C^2 periodic cubic-B-spline upsampling & curved-space geodesic ray tracer --------
@jax.jit
def _upsample_periodic_2x(field: jnp.ndarray) -> jnp.ndarray:
    """Exact 2x periodic Catmull–Rom cubic upsampling along the first three spatial axes (`[n, n, n, ...]`).

    Eliminates piecewise-linear trilinear normal faceting on curved star surfaces and gravitational lensing
    gradients while preserving periodic continuity across every face.
    """
    def refine_axis(arr: jnp.ndarray, axis: int) -> jnp.ndarray:
        a_m1 = jnp.roll(arr, +1, axis=axis)
        a_0 = arr
        a_p1 = jnp.roll(arr, -1, axis=axis)
        a_p2 = jnp.roll(arr, -2, axis=axis)
        mid = 0.5625 * (a_0 + a_p1) - 0.0625 * (a_m1 + a_p2)
        stacked = jnp.stack((a_0, mid), axis=axis + 1)
        new_shape = list(arr.shape)
        new_shape[axis] *= 2
        return stacked.reshape(new_shape)

    out = refine_axis(field, 0)
    out = refine_axis(out, 1)
    return refine_axis(out, 2)


@cache
def _compiled_curved_tracer(n_steps: int):
    """Vectorized JAX/XLA curved-space null-geodesic ray tracer (`2x2` supersampled, smooth cubic fields)."""
    @jax.jit
    def trace_batch(
        eye_v, toward_v, across_v, up_v,
        readings_hi, opt_mat_hi, periods_v, line_sp_v,
        aim_xy, reach, grain, slope_h,
        r_blend_0, r_blend_1, m_tot,
        inks_m, opacity, shading, rim, gloss,
        skin_level, skin_band, glow_strength,
        bg_v, web_ink_v, web_w, web_str,
    ):
        shares_norm = jnp.sqrt(1.0 + jnp.sum(aim_xy ** 2, axis=-1, keepdims=True))
        dir0 = (toward_v[None] + aim_xy[:, 0:1] * across_v[None] + aim_xy[:, 1:2] * up_v[None]) / shares_norm
        lamp_raw = up_v * 0.62 - across_v * 0.50 - toward_v * 0.60
        lamp_v = lamp_raw / jnp.linalg.norm(lamp_raw)
        sites = jnp.array(readings_hi.shape[:3], dtype=jnp.float32)
        n_int = jnp.array(readings_hi.shape[:3], dtype=jnp.int32)
        center_v = 0.5 * periods_v
        ex = jnp.array([0.5 * slope_h, 0.0, 0.0], dtype=jnp.float32)
        ey = jnp.array([0.0, 0.5 * slope_h, 0.0], dtype=jnp.float32)
        ez = jnp.array([0.0, 0.0, 0.5 * slope_h], dtype=jnp.float32)

        def trilin(grid, pos):
            steps = pos / periods_v[None] * sites[None]
            low = jnp.floor(steps)
            idx = low.astype(jnp.int32)
            s = (steps - low)[..., None] if grid.ndim == 4 else (steps - low)[..., None, None]
            s_x, s_y, s_z = s[:, 0], s[:, 1], s[:, 2]

            def at(dx, dy, dz):
                return grid[(idx[:, 0] + dx) % n_int[0], (idx[:, 1] + dy) % n_int[1], (idx[:, 2] + dz) % n_int[2]]

            c00 = at(0, 0, 0) * (1.0 - s_x) + at(1, 0, 0) * s_x
            c10 = at(0, 1, 0) * (1.0 - s_x) + at(1, 1, 0) * s_x
            c01 = at(0, 0, 1) * (1.0 - s_x) + at(1, 0, 1) * s_x
            c11 = at(0, 1, 1) * (1.0 - s_x) + at(1, 1, 1) * s_x
            return (c00 * (1.0 - s_y) + c10 * s_y) * (1.0 - s_z) + (c01 * (1.0 - s_y) + c11 * s_y) * s_z

        def trilin_scalar(grid3, pos):
            steps = pos / periods_v[None] * sites[None]
            low = jnp.floor(steps)
            idx = low.astype(jnp.int32)
            s = steps - low
            s_x, s_y, s_z = s[:, 0], s[:, 1], s[:, 2]

            def at(dx, dy, dz):
                return grid3[(idx[:, 0] + dx) % n_int[0], (idx[:, 1] + dy) % n_int[1], (idx[:, 2] + dz) % n_int[2]]

            c00 = at(0, 0, 0) * (1.0 - s_x) + at(1, 0, 0) * s_x
            c10 = at(0, 1, 0) * (1.0 - s_x) + at(1, 1, 0) * s_x
            c01 = at(0, 0, 1) * (1.0 - s_x) + at(1, 0, 1) * s_x
            c11 = at(0, 1, 1) * (1.0 - s_x) + at(1, 1, 1) * s_x
            return (c00 * (1.0 - s_y) + c10 * s_y) * (1.0 - s_z) + (c01 * (1.0 - s_y) + c11 * s_y) * s_z

        relief_hi = readings_hi[..., 0] + readings_hi[..., 1]

        def smoothstep(e0, e1, x):
            t = jnp.clip((x - e0) / jnp.maximum(e1 - e0, 1e-6), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        def sphere_blend(pos):
            r = jnp.sqrt(jnp.sum((pos - center_v[None]) ** 2, axis=-1) + 1e-8)
            w_in = 1.0 - smoothstep(r_blend_0, r_blend_1, r)
            return r, w_in

        def opt_vel(pos, cov):
            r, w_in = sphere_blend(pos)
            m = trilin(opt_mat_hi, pos)
            v_curved = jnp.einsum("nij,nj->ni", m, cov)
            m_ext = jnp.exp(-4.0 * m_tot / jnp.maximum(r, 0.5 * r_blend_0))[:, None]
            return w_in[:, None] * v_curved + (1.0 - w_in[:, None]) * (m_ext * cov)

        def opt_ham2(pos, cov):
            return jnp.sum(cov * opt_vel(pos, cov), axis=-1)

        def opt_force(pos, cov):
            inv2e = 0.25 / (0.5 * slope_h)
            fx = -(opt_ham2(pos + ex, cov) - opt_ham2(pos - ex, cov)) * inv2e
            fy = -(opt_ham2(pos + ey, cov) - opt_ham2(pos - ey, cov)) * inv2e
            fz = -(opt_ham2(pos + ez, cov) - opt_ham2(pos - ez, cov)) * inv2e
            return jnp.stack((fx, fy, fz), axis=-1)

        def relief_grad(pos):
            gx = trilin_scalar(relief_hi, pos + ex) - trilin_scalar(relief_hi, pos - ex)
            gy = trilin_scalar(relief_hi, pos + ey) - trilin_scalar(relief_hi, pos - ey)
            gz = trilin_scalar(relief_hi, pos + ez) - trilin_scalar(relief_hi, pos - ez)
            g = jnp.stack((gx, gy, gz), axis=-1)
            return g / jnp.maximum(jnp.linalg.norm(g, axis=-1, keepdims=True), 1e-6)

        def cross_web(col, passing, p0_2, dp_2, sp_2, depth, ds):
            run2 = jnp.sum(dp_2 ** 2, axis=-1)
            p_mid = p0_2 + 0.5 * dp_2
            grid_pt = jnp.round(p_mid / sp_2[None]) * sp_2[None]
            to_g = grid_pt - p0_2
            t_star = jnp.sum(to_g * dp_2, axis=-1) / jnp.maximum(run2, 1e-10)
            away = jnp.linalg.norm(to_g - t_star[:, None] * dp_2, axis=-1)
            d_hit = depth + t_star * ds
            half = 0.5 * web_w * d_hit * grain
            near_d = 1.0 - jnp.clip(d_hit / reach, 0.0, 1.0) ** 2
            hit = (run2 > 1e-10) & (t_star >= 0.0) & (t_star < 1.0) & (d_hit > 1e-4) & (d_hit < reach)
            cover = jnp.where(hit, web_str * near_d * (1.0 - smoothstep(0.5 * half, 1.5 * half, away)), 0.0)
            col = col + (passing * cover)[:, None] * web_ink_v[None]
            passing = passing * (1.0 - cover)
            return col, passing

        pos0 = jnp.broadcast_to(eye_v[None], dir0.shape)
        cov0 = dir0 / jnp.sqrt(jnp.maximum(opt_ham2(pos0, dir0), 1e-5))[:, None]
        idx_zx = jnp.array([2, 0], dtype=jnp.int32)
        ds = reach / float(n_steps)

        def step_fn(carry, idx):
            pos, cov, col, passing, last_dir = carry
            depth = idx.astype(jnp.float32) * ds
            f0 = opt_force(pos, cov)
            k_half = cov + 0.5 * ds * f0
            v_mid = opt_vel(pos, k_half)
            ray_dir = v_mid / jnp.maximum(jnp.linalg.norm(v_mid, axis=-1, keepdims=True), 1e-5)
            step_v = ray_dir * ds
            next_pos = pos + step_v
            f1 = opt_force(next_pos, k_half)
            k_raw = k_half + 0.5 * ds * f1
            cov_next = k_raw / jnp.sqrt(jnp.maximum(opt_ham2(next_pos, k_raw), 1e-5))[:, None]

            col, passing = cross_web(col, passing, pos[:, 1:3], step_v[:, 1:3], line_sp_v[1:3], depth, ds)
            col, passing = cross_web(col, passing, pos[:, idx_zx], step_v[:, idx_zx], line_sp_v[idx_zx], depth, ds)
            col, passing = cross_web(col, passing, pos[:, 0:2], step_v[:, 0:2], line_sp_v[0:2], depth, ds)

            mid_pos = pos + 0.5 * step_v
            mid_depth = depth + 0.5 * ds
            near_m = 1.0 - jnp.clip(mid_depth / reach, 0.0, 1.0) ** 2
            _, w_m = sphere_blend(mid_pos)
            reading = w_m[:, None] * trilin(readings_hi, mid_pos)
            h0 = jnp.maximum(reading[:, 0], 0.0)
            h1 = jnp.maximum(reading[:, 1], 0.0)
            height = h0 + h1

            w_sec = (h1 / jnp.maximum(height, 1e-6))[:, None]
            base_ink = (1.0 - w_sec) * inks_m[0:1] + w_sec * inks_m[1:2]

            # Subtle warm atmospheric corona around each star + smooth lit core isosurface.
            halo = smoothstep(0.08 * skin_level, skin_level, height) * (1.0 - smoothstep(skin_level, skin_level + skin_band, height))
            col = col + (passing * glow_strength * halo * ds * near_m)[:, None] * base_ink

            inside = smoothstep(skin_level, skin_level + skin_band, height)
            skin_h = 1.0 - jnp.exp(-4.0 * opacity * inside * ds * near_m)
            slope = relief_grad(mid_pos)
            to_lamp = jnp.sum(slope * lamp_v[None], axis=-1)
            to_ray = jnp.sum(slope * ray_dir, axis=-1)
            mirrored = jnp.maximum(jnp.linalg.norm(lamp_v[None] - ray_dir, axis=-1), 1e-5)
            surf_x = 0.5 - 0.5 * to_lamp
            surf_y = jnp.abs(to_ray)
            surf_z = jnp.maximum((to_ray - to_lamp) / mirrored, 0.0)
            shade = 1.0 - shading * (1.0 - surf_x) + rim * (1.0 - surf_y) ** 2
            core_warm = smoothstep(skin_level, 0.92, height)[:, None]
            orb_col = (1.0 - 0.30 * core_warm) * base_ink + 0.30 * core_warm * jnp.array([[1.0, 0.96, 0.84]], dtype=jnp.float32)
            lit_col = orb_col * shade[:, None] + (gloss * (surf_z ** 28.0))[:, None]
            col = col + (passing * skin_h)[:, None] * lit_col
            passing = passing * (1.0 - skin_h)
            return (next_pos, cov_next, col, passing, ray_dir), None

        init = (pos0, cov0, jnp.zeros_like(pos0), jnp.ones(len(dir0), dtype=jnp.float32), dir0)
        (_, _, col, passing, last_dir), _ = jax.lax.scan(step_fn, init, jnp.arange(n_steps))

        lon = jnp.arctan2(last_dir[:, 1], last_dir[:, 0])
        lat = jnp.arcsin(jnp.clip(last_dir[:, 2], -1.0, 1.0))
        cuv = jnp.stack((lon, lat), axis=-1) * 20.0
        cid = jnp.floor(cuv)
        cf = (cuv % 1.0) - 0.5
        s1 = (jnp.sin(cid[:, 0] * 127.1 + cid[:, 1] * 311.7) * 43758.5453) % 1.0
        s2 = (jnp.sin(cid[:, 0] * 269.5 + cid[:, 1] * 183.3) * 43758.5453) % 1.0
        s3 = (jnp.sin(cid[:, 0] * 419.2 + cid[:, 1] * 73.1) * 43758.5453) % 1.0
        s_pos = (jnp.stack((s1, s2), axis=-1) - 0.5) * 0.64
        s_d = jnp.linalg.norm(cf - s_pos, axis=-1)
        star_b = jnp.where(s2 > 0.56, (1.0 - smoothstep(0.016, 0.075, s_d)) * (0.38 + 0.88 * (s1 ** 2)), 0.0)
        star_tint = (
            (1.0 - s3[:, None]) * jnp.array([[0.80, 0.89, 1.00]], dtype=jnp.float32)
            + s3[:, None] * jnp.array([[1.00, 0.91, 0.78]], dtype=jnp.float32)
        )
        sky = bg_v[None] + star_b[:, None] * star_tint
        return jnp.clip(col + passing[:, None] * sky, 0.0, 1.0)

    return trace_batch


def render_binary_frames(
    core_mod,
    shape: tuple[int, int, int],
    diags: list,
    length: float,
    m_tot: float,
    r_in_frac: float,
    view: CurvedView,
    n_steps: int = 190,
    supersample: int = 2,
    web_width: float = 1.05,
    web_strength: float = 0.30,
    skin_level: float = 0.34,
    skin_band: float = 0.10,
    glow_strength: float = 0.018,
    inks: np.ndarray = star_inks,
) -> list[np.ndarray]:
    """Renders 3D curved-space null-geodesic frames with 2x periodic cubic field refinement."""
    height, width = view.shape
    half_h = float(np.tan(view.half_angle))
    grain = 2.0 * half_h / float(height)
    periods_v = jnp.full(3, length, dtype=jnp.float32)
    line_sp_v = jnp.full(3, 0.18 * length, dtype=jnp.float32)

    xs = (np.arange(width * supersample, dtype=np.float32) + 0.5) / (width * supersample)
    ys = (np.arange(height * supersample, dtype=np.float32) + 0.5) / (height * supersample)
    gx, gy = np.meshgrid(xs, ys)
    aspect = width / float(height)
    aim_xy = jnp.asarray(
        np.stack(((2.0 * gx - 1.0) * aspect * half_h, (1.0 - 2.0 * gy) * half_h), axis=-1).reshape(-1, 2),
        dtype=jnp.float32,
    )

    first_sp = _arr(diags[0].species_density).reshape((-1,) + shape)            # [n_species, nx, ny, nz]
    peak_scale = max(float(np.max(first_sp)), 1e-8)
    n_hi = first_sp.shape[-1] * 2
    slope_h = float(length / n_hi)
    mid = 0.5 * length
    r_blend_0 = np.float32(r_in_frac * mid * 0.90)
    r_blend_1 = np.float32(min(0.97, r_in_frac + 0.18) * mid)

    tracer = _compiled_curved_tracer(n_steps)
    eye_v = jnp.asarray(view.eye, dtype=jnp.float32)
    toward_v = jnp.asarray(view.toward, dtype=jnp.float32)
    across_v = jnp.asarray(view.across, dtype=jnp.float32)
    up_v = jnp.asarray(view.up, dtype=jnp.float32)
    inks_m = jnp.asarray(inks, dtype=jnp.float32)
    bg_v = jnp.asarray(dark_bg, dtype=jnp.float32)
    web_ink_v = jnp.asarray(web_ink, dtype=jnp.float32)

    # Chunk rays to stay comfortably within GPU/CPU memory budgets.
    chunk = 65536
    n_rays = int(aim_xy.shape[0])
    frames = []
    for dg in diags:
        sp = _arr(dg.species_density).reshape((-1,) + shape)                    # [n_species, nx, ny, nz]
        ch0 = np.clip(sp[0] / peak_scale, 0.0, 2.0) ** 0.55
        ch1 = (np.clip(sp[1] / peak_scale, 0.0, 2.0) ** 0.55) if sp.shape[0] > 1 else np.zeros_like(ch0)
        readings = jnp.asarray(np.stack((ch0, ch1), axis=-1), dtype=jnp.float32)
        opt_mat = jnp.asarray(extract_metric_components(core_mod, dg.optical_metric, shape), dtype=jnp.float32)

        readings_hi = _upsample_periodic_2x(readings)
        opt_mat_hi = _upsample_periodic_2x(opt_mat)

        parts = []
        for start in range(0, n_rays, chunk):
            rgb = tracer(
                eye_v, toward_v, across_v, up_v,
                readings_hi, opt_mat_hi, periods_v, line_sp_v,
                aim_xy[start:start + chunk], np.float32(view.reach), np.float32(grain), np.float32(slope_h),
                r_blend_0, r_blend_1, np.float32(m_tot),
                inks_m, np.float32(1.45), np.float32(0.54), np.float32(0.28), np.float32(0.55),
                np.float32(skin_level), np.float32(skin_band), np.float32(glow_strength),
                bg_v, web_ink_v, np.float32(web_width), np.float32(web_strength),
            )
            parts.append(np.asarray(rgb, dtype=np.float32))
        img = np.concatenate(parts, axis=0).reshape(height * supersample, width * supersample, 3)
        if supersample > 1:
            img = img.reshape(height, supersample, width, supersample, 3).mean(axis=(1, 3))
        frames.append(np.round(np.clip(img, 0.0, 1.0) * 255).astype(np.uint8))
    return frames


@charts.style()
def save_binary_diagnostics(
    shape: tuple[int, int, int],
    diags: list,
    length: float,
    dt_frame: float,
    r_in_frac: float,
    name: str,
) -> Path:
    """Saves a 4-panel verification chart (orbital angle, separation & lapse, constraints, energy)."""
    ts = np.arange(len(diags), dtype=np.float64) * dt_frame
    n_grid = shape[0]
    h = length / n_grid
    mid = 0.5 * length
    xs = np.arange(n_grid, dtype=np.float64) * h
    xg, yg, zg = np.meshgrid(xs, xs, xs, indexing="ij")
    r_box = np.sqrt((xg - mid) ** 2 + (yg - mid) ** 2 + (zg - mid) ** 2)
    interior = r_box <= 0.85 * r_in_frac * mid

    seps, angles, n_mins, h_rms, c0_rms, hams = [], [], [], [], [], []
    for dg in diags:
        sp = _arr(dg.species_density).reshape((-1,) + shape)
        lap = _arr(dg.lapse).reshape(shape)
        hc = _arr(dg.hamiltonian_constraint).reshape(shape)
        hr = _arr(dg.harmonic_residual).reshape(shape)
        if sp.shape[0] >= 2:
            c1 = np.array([(sp[0] * xg).sum(), (sp[0] * yg).sum(), (sp[0] * zg).sum()]) / max(sp[0].sum(), 1e-12)
            c2 = np.array([(sp[1] * xg).sum(), (sp[1] * yg).sum(), (sp[1] * zg).sum()]) / max(sp[1].sum(), 1e-12)
            diff = c2 - c1
            seps.append(float(np.linalg.norm(diff)))
            angles.append(float(np.arctan2(diff[1], diff[0])))
        else:
            seps.append(0.0)
            angles.append(0.0)
        n_mins.append(float(lap[interior].min()))
        h_rms.append(float(np.sqrt(np.mean(hc[interior] ** 2))))
        c0_rms.append(float(np.sqrt(np.mean(hr[interior] ** 2))))
        hams.append(float(_arr(dg.hamiltonian)))

    angles_deg = np.degrees(np.unwrap(angles)) - np.degrees(angles[0])
    fig, axes = charts.subplots(760, 500, nrows=2, ncols=2, constrained_layout=True)
    ax0, ax1, ax2, ax3 = axes.ravel()

    ax0.plot(ts, np.abs(angles_deg), color="#1f5a99")
    ax0.set_xlabel("Coordinate time")
    ax0.set_ylabel("Orbital angle (deg)")

    ax1.plot(ts, seps, color="#d95f02")
    ax1.set_xlabel("Coordinate time")
    ax1.set_ylabel("Separation", color="#d95f02")
    ax1b = ax1.twinx()
    ax1b.plot(ts, n_mins, color="#1b9e77", linestyle="--")
    ax1b.set_ylabel("Minimum lapse", color="#1b9e77")

    ax2.semilogy(ts, np.maximum(h_rms, 1e-10), color="#1f5a99", label="Einstein H_rms")
    ax2.semilogy(ts, np.maximum(c0_rms, 1e-10), color="#1b9e77", linestyle="--", label="Harmonic |C0|")
    ax2.set_xlabel("Coordinate time")
    ax2.set_ylabel("Interior residual")
    ax2.legend(frameon=False)

    ax3.plot(ts, np.asarray(hams) - hams[0], color="#7570b3")
    ax3.set_xlabel("Coordinate time")
    ax3.set_ylabel("Hamiltonian change")

    path = save_figure(fig, name)
    plt.close(fig)
    return path


@cache
def _polar_disk_mesh(n_rings: int, n_sectors: int):
    """Builds a unit polar disk `Simplicial` mesh and circular rim in `Algebra('x+y+z+')` by turning
    `mv3.x.dual()` around `mv3.xy` with GA rotors."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_sectors, endpoint=False, dtype=np.float64)
    spoke_dirs = (mv3.xy * (-angles / 2.0)).exp() >> mv3.x.dual()               # [n_sectors] Point-
    radii = np.linspace(0.0, 1.0, n_rings, dtype=np.float64)[1:]                # [n_rings - 1]
    origin_pt = mv3.z.dual()                                                    # [] Point-
    ring_pts = origin_pt + radii[:, None] * spoke_dirs[None, :]                 # [n_rings - 1, n_sectors] Point-
    disk_pts = concatenate((origin_pt[None], ring_pts.reshape(-1)), axis=0)     # [1 + (n_rings - 1) * n_sectors] Point-

    j0 = np.arange(n_sectors, dtype=int)
    j1 = (j0 + 1) % n_sectors
    fan = np.column_stack((np.zeros(n_sectors, dtype=int), 1 + j0, 1 + j1))
    quads = []
    for ir in range(n_rings - 2):
        b0 = 1 + ir * n_sectors
        b1 = 1 + (ir + 1) * n_sectors
        quads.append(np.column_stack((b0 + j0, b1 + j0, b1 + j1)))
        quads.append(np.column_stack((b0 + j0, b1 + j1, b0 + j1)))
    faces = np.concatenate([fan, *quads], axis=0) if quads else fan
    disk_topo = Simplicial(1 + (n_rings - 1) * n_sectors, faces)

    rim_pts = origin_pt + spoke_dirs                                            # [n_sectors] Point-
    rim_topo = Simplicial(n_sectors, np.column_stack((j0, j1)))
    xy_axes = stack((mv3.x, mv3.y))                                             # [2] Plane+
    disk_xy = _arr(xy_axes & disk_pts[..., None])                               # [V, 2]
    spoke_xy = _arr(xy_axes & spoke_dirs[..., None])                            # [n_sectors, 2]
    return disk_pts, disk_topo, rim_pts, rim_topo, disk_xy, spoke_xy


def _oklab_to_srgb(lightness: np.ndarray, a_ch: np.ndarray, b_ch: np.ndarray) -> np.ndarray:
    """Converts perceptual OKLab `(L, a, b)` channels (`[...]`) to gamma-encoded `[..., 3]` sRGB in `[0, 1]`."""
    l_ = lightness + 0.3963377774 * a_ch + 0.2158037573 * b_ch
    m_ = lightness - 0.1055613458 * a_ch - 0.0638541728 * b_ch
    s_ = lightness - 0.0894841775 * a_ch - 1.2914855480 * b_ch
    l3, m3, s3 = l_ ** 3, m_ ** 3, s_ ** 3
    red = +4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
    grn = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
    blu = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3
    lin = np.clip(np.stack((red, grn, blu), axis=-1), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (np.maximum(lin, 1e-12) ** (1.0 / 2.4)) - 0.055)


def _radiative_polar_wave(
    disk_vals: np.ndarray,
    spoke_xy: np.ndarray,
    n_rings: int,
    n_sectors: int,
) -> np.ndarray:
    """Projects out non-radiative `m = 0` monopole and `m = 1` center-of-mass kinematic dipole modes
    on each concentric polar ring, leaving pure radiative `m >= 2` gravitational-wave multipoles."""
    out = np.zeros_like(disk_vals)
    rings = disk_vals[1:].reshape(n_rings - 1, n_sectors)
    cx = spoke_xy[None, :, 0]
    cy = spoke_xy[None, :, 1]
    m0 = rings.mean(axis=1, keepdims=True)
    a1 = 2.0 * (rings * cx).mean(axis=1, keepdims=True)
    b1 = 2.0 * (rings * cy).mean(axis=1, keepdims=True)
    out[1:] = (rings - m0 - a1 * cx - b1 * cy).ravel()
    return out


def compose_skyrme_3d_quadrupole_frames(
    frames_3d: list[np.ndarray],
    eq_slices: list[dict[str, np.ndarray]],
    crop_frac: float = 0.66,
    pixels: int = 340,
    dt_frame: float = 1.0,
    panel_mode: str = "both",
    azimuth: float = 0.42,
    elevation: float = 0.54,
) -> list[np.ndarray]:
    """Composes locked 3D curved-space `pion_glass` Skyrmion frames either solo (`panel_mode == '3d'`)
    or side by side with a sponge-free circular equatorial aperture encoding gravitational potential
    well depth (`1 - lapse`) and radiative `m >= 2` gravitational waves (`k_tt`) across perceptual
    brightness, saturation, and hue (`'hsv_disk'`, `'luma_disk'`, or `'both'`)."""
    del azimuth, elevation
    if panel_mode == "3d":
        return [np.asarray(f, dtype=np.uint8) for f in frames_3d]
    import gc
    from scipy.ndimage import correlate1d, gaussian_filter, map_coordinates
    from numga.render import Camera, contours, drawing, flow, simplices

    mode = "hsv_disk" if panel_mode in ("both", "hsv_disk") else panel_mode
    n_base = eq_slices[0]["eq_htt"].shape[0]
    n_rings = max(12, min(76, int(round(0.22 * pixels))))
    n_sectors = max(24, min(168, int(round(0.48 * pixels))))
    disk_pts, disk_topo, rim_pts, rim_topo, disk_xy, spoke_xy = _polar_disk_mesh(n_rings, n_sectors)

    # Restrict the circular domain strictly inside the un-sponged interior (`r <= 0.66 * L/2 < r_sponge`).
    disk_frac = min(float(crop_frac), 0.66) if n_base >= 32 else min(float(crop_frac), 0.85)
    half_n = 0.5 * n_base
    sample_r = disk_frac * half_n
    sample_coords = np.vstack((
        half_n + disk_xy[:, 0] * sample_r - 0.5,
        half_n + disk_xy[:, 1] * sample_r - 0.5,
    ))
    r_disk = np.sqrt(disk_xy[:, 0] ** 2 + disk_xy[:, 1] ** 2)
    wave_onset = np.clip((r_disk - 0.06) / 0.16, 0.0, 1.0) ** 2
    r_env = wave_onset * np.sqrt(1.0 + (r_disk / 0.18) ** 2)

    has_ktt = "eq_ktt" in eq_slices[0] and (
        float(np.max(np.abs(eq_slices[0]["eq_ktt"]))) > 0.0
        or (len(eq_slices) > 1 and float(np.max(np.abs(eq_slices[1]["eq_ktt"]))) > 0.0)
    )
    if has_ktt:
        raw_waves = [np.asarray(s["eq_ktt"], dtype=np.float64) for s in eq_slices]
    else:
        htt_seq = [np.asarray(s["eq_htt"], dtype=np.float64) for s in eq_slices]
        if len(htt_seq) >= 3:
            inv_dt = 1.0 / max(dt_frame, 1e-6)
            raw_waves = [(htt_seq[1] - htt_seq[0]) * inv_dt]
            for idx in range(1, len(htt_seq) - 1):
                raw_waves.append((htt_seq[idx + 1] - htt_seq[idx - 1]) * (0.5 * inv_dt))
            raw_waves.append((htt_seq[-1] - htt_seq[-2]) * inv_dt)
        else:
            raw_waves = htt_seq

    sigma_smooth = 0.50 if n_base >= 48 else 0.0
    disk_waves = []
    for w_grid in raw_waves:
        src = gaussian_filter(w_grid, sigma_smooth, mode="wrap") if sigma_smooth > 0.0 else w_grid
        sampled = map_coordinates(src, sample_coords, order=3, mode="wrap")
        disk_waves.append(_radiative_polar_wave(sampled, spoke_xy, n_rings, n_sectors) * r_env)

    has_lapse = "eq_lapse" in eq_slices[0]
    lap_grids = [
        gaussian_filter(np.asarray(s["eq_lapse"], dtype=np.float64), 0.45 if n_base >= 48 else 0.0, mode="wrap")
        if has_lapse else np.ones((n_base, n_base), dtype=np.float64)
        for s in eq_slices
    ]
    disk_wells = [
        np.maximum(1.0 - map_coordinates(lg, sample_coords, order=3, mode="wrap"), 0.0)
        if has_lapse else np.zeros(len(r_disk), dtype=np.float64)
        for lg in lap_grids
    ]

    cal_start = max(1, len(disk_waves) // 12) if len(disk_waves) > 12 else 0
    zone = (r_disk >= 0.22) & (r_disk <= 0.98)
    gw_samples = [np.abs(dw[zone]) for dw in disk_waves[cal_start:] if np.any(zone)]
    gw_lim = max(1e-6, float(np.percentile(np.concatenate(gw_samples), 99.7))) if gw_samples else 0.01

    well_floor = 0.0020
    well_peak = max(float(np.percentile(np.concatenate(disk_wells), 99.6)), well_floor + 1e-3) if has_lapse else 0.05
    well_span = max(well_peak - well_floor, 1e-4)
    log_gain = 46.0 / well_span
    log_denom = float(np.log1p(46.0))
    use_streaks = has_lapse and pixels >= 64

    camera = Camera(mv3.x, mv3.y, 0 * mv3.x, mv3.z, 0.0, np.array([0.0, 0.0]), np.array([1.03, 1.03]), pixels)
    dark_bg_64 = np.asarray(dark_bg, dtype=np.float64)
    bg_u8 = np.round(dark_bg_64 * 255).astype(np.uint8)
    gap = np.broadcast_to(bg_u8[None, None, :], (pixels, 8, 3)).copy()
    rim_rgb = np.array([0.52, 0.62, 0.78], dtype=np.float64)
    line_ink = np.array([0.94, 0.90, 1.00, 0.25], dtype=np.float64)
    streak_rgb = np.array([0.92, 0.88, 1.00], dtype=np.float64)
    streak_len = 28.0 * (float(pixels) / 340.0)
    zero_z = np.zeros(len(r_disk), dtype=np.float64)

    out_frames = []
    for idx, (f3d, dw, wl, lg) in enumerate(zip(frames_3d, disk_waves, disk_wells, lap_grids)):
        w_excess = np.maximum(wl - well_floor, 0.0)
        w_norm = np.clip(np.log1p(log_gain * w_excess) / log_denom, 0.0, 1.0)
        gw_s = np.clip(dw / gw_lim, -1.0, 1.0)
        ag_vis = np.abs(gw_s)

        lightness = np.clip(
            0.07 + 0.85 * (w_norm ** 1.15) + (1.0 - 0.52 * w_norm) * (0.48 * ag_vis + 0.05 * gw_s),
            0.0, 0.98,
        )
        pos_a, pos_b = np.cos(np.radians(74.0)), np.sin(np.radians(74.0))
        neg_a, neg_b = np.cos(np.radians(214.0)), np.sin(np.radians(214.0))
        wave_a_u = np.where(gw_s >= 0.0, pos_a, neg_a)
        wave_b_u = np.where(gw_s >= 0.0, pos_b, neg_b)
        if mode == "luma_disk":
            chroma = 0.175 * ag_vis * (1.0 - 0.45 * (w_norm ** 2.2))
            disk_rgb = _oklab_to_srgb(lightness, chroma * wave_a_u, chroma * wave_b_u)
        else:
            w_chr = 0.155 * np.sin(np.pi * np.clip(w_norm ** 0.92, 0.0, 0.92))
            a_well = w_chr * np.cos(np.radians(304.0))
            b_well = w_chr * np.sin(np.radians(304.0))
            c_wave = 0.175 * ag_vis * (1.0 - 0.36 * (w_norm ** 2.2))
            a_tot = a_well * (1.0 - 0.62 * ag_vis) + c_wave * wave_a_u
            b_tot = b_well * (1.0 - 0.62 * ag_vis) + c_wave * wave_b_u
            disk_rgb = _oklab_to_srgb(lightness, a_tot, b_tot)

        c_lines = (contours.Lines(0.18, 0.14, line_ink, 0.90),) if float(np.max(w_norm)) >= 0.16 else ()
        layers = [contours.picture(disk_pts, disk_topo, w_norm, disk_rgb, camera, lines=c_lines, levels=())]
        if use_streaks:
            gx_l = correlate1d(lg, (-0.5, 0.0, 0.5), axis=0, mode="wrap")
            gy_l = correlate1d(lg, (-0.5, 0.0, 0.5), axis=1, mode="wrap")
            fx = -map_coordinates(gx_l, sample_coords, order=3, mode="wrap")
            fy = -map_coordinates(gy_l, sample_coords, order=3, mode="wrap")
            f_mag = np.sqrt(fx * fx + fy * fy)
            f_eff = np.maximum(f_mag - 0.00020, 0.0)
            f_scaled = (f_eff / 0.012) ** 0.42
            ux = fx / np.maximum(f_mag, 1e-8)
            uy = fy / np.maximum(f_mag, 1e-8)
            pull_field = mv3.vector(np.column_stack((ux * f_scaled, uy * f_scaled, zero_z))).dual()
            layers.append(flow.layer(
                disk_pts, disk_topo, pull_field, camera,
                reference_speed=0.95, colour=streak_rgb,
                downstream_fraction=0.88, length=streak_len,
                grain_pixels=7.2, speck_pixels=0.90, ink_opacity=0.38,
            ))
        layers.append(simplices.strokes(rim_pts, rim_topo, rim_rgb, 1.15, camera, opacity=0.62))
        right_pic = drawing.composited(layers)
        right_f = right_pic[..., :3] + (1.0 - right_pic[..., 3:]) * dark_bg_64[None, None, :]
        right_u8 = np.round(np.clip(right_f, 0.0, 1.0) * 255).astype(np.uint8)
        out_frames.append(np.concatenate((f3d, gap, right_u8), axis=1))
        if (idx + 1) % 24 == 0:
            gc.collect()
    return out_frames


@charts.style()
def save_skyrme_diagnostics(
    times: np.ndarray,
    seps: np.ndarray,
    cum_deg: np.ndarray,
    baryons: np.ndarray,
    n_mins: np.ndarray,
    name: str,
    h_obs: np.ndarray | None = None,
    t_warmup: float = 0.0,
    baryons_abs: np.ndarray | None = None,
) -> Path:
    """Saves verification chart for 3+1D Einstein–Skyrme inspiral, fusion or annihilation, and ringdown."""
    if h_obs is None:
        fig, axes = charts.subplots(760, 290, nrows=1, ncols=2, constrained_layout=False)
        fig.subplots_adjust(left=0.09, right=0.91, bottom=0.17, top=0.95, wspace=0.58)
        ax0, ax1 = axes[0], axes[1]
        ax2 = None
    else:
        fig = plt.figure(figsize=(7.8, 4.4), dpi=100)
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.38, wspace=0.52,
                              left=0.09, right=0.91, top=0.96, bottom=0.11)
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[1, :])

    if t_warmup > 0.0:
        ax0.axvline(t_warmup, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax0.plot(times, seps, "-", color="#d95f02", linewidth=1.8)
    if ax2 is None:
        ax0.set_xlabel("Coordinate time")
    ax0.set_ylabel("Separation", color="#d95f02")
    ax0.spines[["top", "right"]].set_visible(False)
    ax_a = ax0.twinx()
    ax_a.plot(times, np.abs(cum_deg), "--", color="#1f5a99", linewidth=1.6)
    ax_a.set_ylabel("Orbital angle (deg)", color="#1f5a99")
    ax_a.spines[["top"]].set_visible(False)

    if t_warmup > 0.0:
        ax1.axvline(t_warmup, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.plot(times, baryons, "-", color="#b2182b", linewidth=1.8)
    if baryons_abs is not None:
        ax1.plot(times, baryons_abs, ":", color="#b2182b", linewidth=1.6)
        b_lo = min(float(np.min(baryons)), float(np.min(baryons_abs)), -0.15)
        b_hi = max(float(np.max(baryons)), float(np.max(baryons_abs)), 2.15)
        ax1.set_ylim(b_lo - 0.1, b_hi + 0.1)
    else:
        b_ref = round(float(baryons[0]))
        ax1.set_ylim(min(b_ref - 0.25, float(np.min(baryons)) - 0.05), max(b_ref + 0.25, float(np.max(baryons)) + 0.05))
    if ax2 is None:
        ax1.set_xlabel("Coordinate time")
    ax1.set_ylabel("Topological charge B", color="#b2182b")
    ax1.spines[["top", "right"]].set_visible(False)
    ax_b = ax1.twinx()
    ax_b.plot(times, n_mins, "--", color="#1b9e77", linewidth=1.6)
    ax_b.set_ylabel("Minimum lapse", color="#1b9e77")
    ax_b.spines[["top"]].set_visible(False)

    if ax2 is not None and h_obs is not None:
        ax2.axhline(0.0, color="#94a3b8", linewidth=0.8)
        if t_warmup > 0.0:
            ax2.axvline(t_warmup, color="#94a3b8", linestyle=":", linewidth=1.0)
        ax2.plot(times, h_obs, "-", color="#1f5a99", linewidth=1.5)
        ax2.set_xlabel("Coordinate time")
        ax2.set_ylabel("Equatorial wave strain")
        ax2.spines[["top", "right"]].set_visible(False)

    path = save_figure(fig, name)
    plt.close(fig)
    return path


def save_wave_animation(frames: list[np.ndarray], name: str, colors: int = 64) -> Path:
    return save_animation(frames, name, duration_ms=SMOOTH_DURATION_MS, colors=colors)


def save_mp4_animation(frames: list[np.ndarray], name: str, crf: int = 20) -> Path:
    """Encodes `[rows, columns, 3]` RGB `frames` at native pixel dimensions (`25` fps) to `PLOT_DIR/<name>.mp4`."""
    import os
    import shutil
    import subprocess
    from examples import PLOT_DIR
    from examples.util.animation import kept

    path = PLOT_DIR / f"{name}.mp4"
    if os.environ.get("NUMGA_NO_PLOT_WRITES") == "1":
        return path
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to write MP4 animations")
    height, width = frames[0].shape[:2]
    fps = round(1000.0 / SMOOTH_DURATION_MS)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(np.ascontiguousarray(frame, dtype=np.uint8).tobytes() for frame in frames)
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ],
        input=raw,
        check=True,
    )
    return kept(path)


def save_compact_gif(frames: list[np.ndarray], name: str, colors: int = 32, deadband: int = 6) -> Path:
    """Saves a size-optimized looping GIF at native pixel dimensions using palette compression and a
    small temporal deadband so subtle sub-step background variations stay transparent across frames."""
    stabilized: list[np.ndarray] = []
    ref: np.ndarray | None = None
    for frame in frames:
        arr = np.asarray(frame, dtype=np.uint8)
        if ref is None:
            ref = arr.copy()
        else:
            diff = np.max(np.abs(arr.astype(np.int16) - ref.astype(np.int16)), axis=-1)
            ref = np.where((diff > deadband)[..., None], arr, ref)
        stabilized.append(ref.copy())
    return save_animation(stabilized, name, duration_ms=SMOOTH_DURATION_MS, colors=colors)


def crop_left_panel_frames(source_name: str, panel_width: int = 340) -> list[np.ndarray]:
    """Slices exact native `[:, :panel_width, :]` RGB frames from `PLOT_DIR/<source_name>.mp4` (or `.gif`) with zero resampling."""
    import json
    import shutil
    import subprocess
    from PIL import Image, ImageSequence
    from examples import PLOT_DIR

    mp4_path = PLOT_DIR / f"{source_name}.mp4"
    gif_path = PLOT_DIR / f"{source_name}.gif"
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if mp4_path.exists() and ffprobe is not None and ffmpeg is not None:
        meta = json.loads(
            subprocess.check_output(
                [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(mp4_path)],
            )
        )
        width = int(meta["streams"][0]["width"])
        height = int(meta["streams"][0]["height"])
        raw = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
        return [arr[i, :, :panel_width, :].copy() for i in range(arr.shape[0])]
    with Image.open(gif_path) as im:
        return [np.asarray(fr.convert("RGB"), dtype=np.uint8)[:, :panel_width, :].copy() for fr in ImageSequence.Iterator(im)]


@charts.style()
def save_fixed_point_convergence(
    passes: np.ndarray,
    symp_defect: np.ndarray,
    rev_errors: dict[int, np.ndarray],
    times: np.ndarray,
    ham_drift: dict[int, np.ndarray],
    name: str,
) -> Path:
    """Saves a 2-panel convergence chart: exact symplectic and time-reversibility defects vs pass count
    across lattice sizes (left) and nonlinear Hamiltonian drift over time by pass count (right)."""
    fig, axes = charts.subplots(760, 320, nrows=1, ncols=2, constrained_layout=False)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.17, top=0.95, wspace=0.28)

    ax = axes[0]
    ax.semilogy(passes, np.maximum(symp_defect, 1e-16), "-o", color="#1f5a99", label="Symplectic (4x4)")
    rev_styles = [
        (4, "--s", "#1b9e77", "Reversibility (4x4)"),
        (16, ":^", "#d95f02", "Reversibility (16x16)"),
        (32, "-.", "#7570b3", "Reversibility (32x32)"),
    ]
    for n_grid, style, colour, label in rev_styles:
        if n_grid in rev_errors:
            ax.semilogy(passes, np.maximum(rev_errors[n_grid], 1e-16), style, color=colour, label=label)
    ax.axhline(1e-7, color="#64748b", linestyle=":", linewidth=0.9)
    ax.axhline(1e-15, color="#64748b", linestyle=":", linewidth=0.9)
    ax.text(float(passes[0]) - 0.1, 2.2e-7, "float32", ha="left", va="bottom", color="#475569")
    ax.text(float(passes[0]) - 0.1, 2.2e-15, "float64", ha="left", va="bottom", color="#475569")
    ax.set_xticks(passes[1::2] if len(passes) > 8 else passes)
    ax.set_xlim(float(passes[0]) - 0.5, float(passes[-1]) + 0.5)
    ax.set_ylim(2e-16, 2e-1)
    ax.set_xlabel("Local fixed-point passes k")
    ax.set_ylabel("Single-step defect")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    drift_styles = [
        (1, "-", "#b2182b", "k = 1"),
        (2, "--", "#d95f02", "k = 2"),
        (3, "-.", "#7570b3", "k = 3"),
        (4, "-", "#1b9e77", "k = 4"),
        (6, ":", "#1f5a99", "k = 6, 12 (exact)"),
    ]
    for k_pass, style, colour, label in drift_styles:
        if k_pass in ham_drift:
            vals = ham_drift[k_pass][1:]
            t_vals = times[1:]
            mask = np.isfinite(vals) & (vals < 100.0)
            ax.semilogy(t_vals[mask], np.maximum(vals[mask], 1e-16), style, color=colour, label=label)
    ax.set_xlim(0.0, float(times[-1]))
    ax.set_ylim(5e-7, 40.0)
    ax.set_xlabel("Coordinate time")
    ax.set_ylabel("|H(t) - H(0)| / |H(0)|")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.8, labelspacing=0.35)

    path = save_figure(fig, name)
    plt.close(fig)
    return path
