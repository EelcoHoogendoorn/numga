"""Three-dimensional volume ray-marching and chart rendering for the self-interacting 3D Maxwell–Dirac electron.

Each 3D tile ray-marches a glowing cyan-blue electron probability amplitude `sqrt(|psi|^2)` alongside molten
amber-gold electromagnetic field amplitude `sqrt(|E_rad|^2 + |B|^2)` from a fixed camera across the periodic
three-dimensional box, directly in `float32` on GPU via JAX with smooth trilinear interpolation and depth dimming.
Charts follow the shared styling in `examples/util/charts.py`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.standard_model.self_field import core, numerical
from examples.util.charts import style, subplots
from numga.chains import MultiChain
from numga.extensor import Extensor
from numga.topology import Cubical

tile_pixels = 240
tile_gap = 6
chart_width, chart_height = 680, 240

cyan_ink = np.array([0.16, 0.78, 1.00], dtype=np.float32)
amber_ink = np.array([1.00, 0.50, 0.10], dtype=np.float32)
bg_colour = np.array([0.015, 0.020, 0.036], dtype=np.float32)

uncoupled_colour = to_rgb("#64748b")
transverse_colour = to_rgb("#0284c7")
full_colour = to_rgb("#ea580c")
strong_colour = to_rgb("#b91c1c")
magnetic_colour = to_rgb("#7c3aed")


# --- 3D field readouts (strictly float32) ---------------------------------------------
def electron_amplitude_3d(cubical: Cubical, electron: MultiChain) -> jax.Array:
    """Vertex-lumped steady 3D electron probability amplitude `sqrt(rho_prob)` of shape `cubical.shape` in `float32`."""
    prob = core.vertex_probability(cubical, electron)
    arr = jnp.asarray(prob.batch().kernel, dtype=jnp.float32).reshape(cubical.shape)
    return jnp.sqrt(jnp.maximum(arr, jnp.float32(0.0)))


def field_amplitude_3d(
    cubical: Cubical,
    spacing: float,
    potential: Extensor,
    electric: Extensor,
    transverse_only: bool,
) -> jax.Array:
    """3D electromagnetic field energy amplitude `sqrt(|E_shown|^2 + |B|^2)` gathered onto vertices in `float32`.
    When `transverse_only` is True, removes the static longitudinal Coulomb gradient so outgoing 3D dipole
    radiation shells stand out clearly."""
    e_shown = numerical.transverse_edges_3d(cubical, spacing, electric) if transverse_only else electric
    e_sq = jnp.asarray(e_shown.batch().kernel, dtype=jnp.float32).reshape(3, *cubical.shape) ** 2
    # Average each axis-aligned edge field with its backward neighbour onto vertices.
    e_v = jnp.float32(0.5) * (
        e_sq[0] + jnp.roll(e_sq[0], 1, axis=0)
        + e_sq[1] + jnp.roll(e_sq[1], 1, axis=1)
        + e_sq[2] + jnp.roll(e_sq[2], 1, axis=2)
    )
    magnetic = (cubical.d[1] * potential) / float(spacing)
    b_sq = jnp.asarray(magnetic.batch().kernel, dtype=jnp.float32).reshape(3, *cubical.shape) ** 2
    b_v = jnp.float32(0.25) * (
        b_sq[0] + jnp.roll(b_sq[0], 1, axis=0) + jnp.roll(b_sq[0], 1, axis=1) + jnp.roll(jnp.roll(b_sq[0], 1, axis=0), 1, axis=1)
        + b_sq[1] + jnp.roll(b_sq[1], 1, axis=0) + jnp.roll(b_sq[1], 1, axis=2) + jnp.roll(jnp.roll(b_sq[1], 1, axis=0), 1, axis=2)
        + b_sq[2] + jnp.roll(b_sq[2], 1, axis=1) + jnp.roll(b_sq[2], 1, axis=2) + jnp.roll(jnp.roll(b_sq[2], 1, axis=1), 1, axis=2)
    )
    return jnp.sqrt(jnp.maximum(e_v + b_v, jnp.float32(0.0)))


# --- fixed-camera GPU volume ray-marcher (strictly float32) ---------------------------
def _trilinear_periodic(vol: jax.Array, coords: jax.Array) -> jax.Array:
    """Periodic trilinear interpolation of 3D array `vol` `(Nx, Ny, Nz)` at fractional indices `coords` `(..., 3)`."""
    nx, ny, nz = vol.shape
    x = jnp.mod(coords[..., 0], jnp.float32(nx))
    y = jnp.mod(coords[..., 1], jnp.float32(ny))
    z = jnp.mod(coords[..., 2], jnp.float32(nz))
    x0 = jnp.floor(x).astype(jnp.int32) % nx
    y0 = jnp.floor(y).astype(jnp.int32) % ny
    z0 = jnp.floor(z).astype(jnp.int32) % nz
    x1 = (x0 + 1) % nx
    y1 = (y0 + 1) % ny
    z1 = (z0 + 1) % nz
    fx = (x - jnp.floor(x)).astype(jnp.float32)
    fy = (y - jnp.floor(y)).astype(jnp.float32)
    fz = (z - jnp.floor(z)).astype(jnp.float32)
    c000 = vol[x0, y0, z0]
    c001 = vol[x0, y0, z1]
    c010 = vol[x0, y1, z0]
    c011 = vol[x0, y1, z1]
    c100 = vol[x1, y0, z0]
    c101 = vol[x1, y0, z1]
    c110 = vol[x1, y1, z0]
    c111 = vol[x1, y1, z1]
    c00 = c000 * (1.0 - fz) + c001 * fz
    c01 = c010 * (1.0 - fz) + c011 * fz
    c10 = c100 * (1.0 - fz) + c101 * fz
    c11 = c110 * (1.0 - fz) + c111 * fz
    c0 = c00 * (1.0 - fy) + c01 * fy
    c1 = c10 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fx) + c1 * fx


def make_volume_renderer(shape: tuple[int, int, int], size_px: int = tile_pixels, n_steps: int = 84):
    """Builds a compiled fixed-camera 3D emission-absorption volume ray-marcher in `float32`."""
    nx, ny, nz = shape
    center = np.array([0.5 * nx, 0.5 * ny, 0.5 * nz], dtype=np.float32)
    # Fixed oblique camera framed tightly so the 3D orbital and outgoing dipole shells fill the tile.
    eye = center + np.array([0.22 * nx, -0.82 * ny, 0.24 * nz], dtype=np.float32)
    forward = center - eye
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    fov_tan = np.float32(0.54)
    u = np.linspace(-1.0, 1.0, size_px, dtype=np.float32)
    v = np.linspace(1.0, -1.0, size_px, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    dirs = (
        forward[None, None, :]
        + fov_tan * (uu[..., None] * right[None, None, :] + vv[..., None] * up[None, None, :])
    )
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)

    # Intersect rays with the box `[0, nx] x [0, ny] x [0, nz]` once (camera is strictly static).
    box_min = np.zeros(3, dtype=np.float32)
    box_max = np.array([nx, ny, nz], dtype=np.float32)
    inv_d = 1.0 / np.where(np.abs(dirs) > 1e-6, dirs, np.copysign(1e-6, dirs))
    t0 = (box_min - eye) * inv_d
    t1 = (box_max - eye) * inv_d
    t_enter = np.maximum(np.maximum(np.minimum(t0, t1)[..., 0], np.minimum(t0, t1)[..., 1]), np.minimum(t0, t1)[..., 2])
    t_exit = np.minimum(np.minimum(np.maximum(t0, t1)[..., 0], np.maximum(t0, t1)[..., 1]), np.maximum(t0, t1)[..., 2])
    t_enter = np.maximum(t_enter, 0.0)
    hit = t_exit > t_enter

    # Sample positions along each ray inside the box: `[n_steps, size_px, size_px, 3]`.
    s_vals = (np.arange(n_steps, dtype=np.float32) + 0.5) / n_steps
    span = np.where(hit, t_exit - t_enter, 0.0)
    ts = t_enter[None, :, :] + s_vals[:, None, None] * span[None, :, :]
    sample_pts = jnp.asarray(eye[None, None, None, :] + ts[..., None] * dirs[None, :, :, :])
    step_len = jnp.asarray(span / np.float32(n_steps) / np.float32(nx))
    hit_mask = jnp.asarray(hit)

    # Subtle wireframe edges of the 3D box on the back/front perimeter for depth orientation.
    pts_norm = sample_pts / jnp.asarray([nx, ny, nz], dtype=jnp.float32)
    d_edge = jnp.minimum(pts_norm, 1.0 - pts_norm)
    sorted_d = jnp.sort(d_edge, axis=-1)
    # Near any of the 12 edges of the box when the two smallest wall distances are both small.
    on_wire = (sorted_d[..., 1] < jnp.float32(0.016)) & (sorted_d[..., 0] < jnp.float32(0.016))
    wire_intensity = jnp.where(on_wire, jnp.float32(0.18), jnp.float32(0.0))

    c_ink = jnp.asarray(cyan_ink)
    a_ink = jnp.asarray(amber_ink)
    bg = jnp.asarray(bg_colour)
    wire_col = jnp.asarray([0.28, 0.36, 0.52], dtype=jnp.float32)

    @jax.jit
    def render(e_vol: jax.Array, f_vol: jax.Array, e_exp: jnp.float32, f_exp: jnp.float32) -> jax.Array:
        e_s = jnp.clip(_trilinear_periodic(e_vol, sample_pts) / jnp.maximum(e_exp, jnp.float32(1e-7)), 0.0, 2.2)
        f_s = jnp.clip(_trilinear_periodic(f_vol, sample_pts) / jnp.maximum(f_exp, jnp.float32(1e-7)), 0.0, 2.2)
        # Soft threshold removes background haze so concentric 3D dipole shells glow over a crisp cyan core.
        e_d = jnp.maximum(e_s - jnp.float32(0.06), jnp.float32(0.0)) ** 1.25
        f_d = jnp.maximum(f_s - jnp.float32(0.08), jnp.float32(0.0)) ** 1.35

        # Front-to-back emission-absorption compositing along `n_steps` (translucent amber around vivid cyan).
        dt_w = step_len[None, :, :]
        sigma = (jnp.float32(4.6) * e_d + jnp.float32(1.1) * f_d + jnp.float32(1.4) * wire_intensity) * dt_w
        trans = jnp.exp(-jnp.cumsum(sigma, axis=0) + sigma)
        emit = (
            (jnp.float32(6.2) * e_d)[..., None] * c_ink
            + (jnp.float32(3.0) * f_d)[..., None] * a_ink
            + wire_intensity[..., None] * wire_col
        ) * dt_w[..., None]
        rgb = jnp.sum(trans[..., None] * emit, axis=0)
        rem_trans = jnp.exp(-jnp.sum(sigma, axis=0))
        rgb = rgb + rem_trans[..., None] * bg
        rgb = jnp.where(hit_mask[..., None], rgb, bg)
        # Mild Reinhard tone mapping so dense cores stay luminous without flat clipping.
        rgb = rgb / (jnp.float32(1.0) + jnp.float32(0.35) * rgb)
        return jnp.clip(jnp.round(rgb * jnp.float32(255.0)), 0.0, 255.0).astype(jnp.uint8)

    return render


def render_tiles(
    cubical: Cubical,
    spacing: float,
    tile_runs: list[list[core.State]],
    field_transverse: list[bool],
    size_px: int = tile_pixels,
    shared_field_exposure: bool = True,
) -> Iterator[np.ndarray]:
    """Renders side-by-side 3D glowing volume tiles (`[n_tiles][n_frames]` of `(electron, A, E)`) with
    consistent per-study exposure so field brightness compares directly across panels."""
    ray_march = make_volume_renderer(cubical.shape, size_px=size_px)
    n_tiles = len(tile_runs)
    n_frames = len(tile_runs[0])

    # Pre-extract 3D float32 amplitude volumes per tile to set one fixed exposure across the whole animation.
    e_vols = [[electron_amplitude_3d(cubical, st[0]) for st in run] for run in tile_runs]
    f_vols = [
        [field_amplitude_3d(cubical, spacing, st[1], st[2], is_trans) for st in run]
        for run, is_trans in zip(tile_runs, field_transverse)
    ]

    e_peaks = [max(float(jnp.percentile(v, 99.6)) for v in run) for run in e_vols]
    e_exp_shared = max(max(e_peaks), 1e-6)
    f_peaks = [max(float(jnp.percentile(v, 99.0)) for v in run) for run in f_vols]
    f_exp_shared = max(max(f_peaks), 1e-6)

    spacer = np.full((size_px, tile_gap, 3), 255, dtype=np.uint8)
    for frame in range(n_frames):
        panels = []
        for t in range(n_tiles):
            f_exp = f_exp_shared if shared_field_exposure else max(f_peaks[t], 1e-6)
            img = np.asarray(ray_march(e_vols[t][frame], f_vols[t][frame], jnp.float32(e_exp_shared), jnp.float32(f_exp)))
            panels.append(img)
        parts = [panels[0]]
        for p in panels[1:]:
            parts.extend((spacer, p))
        yield np.concatenate(parts, axis=1)


# --- charts ---------------------------------------------------------------------------
@style()
def draw_equilibrium_charts(
    alphas: np.ndarray,
    radii_1s: np.ndarray,
    e_elec_1s: np.ndarray,
    e_mag_1s: np.ndarray,
    radii_2p: np.ndarray,
    vc_vals: np.ndarray,
    mag_over_elec_1s: np.ndarray,
    mag_over_elec_2p: np.ndarray,
) -> Figure:
    """Two-panel static self-field equilibrium summary: orbital swelling `R(alpha)` and electric self-energy (left),
    and relativistic magnetic self-pinch ratio `|E_mag| / E_elec` against `(v/c)^2` (right)."""
    fig, (ax1, ax2) = subplots(chart_width, chart_height, ncols=2)

    ax1.plot(alphas, radii_1s / radii_1s[0], "o-", color=transverse_colour, label="1s radius R / R(0)")
    ax1.plot(alphas, radii_2p / radii_2p[0], "s--", color=full_colour, label="2p radius R / R(0)")
    ax1.set_xlabel("Coupling alpha")
    ax1.set_ylabel("Normalized orbital radius")
    ax1.legend(frameon=False)

    ax2.plot(vc_vals ** 2, mag_over_elec_1s * 100.0, "o-", color=transverse_colour, label="1s spin current")
    ax2.plot(vc_vals ** 2, mag_over_elec_2p * 100.0, "s-", color=magnetic_colour, label="2p orbital + spin")
    ax2.set_xlabel("Relativistic parameter (v / c)^2")
    ax2.set_ylabel("Magnetic / electric self-energy (%)")
    ax2.legend(frameon=False)

    fig.tight_layout()
    return fig


@style()
def draw_decay_charts(
    times: np.ndarray,
    p2p_uncoupled: np.ndarray,
    p2p_trans_a1: np.ndarray,
    p2p_trans_a2: np.ndarray,
    p2p_full_a1: np.ndarray,
    p2p_pure: np.ndarray,
    closed_times: np.ndarray,
    e_elec_closed: np.ndarray,
    e_photon_closed: np.ndarray,
) -> Figure:
    """Two-panel dynamical 3D Maxwell–Dirac diagnostics: `2p` occupancy across couplings and pure-2p stability (left),
    and closed-cavity energy exchange conserving `E_electron + E_photon` (right)."""
    fig, (ax1, ax2) = subplots(chart_width, chart_height, ncols=2)

    ax1.plot(times, p2p_uncoupled, ":", color=uncoupled_colour, label="Uncoupled (alpha = 0)")
    ax1.plot(times, p2p_pure, "-.", color=magnetic_colour, label="Pure 2p (no 1s seed)")
    ax1.plot(times, p2p_trans_a1, "-", color=transverse_colour, label="Transverse alpha")
    ax1.plot(times, p2p_trans_a2, "-", color=strong_colour, label="Transverse 2 * alpha")
    ax1.plot(times, p2p_full_a1, "--", color=full_colour, label="Full self-field alpha")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Excited occupancy (1 - p_1s)")
    ax1.set_ylim(-0.04, 1.12)
    ax1.legend(frameon=False, fontsize=8, loc="lower left")

    e_tot = e_elec_closed + e_photon_closed
    ax2.plot(closed_times, e_elec_closed - e_elec_closed[0], color=transverse_colour, label="Delta E_electron")
    ax2.plot(closed_times, e_photon_closed - e_photon_closed[0], color=full_colour, label="Delta E_photon")
    ax2.plot(closed_times, e_tot - e_tot[0], "--", color=uncoupled_colour, label="Delta E_total")
    ax2.set_xlabel("Closed-cavity time")
    ax2.set_ylabel("Energy change")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    return fig
