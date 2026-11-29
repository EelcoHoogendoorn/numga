"""Rendering for the magnetic spectrometer draws a three-panel animation in `numga.render`, shared-style diagnostic
charts, and fourteen-dimensional architectural overview diagrams.

All three spectrometer panels share one locked planar camera in `core.space_ga` displaying clean field geometry.
In the left panel, an up quark (vermilion, `+2/3`), a neutrino (silver-white, `0`), a down quark (amber,
`-1/3`), and an electron (electric cyan, `-1`) fan out across the uniform magnetic chamber. In the middle panel,
a translucent violet weak barrier turns a left-handed down quark from amber into crimson as it becomes an up
quark and hooks upward, while the right-handed down quark (orchid) follows its dashed downward `-1/3` arc. In
the right panel, a translucent teal gluon barrier turns a red up quark emerald along its unchanged `+2/3` arc
overlaid against the free magnetic path, while the electron (cyan) sweeps underneath unaffected.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle

from examples.particles.spectrometer import core
from examples.util import charts
from numga import stack
from numga.extensor import Extensor
from numga.render import Camera, contours, drawing, simplices
from numga.topology import Simplicial

# Panel dimensions: 3 panels of 264 x 198 with two 2-px dividers = 796 x 198 (fits 800-px column at native pixels).
panel_width_px = 264
panel_height_px = 198
notebook_panel_width_px = 240
notebook_panel_height_px = 180
panel_gap_px = 2
divider_rgb = np.array([28, 38, 60], dtype=np.uint8)
background_rgba = np.array([0.020, 0.028, 0.056, 1.0], dtype=np.float64)
rim_colour = np.array([0.34, 0.46, 0.66], dtype=np.float64)
midline_colour = np.array([0.16, 0.24, 0.38], dtype=np.float64)
aperture_colour = np.array([0.84, 0.92, 1.00], dtype=np.float64)

# Vivid dark-chamber RGB colours for each species and barrier band.
col_up_red = np.array([1.00, 0.22, 0.18], dtype=np.float64)
col_up_green = np.array([0.04, 0.92, 0.46], dtype=np.float64)
col_neutrino = np.array([0.86, 0.92, 1.00], dtype=np.float64)
col_down_left = np.array([1.00, 0.66, 0.08], dtype=np.float64)
col_down_right = np.array([0.88, 0.34, 0.98], dtype=np.float64)
col_electron = np.array([0.04, 0.84, 1.00], dtype=np.float64)
col_weak_barrier = np.array([0.58, 0.30, 0.98], dtype=np.float64)
col_gluon_barrier = np.array([0.08, 0.82, 0.72], dtype=np.float64)
col_core_white = np.array([1.00, 0.99, 0.97], dtype=np.float64)
col_control_arc = np.array([0.82, 0.88, 0.96], dtype=np.float64)

# Unit planar directions for rotor-generated circular arcs and intersection lenses.
horizontal = core.smv.x.dual()                                                # [] Point-
vertical = core.smv.y.dual()                                                  # [] Point-


class BivectorFootprint(NamedTuple):
    """Exact 14x14 boolean masks for Lorentz, weak, gluon, baryon-minus-lepton, and photon basis planes."""
    lorentz: np.ndarray
    weak_l: np.ndarray
    gluons: np.ndarray
    b_minus_l: np.ndarray
    photon_q: np.ndarray


# --- plumbing -------------------------------------------------------------------------
def scalar_array(value: Extensor | np.ndarray | float) -> np.ndarray:
    """Scalar `Extensor` or numeric array unpacked as `float64` strictly at the plotting boundary."""
    if isinstance(value, Extensor):
        return np.asarray(value.batch().to_array(), dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


def points_xy(points: core.Point) -> np.ndarray:
    """Planar coordinates of `[...] Point-` read by regressive pairing against `(x, y)`."""
    return (stack((core.smv.x, core.smv.y)) & points.batch()[..., None]).to_array()


def chamber_camera(chamber: core.SpectrometerChamber, width_px: int, height_px: int) -> Camera:
    """Locked orthographic camera in `core.space_ga` framing the chamber tightly at `width_px x height_px`."""
    pad = 1.035
    half_x = 0.5 * chamber.length_x * pad
    # Match half_y to pixel aspect so every circle renders at exact 1:1 geometric aspect with zero resampling.
    half_y = half_x * (height_px / width_px)
    return Camera(
        across=core.smv.x,
        up=core.smv.y,
        toward=0 * core.smv.x,
        weight=0 * core.smv.x,
        unit=1.0,
        middle=np.array([0.5 * chamber.length_x, 0.0]),
        half=np.array([half_x, half_y]),
        pixels=width_px,
    )


def packet_glow(density: np.ndarray, peak: float, tint: np.ndarray) -> np.ndarray:
    """Saturated fermion-packet probability glow mapped from scalar vertex density."""
    level = np.clip(density / max(peak, 1e-12), 0.0, 1.0)
    # Gamma > 1 tightens Gaussian probability cores so neighbouring beams separate crisply without muddy halos.
    energy = np.power(level, 1.40)
    core_mix = np.power(np.clip((level - 0.70) / 0.30, 0.0, 1.0), 1.8)
    hue = tint[None, :] * (1.0 - 0.34 * core_mix[:, None]) + col_core_white[None, :] * (0.34 * core_mix[:, None])
    return hue * energy[:, None]


def two_species_packet_glow(
    density_a: np.ndarray,
    density_b: np.ndarray,
    peak: float,
    tint_a: np.ndarray,
    tint_b: np.ndarray,
) -> np.ndarray:
    """Saturated fermion-packet RGB whose local hue tracks the real local species share at every vertex."""
    total = np.maximum(density_a + density_b, 0.0)
    level = np.clip(total / max(peak, 1e-12), 0.0, 1.0)
    frac_b = np.where(total > 1e-12, density_b / np.maximum(total, 1e-12), 0.0)
    base_tint = tint_a[None, :] * (1.0 - frac_b[:, None]) + tint_b[None, :] * frac_b[:, None]
    energy = np.power(level, 1.40)
    core_mix = np.power(np.clip((level - 0.70) / 0.30, 0.0, 1.0), 1.8)
    hue = base_tint * (1.0 - 0.30 * core_mix[:, None]) + col_core_white[None, :] * (0.30 * core_mix[:, None])
    return hue * energy[:, None]


def screen_blend(layers: list[np.ndarray]) -> np.ndarray:
    """Luminous `[V, 3]` RGB layers screen-blended over the dark chamber background."""
    accum = np.broadcast_to(background_rgba[:3], layers[0].shape).copy()
    for rgb in layers:
        clipped = np.clip(rgb, 0.0, 1.0)
        accum = 1.0 - (1.0 - accum) * (1.0 - clipped)
    return np.clip(accum, 0.0, 1.0)


def static_chamber_layers(
    chamber: core.SpectrometerChamber,
    cam: Camera,
    launch_x: float,
    launch_y: float,
) -> list:
    """Chamber boundary rim, midline axis, and entry aperture marker drawn directly in `core.space_ga`."""
    points = chamber.vertices.batch()                                         # [V] Point-
    rim = simplices.strokes(points, chamber.topology.border, rim_colour, 1.25, cam, opacity=0.78)
    mid_ends = core.smv.vector([[0.0, 0.0], [chamber.length_x, 0.0]]).dual()  # [2] Point-
    midline = simplices.strokes(mid_ends, Simplicial.chains([2]), midline_colour, 0.85, cam, opacity=0.52)
    aperture_pt = core.smv.vector([[launch_x, launch_y]]).dual()              # [1] Point-
    aperture_outer = simplices.markers(aperture_pt, aperture_colour, 4.0, cam, opacity=0.35)
    aperture_inner = simplices.markers(aperture_pt, aperture_colour, 1.9, cam, opacity=0.92)
    return [midline, rim, aperture_outer, aperture_inner]


def barrier_overlay(
    chamber: core.SpectrometerChamber,
    cam: Camera,
    barrier_field: np.ndarray,
    tint: np.ndarray,
) -> object:
    """Translucent vertical barrier band rendered from the normalized spatial barrier profile."""
    points = chamber.vertices.batch()                                         # [V] Point-
    norm_b = np.clip(barrier_field / max(float(np.max(barrier_field)), 1e-12), 0.0, 1.0)
    rgb = tint[None, :] * np.power(norm_b, 0.90)[:, None]
    edge_line = contours.Level(0.36, np.concatenate((tint, [0.46])), 0.95)
    return contours.picture(
        points, chamber.topology, norm_b, rgb, cam,
        levels=(edge_line,), opacity=0.26,
    )


def trail_and_head(
    path_points: core.Point,
    frame_idx: int,
    edge_colours: np.ndarray,
    head_colour: np.ndarray,
    cam: Camera,
    dashes: tuple[float, float] = (1.0, 0.0),
    width_tail: float = 1.0,
    width_head: float = 1.75,
    opacity: float = 0.88,
    draw_head: bool = True,
) -> list:
    """Tapered centroid trajectory stroke up to `frame_idx` plus head marker in `core.space_ga`."""
    layers = []
    if frame_idx >= 1:
        sub_pts = path_points[: frame_idx + 1]                                # [...] Point-
        widths = np.linspace(width_tail, width_head, frame_idx + 1)
        cols = edge_colours[:frame_idx] if edge_colours.ndim == 2 else edge_colours
        layers.append(simplices.strokes(sub_pts, Simplicial.chains([frame_idx + 1]), cols, widths, cam, dashes=dashes, opacity=opacity))
    if draw_head:
        head_pt = path_points[frame_idx : frame_idx + 1]                      # [1] Point-
        layers.append(simplices.markers(head_pt, head_colour, 2.7, cam, opacity=0.92))
        layers.append(simplices.markers(head_pt, col_core_white, 1.2, cam, opacity=0.95))
    return layers


def to_uint8(rgba: np.ndarray) -> np.ndarray:
    """Composited `[rows, cols, 4]` float RGBA converted into `[rows, cols, 3]` `uint8` RGB."""
    return np.round(np.clip(rgba[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)


# --- three-panel spectrometer animation -----------------------------------------------
def animate_spectrometer(
    chamber: core.SpectrometerChamber,
    launch_x: float,
    launch_y: float,
    barrier_profile_v: core.Scalar,
    fan_densities: tuple[list[core.SpaceScalar], list[core.SpaceScalar], list[core.SpaceScalar], list[core.SpaceScalar]],
    fan_paths: tuple[core.Point, core.Point, core.Point, core.Point],
    weak_dl_densities: tuple[list[core.SpaceScalar], list[core.SpaceScalar]],
    weak_dr_densities: list[core.SpaceScalar],
    weak_paths: tuple[core.Point, core.Point],
    weak_dl_pu: core.SpaceScalar,
    gluon_u_densities: tuple[list[core.SpaceScalar], list[core.SpaceScalar]],
    gluon_e_densities: list[core.SpaceScalar],
    gluon_paths: tuple[core.Point, core.Point],
    gluon_u_pg: core.SpaceScalar,
    width_px: int = panel_width_px,
    height_px: int = panel_height_px,
) -> Iterator[np.ndarray]:
    """Yields side-by-side three-panel `[height, 3 * width + 4, 3]` `uint8` RGB frames of all three
    fourteen-dimensional magnetic spectrometer experiments from a fixed orthographic camera."""
    cam = chamber_camera(chamber, width_px, height_px)
    points = chamber.vertices.batch()                                         # [V] Point-
    bg_layer = np.broadcast_to(background_rgba, cam.shape + (4,))
    divider = np.full((cam.shape[0], panel_gap_px, 3), divider_rgb, dtype=np.uint8)
    static_layers = static_chamber_layers(chamber, cam, launch_x, launch_y)

    barrier_arr = scalar_array(barrier_profile_v)
    weak_band = barrier_overlay(chamber, cam, barrier_arr, col_weak_barrier)
    gluon_band = barrier_overlay(chamber, cam, barrier_arr, col_gluon_barrier)

    n_frames = len(fan_densities[0])
    n_verts = chamber.n_elements[0]
    blank_values = np.zeros(n_verts, dtype=np.float32)

    # Per-edge dynamic trail colours tracking exact measured species conversion across frames.
    pu_arr = np.clip(scalar_array(weak_dl_pu), 0.0, 1.0)
    pu_mid = 0.5 * (pu_arr[:-1] + pu_arr[1:]) if n_frames > 1 else pu_arr
    weak_dl_edge_cols = col_down_left[None, :] * (1.0 - pu_mid[:, None]) + col_up_red[None, :] * pu_mid[:, None]

    pg_arr = np.clip(scalar_array(gluon_u_pg), 0.0, 1.0)
    pg_mid = 0.5 * (pg_arr[:-1] + pg_arr[1:]) if n_frames > 1 else pg_arr
    gluon_u_edge_cols = col_up_red[None, :] * (1.0 - pg_mid[:, None]) + col_up_green[None, :] * pg_mid[:, None]

    fan_tints = (col_up_red, col_neutrino, col_down_left, col_electron)
    peak0 = max(float(np.max(scalar_array(fan_densities[1][0]))), 1e-12)

    for idx in range(n_frames):
        # Panel 1: Magnetic spectrometer fan (+2/3, 0, -1/3, -1).
        p1_layers = []
        p1_strokes = []
        for species_idx, tint in enumerate(fan_tints):
            rho = scalar_array(fan_densities[species_idx][idx])
            peak = max(0.12 * peak0 + 0.88 * float(np.max(rho)), 1e-12)
            p1_layers.append(packet_glow(rho, peak, tint))
            p1_strokes.extend(trail_and_head(fan_paths[species_idx], idx, tint, tint, cam, opacity=0.84))
        p1_field = contours.picture(points, chamber.topology, blank_values, screen_blend(p1_layers), cam)
        panel1 = to_uint8(drawing.composited([bg_layer, p1_field, *static_layers, *p1_strokes]))

        # Panel 2: Chiral W_L weak barrier (d_rL -> u_rL upward hook vs d_rR untouched).
        rho_dl_d = scalar_array(weak_dl_densities[0][idx])
        rho_dl_u = scalar_array(weak_dl_densities[1][idx])
        rho_dr = scalar_array(weak_dr_densities[idx])
        peak_dl = max(0.12 * peak0 + 0.88 * float(np.max(rho_dl_d + rho_dl_u)), 1e-12)
        peak_dr = max(0.12 * peak0 + 0.88 * float(np.max(rho_dr)), 1e-12)

        p2_rgb = screen_blend([
            packet_glow(rho_dr, peak_dr, col_down_right) * 0.88,
            two_species_packet_glow(rho_dl_d, rho_dl_u, peak_dl, col_down_left, col_up_red),
        ])
        p2_field = contours.picture(points, chamber.topology, blank_values, p2_rgb, cam)
        dl_head_col = col_down_left * (1.0 - pu_arr[idx]) + col_up_red * pu_arr[idx]
        p2_strokes = (
            trail_and_head(
                weak_paths[1], idx, col_down_right, col_down_right, cam,
                dashes=(4.0, 3.0), width_tail=1.0, width_head=1.55, opacity=0.86,
            )
            + trail_and_head(
                weak_paths[0], idx, weak_dl_edge_cols, dl_head_col, cam,
                width_tail=1.1, width_head=1.85, opacity=0.92,
            )
        )
        panel2 = to_uint8(drawing.composited([bg_layer, p2_field, weak_band, *static_layers, *p2_strokes]))

        # Panel 3: Colour-swapping G_rg gluon barrier (u_r -> u_g on locked +2/3 arc + e untouched).
        rho_ug_r = scalar_array(gluon_u_densities[0][idx])
        rho_ug_g = scalar_array(gluon_u_densities[1][idx])
        rho_eg = scalar_array(gluon_e_densities[idx])
        peak_ug = max(0.12 * peak0 + 0.88 * float(np.max(rho_ug_r + rho_ug_g)), 1e-12)
        peak_eg = max(0.12 * peak0 + 0.88 * float(np.max(rho_eg)), 1e-12)

        p3_rgb = screen_blend([
            packet_glow(rho_eg, peak_eg, col_electron),
            two_species_packet_glow(rho_ug_r, rho_ug_g, peak_ug, col_up_red, col_up_green),
        ])
        p3_field = contours.picture(points, chamber.topology, blank_values, p3_rgb, cam)
        ug_head_col = col_up_red * (1.0 - pg_arr[idx]) + col_up_green * pg_arr[idx]
        p3_strokes = (
            trail_and_head(
                fan_paths[0], idx, col_control_arc, col_control_arc, cam,
                dashes=(3.2, 3.2), width_tail=1.0, width_head=1.25, opacity=0.65, draw_head=False,
            )
            + trail_and_head(
                gluon_paths[0], idx, gluon_u_edge_cols, ug_head_col, cam,
                width_tail=1.1, width_head=1.85, opacity=0.90,
            )
            + trail_and_head(
                gluon_paths[1], idx, col_electron, col_electron, cam,
                width_tail=1.0, width_head=1.65, opacity=0.86,
            )
        )
        panel3 = to_uint8(drawing.composited([bg_layer, p3_field, gluon_band, *static_layers, *p3_strokes]))

        yield np.concatenate((panel1, divider, panel2, divider, panel3), axis=1)


# --- shared-style 2x2 quantitative diagnostic chart -----------------------------------
def _draw_spectrum(
    ax_spec, spectrum_bl: core.Scalar, spectrum_i3l: core.Scalar, spectrum_i3r: core.Scalar, spectrum_q: core.Scalar,
    max_invariant_residual: core.Scalar, dim_sm: int, sin2_theta_w: core.Scalar, z6_error: core.Scalar,
    max_bh_residual: core.Scalar,
) -> None:
    """Draws the sixteen fermions of a generation by two of their charges, with the lines of equal electric charge."""
    # Top-left: Complete 16-fermion generation (B - L, I_3, Q) spectrum & exact commutators.
    bl = scalar_array(spectrum_bl)
    i3 = scalar_array(spectrum_i3l) + scalar_array(spectrum_i3r)

    bl_line = np.linspace(-1.28, 0.72, 60)
    for q_ref, q_label, x_lbl, dy_lbl in (
        (2.0 / 3.0, r"$Q = +\frac{2}{3}$", -0.32, 0.04),
        (0.0, r"$Q = 0$", -0.38, 0.04),
        (-1.0 / 3.0, r"$Q = -\frac{1}{3}$", -0.38, 0.04),
        (-1.0, r"$Q = -1$", -0.50, 0.04),
    ):
        ax_spec.plot(bl_line, q_ref - 0.5 * bl_line, color="#cbd5e1", ls="--", lw=charts.FRAME_WIDTH, zorder=1)
        ax_spec.text(x_lbl, q_ref - 0.5 * x_lbl + dy_lbl, q_label, color="#64748b", fontsize=9, ha="center")

    offsets_l = np.array([-0.04, -0.04, -0.09, -0.04, 0.01, -0.09, -0.04, 0.01])
    offsets_r = offsets_l + 0.14
    col_l = ["#475569", "#0891b2", "#dc2626", "#059669", "#2563eb", "#d97706", "#16a34a", "#3b82f6"]
    for idx in range(8):
        ax_spec.scatter(bl[idx] + offsets_l[idx], i3[idx], s=36, color=col_l[idx], zorder=3)
        ax_spec.scatter(bl[idx + 8] + offsets_r[idx], i3[idx + 8], s=36, facecolors="white",
                        edgecolors=col_l[idx], linewidths=1.3, zorder=3)

    ax_spec.text(-0.96, 0.65, r"$\nu_{L,R}$", ha="center", color="#334155")
    ax_spec.text(-0.96, -0.34, r"$e_{L,R}$", ha="center", color="#0e7490")
    ax_spec.text(0.36, 0.65, r"$u_{rgb;L,R}$", ha="center", color="#b91c1c")
    ax_spec.text(0.36, -0.34, r"$d_{rgb;L,R}$", ha="center", color="#b45309")

    max_alg = max(float(scalar_array(max_invariant_residual)), float(scalar_array(max_bh_residual)))
    sin2_val = float(scalar_array(sin2_theta_w))
    z6_val = float(scalar_array(z6_error))
    inv_text = (
        f"16+16 ($F+F^*$): $L$ filled, $R$ open; $\\max\\,\\mathrm{{res}}={max_alg:.1e}$\n"
        f"$\\mathrm{{su}}(5)\\cap\\mathrm{{PS}}={dim_sm}\\mathrm{{D}}$, "
        f"$\\sin^2\\theta_W={sin2_val:.3f}$, $|Z_6-1|={z6_val:.1e}$"
    )
    ax_spec.text(
        -1.24, -1.16, inv_text, fontsize=7.9, va="bottom", ha="left", color="#1e293b",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "lw": 0.8},
    )
    ax_spec.set_xlim(-1.28, 0.72)
    ax_spec.set_ylim(-1.22, 1.04)
    ax_spec.set_xticks([-1.0, 0.0, 1.0 / 3.0])
    ax_spec.set_xticklabels([r"$-1$", r"$0$", r"$+\frac{1}{3}$"])
    ax_spec.set_yticks([-0.5, 0.0, 0.5])
    ax_spec.set_yticklabels([r"$-\frac{1}{2}$", r"$0$", r"$+\frac{1}{2}$"])
    ax_spec.set_xlabel(r"$B - L$")
    ax_spec.set_ylabel(r"$I_{3L} + I_{3R}$")
    ax_spec.spines["top"].set_visible(False)
    ax_spec.spines["right"].set_visible(False)


def _draw_fan(ax_fan, launch_point: core.Point, fan_paths: tuple, fan_kappas: tuple) -> None:
    """Draws the paths of four fermions through the magnet over the arcs their charges give."""
    # Top-right: Measured spectrometer arcs & exact +2/3 : 0 : -1/3 : -1 Lorentz ratios.
    launch_xy = points_xy(launch_point)
    electron_curvature = abs(float(scalar_array(fan_kappas[3])))
    arc_styles = (
        (r"$u_r$ ($+\frac{2}{3}$)", 2.0 / 3.0, "#dc2626"),
        (r"$\nu$ ($0$)", 0.0, "#475569"),
        (r"$d_r$ ($-\frac{1}{3}$)", -1.0 / 3.0, "#d97706"),
        (r"$e^-$ ($-1$)", -1.0, "#0891b2"),
    )
    ax_fan.axhline(0.0, color="#e2e8f0", lw=charts.FRAME_WIDTH, zorder=1)
    max_x_fan = 0.0
    for idx, (label, q_exact, colour) in enumerate(arc_styles):
        path = fan_paths[idx]
        xy = points_xy(path)
        max_x_fan = max(max_x_fan, float(np.max(xy[:, 0])))
        kap_meas = float(scalar_array(fan_kappas[idx]))
        ratio_str = f"{kap_meas / electron_curvature:+.2f}" if idx != 1 else "0.00"
        ax_fan.plot(xy[:, 0], xy[:, 1], color=colour, lw=charts.LINE_WIDTH * 1.15,
                    label=f"{label}: {ratio_str}")
        s_max = float(scalar_array((path[-1] - launch_point).antinorm())) * 1.04
        s_grid = np.linspace(0.0, s_max, 80)
        k_ref = q_exact * electron_curvature
        if abs(k_ref) < 1e-12:
            arc_points = launch_point + s_grid * horizontal                   # [...] Point-
        else:
            radius = 1.0 / k_ref
            arc_rotors = (core.smv.xy * (-0.5 * s_grid * k_ref)).exp()        # [...] Even+
            arc_points = (launch_point + radius * vertical) + (arc_rotors >> (-radius * vertical))   # [...] Point-
        ref_xy = points_xy(arc_points)
        ax_fan.plot(ref_xy[:, 0], ref_xy[:, 1], color=colour, ls=":", lw=charts.LINE_WIDTH, alpha=0.68)

    ax_fan.set_xlim(launch_xy[0] - 0.3, max_x_fan + 0.5)
    ax_fan.set_ylim(-3.2, 3.6)
    ax_fan.set_xlabel(r"chamber position $x$")
    ax_fan.set_ylabel(r"deflection $y(x)$")
    ax_fan.legend(frameon=False, loc="upper left", fontsize=9.2, handlelength=1.35, labelspacing=0.22)
    ax_fan.spines["top"].set_visible(False)
    ax_fan.spines["right"].set_visible(False)


def _draw_weak(
    ax_weak, launch_point: core.Point, barrier_center_x: float, barrier_width_x: float, weak_dl_path: core.Point, weak_dr_path: core.Point,
    weak_dl_pu: core.SpaceScalar, weak_dl_pd: core.SpaceScalar, weak_dr_pu: core.SpaceScalar,
) -> None:
    """Draws the paths of a left-handed and a right-handed down quark across a weak barrier, with the share of
    each that has become an up quark."""
    # Bottom-left: Chiral W_L barrier trajectory fork & d_rL -> u_rL occupancy.
    launch_xy = points_xy(launch_point)
    dl_xy = points_xy(weak_dl_path)
    dr_xy = points_xy(weak_dr_path)
    pu_dl = scalar_array(weak_dl_pu)
    pu_dr = scalar_array(weak_dr_pu)

    ax_weak.axvspan(barrier_center_x - barrier_width_x, barrier_center_x + barrier_width_x,
                    color="#8b5cf6", alpha=0.14, zorder=0)
    ax_weak.axhline(0.0, color="#e2e8f0", lw=charts.FRAME_WIDTH, zorder=1)
    l1, = ax_weak.plot(dl_xy[:, 0], dl_xy[:, 1], color="#dc2626", lw=charts.LINE_WIDTH * 1.2, label=r"$y(d_{rL})$")
    l2, = ax_weak.plot(dr_xy[:, 0], dr_xy[:, 1], color="#9333ea", ls="--", lw=charts.LINE_WIDTH * 1.1, label=r"$y(d_{rR})$")
    ax_weak.set_xlim(launch_xy[0] - 0.2, max(float(dl_xy[-1, 0]), float(dr_xy[-1, 0])) + 0.4)
    ax_weak.set_ylim(-2.0, 2.0)
    ax_weak.set_xlabel(r"chamber position $x$")
    ax_weak.set_ylabel(r"vertical centroid $y$")
    ax_weak.spines["top"].set_visible(False)

    ax_weak_p = ax_weak.twinx()
    l3, = ax_weak_p.plot(dl_xy[:, 0], pu_dl, color="#ea580c", ls=":", lw=charts.LINE_WIDTH * 1.15, label=r"$P(u_{rL})$")
    l4, = ax_weak_p.plot(dr_xy[:, 0], pu_dr, color="#64748b", ls="-.", lw=charts.LINE_WIDTH * 0.9, label=r"$P(u_{rR})=0$")
    ax_weak_p.set_ylim(-0.06, 1.14)
    ax_weak_p.set_yticks([0.0, 0.5, 1.0])
    ax_weak_p.set_ylabel(r"$u$-flavour share")
    ax_weak_p.spines["top"].set_visible(False)
    ax_weak.legend(handles=[l1, l2, l3, l4], frameon=False, loc="upper left", fontsize=8.8,
                   ncol=2, columnspacing=0.65, handlelength=1.35)


def _draw_gluon(
    ax_gluon, launch_point: core.Point, barrier_center_x: float, barrier_width_x: float, gluon_u_path: core.Point, gluon_ctrl_path: core.Point,
    gluon_u_pr: core.SpaceScalar, gluon_u_pg: core.SpaceScalar, gluon_e_pe: core.SpaceScalar, symp_drift: core.Scalar,
) -> None:
    """Draws the path of an up quark across a gluon barrier over its free magnetic path, with the shares of its
    colours and of an electron beside it."""
    # Bottom-right: G_rg colour rotation (u_r -> u_g), trajectory lock, and symplectic drift.
    launch_xy = points_xy(launch_point)
    ug_xy = points_xy(gluon_u_path)
    uc_xy = points_xy(gluon_ctrl_path)
    pr = scalar_array(gluon_u_pr)
    pg = scalar_array(gluon_u_pg)
    pe = scalar_array(gluon_e_pe)
    dy_lock = np.abs(ug_xy[:, 1] - uc_xy[:, 1])
    drift_val = float(scalar_array(symp_drift))

    ax_gluon.axvspan(barrier_center_x - barrier_width_x, barrier_center_x + barrier_width_x,
                     color="#14b8a6", alpha=0.14, zorder=0)
    g1, = ax_gluon.plot(ug_xy[:, 0], pr, color="#dc2626", lw=charts.LINE_WIDTH * 1.15, label=r"$P(u_r)$")
    g2, = ax_gluon.plot(ug_xy[:, 0], pg, color="#059669", lw=charts.LINE_WIDTH * 1.15, label=r"$P(u_g)$")
    g3, = ax_gluon.plot(ug_xy[:, 0], pe, color="#0891b2", ls="--", lw=charts.LINE_WIDTH, label=r"$P(e)=1$")
    ax_gluon.set_xlim(launch_xy[0] - 0.2, float(ug_xy[-1, 0]) + 0.4)
    ax_gluon.set_ylim(-0.06, 1.14)
    ax_gluon.set_yticks([0.0, 0.5, 1.0])
    ax_gluon.set_xlabel(r"chamber position $x$")
    ax_gluon.set_ylabel(r"species / colour share")
    ax_gluon.spines["top"].set_visible(False)

    ax_lock = ax_gluon.twinx()
    g4, = ax_lock.plot(ug_xy[:, 0], dy_lock, color="#334155", ls=":", lw=charts.LINE_WIDTH * 1.15,
                       label=r"$|\Delta y_{\mathrm{gluon}}|$")
    lock_top = max(float(np.max(dy_lock)) * 4.0, 0.10)
    ax_lock.set_ylim(-0.004, lock_top)
    ax_lock.set_ylabel(r"$|y_{\mathrm{gluon}} - y_{\mathrm{ctrl}}|$")
    ax_lock.spines["top"].set_visible(False)
    ax_gluon.text(
        float(ug_xy[-1, 0]) + 0.25, 0.44, f"symp. drift\n{drift_val:.1e}",
        ha="right", va="center", fontsize=8.5, color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "lw": 0.8},
    )
    ax_gluon.legend(handles=[g1, g2, g3, g4], frameon=False, loc="center left",
                    bbox_to_anchor=(0.0, 0.52), fontsize=8.8, handlelength=1.35, labelspacing=0.22)


@charts.style()
def spectrum_figure(
    spectrum_bl: core.Scalar, spectrum_i3l: core.Scalar, spectrum_i3r: core.Scalar, spectrum_q: core.Scalar,
    max_invariant_residual: core.Scalar, dim_sm: int, sin2_theta_w: core.Scalar, z6_error: core.Scalar,
    max_bh_residual: core.Scalar,
) -> Figure:
    """Draws the sixteen fermions of a generation by two of their charges."""
    fig, ax_spec = charts.subplots(390, 270, layout="constrained")
    _draw_spectrum(ax_spec, spectrum_bl, spectrum_i3l, spectrum_i3r, spectrum_q, max_invariant_residual, dim_sm, sin2_theta_w, z6_error, max_bh_residual)
    return fig


@charts.style()
def paths_figure(
    launch_point: core.Point, fan_paths: tuple, fan_kappas: tuple, barrier_center_x: float, barrier_width_x: float,
    weak_dl_path: core.Point, weak_dr_path: core.Point, weak_dl_pu: core.SpaceScalar, weak_dl_pd: core.SpaceScalar,
    weak_dr_pu: core.SpaceScalar, gluon_u_path: core.Point, gluon_ctrl_path: core.Point, gluon_u_pr: core.SpaceScalar,
    gluon_u_pg: core.SpaceScalar, gluon_e_pe: core.SpaceScalar, symp_drift: core.Scalar,
) -> Figure:
    """Draws the paths of four fermions through the magnet, of two down quarks across a weak barrier, and of an up
    quark across a gluon barrier."""
    fig, (ax_fan, ax_weak, ax_gluon) = charts.subplots(800, 260, ncols=3, layout="constrained")
    _draw_fan(ax_fan, launch_point, fan_paths, fan_kappas)
    _draw_weak(ax_weak, launch_point, barrier_center_x, barrier_width_x, weak_dl_path, weak_dr_path, weak_dl_pu, weak_dl_pd, weak_dr_pu)
    _draw_gluon(ax_gluon, launch_point, barrier_center_x, barrier_width_x, gluon_u_path, gluon_ctrl_path, gluon_u_pr, gluon_u_pg, gluon_e_pe, symp_drift)
    return fig


@charts.style()
def diagnostics_figure(
    spectrum_bl: core.Scalar,
    spectrum_i3l: core.Scalar,
    spectrum_i3r: core.Scalar,
    spectrum_q: core.Scalar,
    max_invariant_residual: core.Scalar,
    launch_point: core.Point,
    fan_paths: tuple[core.Point, core.Point, core.Point, core.Point],
    fan_kappas: tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar],
    barrier_center_x: float,
    barrier_width_x: float,
    weak_dl_path: core.Point,
    weak_dr_path: core.Point,
    weak_dl_pu: core.SpaceScalar,
    weak_dl_pd: core.SpaceScalar,
    weak_dr_pu: core.SpaceScalar,
    gluon_u_path: core.Point,
    gluon_ctrl_path: core.Point,
    gluon_u_pr: core.SpaceScalar,
    gluon_u_pg: core.SpaceScalar,
    gluon_e_pe: core.SpaceScalar,
    symp_drift: core.Scalar,
    dim_sm: int,
    sin2_theta_w: core.Scalar,
    z6_error: core.Scalar,
    max_bh_residual: core.Scalar,
) -> Figure:
    """Draws a four-panel shared-style verification chart (`780 x 540`) covering the generation charge spectrum
    and internal rotation invariants, measured magnetic trajectories, chiral weak-barrier flavour conversion,
    and gluon colour rotation alongside symplectic drift."""
    fig, axes = charts.subplots(780, 540, nrows=2, ncols=2, layout="constrained")
    ax_spec, ax_fan = axes[0, 0], axes[0, 1]
    ax_weak, ax_gluon = axes[1, 0], axes[1, 1]

    _draw_spectrum(ax_spec, spectrum_bl, spectrum_i3l, spectrum_i3r, spectrum_q, max_invariant_residual, dim_sm, sin2_theta_w, z6_error, max_bh_residual)
    _draw_fan(ax_fan, launch_point, fan_paths, fan_kappas)
    _draw_weak(ax_weak, launch_point, barrier_center_x, barrier_width_x, weak_dl_path, weak_dr_path, weak_dl_pu, weak_dl_pd, weak_dr_pu)
    _draw_gluon(ax_gluon, launch_point, barrier_center_x, barrier_width_x, gluon_u_path, gluon_ctrl_path, gluon_u_pr, gluon_u_pg, gluon_e_pe, symp_drift)
    return fig


# --- 14x14 bivector atlas of Cl(13, 1) ------------------------------------------------
def active_bivector_footprint() -> BivectorFootprint:
    """Exact 14x14 boolean masks for spacetime, weak, gluon, baryon-minus-lepton, and electric-charge planes
    computed by pairing `core`'s fourteen-dimensional bivectors against all ninety-one basis planes."""
    mv = core.mv
    basis = (mv.x, mv.y, mv.z, mv.t, mv.s, mv.a, mv.d, mv.e, mv.r, mv.g, mv.b, mv.u, mv.v, mv.w)
    families = (
        stack((mv.xy, mv.yz, mv.zx, mv.xt, mv.yt, mv.zt)),
        stack((core.weak_isospin_left, core.weak_ladder, core.weak_ladder_phase)),
        core.gluons,
        core.baryon_minus_lepton[None],
        core.electric_charge[None],
    )
    masks = tuple(np.zeros((14, 14), dtype=bool) for _ in families)
    for i in range(14):
        for j in range(i + 1, 14):
            plane = basis[i] ^ basis[j]                                       # [] Bivector+
            for mask, gens in zip(masks, families):
                if float(scalar_array(gens.scalar_product(~plane).abs().max())) > 1e-12:
                    mask[i, j] = True
                    mask[j, i] = True
    return BivectorFootprint(*masks)


def draw_bracket(ax, p0: float, p1: float, level: float, tick: float, horizontal_axis: bool, colour: str) -> None:
    """Draws a crisp square bracket spanning `[p0, p1]` at coordinate `level`."""
    if horizontal_axis:
        ax.plot([p0, p0, p1, p1], [level - tick, level, level, level - tick], color=colour, lw=1.2, clip_on=False)
    else:
        ax.plot([level + tick, level, level, level + tick], [p0, p0, p1, p1], color=colour, lw=1.2, clip_on=False)


@charts.style()
def bivector_atlas_figure() -> Figure:
    """Draws the 14x14 bivector atlas (`800 x 670`, `91 = 6 + 45 + 40`), pairing the sector block architecture in
    the upper triangle with the active force and spacetime footprint computed from `core` in the lower triangle
    and the six distinct internal and spacetime planes along the bottom band."""
    fig, ax = charts.subplots(800, 670)
    ax.set_position([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 800.0)
    ax.set_ylim(0.0, 670.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    basis_labels = ("x", "y", "z", "t", "s", "a", "d", "e", "r", "g", "b", "u", "v", "w")
    sector_ink = ("#1d4ed8",) * 4 + ("#6d28d9",) * 4 + ("#0f766e",) * 6
    masks = active_bivector_footprint()

    # Header bar.
    ax.text(18, 651, "14×14 Bivector Atlas of Cl(13, 1)", fontsize=11.5, fontweight="bold",
            color="#0f172a", va="center", ha="left")
    ax.text(784, 651, "91 planes = 6 spacetime + 45 internal + 40 mixed", fontsize=8.4,
            color="#475569", va="center", ha="right")

    # Matrix anchor: 14 x 14 cells of 34 px = 476 x 476 px.
    cell = 34.0
    x0, y0 = 76.0, 114.0
    size = 14.0 * cell
    x1, y1 = x0 + size, y0 + size

    # Fill all 14x14 cells (upper architecture, diagonal separator, lower live footprint).
    for i in range(14):
        for j in range(14):
            cx, cy = x0 + j * cell, y1 - (i + 1) * cell
            if i == j:
                fill, edge = "#e2e8f0", "#cbd5e1"
            elif i < j:
                if i < 4 and j < 4:
                    fill, edge = "#dbeafe", "#bfdbfe"
                elif 4 <= i < 8 and 4 <= j < 8:
                    fill, edge = "#ede9fe", "#ddd6fe"
                elif i >= 8 and j >= 8:
                    fill, edge = "#ccfbf1", "#99f6e4"
                elif 4 <= i < 8 and j >= 8:
                    fill, edge = "#ffe4e6", "#fecdd3"
                elif i < 4 and j == 4:
                    fill, edge = "#fef3c7", "#fde68a"
                elif i < 4 and 5 <= j < 8:
                    fill, edge = "#f3e8ff", "#e9d5ff"
                else:
                    fill, edge = "#e2e8f0", "#cbd5e1"
            else:
                if masks.lorentz[i, j]:
                    fill, edge = "#3b82f6", "#2563eb"
                elif masks.weak_l[i, j]:
                    fill, edge = "#8b5cf6", "#7c3aed"
                elif masks.b_minus_l[i, j]:
                    fill, edge = "#0f766e", "#115e59"
                elif masks.gluons[i, j]:
                    fill, edge = "#2dd4bf", "#14b8a6"
                else:
                    fill, edge = "#f8fafc", "#e2e8f0"

            ax.add_patch(Rectangle((cx, cy), cell, cell, facecolor=fill, edgecolor=edge, lw=0.65, zorder=2))

            if i > j:
                mx, my = cx + 0.5 * cell, cy + 0.5 * cell
                if masks.b_minus_l[i, j]:
                    ax.plot(mx, my, marker="o", ms=12.5, mfc="none", mec="#99f6e4", mew=1.35, zorder=5)
                if masks.photon_q[i, j]:
                    ax.add_patch(Rectangle(
                        (cx + 1.4, cy + 1.4), cell - 2.8, cell - 2.8,
                        facecolor="none", edgecolor="#f59e0b", lw=2.3, zorder=6,
                    ))
                    ax.plot(mx, my, marker="*", ms=10.5, mfc="#fde047", mec="#78350f", mew=0.9, zorder=7)

    # Sector dividers across full matrix and sub-block rules inside the upper 4x10 mixed block.
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor="none", edgecolor="#334155", lw=1.4, zorder=8))
    for split in (4, 8):
        sx = x0 + split * cell
        sy = y1 - split * cell
        ax.plot([sx, sx], [y0, y1], color="#334155", lw=1.35, zorder=8)
        ax.plot([x0, x1], [sy, sy], color="#334155", lw=1.35, zorder=8)
    for mixed_split in (5, 8):
        sx = x0 + mixed_split * cell
        ax.plot([sx, sx], [y1 - 4 * cell, y1], color="#64748b", lw=1.0, ls="--", zorder=8)
    ax.plot([x0, x1], [y1, y0], color="#64748b", lw=1.1, zorder=8)

    for idx, ch in enumerate(basis_labels):
        ax.text(x0 + (idx + 0.5) * cell, y1 + 9.0, ch, fontsize=8.6, fontweight="bold",
                color=sector_ink[idx], ha="center", va="center")
        ax.text(x0 - 10.0, y1 - (idx + 0.5) * cell, ch, fontsize=8.6, fontweight="bold",
                color=sector_ink[idx], ha="right", va="center")

    sector_spans = (
        (0, 4, "Spacetime 4D", "#1d4ed8"),
        (4, 8, "Mass / Weak 4D", "#6d28d9"),
        (8, 14, "Colour / Lepton 6D", "#0f766e"),
    )
    for start, end, title, col in sector_spans:
        p0_x, p1_x = x0 + start * cell + 3.0, x0 + end * cell - 3.0
        draw_bracket(ax, p0_x, p1_x, y1 + 22.0, 4.0, True, col)
        ax.text(0.5 * (p0_x + p1_x), y1 + 31.0, title, fontsize=8.0, fontweight="bold",
                color=col, ha="center", va="center")
        p0_y, p1_y = y1 - end * cell + 3.0, y1 - start * cell - 3.0
        draw_bracket(ax, p0_y, p1_y, x0 - 30.0, 4.0, False, col)
        ax.text(x0 - 44.0, 0.5 * (p0_y + p1_y), title, fontsize=8.0, fontweight="bold",
                color=col, ha="center", va="center", rotation=90)

    # Upper-triangle block labels.
    ax.text(x0 + 2.52 * cell, y1 - 0.80 * cell, "Spin(3,1) (6)\nspin · boosts",
            fontsize=7.1, fontweight="bold", color="#1e3a8a", ha="center", va="center", linespacing=1.22, zorder=9)
    ax.text(x0 + 6.50 * cell, y1 - 4.78 * cell, "Spin(4) (6)\n" + r"$\mathrm{SU}(2)_L\!\times\!\mathrm{SU}(2)_R$",
            fontsize=6.8, fontweight="bold", color="#4c1d95", ha="center", va="center", linespacing=1.20, zorder=9)
    ax.text(x0 + 12.00 * cell, y1 - 9.45 * cell, "Spin(6) = SU(4) (15)\n8 gluons · B−L · 6 PS",
            fontsize=7.0, fontweight="bold", color="#115e59", ha="center", va="center", linespacing=1.25, zorder=9)
    ax.text(x0 + 11.0 * cell, y1 - 6.0 * cell,
            "Weak × Colour  (24)\n12 SU(5) X, Y  (proton decay)\n12 Spin(10) X′, Y′",
            fontsize=7.6, fontweight="bold", color="#881337", ha="center", va="center", linespacing=1.35, zorder=9)
    ax.text(x0 + 4.5 * cell, y1 - 2.0 * cell, "s (4): mass &\ncompact s+",
            fontsize=6.8, fontweight="bold", color="#92400e", ha="center", va="center",
            rotation=90, linespacing=1.12, zorder=9)
    ax.text(x0 + 6.5 * cell, y1 - 2.0 * cell, "a, d, e  (12)\nHiggs D(mass)\nW, Z masses",
            fontsize=7.2, fontweight="bold", color="#581c87", ha="center", va="center", linespacing=1.32, zorder=9)
    ax.text(x0 + 11.0 * cell, y1 - 2.0 * cell,
            "Spacetime × Colour  (24)\nr, g, b, u, v, w\nColeman–Mandula boundary",
            fontsize=7.6, fontweight="bold", color="#334155", ha="center", va="center", linespacing=1.35, zorder=9)

    # Right sidebar: upper summary card and lower live-footprint key.
    sx0, sw = 570.0, 214.0
    ax.add_patch(FancyBboxPatch(
        (sx0, 388.0), sw, 202.0, boxstyle="round,pad=0.0,rounding_size=7.0",
        facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.0, zorder=2,
    ))
    ax.text(sx0 + 10, 574.0, "Upper: Block Architecture", fontsize=8.4, fontweight="bold",
            color="#0f172a", va="center", ha="left")
    upper_rows = (
        ("#dbeafe", "#2563eb", "Spacetime (6)", "xy,yz,zx spin · xt,yt,zt boosts"),
        ("#ede9fe", "#7c3aed", "Mass / Weak (6)", r"$\mathrm{SU}(2)_L \times \mathrm{SU}(2)_R$ & Skyrmions"),
        ("#ccfbf1", "#0d9488", "Colour / Lepton (15)", "8 gluons · B−L · 6 PS"),
        ("#ffe4e6", "#e11d48", "Weak × Colour (24)", "12 SU(5) X,Y · 12 Spin(10)"),
        ("#fef3c7", "#d97706", "Mixed ST × Int (40)", "4 s · 12 a,d,e · 24 colour"),
    )
    for idx, (fc, ec, heading, sub) in enumerate(upper_rows):
        ry = 547.0 - idx * 35.0
        ax.add_patch(Rectangle((sx0 + 10, ry - 6.0), 12.0, 12.0, facecolor=fc, edgecolor=ec, lw=1.1, zorder=4))
        ax.text(sx0 + 28, ry + 3.0, heading, fontsize=7.6, fontweight="bold", color="#0f172a", va="center")
        ax.text(sx0 + 28, ry - 9.0, sub, fontsize=6.9, color="#475569", va="center")

    ax.add_patch(FancyBboxPatch(
        (sx0, 114.0), sw, 260.0, boxstyle="round,pad=0.0,rounding_size=7.0",
        facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.0, zorder=2,
    ))
    ax.text(sx0 + 10, 359.0, "Lower: Active Footprint", fontsize=8.4, fontweight="bold",
            color="#0f172a", va="center", ha="left")
    ax.text(sx0 + 10, 345.0, "computed from 14D bivectors", fontsize=7.0,
            color="#64748b", va="center", ha="left")

    lower_rows = (
        ("#3b82f6", "#2563eb", False, False, "Lorentz Spin(3,1)  (6)", "xy, yz, zx, xt, yt, zt"),
        ("#8b5cf6", "#7c3aed", False, False, r"Weak $\mathrm{su}(2)_L$  (6)", "sa, de, sd, ae, se, ad"),
        ("#2dd4bf", "#14b8a6", False, False, r"Gluons $\mathrm{su}(3)_C$  (15)", "all 15 pairs in r..w"),
        ("#0f766e", "#115e59", True, False, "Gluons + B−L  (3)", "ru, gv, bw diagonal"),
        ("#fef3c7", "#f59e0b", False, True, "Photon Q  (4 planes)", "½ de − ⅙(ru+gv+bw)"),
    )
    for idx, (fc, ec, has_ring, has_star, heading, sub) in enumerate(lower_rows):
        ry = 319.0 - idx * 38.0
        ax.add_patch(Rectangle(
            (sx0 + 10, ry - 7.5), 15.0, 15.0,
            facecolor=fc, edgecolor=ec, lw=2.0 if has_star else 1.1, zorder=4,
        ))
        if has_ring:
            ax.plot(sx0 + 17.5, ry, marker="o", ms=7.2, mfc="none", mec="#99f6e4", mew=1.2, zorder=5)
        if has_star:
            ax.plot(sx0 + 17.5, ry, marker="*", ms=8.5, mfc="#fde047", mec="#78350f", mew=0.8, zorder=6)
        ax.text(sx0 + 32, ry + 4.0, heading, fontsize=7.6, fontweight="bold", color="#0f172a", va="center")
        ax.text(sx0 + 32, ry - 9.0, sub, fontsize=7.0, color="#475569", va="center")
    ax.text(sx0 + 0.5 * sw, 132.0, "Q straddles Weak (de) &\nColour (ru, gv, bw)",
            fontsize=7.0, fontweight="bold", color="#b45309", va="center", ha="center", linespacing=1.22)

    # Bottom panel: six distinct square roots of -1 in Cl(13, 1).
    ax.add_patch(FancyBboxPatch(
        (18.0, 12.0), 766.0, 88.0, boxstyle="round,pad=0.0,rounding_size=7.0",
        facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.0, zorder=2,
    ))
    ax.text(28.0, 86.0, "Six distinct square roots of −1 in Cl(13, 1)",
            fontsize=8.3, fontweight="bold", color="#0f172a", va="center", ha="left")

    roots = (
        ("t", "leapfrog & Lorentzian time", "#dbeafe", "#2563eb", "#1e3a8a"),
        ("xy, yz, zx", "3D spatial spin planes", "#dbeafe", "#2563eb", "#1e3a8a"),
        ("xyzt", "EM duality & chirality", "#e2e8f0", "#475569", "#1e293b"),
        ("sa / Q", "photon & Dirac phase", "#fef3c7", "#d97706", "#92400e"),
        ("sd − ae", r"chiral weak isospin ($W_L$)", "#ede9fe", "#7c3aed", "#4c1d95"),
        ("rg + uv", "colour rotation (gluons)", "#ccfbf1", "#0d9488", "#115e59"),
    )
    pill_w, pill_h = 242.0, 26.0
    for idx, (sym, desc, fc, ec, ink) in enumerate(roots):
        col_i = idx % 3
        row_i = idx // 3
        px = 28.0 + col_i * 252.0
        py = 47.0 - row_i * 30.0
        ax.add_patch(FancyBboxPatch(
            (px, py), pill_w, pill_h, boxstyle="round,pad=0.0,rounding_size=5.0",
            facecolor="#ffffff", edgecolor="#e2e8f0", lw=0.9, zorder=3,
        ))
        ax.add_patch(FancyBboxPatch(
            (px + 3.0, py + 3.0), 66.0, pill_h - 6.0, boxstyle="round,pad=0.0,rounding_size=4.0",
            facecolor=fc, edgecolor=ec, lw=0.9, zorder=4,
        ))
        ax.text(px + 36.0, py + 0.5 * pill_h, sym, fontsize=7.6, fontweight="bold",
                color=ink, ha="center", va="center", zorder=5)
        ax.text(px + 77.0, py + 0.5 * pill_h, desc, fontsize=7.5,
                color="#334155", ha="left", va="center", zorder=5)

    return fig


# --- two-panel architectural map ------------------------------------------------------
def ellipse_overlap_polygon(
    c1: tuple[float, float],
    c2: tuple[float, float],
    rx: float,
    ry: float,
    n_points: int = 160,
) -> np.ndarray:
    """Closed polygon bounding the intersection lens of two identical horizontal ellipses via planar rotors."""
    dx = 0.5 * (c2[0] - c1[0])
    ratio = float(np.clip(dx / rx, -1.0, 1.0))
    # Bivector half-turn from +x to the upper intersection ray on the unit circle.
    edge_plane = ratio * core.smv.x + np.sqrt(max(1.0 - ratio**2, 0.0)) * core.smv.y   # [] Vector+
    half_turn = -0.5 * (core.smv.x * edge_plane).log()                        # [] Bivector+
    t_grid = np.linspace(-1.0, 1.0, n_points)
    unit_right = points_xy((t_grid * half_turn).exp() >> horizontal)          # [n_points, 2]
    arc_right = np.column_stack((c1[0] + rx * unit_right[:, 0], c1[1] + ry * unit_right[:, 1]))
    arc_left = np.column_stack((c2[0] - rx * unit_right[:, 0], c2[1] - ry * unit_right[:, 1]))
    return np.vstack((arc_right, arc_left))


@charts.style()
def sectors_and_slices_figure() -> Figure:
    """Draws a two-panel architectural map (`800 x 490`) uniting the forty-five internal bivector intersection
    (`45 = 12 + 12 + 9 + 12`), computed from `core.baez_huerta_intersection()`, with the fourteen-dimensional
    active slice ladder and three joined crossings."""
    intersection = core.baez_huerta_intersection()
    dim_su5, dim_ps, dim_sm = intersection.dim_su5, intersection.dim_ps, intersection.dim_sm
    dim_su5_only = dim_su5 - dim_sm
    dim_ps_only = dim_ps - dim_sm
    dim_spin10_only = 45 - dim_sm - dim_su5_only - dim_ps_only

    fig, ax = charts.subplots(800, 490)
    ax.set_position([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 800.0)
    ax.set_ylim(0.0, 490.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Left panel: Internal 10D Spin(10) | Baez-Huerta Intersection (45 planes).
    lx0, lw = 14.0, 362.0
    ax.text(lx0, 472.0, "Internal 10D Spin(10): 45 Bivectors",
            fontsize=10.3, fontweight="bold", color="#0f172a", va="center", ha="left")

    ax.add_patch(FancyBboxPatch(
        (lx0, 84.0), lw, 372.0, boxstyle="round,pad=0.0,rounding_size=9.0",
        facecolor="#f8fafc", edgecolor="#64748b", lw=1.35, zorder=1,
    ))
    ax.text(lx0 + 12.0, 439.0, "Spin(10) · 45 planes", fontsize=8.4, fontweight="bold",
            color="#334155", va="center", ha="left")
    ax.add_patch(FancyBboxPatch(
        (lx0 + 216.0, 427.0), 134.0, 22.0, boxstyle="round,pad=0.0,rounding_size=5.0",
        facecolor="#e2e8f0", edgecolor="#94a3b8", lw=0.9, zorder=2,
    ))
    ax.text(lx0 + 283.0, 438.0, f"{dim_spin10_only} Spin(10) X′, Y′", fontsize=7.6, fontweight="bold",
            color="#334155", va="center", ha="center", zorder=3)

    c1, c2 = (lx0 + 125.0, 248.0), (lx0 + 237.0, 248.0)
    rx, ry = 110.0, 100.0
    ax.text(lx0 + 96.0, 396.0, f"SU(5)  ({dim_su5})", fontsize=8.8, fontweight="bold",
            color="#be123c", ha="center", va="center")
    ax.text(lx0 + 96.0, 379.0, "stab. Ω = −sa+de+ru+gv+bw", fontsize=7.0,
            color="#9f1239", ha="center", va="center")
    ax.text(lx0 + 266.0, 396.0, f"Pati–Salam  ({dim_ps})", fontsize=8.8, fontweight="bold",
            color="#0f766e", ha="center", va="center")
    ax.text(lx0 + 266.0, 379.0, "Spin(4)×Spin(6), stab. sade", fontsize=7.0,
            color="#115e59", ha="center", va="center")

    ax.add_patch(Ellipse(c1, 2 * rx, 2 * ry, facecolor="#ffe4e6", edgecolor="#e11d48", lw=1.6, alpha=0.68, zorder=2))
    ax.add_patch(Ellipse(c2, 2 * rx, 2 * ry, facecolor="#ccfbf1", edgecolor="#0d9488", lw=1.6, alpha=0.68, zorder=2))
    lens = ellipse_overlap_polygon(c1, c2, rx, ry)
    ax.add_patch(Polygon(lens, closed=True, facecolor="#eef2ff", edgecolor="#4338ca", lw=1.8, zorder=4))

    ax.text(lx0 + 67.0, 266.0, f"{dim_su5_only}", fontsize=12.5, fontweight="bold",
            color="#9f1239", ha="center", va="center", zorder=5)
    ax.text(lx0 + 67.0, 236.0, "SU(5) X, Y\nproton decay", fontsize=7.4, fontweight="bold",
            color="#881337", ha="center", va="center", linespacing=1.3, zorder=5)

    ax.text(lx0 + 181.0, 303.0, r"$G_{\mathrm{SM}} / Z_6$", fontsize=9.2, fontweight="bold",
            color="#312e81", ha="center", va="center", zorder=5)
    ax.text(lx0 + 181.0, 285.0, f"{dim_sm} planes", fontsize=8.4, fontweight="bold",
            color="#4338ca", ha="center", va="center", zorder=5)
    ax.text(lx0 + 181.0, 256.0, "8 gluons\n" + r"$3\,W_L \cdot 1\,Y$", fontsize=7.6, fontweight="bold",
            color="#1e1b4b", ha="center", va="center", linespacing=1.30, zorder=5)
    ax.text(lx0 + 181.0, 221.0, r"$\sin^2\theta_W = 3/8$" + "\n→ Z, photon Q",
            fontsize=7.2, fontweight="bold", color="#b45309", ha="center", va="center", linespacing=1.26, zorder=5)

    ax.text(lx0 + 295.0, 268.0, f"{dim_ps_only}", fontsize=12.5, fontweight="bold",
            color="#115e59", ha="center", va="center", zorder=5)
    ax.text(lx0 + 295.0, 233.0, r"$\Omega,\ 2\,W_R$" + "\n6 PS\nleptoquarks", fontsize=7.3, fontweight="bold",
            color="#134e4a", ha="center", va="center", linespacing=1.28, zorder=5)

    ax.add_patch(FancyBboxPatch(
        (lx0 + 22.0, 96.0), lw - 44.0, 26.0, boxstyle="round,pad=0.0,rounding_size=5.0",
        facecolor="#ffffff", edgecolor="#cbd5e1", lw=0.9, zorder=3,
    ))
    ax.text(lx0 + 0.5 * lw, 109.0,
            f"{dim_sm} (SM) + {dim_su5_only} (SU(5)) + {dim_ps_only} (PS) + {dim_spin10_only} (Spin(10)) = 45",
            fontsize=7.5, fontweight="bold", color="#334155", ha="center", va="center", zorder=4)

    ax.add_patch(FancyBboxPatch(
        (lx0, 14.0), lw, 58.0, boxstyle="round,pad=0.0,rounding_size=7.0",
        facecolor="#f5f3ff", edgecolor="#7c3aed", lw=1.15, zorder=2,
    ))
    ax.text(lx0 + 11.0, 52.0, "Higgs vector s: neutral d-bit toggle",
            fontsize=8.0, fontweight="bold", color="#5b21b6", va="center", ha="left")
    ax.text(lx0 + 11.0, 30.0,
            "Flips Baez–Huerta's Q-neutral plane (−sa) to pair L ↔ R\nwhile commuting identically with Q and all 8 gluons.",
            fontsize=7.2, color="#3b0764", va="center", ha="left", linespacing=1.28)

    # Right panel: 14D Active Slice Ladder and Three Joined-Sector Crossings.
    rx0, rw = 392.0, 394.0
    ax.text(rx0, 472.0, "14D Active Slice Ladder & Joined Crossings",
            fontsize=10.3, fontweight="bold", color="#0f172a", va="center", ha="left")

    ax.add_patch(FancyBboxPatch(
        (rx0, 148.0), rw, 308.0, boxstyle="round,pad=0.0,rounding_size=9.0",
        facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.0, zorder=1,
    ))

    basis = ("x", "y", "z", "t", "s", "a", "d", "e", "r", "g", "b", "u", "v", "w")
    tile_w, tile_h = 20.5, 19.0
    col_x = []
    cur_x = rx0 + 44.0
    for idx in range(14):
        col_x.append(cur_x)
        step = tile_w + 2.4
        if idx in (3, 5, 7):
            step += 4.8
        cur_x += step

    ladder_headers = (
        (0, 3, "Spacetime", "#1d4ed8"),
        (4, 5, "s a", "#6d28d9"),
        (6, 7, "d e", "#9333ea"),
        (8, 13, "Colour / Lepton", "#0f766e"),
    )
    for c_start, c_end, h_label, h_col in ladder_headers:
        hx0, hx1 = col_x[c_start], col_x[c_end] + tile_w
        ax.plot([hx0 + 1.0, hx1 - 1.0], [430.0, 430.0], color=h_col, lw=1.6, zorder=3)
        ax.text(0.5 * (hx0 + hx1), 441.0, h_label, fontsize=7.4, fontweight="bold",
                color=h_col, ha="center", va="center")

    for split_after in (3, 5, 7):
        vx = 0.5 * (col_x[split_after] + tile_w + col_x[split_after + 1])
        ax.plot([vx, vx], [156.0, 426.0], color="#cbd5e1", lw=0.9, ls="--", zorder=2)

    active_colours = (
        ("#2563eb",) * 4
        + ("#7c3aed",) * 2
        + ("#9333ea",) * 2
        + ("#0d9488",) * 6
    )
    slices = (
        ("4D", set(range(0, 4)), "#1d4ed8", "#dbeafe", "Gravity & Vacuum EM  (Q factored out)"),
        ("6D", set(range(0, 6)), "#6d28d9", "#ede9fe", "Electron, Aharonov–Bohm, Two-Way QED, 3D Molecular Orbitals"),
        ("8D", set(range(0, 8)), "#7e22ce", "#f3e8ff", "Skyrmion Nuclei, Neutral Atom, H₂ Molecule, Electroweak Higgs"),
        ("10D", set(range(0, 4)) | set(range(8, 14)), "#0f766e", "#ccfbf1", "Quark Colour SU(3) & Live 3D QCD"),
        ("14D", set(range(0, 14)), "#0f172a", "#e2e8f0", "Full-Generation Spectrometer & GUT Intersections"),
    )
    for r_idx, (dim_tag, active_set, badge_ink, badge_bg, desc) in enumerate(slices):
        ry_tile = 398.0 - r_idx * 53.0
        ax.add_patch(FancyBboxPatch(
            (rx0 + 6.0, ry_tile), 31.0, tile_h, boxstyle="round,pad=0.0,rounding_size=4.5",
            facecolor=badge_bg, edgecolor=badge_ink, lw=1.0, zorder=3,
        ))
        ax.text(rx0 + 21.5, ry_tile + 0.5 * tile_h, dim_tag, fontsize=7.6, fontweight="bold",
                color=badge_ink, ha="center", va="center", zorder=4)

        for c_idx, letter in enumerate(basis):
            tx = col_x[c_idx]
            if c_idx in active_set:
                fc, ec, tc = active_colours[c_idx], active_colours[c_idx], "#ffffff"
            else:
                fc, ec, tc = "#f1f5f9", "#e2e8f0", "#cbd5e1"
            ax.add_patch(FancyBboxPatch(
                (tx, ry_tile), tile_w, tile_h, boxstyle="round,pad=0.0,rounding_size=4.0",
                facecolor=fc, edgecolor=ec, lw=0.8, zorder=3,
            ))
            ax.text(tx + 0.5 * tile_w, ry_tile + 0.5 * tile_h, letter, fontsize=7.6, fontweight="bold",
                    color=tc, ha="center", va="center", zorder=4)

        ax.text(col_x[0], ry_tile - 12.5, desc, fontsize=7.4, color="#334155", va="center", ha="left", zorder=4)

    ax.text(rx0, 134.0, "Three Joined Spacetime × Internal Crossings",
            fontsize=8.5, fontweight="bold", color="#0f172a", va="center", ha="left")
    crossings = (
        ("potential * Q", "Gauge carriers (mixed grade 3)", "#fffbeb", "#f59e0b", "#92400e", 110.0),
        ("spacetime_gradient + mass * s", "Rest mass (spacetime + Higgs s)", "#f5f3ff", "#8b5cf6", "#5b21b6", 198.0),
        ("(xyzt) * (sadergbuvw)", "Spacetime-locked weak chirality", "#f0fdfa", "#14b8a6", "#115e59", 152.0),
    )
    for idx, (expr, role, fc, ec, ink, pill_w) in enumerate(crossings):
        cy = 91.0 - idx * 38.0
        ax.add_patch(FancyBboxPatch(
            (rx0, cy), rw, 31.0, boxstyle="round,pad=0.0,rounding_size=6.0",
            facecolor=fc, edgecolor=ec, lw=1.1, zorder=2,
        ))
        ax.add_patch(FancyBboxPatch(
            (rx0 + 5.0, cy + 4.5), pill_w, 22.0, boxstyle="round,pad=0.0,rounding_size=4.5",
            facecolor="#ffffff", edgecolor=ec, lw=0.85, zorder=3,
        ))
        ax.text(rx0 + 5.0 + 0.5 * pill_w, cy + 15.5, expr, fontsize=7.1, fontweight="bold",
                family="monospace", color=ink, ha="center", va="center", zorder=4)
        ax.text(rx0 + 11.0 + pill_w, cy + 15.5, role, fontsize=7.1, fontweight="bold",
                color="#334155", ha="left", va="center", zorder=4)

    return fig
