"""This module renders three-dimensional spin densities of a hydrogen atom and shared-style physics charts for relativistic fine structure, anomalous Zeeman splitting, and the Paschen–Back crossover.

A state's spin-up and spin-down probability densities, typed `core.Scalar` extensors on a cubic grid about the nucleus, are read at the render boundary, upsampled twice as finely via `numga.render.volumes.upsample`, and traced by `numga.render.volumes.torus` as a cloud with spin-up in cyan and spin-down in coral. The magnetic bivector `B * xy` lies in the plane of the grid's lines along `x` and `y`, and `z` runs up the picture. The grid is a window on one atom, which the tracer closes on itself; the eye stays fixed, and its rays end before reaching the window's own repetitions of the atom. Pictures carry no baked text and are native-pixel `uint8` RGB arrays.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import os
from pathlib import Path

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image

from examples import PLOT_DIR
from examples.standard_model.fine_structure import core
from examples.util import charts
from examples.util.animation import kept
from numga.render import volumes

# Native-pixel divider styling and chart dimensions within the 800 px design column.
panel_gap = 2
gap_rgb = np.array([18, 22, 30], dtype=np.uint8)                              # [3]
physics_chart_size = (780, 540)
scaling_chart_size = (780, 265)

# Colourblind-safe high-contrast palette shared between 3D spin volumes and diagnostic charts.
color_up = "#0891b2"
color_dn = "#ea580c"
color_p32 = "#2563eb"
color_p12 = "#0d9488"
color_m12_hi = "#dc2626"
color_m12_lo = "#d97706"
color_m32 = "#4f46e5"
color_purple = "#7c3aed"
color_ink = "#0f172a"

# Upsampling factor before volume ray-marching.
refinement = 2
# Camera bearing across `x` and elevation from above, distance from the nucleus, ray reach, and half-angle.
azimuth, elevation = np.radians(62.0), np.radians(-24.0)
eye_distance, reach, half_angle = 1.6, 2.6, 0.5
# Cloud visibility floor and optical depth scale.
cloud_floor, cloud_opacity = 0.3, 4.0
# Inks for spin-up (cyan) and spin-down (coral) cloud strengths.
spin_inks = np.array([[0.10, 0.80, 1.00], [1.00, 0.34, 0.10]])                # [2, 3]


# --- plumbing -------------------------------------------------------------------------
def close_figure(figure: Figure) -> None:
    """This helper closes a matplotlib `Figure` to release its canvas buffers."""
    plt.close(figure)


def save_native_rgb(image: np.ndarray, name: str) -> Path:
    """This helper writes a native-pixel `[height, width, 3]` `uint8` RGB image directly to `PLOT_DIR/<name>.png` without resampling and records a numbered copy in `DUMP_DIRS`."""
    path = PLOT_DIR / f"{name}.png"
    if os.environ.get("NUMGA_NO_PLOT_WRITES") == "1":
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8)).save(path)
    return kept(path)


def calibrate_density_scale(
    density_pairs: Iterable[tuple[core.Scalar, core.Scalar]],
    percentile: float,
) -> float:
    """A fixed positive exposure scale is calibrated from active voxels across a sequence of `(rho_up, rho_dn)` scalar density pairs."""
    samples = []
    for rho_up, rho_dn in density_pairs:
        tot = np.asarray(rho_up.to_array(), dtype=np.float32) + np.asarray(rho_dn.to_array(), dtype=np.float32)
        peak = float(tot.max())
        active = tot[tot > 0.03 * peak]
        if active.size > 0:
            samples.append(active)
    if not samples:
        return 1.0
    pooled = np.concatenate(samples, axis=0)
    return max(float(np.percentile(pooled, percentile)), 1e-10)


def render_spin_panel(
    rho_up: core.Scalar,
    rho_dn: core.Scalar,
    rho_scale: float,
    panel_size: tuple[int, int],
    display_half: float,
) -> np.ndarray:
    """A single native `uint8` RGB panel (`[height, width, 3]`) draws the `(rho_up, rho_dn)` densities on a cubic grid of half width `display_half` about the nucleus, reaching full colour strength at `rho_scale`."""
    densities = np.stack((np.asarray(rho_up.to_array()), np.asarray(rho_dn.to_array())), axis=-1)   # [..., ..., ..., 2]
    n_grid = densities.shape[0]
    densities = volumes.upsample(densities, refinement)
    densities = np.maximum(densities, 0.0) / rho_scale
    width, height = panel_size
    # Site `i` of the grid sits `i` spacings along each axis, and the nucleus in the middle of the sites.
    nucleus = volumes.mv.vector(np.full(3, display_half * (1 - 1 / n_grid))).dual()   # [] Point-
    view = volumes.looking(nucleus, eye_distance * display_half, azimuth, elevation, half_angle, reach * display_half, (height, width))
    periods = np.full(3, 2 * display_half)
    look = volumes.Look(spin_inks, exposure=1.0, floor=cloud_floor, opacity=cloud_opacity / display_half)
    spacing = volumes.grid_spacing((n_grid,) * 3, periods, view.reach)
    return volumes.torus(np.sqrt(densities), periods, look, view, volumes.Web(), spacing)


def zeeman_precession_frames(
    weak_pairs: Iterable[tuple[core.Scalar, core.Scalar]],
    strong_pairs: Iterable[tuple[core.Scalar, core.Scalar]],
    rho_scale: float,
    panel_size: tuple[int, int],
    display_half: float,
) -> Iterator[np.ndarray]:
    """Each yielded native `[height, 2 * width + panel_gap, 3]` `uint8` frame contrasts weak-field Zeeman spin-orbit nutation on the left against strong-field Paschen–Back equatorial Larmor rotation on the right from a locked oblique viewpoint."""
    _, height = panel_size
    divider = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)
    for (wu, wd), (su, sd) in zip(weak_pairs, strong_pairs):
        left = render_spin_panel(wu, wd, rho_scale, panel_size, display_half)
        right = render_spin_panel(su, sd, rho_scale, panel_size, display_half)
        yield np.concatenate((left, divider, right), axis=1)


def orbital_portraits_image(
    density_triplets: tuple[
        tuple[core.Scalar, core.Scalar],
        tuple[core.Scalar, core.Scalar],
        tuple[core.Scalar, core.Scalar],
    ],
    panel_size: tuple[int, int],
    display_half: float,
) -> np.ndarray:
    """Three stationary relativistic `2P` eigenstates (`2P_{1/2}, m_j=+1/2`; `2P_{3/2}, m_j=+1/2`; `2P_{3/2}, m_j=+3/2`) are rendered side by side into one native `[height, 3 * width + 2 * panel_gap, 3]` `uint8` RGB image with per-state exposure."""
    _, height = panel_size
    divider = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)
    panels = []
    for rho_up, rho_dn in density_triplets:
        scale = calibrate_density_scale([(rho_up, rho_dn)], 98.5)
        panels.append(render_spin_panel(rho_up, rho_dn, scale, panel_size, display_half))
    return np.concatenate((panels[0], divider, panels[1], divider, panels[2]), axis=1)


def physics_tests_figure(
    x_zeeman: np.ndarray,
    crossover: dict[str, np.ndarray],
    analytic_br: dict[str, np.ndarray],
    z_alpha_scan: np.ndarray,
    g_num: dict[str, np.ndarray],
    g_exact: dict[str, np.ndarray],
    z_alpha_fine: np.ndarray,
    t_cycles: np.ndarray,
    weak_evo: dict[str, np.ndarray],
    strong_evo: dict[str, np.ndarray],
) -> Figure:
    """This chart plots four physics benchmarks, showing the full `n = 2` Zeeman to Paschen–Back fan diagram against analytic Breit–Rabi curves, relativistic Breit Landé factors across coupling strength, spin-orbit decoupling of the coupled `m_j = -1/2` pair, and real-time spin and orbital precession in weak and strong magnetic fields."""
    e_mid = float(analytic_br["e_mid"])
    delta_fs = float(analytic_br["delta_fs"])

    with charts.style():
        fig, axes = charts.subplots(*physics_chart_size, nrows=2, ncols=2, constrained_layout=True)
        ax_a, ax_b = axes[0]
        ax_c, ax_d = axes[1]

        # Panel (a): Full n = 2 (2S_{1/2} even parity + 2P_{1/2}, 2P_{3/2} odd parity) fan diagram.
        ax_a.plot(
            x_zeeman, (crossover["e_2s_p12"] - e_mid) / delta_fs,
            "-.", color=color_purple, lw=1.3, alpha=0.85, label=r"$2S_{1/2}$",
        )
        ax_a.plot(
            x_zeeman, (crossover["e_2s_m12"] - e_mid) / delta_fs,
            "-.", color=color_purple, lw=1.3, alpha=0.85,
        )
        branch_specs = [
            ("p_32", color_p32, r"$2P,+\frac{3}{2}$", 1.7),
            ("p_12_hi", color_p12, r"$2P,+\frac{1}{2}$", 1.5),
            ("p_12_lo", color_p12, None, 1.5),
            ("m_12_hi", color_m12_hi, r"$2P,-\frac{1}{2}$ hi", 2.0),
            ("m_12_lo", color_m12_lo, r"$2P,-\frac{1}{2}$ lo", 2.0),
            ("m_32", color_m32, r"$2P,-\frac{3}{2}$", 1.7),
        ]
        for key, col, lbl, lw in branch_specs:
            y_num = (crossover[f"e_{key}"] - e_mid) / delta_fs
            y_an = (analytic_br[key] - e_mid) / delta_fs
            ax_a.plot(x_zeeman, y_num, "-", color=col, lw=lw, label=lbl)
            ax_a.plot(x_zeeman, y_an, "--", color=color_ink, lw=0.8, alpha=0.50)

        gap_m12 = (crossover["e_m_12_hi"] - crossover["e_m_12_lo"]) / delta_fs
        i_min = int(np.argmin(gap_m12))
        y_hi_min = (crossover["e_m_12_hi"][i_min] - e_mid) / delta_fs
        y_lo_min = (crossover["e_m_12_lo"][i_min] - e_mid) / delta_fs
        ax_a.plot([x_zeeman[i_min], x_zeeman[i_min]], [y_lo_min, y_hi_min], ":", color=color_ink, lw=1.0)
        ax_a.scatter([x_zeeman[i_min], x_zeeman[i_min]], [y_lo_min, y_hi_min], s=22, facecolors="white", edgecolors=color_ink, zorder=5)
        ax_a.axhline(0.0, color=color_ink, lw=0.6, alpha=0.25)
        ax_a.set_ylim(-6.8, 9.6)
        ax_a.set_xlabel(r"$\mu_B B / \Delta E_{\mathrm{FS}}$")
        ax_a.set_ylabel(r"$(E - E_{\mathrm{mid}}) / \Delta E_{\mathrm{FS}}$")
        ax_a.set_title(r"(a) $n=2$ Zeeman to Paschen–Back crossover")
        ax_a.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.0, columnspacing=0.55, labelspacing=0.15)
        ax_a.spines["top"].set_visible(False)
        ax_a.spines["right"].set_visible(False)

        # Panel (b): Relativistic Breit Landé factors g_J(Z alpha) vs non-relativistic limits.
        g_specs = [
            ("g_2s", color_purple, "s", r"$2S_{1/2}$"),
            ("g_1s", color_p32, "o", r"$1S_{1/2}$"),
            ("g_2p32", color_p12, "^", r"$2P_{3/2}$"),
            ("g_2p12", color_dn, "D", r"$2P_{1/2}$"),
        ]
        for ref_val in (2.0, 4.0 / 3.0, 2.0 / 3.0):
            ax_b.axhline(ref_val, color=color_ink, lw=0.7, ls=":", alpha=0.35)
        for key, col, mk, lbl in g_specs:
            ax_b.plot(z_alpha_fine, g_exact[key], "-", color=col, lw=1.4)
            ax_b.plot(z_alpha_scan, g_num[key], mk, color=col, ms=4.5, label=lbl)
        ax_b.set_xlabel(r"coupling $Z\alpha$")
        ax_b.set_ylabel(r"Landé factor $g_J$")
        ax_b.set_title(r"(b) Relativistic Breit $g_J(Z\alpha)$")
        ax_b.set_ylim(0.54, 2.09)
        ax_b.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.02, 0.14), handlelength=1.0, columnspacing=0.7)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)

        # Panel (c): Spin-orbit decoupling <L_z>(B) and <2 S_z>(B) for the coupled m_j = -1/2 pair.
        for guide in (-1.0, 0.0, 1.0):
            ax_c.axhline(guide, color=color_ink, lw=0.6, ls=":", alpha=0.30)
        ax_c.plot(x_zeeman, crossover["lz_m_12_hi"], "-", color=color_m32, lw=1.8, label=r"$\langle L_z\rangle$ upper")
        ax_c.plot(x_zeeman, crossover["sz2_m_12_hi"], "-", color=color_up, lw=1.8, label=r"$\langle 2S_z\rangle$ upper")
        ax_c.plot(x_zeeman, crossover["lz_m_12_lo"], "--", color=color_m32, lw=1.5, label=r"$\langle L_z\rangle$ lower")
        ax_c.plot(x_zeeman, crossover["sz2_m_12_lo"], "--", color=color_dn, lw=1.5, label=r"$\langle 2S_z\rangle$ lower")
        ax_c.axvline(x_zeeman[i_min], color=color_ink, lw=0.7, ls=":", alpha=0.45)
        ax_c.set_xlabel(r"$\mu_B B / \Delta E_{\mathrm{FS}}$")
        ax_c.set_ylabel(r"expectation value ($m_j = -\frac{1}{2}$)")
        ax_c.set_title("(c) Spin–orbit decoupling across crossover")
        ax_c.set_ylim(-1.12, 1.12)
        ax_c.legend(frameon=False, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.64), handlelength=1.3, columnspacing=0.6, labelspacing=0.2)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)

        # Panel (d): Live precession <2 S_z>(t), polar bloom <z^2/r^2>(t), and strong Larmor rotation.
        ax_d.axhline(0.0, color=color_ink, lw=0.6, alpha=0.25)
        ax_d.plot(t_cycles, weak_evo["sz2"], "-", color=color_dn, lw=1.9, label=r"$\langle 2S_z\rangle$ weak")
        ax_d.plot(t_cycles, strong_evo["sz2"], "-", color=color_up, lw=1.9, label=r"$\langle 2S_z\rangle$ strong")
        ax_d.plot(t_cycles, (weak_evo["z2"] - 0.2) / 0.2, "-.", color=color_purple, lw=1.4, label=r"polar $2p_z$ weak")
        ax_d.plot(t_cycles, strong_evo["xy_quad"] / 0.4, "--", color=color_p32, lw=1.2, alpha=0.82, label=r"$\langle x^2-y^2\rangle$ strong")
        ax_d.set_xlabel(r"time $t / T_{\mathrm{FS}}$")
        ax_d.set_ylabel("normalized observable")
        ax_d.set_title("(d) Real-time spin & orbital precession")
        ax_d.set_ylim(-1.42, 1.15)
        ax_d.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax_d.legend(frameon=False, ncol=2, loc="lower center", handlelength=1.1, columnspacing=0.55, labelspacing=0.16)
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)

        return fig


def scaling_and_symmetry_figure(
    z_alpha_scan: np.ndarray,
    fs_num: np.ndarray,
    z_alpha_fine: np.ndarray,
    fs_exact: np.ndarray,
    fs_leading: np.ndarray,
    well_fractions: np.ndarray,
    well_splitting: np.ndarray,
    omega_ratio: np.ndarray,
    psd_weak_sz: np.ndarray,
    psd_strong_xy: np.ndarray,
    exact_weak_beat: float,
    exact_strong_beat: float,
) -> Figure:
    """This chart plots Sommerfeld fine-structure scaling against `(Z alpha)^4 / 32`, the `V = S` spin-symmetry null crossing, and real cosine-sine beat spectra against eigenvalue differences."""
    with charts.style():
        fig, axes = charts.subplots(*scaling_chart_size, ncols=3, constrained_layout=True)

        # Panel 1: Exact relativistic Sommerfeld fine-structure splitting across Z*alpha.
        ax0 = axes[0]
        ax0.loglog(z_alpha_fine, fs_exact, "-", color=color_p32, lw=1.6, label="Sommerfeld")
        ax0.loglog(z_alpha_fine, fs_leading, "--", color=color_ink, lw=1.0, alpha=0.65, label=r"$(Z\alpha)^4/32$")
        ax0.loglog(z_alpha_scan, fs_num, "o", color=color_dn, ms=4.8, label="3D GA Dirac")
        ax0.set_xticks([0.15, 0.25, 0.35, 0.50])
        ax0.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax0.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax0.set_xlabel(r"coupling $Z\alpha$")
        ax0.set_ylabel(r"$\Delta E_{\mathrm{FS}} / m$")
        ax0.set_title("Sommerfeld fine structure")
        ax0.legend(frameon=False, loc="upper left", handlelength=1.2)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        # Panel 2: V = (1 - f) U, S = f U spin-symmetry crossover passing through exact zero at f = 0.5.
        ax1 = axes[1]
        ax1.axhline(0.0, color=color_ink, lw=0.7, alpha=0.35)
        ax1.axvline(0.5, color=color_ink, lw=0.7, ls=":", alpha=0.45)
        ax1.plot(well_fractions, well_splitting, "o-", color=color_m12_hi, lw=1.6, ms=4.8)
        ax1.set_xlabel(r"scalar-mass fraction $f$")
        ax1.set_ylabel(r"$E(p_{3/2}) - E(p_{1/2})$")
        ax1.set_title(r"Spin symmetry ($V = S$ at $f = 0.5$)")
        ax1.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel 3: Real cosine-sine beat power spectrum vs exact eigenvalue differences.
        ax2 = axes[2]
        ax2.plot(omega_ratio, psd_weak_sz / max(float(psd_weak_sz.max()), 1e-12), "-", color=color_dn, lw=1.6, label=r"weak $\langle 2S_z\rangle$")
        ax2.plot(omega_ratio, psd_strong_xy / max(float(psd_strong_xy.max()), 1e-12), "-", color=color_up, lw=1.6, label=r"strong $\langle x^2{-}y^2\rangle$")
        ax2.axvline(exact_weak_beat, color=color_dn, lw=1.0, ls="--", alpha=0.75)
        ax2.axvline(exact_strong_beat, color=color_up, lw=1.0, ls="--", alpha=0.75)
        ax2.set_xlabel(r"beat frequency $\omega / \Delta E_{\mathrm{FS}}$")
        ax2.set_ylabel("normalized power")
        ax2.set_title("Precession beat frequencies")
        ax2.set_ylim(-0.04, 1.12)
        ax2.legend(frameon=False, loc="upper center", handlelength=1.2)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        return fig
