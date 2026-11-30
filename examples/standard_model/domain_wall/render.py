"""This module draws the dark-canvas domain-wall chiral scattering animation, extra-dimensional wall
and kink fermion profiles, and four-panel verification charts.

`chirality_frames` renders a three-band obsidian canvas showing a thin top density ribbon for the
`s = 0` wall flavour density, the central two-dimensional `(x, s)` slab shaded smoothly by local
down-type (cobalt) and up-type (amber-gold) density across the amethyst `W_L` link barrier on the
`s = 0` half, and a thin bottom density ribbon for the untouched `s = L_s - 1` wall.
`profiles_figure` pairs the slab exponential wall modes beside a separated mass-kink pair and its
inter-kink Yukawa overlap. `physics_tests_figure` draws the four-panel chart covering zone-edge
dispersion, exponential `m_res(L_s)` chiral protection, live `W_L` flavour conversion versus time,
and split-fermion Yukawa suppression over five decades.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
import numpy as np

from examples.standard_model.domain_wall import core
from examples.util import charts
from examples.util.animation import capture

# Shared dark canvas and jewel palette aligned with the electroweak and three-generation examples.
obsidian_bg = "#0a0f1e"
divider_colour = "#1e293b"
baseline_colour = "#334155"
rail_colour = "#475569"

down_colour = "#2563eb"
down_glow = "#60a5fa"
up_colour = "#f59e0b"
up_glow = "#fde047"
barrier_fill = "#9333ea"
barrier_edge = "#c084fc"

left_wall_colour = "#e11d48"
right_wall_colour = "#0284c7"
higgs_overlap_colour = "#10b981"
bulk_colour = "#94a3b8"
naive_colour = "#7c3aed"
ink_colour = "#0f172a"
muted_colour = "#64748b"

chirality_size = (560, 320)
profiles_size = (760, 295)
physics_chart_size = (780, 520)

# Smooth vector-contour colormaps with zero triangle seams and zero imshow resampling.
down_slab_cmap = LinearSegmentedColormap.from_list(
    "down_slab",
    [
        (0.00, (0.04, 0.08, 0.22, 0.08)),
        (0.25, (0.11, 0.30, 0.78, 0.56)),
        (0.62, (0.18, 0.56, 0.98, 0.88)),
        (1.00, (0.76, 0.94, 1.00, 1.00)),
    ],
)
up_slab_cmap = LinearSegmentedColormap.from_list(
    "up_slab",
    [
        (0.00, (0.55, 0.26, 0.02, 0.08)),
        (0.25, (0.88, 0.48, 0.05, 0.62)),
        (0.62, (0.98, 0.74, 0.14, 0.92)),
        (1.00, (1.00, 0.97, 0.66, 1.00)),
    ],
)
barrier_slab_cmap = LinearSegmentedColormap.from_list(
    "barrier_slab",
    [
        (0.00, (0.52, 0.16, 0.86, 0.05)),
        (0.50, (0.58, 0.20, 0.92, 0.22)),
        (1.00, (0.76, 0.52, 0.98, 0.40)),
    ],
)


# --- plumbing -------------------------------------------------------------------------
def plain_axes(axis: plt.Axes) -> None:
    """A quantity chart keeps faint left and bottom spines with compact ticks."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("0.75")
    axis.tick_params(color="0.75")


def blend_packet_colour(up_share: float) -> tuple[float, float, float]:
    """Interpolates linearly from bright cobalt to luminous gold according to `up_share`."""
    low = np.array(to_rgb(down_glow))
    high = np.array(to_rgb(up_glow))
    mix = (1.0 - up_share) * low + up_share * high
    return float(mix[0]), float(mix[1]), float(mix[2])


def _read_slab_densities(fermion: core.Fermion, n_s: int, n_x: int) -> tuple[np.ndarray, np.ndarray]:
    """Reads positive-definite `(u_density, d_density)` arrays (`[2, n_s, n_x]` each) directly in
    `fermion`'s own `NumpyContext`."""
    mv = fermion.context.multivector
    batched = fermion.batch()                                                 # [2, V] Fermion+
    isospin = -mv.de * batched * mv.de                                        # [2, V] Fermion+
    up_part = 0.5 * (batched + isospin)                                       # [2, V] Fermion+
    down_part = 0.5 * (batched - isospin)                                     # [2, V] Fermion+
    up_adj = mv.t * up_part.reverse() * mv.t.inverse()                        # [2, V] Fermion+
    down_adj = mv.t * down_part.reverse() * mv.t.inverse()                    # [2, V] Fermion+
    u_dens = up_adj.scalar_product(up_part).to_array().reshape(2, n_s, n_x)   # [2, n_s, n_x]
    d_dens = down_adj.scalar_product(down_part).to_array().reshape(2, n_s, n_x)  # [2, n_s, n_x]
    return u_dens, d_dens


def _read_slice_density(mode: core.SliceFermion) -> np.ndarray:
    """Reads positive-definite extra-dimensional probability density `[n_s]` directly in `mode`'s
    own `NumpyContext`."""
    mv = mode.context.multivector
    adjoint = mv.t * mode.reverse() * mv.t.inverse()                          # [n_s] SliceFermion+
    return adjoint.scalar_product(mode).to_array()


def chirality_frames(
    n_x: int,
    n_s: int,
    barrier_angles: np.ndarray,
    states: Iterable[core.Fermion],
) -> Iterator[np.ndarray]:
    """Yields `[320, 560, 3]` `uint8` RGB frames of live two-dimensional `(x, s)` domain-wall
    scattering, with the top ribbon tracking the `s = 0` wall (`d_L` cobalt converting to `u_L`
    gold), the middle canvas showing the full `(x, s)` slab with the amethyst `W_L` barrier on the
    `s = 0` half, and the bottom ribbon tracking the untouched `s = L_s - 1` wall gliding leftwards."""
    x_coords = np.arange(n_x, dtype=float)                                    # [n_x]
    s_coords = np.arange(n_s, dtype=float)                                    # [n_s]
    x_grid, s_grid = np.meshgrid(x_coords, s_coords)                          # [n_s, n_x], [n_s, n_x]
    barrier_max = max(float(barrier_angles.max()), 1e-12)
    barrier_norm = barrier_angles / barrier_max                               # [n_s, n_x]
    barrier_top_1d = barrier_norm[0]                                          # [n_x]
    mid_s = 0.5 * (n_s - 1)
    half_s = n_s // 2
    barrier_levels = np.linspace(0.06, 1.0, 14)
    field_levels = np.linspace(0.05, 1.0, 18)

    with charts.style():
        figure, (ax_top, ax_slab, ax_bot) = charts.subplots(
            *chirality_size,
            nrows=3,
            sharex=True,
            gridspec_kw={"height_ratios": [1.0, 3.1, 1.0]},
        )
        figure.patch.set_facecolor(obsidian_bg)
        figure.subplots_adjust(left=0.015, right=0.985, top=0.975, bottom=0.025, hspace=0.06)

        zeros_x = np.zeros(n_x, dtype=float)
        y_ribbon_top = 1.18

        # Configure top (s = 0 wall) and bottom (s = L_s - 1 wall) 1D readout ribbons.
        ribbon_axes = (ax_top, ax_bot)
        down_fills, up_fills, tot_glows, tot_lines = [], [], [], []
        for idx, axis in enumerate(ribbon_axes):
            axis.set_facecolor(obsidian_bg)
            axis.set_xlim(0.0, float(n_x - 1))
            axis.set_ylim(-0.04, y_ribbon_top)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if idx == 0:
                for scale, alpha in ((0.92, 0.16), (0.72, 0.18), (0.48, 0.18)):
                    axis.fill_between(
                        x_coords, 0.0, scale * barrier_top_1d,
                        color=barrier_fill, alpha=alpha, linewidth=0, zorder=1,
                    )
                axis.plot(
                    x_coords, 0.92 * barrier_top_1d, color=barrier_edge,
                    linestyle="--", linewidth=1.1, alpha=0.72, zorder=2,
                )
            else:
                # Subtle vertical reference dome marking the identical x-zone on the far wall.
                axis.fill_between(
                    x_coords, 0.0, 0.92 * barrier_top_1d,
                    color=divider_colour, alpha=0.30, linewidth=0, zorder=1,
                )
            axis.axhline(0.0, color=baseline_colour, linewidth=0.95, zorder=2)
            d_fill = axis.fill_between(x_coords, 0.0, zeros_x, color=down_colour, alpha=0.58, linewidth=0, zorder=3)
            u_fill = axis.fill_between(x_coords, 0.0, zeros_x, color=up_colour, alpha=0.76, linewidth=0, zorder=4)
            t_glow, = axis.plot(x_coords, np.full_like(zeros_x, np.nan), color=down_glow, linewidth=3.4, alpha=0.26, zorder=5)
            t_line, = axis.plot(x_coords, np.full_like(zeros_x, np.nan), color=down_glow, linewidth=1.6, zorder=6)
            down_fills.append(d_fill)
            up_fills.append(u_fill)
            tot_glows.append(t_glow)
            tot_lines.append(t_line)

        # Central 2D (x, s) slab with s = 0 along the top wall and s = L_s - 1 along the bottom wall.
        ax_slab.set_facecolor(obsidian_bg)
        ax_slab.set_xlim(0.0, float(n_x - 1))
        ax_slab.set_ylim(float(n_s - 1) + 0.35, -0.35)
        ax_slab.set_xticks([])
        ax_slab.set_yticks([])
        for spine in ax_slab.spines.values():
            spine.set_visible(False)

        # Smooth filled contours render the W_L barrier glow and wall fields with zero cell seams.
        ax_slab.contourf(
            x_grid, s_grid, barrier_norm, levels=barrier_levels,
            cmap=barrier_slab_cmap, vmin=0.0, vmax=1.0, zorder=1,
        )
        ax_slab.axhline(mid_s, color=divider_colour, linestyle=":", linewidth=1.0, alpha=0.85, zorder=2)
        ax_slab.axhline(0.0, color=rail_colour, linewidth=1.1, alpha=0.65, zorder=2)
        ax_slab.axhline(float(n_s - 1), color=rail_colour, linewidth=1.1, alpha=0.65, zorder=2)

        down_contour = None
        up_contour = None
        figure.canvas.draw()
        peak_2d = None
        peak_1d = None
        for fermion in states:
            u_dens, d_dens = _read_slab_densities(fermion, n_s, n_x)          # [2, n_s, n_x], [2, n_s, n_x]
            u_total_2d = u_dens[0] + u_dens[1]                                # [n_s, n_x]
            d_total_2d = d_dens[0] + d_dens[1]                                # [n_s, n_x]
            if peak_2d is None:
                peak_2d = max(float((u_total_2d + d_total_2d).max()), 1e-12)
            # Power-law luminance curve makes the exponential wall tails across 4+ rows cleanly visible.
            d_vis = np.clip(d_total_2d / peak_2d, 0.0, 1.0) ** 0.56
            u_vis = np.clip(u_total_2d / peak_2d, 0.0, 1.0) ** 0.56

            if down_contour is not None:
                down_contour.remove()
                down_contour = None
            if up_contour is not None:
                up_contour.remove()
                up_contour = None
            if float(d_vis.max()) > field_levels[0]:
                down_contour = ax_slab.contourf(
                    x_grid, s_grid, d_vis, levels=field_levels,
                    cmap=down_slab_cmap, vmin=0.0, vmax=1.0, extend="max", zorder=3,
                )
            if float(u_vis.max()) > field_levels[0]:
                up_contour = ax_slab.contourf(
                    x_grid, s_grid, u_vis, levels=field_levels,
                    cmap=up_slab_cmap, vmin=0.0, vmax=1.0, extend="max", zorder=4,
                )

            # Top ribbon integrates the left-wall half (s < half_s); bottom integrates the far-wall half.
            wall_pairs = (
                (u_dens[0, :half_s, :].sum(axis=0), d_dens[0, :half_s, :].sum(axis=0)),
                (u_dens[1, half_s:, :].sum(axis=0), d_dens[1, half_s:, :].sum(axis=0)),
            )
            if peak_1d is None:
                peak_1d = max(float((wall_pairs[0][0] + wall_pairs[0][1]).max()), 1e-12)
            for idx, (u_1d, d_1d) in enumerate(wall_pairs):
                u_scaled = u_1d / peak_1d
                d_scaled = d_1d / peak_1d
                tot_scaled = u_scaled + d_scaled
                up_share = float(u_1d.sum() / max(float((u_1d + d_1d).sum()), 1e-12))
                env_colour = blend_packet_colour(up_share)
                down_fills[idx].remove()
                up_fills[idx].remove()
                down_fills[idx] = ribbon_axes[idx].fill_between(
                    x_coords, 0.0, d_scaled, color=down_colour, alpha=0.58, linewidth=0, zorder=3,
                )
                up_fills[idx] = ribbon_axes[idx].fill_between(
                    x_coords, 0.0, u_scaled, color=up_colour, alpha=0.76, linewidth=0, zorder=4,
                )
                # Mask sub-threshold tails so the horizontal baseline stays quiet dark slate.
                visible = np.where(tot_scaled > 0.012, tot_scaled, np.nan)
                tot_glows[idx].set_ydata(visible)
                tot_glows[idx].set_color(env_colour)
                tot_lines[idx].set_ydata(visible)
                tot_lines[idx].set_color(env_colour)
            yield capture(figure)
        plt.close(figure)


@charts.style()
def profiles_figure(
    slab_left: core.SliceFermion,
    slab_right: core.SliceFermion,
    bulk_mass: float,
    split_left: core.SliceFermion,
    split_right: core.SliceFermion,
    s_left_kink: float,
    s_right_kink: float,
    kink_mass: float,
    kink_width: float,
) -> Figure:
    """Draws the two-panel extra-dimensional profile figure, placing the slab chiral wall fermion
    profiles against the analytic `(1 - M)^{2s}` decay on the left and separated mass kinks with
    their inter-kink Yukawa overlap density on the right."""
    dens_slab_l = _read_slice_density(slab_left)                              # [n_s_slab]
    dens_slab_r = _read_slice_density(slab_right)                             # [n_s_slab]
    n_s_slab = len(dens_slab_l)
    s_slab = np.arange(n_s_slab, dtype=float)
    s_fine = np.linspace(0.0, float(n_s_slab - 1), 200)
    decay_l = dens_slab_l[0] * (1.0 - bulk_mass) ** (2.0 * s_fine)
    decay_r = dens_slab_r[-1] * (1.0 - bulk_mass) ** (2.0 * (n_s_slab - 1 - s_fine))

    dens_kink_l = _read_slice_density(split_left)                             # [n_s_split]
    dens_kink_r = _read_slice_density(split_right)                            # [n_s_split]
    n_s_split = len(dens_kink_l)
    s_split = np.arange(n_s_split, dtype=float)
    overlap_density = np.sqrt(np.maximum(dens_kink_l * dens_kink_r, 0.0))     # [n_s_split]
    kink_m_l = -kink_mass * np.tanh((s_split - s_left_kink) / kink_width)
    kink_m_r = kink_mass * np.tanh((s_split - s_right_kink) / kink_width)

    figure, (ax_slab, ax_split) = charts.subplots(
        *profiles_size,
        ncols=2,
        layout="constrained",
    )

    # Panel (a): Shamir slab boundary zero modes bound exponentially to s = 0 and s = L_s - 1.
    ax_slab.axvspan(0.28 * (n_s_slab - 1), 0.72 * (n_s_slab - 1), color="#f1f5f9", zorder=0)
    ax_slab.plot(s_fine, decay_l, color=left_wall_colour, linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)
    ax_slab.plot(s_fine, decay_r, color=right_wall_colour, linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)
    ax_slab.fill_between(s_slab, 0.0, dens_slab_l, color=left_wall_colour, alpha=0.22, linewidth=0, zorder=2)
    ax_slab.fill_between(s_slab, 0.0, dens_slab_r, color=right_wall_colour, alpha=0.22, linewidth=0, zorder=2)
    ax_slab.plot(
        s_slab, dens_slab_l, color=left_wall_colour, marker="o",
        markeredgecolor="white", markeredgewidth=0.6, markersize=charts.MARKER_SIZE * 0.95, zorder=4,
    )
    ax_slab.plot(
        s_slab, dens_slab_r, color=right_wall_colour, marker="o",
        markeredgecolor="white", markeredgewidth=0.6, markersize=charts.MARKER_SIZE * 0.95, zorder=4,
    )
    y_top_a = max(float(dens_slab_l.max()), float(dens_slab_r.max())) * 1.18
    ax_slab.text(0.6, y_top_a * 0.90, r"$\psi_L\;(\chi = +1)$", color=left_wall_colour, ha="left", va="top")
    ax_slab.text(n_s_slab - 1.6, y_top_a * 0.90, r"$\psi_R\;(\chi = -1)$", color=right_wall_colour, ha="right", va="top")
    ax_slab.text(0.5 * (n_s_slab - 1), y_top_a * 0.44, r"bulk gap ($m = -M$)", color=muted_colour, ha="center", va="center")
    ax_slab.set_xlim(-0.4, n_s_slab - 0.6)
    ax_slab.set_ylim(-0.02 * y_top_a, y_top_a)
    ax_slab.set_xticks([0, n_s_slab // 2, n_s_slab - 1])
    ax_slab.set_yticks([0.0, 0.4, 0.8])
    ax_slab.set_xlabel(r"extra dimension $s$")
    ax_slab.set_ylabel(r"wall density $|\psi(s)|^2$")
    plain_axes(ax_slab)

    # Panel (b): Separated downward and upward kinks trapping left and right modes with Yukawa overlap.
    peak_kink = max(float(dens_kink_l.max()), float(dens_kink_r.max()), 1e-12)
    # Place the kink sign profiles cleanly in a dedicated header band above the density peaks.
    mass_scale = 0.14 * peak_kink / max(kink_mass, 1e-12)
    mass_base = 1.24 * peak_kink
    ax_split.axhline(mass_base, color="#e2e8f0", linewidth=charts.FRAME_WIDTH, zorder=0)
    ax_split.plot(s_split, mass_base + mass_scale * kink_m_l, color=left_wall_colour, linestyle=":", linewidth=1.25, alpha=0.75, zorder=1)
    ax_split.plot(s_split, mass_base + mass_scale * kink_m_r, color=right_wall_colour, linestyle=":", linewidth=1.25, alpha=0.75, zorder=1)
    ax_split.axvline(s_left_kink, color=left_wall_colour, linestyle="--", linewidth=0.9, alpha=0.35, zorder=1)
    ax_split.axvline(s_right_kink, color=right_wall_colour, linestyle="--", linewidth=0.9, alpha=0.35, zorder=1)

    ax_split.fill_between(s_split, 0.0, dens_kink_l, color=left_wall_colour, alpha=0.22, linewidth=0, zorder=2)
    ax_split.fill_between(s_split, 0.0, dens_kink_r, color=right_wall_colour, alpha=0.22, linewidth=0, zorder=2)
    ax_split.plot(s_split, dens_kink_l, color=left_wall_colour, zorder=3)
    ax_split.plot(s_split, dens_kink_r, color=right_wall_colour, zorder=3)

    # Magnify the inter-kink overlap density cleanly by 6x so its exponential bridge stands out clearly.
    overlap_boost = 6.0
    ax_split.fill_between(s_split, 0.0, overlap_boost * overlap_density, color=higgs_overlap_colour, alpha=0.45, linewidth=0, zorder=4)
    ax_split.plot(s_split, overlap_boost * overlap_density, color=higgs_overlap_colour, linewidth=1.5, zorder=5)

    y_top_b = 1.54 * peak_kink
    ax_split.text(s_left_kink - 1.3, peak_kink * 0.68, r"$s_L$", color=left_wall_colour, ha="right", va="center")
    ax_split.text(s_right_kink + 1.3, peak_kink * 0.68, r"$s_R$", color=right_wall_colour, ha="left", va="center")
    ax_split.text(
        0.5 * (s_left_kink + s_right_kink), overlap_boost * float(overlap_density.max()) + 0.05 * peak_kink,
        r"$6\times|\psi_L\psi_R|$", color=higgs_overlap_colour, ha="center", va="bottom",
    )
    ax_split.text(
        0.5 * (s_left_kink + s_right_kink), mass_base + 0.14 * peak_kink,
        r"$m_L(s),\;m_R(s)$", color=muted_colour, ha="center", va="bottom",
    )
    ax_split.set_xlim(6.0, n_s_split - 7.0)
    ax_split.set_ylim(-0.02 * y_top_b, y_top_b)
    ax_split.set_xticks([12, int(round(0.5 * (n_s_split - 1))), n_s_split - 13])
    ax_split.set_yticks([0.0, 0.2, 0.4])
    ax_split.set_xlabel(r"extra dimension $s$")
    ax_split.set_ylabel(r"kink density $|\psi(s)|^2$")
    plain_axes(ax_split)
    return figure


@charts.style()
def physics_tests_figure(
    wavenumbers: np.ndarray,
    naive_energies: core.Scalar,
    naive_chiralities: core.Scalar,
    naive_mean_s: core.Scalar,
    wilson_energies: core.Scalar,
    wilson_chiralities: core.Scalar,
    wilson_mean_s: core.Scalar,
    slab_lengths: tuple[int, ...],
    m_res_values: core.Scalar,
    overlap_values: core.Scalar,
    m_res_bulk_mass: float,
    frame_times: np.ndarray,
    prob_u_left: core.Scalar,
    prob_u_right: core.Scalar,
    split_seps: np.ndarray,
    split_yukawas: core.Scalar,
    split_kink_mass: float,
    pdg_lepton_ratios: np.ndarray,
) -> Figure:
    """Draws the four-panel verification chart covering zone-edge dispersion for `r_x = 0` versus
    `r_x = 1` (top-left), exponential `m_res` and wall overlap versus `L_s` (top-right), live `W_L`
    flavour conversion `P(d -> u)` over time on opposite walls (bottom-left), and split-fermion
    Yukawa suppression versus kink separation against observed lepton mass ratios (bottom-right)."""
    e_naive = naive_energies.to_array()                                       # [n_wavenumbers, 2 * n_s]
    chi_naive = naive_chiralities.to_array()                                  # [n_wavenumbers, 2 * n_s]
    s_naive = naive_mean_s.to_array()                                         # [n_wavenumbers, 2 * n_s]
    e_wilson = wilson_energies.to_array()                                     # [n_wavenumbers, 2 * n_s]
    chi_wilson = wilson_chiralities.to_array()                                # [n_wavenumbers, 2 * n_s]
    s_wilson = wilson_mean_s.to_array()                                       # [n_wavenumbers, 2 * n_s]

    n_bands = e_wilson.shape[1]
    n_s_disp = n_bands // 2
    lengths_arr = np.asarray(slab_lengths, dtype=float)
    m_res_arr = m_res_values.to_array()                                       # [n_lengths]
    overlap_arr = overlap_values.to_array()                                   # [n_lengths]
    p_left_arr = prob_u_left.to_array()                                       # [n_frames]
    p_right_arr = prob_u_right.to_array()                                     # [n_frames]
    yukawa_arr = split_yukawas.to_array()                                     # [n_sep]

    figure, ((ax_disp, ax_mres), (ax_conv, ax_split)) = charts.subplots(
        *physics_chart_size,
        nrows=2,
        ncols=2,
        layout="constrained",
    )

    # Panel (a): Dispersion E(k_x) over [-pi, pi] contrasting r_x = 0 doubler against Kaplan-Shamir r_x = 1.
    ax_disp.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    ax_disp.axvline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    for band in range(n_bands):
        ax_disp.plot(wavenumbers, e_wilson[:, band], color=bulk_colour, linewidth=0.9, alpha=0.42, zorder=1)
    # Isolate strictly wall-localized boundary modes (near s = 0 or s = L_s - 1, excluding bulk bands).
    wall_cut = 2.6
    naive_wall_l = np.where((chi_naive > 0.75) & (s_naive < wall_cut), e_naive, np.nan)
    naive_wall_r = np.where((chi_naive < -0.75) & (s_naive > n_s_disp - 1 - wall_cut), e_naive, np.nan)
    for band in range(n_bands):
        if np.any(np.isfinite(naive_wall_l[:, band])):
            ax_disp.plot(wavenumbers, naive_wall_l[:, band], color=naive_colour, linestyle="--", linewidth=1.25, alpha=0.78, zorder=2)
        if np.any(np.isfinite(naive_wall_r[:, band])):
            ax_disp.plot(wavenumbers, naive_wall_r[:, band], color=naive_colour, linestyle="--", linewidth=1.15, alpha=0.52, zorder=2)
    wilson_wall_l = np.where((chi_wilson > 0.75) & (s_wilson < wall_cut), e_wilson, np.nan)
    wilson_wall_r = np.where((chi_wilson < -0.75) & (s_wilson > n_s_disp - 1 - wall_cut), e_wilson, np.nan)
    for band in range(n_bands):
        if np.any(np.isfinite(wilson_wall_l[:, band])):
            ax_disp.plot(wavenumbers, wilson_wall_l[:, band], color=left_wall_colour, linewidth=2.1, zorder=4)
        if np.any(np.isfinite(wilson_wall_r[:, band])):
            ax_disp.plot(wavenumbers, wilson_wall_r[:, band], color=right_wall_colour, linewidth=2.1, zorder=4)
    # Open violet rings mark the r_x = 0 Nielsen-Ninomiya doubler crossings lifted cleanly by r_x = 1.
    ax_disp.plot(
        [-np.pi, np.pi], [0.0, 0.0], linestyle="none", marker="o",
        markerfacecolor="white", markeredgecolor=naive_colour, markeredgewidth=1.3,
        markersize=charts.MARKER_SIZE * 1.1, zorder=5,
    )
    ax_disp.text(0.88, 0.36, r"$s = 0\;(+c)$", color=left_wall_colour, ha="left", va="center")
    ax_disp.text(-0.88, 0.36, r"$s = L_s{-}1$", color=right_wall_colour, ha="right", va="center")
    ax_disp.text(np.pi - 0.08, -0.34, r"$r=0$ doubler", color=naive_colour, ha="right", va="top")
    ax_disp.set_xlim(-np.pi - 0.18, np.pi + 0.18)
    ax_disp.set_ylim(-1.62, 1.62)
    ax_disp.set_xticks([-np.pi, 0.0, np.pi])
    ax_disp.set_xticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
    ax_disp.set_yticks([-1.0, 0.0, 1.0])
    ax_disp.set_xlabel(r"momentum $k_x$")
    ax_disp.set_ylabel(r"energy $E(k_x)$")
    plain_axes(ax_disp)

    # Panel (b): Exponential chiral protection m_res(L_s) against exact Shamir transfer-matrix decay.
    l_line = np.linspace(float(lengths_arr[0]), float(lengths_arr[-1]), 120)
    analytic_mres = m_res_bulk_mass * (2.0 - m_res_bulk_mass) * (1.0 - m_res_bulk_mass) ** l_line
    ax_mres.semilogy(l_line, analytic_mres, color=ink_colour, linewidth=1.35, zorder=2)
    ax_mres.semilogy(
        lengths_arr, overlap_arr, linestyle="none", marker="D",
        markerfacecolor="white", markeredgecolor=right_wall_colour, markeredgewidth=1.2,
        markersize=charts.MARKER_SIZE * 1.0, zorder=3,
    )
    ax_mres.semilogy(
        lengths_arr, m_res_arr, linestyle="none", marker="o",
        color=left_wall_colour, markeredgecolor="white", markeredgewidth=0.6,
        markersize=charts.MARKER_SIZE * 1.1, zorder=4,
    )
    ax_mres.text(12.2, 2.2e-2, r"overlap $(\diamond)$", color=right_wall_colour, ha="left", va="bottom")
    ax_mres.text(11.6, 7.0e-5, r"$m_{\mathrm{res}}\;(\bullet)$", color=left_wall_colour, ha="right", va="top")
    ax_mres.text(12.5, 4.0e-6, r"$M(2-M)(1-M)^{L_s}$", color=ink_colour, ha="right", va="top")
    ax_mres.set_xlim(3.0, 21.2)
    ax_mres.set_ylim(2e-7, 0.45)
    ax_mres.set_xticks([4, 8, 12, 16, 20])
    ax_mres.set_yticks([1e-6, 1e-4, 1e-2, 1e-1])
    ax_mres.set_xlabel(r"slab thickness $L_s$")
    ax_mres.set_ylabel(r"chiral mixing $m_{\mathrm{res}}$, overlap")
    plain_axes(ax_mres)

    # Panel (c): Live 2D W_L flavour conversion P(d -> u) over time on s = 0 vs s = L_s - 1.
    ax_conv.axhline(1.0, color="#cbd5e1", linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=0)
    ax_conv.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    ax_conv.plot(frame_times, p_left_arr, color=up_colour, linewidth=2.0, zorder=3)
    ax_conv.plot(frame_times, p_right_arr, color=down_colour, linewidth=1.8, zorder=3)
    exp_r = int(np.floor(np.log10(max(float(p_right_arr[-1]), 1e-30))))
    mant_r = float(p_right_arr[-1]) / (10.0 ** exp_r)
    ax_conv.text(frame_times[-1] * 0.04, 0.88, rf"$P(d_L \to u_L) = {p_left_arr[-1]:.4f}$", color=up_colour, ha="left", va="top")
    ax_conv.text(
        frame_times[-1] * 0.96, 0.08,
        rf"$P(d_R \to u_R) = {mant_r:.1f}\times 10^{{{exp_r}}}$",
        color=down_colour, ha="right", va="bottom",
    )
    ax_conv.set_xlim(0.0, float(frame_times[-1]))
    ax_conv.set_ylim(-0.06, 1.12)
    ax_conv.set_xticks([0, round(float(frame_times[-1]) * 0.5), round(float(frame_times[-1]))])
    ax_conv.set_yticks([0.0, 0.5, 1.0])
    ax_conv.set_xlabel(r"time $t$")
    ax_conv.set_ylabel(r"weak conversion $P(d \to u)$")
    plain_axes(ax_conv)

    # Panel (d): Arkani-Hamed-Schmaltz split-fermion Yukawa suppression vs kink separation |s_L - s_R|.
    kappa = -np.log(1.0 - split_kink_mass)
    sep_fine = np.linspace(4.0, float(split_seps[-1]), 120)
    # Match analytic asymptotic transfer-matrix envelope (1 + kappa * d) * exp(-kappa * d) across separated kinks.
    scale_ref = float(yukawa_arr[-1] / ((1.0 + kappa * split_seps[-1]) * np.exp(-kappa * split_seps[-1])))
    analytic_yukawa = scale_ref * (1.0 + kappa * sep_fine) * np.exp(-kappa * sep_fine)
    ax_split.semilogy(sep_fine, analytic_yukawa, color=ink_colour, linestyle="--", linewidth=1.25, zorder=2)
    ax_split.semilogy(
        split_seps, yukawa_arr, linestyle="none", marker="o",
        color=higgs_overlap_colour, markeredgecolor="white", markeredgewidth=0.6,
        markersize=charts.MARKER_SIZE * 1.05, zorder=4,
    )
    ax_split.axhline(pdg_lepton_ratios[1], color=muted_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax_split.axhline(pdg_lepton_ratios[0], color=muted_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax_split.text(0.6, pdg_lepton_ratios[1] * 1.28, r"$m_\mu / m_\tau$", color=muted_colour, ha="left", va="bottom")
    ax_split.text(0.6, pdg_lepton_ratios[0] * 1.28, r"$m_e / m_\tau$", color=muted_colour, ha="left", va="bottom")
    ax_split.text(11.2, 0.28, r"$y_{\mathrm{eff}} \propto \Delta s\,e^{-\kappa \Delta s}$", color=ink_colour, ha="left", va="bottom")
    ax_split.set_xlim(-0.8, float(split_seps[-1]) + 0.8)
    ax_split.set_ylim(2e-5, 2.0)
    ax_split.set_xticks([0, 5, 10, 15, 20])
    ax_split.set_yticks([1e-4, 1e-2, 1.0])
    ax_split.set_xlabel(r"kink separation $|s_L - s_R|$")
    ax_split.set_ylabel(r"Yukawa overlap $y_{\mathrm{eff}}$")
    plain_axes(ax_split)
    return figure
