"""Electroweak physics charts and animations render gauge-Higgs mass generation, chiral weak parity
violation, Higgs line ripples, neutral-current drift, and massive neutrinos.

`boson_pulses_frames` renders four stacked synchronized lanes contrasting the massless photon
against massive `W`, `Z`, and radial Higgs wakes inside expanding light-cone guides.
`chirality_barrier_frames` renders two stacked chambers tracking a left-handed down-type fermion
packet converting from cobalt into amber-gold across a layered amethyst `W` boson barrier above
its right-handed spatial mirror passing through unchanged. `physics_tests_figure` draws the
three-panel verification chart covering boson masses and the mass-angle ratio against the weak
mixing angle, live dispersion squared frequencies, and chiral `Z` couplings beside the weak
flavour-flip contrast.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
import numpy as np

from examples.standard_model.electroweak_higgs import core
from examples.util import charts
from examples.util.animation import capture

# Studio dark canvas for animations and shared jewel palette across animations and charts.
obsidian_bg = "#0a0f1e"
lane_divider = "#1e293b"
baseline_colour = "#334155"
light_cone_colour = "#94a3b8"

photon_colour = "#f59e0b"
photon_glow = "#fde047"
w_colour = "#0284c7"
w_glow = "#38bdf8"
z_colour = "#7c3aed"
z_glow = "#c084fc"
higgs_colour = "#e11d48"
higgs_glow = "#fb7185"

down_colour = "#2563eb"
down_edge = "#60a5fa"
up_colour = "#f59e0b"
up_edge = "#fde047"
barrier_fill = "#9333ea"
barrier_edge = "#c084fc"
ink_colour = "#0f172a"

boson_pulses_size = (560, 340)
chirality_size = (560, 300)
physics_chart_size = (780, 260)


# --- plumbing -------------------------------------------------------------------------
def plain_axes(axis: plt.Axes) -> None:
    """A quantity chart keeps faint left and bottom spines with compact ticks."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("0.75")
    axis.tick_params(color="0.75")


def blend_packet_colour(up_share: float) -> tuple[float, float, float]:
    """Interpolates linearly from bright cobalt to luminous gold according to `up_share`."""
    low = np.array(to_rgb(down_edge))
    high = np.array(to_rgb(up_edge))
    mix = (1.0 - up_share) * low + up_share * high
    return float(mix[0]), float(mix[1]), float(mix[2])


def boson_pulses_frames(
    positions: core.Position,
    modes: core.MassPlane,
    metric: core.GaugeMetric,
    vev: float,
    frame_dt: float,
    pulse_scale: float,
    states: Iterable[tuple[core.MassPlane, core.MassVector]],
) -> Iterator[np.ndarray]:
    """Yields `[340, 560, 3]` `uint8` RGB frames of four stacked lanes (photon, `W`, `Z`, and
    radial Higgs) advancing from a shared central impulse inside expanding `x = +-t` guides."""
    # Intrinsic metric-dual mode readouts pair directly with boson fields by the regressive product.
    mode_charges = metric(modes)                                              # [4] MassCharge-
    gamma_readout = mode_charges[0]                                           # [] MassCharge-
    w_readout = mode_charges[1]                                               # [] MassCharge-
    z_readout = mode_charges[3]                                               # [] MassCharge-
    vacuum_field = vev * core.vacuum_axis                                     # [] MassVector+
    higgs_readout = core.vacuum_axis.dual()                                   # [] MassAntivector-

    coords = (core.mv.z & positions.batch()).to_array()                       # [V]
    x_limit = float(np.abs(coords).max())
    y_limit = 0.86 * pulse_scale
    lane_colours = (photon_glow, w_glow, z_glow, higgs_glow)

    with charts.style():
        figure, axes = charts.subplots(*boson_pulses_size, nrows=4, sharex=True)
        figure.patch.set_facecolor(obsidian_bg)
        figure.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.03, hspace=0.14)

        lines = []
        glow_lines = []
        fills = []
        left_cones = []
        right_cones = []
        for index, (axis, colour) in enumerate(zip(axes, lane_colours)):
            axis.set_facecolor(obsidian_bg)
            axis.set_xlim(-x_limit, x_limit)
            axis.set_ylim(-0.62 * y_limit, 1.22 * y_limit)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if index > 0:
                axis.axhline(1.20 * y_limit, color=lane_divider, linewidth=0.9, zorder=0)
            axis.axhline(0.0, color=baseline_colour, linewidth=0.8, zorder=1)
            cone_l = axis.axvline(0.0, color=light_cone_colour, linestyle="--", linewidth=0.9, alpha=0.50, zorder=2)
            cone_r = axis.axvline(0.0, color=light_cone_colour, linestyle="--", linewidth=0.9, alpha=0.50, zorder=2)
            glow, = axis.plot(coords, np.zeros_like(coords), color=colour, linewidth=3.6, alpha=0.24, zorder=3)
            stroke, = axis.plot(coords, np.zeros_like(coords), color=colour, linewidth=1.65, zorder=4)
            fill = axis.fill_between(coords, 0.0, np.zeros_like(coords), color=colour, alpha=0.28, linewidth=0, zorder=3)
            lines.append(stroke)
            glow_lines.append(glow)
            fills.append(fill)
            left_cones.append(cone_l)
            right_cones.append(cone_r)

        figure.canvas.draw()
        for frame_index, (boson, higgs) in enumerate(states):
            # Read all four mass eigenstates strictly by complementary pairings at the render boundary.
            gamma_channel = boson & gamma_readout                             # Scalar+[V]
            w_channel = boson & w_readout                                     # Scalar+[V]
            z_channel = boson & z_readout                                     # Scalar+[V]
            higgs_channel = (higgs - vacuum_field) & higgs_readout            # Scalar+[V]
            channels = (
                gamma_channel.batch().to_array(),
                w_channel.batch().to_array(),
                z_channel.batch().to_array(),
                higgs_channel.batch().to_array(),
            )
            front = frame_index * frame_dt
            for index, (axis, colour, profile) in enumerate(zip(axes, lane_colours, channels)):
                lines[index].set_ydata(profile)
                glow_lines[index].set_ydata(profile)
                fills[index].remove()
                fills[index] = axis.fill_between(
                    coords, 0.0, profile, color=colour, alpha=0.28, linewidth=0, zorder=3,
                )
                left_cones[index].set_xdata([-front, -front])
                right_cones[index].set_xdata([front, front])
            yield capture(figure)
        plt.close(figure)


def higgs_line_frames(
    positions: core.Position,
    directions: core.MassVector,
    frame_dt: float,
    slope_scale: float,
    slopes: Iterable[core.MassVector],
) -> Iterator[np.ndarray]:
    """Yields `uint8` RGB frames of the Higgs field's covariant slope (`[2, 4] MassVector+[E]` a
    frame), read along each of its four `directions`, one lane each, at zero gauge coupling (left)
    and at full coupling (right), inside guides moving outward at the speed of light."""
    readings = directions.dual()                                              # [4] MassAntivector-
    coords = (core.mv.z & positions.batch()).to_array()                       # [E]
    x_limit = float(np.abs(coords).max())
    lane_colours = (higgs_glow, z_glow, w_glow, w_glow)

    with charts.style():
        figure, axes = charts.subplots(*boson_pulses_size, nrows=4, ncols=2, sharex=True)
        figure.patch.set_facecolor(obsidian_bg)
        figure.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03, hspace=0.14, wspace=0.04)
        lines, fills, cones = {}, {}, {}
        for column in range(2):
            for row, colour in enumerate(lane_colours):
                axis = axes[row, column]
                axis.set_facecolor(obsidian_bg)
                axis.set_xlim(-x_limit, x_limit)
                axis.set_ylim(-slope_scale, slope_scale)
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
                axis.axhline(0.0, color=baseline_colour, linewidth=0.8, zorder=1)
                cones[row, column] = (
                    axis.axvline(0.0, color=light_cone_colour, linestyle="--", linewidth=0.9, alpha=0.5, zorder=2),
                    axis.axvline(0.0, color=light_cone_colour, linestyle="--", linewidth=0.9, alpha=0.5, zorder=2),
                )
                lines[row, column], = axis.plot(coords, np.zeros_like(coords), color=colour, linewidth=1.6, zorder=4)
                fills[row, column] = axis.fill_between(coords, 0.0, np.zeros_like(coords), color=colour, alpha=0.28, linewidth=0)

        figure.canvas.draw()
        for frame_index, slope in enumerate(slopes):
            # Read the covariant slope along each internal direction by pairing at the render boundary.
            profiles = (slope & readings).batch().to_array()                  # [2, 4, E]
            front = frame_index * frame_dt
            for column in range(2):
                for row, colour in enumerate(lane_colours):
                    axis = axes[row, column]
                    lines[row, column].set_ydata(profiles[column, row])
                    fills[row, column].remove()
                    fills[row, column] = axis.fill_between(coords, 0.0, profiles[column, row], color=colour, alpha=0.28, linewidth=0)
                    cones[row, column][0].set_xdata([-front, -front])
                    cones[row, column][1].set_xdata([front, front])
            yield capture(figure)
        plt.close(figure)


def neutral_current_frames(
    positions: core.Position,
    view: tuple[float, float],
    hill: core.Scalar,
    densities: Iterable[core.Scalar],
) -> Iterator[np.ndarray]:
    """Yields `uint8` RGB frames of four packets at rest beside a hill of `Z` boson field, a
    neutrino, an electron, an up quark, and a down quark, one lane each (`[4] Scalar+[V]` a frame),
    over the hill drawn as a dome."""
    coords = (core.mv.z & positions.batch()).to_array()                       # [V]
    hill_profile = hill.batch().to_array()                                    # [V]
    dome = 0.94 * hill_profile / hill_profile.max()                           # [V]
    lane_colours = (w_glow, down_edge, up_edge, higgs_glow)
    with charts.style():
        figure, axes = charts.subplots(*chirality_size, nrows=4, sharex=True)
        figure.patch.set_facecolor(obsidian_bg)
        figure.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02, hspace=0.08)
        fills, lines = [], []
        for axis, colour in zip(axes, lane_colours):
            axis.set_facecolor(obsidian_bg)
            axis.set_xlim(*view)
            axis.set_ylim(-0.04, 1.1)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            axis.fill_between(coords, 0.0, dome, color=barrier_fill, alpha=0.2, linewidth=0, zorder=1)
            axis.plot(coords, dome, color=barrier_edge, linestyle="--", linewidth=1.2, alpha=0.7, zorder=2)
            axis.axhline(0.0, color=baseline_colour, linewidth=0.9, zorder=2)
            fills.append(axis.fill_between(coords, 0.0, np.zeros_like(coords), color=colour, alpha=0.5, linewidth=0))
            lines.append(axis.plot(coords, np.zeros_like(coords), color=colour, linewidth=1.6, zorder=4)[0])
        figure.canvas.draw()
        densities = iter(densities)
        first = next(densities)
        # The first frame sets each lane's height, so a packet that spreads also flattens.
        scale = first.batch().to_array().max(axis=-1, keepdims=True)          # [4, 1]
        for density in itertools.chain([first], densities):
            heights = 0.9 * density.batch().to_array() / scale                # [4, V]
            for index, (axis, colour) in enumerate(zip(axes, lane_colours)):
                fills[index].remove()
                fills[index] = axis.fill_between(coords, 0.0, heights[index], color=colour, alpha=0.5, linewidth=0, zorder=3)
                lines[index].set_ydata(heights[index])
            yield capture(figure)
        plt.close(figure)


def massive_neutrino_frames(
    positions: core.Position,
    view: tuple[float, float],
    light_start: float,
    frame_dt: float,
    halves: Iterable[tuple[core.Scalar, core.Scalar]],
) -> Iterator[np.ndarray]:
    """Yields `uint8` RGB frames of neutrinos of several masses moving along the line, one lane
    each, the density of each one's left-handed half in blue under its right-handed half in gold
    (`[n_masses] Scalar+[V]` each a frame), beside a guide moving at the speed of light."""
    coords = (core.mv.z & positions.batch()).to_array()                       # [V]
    halves = iter(halves)
    first = next(halves)
    # The first frame sets each lane's height, so a packet that spreads also flattens.
    scale = (first[0] + first[1]).batch().to_array().max(axis=-1, keepdims=True)  # [n_masses, 1]
    with charts.style():
        figure, axes = charts.subplots(*chirality_size, nrows=len(scale), sharex=True)
        figure.patch.set_facecolor(obsidian_bg)
        figure.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02, hspace=0.08)
        fronts, left_fills, right_fills = [], [], []
        for axis in axes:
            axis.set_facecolor(obsidian_bg)
            axis.set_xlim(*view)
            axis.set_ylim(-0.04, 1.1)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            axis.axhline(0.0, color=baseline_colour, linewidth=0.9, zorder=1)
            fronts.append(axis.axvline(light_start, color=light_cone_colour, linestyle="--", linewidth=0.9, alpha=0.5, zorder=2))
            left_fills.append(axis.fill_between(coords, 0.0, np.zeros_like(coords), linewidth=0))
            right_fills.append(axis.fill_between(coords, 0.0, np.zeros_like(coords), linewidth=0))
        figure.canvas.draw()
        for frame_index, (left_density, right_density) in enumerate(itertools.chain([first], halves)):
            left_heights = 0.9 * left_density.batch().to_array() / scale      # [n_masses, V]
            total_heights = left_heights + 0.9 * right_density.batch().to_array() / scale  # [n_masses, V]
            front_place = light_start + frame_index * frame_dt
            for index, axis in enumerate(axes):
                left_fills[index].remove()
                right_fills[index].remove()
                left_fills[index] = axis.fill_between(coords, 0.0, left_heights[index], color=down_colour, alpha=0.75, linewidth=0, zorder=3)
                right_fills[index] = axis.fill_between(coords, left_heights[index], total_heights[index], color=up_colour, alpha=0.85, linewidth=0, zorder=3)
                fronts[index].set_xdata([front_place, front_place])
            yield capture(figure)
        plt.close(figure)


def chirality_barrier_frames(
    positions: core.Position,
    w_profile: core.Scalar,
    states: Iterable[core.Fermion],
) -> Iterator[np.ndarray]:
    """Yields `[300, 560, 3]` `uint8` RGB frames of a left-handed down-type fermion packet (top)
    converting from cobalt into amber-gold inside an amethyst `W` boson barrier above its
    right-handed spatial mirror (bottom) passing through unchanged, the two packets at the vertices
    (`[2] Fermion+[V]` a frame)."""
    coords = (core.mv.z & positions.batch()).to_array()                       # [V]
    profile_arr = w_profile.batch().to_array()                                # [V]
    z_limit = float(np.abs(coords).max())
    y_top = 1.22
    barrier_norm = profile_arr / max(float(profile_arr.max()), 1e-12)
    barrier_dome = 0.94 * barrier_norm

    with charts.style():
        figure, axes = charts.subplots(*chirality_size, nrows=2, sharex=True)
        figure.patch.set_facecolor(obsidian_bg)
        figure.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.03, hspace=0.14)

        down_fills = []
        up_fills = []
        down_lines = []
        up_lines = []
        total_lines = []
        total_glows = []
        for index, axis in enumerate(axes):
            axis.set_facecolor(obsidian_bg)
            axis.set_xlim(-z_limit, z_limit)
            axis.set_ylim(-0.04, y_top)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if index == 1:
                axis.axhline(y_top * 0.99, color=lane_divider, linewidth=1.1, zorder=0)
            # Layered smooth amethyst domes depict the localized W boson barrier.
            for scale, alpha in ((1.00, 0.16), (0.82, 0.18), (0.58, 0.18)):
                axis.fill_between(
                    coords, 0.0, scale * barrier_dome,
                    color=barrier_fill, alpha=alpha, linewidth=0, zorder=1,
                )
            axis.plot(
                coords, barrier_dome, color=barrier_edge,
                linestyle="--", linewidth=1.2, alpha=0.72, zorder=2,
            )
            axis.axhline(0.0, color=baseline_colour, linewidth=0.9, zorder=2)

            zeros = np.zeros_like(coords)
            d_fill = axis.fill_between(coords, 0.0, zeros, color=down_colour, alpha=0.58, linewidth=0, zorder=3)
            u_fill = axis.fill_between(coords, 0.0, zeros, color=up_colour, alpha=0.72, linewidth=0, zorder=4)
            d_line, = axis.plot(coords, zeros, color=down_edge, linewidth=1.1, alpha=0.80, zorder=5)
            u_line, = axis.plot(coords, zeros, color=up_edge, linewidth=1.1, alpha=0.88, zorder=6)
            t_glow, = axis.plot(coords, zeros, color=down_edge, linewidth=3.8, alpha=0.24, zorder=7)
            t_line, = axis.plot(coords, zeros, color=down_edge, linewidth=1.8, zorder=8)
            down_fills.append(d_fill)
            up_fills.append(u_fill)
            down_lines.append(d_line)
            up_lines.append(u_line)
            total_lines.append(t_line)
            total_glows.append(t_glow)

        figure.canvas.draw()
        peak_scale = None
        for pair in states:
            up_raw, down_raw = core.flavor_densities(pair)                    # [2] Scalar+[V], [2] Scalar+[V]
            up_pair = up_raw.batch().to_array()                               # [2, V]
            down_pair = down_raw.batch().to_array()                           # [2, V]
            for index, axis in enumerate(axes):
                up_vals = up_pair[index]                                      # [V]
                down_vals = down_pair[index]                                  # [V]
                total_vals = up_vals + down_vals
                if peak_scale is None:
                    peak_scale = max(float(total_vals.max()), 1e-12)
                up_scaled = up_vals / peak_scale
                down_scaled = down_vals / peak_scale
                total_scaled = total_vals / peak_scale
                up_share = float(up_vals.sum() / max(float(total_vals.sum()), 1e-12))
                envelope_colour = blend_packet_colour(up_share)

                down_fills[index].remove()
                up_fills[index].remove()
                down_fills[index] = axis.fill_between(
                    coords, 0.0, down_scaled, color=down_colour, alpha=0.58, linewidth=0, zorder=3,
                )
                up_fills[index] = axis.fill_between(
                    coords, 0.0, up_scaled, color=up_colour, alpha=0.72, linewidth=0, zorder=4,
                )
                # Mask sub-threshold tails on the secondary flavour line so the baseline stays clean.
                down_lines[index].set_ydata(np.where(down_scaled > 0.015, down_scaled, np.nan))
                up_lines[index].set_ydata(np.where(up_scaled > 0.015, up_scaled, np.nan))
                total_glows[index].set_ydata(total_scaled)
                total_glows[index].set_color(envelope_colour)
                total_lines[index].set_ydata(total_scaled)
                total_lines[index].set_color(envelope_colour)
            yield capture(figure)
        plt.close(figure)


def _draw_masses(ax_mass, sin2_sweep: np.ndarray, mass_sweep: core.Scalar, rho_sweep: core.Scalar, sin2_exp: float) -> None:
    """Draws the masses of the photon and the Z boson as shares of the W mass against the mixing angle."""
    masses = mass_sweep.to_array()                                            # [n_angles, 4]
    rhos = rho_sweep.to_array()                                               # [n_angles]
    m_w_ref = masses[:, 1]
    ratio_gamma = masses[:, 0] / m_w_ref
    ratio_w = masses[:, 1] / m_w_ref
    ratio_z = masses[:, 3] / m_w_ref

    ax_mass.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    ax_mass.axvline(sin2_exp, color="#64748b", linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax_mass.plot(sin2_sweep, ratio_z, color=z_colour, zorder=3)
    ax_mass.plot(sin2_sweep, ratio_w, color=w_colour, zorder=3)
    ax_mass.plot(sin2_sweep, ratio_gamma, color=photon_colour, zorder=3)
    sample_idx = np.linspace(1, len(sin2_sweep) - 2, 7, dtype=int)
    ax_mass.plot(
        sin2_sweep[sample_idx], rhos[sample_idx], linestyle="none", marker="D",
        markerfacecolor="white", markeredgecolor=ink_colour, markersize=charts.MARKER_SIZE * 0.9, zorder=4,
    )
    mz_exp = 1.0 / np.sqrt(1.0 - sin2_exp)
    ax_mass.plot(
        [sin2_exp, sin2_exp, sin2_exp], [0.0, 1.0, mz_exp], linestyle="none", marker="o",
        color=ink_colour, markeredgecolor="white", markeredgewidth=0.6, zorder=5,
    )
    ax_mass.text(0.32, 1.56, r"$m_Z / m_W$", color=z_colour, ha="left", va="bottom")
    ax_mass.text(0.40, 0.87, r"$m_W,\;\rho = 1$", color=w_colour, ha="left", va="top")
    ax_mass.text(0.45, 0.09, r"$m_\gamma = 0$", color=photon_colour, ha="left", va="bottom")
    ax_mass.text(sin2_exp + 0.02, 1.84, "0.2312", color="#475569", ha="left", va="top")
    ax_mass.set_xlim(0.0, 0.68)
    ax_mass.set_ylim(-0.12, 1.94)
    ax_mass.set_xticks([0.0, sin2_exp, 0.6])
    ax_mass.set_xticklabels(["0", "0.23", "0.6"])
    ax_mass.set_yticks([0.0, 1.0, 1.8])
    ax_mass.set_xlabel(r"$\sin^2\theta_W$")
    ax_mass.set_ylabel(r"mass ratio, $\rho$")
    plain_axes(ax_mass)


def _draw_dispersion(ax_disp, wavenumbers: np.ndarray, measured_omegas: core.Scalar, exact_masses: core.Scalar) -> None:
    """Draws the squared oscillation rate of each boson field against squared wavenumber over the
    lines given by the exact boson masses."""
    omegas_sq = measured_omegas.squared().to_array()                          # [4, n_modes]
    m_exact = exact_masses.to_array()                                         # [4]

    k_sq = wavenumbers ** 2
    k_line = np.linspace(0.0, float(k_sq[-1]) * 1.04, 100)
    disp_colours = (photon_colour, w_colour, z_colour, higgs_colour)
    disp_labels = (r"$\gamma$", r"$W$", r"$Z$", r"$h$")
    label_offsets = (-0.55, -0.35, 0.18, 0.42)
    stride = max(len(wavenumbers) // 8, 1)
    show_idx = np.arange(0, len(wavenumbers), stride)
    for index, (colour, label, offset) in enumerate(zip(disp_colours, disp_labels, label_offsets)):
        ax_disp.plot(k_line, k_line + m_exact[index] ** 2, color=colour, zorder=2)
        ax_disp.plot(
            k_sq[show_idx], omegas_sq[index, show_idx], linestyle="none", marker="o",
            markerfacecolor="white", markeredgecolor=colour, markeredgewidth=1.2,
            markersize=charts.MARKER_SIZE * 0.95, zorder=3,
        )
        end_y = float(k_line[-1] + m_exact[index] ** 2) + offset
        ax_disp.text(float(k_line[-1]) + 0.18, end_y, label, color=colour, ha="left", va="center")
    ax_disp.set_xlim(-0.30, float(k_line[-1]) + 1.35)
    ax_disp.set_ylim(-0.40, float(k_line[-1] + m_exact[3] ** 2) + 1.05)
    ax_disp.set_xticks([0, 3, 6])
    ax_disp.set_yticks([0, 4, 8])
    ax_disp.set_xlabel(r"$k^2$")
    ax_disp.set_ylabel(r"$\omega^2(k)$")
    plain_axes(ax_disp)


def _draw_handedness(ax_chiral, z_left_couplings: core.Scalar, z_right_couplings: core.Scalar, flip_probabilities: core.Scalar) -> None:
    """Draws the Z boson's pull on the left-handed and right-handed halves of four fermions over
    the left-handed and right-handed W-barrier conversion shares."""
    g_left = z_left_couplings.to_array()                                      # [4]
    g_right = z_right_couplings.to_array()                                    # [4]
    flips = flip_probabilities.to_array()                                     # [2]

    y_rows = np.array([5.3, 4.3, 3.3, 2.3, 0.95, -0.05])
    bar_h = 0.34
    ax_chiral.axvline(0.0, color="#64748b", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax_chiral.axhline(1.62, color="#cbd5e1", linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=0)
    ax_chiral.barh(y_rows[:4] + 0.18, g_left, height=bar_h, color=down_colour, alpha=0.88, zorder=2)
    ax_chiral.barh(y_rows[:4] - 0.18, g_right, height=bar_h, color=up_colour, alpha=0.90, zorder=2)
    # Mark exact zero for sterile nu_R so its vanishing coupling reads unambiguously.
    ax_chiral.plot(
        [g_right[0]], [y_rows[0] - 0.18], linestyle="none", marker="o",
        color=up_colour, markeredgecolor="white", markeredgewidth=0.6, zorder=4,
    )
    ax_chiral.barh([y_rows[4]], [flips[0]], height=0.46, color=up_colour, alpha=0.92, zorder=2)
    ax_chiral.barh([y_rows[5]], [flips[1]], height=0.46, color=down_colour, alpha=0.92, zorder=2)
    ax_chiral.plot(
        [flips[0], flips[1]], [y_rows[4], y_rows[5]], linestyle="none", marker="o",
        color=ink_colour, markeredgecolor="white", markeredgewidth=0.6, zorder=4,
    )
    ax_chiral.text(0.32, 6.02, r"$g_L$", color=down_colour, ha="center", va="center")
    ax_chiral.text(0.78, 6.02, r"$g_R$", color=up_colour, ha="center", va="center")
    ax_chiral.set_yticks(y_rows)
    ax_chiral.set_yticklabels([r"$\nu$", r"$e$", r"$u$", r"$d$", r"$P_L$", r"$P_R$"])
    ax_chiral.set_xlim(-0.56, 1.15)
    ax_chiral.set_ylim(-0.60, 6.40)
    ax_chiral.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax_chiral.set_xlabel(r"$Z^0$ coupling / $W$ flip")
    plain_axes(ax_chiral)


@charts.style()
def boson_figure(
    sin2_sweep: np.ndarray, mass_sweep: core.Scalar, rho_sweep: core.Scalar, sin2_exp: float,
    wavenumbers: np.ndarray, measured_omegas: core.Scalar, exact_masses: core.Scalar,
) -> Figure:
    """Draws the masses of the photon and the Z boson against the weak mixing angle beside the
    squared dispersion rates of all four boson fields."""
    figure, (ax_mass, ax_disp) = charts.subplots(2 * physics_chart_size[0] // 3, physics_chart_size[1], ncols=2, layout="constrained")
    _draw_masses(ax_mass, sin2_sweep, mass_sweep, rho_sweep, sin2_exp)
    _draw_dispersion(ax_disp, wavenumbers, measured_omegas, exact_masses)
    return figure


def higgs_masses_figure(wavenumbers: np.ndarray, measured_rates: core.Scalar, masses: np.ndarray) -> Figure:
    """Draws the squared oscillation rates of the Higgs field's covariant slope modes along its
    four directions against squared wavenumber (`[2, 4, n_modes] Scalar+`), at zero gauge coupling
    (open) and at full coupling (filled), over the lines given by `(0, m_W, m_Z, m_H)`."""
    rates_sq = measured_rates.squared().to_array()                            # [2, 4, n_modes]
    k_sq = wavenumbers ** 2
    k_line = np.linspace(0.0, float(k_sq[-1]) * 1.04, 100)
    direction_colours = (higgs_colour, z_colour, w_colour, w_colour)
    line_colours = ("#94a3b8", w_colour, z_colour, higgs_colour)
    line_labels = ("0", "W", "Z", "H")
    label_offsets = (0.0, -0.12, 0.14, 0.0)
    with charts.style():
        figure, axis = charts.subplots(300, 260, layout="constrained")
        for mass, colour, label, offset in zip(masses, line_colours, line_labels, label_offsets):
            axis.plot(k_line, k_line + mass ** 2, color=colour, linewidth=1.2, zorder=2)
            axis.text(float(k_line[-1]) * 1.02, float(k_line[-1] + mass ** 2) + offset, label, color=colour, ha="left", va="center")
        for direction, colour in enumerate(direction_colours):
            for strength, face in ((0, "white"), (1, colour)):
                axis.plot(
                    k_sq, rates_sq[strength, direction], linestyle="none", marker="o",
                    markerfacecolor=face, markeredgecolor=colour, markeredgewidth=1.1,
                    markersize=charts.MARKER_SIZE * 0.85, zorder=3,
                )
        axis.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
        axis.set_xlim(0.0, float(k_line[-1]) * 1.12)
        axis.set_ylim(0.0, float(k_line[-1] + masses[-1] ** 2) * 1.05)
        axis.set_xlabel("squared wavenumber")
        axis.set_ylabel("squared rate")
        plain_axes(axis)
    return figure


def neutral_drift_figure(vector_couplings: np.ndarray, drifts: core.Scalar) -> Figure:
    """Draws the centre-of-mass drift of each fermion at rest beside the Z boson hill
    (`[4] Scalar+`) against the Z boson's average coupling across its two halves, for the neutrino,
    the electron, the up quark, and the down quark."""
    drift = drifts.to_array()                                                 # [4]
    colours = (w_colour, down_colour, up_colour, higgs_colour)
    labels = ("ν", "e", "u", "d")
    with charts.style():
        figure, axis = charts.subplots(300, 240, layout="constrained")
        reach = 1.3 * float(np.abs(vector_couplings).max())
        slope = float(drift[0] / vector_couplings[0])
        axis.plot([-reach, reach], [-reach * slope, reach * slope], color="#94a3b8", linewidth=1.2, zorder=1)
        axis.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
        axis.axvline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
        for coupling, distance, colour, label in zip(vector_couplings, drift, colours, labels):
            axis.plot([coupling], [distance], marker="o", color=colour, markersize=charts.MARKER_SIZE, zorder=3)
            axis.annotate(label, (coupling, distance), textcoords="offset points", xytext=(6, -12), color=colour)
        axis.set_xlim(-reach, reach)
        axis.set_xlabel("pull of the Z")
        axis.set_ylabel("drift")
        plain_axes(axis)
    return figure


def right_share_figure(speeds: core.Scalar, right_shares: core.Scalar) -> Figure:
    """Draws the share of each neutrino's density in its right-handed half (`[n_masses] Scalar+`)
    against its speed (`[n_masses] Scalar+`) over the reference line `(1 - v) / 2`."""
    speed = speeds.to_array()                                                 # [n_masses]
    share = right_shares.to_array()                                           # [n_masses]
    line = np.linspace(0.0, 1.0, 50)
    with charts.style():
        figure, axis = charts.subplots(300, 240, layout="constrained")
        axis.plot(line, (1 - line) / 2, color="#94a3b8", linewidth=1.2, zorder=1)
        axis.plot(speed, share, linestyle="none", marker="o", color=up_colour, markersize=charts.MARKER_SIZE, zorder=3)
        axis.set_xlim(0.0, 1.05)
        axis.set_ylim(0.0, 0.55)
        axis.set_xticks([0, 1])
        axis.set_yticks([0, 0.5])
        axis.set_xlabel("speed")
        axis.set_ylabel("right-handed share")
        plain_axes(axis)
    return figure


@charts.style()
def handedness_figure(z_left_couplings: core.Scalar, z_right_couplings: core.Scalar, flip_probabilities: core.Scalar) -> Figure:
    """Draws the Z boson's coupling on each half of four fermions over the W-barrier conversion
    share for a left-handed and a right-handed packet."""
    figure, ax_chiral = charts.subplots(physics_chart_size[0] // 3, physics_chart_size[1], layout="constrained")
    _draw_handedness(ax_chiral, z_left_couplings, z_right_couplings, flip_probabilities)
    return figure


@charts.style()
def physics_tests_figure(
    sin2_sweep: np.ndarray,
    mass_sweep: core.Scalar,
    rho_sweep: core.Scalar,
    sin2_exp: float,
    wavenumbers: np.ndarray,
    measured_omegas: core.Scalar,
    exact_masses: core.Scalar,
    z_left_couplings: core.Scalar,
    z_right_couplings: core.Scalar,
    flip_probabilities: core.Scalar,
) -> Figure:
    """Draws the three-panel electroweak verification chart showing boson mass ratios and
    `rho == 1` against the weak mixing angle on the left, live squared dispersion frequencies
    against mass lines in the centre, and chiral Z couplings beside the weak flavour-flip contrast
    on the right."""
    figure, (ax_mass, ax_disp, ax_chiral) = charts.subplots(
        *physics_chart_size,
        ncols=3,
        gridspec_kw={"width_ratios": [1.05, 1.05, 1.05]},
        layout="constrained",
    )
    _draw_masses(ax_mass, sin2_sweep, mass_sweep, rho_sweep, sin2_exp)
    _draw_dispersion(ax_disp, wavenumbers, measured_omegas, exact_masses)
    _draw_handedness(ax_chiral, z_left_couplings, z_right_couplings, flip_probabilities)
    return figure
