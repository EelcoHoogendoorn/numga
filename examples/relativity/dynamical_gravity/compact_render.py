"""Pictures of gravitational waves on a compact circle and the geometry they traverse."""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import LinearSegmentedColormap

from examples.util import charts
from examples.util.animation import capture, save_figure

from .compact import core
from .geon import Profile


@charts.style()
def radial_family(profiles: list[Profile], selected: tuple[int, int]) -> None:
    """The two highlighted central shears pick out the radial profiles on the right."""
    figure, (mass_axis, field_axis) = charts.subplots(700, 290, ncols=2, layout="constrained")
    strengths = [p.shear[0] for p in profiles]
    masses = [p.spatial_mass for p in profiles]
    mass_axis.plot(strengths, masses, "o-", color="#1f5a99", label="spatial rulers")
    mass_axis.plot(strengths, [p.clock_mass for p in profiles], "--", color="#07877a", label="clocks")
    mass_axis.legend(frameon=False, loc="lower right")
    mass_axis.set(xlabel="central shear", ylabel="mass")
    field_axis.axhline(1, color="#94a3b8", linewidth=1)
    for index, style, colour in zip(selected, ("-", "--"), ("#1f5a99", "#b2182b")):
        mass_axis.plot(strengths[index], masses[index], "s", color=colour, markersize=7)
        profile = profiles[index]
        for values, name, ink in ((profile.shear, "shear", "#7570b3"),
                                  (profile.clock, "clock rate", "#1f5a99"),
                                  (profile.stretch, "circle stretch", "#d95f02")):
            field_axis.plot(profile.radius, values, style, color=ink,
                            label=name if style == "-" else None)
    field_axis.set(xlabel="radius", xlim=(0, 8), ylim=(0, 1.6))
    field_axis.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.06))
    for axis in (mass_axis, field_axis):
        axis.spines[["top", "right"]].set_visible(False)
    save_figure(figure, "kk_geon_radial_family")
    plt.close(figure)


packet_colors = ("#315ca4", "#07877a", "#c64826")


def packet_frames(positions: core.Scalar, relative: core.Scalar) -> Iterator[np.ndarray]:
    """The shear profiles share a scale fixed by their initial peaks."""
    x = np.asarray(positions.to_array())
    profiles = np.asarray(relative.to_array())
    with charts.style():
        figure, axis = charts.subplots(368, 190, layout="constrained")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set(xlabel="x", ylabel="density / initial peak", xlim=(x[0], -x[0]), xticks=np.linspace(x[0], -x[0], 5),
                 ylim=(0, 1.08 * profiles.max()), yticks=[0, 0.5, 1])
        axis.axvline(0, color="#cbd5e1", zorder=0)
        lines = [axis.plot(x, profile, color=color, linestyle=style)[0]
                 for profile, color, style in zip(profiles[0], packet_colors, ("-", "-", "--"))]
        for frame in profiles:
            for line, profile in zip(lines, frame):
                line.set_ydata(profile)
            yield capture(figure)
        plt.close(figure)


@charts.style()
def packet_spread(times: np.ndarray, coordinate_width: core.Scalar, width: core.Scalar,
                  predicted: core.Scalar, retained: core.Scalar, band: float) -> None:
    """Dots show the linear lattice prediction. A dashed curve uses distance along the slice."""
    coordinate = np.asarray(coordinate_width.to_array())
    proper = np.asarray(width.to_array())
    linear = np.asarray(predicted.to_array())
    fraction = np.asarray(retained.to_array())
    print("Final coordinate widths, proper widths, prediction and retained fraction",
          coordinate[-1], proper[-1], linear[-1], fraction[-1])
    figure, (spread, central) = charts.subplots(568, 212, ncols=2, layout="constrained")
    for axis in (spread, central):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set(xlim=(0, times[-1]), ylim=(0, None), xlabel="time")
    for case, color in enumerate(packet_colors):
        spread.plot(times, coordinate[:, case], color=color)
        central.plot(times, fraction[:, case], color=color)
    spread.plot(times, proper[:, -1], "--", color=packet_colors[-1])
    spread.plot(times[::6], linear[::6], "o", color="#273950", markeredgecolor="white", markeredgewidth=0.5)
    spread.set(ylabel="rms width", ylim=(0, 1.07 * proper.max()))
    central.set(ylabel=f"fraction in |x| ≤ {band:g}", ylim=(0, 1), yticks=[0, 0.5, 1])
    save_figure(figure, "kk_packet_width_fine")
    plt.close(figure)


@charts.style()
def packet_geometry(times: np.ndarray, lapse: core.Scalar, circumference: core.Scalar,
                    normal: core.Scalar, spatial: core.Scalar) -> None:
    """Central and distant circles distinguish local changes from overall expansion."""
    clocks = np.asarray(lapse.to_array())
    circles = np.asarray(circumference.to_array())
    hamiltonian = np.asarray(normal.to_array())
    momentum = np.asarray(spatial.to_array())
    center = clocks.shape[-1] // 2
    print("Final lapse, center and edge", clocks[-1, :, center], clocks[-1, :, 0])
    print("Final circumference, center and edge", circles[-1, :, center], circles[-1, :, 0])
    print("Initial relative Hamiltonian and momentum residuals", hamiltonian[0], momentum[0])
    print("Peak relative Hamiltonian and momentum residuals", hamiltonian.max(axis=0), momentum.max(axis=0))
    figure, axes = charts.subplots(562, 365, ncols=2, nrows=2, sharex=True, layout="constrained")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0, times[-1])
    for axis, values, label in zip(axes[0], (clocks, circles), ("mean lapse", "circumference")):
        for case in (1, 2):
            axis.plot(times, values[:, case, center], color=packet_colors[case])
            axis.plot(times, values[:, case, 0], "--", color=packet_colors[case])
        axis.set_ylabel(label)
    for axis, values, label in zip(axes[1], (hamiltonian, momentum), ("Hamiltonian", "momentum")):
        for case, color in enumerate(packet_colors):
            axis.plot(times, values[:, case], color=color)
        axis.set(ylabel=f"relative {label}\nresidual", xlabel="time")
        axis.set_ylim(bottom=0)
    save_figure(figure, "kk_packet_geometry_fine")
    plt.close(figure)


wave_cmap = LinearSegmentedColormap.from_list(
    "kk_wave",
    ["#0c4a6e", "#0284c7", "#7dd3fc", "#f8fafc", "#fdba74", "#ea580c", "#7c2d12"],
)
shear_cmap = LinearSegmentedColormap.from_list(
    "kk_variance",
    ["#0b1020", "#1e3a5f", "#2b6cb0", "#e67e22", "#f6c453", "#fff7d6"],
)
radion_cmap = LinearSegmentedColormap.from_list(
    "kk_radion",
    ["#1b4965", "#62b6cb", "#f4f6f8", "#f4a261", "#c84b31", "#6a1b1a"],
)


def collision_frames(readings: list[tuple[core.Scalar, ...]], lengths: tuple[float, float]) -> Iterator[np.ndarray]:
    """The compact shear variance, compact stretch and mean shear share one spatial window.

    Periodic interpolation samples each plane for display. Colours retain one scale
    throughout the encounter. The outer absorbing region lies outside the picture.
    """
    from scipy.signal import resample

    n_x, n_y = readings[0][0].shape
    length_x, length_y = lengths
    xs = np.linspace(-length_x / 2, length_x / 2, 2 * n_x + 1)
    ys = np.linspace(-length_y / 2, length_y / 2, 2 * n_y + 1)
    half_view = 0.36 * min(lengths)
    # Each colour scale covers the full encounter. Only the four scalar readings
    # per site survive the time step. Interpolation and drawing use one frame at a time.
    variance_limit = max(1e-4, np.percentile([row[0].to_array() for row in readings], 99.8) * 1.10)
    stretch_limit = max(0.03, max(np.abs(row[2].to_array() - 1).max() for row in readings) * 1.05)
    shear_limit = max(0.01, np.percentile([np.abs(row[3].to_array()) for row in readings], 99.8) * 1.15)
    slowest = min(row[1].to_array().min() for row in readings)
    levels = np.linspace(max(slowest + 0.02, 0.2), 0.96, 6)

    with charts.style():
        fig, axes = charts.subplots(780, 285, nrows=1, ncols=3, gridspec_kw={"wspace": 0.08})
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.88)
        # For one compact harmonic its variance is proportional to the squared compact
        # slope. Brightness uses this proxy for the energy in the compact wave.
        panel_titles = ("KK energy & lapse $N$", "Compact swell $s_{ww} - 1$", "Macro GW $h_+$")

        for row in readings:
            fields = np.stack([field.to_array() for field in row])
            planes = resample(resample(fields, 2 * n_x, axis=1), 2 * n_y, axis=2)
            variance, clock, stretch, shear = np.pad(planes, ((0, 0), (0, 1), (0, 1)), mode="wrap")
            variance = np.maximum(variance, 0)
            stretch = stretch - 1

            for ax, title in zip(axes, panel_titles):
                ax.clear()
                ax.set_title(title, pad=6)
                ax.set_xlim(-half_view, half_view)
                ax.set_ylim(-half_view, half_view)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("#cbd5e1")

            axes[0].pcolormesh(xs, ys, variance.T, cmap=shear_cmap, vmin=0.0, vmax=variance_limit, shading="gouraud")
            if levels[0] < levels[-1] and np.min(clock) < levels[-1]:
                axes[0].contour(xs, ys, clock.T, levels=levels, colors="#e2e8f0", linewidths=1.1, alpha=0.65)
            axes[1].pcolormesh(xs, ys, stretch.T, cmap=radion_cmap,
                               vmin=-stretch_limit, vmax=stretch_limit, shading="gouraud")
            axes[1].contour(xs, ys, stretch.T, levels=[0.0], colors="#475569", linewidths=1.1, alpha=0.55)
            axes[2].pcolormesh(xs, ys, shear.T, cmap=wave_cmap, vmin=-shear_limit, vmax=shear_limit, shading="gouraud")
            axes[2].contour(xs, ys, shear.T, levels=[0.0], colors="#334155", linewidths=1.1, alpha=0.55)
            yield capture(fig)
        plt.close(fig)
