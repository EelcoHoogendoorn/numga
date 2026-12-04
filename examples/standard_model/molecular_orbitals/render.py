"""This module renders relativistic molecular orbitals from inside their periodic box and plots shared-style physics charts.

An electron's components sit on the cells of the torus, half a step apart along the axes their cells span. At the render boundary its signed scalar parts on the three kinds of edge, the electron's components through `xt`, `yt` and `zt`, and every component that enters its probability density are brought to the vertices by a shift in the torus's Fourier basis and read `refinement` times as finely in the same pass (`examples.util.staggered`), before magnitudes are taken, and traced by `numga.render.volumes` from a stationary eye. Each state is drawn either as a volume with the three edge components coloured red, green, and blue all the way through, or as the surface on which its probability density crosses a threshold level, coloured by the three components there. A grey ball marks each nucleus, which is a fixed source of the potential rather than a field of its own. The eye's rays end before reaching periodic images of the molecule, and reference box edges run through the molecule's middle. All animation frames carry no baked text and are native-pixel `uint8` RGB arrays.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
import subprocess

from matplotlib.figure import Figure
import numpy as np

from examples import PLOT_DIR
from examples.standard_model.molecular_orbitals import core
from examples.util import charts, staggered
from numga import stack
from numga.chains import MultiChain
from numga.render import volumes
from numga.topology import Cubical

# Shared styling and panel sizes.
panel_gap = 2
gap_rgb = np.array([16, 18, 26], dtype=np.uint8)                              # [3]
spectrum_chart_size = (520, 260)
loop_chart_size = (320, 240)

# How many times as finely as the vertices the electron is read before ray tracing.
refinement = 2
# The four internal blades an even element of `t- s+ a+` has a component on.
internal_blades = stack((core.mv.scalar(), core.mv.ts, core.mv.ta, core.mv.sa))   # [4] Electron+
# Stationary eye bearing across the bond and from above. The eye stands at `eye_share` of the box's width across the
# bond from the molecule's middle, and its rays end `reach_share` of that width behind the middle, short of the
# molecule's periodic image there.
camera_azimuth = np.radians(58.0)
camera_elevation = np.radians(-24.0)
eye_share, reach_share = 0.95, 0.45
# For the gallery and the closeup: half the width of the scene that a panel frames at the molecule's middle, and how
# far the eye is raised so that the orbital, whose near side shows larger, sits in the middle of its panel.
gallery_frame, gallery_lift = 6.6, 0.7
closeup_frame, closeup_lift = 6.6, 0.7
# Volume transfer settings: exposure floor share below which a component is transparent, and optical density.
volume_floor, volume_opacity = 0.35, 0.8
# Surface transfer settings: peak density threshold share, and optical density per box length.
iso_level_fraction, surface_opacity = 0.28, 400.0
# Nuclear marker ball radius, colour ink, and relief height above the surface level.
nuclear_draw_radius = 0.50
nuclear_ink = np.array([0.80, 0.80, 0.76])                                    # [3]
nuclear_height = 2.0
exposure_percentile = 99.4

local_gallery_panel = (160, 160)
cinema_gallery_gif_panel = (280, 280)
cinema_gallery_mp4_panel = (480, 480)
local_closeup_panel = (180, 180)
cinema_closeup_gif_panel = (300, 300)
cinema_closeup_mp4_panel = (480, 480)

# Chart palette on a light chart background.
color_1s_g = "#2563eb"
color_1s_u = "#60a5fa"
color_2p_pi_u = "#059669"
color_2p_pi_u_so = "#10b981"
color_2p_sig_g = "#dc2626"
color_2s_g = "#7c3aed"
color_2p_pi_g = "#d97706"
color_ink = "#0f172a"
spread_chart_size = (460, 300)


# --- plumbing -------------------------------------------------------------------------
def edge_readings(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The signed scalar parts of `electron` (`[...] MultiChain`) on the edges along `x`, `y` and `z`, its components through `xt`, `yt` and `zt`, brought to the vertices and read `factor` times as finely (`[..., 3, *shape * factor]`)."""
    scalars = np.asarray(electron[1].select[0].batch().to_array(), dtype=np.float64)   # [..., E]
    return staggered.brought_to_sites(scalars, cubical, 1, factor)


def read_edges(electron: MultiChain, cubical: Cubical) -> np.ndarray:
    """Signed three-channel edge readings of one electron state at places `refinement` times as fine as the vertices of `cubical` (`[*fine_shape, 3]`)."""
    return np.moveaxis(edge_readings(electron, cubical, refinement), 0, -1)


def read_density(electron: MultiChain, cubical: Cubical) -> np.ndarray:
    """The probability density of one electron state (`[*fine_shape]`), every component brought from its cell to common places `refinement` times as fine as the vertices of `cubical` before it is squared."""
    density = 0.0
    for grade, chain in electron.items():
        components = np.asarray(
            (core.electron_duality(internal_blades)[:, None] & chain.batch()[None]).select[0].to_array(),
            dtype=np.float64,
        )                                                                     # [4, N[grade]]
        density = density + (staggered.brought_to_sites(components, cubical, grade, refinement) ** 2).sum(axis=(0, 1))
    return density


def per_mode_exposure(
    electrons: Iterable[MultiChain],
    cubical: Cubical,
    percentile: float,
) -> tuple[float, float]:
    """Calibration sets a fixed RGB exposure (`percentile` across active fine places and channels) for an orbital sequence and records the peak probability density of its first state, since a bound state keeps its density as it turns."""
    electrons = list(electrons)
    reading_samples = []
    for electron in electrons:
        magnitudes = np.abs(read_edges(electron, cubical))                    # [..., 3]
        # Measure percentile over active orbital sites (> 4% of peak) so empty vacuum never skews exposure.
        reading_samples.append(magnitudes[magnitudes.max(axis=-1) > 0.04 * float(magnitudes.max())])
    pooled = np.concatenate(reading_samples, axis=0)                          # [..., 3]
    return float(np.percentile(pooled, percentile)), float(read_density(electrons[0], cubical).max())


def nuclear_balls(
    nuclei: core.Position,
    radius: float,
    cubical: Cubical,
    spacing: float,
) -> np.ndarray:
    """A Gaussian indicator bump of peak one and width `radius` marks each of `nuclei` on the fine periodic grid (`[*fine_shape]`)."""
    coordinates = np.stack(np.meshgrid(*[
        (np.arange(n * refinement) / refinement - n // 2) * spacing for n in cubical.shape
    ], indexing="ij"), axis=-1)                                               # [..., 3]
    places = core.smv.vector(coordinates).dual()                              # [...] Position-
    offsets = places[None] - nuclei[:, None, None, None]                      # [..., ...] Position-
    r_squared = np.asarray((offsets.dual() & offsets).to_array())             # [..., ...]
    return np.exp(-0.5 * r_squared / radius ** 2).sum(axis=0)


# --- single-panel volume and surface rendering ----------------------------------------
def render_state_panel(
    electron: MultiChain,
    cubical: Cubical,
    spacing: float,
    nuclei: core.Position,
    exposure: float,
    density_peak: float,
    panel_size: tuple[int, int],
    surface_mode: bool,
    camera_distance: float,
    half_angle: float,
    lift: float,
    opacity: float = volume_opacity,
    iso_fraction: float = iso_level_fraction,
    azimuth: float = camera_azimuth,
    elevation: float = camera_elevation,
    nuclear_radius: float = nuclear_draw_radius,
) -> np.ndarray:
    """One native `[height, width, 3]` `uint8` RGB panel draws `electron` either as a volume of its three edge components or (`surface_mode`) as the surface on which its probability density crosses `iso_fraction` of `density_peak`."""
    balls = nuclear_balls(nuclei, nuclear_radius, cubical, spacing)           # [...]
    readings = np.concatenate((read_edges(electron, cubical) / exposure, balls[..., None]), axis=-1)   # [..., 4]
    inks = np.concatenate((volumes.blade_inks, nuclear_ink[None]))            # [4, 3]
    # Roll the molecule's center (site `n // 2`) to the box origin so reference grid lines cross the middle.
    to_corner = [-(n // 2) * refinement for n in cubical.shape]

    width, height = panel_size
    periods = spacing * np.asarray(cubical.shape, dtype=float)
    middle = volumes.mv.vector(np.zeros(3)).dual()                            # [] Point-
    reach = camera_distance + reach_share * periods[1]
    level_view = volumes.looking(middle, camera_distance, azimuth, elevation, half_angle, reach, (height, width))
    view = level_view._replace(eye=level_view.eye + level_view.up * lift)
    look = volumes.Look(inks, exposure=1.0, floor=volume_floor, opacity=opacity)
    readings = np.roll(readings, to_corner, axis=(0, 1, 2))
    if surface_mode:
        # The density stands at one on its surface; a nucleus's ball is the same surface around its own bump.
        relief = np.maximum(read_density(electron, cubical) / (iso_fraction * density_peak), nuclear_height * balls)
        crisp = look._replace(opacity=surface_opacity / periods[0])
        return volumes.torus_surface(
            readings, np.roll(relief, to_corner, axis=(0, 1, 2)), 1.0, periods, crisp, view, volumes.Web(), periods,
        )
    return volumes.torus(readings, periods, look, view, volumes.Web(), periods)


# --- multi-panel gallery and closeup generators ---------------------------------------
def animate_gallery(
    states: Iterable[MultiChain],
    calibration: MultiChain,
    cubical: Cubical,
    spacing: float,
    nuclei: core.Position,
    panel_size: tuple[int, int] = local_gallery_panel,
    surface_mode: bool = False,
) -> Iterator[np.ndarray]:
    """Each yielded native `[2 * height + panel_gap, 2 * width + panel_gap, 3]` `uint8` 2x2 gallery frame shows four orbitals (`[4] MultiChain` each frame) from a locked oblique viewpoint, each exposed once from its own turned copies in `calibration` (`[n_samples, 4] MultiChain`)."""
    n_samples = calibration.shape[0]
    exposures, density_peaks = zip(*(
        per_mode_exposure(
            (calibration.map(lambda chain: chain[sample, index]) for sample in range(n_samples)), cubical, exposure_percentile,
        )
        for index in range(4)
    ))

    width, height = panel_size
    camera_distance = eye_share * spacing * cubical.shape[1]
    vertical_divider = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)              # [height, panel_gap, 3]
    horizontal_divider = np.full((panel_gap, 2 * width + panel_gap, 3), gap_rgb, dtype=np.uint8)   # [panel_gap, ..., 3]
    for electrons in states:
        panels = [
            render_state_panel(
                electrons.map(lambda chain: chain[index]), cubical, spacing, nuclei,
                exposures[index], density_peaks[index], panel_size=panel_size, surface_mode=surface_mode,
                camera_distance=camera_distance, half_angle=np.arctan(gallery_frame / camera_distance), lift=gallery_lift,
            )
            for index in range(4)
        ]
        top_row = np.concatenate((panels[0], vertical_divider, panels[1]), axis=1)           # [height, ..., 3]
        bottom_row = np.concatenate((panels[2], vertical_divider, panels[3]), axis=1)        # [height, ..., 3]
        yield np.concatenate((top_row, horizontal_divider, bottom_row), axis=0)


def animate_closeup(
    states: Iterable[MultiChain],
    calibration: MultiChain,
    cubical: Cubical,
    spacing: float,
    nuclei: core.Position,
    frame: float,
    lift: float,
    panel_size: tuple[int, int],
) -> Iterator[np.ndarray]:
    """Each yielded side-by-side native `[height, 2 * width + panel_gap, 3]` `uint8` frame places one orbital as a volume of its three edge components on the left beside its constant-density surface on the right from a locked oblique viewpoint, exposed once from its turned copies in `calibration` (`[n_samples] MultiChain`). A panel frames `frame` to either side of the molecule's middle, from an eye raised by `lift`."""
    exposure, density_peak = per_mode_exposure(
        (calibration.map(lambda chain: chain[sample]) for sample in range(calibration.shape[0])), cubical, exposure_percentile,
    )
    width, height = panel_size
    camera_distance = eye_share * spacing * cubical.shape[1]
    divider = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)        # [height, panel_gap, 3]
    for electron in states:
        left, right = (
            render_state_panel(
                electron, cubical, spacing, nuclei, exposure, density_peak, panel_size=panel_size, surface_mode=surface_mode,
                camera_distance=camera_distance, half_angle=np.arctan(frame / camera_distance), lift=lift,
            )
            for surface_mode in (False, True)
        )                                                                     # [height, width, 3] each
        yield np.concatenate((left, divider, right), axis=1)


def save_mp4(
    frames: Iterable[np.ndarray],
    name: str,
    width: int,
    height: int,
    fps: int = 25,
    crf: int = 16,
) -> Path:
    """This helper streams native `[height, width, 3]` `uint8` RGB frames into a true-colour H.264 MP4 movie at `PLOT_DIR/<name>.mp4`."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{name}.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", str(crf), "-preset", "medium", "-movflags", "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        proc.stdin.close()
    finally:
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with status {ret} while writing {path}")
    print(f"Saved {path}")
    return path


# --- shared-style physics charts ---------------------------------------------------------
def block_range(energies: core.Scalar) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean, the lowest and the highest of a level's energies over its symmetry blocks (`[...]` each, from `[..., n_blocks] Scalar+`)."""
    values = np.asarray(energies.to_array(), dtype=np.float64)                # [..., n_blocks]
    return values.mean(axis=-1), values.min(axis=-1), values.max(axis=-1)


def spectrum_figure(
    mass: float,
    nuclear_radii: np.ndarray,
    single_2s12: core.Scalar,
    single_2p12: core.Scalar,
    single_2p32: core.Scalar,
    separations: np.ndarray,
    mol_1s_g: core.Scalar,
    mol_1s_u: core.Scalar,
    mol_2p_pi_u12: core.Scalar,
    mol_2p_pi_u32: core.Scalar,
    mol_2sig_g: core.Scalar,
    mol_3sig_g: core.Scalar,
    mol_2p_pi_g: core.Scalar,
    render_separation: float,
) -> Figure:
    """A two-panel chart plots the spin-orbit and finite-size differences of one nucleus's `n = 2` shells against its radius, and the levels of two nuclei against their separation with the `2 sigma_g / 3 sigma_g` avoided crossing. Each level is the mean over its symmetry blocks (`[..., n_blocks] Scalar+`), and a band around a difference of two levels reaches from the least to the greatest difference between their copies."""
    (e_2s12, low_2s12, high_2s12), (e_2p12, low_2p12, high_2p12), (e_2p32, low_2p32, high_2p32) = (
        block_range(energies) for energies in (single_2s12, single_2p12, single_2p32)
    )

    with charts.style():
        fig, axes = charts.subplots(*spectrum_chart_size, ncols=2, layout="constrained")

        # One nucleus: the spin-orbit difference `2p_3/2 - 2p_1/2` and the finite-size difference `2s_1/2 - 2p_1/2`.
        for upper, low, high, style, colour, label in (
            (e_2p32, low_2p32, high_2p32, "o-", color_2p_sig_g, r"$2p_{3/2} - 2p_{1/2}$"),
            (e_2s12, low_2s12, high_2s12, "s--", color_1s_g, r"$2s_{1/2} - 2p_{1/2}$"),
        ):
            axes[0].fill_between(nuclear_radii, low - high_2p12, high - low_2p12, color=colour, alpha=0.2, lw=0)
            axes[0].plot(nuclear_radii, upper - e_2p12, style, color=colour, label=label)
        axes[0].axhline(0.0, color=color_ink, lw=0.7, alpha=0.35)
        axes[0].set_xlabel("nuclear radius")
        axes[0].set_ylabel("energy difference")
        axes[0].set_xticks(nuclear_radii)
        axes[0].legend(frameon=False, loc="lower left")

        # Two nuclei: the levels against the separation.
        for energies, style, colour, label in (
            (mol_1s_g, "o-", color_1s_g, r"$1s\sigma_g$"), (mol_1s_u, "o--", color_1s_u, r"$1s\sigma_u^*$"),
            (mol_2p_pi_u12, "^-", color_2p_pi_u, r"$2p\pi_u$"), (mol_2p_pi_u32, "v:", color_2p_pi_u_so, None),
            (mol_2sig_g, "d-", color_2s_g, r"$2\sigma_g$"), (mol_3sig_g, "s-", color_2p_sig_g, r"$3\sigma_g$"),
            (mol_2p_pi_g, "D--", color_2p_pi_g, r"$2p\pi_g^*$"),
        ):
            axes[1].plot(separations, block_range(energies)[0], style, color=colour, label=label)
        axes[1].axhline(mass, color=color_ink, lw=0.8, ls=":", alpha=0.5)
        axes[1].axvline(render_separation, color=color_ink, lw=0.8, ls="--", alpha=0.4)
        # Room below the lowest level for the legend.
        axes[1].set_ylim(bottom=block_range(mol_1s_g)[0].min() - 0.22)
        axes[1].set_xlabel("separation of the nuclei")
        axes[1].set_ylabel("energy")
        axes[1].legend(
            frameon=False, ncol=2, loc="lower right",
            handlelength=1.1, handletextpad=0.35, columnspacing=0.6, labelspacing=0.2,
        )
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        return fig


def loop_figure(
    phase_turns: np.ndarray,
    step_errors: core.Scalar,
    density_changes: core.Scalar,
    norm_drifts: core.Scalar,
) -> Figure:
    """A chart plots, for an orbital made of exact modes of the leapfrog and stepped through its loop, against the turns of its phase (`[n_frames]`), its distance from the same state turned in `sa`, the change of its density summed over the cells, and the drift of its norm (`[n_frames] Scalar+` each), from the first step on."""
    errors, changes, drifts = (
        np.asarray(readout.to_array(), dtype=np.float64).ravel() for readout in (step_errors, density_changes, norm_drifts)
    )                                                                         # [n_frames] each
    with charts.style():
        fig, ax = charts.subplots(*loop_chart_size, layout="constrained")
        ax.semilogy(phase_turns[1:], errors[1:], "-", color=color_2p_sig_g, label="distance from the turned state")
        ax.semilogy(phase_turns[1:], changes[1:], ":", color=color_1s_g, label="change of the density")
        ax.semilogy(phase_turns[1:], drifts[1:], "--", color=color_2p_pi_u, label="drift of the norm")
        ax.set_xlabel("turns of the phase")
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        return fig


def spread_figure(radii_in_cells: np.ndarray, gerade: core.Scalar, ungerade: core.Scalar) -> Figure:
    """A chart plots how far the copies of each level lie apart, the highest less the lowest of its energies over the symmetry blocks of its parity (`[n_shapes, n_levels, n_blocks] Scalar+` for the gerade and the ungerade levels of two nuclei), against the nuclear radius in cells, beside the least difference between neighbouring levels of one parity, which the spread has to stay below for a level to be told from the next."""
    with charts.style():
        fig, ax = charts.subplots(*spread_chart_size, layout="constrained")
        for energies, colour, parity in ((gerade, color_1s_g, "gerade"), (ungerade, color_2p_pi_u, "ungerade")):
            levels, lowest, highest = block_range(energies)                   # [n_shapes, n_levels] each
            ax.semilogy(radii_in_cells, highest - lowest, "o-", color=colour, lw=1.0, ms=3, alpha=0.7)
            ax.semilogy(radii_in_cells, np.diff(levels, axis=1).min(axis=1), "--", color=colour)
            ax.plot([], [], "o-", color=colour, lw=1.0, ms=3, label=f"copies, {parity}")
            ax.plot([], [], "--", color=colour, label=f"nearest levels, {parity}")
        ax.set_xlabel("nuclear radius in cells")
        ax.set_ylabel("energies apart")
        ax.set_xticks(np.round(radii_in_cells, 2))
        # Room above the curves for the legend.
        ax.set_ylim(top=1.0)
        ax.legend(frameon=False, loc="upper right", ncol=2, columnspacing=1.0, handlelength=1.6)
        ax.spines[["top", "right"]].set_visible(False)
        return fig
