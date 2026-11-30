"""This module renders relativistic molecular orbitals from inside their periodic box and plots shared-style physics charts.

An electron state's signed components on three named planes and its probability density are read at the render boundary, upsampled four times by periodic trigonometric interpolation in `numga.render.volumes.upsample` before taking magnitudes, and traced by `numga.render.volumes` from a stationary eye. Each state is drawn either as a volume with the three components coloured red, green, and blue all the way through, or as the surface on which its probability density crosses a threshold level, coloured by the three components there. A grey ball marks each nucleus, which is a fixed source of the potential rather than a field of its own. The eye's rays end before reaching periodic images of the molecule, and reference box edges run through the molecule's middle. All animation frames carry no baked text and are native-pixel `uint8` RGB arrays.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
import subprocess

from matplotlib.figure import Figure
import numpy as np

from examples import PLOT_DIR
from examples.standard_model.molecular_orbitals import core
from examples.util import charts
from numga.render import volumes
from numga.topology import Cubical

# Shared styling and panel sizes.
panel_gap = 2
gap_rgb = np.array([16, 18, 26], dtype=np.uint8)                              # [3]
spectrum_chart_size = (780, 260)

# Periodic trigonometric upsampling factor before ray tracing.
refinement = 4
# Stationary eye bearing across the bond and from above, distance from the molecule center,
# half field of view, and ray reach in box lengths short of periodic images.
camera_azimuth = np.radians(58.0)
camera_elevation = np.radians(-24.0)
gallery_camera_distance = 14.0
closeup_camera_distance = 16.0
camera_half_angle = 0.5
reach = 1.1
# Volume transfer settings: exposure floor share below which a component is transparent, and optical density.
volume_floor, volume_opacity = 0.35, 0.8
# Surface transfer settings: peak density threshold share, and optical density per box length.
iso_level_fraction, surface_opacity = 0.28, 400.0
# Nuclear marker ball radius, colour ink, and relief height above the surface level.
nuclear_draw_radius = 0.50
nuclear_ink = np.array([0.80, 0.80, 0.76])                                    # [3]
nuclear_height = 2.0
exposure_percentile = 99.4

notebook_closeup_panel = (160, 160)
local_gallery_panel = (160, 160)
cinema_gallery_gif_panel = (280, 280)
cinema_gallery_mp4_panel = (480, 480)
local_closeup_panel = (180, 180)
cinema_closeup_gif_panel = (300, 300)
cinema_closeup_mp4_panel = (480, 480)

# Chart palette matching the bivector RGB channels cleanly on a light chart background.
color_1s_g = "#2563eb"
color_1s_u = "#60a5fa"
color_2p_pi_u = "#059669"
color_2p_pi_u_so = "#10b981"
color_2p_sig_g = "#dc2626"
color_2s_g = "#7c3aed"
color_2p_pi_g = "#d97706"
color_2p_sig_u = "#94a3b8"
color_ink = "#0f172a"


# --- plumbing -------------------------------------------------------------------------
def read_bivector_and_density(
    electron: core.Electron,
    rgb_planes: core.Electron,
    cubical: Cubical,
) -> tuple[np.ndarray, np.ndarray]:
    """Signed three-channel bivector readings (`[n_fine, n_fine, n_fine, 3]`) and local probability density (`[n_fine, n_fine, n_fine]`) are read from an algebraic electron state and upsampled `refinement` times along each periodic axis of `cubical`."""
    mv = electron.context.multivector
    electron_type = electron.algebra.gatype.even()
    duality = (mv.t >> electron_type).dual_inverse()                          # [] Electron- <- Electron+
    electron_sites = electron.batch()                                         # [V] Electron+
    bivector_rgb = np.asarray(
        (duality(rgb_planes) & electron_sites[:, None]).select[0].to_array(),
        dtype=np.float64,
    ).reshape(cubical.shape + (3,))                                           # [..., 3]
    density = np.asarray(
        (duality(electron) & electron).select[0].batch().to_array(),
        dtype=np.float64,
    ).reshape(cubical.shape)                                                  # [...]
    bivector_rgb = volumes.upsample(bivector_rgb, refinement)                 # [..., 3]
    density = volumes.upsample(density, refinement)                           # [...]
    return bivector_rgb, np.maximum(density, 0.0)


def per_mode_exposure(
    electrons: Iterable[core.Electron],
    rgb_planes: core.Electron,
    cubical: Cubical,
    percentile: float,
) -> tuple[float, float]:
    """Calibration sets a fixed RGB exposure (`percentile` across active upsampled sites and channels) and records the peak probability density for an orbital sequence."""
    bivector_samples = []
    density_max = 1e-8
    for electron in electrons:
        bivector_rgb, density = read_bivector_and_density(electron, rgb_planes, cubical)   # [..., 3], [...]
        magnitudes = np.abs(bivector_rgb)
        density_max = max(density_max, float(density.max()))
        # Measure percentile over active orbital sites (> 4% of peak) so empty vacuum never skews exposure.
        active = magnitudes[magnitudes.max(axis=-1) > 0.04 * float(magnitudes.max())]   # [..., 3]
        if active.size > 0:
            bivector_samples.append(active)
    if not bivector_samples:
        return 1.0, density_max
    pooled = np.concatenate(bivector_samples, axis=0)                         # [..., 3]
    exposure = max(float(np.percentile(pooled, percentile)), 1e-6)
    return exposure, density_max


def nuclear_balls(
    nuclei: core.Position,
    radius: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> np.ndarray:
    """A Gaussian indicator bump of peak one and width `radius` marks each of `nuclei` on the upsampled periodic grid (`[n_fine, n_fine, n_fine]`)."""
    spacings = tuple(length / n for length, n in zip(lengths, cubical.shape))
    coordinates = np.stack(np.meshgrid(*[
        (np.arange(n * refinement) / refinement - n // 2) * spacing
        for n, spacing in zip(cubical.shape, spacings)
    ], indexing="ij"), axis=-1)                                               # [..., 3]
    places = (core.spatial_axes.dual() * coordinates).sum(axis=-1)            # [...] Position-
    offsets = places[None] - nuclei[:, None, None, None]                      # [..., ...] Position-
    r_squared = np.asarray((offsets.dual() & offsets).to_array())             # [..., ...]
    return np.exp(-0.5 * r_squared / radius ** 2).sum(axis=0)


# --- single-panel volume and surface rendering ----------------------------------------
def render_state_panel(
    electron: core.Electron,
    rgb_planes: core.Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    nuclei: core.Position,
    exposure: float,
    density_peak: float,
    panel_size: tuple[int, int] = local_closeup_panel,
    surface_mode: bool = False,
    camera_distance: float = closeup_camera_distance,
    half_angle: float = camera_half_angle,
    opacity: float = volume_opacity,
    iso_fraction: float = iso_level_fraction,
    azimuth: float = camera_azimuth,
    elevation: float = camera_elevation,
    nuclear_radius: float = nuclear_draw_radius,
) -> np.ndarray:
    """One native `[height, width, 3]` `uint8` RGB panel draws `electron` either as a volume of its three `rgb_planes` components or (`surface_mode`) as the surface on which its probability density crosses `iso_fraction` of `density_peak`."""
    bivector_rgb, density = read_bivector_and_density(electron, rgb_planes, cubical)   # [..., 3], [...]
    balls = nuclear_balls(nuclei, nuclear_radius, cubical, lengths)           # [...]
    readings = np.concatenate((bivector_rgb / exposure, balls[..., None]), axis=-1)   # [..., 4]
    inks = np.concatenate((volumes.blade_inks, nuclear_ink[None]))            # [4, 3]

    # The density stands at one on its surface; a nucleus's ball is the same surface around its own bump.
    relief = np.maximum(density / (iso_fraction * density_peak), nuclear_height * balls)
    # Roll the molecule's center (site `n // 2`) to the box origin so reference grid lines cross the middle.
    to_corner = [-(n // 2) * refinement for n in cubical.shape]
    readings, relief = (np.roll(values, to_corner, axis=(0, 1, 2)) for values in (readings, relief))

    width, height = panel_size
    periods = np.asarray(lengths, dtype=float)
    middle = volumes.mv.vector(np.zeros(3)).dual()                            # [] Point-
    view = volumes.looking(middle, camera_distance, azimuth, elevation, half_angle, reach * periods[0], (height, width))
    look = volumes.Look(inks, exposure=1.0, floor=volume_floor, opacity=opacity)
    if surface_mode:
        crisp = look._replace(opacity=surface_opacity / periods[0])
        return volumes.torus_surface(readings, relief, 1.0, periods, crisp, view, volumes.Web(), periods)
    return volumes.torus(readings, periods, look, view, volumes.Web(), periods)


# --- multi-panel gallery and closeup generators ---------------------------------------
def animate_gallery(
    orbital_sequences: tuple[Iterable[core.Electron], Iterable[core.Electron], Iterable[core.Electron], Iterable[core.Electron]],
    calibration_sequences: tuple[Iterable[core.Electron], Iterable[core.Electron], Iterable[core.Electron], Iterable[core.Electron]],
    rgb_planes: core.Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    nuclei: core.Position,
    n_frames: int,
    panel_size: tuple[int, int] = local_gallery_panel,
    surface_mode: bool = False,
) -> Iterator[np.ndarray]:
    """Each yielded native `[2 * height + panel_gap, 2 * width + panel_gap, 3]` `uint8` 2x2 gallery frame shows four solved three-dimensional molecular orbitals evolving from a locked oblique viewpoint."""
    calibrated = [
        per_mode_exposure(seq, rgb_planes, cubical, exposure_percentile)
        for seq in calibration_sequences
    ]
    exposures = tuple(item[0] for item in calibrated)
    density_peaks = tuple(item[1] for item in calibrated)

    width, height = panel_size
    vertical_divider = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)              # [height, panel_gap, 3]
    horizontal_divider = np.full((panel_gap, 2 * width + panel_gap, 3), gap_rgb, dtype=np.uint8)   # [panel_gap, ..., 3]
    iterators = [iter(sequence) for sequence in orbital_sequences]

    for _ in range(n_frames):
        panels = [
            render_state_panel(
                next(iterators[index]), rgb_planes, cubical, lengths, nuclei,
                exposures[index], density_peaks[index],
                panel_size=panel_size, surface_mode=surface_mode, camera_distance=gallery_camera_distance,
            )
            for index in range(4)
        ]
        top_row = np.concatenate((panels[0], vertical_divider, panels[1]), axis=1)           # [height, ..., 3]
        bottom_row = np.concatenate((panels[2], vertical_divider, panels[3]), axis=1)        # [height, ..., 3]
        yield np.concatenate((top_row, horizontal_divider, bottom_row), axis=0)


def animate_closeup(
    electrons: Iterable[core.Electron],
    calibration_electrons: Iterable[core.Electron],
    rgb_planes: core.Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    nuclei: core.Position,
    n_frames: int,
    panel_size: tuple[int, int] = notebook_closeup_panel,
) -> Iterator[np.ndarray]:
    """Each yielded side-by-side native `[height, 2 * width + panel_gap, 3]` `uint8` frame places an electron orbital as a volume of its three bivector components on the left beside its constant-density surface on the right from a locked oblique viewpoint."""
    exposure, density_peak = per_mode_exposure(calibration_electrons, rgb_planes, cubical, exposure_percentile)
    width, height = panel_size
    divider = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)        # [height, panel_gap, 3]
    for _, electron in zip(range(n_frames), electrons):
        left = render_state_panel(
            electron, rgb_planes, cubical, lengths, nuclei, exposure, density_peak,
            panel_size=panel_size, surface_mode=False, camera_distance=closeup_camera_distance,
        )                                                                     # [height, width, 3]
        right = render_state_panel(
            electron, rgb_planes, cubical, lengths, nuclei, exposure, density_peak,
            panel_size=panel_size, surface_mode=True, camera_distance=closeup_camera_distance,
        )                                                                     # [height, width, 3]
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


# --- three-panel shared-style physics verification chart ------------------------------
def spectrum_figure(
    mass: float,
    nuclear_radii: np.ndarray,
    single_2p12: core.Scalar,
    single_2s12: core.Scalar,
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
    phase_cycles: np.ndarray,
    step_errors: core.Scalar,
    norm_drifts: core.Scalar,
) -> Figure:
    """A three-panel verification chart plots single-nucleus spin-orbit and finite-size shifts, adiabatic diatomic molecular orbital levels across separation including the `2 sigma_g / 3 sigma_g` avoided crossing, and staggered leapfrog against eigenmode evolution accuracy with norm conservation."""
    e_2p12 = np.asarray(single_2p12.to_array(), dtype=np.float64)             # [...]
    e_2s12 = np.asarray(single_2s12.to_array(), dtype=np.float64)             # [...]
    e_2p32 = np.asarray(single_2p32.to_array(), dtype=np.float64)             # [...]

    m_1sg = np.asarray(mol_1s_g.to_array(), dtype=np.float64)                 # [...]
    m_1su = np.asarray(mol_1s_u.to_array(), dtype=np.float64)                 # [...]
    m_piu12 = np.asarray(mol_2p_pi_u12.to_array(), dtype=np.float64)          # [...]
    m_piu32 = np.asarray(mol_2p_pi_u32.to_array(), dtype=np.float64)          # [...]
    m_2sigg = np.asarray(mol_2sig_g.to_array(), dtype=np.float64)             # [...]
    m_3sigg = np.asarray(mol_3sig_g.to_array(), dtype=np.float64)             # [...]
    m_pig = np.asarray(mol_2p_pi_g.to_array(), dtype=np.float64)              # [...]

    err_step = np.maximum(np.asarray(step_errors.to_array(), dtype=np.float64), 1e-16)    # [...]
    err_norm = np.maximum(np.asarray(norm_drifts.to_array(), dtype=np.float64), 1e-16)   # [...]

    with charts.style():
        fig, axes = charts.subplots(*spectrum_chart_size, ncols=3, layout="constrained")

        # Panel 1: Single-nucleus relativistic n=2 fine structure (2p_3/2 - 2p_1/2) & finite-size (2s_1/2 - 2p_1/2).
        ax0 = axes[0]
        ax0.plot(nuclear_radii, e_2p32 - e_2p12, "o-", color=color_2p_sig_g, label=r"$2p_{3/2} - 2p_{1/2}$")
        ax0.plot(nuclear_radii, e_2s12 - e_2p12, "s--", color=color_1s_g, label=r"$2s_{1/2} - 2p_{1/2}$")
        ax0.axhline(0.0, color=color_ink, lw=0.7, alpha=0.35)
        ax0.set_xlabel(r"$r_{\mathrm{nuc}}$")
        ax0.set_ylabel(r"$\Delta E$")
        ax0.set_title("Single-nucleus fine structure")
        ax0.legend(frameon=False, loc="center right")
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)

        # Panel 2: Diatomic molecular orbital energies vs internuclear separation d.
        ax1 = axes[1]
        ax1.plot(separations, m_1sg, "o-", color=color_1s_g, label=r"$1s\sigma_g$")
        ax1.plot(separations, m_1su, "o--", color=color_1s_u, label=r"$1s\sigma_u^*$")
        ax1.plot(separations, m_piu12, "^-", color=color_2p_pi_u, label=r"$2p\pi_u$")
        ax1.plot(separations, m_piu32, "v:", color=color_2p_pi_u_so)
        ax1.plot(separations, m_2sigg, "d-", color=color_2s_g, label=r"$2\sigma_g$")
        ax1.plot(separations, m_3sigg, "s-", color=color_2p_sig_g, label=r"$3\sigma_g$")
        ax1.plot(separations, m_pig, "D--", color=color_2p_pi_g, label=r"$2p\pi_g^*$")
        ax1.axhline(mass, color=color_ink, lw=0.8, ls=":", alpha=0.5)
        ax1.axvline(render_separation, color=color_ink, lw=0.8, ls="--", alpha=0.4)
        e_floor = min(float(m_1sg.min()), float(m_1su.min()))
        ax1.set_ylim(e_floor - 0.22, mass + 0.05)
        ax1.set_xlabel(r"separation $d$")
        ax1.set_ylabel(r"$E$")
        ax1.set_title("Diatomic orbital levels")
        ax1.legend(
            frameon=False, ncol=2, loc="lower right",
            handlelength=1.1, handletextpad=0.35, columnspacing=0.6, labelspacing=0.2,
        )
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel 3: Live staggered leapfrog PDE evolution vs exact real-time phase-rotor evolution and norm drift.
        ax2 = axes[2]
        ax2.semilogy(phase_cycles, err_step, "-", color=color_2p_sig_g, label=r"$\|\phi_{\mathrm{leap}} - \phi_{\mathrm{ex}}\|$")
        ax2.semilogy(phase_cycles, err_norm, "--", color=color_2p_pi_u, label=r"$|\,\|\phi\|^2 - 1\,|$")
        ax2.set_xlabel("phase cycles")
        ax2.set_ylabel("error")
        ax2.set_title("Real-time PDE check")
        ax2.set_ylim(1e-15, 1e-4)
        ax2.legend(frameon=False, loc="lower right")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        return fig
