"""This module renders volumetric pictures of a live three-dimensional covalent hydrogen molecule inside its periodic box and plots shared-style verification charts.

The electron's components sit on the cells of the torus, half a step apart along the axes their cells span. At the render boundary every one of them is brought to the vertices by a shift in the torus's Fourier basis and read `refinement` times as finely in the same pass (`examples.util.staggered`). Red, green and blue are the sizes of three real combinations of all of a site's components, read at the phase of each frame, chosen once for an animation for the most colours in every frame at a steady brightness (`staggered.component_rotation`), turned from the electron's components through `xt`, `yt` and `zt`, its signed scalar parts on the three kinds of edge. Together with the protons' baryon density, read at the vertices and upsampled with `numga.render.volumes.upsample`, they are traced as one volume by `numga.render.volumes.torus` from a stationary eye using `volumes.blade_inks` (red, green, blue) for the electron cloud beside faintly visible pale-grey nuclei. A three-panel physics verification chart follows `examples.util.charts` at the shared 800 px column typography.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import os
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np

from examples import PLOT_DIR
from examples.standard_model.hydrogen_molecule import core
from examples.util import charts, staggered
from numga import stack
from numga.chains import MultiChain
from numga.render import volumes
from numga.topology import Cubical

# Panel dimensions for compact and preview presets.
notebook_panel_width, notebook_panel_height = 180, 180
preview_panel_width, preview_panel_height = 301, 300
panel_gap = 2

# The four internal blades an even element of `t- s+ a+` has a component on.
internal_blades = stack((core.mv.scalar(), core.mv.ts, core.mv.ta, core.mv.sa))   # [4] Electron+
# Faint pale-grey proton ink, display floor share of peak baryon density, and soft nuclear optical strength.
proton_ink = np.full(3, 0.85)                                                 # [3]
proton_floor, proton_strength = 0.28, 2.0
# How many times as finely as the vertices the fields are read before ray tracing, calibration phase samples, and active-site exposure percentile.
refinement = 3
n_exposure_phases = 6
exposure_percentile = 99.4
# Stationary oblique eye bearing across the bond, distance in box lengths, ray reach, and half FOV.
azimuth, elevation = np.radians(82.0), np.radians(-20.0)
eye_distance, reach, half_angle = 0.88, 1.35, 0.48
# Volume visibility floor share and optical opacity per unit length (matching `molecular_orbitals`).
floor, opacity = 0.34, 0.50


# --- plumbing -------------------------------------------------------------------------
def edge_readings(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The signed scalar parts of `electron` (`[...] MultiChain`) on the edges along `x`, `y` and `z`, its components through `xt`, `yt` and `zt`, brought to the vertices and read `factor` times as finely (`[..., 3, *shape * factor]`)."""
    scalars = np.asarray(electron[1].select[0].batch().to_array(), dtype=np.float64)   # [..., E]
    return staggered.brought_to_sites(scalars, cubical, 1, factor)


def real_components(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The real components of `electron` (`MultiChain`) at places `factor` times as fine as the vertices of `cubical` (`[n_components, *shape * factor]`): grade by grade, the kinds of cell in the order `staggered.cell_kinds` gives them, and of each kind the components through `1`, `ts`, `ta` and `sa`, every one read by pairing and brought from the middle of its cell to those places."""
    parts = []
    for grade, chain in electron.items():
        components = np.asarray(
            (core.electron_duality(internal_blades)[:, None] & chain.batch()[None]).select[0].to_array(),
            dtype=np.float64,
        )                                                                     # [4, N[grade]]
        at_sites = np.moveaxis(staggered.brought_to_sites(components, cubical, grade, factor), 0, 1)   # [n_kinds, 4, *shape * factor]
        parts.append(at_sites.reshape((-1,) + at_sites.shape[2:]))
    return np.concatenate(parts)


def first_rotation(cubical: Cubical) -> np.ndarray:
    """The rotation of a site's real components (`[n_components, n_components]`, a permutation of `real_components`) whose first three rows read the scalar parts of the three kinds of edge, the electron's components through `xt`, `yt` and `zt` (`edge_readings`), the other rows following in order: the colours the choice of colours turns from."""
    n_blades = internal_blades.shape[0]
    n_kinds = [len(staggered.cell_kinds(cubical, grade)) for grade in range(cubical.n_dim + 1)]
    # The scalar, the first of `internal_blades`, of each kind of edge.
    edges = n_blades * (n_kinds[0] + np.arange(n_kinds[1]))                  # [3]
    order = np.concatenate((edges, np.setdiff1d(np.arange(n_blades * sum(n_kinds)), edges)))
    return np.eye(len(order))[order]


def shown_rows(runs: list[list[MultiChain]], cubical: Cubical) -> np.ndarray:
    """The rows (`[3, n_components]`) that read red, green and blue by their sizes from a site's real components (`real_components`), one choice for all of `runs` (`[n_runs][n_frames]` electrons) together, for the most colours in every frame at a steady brightness: the first three rows of `staggered.component_rotation`, turned from `first_rotation`."""
    # The choice weighs moments over the sites of every frame, which the vertices give without the finer reading.
    components = np.stack([[real_components(electron, cubical, 1) for electron in run] for run in runs])   # [n_runs, n_frames, n_components, *shape]
    n_runs, n_frames, n_components = components.shape[:3]
    by_frame = np.moveaxis(components, 2, 0).reshape(n_components, n_runs, n_frames, -1)   # [n_components, n_runs, n_frames, V]
    return staggered.component_rotation(by_frame, first_rotation(cubical), np.ones((n_components, n_components)))[:3]


def middle_density(electron: MultiChain, cubical: Cubical) -> float:
    """The density of `electron` at the middle vertex of `cubical`, every component brought from its cell to the vertices before it is squared."""
    density = (real_components(electron, cubical, 1) ** 2).sum(axis=0)
    return float(density[tuple(n // 2 for n in cubical.shape)])


def phase_exposure(electron: MultiChain, cubical: Cubical, rows: np.ndarray) -> float:
    """Calibrating exposure over active sites (`> 5%` of peak) of the sizes the `rows` (`[3, n_components]`) read across one half-turn in the charge plane `sa` sets a steady phase-invariant RGB scale."""
    samples = []
    for angle in np.linspace(0.0, np.pi, n_exposure_phases, endpoint=False):
        turned = (-core.mv.sa * float(angle)).exp() * electron
        magnitudes = np.abs(np.moveaxis(np.tensordot(rows, real_components(turned, cubical, 1), axes=1), 0, -1))   # [n_x, n_y, n_z, 3]
        peak = float(magnitudes.max())
        if peak > 1e-12:
            active = magnitudes[magnitudes.max(axis=-1) > 0.05 * peak]
            if active.size > 0:
                samples.append(active)
    if not samples:
        return 1.0
    return max(float(np.percentile(np.concatenate(samples, axis=0), exposure_percentile)), 1e-12)


def molecule_fields(
    chiral: core.Chiral,
    electron: MultiChain,
    cubical: Cubical,
    spacing: float,
    rows: np.ndarray,
) -> np.ndarray:
    """The three signed combinations of the electron's real components that the `rows` (`[3, n_components]`) read and the protons' baryon density, all read `refinement` times as finely as the vertices (`[n * refinement, n * refinement, n * refinement, 4]`)."""
    components = np.moveaxis(np.tensordot(rows, real_components(electron, cubical, refinement), axes=1), 0, -1)   # [..., 3]
    baryon = np.asarray(
        core.baryon_density(chiral, cubical, spacing).batch().to_array(),
        dtype=np.float64,
    ).reshape(cubical.shape)                                                  # [n_x, n_y, n_z]
    return np.concatenate((components, volumes.upsample(baryon, refinement)[..., None]), axis=-1)


def render_molecule_panel(
    readings: np.ndarray,
    cubical: Cubical,
    spacing: float,
    width: int,
    height: int,
) -> np.ndarray:
    """One native `uint8` RGB panel (`[height, width, 3]`) traces `readings` (`[..., 4]`) as a volume showing the electron's three edge components in red, green, and blue beside faintly visible pale-grey protons."""
    periods = spacing * np.asarray(cubical.shape, dtype=float)
    middle = volumes.mv.vector(periods * (np.asarray(cubical.shape) // 2) / cubical.shape).dual()   # [] Point-
    view = volumes.looking(
        middle, eye_distance * periods[0], azimuth, elevation, half_angle, reach * periods[0], (height, width),
    )
    inks = np.concatenate((volumes.blade_inks, proton_ink[None]))             # [4, 3]
    look = volumes.Look(
        inks, exposure=1.0, floor=floor, opacity=opacity,
        shading=0.55, rim=0.0, gloss=0.0,
    )
    return volumes.torus(readings, periods, look, view, volumes.Web(strength=0.14), periods)


def compose_dual_panel(left_img: np.ndarray, right_img: np.ndarray, gap: int) -> np.ndarray:
    """Two equal-height panels are joined side by side across a dark hairline divider."""
    divider = np.full((left_img.shape[0], gap, 3), np.array([20, 28, 46], dtype=np.uint8), dtype=np.uint8)
    return np.concatenate((left_img, divider, right_img), axis=1)


def dual_molecule_frames(
    left_states: Iterable[tuple[core.Chiral, core.Momentum, MultiChain]],
    right_states: Iterable[tuple[core.Chiral, core.Momentum, MultiChain]],
    cubical: Cubical,
    spacing: float,
    panel_width: int,
    panel_height: int,
    gap: int,
    left_has_electron: bool,
    right_has_electron: bool,
) -> Iterator[np.ndarray]:
    """Each yielded side-by-side RGB frame compares two live three-dimensional molecular evolutions from one stationary viewpoint, the electrons' colours chosen once for both sides over all their frames (`shown_rows`) and calibrated over a full phase cycle of each initial orbital; a side without an electron shows its protons alone."""
    left, right = list(left_states), list(right_states)
    shown = np.array([[left_has_electron] * 3 + [True], [right_has_electron] * 3 + [True]], dtype=float)  # [2, 4]
    rows = shown_rows([
        [electron for _, _, electron in states]
        for states, has_electron in ((left, left_has_electron), (right, right_has_electron)) if has_electron
    ], cubical)                                                               # [3, n_components]
    exposures = (
        phase_exposure(left[0][2], cubical, rows) if left_has_electron else 1.0,
        phase_exposure(right[0][2], cubical, rows) if right_has_electron else 1.0,
    )
    baryon_peak = None
    for (left_chiral, _, left_electron), (right_chiral, _, right_electron) in zip(left, right):
        fields = shown[:, None, None, None, :] * np.stack((
            molecule_fields(left_chiral, left_electron, cubical, spacing, rows),
            molecule_fields(right_chiral, right_electron, cubical, spacing, rows),
        ))                                                                    # [2, ..., 4]
        components, baryon = fields[..., :3], np.maximum(fields[..., 3], 0.0)
        if baryon_peak is None:
            baryon_peak = max(float(baryon.max()), 1e-12)
        protons = proton_strength * np.clip((baryon / baryon_peak - proton_floor) / (1.0 - proton_floor), 0.0, 1.0)
        left_readings = np.concatenate((components[0] / exposures[0], protons[0, ..., None]), axis=-1)
        right_readings = np.concatenate((components[1] / exposures[1], protons[1, ..., None]), axis=-1)
        left_img = render_molecule_panel(left_readings, cubical, spacing, panel_width, panel_height)
        right_img = render_molecule_panel(right_readings, cubical, spacing, panel_width, panel_height)
        yield compose_dual_panel(left_img, right_img, gap)


def covalent_bond_frames(
    bare_states: Iterable[tuple[core.Chiral, core.Momentum, MultiChain]],
    bonding_states: Iterable[tuple[core.Chiral, core.Momentum, MultiChain]],
    cubical: Cubical,
    spacing: float,
    panel_width: int = notebook_panel_width,
    panel_height: int = notebook_panel_height,
) -> Iterator[np.ndarray]:
    """Each yielded side-by-side frame compares bare repelling protons on the left against protons inside a bonding `sigma_g` electron cloud on the right."""
    return dual_molecule_frames(
        bare_states, bonding_states, cubical, spacing, panel_width, panel_height, panel_gap, False, True,
    )


def bonding_vs_antibonding_frames(
    bonding_states: Iterable[tuple[core.Chiral, core.Momentum, MultiChain]],
    antibonding_states: Iterable[tuple[core.Chiral, core.Momentum, MultiChain]],
    cubical: Cubical,
    spacing: float,
    panel_width: int = notebook_panel_width,
    panel_height: int = notebook_panel_height,
) -> Iterator[np.ndarray]:
    """Each yielded side-by-side frame compares a bonding `sigma_g` cloud on the left against a nodal `sigma_u*` antibonding orbital on the right."""
    return dual_molecule_frames(
        bonding_states, antibonding_states, cubical, spacing, panel_width, panel_height, panel_gap, True, True,
    )


def save_mp4(frames: Iterable[np.ndarray], stem: str, width: int, height: int, fps: int, crf: int) -> Path:
    """This helper streams RGB24 `uint8` frames to a true-colour H.264 MP4 (`yuv420p`, `+faststart`) inside `plots/`."""
    root = Path(os.environ.get("NUMGA_PLOTS", str(PLOT_DIR)))
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{stem}.mp4"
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
        raise RuntimeError(f"ffmpeg failed with exit code {ret} writing {path}")
    return path


@charts.style()
def morse_verification_figure(
    separations: np.ndarray,
    e_bare_rel: core.Scalar,
    e_sigma_g_rel: core.Scalar,
    e_sigma_u_rel: core.Scalar,
    times: np.ndarray,
    r_bare: core.Scalar,
    r_sigma_g: core.Scalar,
    r_sigma_u: core.Scalar,
    rel_energy_drift: core.Scalar,
    baryon_history: core.Scalar,
    bridge_g: np.ndarray,
    bridge_u: np.ndarray,
) -> plt.Figure:
    """A three-panel verification figure plots Morse chemical-bond curves `E(R) - 2 E(^1H)`, live three-dimensional proton-proton separation `R(t)`, and conservation of total energy, baryon winding `B(t) == 2`, and midpoint covalent electron bridge density."""
    seps = np.asarray(separations, dtype=np.float64)
    bare_curve = np.asarray(e_bare_rel.to_array(), dtype=np.float64)
    g_curve = np.asarray(e_sigma_g_rel.to_array(), dtype=np.float64)
    u_curve = np.asarray(e_sigma_u_rel.to_array(), dtype=np.float64)
    time_axis = np.asarray(times, dtype=np.float64)
    sep_bare = np.asarray(r_bare.to_array(), dtype=np.float64)
    sep_g = np.asarray(r_sigma_g.to_array(), dtype=np.float64)
    sep_u = np.asarray(r_sigma_u.to_array(), dtype=np.float64)
    drift = np.asarray(rel_energy_drift.to_array(), dtype=np.float64)
    baryons = np.asarray(baryon_history.to_array(), dtype=np.float64)
    mid_g = np.asarray(bridge_g, dtype=np.float64)
    mid_u = np.asarray(bridge_u, dtype=np.float64)

    fig, (ax_morse, ax_sep, ax_cons) = charts.subplots(800, 290, ncols=3, constrained_layout=True)

    c_bare = "#d95d39"
    c_g = "#008ca8"
    c_u = "#a83279"
    c_ref = "#7f8c9a"

    # Panel (a): Morse potential curve vs proton-proton separation R.
    ax_morse.axhline(0.0, color=c_ref, linestyle=":", linewidth=1.0, zorder=1)
    ax_morse.plot(seps, bare_curve, color=c_bare, linestyle="--", marker="^", markersize=3.6, label="Bare p + p")
    ax_morse.plot(seps, u_curve, color=c_u, linestyle="-.", marker="s", markersize=3.4, label=r"Antibonding $\sigma_u^*$")
    ax_morse.plot(seps, g_curve, color=c_g, linewidth=2.0, marker="o", markersize=4.0, label=r"Bonding $\sigma_g$ ($\mathrm{H}_2$)")
    ax_morse.fill_between(seps, g_curve, 0.0, where=(g_curve < 0.0), color=c_g, alpha=0.18, interpolate=True)

    i_min = int(np.argmin(g_curve))
    r_eq = float(seps[i_min])
    e_min = float(g_curve[i_min])
    ax_morse.plot([r_eq], [e_min], marker="o", markersize=5.8, color=c_g, markeredgecolor="white", markeredgewidth=1.0, zorder=5)
    y_lo = min(e_min * 4.8, e_min - 0.032, -0.045) if e_min < 0.0 else min(0.0, e_min) - 0.04
    y_hi = min(float(np.max(u_curve)) + 0.04, 0.30) if e_min < 0.0 else float(np.max(u_curve)) + 0.08
    if e_min < 0.0:
        ax_morse.annotate(
            f"$D_e={-e_min:.3f}$",
            xy=(r_eq, e_min),
            xytext=(r_eq + 0.25, y_lo * 0.72),
            color=c_g,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "->", "color": c_g, "lw": 1.1, "shrinkA": 1, "shrinkB": 3},
        )
    ax_morse.set_xlabel("Separation $R$")
    ax_morse.set_ylabel(r"$E_{\mathrm{total}}(R) - 2 E(^1\mathrm{H})$")
    ax_morse.set_ylim(y_lo, y_hi)
    ax_morse.legend(loc="upper right", fontsize=7.0, handlelength=1.6, frameon=True, facecolor="white", framealpha=0.94)
    ax_morse.spines["top"].set_visible(False)
    ax_morse.spines["right"].set_visible(False)

    # Panel (b): Live 3D proton-proton separation R(t) from the same initial separation.
    ax_sep.axhline(r_eq, color=c_g, linestyle=":", linewidth=1.0, alpha=0.85)
    ax_sep.plot(time_axis, sep_bare, color=c_bare, linestyle="--", linewidth=1.7, label="Bare p + p")
    ax_sep.plot(time_axis, sep_u, color=c_u, linestyle="-.", linewidth=1.7, label=r"Antibonding $\sigma_u^*$")
    ax_sep.plot(time_axis, sep_g, color=c_g, linewidth=2.1, label=r"Bonding $\sigma_g$")
    r_lo = min(float(np.min(sep_g)), r_eq) - 0.45
    r_hi = max(float(np.max(sep_bare)), float(np.max(sep_u)), float(np.max(sep_g))) + 3.0
    ax_sep.set_ylim(r_lo, r_hi)
    ax_sep.text(time_axis[0] + 0.03 * (time_axis[-1] - time_axis[0]), r_eq - 0.14, f"$R_{{\\mathrm{{eq}}}}={r_eq:.2f}$", ha="left", va="top", color=c_g)
    ax_sep.set_xlabel("Time $t$")
    ax_sep.set_ylabel("Proton separation $R(t)$")
    ax_sep.legend(loc="upper left", ncol=1, fontsize=7.0, handlelength=1.6, frameon=True, facecolor="white", framealpha=0.94)
    ax_sep.spines["top"].set_visible(False)
    ax_sep.spines["right"].set_visible(False)

    # Panel (c): Live midpoint covalent bridge density (left axis) & baryon/energy conservation (right axis).
    bridge_peak = max(float(np.max(mid_g)), 1e-9)
    ax_cons.plot(time_axis, mid_g / bridge_peak, color=c_g, linewidth=2.0, label=r"$\sigma_g$ bridge")
    ax_cons.plot(time_axis, mid_u / bridge_peak, color=c_u, linestyle="-.", linewidth=1.7, label=r"$\sigma_u^*$ node")
    ax_cons.plot(time_axis, baryons / 2.0, color="#2b9348", linestyle=":", linewidth=1.7, label=r"$B(t)/2$")
    ax_cons.set_xlabel("Time $t$")
    ax_cons.set_ylabel("Bridge density & $B(t)/2$")
    ax_cons.set_ylim(-0.08, 1.56)

    ax_err = ax_cons.twinx()
    drift_ppm = 1e6 * np.abs(drift)
    ax_err.plot(time_axis, drift_ppm, color="#5c6f82", linestyle="--", linewidth=1.25, label=r"$|\Delta E/E|$ (ppm)")
    ax_err.set_ylabel(r"$|\Delta E / E|$ (ppm)", color="#4a5a6a")
    ax_err.tick_params(axis="y", colors="#4a5a6a")
    ax_err.set_ylim(0.0, max(float(np.max(drift_ppm)) * 2.6, 1.5))
    ax_err.spines["top"].set_visible(False)

    h1, l1 = ax_cons.get_legend_handles_labels()
    h2, l2 = ax_err.get_legend_handles_labels()
    ax_cons.legend(
        h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.8,
        columnspacing=0.6, handlelength=1.4, frameon=True, facecolor="white", framealpha=0.94,
    )
    ax_cons.spines["top"].set_visible(False)
    return fig
