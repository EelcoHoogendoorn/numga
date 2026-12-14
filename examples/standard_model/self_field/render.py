"""House-style volumetric rendering (`numga.render.volumes`) and shared-style diagnostic charts for the
three-dimensional self-interacting Maxwell-Dirac electron.

Each animation stacks two rows of locked-camera periodic-torus volume panels (`volumes.torus` with
`volumes.Web()` reference grid lines):
- Top row: the staggered electron `MultiChain` brought from cell centres onto a finer periodic grid via
  `staggered.brought_to_sites`, coloured in red, green, and blue (`volumes.blade_inks`) through the
  steady-brightness orthogonal projection `staggered.component_rotation` (as in `hydrogen_molecule`).
- Bottom row: the coupled electromagnetic field brought onto the same periodic grid, with electric field
  strength `|E|` in amber and magnetic field strength `|B|` in blue (`field_inks`, as in `atoms`).

Charts follow the shared styling in `examples/util/charts.py`.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.standard_model.self_field import core, numerical
from examples.util import charts, staggered
from numga import stack
from numga.chains import MultiChain
from numga.extensor import Extensor
from numga.render import volumes
from numga.topology import Cubical

panel_size = 220
panel_gap = 2
gap_rgb = np.array([16, 20, 34], dtype=np.uint8)
chart_width, chart_height = 680, 240

# The four internal blades an even element of `t- s+ a+` carries.
internal_blades = stack((core.mv.scalar(), core.mv.ts, core.mv.ta, core.mv.sa))   # [4] Electron+
# Electric (amber) and magnetic (blue) inks matching `examples/standard_model/atoms/render.py`.
field_inks = np.array([[1.00, 0.66, 0.12], [0.10, 0.40, 1.00]], dtype=np.float32)  # [2, 3]

# Spectral upsampling factor (`refinement * shape` fine periodic grid) and house volume transfer settings.
refinement = 2
exposure_percentile = 99.4
electron_floor, electron_opacity = 0.24, 0.65
field_floor, field_opacity = 0.16, 1.35

# Stationary oblique eye bearing inside the periodic torus (`volumes.looking`), keeping every periodic copy out of frame.
azimuth, elevation = np.radians(72.0), np.radians(-22.0)
eye_share, reach_share, half_angle = 0.62, 1.08, 0.48

uncoupled_colour = to_rgb("#64748b")
transverse_colour = to_rgb("#0284c7")
full_colour = to_rgb("#ea580c")
strong_colour = to_rgb("#b91c1c")
magnetic_colour = to_rgb("#7c3aed")


# --- staggered field readouts onto the refined periodic torus -------------------------
def real_components(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """All real components of `electron` (`MultiChain`) brought from cell middles onto a periodic grid
    `factor` times as fine as `cubical.shape` (`[n_components, *shape * factor]`)."""
    parts = []
    for grade, chain in electron.items():
        components = np.asarray(
            (core.electron_metric(internal_blades)[:, None] & chain.batch()[None]).select[0].to_array(),
            dtype=np.float32,
        )                                                                     # [4, N[grade]]
        at_sites = np.moveaxis(staggered.brought_to_sites(components, cubical, grade, factor), 0, 1)
        parts.append(at_sites.reshape((-1,) + at_sites.shape[2:]))
    return np.concatenate(parts, axis=0).astype(np.float32)


def first_rotation(cubical: Cubical) -> np.ndarray:
    """Permutation placing the three spatial edge scalar components (`xt`, `yt`, `zt`) in the first three rows."""
    n_blades = internal_blades.shape[0]
    n_kinds = [len(staggered.cell_kinds(cubical, grade)) for grade in range(cubical.n_dim + 1)]
    edges = n_blades * (n_kinds[0] + np.arange(n_kinds[1]))                   # [3]
    order = np.concatenate((edges, np.setdiff1d(np.arange(n_blades * sum(n_kinds)), edges)))
    return np.eye(len(order))[order]


def shown_rows(runs: list[list[MultiChain]], cubical: Cubical) -> np.ndarray:
    """Three orthonormal component rows `[3, n_components]` chosen once across `runs` via
    `staggered.component_rotation` for rich, non-blinking RGB orbital colour."""
    first = first_rotation(cubical)
    n_frames = len(runs[0])
    if n_frames < 2 or min(cubical.shape) < 8:
        return first[:3].astype(np.float32)
    sample_idx = np.unique(np.linspace(0, n_frames - 1, min(n_frames, 10), dtype=int))
    components = np.stack([[real_components(run[i], cubical, 1) for i in sample_idx] for run in runs])
    n_runs, n_samp, n_comp = components.shape[:3]
    by_frame = np.moveaxis(components, 2, 0).reshape(n_comp, n_runs, n_samp, -1)
    return staggered.component_rotation(by_frame, first, np.ones((n_comp, n_comp)))[:3].astype(np.float32)


def electron_rgb_volume(electron: MultiChain, cubical: Cubical, rows: np.ndarray, factor: int) -> np.ndarray:
    """Three signed RGB orbital channels on the refined periodic grid (`[*shape * factor, 3]`, `float32`)."""
    comps = real_components(electron, cubical, factor)
    return np.moveaxis(np.tensordot(rows, comps, axes=1), 0, -1).astype(np.float32)


def photon_eb_volume(
    cubical: Cubical,
    spacing: float,
    potential: Extensor,
    electric: Extensor,
    transverse_only: bool,
    factor: int,
    radial_boost: bool,
) -> np.ndarray:
    """Refined periodic electric (`|E|`) and magnetic (`|B|`) field strengths (`[*shape * factor, 2]`, `float32`)
    brought from staggered edges and faces to common sites via `staggered.brought_to_sites`."""
    e_shown = numerical.transverse_edges_3d(cubical, spacing, electric) if transverse_only else electric
    e_arr = np.asarray(e_shown.batch().to_array(), dtype=np.float32).ravel()
    e_sites = staggered.brought_to_sites(e_arr, cubical, 1, factor)           # [3, *fine]
    e_mag = np.sqrt(np.maximum(np.sum(e_sites ** 2, axis=0), 0.0)).astype(np.float32)

    magnetic = (cubical.d[1] * potential) / float(spacing)
    b_arr = np.asarray(magnetic.batch().to_array(), dtype=np.float32).ravel()
    b_sites = staggered.brought_to_sites(b_arr, cubical, 2, factor)           # [3, *fine]
    b_mag = np.sqrt(np.maximum(np.sum(b_sites ** 2, axis=0), 0.0)).astype(np.float32)

    if radial_boost:
        # Mildly compensate 3D `1 / r` geometric spreading so outgoing dipole shells stay vivid out to the rim.
        fine_shape = e_mag.shape
        coords = np.meshgrid(*[
            (np.arange(n, dtype=np.float32) - 0.5 * n) / (0.5 * n) for n in fine_shape
        ], indexing="ij")
        r_norm = np.sqrt(coords[0] ** 2 + coords[1] ** 2 + coords[2] ** 2)
        gain = (0.55 + 1.45 * np.clip(r_norm, 0.0, 1.0)).astype(np.float32)
        e_mag = e_mag * gain
        b_mag = b_mag * gain

    return np.stack((e_mag, b_mag), axis=-1)


def _torus_view(cubical: Cubical, spacing: float, size_px: int) -> tuple[np.ndarray, volumes.View]:
    periods = spacing * np.asarray(cubical.shape, dtype=float)
    middle = volumes.mv.vector(periods * (np.asarray(cubical.shape) // 2) / cubical.shape).dual()   # [] Point-
    view = volumes.looking(
        middle, eye_share * periods[0], azimuth, elevation, half_angle, reach_share * periods[0], (size_px, size_px),
    )
    return periods, view


def render_tiles(
    cubical: Cubical,
    spacing: float,
    tile_runs: list[list[core.State]],
    field_transverse: list[bool],
    charges: list[float],
    size_px: int = panel_size,
    shared_field_exposure: bool = True,
    radial_boost: bool = True,
) -> Iterator[np.ndarray]:
    """Yields two-row house-style `volumes.torus` frames (`[2 * size_px + gap, n_tiles * size_px + ..., 3]`):
    the top row shows the RGB staggered electron (`volumes.blade_inks`), and the bottom row shows its coupled
    electric (amber) and magnetic (blue) fields (`field_inks`), both inside the shared `volumes.Web()` grid."""
    n_tiles = len(tile_runs)
    n_frames = len(tile_runs[0])
    factor = refinement if min(cubical.shape) >= 8 else 1
    periods, view = _torus_view(cubical, spacing, size_px)
    grid_step = periods * 0.5
    web = volumes.Web(strength=0.14)

    # Unwind temporal-gauge longitudinal phase so the electron RGB channels reflect physical orbital dynamics.
    # Supports both single-electron `MultiChain` states and two-electron `(psi1, psi2)` tuples seamlessly.
    def unwind_item(psi_or_pair, q: float, pot):
        if isinstance(psi_or_pair, tuple):
            return tuple(core.to_coulomb_gauge(cubical, spacing, q, p, pot) for p in psi_or_pair)
        return core.to_coulomb_gauge(cubical, spacing, q, psi_or_pair, pot)

    coulomb_runs = [
        [unwind_item(st[0], q, st[1]) for st in run]
        for run, q in zip(tile_runs, charges)
    ]
    rows_input = [
        [item[0] if isinstance(item, tuple) else item for item in run]
        for run in coulomb_runs
    ]
    rows = shown_rows(rows_input, cubical)

    # Calibrate steady electron RGB exposure over active orbital sites (> 5% of peak) across all tiles and frames.
    def volume_item(item) -> np.ndarray:
        if isinstance(item, tuple):
            # Combine two independent electrons incoherently in RGB magnitude (preserving each orbital's hue).
            v1 = electron_rgb_volume(item[0], cubical, rows, factor)
            v2 = electron_rgb_volume(item[1], cubical, rows, factor)
            return np.where(np.abs(v1) >= np.abs(v2), v1, v2).astype(np.float32)
        return electron_rgb_volume(item, cubical, rows, factor)

    e_vols = [[volume_item(psi) for psi in run] for run in coulomb_runs]
    active_samples = []
    for run in e_vols:
        for vol in run:
            mag = np.abs(vol)
            pk = float(mag.max())
            if pk > 1e-12:
                active = mag[mag.max(axis=-1) > 0.05 * pk]
                if active.size > 0:
                    active_samples.append(active)
    e_exposure = max(float(np.percentile(np.concatenate(active_samples, axis=0), exposure_percentile)), 1e-7) if active_samples else 1.0

    # Extract refined `( |E|, |B| )` volumes and calibrate per-channel exposure so both electric and magnetic shells read cleanly.
    f_vols = [
        [photon_eb_volume(cubical, spacing, st[1], st[2], is_trans, factor, radial_boost) for st in run]
        for run, is_trans in zip(tile_runs, field_transverse)
    ]
    e_field_peaks = [max(float(np.percentile(v[..., 0], 99.3)) for v in run) for run in f_vols]
    b_field_peaks = [max(float(np.percentile(v[..., 1], 99.3)) for v in run) for run in f_vols]
    e_field_shared = max(max(e_field_peaks), 1e-6)
    b_field_shared = max(max(b_field_peaks), 1e-6)

    elec_look = volumes.Look(volumes.blade_inks, exposure=1.0, floor=electron_floor, opacity=electron_opacity, shading=0.55)
    field_look = volumes.Look(field_inks, exposure=1.0, floor=field_floor, opacity=field_opacity, shading=0.45)

    v_gap = np.full((size_px, panel_gap, 3), gap_rgb, dtype=np.uint8)
    row_width = n_tiles * size_px + (n_tiles - 1) * panel_gap
    h_gap = np.full((panel_gap, row_width, 3), gap_rgb, dtype=np.uint8)

    for frame in range(n_frames):
        top_panels, bot_panels = [], []
        for t in range(n_tiles):
            e_read = e_vols[t][frame] / e_exposure
            top_panels.append(volumes.torus(e_read, periods, elec_look, view, web, grid_step))

            ef_exp = e_field_shared if shared_field_exposure else max(e_field_peaks[t], 1e-6)
            bf_exp = b_field_shared if shared_field_exposure else max(b_field_peaks[t], 1e-6)
            f_scale = np.array([max(ef_exp, 1e-6), max(bf_exp, 1e-6)], dtype=np.float32)
            f_read = f_vols[t][frame] / f_scale[None, None, None, :]
            bot_panels.append(volumes.torus(f_read, periods, field_look, view, web, grid_step))

        top_row = np.concatenate([p for pair in zip(top_panels, [v_gap] * n_tiles) for p in pair][:-1], axis=1)
        bot_row = np.concatenate([p for pair in zip(bot_panels, [v_gap] * n_tiles) for p in pair][:-1], axis=1)
        yield np.concatenate((top_row, h_gap, bot_row), axis=0)


# --- charts ---------------------------------------------------------------------------
@charts.style()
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
    """Two-panel static self-field equilibrium summary: orbital swelling `R(alpha)` (left)
    and relativistic magnetic self-pinch ratio `|E_mag| / E_elec` against `(v/c)^2` (right)."""
    fig, (ax1, ax2) = charts.subplots(chart_width, chart_height, ncols=2, layout="constrained")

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

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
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
    """Two-panel dynamical 3D Maxwell-Dirac diagnostics: gauge-invariant excited occupancy `1 - p_1s`
    across couplings and pure-2p stability (left), and closed-cavity energy exchange conserving
    `E_electron + E_photon` (right)."""
    fig, (ax1, ax2) = charts.subplots(chart_width, chart_height, ncols=2, layout="constrained")

    ax1.plot(times, p2p_uncoupled, ":", color=uncoupled_colour, label="Uncoupled (alpha = 0)")
    ax1.plot(times, p2p_pure, "-.", color=magnetic_colour, label="Pure 2p (no 1s seed)")
    ax1.plot(times, p2p_trans_a1, "-", color=transverse_colour, label="Transverse alpha")
    ax1.plot(times, p2p_trans_a2, "-", color=strong_colour, label="Transverse 2 * alpha")
    ax1.plot(times, p2p_full_a1, "--", color=full_colour, label="Full self-field alpha")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Excited occupancy (1 - p_1s)")
    ax1.set_ylim(-0.04, 1.12)
    ax1.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.92))

    e_tot = e_elec_closed + e_photon_closed
    ax2.plot(closed_times, e_elec_closed - e_elec_closed[0], color=transverse_colour, label="Delta E_electron")
    ax2.plot(closed_times, e_photon_closed - e_photon_closed[0], color=full_colour, label="Delta E_photon")
    ax2.plot(closed_times, e_tot - e_tot[0], "--", color=uncoupled_colour, label="Delta E_total")
    ax2.set_xlabel("Closed-cavity time")
    ax2.set_ylabel("Energy change")
    ax2.legend(frameon=False, fontsize=8)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_settling_log_chart(
    times: np.ndarray,
    e_excess_tr: np.ndarray,
    e_excess_fu: np.ndarray,
    p_rad_tr: np.ndarray,
    p_rad_fu: np.ndarray,
    drho_tr: np.ndarray,
    drho_fu: np.ndarray,
    dj_tr: np.ndarray,
    dj_fu: np.ndarray,
    db_tr: np.ndarray,
    db_fu: np.ndarray,
) -> Figure:
    """Two-panel log-scale long-time settling diagnostic (`T = 0..2000`): excess energy and radiation
    power (left), and frame-to-frame stationarity of charge density `rho`, Noether current `J`, and
    magnetic field `B` (right)."""
    fig, (ax1, ax2) = charts.subplots(chart_width, chart_height, ncols=2, layout="constrained")
    eps = 1e-8

    ax1.semilogy(times, np.maximum(e_excess_tr, eps), "-", color=transverse_colour, label="E - E_min (trans)")
    ax1.semilogy(times, np.maximum(e_excess_fu, eps), "--", color=full_colour, label="E - E_min (full)")
    ax1.semilogy(times[1:], np.maximum(p_rad_tr[1:], eps), ":", color=transverse_colour, label="P_rad (trans)")
    ax1.semilogy(times[1:], np.maximum(p_rad_fu[1:], eps), ":", color=full_colour, label="P_rad (full)")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Excess energy / radiation power")
    ax1.legend(frameon=False, fontsize=7.5)

    ax2.semilogy(times[1:], np.maximum(drho_tr[1:], eps), "-", color=transverse_colour, label="d rho / rho (trans)")
    ax2.semilogy(times[1:], np.maximum(dj_tr[1:], eps), "--", color=magnetic_colour, label="d J / J (trans)")
    ax2.semilogy(times[1:], np.maximum(db_tr[1:], eps), ":", color=strong_colour, label="d B / B (trans)")
    ax2.semilogy(times[1:], np.maximum(drho_fu[1:], eps), "-.", color=full_colour, label="d rho / rho (full)")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Relative frame-to-frame change")
    ax2.legend(frameon=False, fontsize=7.5)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_triggered_charts(
    times: np.ndarray,
    p2p_nopulse: np.ndarray,
    p2p_offres: np.ndarray,
    p2p_res: np.ndarray,
    logistic_fit: np.ndarray,
    omega_ratios: np.ndarray,
    seed_p1s: np.ndarray,
    final_p1s: np.ndarray,
) -> Figure:
    """Two-panel triggered saddle-point decay diagnostics: S-curve stimulated-emission avalanche vs
    off-resonant and unperturbed controls with logistic fit (left), and equal-energy pulse frequency
    resonance peak centred at `omega_pulse / omega_0 = 1` (right)."""
    fig, (ax1, ax2) = charts.subplots(chart_width, chart_height, ncols=2, layout="constrained")

    ax1.plot(times, p2p_nopulse, ":", color=uncoupled_colour, label="Pure 2p (no pulse)")
    ax1.plot(times, p2p_offres, "-.", color=magnetic_colour, label="Off-resonant pulse")
    ax1.plot(times, p2p_res, "-", color=full_colour, label="Resonant pulse")
    ax1.plot(times, logistic_fit, "--", color=transverse_colour, label="Logistic S-curve fit")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Excited occupancy p_2p")
    ax1.set_ylim(-0.04, 1.08)
    ax1.legend(frameon=False, fontsize=7.5, loc="lower left")

    ax2.axvline(1.0, color=uncoupled_colour, linestyle=":", linewidth=1.1, label="omega_0 = E_2p - E_1s")
    ax2.plot(omega_ratios, seed_p1s * 100.0, "o-", color=transverse_colour, label="Post-pulse 1s seed (%)")
    ax2.plot(omega_ratios, final_p1s * 100.0, "s--", color=full_colour, label="Collapsed 1s fraction (%)")
    ax2.set_xlabel("Incident frequency omega_pulse / omega_0")
    ax2.set_ylabel("Ground-state transfer (%)")
    ax2.set_ylim(-3.0, max(float(np.max(final_p1s)) * 130.0, 75.0))
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_zeeman_charts(
    b0_vals: np.ndarray,
    eigs_fan: np.ndarray,
    vc_vals: np.ndarray,
    g_1s_vals: np.ndarray,
    ex_lin: np.ndarray,
    ey_lin: np.ndarray,
    ex_circ: np.ndarray,
    ey_circ: np.ndarray,
) -> Figure:
    """Three-panel external magnetic field `B_0` diagnostics: 3D staggered Dirac Zeeman level fan
    (`1s` spin doublet + `2p` multiplet) vs `q * B_0` (left), measured Dirac `1s` gyromagnetic ratio
    `g_1s` vs `(v/c)^2` intercepting `g = 2` (middle), and `+z` far-field polarization Lissajous
    `(E_x, E_y)` contrasting linear (`2p_x`) vs helical circular (`2p(m = +1)`) radiation (right)."""
    fig, (ax1, ax2, ax3) = charts.subplots(int(chart_width * 1.35), chart_height, ncols=3, layout="constrained")

    e0 = eigs_fan[0, 0]
    # Plot one representative from each distinct 4-fold real staggered taste multiplet (`1s_down`, `1s_up`, and `2p` branches).
    n_lvls = eigs_fan.shape[1]
    ax1.plot(b0_vals, eigs_fan[:, 0] - e0, "o-", markersize=3.5, color=transverse_colour, label="1s (m_s = -1/2)")
    ax1.plot(b0_vals, eigs_fan[:, 4] - e0, "s-", markersize=3.5, color=full_colour, label="1s (m_s = +1/2)")
    # Plot distinct 2p branches above index 8 (stepping by 2 to capture every split sublevel cleanly).
    labeled_2p = False
    for i in range(8, n_lvls, 2):
        lbl = "2p Zeeman fan" if not labeled_2p else None
        labeled_2p = True
        ax1.plot(b0_vals, eigs_fan[:, i] - e0, ".-", markersize=3.0, linewidth=1.1, color=magnetic_colour, alpha=0.85, label=lbl)
    ax1.set_xlabel("External field q * B_0")
    ax1.set_ylabel("Level energy E - E_1s(0)")
    ax1.legend(frameon=False, fontsize=7.5, loc="center left")

    vc2 = vc_vals ** 2
    slope, intercept = np.polyfit(vc2, g_1s_vals, 1)
    xs = np.linspace(0.0, float(vc2.max()) * 1.05, 40)
    ax2.axhline(2.0, color=uncoupled_colour, linestyle=":", linewidth=1.1, label="Dirac g = 2")
    ax2.plot(xs, intercept + slope * xs, "--", color=full_colour, label=f"Linear fit (g0={intercept:.2f})")
    ax2.plot(vc2, g_1s_vals, "o", color=transverse_colour, label="3D lattice g_1s")
    ax2.set_xlabel("Relativistic parameter (v / c)^2")
    ax2.set_ylabel("Measured 1s g-factor")
    ax2.set_ylim(min(float(g_1s_vals.min()) - 0.12, 1.45), 2.15)
    ax2.legend(frameon=False, fontsize=7.5, loc="lower left")

    ax3.plot(ex_lin, ey_lin, "-", color=uncoupled_colour, linewidth=1.3, label="Linear 2p_x (B_0 = 0)")
    ax3.plot(ex_circ, ey_circ, "-", color=transverse_colour, linewidth=1.3, label="Helical 2p(m=+1)")
    ax3.set_xlabel("Probe E_x at +z")
    ax3.set_ylabel("Probe E_y at +z")
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.legend(frameon=False, fontsize=7.5, loc="upper right")

    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_larmor_scaling_charts(
    omega_vals: np.ndarray,
    gamma_over_ad2: np.ndarray,
    vc_vals: np.ndarray,
    eb_over_ee_1s: np.ndarray,
    alpha_vals: np.ndarray,
    gamma_alpha: np.ndarray,
) -> Figure:
    """Three-panel quantitative QED scaling laws on the 3D lattice: log-log Larmor decay rate
    `Gamma / (alpha * |d|^2)` vs transition frequency `omega_0` against exact `(4/3) * omega_0^3` (left),
    linear decay rate vs coupling `alpha` (middle), and permanent `1s` spin magnetic-to-electric ratio
    `E_B(1s) / E_E(1s)` vs `(v/c)^2` (right)."""
    fig, (ax1, ax2, ax3) = charts.subplots(int(chart_width * 1.35), chart_height, ncols=3, layout="constrained")

    w_line = np.linspace(float(omega_vals.min()) * 0.9, float(omega_vals.max()) * 1.1, 40)
    slope_log, _ = np.polyfit(np.log(omega_vals), np.log(np.maximum(gamma_over_ad2, 1e-12)), 1)
    ax1.loglog(w_line, (4.0 / 3.0) * (w_line ** 3), "--", color=full_colour, label="Larmor (4/3) omega^3")
    ax1.loglog(omega_vals, gamma_over_ad2, "o-", color=transverse_colour, label=f"3D lattice (slope {slope_log:.2f})")
    ax1.set_xlabel("Transition frequency omega_0")
    ax1.set_ylabel("Gamma / (alpha * |d|^2)")
    ax1.legend(frameon=False, fontsize=7.5, loc="upper left")

    a_slope = float(np.dot(alpha_vals, gamma_alpha) / max(float(np.dot(alpha_vals, alpha_vals)), 1e-12))
    ax2.plot(np.concatenate(([0.0], alpha_vals)), a_slope * np.concatenate(([0.0], alpha_vals)), "--", color=full_colour, label="Linear Gamma ~ alpha")
    ax2.plot(alpha_vals, gamma_alpha, "o", color=transverse_colour, label="3D lattice Gamma")
    ax2.set_xlabel("Coupling alpha")
    ax2.set_ylabel("Initial decay rate Gamma")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper left")

    vc2 = vc_vals ** 2
    s_b = float(np.dot(vc2, eb_over_ee_1s * 100.0) / max(float(np.dot(vc2, vc2)), 1e-12))
    ax3.plot(np.concatenate(([0.0], vc2)), s_b * np.concatenate(([0.0], vc2)), "--", color=magnetic_colour, label="Dirac mu ~ (v/c)^2")
    ax3.plot(vc2, eb_over_ee_1s * 100.0, "o", color=transverse_colour, label="1s E_B / E_E (%)")
    ax3.set_xlabel("Relativistic parameter (v / c)^2")
    ax3.set_ylabel("1s spin E_B / E_E (%)")
    ax3.legend(frameon=False, fontsize=7.5, loc="upper left")

    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_double_well_charts(
    times: np.ndarray,
    x_uncoupled: np.ndarray,
    x_radiating: np.ndarray,
    p_antibond_unc: np.ndarray,
    p_antibond_rad: np.ndarray,
    seps: np.ndarray,
    u_parallel: np.ndarray,
    u_antiparallel: np.ndarray,
) -> Figure:
    """Three-panel double-well diagnostics: single-electron tunneling dipole `<x>(t)` showing radiative
    capture into symmetric bonding `sigma_g` (left), antibonding `sigma_u*` occupancy decay (middle),
    and two-electron magnetic Breit spin-spin interaction `U_mag(R)` for parallel (`up-up`) vs
    antiparallel (`up-down`) spins against `1 / R^3` (right)."""
    fig, (ax1, ax2, ax3) = charts.subplots(int(chart_width * 1.35), chart_height, ncols=3, layout="constrained")

    ax1.plot(times, x_uncoupled, ":", color=uncoupled_colour, label="Uncoupled (alpha = 0)")
    ax1.plot(times, x_radiating, "-", color=transverse_colour, label="Self-field bonding")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Tunneling dipole <x>")
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right")

    ax2.plot(times, p_antibond_unc, ":", color=uncoupled_colour, label="Uncoupled")
    ax2.plot(times, p_antibond_rad, "-", color=full_colour, label="Radiative capture -> sigma_g")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Antibonding occupancy p(sigma_u*)")
    ax2.set_ylim(-0.04, 0.65)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")

    r_dense = np.linspace(float(seps.min()), float(seps.max()), 50)
    c3 = float(u_parallel[1] * (seps[1] ** 3))
    ax3.axhline(0.0, color=uncoupled_colour, linestyle=":", linewidth=0.9)
    ax3.plot(r_dense, c3 / (r_dense ** 3), "--", color=uncoupled_colour, alpha=0.8, label="+/- C / R^3")
    ax3.plot(r_dense, -c3 / (r_dense ** 3), "--", color=uncoupled_colour, alpha=0.8)
    ax3.plot(seps, u_parallel, "o-", color=full_colour, label="Parallel spins (up-up)")
    ax3.plot(seps, u_antiparallel, "s-", color=transverse_colour, label="Antiparallel (up-down)")
    ax3.set_xlabel("Well separation R (cells)")
    ax3.set_ylabel("Breit spin-spin U_mag")
    ax3.legend(frameon=False, fontsize=7.5, loc="upper right")

    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_logistic_universality_charts(
    times: np.ndarray,
    p0_vals: np.ndarray,
    p1s_curves: list[np.ndarray],
    t_halfs: np.ndarray,
    gamma_shift: float,
    gamma_rad: float,
) -> Figure:
    """Three-panel logistic universality and radiated-power test across initial ground-state admixtures `p_0`:
    raw ground-state growth curves `p_1s(t)` (left), time-shifted collapse `p_1s(t - t_half)` overlaid with
    the zero-fit logistic prediction using `gamma_rad = 4 * P_rad / omega_0` (middle), and `t_half` against
    `ln((1 - p_0) / p_0)` comparing the shift rate `gamma_shift` with `gamma_rad` (right)."""
    fig, (ax1, ax2, ax3) = charts.subplots(int(chart_width * 1.35), chart_height, ncols=3, layout="constrained")
    colours = [strong_colour, full_colour, transverse_colour, magnetic_colour]

    for p0, curve, col in zip(p0_vals, p1s_curves, colours):
        lbl = f"p_0 = {p0:.0e}"
        ax1.plot(times, curve, "-", color=col, label=lbl)
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Ground-state population p_1s")
    ax1.set_ylim(-0.04, 1.04)
    ax1.legend(frameon=False, fontsize=7.5, loc="lower right")

    for p0, curve, th, col in zip(p0_vals, p1s_curves, t_halfs, colours):
        ax2.plot(times - th, curve, "-", color=col, alpha=0.9, label=f"p_0 = {p0:.0e}")
    span = min(680.0, max(300.0, 4.0 / max(gamma_rad, 1e-4)))
    dt_grid = np.linspace(-span, span, 120)
    logistic_pred = 1.0 / (1.0 + np.exp(-np.clip(gamma_rad * dt_grid, -40.0, 40.0)))
    ax2.plot(dt_grid, logistic_pred, "--", color=uncoupled_colour, linewidth=1.6, label=f"Logistic (gamma_rad={gamma_rad:.4f})")
    ax2.set_xlabel("Shifted time t - t_half")
    ax2.set_ylabel("Ground-state population p_1s")
    ax2.set_xlim(-span, span)
    ax2.set_ylim(-0.04, 1.04)
    ax2.legend(frameon=False, fontsize=7.0, loc="upper left")

    logits = np.log((1.0 - p0_vals) / p0_vals)
    slope, intercept = np.polyfit(logits, t_halfs, 1)
    x_line = np.linspace(float(logits.min()) * 0.8, float(logits.max()) * 1.05, 40)
    ax3.plot(x_line, intercept + slope * x_line, "-", color=transverse_colour, label=f"Shift fit (gamma={gamma_shift:.4f})")
    x_mid, y_mid = float(np.mean(logits)), float(np.mean(t_halfs))
    ax3.plot(x_line, y_mid + (x_line - x_mid) / max(gamma_rad, 1e-8), "--", color=full_colour, label=f"1 / gamma_rad ({gamma_rad:.4f})")
    ax3.plot(logits, t_halfs, "o", color=magnetic_colour, markersize=5.0)
    ax3.set_xlabel("Initial log-odds ln((1 - p_0) / p_0)")
    ax3.set_ylabel("Half-transfer time t_half")
    ax3.legend(frameon=False, fontsize=7.5, loc="upper left")

    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
    return fig
