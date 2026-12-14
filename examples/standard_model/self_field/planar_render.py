"""Planar GPU house-style rendering (`numga.render` and `examples.util.staggered`) and shared-style
diagnostic charts for the two-dimensional symplectic Maxwell–Dirac self-field example.

Each animation stacks two rows of square panels on a black background:
- Top row: the staggered electron `MultiChain` brought onto a refined periodic grid via
  `staggered.brought_to_sites` and coloured in non-blinking red, green, and blue through
  `staggered.component_rotation` (as in `hydrogen_molecule/planar_render.py`).
- Bottom row: the coupled planar electromagnetic field on the same refined grid, with electric
  magnitude `|E|` in amber and out-of-plane magnetic magnitude `|B_z|` in blue.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.standard_model.self_field import numerical, planar
from examples.util import charts, staggered
from numga import NumpyContext, stack
from numga.chains import MultiChain
from numga.extensor import Extensor
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

mv = planar.mv
smv = NumpyContext(planar.space).multivector

panel_size = 220
panel_gap = 2
gap_rgb = np.array([16, 20, 34], dtype=np.uint8)
chart_width, chart_height = 680, 240
refinement = 2
exposure_percentile = 99.4

internal_blades = stack((mv.scalar(), mv.ts, mv.ta, mv.sa))                   # [4] Electron+
field_inks = np.array([[1.00, 0.66, 0.12], [0.10, 0.40, 1.00]], dtype=np.float32)

uncoupled_colour = to_rgb("#64748b")
transverse_colour = to_rgb("#0284c7")
full_colour = to_rgb("#ea580c")
strong_colour = to_rgb("#b91c1c")
magnetic_colour = to_rgb("#7c3aed")


def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA render to `uint8` RGB."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0.0, 1.0) * 255.0).astype(np.uint8)


def grid_camera(positions: planar.SpacePoint, size_px: int) -> Camera:
    """Orthographic camera framing the planar cubical torus tightly at `size_px`."""
    coords = np.asarray((stack((planar.smv.x, planar.smv.y))[:, None] & positions.batch()[None, :]).to_array(), dtype=float)
    low = coords.min(axis=-1)
    high = coords.max(axis=-1)
    centre = 0.5 * (low + high)
    half_span = 0.5 * (high - low)
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, centre, half_span, int(size_px))


def sample_places(cubical: Cubical, positions: planar.SpacePoint, factor: int):
    """Refined grid positions (`factor` times `cubical.shape`) in NumPy context for `contours.picture`."""
    coords = np.asarray((stack((planar.smv.x, planar.smv.y))[:, None] & positions.batch()[None, :]).to_array(), dtype=float)
    vertices = smv.vector(coords.T).dual()                                    # [V] SpacePoint-
    across = vertices[cubical.shape[1]] - vertices[0]
    up = vertices[1] - vertices[0]
    sx, sy = np.meshgrid(*(np.arange(n * factor) / factor for n in cubical.shape), indexing="ij")
    return vertices[0] + sx.ravel() * across + sy.ravel() * up


def real_components(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """All real components of planar `electron` brought onto a grid `factor` times as fine (`[16, *fine]`)."""
    parts = []
    for grade, chain in electron.items():
        comps = np.asarray(
            (planar.electron_metric(internal_blades)[:, None] & chain.batch()[None]).select[0].to_array(),
            dtype=np.float32,
        )                                                                     # [4, N[grade]]
        at_sites = np.moveaxis(staggered.brought_to_sites(comps, cubical, grade, factor), 0, 1)
        parts.append(at_sites.reshape((-1,) + at_sites.shape[2:]))
    return np.concatenate(parts, axis=0).astype(np.float32)


def first_rotation(cubical: Cubical) -> np.ndarray:
    """Permutation placing the two edge scalar components (`xt`, `yt`) and vertex `sa` in the first three rows."""
    n_blades = internal_blades.shape[0]
    n_kinds = [len(staggered.cell_kinds(cubical, grade)) for grade in range(cubical.n_dim + 1)]
    edges = n_blades * (n_kinds[0] + np.arange(n_kinds[1]))
    pick = np.concatenate((edges, [3]))
    order = np.concatenate((pick, np.setdiff1d(np.arange(n_blades * sum(n_kinds)), pick)))
    return np.eye(len(order))[order]


def shown_rows(runs: list[list[MultiChain]], cubical: Cubical) -> np.ndarray:
    """Three orthonormal component rows chosen once across `runs` via `staggered.component_rotation`."""
    first = first_rotation(cubical)
    n_frames = len(runs[0])
    if n_frames < 2 or min(cubical.shape) < 8:
        return first[:3].astype(np.float32)
    sample_idx = np.unique(np.linspace(0, n_frames - 1, min(n_frames, 12), dtype=int))
    components = np.stack([[real_components(run[i], cubical, 1) for i in sample_idx] for run in runs])
    n_runs, n_samp, n_comp = components.shape[:3]
    by_frame = np.moveaxis(components, 2, 0).reshape(n_comp, n_runs, n_samp, -1)
    return staggered.component_rotation(by_frame, first, np.ones((n_comp, n_comp)))[:3].astype(np.float32)


def photon_eb_grid(
    cubical: Cubical,
    spacing: float,
    potential: Extensor,
    electric: Extensor,
    transverse_only: bool,
    factor: int,
) -> np.ndarray:
    """Refined planar electric (`|E|`) and out-of-plane magnetic (`|B_z|`) field strengths (`[*fine, 2]`)."""
    e_shown = numerical.transverse_edges(cubical, spacing, electric) if transverse_only else electric
    e_arr = np.asarray(e_shown.batch().to_array(), dtype=np.float32).ravel()
    e_sites = staggered.brought_to_sites(e_arr, cubical, 1, factor)           # [2, *fine]
    e_mag = np.sqrt(np.maximum(np.sum(e_sites ** 2, axis=0), 0.0)).astype(np.float32)

    magnetic = (cubical.d[1] * potential) / float(spacing)
    b_arr = np.asarray(magnetic.batch().to_array(), dtype=np.float32).ravel()
    b_sites = staggered.brought_to_sites(b_arr, cubical, 2, factor)           # [1, *fine]
    b_mag = np.abs(b_sites[0]).astype(np.float32)
    return np.stack((e_mag, b_mag), axis=-1)


def render_tiles(
    cubical: Cubical,
    spacing: float,
    tile_runs: list[list[planar.State]],
    field_transverse: list[bool],
    charges: list[float],
    size_px: int = panel_size,
    shared_field_exposure: bool = True,
) -> Iterator[np.ndarray]:
    """Yields two-row GPU-rendered planar frames: RGB staggered electron on top, amber `|E|` and
    blue `|B_z|` electromagnetic field on the bottom."""
    n_tiles = len(tile_runs)
    n_frames = len(tile_runs[0])
    factor = refinement if min(cubical.shape) >= 8 else 1
    positions = planar.cell_middles(cubical, spacing)[0]
    places = sample_places(cubical, positions, factor)
    display_topology = Simplicial.grid(tuple(n * factor for n in cubical.shape))
    camera = grid_camera(positions, size_px)
    zero_z = np.zeros(places.shape[0], dtype=np.float32)

    coulomb_runs = [
        [planar.to_coulomb_gauge(cubical, spacing, q, st[0], st[1]) for st in run]
        for run, q in zip(tile_runs, charges)
    ]
    rows = shown_rows(coulomb_runs, cubical)
    e_grids = [
        [np.abs(np.moveaxis(np.tensordot(rows, real_components(psi, cubical, factor), axes=1), 0, -1)) for psi in run]
        for run in coulomb_runs
    ]
    active = [g[g.max(axis=-1) > 0.05 * g.max()] for run in e_grids for g in run if g.max() > 1e-12]
    e_exp = max(float(np.percentile(np.concatenate(active, axis=0), exposure_percentile)), 1e-7) if active else 1.0

    f_grids = [
        [photon_eb_grid(cubical, spacing, st[1], st[2], is_tr, factor) for st in run]
        for run, is_tr in zip(tile_runs, field_transverse)
    ]
    ef_peaks = [max(float(np.percentile(g[..., 0], 99.4)) for g in run) for run in f_grids]
    bf_peaks = [max(float(np.percentile(g[..., 1], 99.4)) for g in run) for run in f_grids]
    ef_shared = max(max(ef_peaks), 1e-6)
    bf_shared = max(max(bf_peaks), 1e-6)

    v_gap = np.full((size_px, panel_gap, 3), gap_rgb, dtype=np.uint8)
    row_width = n_tiles * size_px + (n_tiles - 1) * panel_gap
    h_gap = np.full((panel_gap, row_width, 3), gap_rgb, dtype=np.uint8)

    for frame in range(n_frames):
        top_panels, bot_panels = [], []
        for t in range(n_tiles):
            rgb_e = np.clip(e_grids[t][frame].reshape(-1, 3) / e_exp, 0.0, 1.0)
            top_panels.append(black_composite(drawing.composited([contours.picture(places, display_topology, zero_z, rgb_e, camera)])))

            ef_s = ef_shared if shared_field_exposure else max(ef_peaks[t], 1e-6)
            bf_s = bf_shared if shared_field_exposure else max(bf_peaks[t], 1e-6)
            fg = f_grids[t][frame]
            e_n = np.clip(fg[..., 0].ravel() / ef_s, 0.0, 1.0)
            b_n = np.clip(fg[..., 1].ravel() / bf_s, 0.0, 1.0)
            rgb_f = np.clip(e_n[:, None] * field_inks[0] + b_n[:, None] * field_inks[1], 0.0, 1.0)
            bot_panels.append(black_composite(drawing.composited([contours.picture(places, display_topology, zero_z, rgb_f, camera)])))

        top_row = np.concatenate([p for pair in zip(top_panels, [v_gap] * n_tiles) for p in pair][:-1], axis=1)
        bot_row = np.concatenate([p for pair in zip(bot_panels, [v_gap] * n_tiles) for p in pair][:-1], axis=1)
        yield np.concatenate((top_row, h_gap, bot_row), axis=0)


@charts.style()
def draw_conservation_charts(
    times: np.ndarray,
    p2p_uncoupled: np.ndarray,
    p2p_trans: np.ndarray,
    p2p_full: np.ndarray,
    p2p_pure: np.ndarray,
    closed_times: np.ndarray,
    e_elec_closed: np.ndarray,
    e_photon_closed: np.ndarray,
) -> Figure:
    """Two-panel planar Maxwell–Dirac diagnostics: open-rim `1s + 2p` radiative decay across couplings
    and pure-2p stability (left), and closed-cavity symplectic energy exchange conserving
    `E_electron + E_photon` (right)."""
    fig, (ax1, ax2) = charts.subplots(chart_width, chart_height, ncols=2, layout="constrained")

    ax1.plot(times, p2p_uncoupled, ":", color=uncoupled_colour, label="Uncoupled (q = 0)")
    ax1.plot(times, p2p_pure, "-.", color=magnetic_colour, label="Pure 2p (no 1s seed)")
    ax1.plot(times, p2p_trans, "-", color=transverse_colour, label="Transverse self-field")
    ax1.plot(times, p2p_full, "--", color=full_colour, label="Full self-field")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Excited occupancy (1 - p_1s)")
    ax1.set_ylim(-0.04, 1.10)
    ax1.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.90))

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
def draw_equilibrium_charts(
    charges: np.ndarray,
    radii_1s: np.ndarray,
    vc_vals: np.ndarray,
    eb_over_ee_1s: np.ndarray,
) -> Figure:
    """Two-panel planar static self-field equilibrium diagnostics: electrostatic orbital swelling
    `R(q) / R(0)` (left) and permanent `1s` spin magnetic-to-electric ratio `E_B / E_E` vs `(v/c)^2` (right)."""
    fig, (ax1, ax2) = charts.subplots(chart_width, chart_height, ncols=2, layout="constrained")

    ax1.plot(charges, radii_1s / radii_1s[0], "o-", color=transverse_colour, label="1s radius R / R(0)")
    ax1.set_xlabel("Coupling charge q")
    ax1.set_ylabel("Normalized orbital radius")
    ax1.legend(frameon=False)

    vc2 = vc_vals ** 2
    slope = float(np.dot(vc2, eb_over_ee_1s * 100.0) / max(float(np.dot(vc2, vc2)), 1e-12))
    ax2.plot(np.concatenate(([0.0], vc2)), slope * np.concatenate(([0.0], vc2)), "--", color=magnetic_colour, label="Dirac mu ~ (v/c)^2")
    ax2.plot(vc2, eb_over_ee_1s * 100.0, "o", color=transverse_colour, label="1s spin E_B / E_E (%)")
    ax2.set_xlabel("Relativistic parameter (v / c)^2")
    ax2.set_ylabel("1s spin E_B / E_E (%)")
    ax2.legend(frameon=False)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    return fig
