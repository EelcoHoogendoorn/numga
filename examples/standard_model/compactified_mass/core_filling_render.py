"""This module draws the spectrum and localization chart and GPU-rendered planar field animation for
the vortex core-filling experiment in `Algebra("t-s+a+d+")`.

Internal mass vectors in `(s, a, d)` map onto an orthonormal Bloch-sphere colour basis centred on
mid-grey (`|m| = 0`), with constant-luminance equatorial hues for `(s, a)` (red-orange and
cyan-blue along `+s` and `-s`, green and violet along `+a` and `-a`), bright white along `+d`, and
black along `-d`. Bound-state probability densities render on a shared linear brightness scale
across all frames and both filling topologies so delocalization and topological tearing read
directly by eye.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.compactified_mass import core_filling
from examples.util import charts
from numga import stack
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

# Orthonormal Bloch-sphere RGB basis: red-orange/cyan-blue along `s`, green/violet along `a`, white/black along `±d`.
chroma_scale = 0.46
mass_inks = np.array([
    chroma_scale * np.array([2.0, -1.0, -1.0]) / np.sqrt(6.0),
    chroma_scale * np.array([0.0, 1.0, -1.0]) / np.sqrt(2.0),
    [0.5, 0.5, 0.5],
])                                                                            # [3, 3]
panel_pixels = 152
panel_gap = 6
border_pixels = 2
frame_rgb = np.array([203, 213, 225], dtype=np.uint8)
chart_size = (640, 360)

same_colour = "#1d4ed8"
opp_colour = "#be123c"
excited_colour = "#64748b"
continuum_colour = "#e2e8f0"
guide_colour = "#94a3b8"


def _black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA render to `uint8` RGB bytes."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def _periodic_display(
    cubical: Cubical,
    positions: core_filling.SpacePoint,
    n_pixels: int,
) -> tuple[Simplicial, core_filling.SpacePoint, Camera]:
    """Builds the periodic-wrapped `(nx + 1, ny + 1)` display grid, vertex points, and tight
    orthographic camera spanning the full torus period."""
    nx, ny = cubical.shape
    local_smv = positions.context.multivector
    readings = stack((local_smv.x, local_smv.y))[:, None] & positions.batch()[None, :]   # [2, V] SpaceScalar+
    low, high = readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array()
    step = (high - low) / np.array([nx - 1, ny - 1])
    grid_x, grid_y = np.meshgrid(
        low[0] + np.arange(nx + 1) * step[0],
        low[1] + np.arange(ny + 1) * step[1],
        indexing="ij",
    )
    coords = np.stack((grid_x.ravel(), grid_y.ravel()), axis=-1)              # [(nx + 1) * (ny + 1), 2]
    points = local_smv.vector(coords).dual()                                  # [(nx + 1) * (ny + 1)] SpacePoint-
    span = np.array([nx, ny]) * step
    camera = Camera(
        local_smv.x, local_smv.y, 0 * local_smv.x, 0 * local_smv.x, 1.0, low + 0.5 * span, 0.5 * span, n_pixels,
    )
    return Simplicial.grid((nx + 1, ny + 1)), points, camera


def _wrap_periodic(rgb: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Appends the periodic seam row and column onto `[n_frames, V, 3]` vertex colours so the full
    periodic square renders symmetrically."""
    grid = rgb.reshape((-1, shape[0], shape[1], 3))
    wrapped = np.pad(grid, ((0, 0), (0, 1), (0, 1), (0, 0)), mode="wrap")
    return wrapped.reshape((-1, (shape[0] + 1) * (shape[1] + 1), 3))


def _mass_colours(vertex_masses: core_filling.MassVector, mass: float) -> np.ndarray:
    """Maps `[n_frames] MassVector+[V]` vertex mass vectors to `[n_frames, V, 3]` RGB colours."""
    local_mv = vertex_masses.context.multivector
    axes = stack((local_mv.s, local_mv.a, local_mv.d))                        # [3] MassVector+
    parts = np.asarray(axes[:, None, None].scalar_product(vertex_masses.batch()).to_array())   # [3, n_frames, V]
    return np.clip(0.5 + np.einsum("ifv,ik->fvk", parts / mass, mass_inks), 0.0, 1.0)


def _render_panel(
    display_topology: Simplicial,
    points: core_filling.SpacePoint,
    camera: Camera,
    rgb: np.ndarray,
) -> np.ndarray:
    """Renders one `[n_pixels, n_pixels, 3]` `uint8` RGB panel from `[V_display, 3]` vertex colours."""
    zeros = np.zeros(len(rgb))
    return _black_composite(drawing.composited([contours.picture(points, display_topology, zeros, rgb, camera)]))


def modes_animation(
    cubical: Cubical,
    positions: core_filling.SpacePoint,
    same_masses: core_filling.MassVector,
    opp_masses: core_filling.MassVector,
    same_densities: core_filling.Scalar,
    opp_densities: core_filling.Scalar,
    mass: float,
) -> Iterator[np.ndarray]:
    """Yields `2 x 2` RGB frames comparing same-sign (`Q = 0`, left) and opposite-sign (`Q = 2`,
    right) internal mass vectors (top row) and lowest-multiplet bound probability densities (bottom
    row) across the core-filling and unwinding sweep, on one fixed linear density exposure."""
    display_topology, points, camera = _periodic_display(cubical, positions, panel_pixels)
    shape = (cubical.shape[0], cubical.shape[1])
    same_mass_rgb = _wrap_periodic(_mass_colours(same_masses, mass), shape)
    opp_mass_rgb = _wrap_periodic(_mass_colours(opp_masses, mass), shape)
    same_rho = np.asarray(same_densities.batch().to_array())                  # [n_frames, V]
    opp_rho = np.asarray(opp_densities.batch().to_array())                    # [n_frames, V]
    # One shared linear peak across all frames and both topologies keeps delocalization visible without clipping.
    peak = max(float(same_rho.max()), float(opp_rho.max()), 1e-12)
    same_rho_rgb = _wrap_periodic(np.repeat(np.clip(same_rho / peak, 0.0, 1.0)[..., None], 3, axis=-1), shape)
    opp_rho_rgb = _wrap_periodic(np.repeat(np.clip(opp_rho / peak, 0.0, 1.0)[..., None], 3, axis=-1), shape)

    h_gap = np.broadcast_to(frame_rgb, (panel_pixels, panel_gap, 3))
    inner_width = 2 * panel_pixels + panel_gap
    v_gap = np.broadcast_to(frame_rgb, (panel_gap, inner_width, 3))
    full_side = inner_width + 2 * border_pixels
    for frame in range(len(same_rho)):
        top_left = _render_panel(display_topology, points, camera, same_mass_rgb[frame])
        top_right = _render_panel(display_topology, points, camera, opp_mass_rgb[frame])
        bot_left = _render_panel(display_topology, points, camera, same_rho_rgb[frame])
        bot_right = _render_panel(display_topology, points, camera, opp_rho_rgb[frame])
        top_row = np.concatenate((top_left, h_gap, top_right), axis=1)
        bot_row = np.concatenate((bot_left, h_gap, bot_right), axis=1)
        inner = np.concatenate((top_row, v_gap, bot_row), axis=0)
        canvas = np.broadcast_to(frame_rgb, (full_side, full_side, 3)).copy()
        canvas[border_pixels:-border_pixels, border_pixels:-border_pixels] = inner
        yield canvas


@charts.style()
def levels_figure(
    stages: np.ndarray,
    same_energies: core_filling.Scalar,
    opp_energies: core_filling.Scalar,
    same_floors: core_filling.Scalar,
    opp_floors: core_filling.Scalar,
    same_ipr: core_filling.Scalar,
    opp_ipr: core_filling.Scalar,
    mass: float,
    n_bound: int,
) -> Figure:
    """Draws the energy spectrum `E / M` (top row) with local mass-gap envelope `±min|m| / M` and
    bound-multiplet localization `V * IPR` (bottom row) side by side for same-sign (`Q = 0`, left)
    and opposite-sign (`Q = 2`, right) core filling (`0` to `1`) and unwinding toward `+d` (`1` to `2`)."""
    figure, axes = charts.subplots(
        *chart_size, nrows=2, ncols=2, sharex="col", sharey="row",
        gridspec_kw={"height_ratios": [1.8, 1.0]}, layout="constrained",
    )
    same_ev = np.asarray(same_energies.to_array()) / mass                     # [n_stages, n_states]
    opp_ev = np.asarray(opp_energies.to_array()) / mass                       # [n_stages, n_states]
    same_fl = np.asarray(same_floors.to_array()) / mass                       # [n_stages]
    opp_fl = np.asarray(opp_floors.to_array()) / mass                         # [n_stages]
    same_loc = np.asarray(same_ipr.to_array())                                # [n_stages]
    opp_loc = np.asarray(opp_ipr.to_array())                                  # [n_stages]

    n_states = same_ev.shape[1]
    half_bound = n_bound // 2
    mid = n_states // 2
    bound_slice = slice(mid - half_bound, mid + half_bound)
    x_low, x_high = float(stages[0]), float(stages[-1])

    for col, (ev, floor, loc, colour) in enumerate((
        (same_ev, same_fl, same_loc, same_colour),
        (opp_ev, opp_fl, opp_loc, opp_colour),
    )):
        ax_e, ax_l = axes[0, col], axes[1, col]
        ax_e.axhspan(1.0, 1.25, color=continuum_colour, alpha=0.75, zorder=0)
        ax_e.axhspan(-1.25, -1.0, color=continuum_colour, alpha=0.75, zorder=0)
        ax_e.axhline(0.0, color=guide_colour, linestyle="--", linewidth=charts.FRAME_WIDTH, zorder=1)
        ax_e.axvline(1.0, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
        ax_e.plot(stages, floor, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=2)
        ax_e.plot(stages, -floor, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=2)
        # Plot excited levels beneath the `n_bound`-state bound multiplet so the bound branches read clearly.
        for idx in range(n_states):
            is_bound = bound_slice.start <= idx < bound_slice.stop
            ax_e.plot(
                stages, ev[:, idx],
                color=colour if is_bound else excited_colour,
                linewidth=charts.LINE_WIDTH if is_bound else 0.7 * charts.LINE_WIDTH,
                alpha=0.85 if is_bound else 0.55,
                zorder=4 if is_bound else 3,
            )
        ax_e.set_xlim(x_low, x_high)
        ax_e.set_ylim(-1.25, 1.25)
        ax_e.set_yticks([-1.0, 0.0, 1.0])
        ax_e.spines[["top", "right"]].set_visible(False)

        ax_l.axhline(1.0, color=guide_colour, linestyle="--", linewidth=charts.FRAME_WIDTH, zorder=1)
        ax_l.axvline(1.0, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
        ax_l.plot(stages, loc, color=colour, linewidth=charts.LINE_WIDTH, zorder=3)
        ax_l.set_ylim(0.85, max(float(same_loc.max()), float(opp_loc.max())) * 1.1)
        ax_l.set_xticks([tick for tick in (0.0, 0.5, 1.0, 1.5, 2.0) if x_low <= tick <= x_high])
        ax_l.set_xlim(x_low, x_high)
        ax_l.set_xlabel("filling (0–1) and unwinding (1–2)")
        ax_l.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_ylabel("E / M")
    axes[1, 0].set_ylabel("V · IPR")
    return figure
