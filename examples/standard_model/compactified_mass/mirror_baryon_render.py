"""The baryon and its mirror have coincident ordinary energies and opposite chiral readings.

The bound states are shown on a surface of equal probability density. Its colour
records the local chiral energy density, from blue through silver to red.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.standard_model.compactified_mass import core, render
from examples.util import charts, solvers, staggered
from numga.chains import MultiChain
from numga.render import volumes
from numga.topology import Cubical

# Colour palette shared between the spectral flow chart and the 3D mode tint.
plus_colour = "#be123c"
minus_colour = "#0284c7"
lump_colour = "#94a3b8"
continuum_colour = render.continuum_colour
guide_colour = render.guide_colour

# Side-by-side two-panel chart pixel dimensions within `charts.DESIGN_WIDTH` (`800` px).
flow_chart_size = (680, 320)

# Volumetric RGB tints for negative, neutral, and positive local chiral energy density.
positive_rgb = np.array(to_rgb("#e11d48"), dtype=np.float64)                  # [3]
negative_rgb = np.array(to_rgb("#0284c7"), dtype=np.float64)                  # [3]
neutral_rgb = np.array([0.86, 0.88, 0.92], dtype=np.float64)                  # [3]
# Chiral-energy share of `mass` at which the 3D surface reaches full crimson or cerulean saturation.
chiral_saturation = 0.35


# --- plumbing -------------------------------------------------------------------------
def _crossing_fields(
    states: MultiChain,
    energies: core.Scalar,
    cubical: Cubical,
    mass: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Basis-invariant probability density (`[n_fine, n_fine, n_fine]`) and RGB chiral-energy tint
    (`[n_fine, n_fine, n_fine, 3]`) for the crossing doublet `states` (`[n_crossing] MultiChain`)
    of `energies` (`[n_crossing] Scalar+`), refined by `render.refinement`."""
    at_vertices = staggered.colocated(states, cubical, core.space_axes, core.mv.t)   # [n_crossing] Fermion+[V]
    duals = core.fermion_duality(at_vertices)                                 # [n_crossing] Fermion-[V]
    vertex_density = (duals & at_vertices).select[0].mean(axis=0)             # Scalar+[V]
    handed_density = (duals & core.handedness(at_vertices)).select[0]         # [n_crossing] Scalar+[V]
    chiral_density = (solvers.held_as(energies, handed_density) * handed_density).mean(axis=0)   # Scalar+[V]

    shape = cubical.shape
    density_grid = np.asarray(vertex_density.batch().to_array(), dtype=np.float64).reshape(shape)
    chiral_grid = np.asarray(chiral_density.batch().to_array(), dtype=np.float64).reshape(shape)
    fine_pair = volumes.upsample(np.stack((density_grid, chiral_grid), axis=-1), render.refinement)
    density_fine = np.maximum(fine_pair[..., 0], 0.0)                         # [n_fine, n_fine, n_fine]
    chiral_fine = fine_pair[..., 1]                                           # [n_fine, n_fine, n_fine]

    # Normalized local chiral energy per unit density, smoothly signed across the zero crossing.
    ratio = chiral_fine / (mass * np.maximum(density_fine, 1e-12 * max(float(density_fine.max()), 1.0)))
    weight = np.clip(np.abs(ratio) / chiral_saturation, 0.0, 1.0)[..., None]  # [n_fine, n_fine, n_fine, 1]
    target = np.where(ratio[..., None] >= 0.0, positive_rgb, negative_rgb)    # [n_fine, n_fine, n_fine, 3]
    tint = (1.0 - weight) * neutral_rgb + weight * target                     # [n_fine, n_fine, n_fine, 3]
    return density_fine, tint


# --- figures & animations -------------------------------------------------------------
@charts.style()
def mirror_chiral_flow_figure(
    sizes: np.ndarray,
    crossing_ordinary_plus: core.Scalar,
    crossing_ordinary_minus: core.Scalar,
    lump_ordinary: core.Scalar,
    crossing_chiral_plus: core.Scalar,
    crossing_chiral_minus: core.Scalar,
    lump_chiral: core.Scalar,
    mr_crossing: float,
) -> Figure:
    """Draws the two-panel comparison of ordinary `sa`-energies (left) beside `chiral_energies`
    (right) over `sizes` (`[n_radii]`, dimensionless `M R`), all energies scaled by `M`. The
    `B = +1` and `B = -1` crossing doublets (`[n_radii, n_crossing] Scalar+`) coincide in the left
    panel and cross zero in opposite directions in the right panel, over the gapped `B = 0` lump
    band (`[n_radii, n_lump] Scalar+`)."""
    figure, (ax_sa, ax_chiral) = charts.subplots(*flow_chart_size, nrows=1, ncols=2, sharey=True, layout="constrained")
    ticks = sorted({1.0, 2.5, round(mr_crossing, 2)})

    for axis, title in ((ax_sa, "ordinary (sa)"), (ax_chiral, "chiral")):
        axis.axhspan(1.0, 1.2, color=continuum_colour, alpha=0.75, zorder=0)
        axis.axhspan(-1.2, -1.0, color=continuum_colour, alpha=0.75, zorder=0)
        axis.axhline(0.0, color=guide_colour, linestyle="--", linewidth=charts.FRAME_WIDTH, zorder=1)
        axis.axvline(mr_crossing, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
        axis.set_xlim(float(sizes[0]), float(sizes[-1]))
        axis.set_ylim(-1.2, 1.2)
        axis.set_xticks(ticks)
        axis.set_yticks([-1.0, 0.0, 1.0])
        axis.set_xlabel("M R")
        axis.set_title(title)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    ax_sa.set_ylabel("E / M")

    # Complete gapped B = 0 lump band: symmetric positive and negative branches in both panels.
    lump_ord = np.asarray(lump_ordinary.to_array(), dtype=np.float64).reshape(len(sizes), -1)
    lump_chi = np.asarray(lump_chiral.to_array(), dtype=np.float64).reshape(len(sizes), -1)
    n_lump_half = lump_ord.shape[1] // 2
    for axis, values, labelled in ((ax_sa, lump_ord, True), (ax_chiral, lump_chi, False)):
        axis.plot(sizes, values, color=lump_colour, linewidth=0.35 * charts.LINE_WIDTH, alpha=0.35, zorder=2)
        for branch, first in ((values[:, :n_lump_half].mean(axis=1), True), (values[:, n_lump_half:].mean(axis=1), False)):
            axis.plot(
                sizes, branch, color=lump_colour, linewidth=charts.LINE_WIDTH, linestyle="--",
                zorder=2, label="B = 0" if (labelled and first) else None,
            )

    # Crossing doublet in ordinary `sa`-energy: B = +1 and B = -1 coincide identically as +-E pairs.
    ord_p = np.asarray(crossing_ordinary_plus.to_array(), dtype=np.float64).reshape(len(sizes), -1)
    ord_m = np.asarray(crossing_ordinary_minus.to_array(), dtype=np.float64).reshape(len(sizes), -1)
    n_half = ord_p.shape[1] // 2
    ax_sa.plot(sizes, ord_p, color=plus_colour, linewidth=0.6 * charts.LINE_WIDTH, alpha=0.5, zorder=3)
    for branch, first in ((ord_p[:, :n_half].mean(axis=1), True), (ord_p[:, n_half:].mean(axis=1), False)):
        ax_sa.plot(
            sizes, branch, color=plus_colour, linewidth=1.4 * charts.LINE_WIDTH, zorder=4,
            label="B = +1" if first else None,
        )
    for branch, first in ((ord_m[:, :n_half].mean(axis=1), True), (ord_m[:, n_half:].mean(axis=1), False)):
        ax_sa.plot(
            sizes, branch, color=minus_colour, linestyle="none", marker="o", markersize=charts.MARKER_SIZE,
            markerfacecolor="none", markeredgewidth=charts.LINE_WIDTH, zorder=5,
            label="B = -1" if first else None,
        )

    # Crossing doublet in `chiral_energies`: all 16 states of B = +1 and B = -1 cross zero in opposite senses.
    chi_p = np.asarray(crossing_chiral_plus.to_array(), dtype=np.float64).reshape(len(sizes), -1)
    chi_m = np.asarray(crossing_chiral_minus.to_array(), dtype=np.float64).reshape(len(sizes), -1)
    ax_chiral.plot(sizes, chi_p, color=plus_colour, linewidth=0.5 * charts.LINE_WIDTH, alpha=0.45, zorder=3)
    ax_chiral.plot(sizes, chi_m, color=minus_colour, linewidth=0.5 * charts.LINE_WIDTH, alpha=0.45, zorder=3)
    ax_chiral.plot(
        sizes, chi_p.mean(axis=1), color=plus_colour, linewidth=1.4 * charts.LINE_WIDTH, marker="o",
        markersize=0.75 * charts.MARKER_SIZE, zorder=4,
    )
    ax_chiral.plot(
        sizes, chi_m.mean(axis=1), color=minus_colour, linewidth=1.4 * charts.LINE_WIDTH, marker="o",
        markersize=0.75 * charts.MARKER_SIZE, markerfacecolor="none", markeredgewidth=charts.LINE_WIDTH, zorder=5,
    )

    ax_sa.legend(
        frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.89),
        handlelength=1.4, labelspacing=0.3, borderaxespad=0.25,
    )
    return figure


def mirror_baryon_mode_frames(
    cubical: Cubical,
    crossing_plus: Iterable[tuple[MultiChain, core.Scalar]],
    crossing_minus: Iterable[tuple[MultiChain, core.Scalar]],
    mass: float,
    box_half: float,
    panel_px: int,
) -> Iterator[np.ndarray]:
    """Yields side-by-side `[panel_px, 2 * panel_px + panel_gap, 3]` `uint8` RGB frames across
    Skyrmion sizes for the `B = +1` (left) and `B = -1` (right) crossing doublets, each drawn as
    its probability-density isosurface at `render.surface_level` of its peak and tinted by its
    local signed chiral energy density from cerulean (`-`) through silver (`0`) to crimson (`+`)."""
    shape = cubical.shape
    divider = np.full((panel_px, render.panel_gap, 3), render.gap_rgb, dtype=np.uint8)
    for (states_plus, energies_plus), (states_minus, energies_minus) in zip(crossing_plus, crossing_minus):
        density_plus, tint_plus = _crossing_fields(states_plus, energies_plus, cubical, mass)
        density_minus, tint_minus = _crossing_fields(states_minus, energies_minus, cubical, mass)
        left = render.traced_panel(
            tint_plus, volumes.blade_inks, density_plus, render.surface_level * float(density_plus.max()),
            shape, 2 * box_half, panel_px,
        )
        right = render.traced_panel(
            tint_minus, volumes.blade_inks, density_minus, render.surface_level * float(density_minus.max()),
            shape, 2 * box_half, panel_px,
        )
        yield np.concatenate((left, divider, right), axis=1)
