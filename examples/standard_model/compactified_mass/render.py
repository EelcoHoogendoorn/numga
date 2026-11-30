"""This module draws charts and volumetric renders inside the periodic box for a fermion whose mass is
a direction on a compact sphere.

`relation_figure` plots a free fermion's energy against its momentum for several directions of the
mass. `spectral_flow_figure` plots the levels of a quark against the size of a Skyrmion in the
mass's direction, for windings of one, minus one, and none, alongside the levels of the
seven-dimensional chiral-quark benchmark. `electron_to_baryon_frames` sets an electron bound in a
well of potential (left) beside a quark bound by the winding of the mass's direction (right). Each
panel traces the surface on which the probability density crosses a level, coloured by the mass
direction there, upsampled four times in `numga.render.volumes.upsample` and traced by
`volumes.torus_surface` from a stationary eye.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import chain

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.compactified_mass import core
from examples.util import charts
from numga import stack
from numga.render import volumes
from numga.topology import Cubical

# Shared colour palette for the spectral flow chart.
b1_colour = "#be123c"
b1_excited_colour = "#fb7185"
bm1_colour = "#0284c7"
b0_colour = "#64748b"
ref_edge_colour = "#0f172a"
continuum_colour = "#e2e8f0"
guide_colour = "#94a3b8"

spectrum_size = (540, 340)

panel_gap = 4
gap_rgb = np.array([14, 18, 32], dtype=np.uint8)
# Trigonometric upsampling factor before ray tracing.
refinement = 4
# Stationary eye bearing and distance from the torus origin, half field of view, and ray reach in box lengths.
azimuth, elevation = np.radians(-62.0), np.radians(31.0)
eye_distance, half_angle, reach = 0.62, 0.52, 1.15
# Isosurface threshold share of first-frame peak density and surface opacity per box length.
surface_level, surface_opacity = 0.3, 100.0
# Reference grid lines per box period along each axis.
lines_per_box = 4
# Compact mass sphere directions reading pion axes (a, d, e) in red, green, blue and electron axis s in grey.
sphere_directions = stack((core.mv.a, core.mv.d, core.mv.e, core.mv.s)).dual_inverse()   # [4] Antivector-
mass_inks = np.concatenate((volumes.blade_inks, np.full((1, 3), 0.8)))        # [4, 3]


# --- plumbing -------------------------------------------------------------------------
def traced_panel(
    mass_direction: np.ndarray,
    density: np.ndarray,
    level: float,
    box_length: float,
    panel_px: int,
) -> np.ndarray:
    """Renders one panel (`uint8` RGB `[panel_px, panel_px, 3]`) of the surface on which a
    probability `density` (`[n, n, n]`) crosses `level`, coloured by `mass_direction`
    (`[n, n, n, 4]`) in `mass_inks`, traced from a stationary eye inside the periodic box."""
    sites = density.shape
    mass_fine = volumes.upsample(mass_direction, refinement)
    density_fine = volumes.upsample(density, refinement)
    periods = np.full(3, box_length)
    origin = volumes.mv.vector(periods * (np.array(sites) // 2) / sites).dual()   # [] Point-
    view = volumes.looking(
        origin, eye_distance * box_length, azimuth, elevation, half_angle, reach * box_length,
        (panel_px, panel_px),
    )
    look = volumes.Look(mass_inks, exposure=1.0, opacity=surface_opacity / box_length)
    return volumes.torus_surface(mass_fine, density_fine, level, periods, look, view, volumes.Web(), periods / lines_per_box)


# --- figures & animations -------------------------------------------------------------
@charts.style()
def spectral_flow_figure(
    mr_values: np.ndarray,
    b1_valence: core.Scalar,
    b1_excited: core.Scalar,
    bm1_valence: core.Scalar,
    b0_upper: core.Scalar,
    b0_lower: core.Scalar,
    ref_b1_valence: core.Scalar,
    mr_crossing: core.Scalar,
) -> Figure:
    """Draws the 3D compactified-mass spectral flow `E / M` versus `M R` for `B = +1`, `B = -1`
    mirror, and `B = 0` pion lump, overlaid with the seven-dimensional chiral-quark benchmark eigenvalues."""
    b1_val = np.asarray(b1_valence.to_array(), dtype=np.float64)
    b1_exc = np.asarray(b1_excited.to_array(), dtype=np.float64)
    bm1_val = np.asarray(bm1_valence.to_array(), dtype=np.float64)
    b0_up = np.asarray(b0_upper.to_array(), dtype=np.float64)
    b0_lo = np.asarray(b0_lower.to_array(), dtype=np.float64)
    ref_val = np.asarray(ref_b1_valence.to_array(), dtype=np.float64)
    mr_cross = float(mr_crossing.to_array())
    figure, ax = charts.subplots(*spectrum_size, layout="constrained")

    ax.axhspan(1.0, 1.18, color=continuum_colour, alpha=0.75, zorder=0)
    ax.axhspan(-1.18, -1.0, color=continuum_colour, alpha=0.75, zorder=0)
    ax.axhline(1.0, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax.axhline(-1.0, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax.axhline(0.0, color=guide_colour, linestyle="--", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax.axvline(mr_cross, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)

    ax.plot(mr_values, b0_up, color=b0_colour, linestyle="--", linewidth=charts.LINE_WIDTH,
            label="B = 0 lump", zorder=2)
    ax.plot(mr_values, b0_lo, color=b0_colour, linestyle="--", linewidth=charts.LINE_WIDTH, zorder=2)

    ax.plot(mr_values, b1_exc, color=b1_excited_colour, linestyle="-", linewidth=1.1, alpha=0.85,
            label="B = +1 triplet", zorder=2)
    ax.plot(mr_values, bm1_val, color=bm1_colour, linestyle="-", linewidth=1.7,
            label="B = -1 mirror", zorder=3)
    ax.plot(mr_values, b1_val, color=b1_colour, linestyle="-", linewidth=2.0,
            label="B = +1 compactified", zorder=4)
    ax.plot(mr_values, ref_val, linestyle="none", marker="o", markersize=5.2,
            markerfacecolor="white", markeredgecolor=ref_edge_colour, markeredgewidth=1.0,
            label="classic chiral quarks", zorder=5)

    ax.plot([mr_cross], [0.0], marker="o", markersize=4.5, color=ref_edge_colour, zorder=6)
    ax.annotate(
        f"MR = {mr_cross:.2f}",
        xy=(mr_cross, 0.0),
        xytext=(mr_cross - 0.12, -0.34),
        color=ref_edge_colour,
        ha="center",
        va="top",
    )

    ax.set_xlim(float(mr_values[0]) - 0.06, float(mr_values[-1]) + 0.08)
    ax.set_ylim(-1.14, 1.14)
    ax.set_xticks([0.5, 1.0, 1.5, round(mr_cross, 2), 2.5, 3.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel("M R")
    ax.set_ylabel("E / M")
    ax.legend(
        frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.865),
        ncol=1, fontsize=7.8, handlelength=1.4, labelspacing=0.14, borderaxespad=0.2,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return figure


def electron_to_baryon_frames(
    cubical: Cubical,
    mass_directions: core.MassVector,
    history: Iterable[core.Fermion],
    box_half: float,
    panel_px: int,
) -> Iterator[np.ndarray]:
    """Yields side-by-side `[panel_px, 2 * panel_px + panel_gap, 3]` `uint8` RGB frames from a
    stationary eye inside the periodic box, of an electrostatically bound orbiting relativistic
    electron (left) and a chiral quark bound by the winding of the mass direction (right)."""
    shape = cubical.shape
    mass_readings = np.asarray(
        (mass_directions.batch()[..., None] & sphere_directions).to_array(), dtype=np.float64,
    ).reshape((2,) + shape + (4,))                                            # [2, n, n, n, 4]
    divider = np.full((panel_px, panel_gap, 3), gap_rgb, dtype=np.uint8)

    densities = (
        np.asarray((core.fermion_duality(pair) & pair).select[0].batch().to_array(), dtype=np.float64).reshape((2,) + shape)
        for pair in history
    )
    first = next(densities)                                                   # [2, n, n, n]
    levels = surface_level * first.max(axis=(1, 2, 3))                        # [2]
    for density_pair in chain((first,), densities):
        panels = [
            traced_panel(mass_reading, density, level, 2 * box_half, panel_px)
            for mass_reading, density, level in zip(mass_readings, density_pair, levels)
        ]
        yield np.concatenate((panels[0], divider, panels[1]), axis=1)


@charts.style()
def relation_figure(momenta: np.ndarray, energies: core.Scalar, mass: float) -> Figure:
    """Draws the energy of a free fermion against its momentum for each mass direction
    (`[n_directions, n_momenta] Scalar+`), over `sqrt(mass**2 + momentum**2)`."""
    figure, axis = charts.subplots(340, 250, layout="constrained")
    fine = np.linspace(momenta.min(), momenta.max(), 101)
    axis.plot(fine, np.sqrt(mass ** 2 + fine ** 2), color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    for along in np.asarray(energies.to_array()):
        axis.plot(momenta, along, linestyle="none", marker="o", markersize=charts.MARKER_SIZE, color="#1f77b4", alpha=0.5)
    axis.set_ylim(0, None)
    axis.set_xlabel("momentum")
    axis.set_ylabel("energy")
    axis.spines[["top", "right"]].set_visible(False)
    return figure
