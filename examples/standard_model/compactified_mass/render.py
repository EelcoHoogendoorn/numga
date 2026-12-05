"""This module draws charts and volumetric renders inside the periodic box for a fermion whose mass is
a direction on a compact sphere.

`relation_figure` plots a free fermion's energy against its momentum for several directions of the
mass. `spectral_flow_figure` plots the energy of every carried mode of a quark against the size of
a Skyrmion in the mass's direction that winds once, over those of a lump that does not wind, and
`spectral_flow_frames` draws carried modes along the sizes. `electron_to_baryon_frames` sets an
electron bound in a well of potential (left) beside a quark bound by the winding of the mass's
direction (right). A fermion's components sit on the cells of the torus, half a step apart along
the axes their cells span. At the render boundary every component is brought to the vertices by a
shift in the torus's Fourier basis and read four times as finely in the same pass
(`examples.util.staggered`), before it is squared into the probability density. Each panel traces
the surface on which that density crosses a level, traced by `volumes.torus_surface` from a
stationary eye. The quark's surface is coloured by the mass direction there, which
`numga.render.volumes.upsample` reads as finely. The electron's, whose mass direction is the same
everywhere, is coloured by its own components: red, green and blue the sizes of three real
combinations of all of a site's components, read at the phase of each frame, chosen once for the
film for the most colours in every frame at a steady brightness (`staggered.component_rotation`),
turned from its components through `xt`, `yt` and `zt`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import chain

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.compactified_mass import core
from examples.util import charts, staggered
from numga import stack
from numga.chains import MultiChain
from numga.render import volumes
from numga.topology import Cubical

# Shared colour palette for the spectral flow chart: the winding's levels, a level and its partner in one ink, by the
# rank of the size of their energy, and the lump's levels beneath them.
level_inks = ("#be123c", "#0284c7", "#15803d", "#a16207", "#7c3aed", "#0f766e", "#c2410c", "#4338ca")
b0_colour = "#cbd5e1"
continuum_colour = "#e2e8f0"
guide_colour = "#94a3b8"

spectrum_size = (540, 340)

panel_gap = 4
gap_rgb = np.array([14, 18, 32], dtype=np.uint8)
# How many times as finely as the vertices the fermion and the mass direction are read before ray tracing.
refinement = 4
# The unit elements of what a cell holds of the fermion, one for each of its components.
cell_units = core.mv(core.CellFermion, np.eye(*2 * core.CellFermion.structural_shape))   # [...] CellFermion+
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
    readings: np.ndarray,
    inks: np.ndarray,
    density: np.ndarray,
    level: float,
    sites: tuple[int, int, int],
    box_length: float,
    panel_px: int,
) -> np.ndarray:
    """Renders one panel (`uint8` RGB `[panel_px, panel_px, 3]`) of the surface on which a
    probability `density` (`[n_fine, n_fine, n_fine]`, `refinement` times as fine as the vertices)
    crosses `level`, coloured by `readings` there (`[n_fine, n_fine, n_fine, n_readings]`) in
    `inks` (`[n_readings, 3]`), traced from a stationary eye inside the periodic box of `sites`
    vertices along each axis."""
    periods = np.full(3, box_length)
    origin = volumes.mv.vector(periods * (np.array(sites) // 2) / sites).dual()   # [] Point-
    view = volumes.looking(
        origin, eye_distance * box_length, azimuth, elevation, half_angle, reach * box_length,
        (panel_px, panel_px),
    )
    look = volumes.Look(inks, exposure=1.0, opacity=surface_opacity / box_length)
    return volumes.torus_surface(readings, density, level, periods, look, view, volumes.Web(), periods / lines_per_box)


def real_components(fermions: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The real components of each of `fermions` (`[n] MultiChain`) at places `factor` times as
    fine as the vertices of `cubical` (`[n, n_components, n_fine, n_fine, n_fine]`): grade by
    grade, the kinds of cell in the order `staggered.cell_kinds` gives them, and of each kind the
    components of what a cell holds, every component read by pairing with the dual of its unit
    element and brought from the middle of its cell to those places."""
    parts = []
    for grade, cells in fermions.items():
        components = np.asarray(
            (core.cell_duality(cell_units)[:, None, None] & cells.batch()[None]).select[0].to_array(), dtype=np.float64,
        )                                                                     # [n_units, n, N[grade]]
        at_sites = np.moveaxis(staggered.brought_to_sites(components, cubical, grade, factor), 0, 2)   # [n, n_kinds, n_units, n_fine, n_fine, n_fine]
        parts.append(at_sites.reshape(at_sites.shape[:1] + (-1,) + at_sites.shape[3:]))
    return np.concatenate(parts, axis=1)


def first_rotation(cubical: Cubical) -> np.ndarray:
    """The rotation of a site's real components (`[n_components, n_components]`, a permutation of
    `real_components`) whose first three rows read the scalar parts of the three kinds of edge, the
    fermion's components through `xt`, `yt` and `zt`, the other rows following in order: the colours
    the choice of colours turns from."""
    # A cell's scalar part is read by the unit whose dual pairs with the scalar.
    scalar = int(np.argmax(np.abs(np.asarray((core.cell_duality(cell_units) & core.mv.scalar()).select[0].to_array()))))
    n_units = cell_units.shape[0]
    n_kinds = [len(staggered.cell_kinds(cubical, grade)) for grade in range(cubical.n_dim + 1)]
    edges = n_units * (n_kinds[0] + np.arange(n_kinds[1])) + scalar           # [3]
    order = np.concatenate((edges, np.setdiff1d(np.arange(n_units * sum(n_kinds)), edges)))
    return np.eye(len(order))[order]


def fermion_densities(fermions: MultiChain, cubical: Cubical) -> np.ndarray:
    """The probability density of each of `fermions` (`[n] MultiChain`) at places `refinement` times
    as fine as the vertices of `cubical` (`[n, n_fine, n_fine, n_fine]`): the sum of the squares of
    its real components there (`real_components`)."""
    return (real_components(fermions, cubical, refinement) ** 2).sum(axis=1)


# --- figures & animations -------------------------------------------------------------
@charts.style()
def spectral_flow_figure(
    sizes: np.ndarray,
    energies: core.Scalar,
    ranks: np.ndarray,
    bounces: np.ndarray,
    lump_sizes: np.ndarray,
    lump_energies: core.Scalar,
    mr_crossing: float,
) -> Figure:
    """Draws the energy over the mass of every carried mode of a quark in a winding against `M R` (`[n_taken]`, `[n_taken, k] Scalar+`), a line for each mode, inked by the rank of its level's size of energy at the start (`ranks`, `[k]`), with a ring where two modes bounce off each other (`[n_marks, 2]`, `M R` and the energy over the mass), over the lines of a lump that does not wind (`[n_lump]`, `[n_lump, k_lump] Scalar+`), and a tick at the `M R` where the winding's level passes zero."""
    figure, ax = charts.subplots(*spectrum_size, layout="constrained")
    ax.axhspan(1.0, 1.2, color=continuum_colour, alpha=0.75, zorder=0)
    ax.axhspan(-1.2, -1.0, color=continuum_colour, alpha=0.75, zorder=0)
    ax.axhline(0.0, color=guide_colour, linestyle="--", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax.axvline(mr_crossing, color=guide_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
    lump_values = np.asarray(lump_energies.to_array()).reshape(len(lump_sizes), -1)   # [n_lump, k_lump]
    ax.plot(lump_sizes, lump_values, color=b0_colour, linewidth=0.5 * charts.LINE_WIDTH, zorder=2)
    values = np.asarray(energies.to_array()).reshape(len(sizes), -1)          # [n_taken, k]
    for mode, rank in enumerate(ranks):
        ax.plot(sizes, values[:, mode], color=level_inks[rank % len(level_inks)], linewidth=0.5 * charts.LINE_WIDTH, zorder=3)
    ax.plot(bounces[:, 0], bounces[:, 1], "o", markersize=2 * charts.MARKER_SIZE, markerfacecolor="none", markeredgecolor=guide_colour, markeredgewidth=charts.FRAME_WIDTH, zorder=4)
    ax.set_xlim(float(sizes[0]), float(sizes[-1]))
    ax.set_ylim(-1.2, 1.2)
    ax.set_xticks(sorted({1.0, 2.5, round(mr_crossing, 2)}))
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.set_xlabel("M R")
    ax.set_ylabel("E / M")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return figure


def spectral_flow_frames(
    cubical: Cubical,
    mass_directions: core.MassVector,
    modes: MultiChain,
    box_half: float,
    panel_px: int,
) -> Iterator[np.ndarray]:
    """Yields one `[panel_px, n_shown * (panel_px + panel_gap) - panel_gap, 3]` `uint8` RGB frame for each size a flow took, of each of its shown carried modes (`[n_frames, n_shown] MultiChain`) side by side, each the surface on which its density crosses `surface_level` of its peak at that size, coloured by the mass direction there (`[n_frames] MassVector+[V]`), from the film's stationary eye."""
    shape = cubical.shape
    mass_readings = np.asarray(
        (mass_directions.batch()[..., None] & sphere_directions).to_array(), dtype=np.float64,
    ).reshape((-1,) + shape + (4,))                                           # [n_frames, n, n, n, 4]
    divider = np.full((panel_px, panel_gap, 3), gap_rgb, dtype=np.uint8)
    for frame, mass_reading in enumerate(mass_readings):
        densities = fermion_densities(modes.map(lambda chain: chain[frame]), cubical)   # [n_shown, n_fine, n_fine, n_fine]
        mass_fine = volumes.upsample(mass_reading, refinement)
        panels = [
            traced_panel(mass_fine, mass_inks, density, surface_level * density.max(), shape, 2 * box_half, panel_px)
            for density in densities
        ]
        yield np.concatenate(list(chain.from_iterable((panel, divider) for panel in panels))[:-1], axis=1)


def electron_to_baryon_frames(
    cubical: Cubical,
    mass_directions: core.MassVector,
    history: Iterable[MultiChain],
    box_half: float,
    panel_px: int,
) -> Iterator[np.ndarray]:
    """Yields side-by-side `[panel_px, 2 * panel_px + panel_gap, 3]` `uint8` RGB frames from a
    stationary eye inside the periodic box, of an electrostatically bound orbiting relativistic
    electron (left) and a chiral quark bound by the winding of the mass direction (right), each
    frame of `history` holding both on the cells of `cubical` (`[2] MultiChain`) and
    `mass_directions` their mass directions at its vertices (`[2] MassVector+[V]`). The quark's
    surface is coloured by its mass direction, the electron's by the sizes of three real
    combinations of its components, one choice for the whole film (`staggered.component_rotation`)."""
    shape = cubical.shape
    mass_readings = np.asarray(
        (mass_directions.batch()[..., None] & sphere_directions).to_array(), dtype=np.float64,
    ).reshape((2,) + shape + (4,))                                            # [2, n, n, n, 4]
    quark_colours = volumes.upsample(mass_readings[1], refinement)            # [n_fine, n_fine, n_fine, 4]
    divider = np.full((panel_px, panel_gap, 3), gap_rgb, dtype=np.uint8)

    recorded = list(history)
    # The choice weighs moments over the sites of every frame, which the vertices give without the finer reading.
    electron_components = np.stack([real_components(pair, cubical, 1)[0] for pair in recorded])   # [n_frames, n_components, n, n, n]
    n_frames, n_components = electron_components.shape[:2]
    by_frame = np.moveaxis(electron_components, 1, 0).reshape(n_components, 1, n_frames, -1)   # [n_components, 1, n_frames, V]
    shown_rows = staggered.component_rotation(by_frame, first_rotation(cubical), np.ones((n_components, n_components)))[:3]   # [3, n_components]
    levels = surface_level * fermion_densities(recorded[0], cubical).max(axis=(1, 2, 3))   # [2]
    for pair in recorded:
        components = real_components(pair, cubical, refinement)               # [2, n_components, n_fine, n_fine, n_fine]
        densities = (components ** 2).sum(axis=1)                             # [2, n_fine, n_fine, n_fine]
        electron_colours = np.moveaxis(np.tensordot(shown_rows, components[0], axes=1), 0, -1)   # [n_fine, n_fine, n_fine, 3]
        panels = [
            traced_panel(electron_colours, volumes.blade_inks, densities[0], levels[0], shape, 2 * box_half, panel_px),
            traced_panel(quark_colours, mass_inks, densities[1], levels[1], shape, 2 * box_half, panel_px),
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
