"""Charts and diagrams render the fifteen rotation planes, the colour charges of quarks, antiquarks, and
gluons on the two neutral planes, and the single-gluon binding pulls between two carriers of colour.

`planes_figure` plots how much a turn in each of the fifteen rotation planes changes the three-quark volume,
`charges_figure` draws the colour charges on the two neutral planes with `numga.render.simplices`, and
`binding_figure` compares the total colour charge of a quark and a gluon with the binding pull between two
carriers of colour.
"""

from __future__ import annotations

from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
import numpy as np

from examples.standard_model.colour_charge import core
from examples.util import charts
from examples.util.panels import offset_panel, overlay
from numga import NumpyContext, stack
from numga.algebras import VGA2D
from numga.render import simplices
from numga.topology import Simplicial

# Shared palette coordinating the spectrum chart, charge diagram and binding chart.
gluon_colour = "#1d4ed8"
complement_colour = "#c2410c"
phase_trace_colour = "#6d28d9"
attractive_colour = "#0f766e"
quark_colours = np.array([to_rgb("#dc2626"), to_rgb("#059669"), to_rgb("#2563eb")])   # [3, 3]
gluon_arrow_colour = np.array(to_rgb("#475569"))                              # [3]
quark_edge_colour = np.array(to_rgb("#1e293b"))                               # [3]
antiquark_edge_colour = np.array(to_rgb("#64748b"))                           # [3]
guide_colour = np.array(to_rgb("#94a3b8"))                                    # [3]
origin_ring_colour = np.array(to_rgb("#334155"))                              # [3]

spectrum_size = (340, 220)
weight_size = (320, 300)
factors_size = (420, 220)
chevron_length = 7.5
quark_dot_radius = 5.4
antiquark_ring_radius = 5.2
antiquark_inner_radius = 2.7

# The page the charges are drawn on, one axis for each neutral plane.
page = NumpyContext(VGA2D).multivector
PagePoint = VGA2D.gatype.antivector()                                         # Antivector-


# --- plumbing -------------------------------------------------------------------------
def page_coordinates(points: PagePoint) -> np.ndarray:
    """Page antivectors pair with the basis planes `x` and `y` to give 2D coordinates (`[..., 2]`)."""
    return (stack((page.x, page.y)) & points[..., None]).to_array()


@charts.style()
def planes_figure(eigenvalues: core.Scalar) -> Figure:
    """The figure plots how much a turn in each of the fifteen rotation planes (`[...] Scalar+`) changes the
    three-quark volume, ordered from the eight invariant gluon planes through the six complement planes to the
    phase plane."""
    values = np.sort(eigenvalues.to_array())
    indices = np.arange(1, len(values) + 1)
    figure, ax = charts.subplots(*spectrum_size, layout="constrained")
    ax.axhline(0, color="#94a3b8", linewidth=charts.FRAME_WIDTH, zorder=1)
    for level in (4, 12):
        ax.axhline(level, color="#e2e8f0", linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=0)

    blocks = [
        (indices[:8], values[:8], gluon_colour, "8 gluons", 4.5, 1.15),
        (indices[8:14], values[8:14], complement_colour, "6", 11.5, 5.15),
        (indices[14:], values[14:], phase_trace_colour, "1", 14.1, 12.0),
    ]
    for xs, ys, colour, label, tx, ty in blocks:
        ax.vlines(xs, 0, ys, color=colour, linewidth=charts.LINE_WIDTH, zorder=2)
        ax.plot(xs, ys, linestyle="none", marker="o", color=colour, markeredgecolor="white",
                markeredgewidth=0.6, zorder=3)
        ax.text(tx, ty, label, color=colour, ha="center" if tx < 14 else "right", va="center")

    ax.set_xlim(0.3, 15.7)
    ax.set_ylim(-1.1, 13.4)
    ax.set_xticks([1, 8, 14, 15])
    ax.set_yticks([0, 4, 12])
    ax.set_xlabel("rotation plane")
    ax.set_ylabel("change of three quarks")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return figure


@charts.style()
def charges_figure(quark_charges: core.Scalar, antiquark_charges: core.Scalar, gluon_charges: core.Scalar) -> Figure:
    """The figure draws the colour charges on the two neutral planes (`[3, 2] Scalar+` each), placing the three
    quarks as filled dots, the three antiquarks as rings, the six colour-changing gluons as arrows from the
    origin, and the two neutral gluons as a double ring at the origin."""
    q_coords = quark_charges.to_array()                                       # [3, 2]
    aq_coords = antiquark_charges.to_array()                                  # [3, 2]
    g_coords = np.concatenate((gluon_charges.to_array(), -gluon_charges.to_array()))   # [6, 2]

    origin = 0 * page.x.dual()                                                # [] Antivector-
    quarks = page.vector(q_coords).dual()                                     # [3] Antivector-
    antiquarks = page.vector(aq_coords).dual()                                # [3] Antivector-
    gluons = page.vector(g_coords).dual()                                     # [6] Antivector-

    # The hexagon's sides join the gluon charges that lie one unit apart.
    distances = (gluons[:, None] - gluons[None, :]).antinorm()                # [6, 6] Scalar+
    pair_mask = (distances < 1.1) & (np.arange(6)[:, None] < np.arange(6)[None, :])
    hex_edges = np.argwhere(pair_mask)
    spokes = stack((0 * gluons, gluons), axis=1).reshape(-1)                  # [...] Antivector-
    cross = stack([
        -1.12 * page.x.dual(), 1.12 * page.x.dual(),
        -1.02 * page.y.dual(), 1.02 * page.y.dual(),
    ])                                                                        # [4] Antivector-

    figure, ax = charts.subplots(*weight_size, layout="constrained")
    ax.set(xlim=(-1.24, 1.24), ylim=(-1.16, 1.16), aspect="equal")
    ax.set_axis_off()
    camera = offset_panel(ax, page.x, page.y)
    white = np.ones(3)
    origin_batch = origin[None]                                               # [1] Antivector-

    overlay(ax, [
        simplices.strokes(cross, Simplicial.chains([2, 2]), guide_colour, 1.0, camera, opacity=0.35),
        simplices.strokes(gluons, Simplicial(6, hex_edges), guide_colour, 1.2, camera, dashes=(4.0, 3.5), opacity=0.65),
        simplices.strokes(spokes, Simplicial.chains([2] * 6), gluon_arrow_colour, charts.LINE_PX, camera,
                          chevrons=np.ones(6), chevron=chevron_length),
        simplices.strokes(antiquarks, Simplicial.loops([3]), antiquark_edge_colour, 1.4, camera, dashes=(4.5, 3.0)),
        simplices.strokes(quarks, Simplicial.loops([3]), quark_edge_colour, 1.8, camera),
        # A double ring at the middle for the two neutral gluons.
        simplices.markers(origin_batch, origin_ring_colour, 7.6, camera),
        simplices.markers(origin_batch, white, 6.2, camera),
        simplices.markers(origin_batch, origin_ring_colour, 4.4, camera),
        simplices.markers(origin_batch, white, 3.0, camera),
        # Filled dots for the three quarks and rings for the three antiquarks.
        simplices.markers(quarks, white, quark_dot_radius + 1.4, camera),
        simplices.markers(quarks, quark_colours, quark_dot_radius, camera),
        simplices.markers(antiquarks, white, antiquark_ring_radius + 1.2, camera),
        simplices.markers(antiquarks, quark_colours, antiquark_ring_radius, camera),
        simplices.markers(antiquarks, white, antiquark_inner_radius, camera),
    ])

    quark_labels = ("r", "g", "b")
    antiquark_labels = (r"$\bar{r}$", r"$\bar{g}$", r"$\bar{b}$")
    for place, text, colour in zip(quarks, quark_labels, quark_colours):
        pos = page_coordinates(place + 0.17 * place / place.antinorm())
        ax.text(pos[0], pos[1], text, color=colour, ha="center", va="center", fontweight="bold", zorder=4)
    for place, text, colour in zip(antiquarks, antiquark_labels, quark_colours):
        pos = page_coordinates(place + 0.19 * place / place.antinorm())
        ax.text(pos[0], pos[1], text, color=colour, ha="center", va="center", zorder=4)
    return figure


@charts.style()
def binding_figure(quark_strength: core.Scalar, gluon_strength: core.Scalar, factors: core.Scalar) -> Figure:
    """The figure plots the single-gluon binding pull (`[4] Scalar+`), negative where two carriers attract,
    alongside the total colour charge of a quark and a gluon (`[] Scalar+` each)."""
    quark_charge = float(quark_strength.to_array())
    gluon_charge = float(gluon_strength.to_array())
    neutral_pair, different, coloured_pair, alike = map(float, factors.to_array())

    rows = [
        ("quark, antiquark: no colour", neutral_pair, "-4/3", attractive_colour),
        ("two quarks, different", different, "-2/3", attractive_colour),
        ("quark, antiquark: coloured", coloured_pair, "+1/6", complement_colour),
        ("two quarks, alike", alike, "+1/3", complement_colour),
        ("a quark's charge", quark_charge, "4/3", gluon_colour),
        ("a gluon's charge", gluon_charge, "3", phase_trace_colour),
    ]
    ys = np.arange(len(rows))
    figure, ax = charts.subplots(*factors_size, layout="constrained")
    ax.axvline(0, color="#94a3b8", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax.axhline(3.5, color="#e2e8f0", linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=0)

    for idx, (_, val, text, colour) in enumerate(rows):
        ax.hlines(idx, 0, val, color=colour, linewidth=charts.LINE_WIDTH, zorder=2)
        ax.plot(val, idx, linestyle="none", marker="o", color=colour, markeredgecolor="white",
                markeredgewidth=0.6, zorder=3)
        offset = 0.14 if val >= 0 else -0.14
        ax.text(val + offset, idx, text, color=colour, ha="left" if val >= 0 else "right", va="center")

    ax.set_yticks(ys)
    ax.set_yticklabels([row[0] for row in rows])
    ax.set_xlim(-2.15, 3.65)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([-4 / 3, -2 / 3, 0, 4 / 3, 3])
    ax.set_xticklabels(["-4/3", "-2/3", "0", "4/3", "3"])
    ax.set_xlabel("pull, and charge")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return figure
