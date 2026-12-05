"""Figures for a lepton as a fourth colour plot the invariant-volume spectrum, the generation
anomaly balance, and the three-dimensional charge geometry of the fermions and gauge planes.

`planes_figure` plots how much a turn in each rotation plane changes the four-fermion volume, and
how much a turn in each of the fifteen invariant planes changes the three-quark volume.
`balance_figure` plots the sums over one generation in which the quark and lepton shares cancel.
`charges_figure` renders the charges of the fermions and of the planes between them as points of
space with `numga.render.solids`.
"""

from __future__ import annotations

from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
import numpy as np

from examples.standard_model.fourth_colour import core
from examples.util import charts
from examples.util.panels import image_figure
from numga import Algebra, NumpyContext, concatenate
from numga.render import meshes, simplices, solids
from numga.topology import Simplicial

su4_colour = "#1d4ed8"
complement_colour = "#c2410c"
phase_trace_colour = "#6d28d9"
gluon_bar_colour = "#1d4ed8"
leptoquark_bar_colour = "#0891b2"
bl_bar_colour = "#d97706"
anomaly_fail_colour = "#dc2626"

spectrum_size = (640, 240)
balance_size = (520, 250)

# Palette and locked camera angles for the two views of the charge geometry.
polytope_bg = np.array([0.025, 0.032, 0.058])                                 # [3]
# Colours of the red, green, and blue quarks and of the lepton.
fermion_colours = np.array([
    to_rgb("#ef233c"),
    to_rgb("#10b981"),
    to_rgb("#2563eb"),
    to_rgb("#ffec99"),
])                                                                            # [4, 3]
# Muted colours for their antiparticles.
conjugate_colours = np.array([
    to_rgb("#a84452"),
    to_rgb("#3d8f74"),
    to_rgb("#4d6ea8"),
    to_rgb("#9a8b66"),
])                                                                            # [4, 3]
gluon_root_colour = np.array(to_rgb("#c084fc"))                               # [3]
gluon_ring_colour = np.array(to_rgb("#eab308"))                               # [3]
leptoquark_plus_colour = np.array(to_rgb("#22d3ee"))                          # [3]
leptoquark_minus_colour = np.array(to_rgb("#f472b6"))                         # [3]
cage_tube_colour = np.array(to_rgb("#7dd3fc"))                                # [3]
tet_tube_colour = np.array(to_rgb("#f8fafc"))                                 # [3]
dual_tube_colour = np.array(to_rgb("#94a3b8"))                                # [3]
origin_core_colour = np.array(to_rgb("#cbd5e1"))                              # [3]
polytope_half_extent = 1.18
polytope_oblique_elevation = np.radians(20.0)
polytope_polar_elevation = np.radians(82.0)
polytope_azimuth = np.radians(22.0)

# Three-dimensional charge space, one axis for each neutral plane.
view_ga = Algebra("x+y+z+")
vmv = NumpyContext(view_ga).multivector
Point = view_ga.gatype.antivector()                                           # Antivector-

panel_gap = 4
gap_rgb = np.array([14, 18, 32], dtype=np.uint8)


@charts.style()
def planes_figure(so8_eigenvalues: core.Scalar, su4_eigenvalues: core.Scalar) -> Figure:
    """The figure plots the sorted changes of the four-fermion volume across all twenty-eight planes on
    the left and of the three-quark volume across the fifteen invariant planes on the right."""
    so8_sorted = np.sort(so8_eigenvalues.to_array())
    su4_sorted = np.sort(su4_eigenvalues.to_array())
    figure, (ax_left, ax_right) = charts.subplots(*spectrum_size, ncols=2, layout="constrained")

    left_x = np.arange(1, len(so8_sorted) + 1)
    ax_left.axhline(0, color="#94a3b8", linewidth=charts.FRAME_WIDTH, zorder=1)
    for level in (8, 32):
        ax_left.axhline(level, color="#e2e8f0", linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=0)
    left_blocks = [
        (left_x[:15], so8_sorted[:15], su4_colour, "15 change nothing", 8.0, 3.1, "center"),
        (left_x[15:27], so8_sorted[15:27], complement_colour, "12", 21.5, 11.2, "center"),
        (left_x[27:], so8_sorted[27:], phase_trace_colour, "1", 26.2, 32.0, "right"),
    ]
    for xs, ys, colour, label, tx, ty, align in left_blocks:
        ax_left.vlines(xs, 0, ys, color=colour, linewidth=charts.LINE_WIDTH, zorder=2)
        ax_left.plot(xs, ys, linestyle="none", marker="o", color=colour, markeredgecolor="white",
                     markeredgewidth=0.6, zorder=3)
        ax_left.text(tx, ty, label, color=colour, ha=align, va="center")
    ax_left.set_xlim(0.2, 29.0)
    ax_left.set_ylim(-2.8, 35.6)
    ax_left.set_xticks([1, 15, 28])
    ax_left.set_yticks([0, 8, 32])
    ax_left.set_xlabel("rotation plane")
    ax_left.set_ylabel("change of four fermions")
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    right_x = np.arange(1, len(su4_sorted) + 1)
    ax_right.axhline(0, color="#94a3b8", linewidth=charts.FRAME_WIDTH, zorder=1)
    for level in (2, 3):
        ax_right.axhline(level, color="#e2e8f0", linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=0)
    right_blocks = [
        (right_x[:8], su4_sorted[:8], gluon_bar_colour, "8 gluons", 4.5, 0.34, "center"),
        (right_x[8:14], su4_sorted[8:14], leptoquark_bar_colour, "6 quark to lepton", 11.0, 2.34, "center"),
        (right_x[14:], su4_sorted[14:], bl_bar_colour, "1", 14.1, 3.0, "right"),
    ]
    for xs, ys, colour, label, tx, ty, align in right_blocks:
        ax_right.vlines(xs, 0, ys, color=colour, linewidth=charts.LINE_WIDTH, zorder=2)
        ax_right.plot(xs, ys, linestyle="none", marker="o", color=colour, markeredgecolor="white",
                      markeredgewidth=0.6, zorder=3)
        ax_right.text(tx, ty, label, color=colour, ha=align, va="center")
    ax_right.set_xlim(0.3, 15.8)
    ax_right.set_ylim(-0.32, 3.45)
    ax_right.set_xticks([1, 8, 14, 15])
    ax_right.set_yticks([0, 2, 3])
    ax_right.set_xlabel("plane among the fifteen")
    ax_right.set_ylabel("change of three quarks")
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    return figure


@charts.style()
def balance_figure(quark_parts: core.Scalar, lepton_parts: core.Scalar, missing_right_neutrino: core.Scalar) -> Figure:
    """The figure plots four generation sums split into quark and lepton shares (`[4] Scalar+` each) with
    their cancelling totals, followed by the cubic baryon-less-lepton sum with and without the
    right-handed neutrino (`[] Scalar+`)."""
    quarks = quark_parts.to_array()                                           # [4]
    leptons = lepton_parts.to_array()                                         # [4]
    missing_neutrino = float(missing_right_neutrino.to_array())

    figure, ax_left = charts.subplots(*balance_size, layout="constrained")

    y_pos = np.arange(6)[::-1].astype(float)
    labels = [
        "baryon less lepton number",
        "electric charge",
        "hypercharge, left-handed",
        "hypercharge cubed, left less right",
        "number cubed, all fermions",
        "number cubed, no right-handed neutrino",
    ]
    bar_h = 0.44
    ax_left.axvline(0, color="#64748b", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax_left.axhline(1.5, color="#e2e8f0", linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=0)

    ax_left.barh(y_pos[:4], quarks, height=bar_h, color=su4_colour, alpha=0.88, zorder=2)
    ax_left.barh(y_pos[:4], leptons, height=bar_h, color=bl_bar_colour, alpha=0.90, zorder=2)
    ax_left.plot(quarks + leptons, y_pos[:4], linestyle="none", marker="o", color="#0f172a",
                 markeredgecolor="white", markeredgewidth=0.7, zorder=4)
    # With every fermion of the generation included, the cubes cancel.
    ax_left.plot([0.0], [y_pos[4]], linestyle="none", marker="o", color="#0f172a",
                 markeredgecolor="white", markeredgewidth=0.7, zorder=4)
    ax_left.text(0.08, y_pos[4], "0", color="#0f172a", ha="left", va="center")
    # Without the right-handed neutrino the cubes leave minus one.
    ax_left.barh([y_pos[5]], [missing_neutrino], height=bar_h, color=anomaly_fail_colour, alpha=0.88, zorder=2)
    ax_left.plot([missing_neutrino], [y_pos[5]], linestyle="none", marker="o", color=anomaly_fail_colour,
                 markeredgecolor="white", markeredgewidth=0.7, zorder=4)

    ax_left.text(0.55, 5.45, "quarks", color=su4_colour, ha="center", va="bottom")
    ax_left.text(-0.55, 5.45, "leptons", color=bl_bar_colour, ha="center", va="bottom")
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(labels)
    ax_left.set_xlim(-1.18, 1.18)
    ax_left.set_ylim(-0.65, 5.88)
    ax_left.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax_left.set_xticklabels(["-1", "-1/2", "0", "1/2", "1"])
    ax_left.set_xlabel("sum over one generation")
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    return figure


def charges_in_space(coords: np.ndarray) -> Point:
    """Neutral-plane charge readings (`[..., 3]`) map to intrinsic points of charge space with the
    third reading pointing downward so the three quarks form a triangle below the lepton."""
    return (coords[..., 0] * vmv.x + coords[..., 1] * vmv.y - coords[..., 2] * vmv.z).dual()


def charges_figure(
    fermion_weights: core.Scalar,
    conjugate_weights: core.Scalar,
    roots: core.Scalar,
    root_b_minus_l: core.Scalar,
    panel_px: int,
) -> Figure:
    """The figure renders two locked views of the fermion tetrahedron (`[4, 3] Scalar+`), the antiparticle
    tetrahedron, and the twelve fermion-changing gauge planes (`[..., 3] Scalar+`, with baryon less lepton
    number `[...] Scalar+`) in three-dimensional charge space."""
    fermion_vga = charges_in_space(fermion_weights.to_array())                # [4] Point-
    conjugate_vga = charges_in_space(conjugate_weights.to_array())            # [4] Point-
    root_vga = charges_in_space(roots.to_array())                             # [...] Point-
    n_roots = len(root_vga)
    root_b_minus_l_values = root_b_minus_l.to_array()                         # [n_roots]

    fermion_pts = solids.origin + solids.context.include_from_algebra(fermion_vga)      # [4] Point-
    conjugate_pts = solids.origin + solids.context.include_from_algebra(conjugate_vga)  # [4] Point-
    root_pts = solids.origin + solids.context.include_from_algebra(root_vga)            # [n_roots] Point-

    # Edges join roots at unit distance, split into the equatorial gluon hexagon and the rest.
    root_distances = (root_vga[:, None] - root_vga[None, :]).antinorm().to_array()  # [n_roots, n_roots]
    all_edges = np.argwhere(
        (np.abs(root_distances - 1.0) < 1e-4) & (np.arange(n_roots)[:, None] < np.arange(n_roots)[None, :]),
    )
    is_gluon_root = np.abs(root_b_minus_l_values) < 0.2                       # [n_roots]
    equatorial_mask = is_gluon_root[all_edges[:, 0]] & is_gluon_root[all_edges[:, 1]]
    equatorial_edges = all_edges[equatorial_mask]
    cage_edges = all_edges[~equatorial_mask]

    # The six gluons carry zero baryon less lepton number, and the six quark-lepton planes carry +-4/3.
    gluon_pts = root_pts[is_gluon_root]                                       # [6] Point-
    leptoquark_plus_pts = root_pts[root_b_minus_l_values > 0.5]               # [3] Point-
    leptoquark_minus_pts = root_pts[root_b_minus_l_values < -0.5]             # [3] Point-

    # Edges and faces of the fermion and antiparticle tetrahedra.
    tetrahedron_edges = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64)
    tetrahedron_faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.uint32)
    tetrahedron_normals = meshes.flat(fermion_pts, tetrahedron_faces)
    tetrahedron_corner_colours = fermion_colours[tetrahedron_faces]           # [4, 3, 3]
    tetrahedron_flat_colours = np.zeros((4, 3))

    # Translucent sheet spanning the equatorial gluon hexagon.
    origin_and_roots = concatenate((solids.origin[None], root_pts), axis=0)   # [n_roots + 1] Point-
    equatorial_triangles = np.column_stack([
        np.zeros(len(equatorial_edges), dtype=np.uint32),
        equatorial_edges.astype(np.uint32) + 1,
    ])
    equatorial_normals = meshes.flat(origin_and_roots, equatorial_triangles)
    equatorial_face_colours = np.broadcast_to(gluon_ring_colour, (len(equatorial_triangles), 3))

    equatorial_topology = Simplicial(n_roots, equatorial_edges)
    cage_topology = Simplicial(n_roots, cage_edges)
    tetrahedron_topology = Simplicial(4, tetrahedron_edges)

    half = np.full(2, polytope_half_extent)
    px_scale = panel_px / 360.0
    quark_balls = solids.ball(fermion_pts[:3], 0.088)[:, None]                # [3, 1] Plane+ <- Point-
    lepton_ball = solids.ball(fermion_pts[3:4], 0.102)[:, None]               # [1, 1] Plane+ <- Point-
    conjugate_balls = solids.ball(conjugate_pts, 0.056)[:, None]              # [4, 1] Plane+ <- Point-
    gluon_balls = solids.ball(gluon_pts, 0.062)[:, None]                      # [6, 1] Plane+ <- Point-
    leptoquark_plus_balls = solids.ball(leptoquark_plus_pts, 0.062)[:, None]  # [3, 1] Plane+ <- Point-
    leptoquark_minus_balls = solids.ball(leptoquark_minus_pts, 0.062)[:, None]  # [3, 1] Plane+ <- Point-
    core_ball = solids.ball(solids.origin[None], 0.040)[:, None]              # [1, 1] Plane+ <- Point-

    solid_parts = [
        (quark_balls, fermion_colours[:3]),
        (lepton_ball, fermion_colours[3:4]),
        (conjugate_balls, conjugate_colours),
        (gluon_balls, gluon_root_colour),
        (leptoquark_plus_balls, leptoquark_plus_colour),
        (leptoquark_minus_balls, leptoquark_minus_colour),
        (core_ball, origin_core_colour),
    ]

    panels = []
    for elevation in (polytope_oblique_elevation, polytope_polar_elevation):
        view = solids.View(solids.aim(solids.origin, elevation, polytope_azimuth), half, panel_px)
        equatorial_tubes = simplices.tubes(
            root_pts, equatorial_topology, gluon_ring_colour, 3.0 * px_scale, view, gloss=solids.gloss,
        )
        cage_tubes = simplices.tubes(
            root_pts, cage_topology, cage_tube_colour, 1.8 * px_scale, view, gloss=solids.gloss,
        )
        tetrahedron_tubes = simplices.tubes(
            fermion_pts, tetrahedron_topology, tet_tube_colour, 3.1 * px_scale, view, gloss=solids.gloss,
        )
        dual_tubes = simplices.tubes(
            conjugate_pts, tetrahedron_topology, dual_tube_colour, 1.7 * px_scale, view,
            gloss=solids.gloss, dashes=(5.0 * px_scale, 3.5 * px_scale),
        )
        tetrahedron_sheet = meshes.samples(
            fermion_pts, tetrahedron_faces, tetrahedron_corner_colours, tetrahedron_normals, view,
            tetrahedron_flat_colours, meshes.plain, solids.gloss,
        )
        equatorial_sheet = meshes.samples(
            origin_and_roots, equatorial_triangles, equatorial_face_colours[:, None, :], equatorial_normals, view,
            equatorial_face_colours, meshes.by_face, solids.gloss,
        )
        panels.append(solids.draw(
            solid_parts,
            view,
            polytope_bg,
            inks=[],
            translucent=[],
            meshes=[
                (tetrahedron_tubes, 1.0),
                (equatorial_tubes, 0.95),
                (cage_tubes, 0.72),
                (dual_tubes, 0.62),
                (tetrahedron_sheet, 0.22),
                (equatorial_sheet, 0.08),
            ],
        ))

    divider = np.full((panel_px, panel_gap, 3), gap_rgb, dtype=np.uint8)
    return image_figure(np.concatenate((panels[0], divider, panels[1]), axis=1))
