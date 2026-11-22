"""The primal simplices and circumcentric dual, pressure, vorticity and streaks of a creeping channel flow."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb

from numga import concatenate, stack
from examples.fluids.dec_stokes import core
from examples.util import shapes
from numga.render import Camera, contours, flow, simplices
from examples.util.panels import offset_panel, overlay


primal_colour = "#286580"
dual_colour = "#d77542"
edge_colour = "#c2ccd0"
wall_colour = "#52616a"
flow_colour = "#173c4b"
pressure_colours = LinearSegmentedColormap.from_list(
    "dec_pressure", ("#8fb8c9", "#f5f2eb", "#df9b79"))
vorticity_colours = LinearSegmentedColormap.from_list(
    "dec_vorticity", ("#286580", "#f5f4ef", "#df6435"))
n_streamlines = 19
figure_width, figure_height, dpi = 5.0, 1.75, 100
mv = core.mv
# The planes x = 0 and y = 0: a point's pairings with them are its places across the picture, and a place so far along
# each is their duals so weighted.
axes = stack((mv.x, mv.y))                                                   # [2] Vector+
# Where the complex's vertex lies, as shares of the channel's extent along x and y; how far its arrows reach either
# way of their middles, in lengths of the primal edge.
target_shares = np.array([0.65, 0.5])
arrow_reach = 0.35
# Widths, radii and lengths in pixels: the walls and the triangulation's edges; the complex's primal and dual edges,
# highlighted triangle and dual cell, vertices, circumcentres, and arrows and the strokes of the chevrons at their tips.
wall_width, edge_width = 0.76, 0.35
primal_width, dual_width, cell_width, vertex_radius = 0.8, 0.83, 1.6, 1.4
marked_radius, marked_ring = 3.1, 0.76
arrow_width, arrow_chevron = 1.9, 7.6


# --- plumbing -------------------------------------------------------------------------
def rgb(colour: str) -> np.ndarray:
    """A named colour's red, green and blue."""
    return np.array(to_rgb(colour))


def unshared_corners(topology: core.Topology, vertices: core.Point) -> tuple[core.Point, core.Topology]:
    """Each face with its own three corners, for a field shaded per face: the corners, first corners of all faces,
    then second, then third, and the faces among them."""
    V, E, F = topology.n_elements
    corners = (topology.incidence[2, 0] * vertices).batch().reshape(-1)      # [3 * F] Point-
    corner_topology = core.Topology(3 * F, np.arange(3 * F).reshape(3, F).T)
    return corners, corner_topology


def channel_panels(topology: core.Topology, vertices: core.Point, n_rows: int
                   ) -> tuple[plt.Figure, list[plt.Axes], core.Scalar]:
    """Equal-aspect channel panels framing the channel."""
    readings = axes[:, None] & vertices.batch()                               # [2, V] Scalar+
    low, high = readings.min(axis=-1), readings.max(axis=-1)                  # [2] Scalar+, [2] Scalar+
    margin = 0.025 * (high[1] - low[1])                                       # [] Scalar+
    limits = stack((low - margin, high + margin), axis=-1)                    # [2, 2] Scalar+
    figure, panels = plt.subplots(n_rows, 1, figsize=(figure_width, figure_height * n_rows),
                                  dpi=dpi, squeeze=False)
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.025, top=0.975, hspace=0.07)
    for ax in panels[:, 0]:
        ax.set(aspect="equal")
        ax.set_axis_off()
    return figure, list(panels[:, 0]), limits


def walls(topology: core.Topology, vertices: core.Point, camera: Camera) -> np.ndarray:
    """The channel's walls, the boundary edges of the triangulation, as strokes."""
    return simplices.strokes(vertices.batch(), topology.border, rgb(wall_colour), wall_width, camera)


def draw_triangulation(topology: core.Topology, vertices: core.Point) -> plt.Figure:
    """The channel and its obstacle, with the triangles resolving their boundaries."""
    figure, panels, limits = channel_panels(topology, vertices, 1)
    camera = offset_panel(panels[0], mv.x, mv.y, xlim=limits[0], ylim=limits[1])
    overlay(panels[0], [simplices.strokes(vertices.batch(), topology, rgb(edge_colour), edge_width, camera),
                                  walls(topology, vertices, camera)])
    return figure


def draw_complex(topology: core.Topology, vertices: core.Point, circumcentres: core.Point,
                 dual_edges: core.Point) -> plt.Figure:
    """An interior vertex and its dual cell, with a crossing primal and dual edge."""
    readings = axes[:, None] & vertices.batch()                               # [2, V] Scalar+
    low = readings.min(axis=-1)                                               # [2] Scalar+
    high = readings.max(axis=-1)                                              # [2] Scalar+
    target = (axes.dual() * (low + target_shares * (high - low))).sum()      # [] Point-
    interior = topology.interior[0]
    interior_points = (topology.reading(interior, 0) * vertices).batch()     # [V_interior] Point-
    vertex = interior[(interior_points - target).norm().argmin()]
    centre = (topology.reading(np.array([vertex]), 0) * vertices).batch()[0]    # [] Point-
    # The faces at the vertex, and their corners: what the corner incidence and its adjugate reach from a field that
    # is one at the vertex alone.
    corners = topology.incidence[2, 0].sum(axis=0)                               # Scalar+[F <- V]
    vertex_indicator = topology.reading(np.array([vertex]), 0).adjugate() * mv.scalar([[1]]).field()  # Scalar+[V]
    star_indicator = corners * vertex_indicator                                  # Scalar+[F]
    star = np.flatnonzero(star_indicator.batch() > 0)
    neighbours = np.flatnonzero((corners.adjugate() * star_indicator).batch() > 0)
    reach = ((topology.reading(neighbours, 0) * vertices).batch() - centre).norm()  # [V_neighbours] Scalar+
    radius = 1.8 * reach.max()
    visible = (vertices.batch() - centre).norm() < 1.6 * radius
    # The edges with both ends visible: the edge-vertex incidence counts an edge's visible ends.
    visible_ends = topology.incidence[1, 0].sum(axis=0) * mv.scalar(visible[:, None] * 1.0).field()  # Scalar+[E]
    visible_edges = topology.reading(np.flatnonzero(visible_ends.batch() > 1.5), 1)  # Scalar+[E_visible <- E]

    # A dual segment joins the circumcentres of the faces either side of an interior edge; on the boundary it runs
    # from the one face's circumcentre to the edge's midpoint. Summed onto the edges through the face-edge incidence,
    # the circumcentres give a boundary edge its one face's.
    interior_edges, rim_edges = topology.reading(topology.interior[1], 1), topology.reading(topology.exterior[1], 1)
    tail_centres, head_centres = interior_edges * (topology.dual.incidence[1, 0] * circumcentres)  # Point-[E_interior], Point-[E_interior]
    adjacent_centres = (topology.incidence[2, 1].adjugate() * circumcentres).sum(axis=0)  # Point-[E]
    midpoints = topology.incidence[1, 0].mean(axis=0) * vertices                # Point-[E]
    dual_starts = interior_edges.adjugate() * tail_centres + rim_edges.adjugate() * (rim_edges * adjacent_centres)  # Point-[E]
    dual_ends = interior_edges.adjugate() * head_centres + rim_edges.adjugate() * (rim_edges * midpoints)           # Point-[E]

    figure, ax = plt.subplots(figsize=(3.1, 3.1), dpi=dpi)
    figure.subplots_adjust(0.02, 0.02, 0.98, 0.98)
    # The panel about the vertex, the radius either way.
    middle = axes & centre                                                     # [2] Scalar+
    limits = stack((middle - radius, middle + radius), axis=-1)               # [2, 2] Scalar+
    ax.set(aspect="equal")
    ax.set_axis_off()
    camera = offset_panel(ax, mv.x, mv.y, xlim=limits[0], ylim=limits[1])
    n_visible = visible_edges.shape[0]
    # The visible primal and dual edges, each a chain of two points, its tail and its head.
    pairs = core.Topology.chains([2] * n_visible)
    primal_tails, primal_heads = (visible_edges * (topology.incidence[1, 0] * vertices)).batch()  # [n_visible] Point-, [n_visible] Point-
    primal_ends = stack((primal_tails, primal_heads), axis=-1).reshape(-1)              # [n_visible * 2] Point-
    dual_segment_ends = stack(((visible_edges * dual_starts).batch(), (visible_edges * dual_ends).batch()), axis=-1).reshape(-1)  # [n_visible * 2] Point-
    star_centres = (topology.reading(star, 2) * circumcentres).batch()         # [F_star] Point-
    spokes = star_centres - centre                                             # [F_star] Point-
    # Each spoke's turn from the first, read from the log of their product, orders the dual cell's corners around the
    # vertex.
    turns = (spokes[0] * spokes).normalized().log()                            # [F_star] Bivector+
    order = (mv.xy.dual() & turns).argsort()
    dual_cell = star_centres[order]                                            # [F_star] Point-
    nearest = spokes.norm().argmin()
    face = star[nearest]
    triangle_corners = (topology.reading(np.array([face]), 2) * (topology.incidence[2, 0] * vertices)).batch()[:, 0]  # [3] Point-
    centres = circumcentres.batch()                                            # [F] Point-

    # The arrows carry the actual orientation of the two crossing geometric elements: the face's longest edge from
    # its midpoint, and its dual edge from the middle of its segment. Orientation alone, so both at one length, a
    # share of the primal edge's: a dual edge can be all but nothing where neighbouring circumcentres almost meet.
    edges = topology.d[0] * vertices                                            # Point-[E]
    sides = topology.reading(np.array([face]), 2) * topology.incidence[2, 1]   # [3] Scalar+[1 <- E]
    edge = sides[(sides * edges).batch().norm().argmax()]                      # Scalar+[1 <- E]
    primal, dual = edge * edges, edge * dual_edges                             # Point-[1], Point-[1]
    reach = arrow_reach * primal.norm()                                        # Scalar+[1]
    # The two arrows, the primal's and the dual's, each a stroke either way of its middle ending in a chevron.
    middles = concatenate(((edge * midpoints).batch(), (edge * (dual_starts + dual_ends) / 2).batch()))   # [2] Point-
    directions = concatenate((primal.batch(), dual.batch()))                                              # [2] Point-
    half_arrows = reach.batch() * directions / directions.norm()                                          # [2] Point-
    tips = middles + half_arrows                                                                          # [2] Point-
    arrow_colours = np.stack((rgb(primal_colour), rgb(dual_colour)))
    arrows = simplices.strokes(stack((middles - half_arrows, tips), axis=-1).reshape(-1), core.Topology.chains([2, 2]),
                               arrow_colours, arrow_width, camera, chevrons=np.ones(2), chevron=arrow_chevron)
    # The dual cell filled by the triangles of its dual vertices, read across and up.
    dual_cell_triangles, _ = shapes.delaunay((stack((mv.x, mv.y)) & star_centres.batch()[..., None]).to_array())
    overlay(ax, [
        simplices.strokes(primal_ends, pairs, rgb(primal_colour), primal_width, camera, opacity=0.6),
        simplices.strokes(dual_segment_ends, pairs, rgb(dual_colour), dual_width, camera, opacity=0.75),
        contours.picture(star_centres, dual_cell_triangles, np.zeros(len(star)), rgb(dual_colour), camera, opacity=0.17),
        simplices.strokes(dual_cell, core.Topology.loops([len(dual_cell)]), rgb(dual_colour), cell_width, camera, opacity=0.17),
        contours.picture(triangle_corners, core.Topology(3, np.array([[0, 1, 2]])), np.zeros(3), rgb(primal_colour), camera,
                         opacity=0.13),
        simplices.strokes(triangle_corners, core.Topology(3, np.array([[0, 1, 2]])).border, rgb(primal_colour), cell_width,
                          camera, opacity=0.13),
        simplices.markers(vertices.batch()[visible], rgb(primal_colour), vertex_radius, camera),
        simplices.markers(centres[(centres - centre).norm() < 1.5 * radius], rgb(dual_colour), vertex_radius, camera),
        simplices.markers(stack((centre, star_centres[nearest])), np.ones(3), marked_radius, camera),
        simplices.markers(stack((centre, star_centres[nearest])), np.stack((rgb(primal_colour), rgb(dual_colour))),
                          marked_radius - marked_ring, camera),
        arrows])
    return figure


def draw_fields(topology: core.Topology, vertices: core.Point, pressure: core.Scalar, vorticity: core.Bivector,
                streamfunction: core.Scalar) -> plt.Figure:
    """Pressure above and signed vorticity below, with the same flow paths on both."""
    figure, panels, limits = channel_panels(topology, vertices, 2)
    values = np.asarray(pressure.batch().to_array())                          # [F]
    rotation = np.asarray((mv.xy.dual() & vorticity).batch().to_array())      # [V]
    potential = np.asarray(streamfunction.batch().to_array())                 # [V]
    # The flow paths, the streamfunction's levels at even steps between its values on the walls.
    paths = tuple(contours.Level(level, np.append(to_rgb(flow_colour), 0.45), 1.0)
                  for level in np.linspace(potential.min(), potential.max(), n_streamlines + 2)[1:-1])
    extent = np.quantile(np.abs(rotation), 0.97)
    # The pressure, constant on each face, shades each face's own corners alike; the streamfunction at them is the one
    # at their vertices.
    face_places, corner_topology = unshared_corners(topology, vertices)
    corner_potential = np.asarray((topology.incidence[2, 0] * streamfunction).batch().to_array()).reshape(-1)  # [3 * F]
    pressure_colours_at = np.tile(pressure_colours(Normalize(values.min(), values.max())(values))[:, :3], (3, 1))
    places = vertices.batch()                                                 # [V] Point-
    cameras = [offset_panel(ax, mv.x, mv.y, xlim=limits[0], ylim=limits[1]) for ax in panels]
    overlay(panels[0], [contours.picture(face_places, corner_topology, corner_potential, pressure_colours_at, cameras[0],
                                                   levels=paths),
                                  walls(topology, vertices, cameras[0])])
    overlay(panels[1], [contours.picture(places, topology, potential,
                                                   vorticity_colours(Normalize(-extent, extent)(rotation))[:, :3],
                                                   cameras[1], levels=paths),
                                  walls(topology, vertices, cameras[1])])
    return figure


def draw_flow(topology: core.Topology, vertices: core.Point, pressure: core.Scalar, velocity: core.Point) -> plt.Figure:
    """The steady flow as streaks along its velocity, constant on each face, over the pressure."""
    figure, panels, limits = channel_panels(topology, vertices, 1)
    camera = offset_panel(panels[0], mv.x, mv.y, xlim=limits[0], ylim=limits[1])
    values = pressure.batch().to_array()                                      # [F]
    # The pressure and the velocity, constant on each face, at each face's own corners alike.
    face_places, corner_topology = unshared_corners(topology, vertices)
    shades = np.tile(pressure_colours(Normalize(values.min(), values.max())(values))[:, :3], (3, 1))
    face_velocity = velocity.batch()                                           # [F] Point-
    corner_velocity = concatenate((face_velocity, face_velocity, face_velocity))  # [3 * F] Point-
    reference_speed = ((camera.across & face_velocity).squared()
                       + (camera.up & face_velocity).squared()).square_root().max()  # [] Scalar+
    overlay(panels[0], [contours.picture(face_places, corner_topology, np.zeros(len(shades)), shades, camera),
                                  flow.layer(face_places, corner_topology, corner_velocity, camera, reference_speed,
                                             rgb(flow_colour)),
                                  walls(topology, vertices, camera)])
    return figure
