"""Readout of the vertex representatives, their dual, and the temperature on a fixed sphere or affine plane."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import matplotlib.pyplot as plt
import numpy as np

from numga import Extensor, dim, stack
from examples import instantiate
from examples.util import charts
from numga.algebras import VGA3D
from numga.topology import Topology
from numga.render import contours, flow, meshes, simplices, solids
from examples.util.panels import image_figure, overlay, panel

core = instantiate("examples.fluids.projective_sphere_flow.core", VGA3D, units=True)

n_pixels = 300
n_arc_segments = 16
background = np.ones(3)
blue = np.array([0.16, 0.43, 0.62])
orange = np.array([0.80, 0.34, 0.15])
cream = np.array([0.94, 0.93, 0.89])
elevation, azimuth = np.radians(22), np.radians(55)

field_shader = meshes.Colour("""
fn colour(values: vec4<f32>, face_values: vec4<f32>, corner: vec3<f32>, front: bool) -> vec4<f32> {
    let value = clamp(values.x, -1.0, 1.0);
    let tone = select(blue, orange, value > 0.0);
    let base = mix(cream, tone, 0.85 * abs(value));
    let contour = smoothstep(0.04, 0.0, abs(fract(values.x * 4.0 + 0.5) - 0.5));
    return vec4<f32>(mix(base, vec3<f32>(0.2), 0.4 * contour), 1.0);
}
""", dict(blue=blue, orange=orange, cream=cream))


# --- plumbing -------------------------------------------------------------------------
def draw_triangulation(topology: core.Topology, vertices: core.Point) -> plt.Figure:
    """The triangulated physical sphere, before any choice of vertex representatives."""
    points = solids.origin + solids.context.include_from_algebra(vertices.batch() / dim.length)  # [V] Point-
    frame = solids.View(solids.aim(solids.origin, elevation, azimuth), np.full(2, 1.15), n_pixels)
    triangles = topology.elements[2]                                                           # [F, 3]
    colours = np.broadcast_to(cream, triangles.shape + (3,))
    surface = meshes.samples(points, triangles, colours, meshes.smooth(points, topology), frame,
                             face_values=np.zeros(4), colour=meshes.plain, gloss=solids.gloss)
    lines = simplices.tubes(points, topology, blue, 1.0, frame, gloss=solids.gloss)
    return image_figure(solids.draw([], frame, background, inks=[], translucent=[],
                                    meshes=[(surface, 1.0), (lines, 1.0)]))


def animate_sphere(topology: core.Topology, display: core.Topology,
                   frames: Iterable[tuple[core.Point, core.Point, core.Point, core.Scalar]]) -> Iterator[np.ndarray]:
    """The moving representatives and their dual beside the temperature on the fixed unit sphere."""
    V, E, F = topology.n_elements
    V_display, E_display, F_display = display.n_elements
    space_view = solids.View(solids.aim(solids.origin, elevation, azimuth), np.full(2, 1.85), n_pixels)
    sphere_view = solids.View(solids.aim(solids.origin, elevation, azimuth), np.full(2, 1.15), n_pixels)
    # Points along each great-circle arc, as shares of its chord.
    fractions = np.linspace(0, 1, n_arc_segments + 1)
    for representatives, duals, samples, values in frames:
        # The display samples of every face, sample after sample, and the display triangles of each face among them.
        faces = (F * display.elements[2][None] + np.arange(F)[:, None, None]).reshape(-1, 3)  # [F * F_display, 3]
        points = solids.origin + solids.context.include_from_algebra(samples.batch().reshape(-1) / dim.length)   # [V_display * F] Point-
        field = (values / dim.temperature).to_array().reshape(-1)               # [V_display * F]
        normals = meshes.smooth(points, Topology(V_display * F, faces))
        surface = meshes.samples(points, faces, field[faces, None], normals, sphere_view,
                                 face_values=np.zeros(4), colour=field_shader, gloss=solids.gloss)
        sphere = solids.draw([], sphere_view, background, inks=[], translucent=[], meshes=[(surface, 1.0)])

        vertices = solids.origin + solids.context.include_from_algebra(representatives.batch() / dim.length)  # [V] Point-
        edge_lines = simplices.tubes(vertices, topology, blue, 1.25, space_view, gloss=solids.gloss)
        # Great-circle arcs draw the projected dual on the same unit sphere: the chord between the poles of the faces
        # either side of each edge, pushed out onto it.
        dual_tails, dual_heads = (topology.dual.incidence[1, 0] * duals).batch()  # [E] Point-, [E] Point-
        arcs = (dual_tails[:, None] * (1 - fractions) + dual_heads[:, None] * fractions).normalized()   # [E, n_arc_segments + 1] Point-
        arc_places = solids.origin + solids.context.include_from_algebra(arcs)               # [E, n_arc_segments + 1] Point-
        dual_lines = simplices.tubes(arc_places.reshape(-1), Topology.chains([n_arc_segments + 1] * E),
                                     orange, 1.1, space_view, gloss=solids.gloss)
        on_sphere = solids.origin + solids.context.include_from_algebra(representatives.normalized().batch())  # [V] Point-
        # Each ray an edge from its vertex's place on the sphere out to the vertex.
        rays = simplices.tubes(stack([on_sphere, vertices], axis=-1).reshape(-1),
                               Topology.chains([2] * V), np.full(3, 0.45), 1.0, space_view,
                               gloss=solids.gloss)
        shell = solids.ball(solids.origin, 1.0)[None, None]
        markers = solids.ball(vertices, 2.0 * space_view.pixel)[:, None]
        space = solids.draw([(markers, blue)], space_view, background, inks=[],
                            translucent=[(shell, cream, 0.35)],
                            meshes=[(edge_lines, 1.0), (dual_lines, 1.0), (rays, 1.0)])
        yield np.concatenate((space, sphere), axis=1)


def draw_planar(points: Extensor, display: core.Topology, potential: Extensor, current: Extensor) -> plt.Figure:
    """Finite points and spatial current in x,y,w, with no readout of the null coordinate as distance: the potential
    in its colours, the current as white streaks running downstream."""
    mv = points.context.multivector
    figure, axis = charts.subplots(300, 300)
    # The panel framed about the samples with matplotlib's margins: their lowest and highest readings across x and y,
    # at unit weight.
    readings = stack((mv.x, mv.y))[:, None] & points.normalized().batch()     # [2, ...] Scalar+
    low, high = readings.min(axis=-1), readings.max(axis=-1)                   # [2] Scalar+, [2] Scalar+
    margins = (high - low) * np.array(axis.margins())                          # [2] Scalar+
    limits = stack((low - margins, high + margins), axis=-1)                   # [2, 2] Scalar+
    axis.set_aspect("equal")
    axis.set_axis_off()
    figure.tight_layout(pad=0.2)
    # The panel reads the finite points of the affine plane as weighted as they come, divided by their weight, their
    # pairing with the plane at infinity, and the current's directions as directions.
    camera = panel(axis, mv.x, mv.y, mv.w, xlim=limits[0], ylim=limits[1])
    values = (potential / dim.temperature).to_array()
    # The streaks' lengths measured against the strongest screen-projected current.
    fastest = ((camera.across & current).squared() + (camera.up & current).squared()).square_root().max()
    overlay(axis, [
        contours.picture(points, display, values, plt.get_cmap("viridis")(values)[:, :3], camera),
        flow.layer(points, display, current, camera, fastest, np.ones(3)),
    ])
    return figure
