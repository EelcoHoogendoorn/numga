"""Pictures of Skyrmions on the three-sphere, seen by an eye inside it, in two readings of the same state.

Both panels are traced by `numga.render.volumes` along great circles through the sphere's tetrahedra. The left panel
draws each nucleus as glass wherever its baryon density lies above a threshold, tinted by the direction of the chiral
field's pion bivector `(de, ea, ad)` through `pion_glass`. The right panel renders static potential energy in blue
and turning rate in gold through `glow`. `colourings_figure` sets a third reading beside them showing the three pion
planes as red, green and blue. The eye stays fixed in every animation.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache

import numpy as np
from matplotlib.figure import Figure

from numga import stack
from numga.render import volumes as tracing
from numga.topology import Simplicial
from examples.particles.nuclear_skyrmions import universe as core
from examples.util import shapes
from examples.util.panels import image_figure

shape = (300, 300)
notebook_panel_shape = (180, 240)
default_alpha_scale = 7.4
default_baryon_floor_share = 0.50
# The share of a full turn away from the vacuum below which the field's pion planes show nothing.
pion_floor_share = 0.7
default_potential_floor_share = 0.48
# How much of what lies behind it a unit angle of a surface hides: enough to close it within a tetrahedron.
surface_opacity = 60.0
equator_distance = float(np.pi / 2.0)
equator_fov = float(np.radians(110.0))
view_distance = 2.95
# The colour of empty space, which the example's web page shares.
background = np.array([0.014, 0.019, 0.034], dtype=np.float32)      # [3]
# The chiral field's three pion planes, and the inks of the potential energy and the turning rate.
pion_planes = stack((core.mv.de, core.mv.ea, core.mv.ad))                     # [3] Rate+
energy_inks = np.array([[0.10, 0.40, 1.00], [1.00, 0.66, 0.12]])              # [2, 3]

# What a stretch of a ray gathers in the left panel. A reading holds the baryon density and the chiral field's three
# pion components; the relief is the baryon density, so the glass's surfaces are its level sets.
pion_glass = tracing.Gathering("""
var<uniform> level: f32;
var<uniform> depth_of_glass: f32;
var<uniform> opacity: f32;

// The direction of the pion bivector as a colour: around the `ad` axis a wheel of hues, towards it and away from it
// two colours of their own, so that opposite directions never share one.
fn pion_colour(pion: Turning) -> vec3<f32> {
    let unit = pion / max(pion.norm(), 1e-6);
    let on_de = unit & patch_de;
    let on_ea = unit & patch_ea;
    let on_ad = unit & patch_ad;
    let around = 1.0 / max(sqrt(max(1.0 - on_ad * on_ad, 0.0)), 0.14);
    let wheel = 0.5 + 0.5 * clamp(vec3<f32>(on_de, -0.5 * on_de + 0.8660254 * on_ea, -0.5 * on_de - 0.8660254 * on_ea) * around,
                                  vec3<f32>(-1.0), vec3<f32>(1.0));
    let pole = select(vec3<f32>(1.00, 0.34, 0.20), vec3<f32>(0.36, 0.94, 1.00), on_ad >= 0.0);
    return mix(pow(wheel, vec3<f32>(0.80)), pole, pow(abs(on_ad), 1.25) * 0.72);
}

fn gathered(light: Light, reading: vec4<f32>, height: f32, surface: vec3<f32>, stretch: f32, depth: f32) -> Light {
    // How far above the level the baryon density stands, in the depths over which the glass thickens.
    let excess = max(height - level, 0.0) / depth_of_glass;
    if (excess <= 1e-4) { return light; }
    // The pion bivector again, from its three components.
    let tint = pion_colour((turning_planes * reading.yzw).sum());
    let rim = pow(1.0 - surface.y, 2.3);
    let lit = tint * (0.36 + 0.56 * surface.x + 0.44 * rim) + vec3<f32>(0.96, 0.98, 1.0) * (0.38 * pow(surface.z, 24.0));
    // A thin skin just above the level, and a glow of its own where the density stands high.
    let skin = 0.58 * exp(-20.0 * (excess - 0.42) * (excess - 0.42));
    let inner = tint * (0.56 * smoothstep(0.50, 1.55, excess)) + vec3<f32>(0.16) * smoothstep(1.15, 2.25, excess);
    let hidden = 1.0 - exp(-opacity * (pow(excess, 1.45) + skin) * stretch);
    return Light(light.colour + light.passing * hidden * (lit + inner) * exp(-0.14 * depth), light.passing * (1.0 - hidden));
}
""", dict(Turning=core.Rate), dict(turning_planes=pion_planes, patch_de=core.mv.de.dual(), patch_ea=core.mv.ea.dual(),
                                   patch_ad=core.mv.ad.dual()))


# --- plumbing -------------------------------------------------------------------------
@cache
def build_600_cell_web() -> tuple[core.Point, core.Point, core.Point]:
    """Symmetry-broken regular 600-cell vertices and edges supply a crisp curved-space reference web on `S^3`."""
    topology, coordinates = shapes.polytope((3, 3, 5))
    vertices = core.mv(core.Plane, coordinates).dual()               # [V] Point-
    vertices = vertices / vertices.antinorm()                        # [V] Point-
    # Generic Spin(4) tilt prevents 600-cell geodesic arcs from stacking directly onto canonical camera axes.
    tilt = ((core.mv.xw * 0.17 + core.mv.yz * 0.23).exp() * (core.mv.xy * 0.13).exp()).normalized()   # [] Motor+
    vertices = tilt >> vertices                                      # [V] Point-
    edges = topology.elements[1]                                     # [E, 2]
    return vertices, vertices[edges[:, 0]], vertices[edges[:, 1]]


def camera_frame(eye_distance: float, azimuth: float, elevation: float) -> tuple[core.Motor, core.Point]:
    """Fixed `Spin(4)` observer placed at `eye_distance` looking toward `origin` with a soft key lamp."""
    orbit = (core.mv.xy * (azimuth / 2)).exp() * (core.mv.xz * (elevation / 2)).exp()   # [] Motor+
    eye = orbit * (core.mv.xw * (-eye_distance / 2)).exp()           # [] Motor+
    lamp_local = core.origin + core.mv.y.dual() * 0.48 + core.mv.z.dual() * 0.44 + core.mv.x.dual() * 0.12   # [] Point-
    lamp = eye >> (lamp_local / lamp_local.antinorm())               # [] Point-
    return eye, lamp


def view_of(eye: core.Motor, field_of_view: float, panel_shape: tuple[int, int]) -> tracing.View:
    """The observer's place on the sphere and the three directions it faces along, across and up."""
    place, toward, across, up = eye >> stack((core.origin, core.mv.x.dual(), core.mv.y.dual(), core.mv.z.dual()))
    # These views span more than a quarter turn, which only a fisheye shows without stretching its edges.
    return tracing.View(place, toward, across, up, field_of_view / 2, view_distance, panel_shape, fisheye=True)


@cache
def reference_circles() -> core.Point:
    """The great circles of a 600-cell's edges (`[n_circles, 2] Point-`), tilted so that none lies along the eye's
    own directions."""
    tilt = ((core.mv.xw * 0.17 + core.mv.yz * 0.23).exp() * (core.mv.xy * 0.13).exp()).normalized()   # [] Motor+
    frame = tilt >> stack((core.mv.w, core.mv.x, core.mv.y, core.mv.z)).dual()   # [4] Point-
    return tracing.six_hundred_cell(frame)


def at_vertices(topology: Simplicial, volumes: core.Scalar, cells: core.Scalar, per_cell: core.Scalar) -> core.Scalar:
    """A density held on the tetrahedra (`Scalar+[T]`, or `[4] Scalar+[T]` at their corners), shared out to their
    vertices by volume (`Scalar+[V]`)."""
    incidence = topology.incidence[3, 0]                                      # [4] Scalar+[T <- V]
    return (incidence.adjugate() * (volumes * per_cell / 4)).sum(axis=0) / cells


def traced_panels(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    field: core.Chiral,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
    field_of_view: float,
    scales: tuple[float, float, float],
    panel_shape: tuple[int, int],
    alpha_scale: float,
    baryon_floor_share: float,
    potential_floor_share: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Four locked-view panels of one state showing pion-tinted baryon glass, baryon-surface pion colours,
    volumetric pion planes, and potential and kinetic energy."""
    crossed = tracing.crossed(topology, coframe)
    view = view_of(eye, field_of_view, panel_shape)
    web, circles = tracing.Web(), reference_circles()
    baryon_ref, potential_ref, kinetic_ref = scales
    # The field's components on its three pion planes: nothing in the vacuum and at a Skyrmion's centre.
    pion = np.stack([np.asarray(plane.reverse().scalar_product(field).batch().to_array()) for plane in pion_planes], axis=-1)   # [V, 3]
    signed_baryon = baryon & core.mv.xyzw.dual()                              # [4] Scalar+[T]
    density = np.asarray(at_vertices(topology, volumes, cells, signed_baryon).abs().batch().to_array())   # [V]
    glass = tracing.trace_sphere(
        crossed, np.concatenate((density[:, None], pion), axis=-1), density, view, web, circles, pion_glass,
        dict(level=np.float32(baryon_floor_share * baryon_ref), depth_of_glass=np.float32(0.18 * baryon_ref),
             opacity=np.float32(alpha_scale), background=background))
    finish = dict(opacity=alpha_scale, background=background)
    planes = tracing.sphere(crossed, pion, tracing.Look(
        tracing.blade_inks, exposure=1.0, floor=pion_floor_share, **finish), view, web, circles)
    surface = tracing.sphere_surface(crossed, pion, density, baryon_floor_share * baryon_ref, tracing.Look(
        tracing.blade_inks, exposure=1.0, **(finish | dict(opacity=surface_opacity))), view, web, circles)
    potential = np.asarray(at_vertices(topology, volumes, cells, potential_cell).abs().batch().to_array())   # [V]
    kinetic = np.sqrt(np.asarray(kinetic_vertex.abs().batch().to_array()))    # [V]
    energy = np.stack((potential / potential_ref, kinetic / np.sqrt(kinetic_ref)), axis=-1)   # [V, 2]
    energies = tracing.sphere(crossed, energy, tracing.Look(
        energy_inks, exposure=1.0, floor=potential_floor_share, **finish), view, web, circles)
    return glass, surface, planes, energies


def side_by_side(panels: tuple[np.ndarray, ...]) -> np.ndarray:
    """Panels of one height in a row, a strip of empty space between them."""
    gap = np.full((panels[0].shape[0], 4, 3), np.round(background * 255.0).astype(np.uint8), dtype=np.uint8)
    return np.concatenate([part for panel in panels for part in (panel, gap)][:-1], axis=1)


def render_dual_modes(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    field: core.Chiral,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
    field_of_view: float,
    scales: tuple[float, float, float],
    panel_shape: tuple[int, int] = shape,
    alpha_scale: float = default_alpha_scale,
    baryon_floor_share: float = default_baryon_floor_share,
    potential_floor_share: float = default_potential_floor_share,
) -> np.ndarray:
    """Renders side by side the pion glass (left) and the potential and kinetic energy (right) from one locked view."""
    glass, _, _, energies = traced_panels(
        topology, coframe, volumes, cells, eye, field, baryon, potential_cell, kinetic_vertex, field_of_view, scales,
        panel_shape, alpha_scale, baryon_floor_share, potential_floor_share)
    return side_by_side((glass, energies))


def colourings_figure(*state, panel_shape: tuple[int, int], alpha_scale: float, baryon_floor_share: float,
                      potential_floor_share: float) -> Figure:
    """Four-panel comparison figure showing pion glass, baryon-surface pion colours, volumetric pion planes,
    and field energies from left to right."""
    return image_figure(side_by_side(traced_panels(*state, panel_shape, alpha_scale, baryon_floor_share, potential_floor_share)))


def draw_dual_modes(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    field: core.Chiral,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
    field_of_view: float,
    scales: tuple[float, float, float],
    panel_shape: tuple[int, int] = shape,
    alpha_scale: float = default_alpha_scale,
    baryon_floor_share: float = default_baryon_floor_share,
    potential_floor_share: float = default_potential_floor_share,
) -> Figure:
    """Wraps a side-by-side dual-mode Skyrmion render into a native-pixel borderless figure."""
    return image_figure(render_dual_modes(
        topology, coframe, volumes, cells, eye, field, baryon, potential_cell, kinetic_vertex,
        field_of_view, scales, panel_shape=panel_shape, alpha_scale=alpha_scale,
        baryon_floor_share=baryon_floor_share, potential_floor_share=potential_floor_share,
    ))


def animate_dual_modes(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye: core.Motor,
    frames: Iterator[tuple[core.Chiral, core.FourVolume, core.Scalar, core.Scalar]],
    field_of_view: float,
    scales: tuple[float, float, float],
    panel_shape: tuple[int, int] = (280, 280),
    alpha_scale: float = default_alpha_scale,
    baryon_floor_share: float = default_baryon_floor_share,
    potential_floor_share: float = default_potential_floor_share,
) -> Iterator[np.ndarray]:
    """Yields side-by-side locked-camera native-pixel RGB frames of `(field, baryon, potential, kinetic)` states."""
    for field, baryon, potential_cell, kinetic_vertex in frames:
        yield render_dual_modes(
            topology, coframe, volumes, cells, eye, field, baryon, potential_cell, kinetic_vertex,
            field_of_view, scales, panel_shape=panel_shape, alpha_scale=alpha_scale,
            baryon_floor_share=baryon_floor_share, potential_floor_share=potential_floor_share,
        )


def draw_equator_view(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    field: core.Chiral,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
) -> Figure:
    """Dual-mode figure of a three-sphere state framed from the locked equatorial observer."""
    scales = read_scales(topology, volumes, cells, baryon, potential_cell, kinetic_vertex)
    eye, _ = camera_frame(equator_distance, 0.0, 0.0)
    return draw_dual_modes(
        topology, coframe, volumes, cells, eye, field, baryon, potential_cell, kinetic_vertex,
        equator_fov, scales, panel_shape=notebook_panel_shape, alpha_scale=default_alpha_scale,
    )


def animate_equator_view(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    states: Iterable[tuple[core.Chiral, core.Rate, core.FourVolume, core.Scalar]],
) -> Iterator[np.ndarray]:
    """Yields locked-camera dual-mode RGB frames across `(field, rate, baryon, potential)` states."""
    stream = iter(states)
    first_field, first_rate, first_baryon, first_potential = next(stream)
    first_kinetic = first_rate & first_rate.dual()                   # Scalar+[V]
    scales = read_scales(topology, volumes, cells, first_baryon, first_potential, first_kinetic)
    eye, _ = camera_frame(equator_distance, 0.0, 0.0)

    def unpacked() -> Iterator[tuple[core.Chiral, core.FourVolume, core.Scalar, core.Scalar]]:
        yield first_field, first_baryon, first_potential, first_kinetic
        for field, rate, baryon, potential_cell in stream:
            yield field, baryon, potential_cell, rate & rate.dual()

    return animate_dual_modes(
        topology, coframe, volumes, cells, eye, unpacked(),
        equator_fov, scales, panel_shape=notebook_panel_shape, alpha_scale=default_alpha_scale,
    )


def read_scales(
    topology: Simplicial,
    volumes: core.Scalar,
    cells: core.Scalar,
    baryon: core.FourVolume,
    potential_cell: core.Scalar,
    kinetic_vertex: core.Scalar,
) -> tuple[float, float, float]:
    """Reads robust reference normalization scales `(baryon_ref, potential_ref, kinetic_ref)` at the visualization boundary."""
    signed_baryon = baryon & core.mv.xyzw.dual()                     # [4] Scalar+[T]
    vertex_baryon = at_vertices(topology, volumes, cells, signed_baryon).abs().to_array()
    vertex_potential = at_vertices(topology, volumes, cells, potential_cell).abs().to_array()
    vertex_kinetic = kinetic_vertex.abs().to_array()
    baryon_ref = max(float(np.percentile(vertex_baryon, 99.9)), 1e-4)
    potential_ref = max(float(np.percentile(vertex_potential, 99.9)), 1e-4)
    kinetic_ref = max(float(np.percentile(vertex_kinetic, 99.5)), 0.04 * potential_ref)
    return baryon_ref, potential_ref, kinetic_ref
