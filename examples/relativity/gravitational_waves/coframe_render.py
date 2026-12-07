"""Rendering for nonlinear coframe gravitational waves on the 600-cell reuses the locked exterior Hopf base-sphere
and interior tetrahedral ray-tracing views of `render.py`, paired with shared-style comparison and convergence charts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import matplotlib.pyplot as plt
import numpy as np

from examples.relativity.gravitational_waves import coframe, core, numerical, render
from examples.util import charts
from numga import stack
from numga.render import meshes, simplices, solids
from numga.topology import Simplicial, lookup_simplices

# Pixel gap separating side-by-side locked views, and wider framing for expanding/contracting cosmology spheres.
panel_gap = 8
cosmology_half = 1.65
cosmology_view = solids.View(
    solids.aim(solids.origin, render.base_elevation, render.base_azimuth),
    np.full(2, cosmology_half),
    render.base_pixels,
)
n_equator_samples = 64
equator_ink = np.array([0.65, 0.65, 0.68])
equator_width = 1.2

# Shared chart sizes and colour palette.
comparison_chart_px = (680, 240)
convergence_chart_px = (680, 240)
coframe_ink = "#1d4ed8"
regge_ink = "#c2410c"
lapse_ink = "#0f766e"
volume_ink = "#991b1b"
reversibility_ink = "#1d4ed8"
hamiltonian_ink = "#c2410c"


def scaled_lying(steps: core.Point, radius: float, height: float, view: solids.View) -> solids.Point:
    """Places unit base-sphere steps at proper scale `radius` raised by `height` pixels in `view`."""
    return solids.origin + solids.context.include_from_algebra(steps) * (radius + height * view.pixel)


def sphere_panel(
    sphere_topology: Simplicial,
    sphere_points: core.Point,
    decagon_bases: core.Point,
    values: np.ndarray,
    reach: float,
    radius: float,
    view: solids.View,
    show_reference_ring: bool,
) -> np.ndarray:
    """Renders one locked exterior frame of the base two-sphere shaded linearly by `values` on `[-reach, +reach]`."""
    pixel = view.pixel
    points = scaled_lying(sphere_points.batch(), radius, 0.0, view)             # [V] Point-
    faces = sphere_topology.elements[2]
    normals = meshes.smooth(points, sphere_topology)
    vertex_inks = plt.get_cmap(render.strain_map)(0.5 + 0.5 * np.clip(values / max(reach, 1e-12), -1.0, 1.0))[:, :3]
    surface = meshes.samples(points, faces, vertex_inks[faces], normals, view, np.zeros(3), meshes.plain, solids.gloss)
    dot_inks = render.hues(decagon_bases.shape[0])
    parts = [(solids.ball(scaled_lying(decagon_bases, radius, 0.0, view), render.dot_radius * pixel)[:, None], dot_inks)]
    mesh_list = [(surface, 1.0)]
    if show_reference_ring:
        # Faint unit-radius equatorial circle marks the initial `a = 1` scale of the closed universe.
        angles = np.linspace(0.0, 2 * np.pi, n_equator_samples, endpoint=False)
        ring_rotors = (core.mv.xy * (-angles / 2)).exp()                        # [n_equator_samples] Motor+
        ring_steps = ring_rotors >> core.mv.x.dual()                            # [n_equator_samples] Point-
        ring_points = scaled_lying(ring_steps, 1.0, equator_width / 2, view)    # [n_equator_samples] Point-
        ring_mesh = simplices.tubes(
            ring_points, Simplicial.loops([n_equator_samples]), equator_ink, equator_width, view, solids.gloss,
        )
        mesh_list.append((ring_mesh, 1.0))
    return solids.draw(parts, view, render.base_background, inks=[], translucent=[], meshes=mesh_list)


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Joins two equal-height RGB frames across a narrow white spacer."""
    spacer = np.full((left.shape[0], panel_gap, 3), 255, dtype=np.uint8)
    return np.concatenate([left, spacer, right], axis=1)


def dual_sphere_views(
    sphere_topology: Simplicial,
    sphere_points: core.Point,
    decagon_bases: core.Point,
    frames: Iterable[tuple[coframe.Scalar, coframe.Scalar]],
) -> Iterator[np.ndarray]:
    """Yields side-by-side locked Hopf base-sphere frames showing zero-mean anisotropic fibre stretch on the left and
    spatial clock-rate contrast `lapse - mean(lapse)` on the right, each normalized globally across the full run."""
    recorded = []
    for stretch, shift in frames:
        s_arr = stretch.to_array().reshape(-1)
        l_arr = shift.to_array().reshape(-1)
        recorded.append((s_arr - s_arr.mean(), l_arr - l_arr.mean()))
    stretch_reach = max(np.abs(stretch).max() for stretch, _ in recorded)
    lapse_reach = max(np.abs(shift).max() for _, shift in recorded)
    for stretch, shift in recorded:
        left = sphere_panel(
            sphere_topology, sphere_points, decagon_bases, stretch, stretch_reach, 1.0, render.outside, False,
        )
        right = sphere_panel(
            sphere_topology, sphere_points, decagon_bases, shift, lapse_reach, 1.0, render.outside, False,
        )
        yield side_by_side(left, right)


def dual_sphere_states(
    sphere_topology: Simplicial,
    sphere_points: core.Point,
    decagon_bases: core.Point,
    read_observables: Callable,
    states: Iterable,
) -> Iterator[np.ndarray]:
    """Maps each coframe state through `read_observables` into `(stretch, lapse_shift)` and yields side-by-side locked
    Hopf base-sphere frames."""
    return dual_sphere_views(sphere_topology, sphere_points, decagon_bases, (read_observables(st) for st in states))


def cosmology_views(
    sphere_topology: Simplicial,
    sphere_points: core.Point,
    decagon_bases: core.Point,
    frames: Iterable[tuple[coframe.Scalar, coframe.Scalar, coframe.Scalar, coframe.Scalar]],
) -> Iterator[np.ndarray]:
    """Yields side-by-side locked frames comparing a contracting closed universe on the left against an expanding
    closed universe on the right, scaling each sphere by its proper radius `volume ** (1 / 3)` against a unit ring
    while shading the anisotropic quadrupole shear `(1 + stretch) / radius - 1`."""
    recorded = []
    for left_s, left_v, right_s, right_v in frames:
        left_r = float(left_v.to_array()) ** (1 / 3)
        right_r = float(right_v.to_array()) ** (1 / 3)
        left_shear = (1.0 + left_s.to_array().reshape(-1)) / left_r - 1.0
        right_shear = (1.0 + right_s.to_array().reshape(-1)) / right_r - 1.0
        recorded.append((left_shear, left_r, right_shear, right_r))
    stretch_reach = max(max(np.abs(ls).max(), np.abs(rs).max()) for ls, _, rs, _ in recorded)
    for left_s, left_r, right_s, right_r in recorded:
        left = sphere_panel(
            sphere_topology, sphere_points, decagon_bases, left_s, stretch_reach, left_r, cosmology_view, True,
        )
        right = sphere_panel(
            sphere_topology, sphere_points, decagon_bases, right_s, stretch_reach, right_r, cosmology_view, True,
        )
        yield side_by_side(left, right)


# --- coframe-native interior 600-cell GPU ray tracer in `x+ y+ z+ w+ t-` ----------------------------------------------
coframe_lamp_placement = (coframe.mv.yw * 0.4 - coframe.mv.xw * 0.3).exp()      # [] Motor+
coframe_inside_types = dict(
    SpherePoint=coframe.SpherePoint,
    SpherePlane=coframe.SpherePlane,
    SpaceStep=coframe.SpaceStep,
    SpacePlane=coframe.SpacePlane,
    SpaceBivector=coframe.SpaceBivector,
    SphereRate=coframe.SphereRate,
    Motor=coframe.Motor,
    Moving=coframe.Moving,
    Polar=coframe.Polar,
    SpaceMap=coframe.SpaceMap,
    SpinConnection=coframe.SpinConnection,
)

coframe_visual_source = '''
struct TetVisual {
    places: array<SpherePoint, 4>,
    beads: array<vec4<f32>, 4>,
    struts: array<vec4<f32>, 6>,
}

const tet_edges = array<vec2<u32>, 6>(''' + render.tet_edges + ''');
'''

coframe_ball_source = '''
struct Ball {
    centre: SpherePoint,
    reach: f32,
}
'''

coframe_inside_source = coframe_visual_source + coframe_ball_source + '''
var<uniform> start_place: SpherePoint;
var<uniform> start_tet: u32;
var<uniform> right: SpaceStep;
var<uniform> up: SpaceStep;
var<uniform> forward: SpaceStep;
var<uniform> eye_time: f32;
var<uniform> max_legs: u32;
var<uniform> light: SpherePoint;
var<uniform> n_particles: u32;
var<uniform> particle_ink: vec3<f32>;
var<uniform> particle_radius_squared: f32;
var<uniform> n_bonds: u32;
var<uniform> bond_radius_squared: f32;
var<uniform> n_crystals: u32;

struct BondSeen {
    tail: SpherePoint,
    head: SpherePoint,
    ink: vec3<f32>,
}

var<storage, read> visuals: array<TetVisual>;
var<storage, read> balls: array<Ball>;

alias Sample = vec3<f32>;

fn tangent(place: SpherePoint, toward: SpherePoint) -> SpherePoint {
    return unit_point(toward - place * place.dot(toward));
}

fn ball_share(leg: Leg, centre: SpherePoint, radius_squared: f32) -> f32 {
    let cosine_squared = 1.0 - radius_squared;
    let start = centre.dot(leg.chart);
    let along = centre.dot(leg.segment);
    let a = along * along - cosine_squared * leg.segment.dot(leg.segment);
    let b = start * along - cosine_squared * leg.chart.dot(leg.segment);
    let c = start * start - cosine_squared * leg.chart.dot(leg.chart);
    if (c >= 0.0 && start > 0.0) {
        return 0.0;
    }
    let disc = b * b - a * c;
    if (disc < 0.0) {
        return 2.0;
    }
    let share = (sqrt(disc) - b) / a;
    return select(2.0, share, share >= 0.0 && start + along * share > 0.0);
}

fn ball_nearest(leg: Leg, centre: SpherePoint) -> f32 {
    let reading = leg.plane & centre;
    let offset = leg.chart - centre / reading;
    let along = clamp(-offset.dot(leg.segment) / leg.segment.dot(leg.segment), 0.0, 1.0);
    return select(0.0, along, reading > 0.0);
}

fn nearest_cosine(leg: Leg, centre: SpherePoint) -> f32 {
    let start = centre.dot(leg.chart);
    let along = centre.dot(leg.segment);
    let share = clamp((along * leg.chart.dot(leg.chart) - start * leg.chart.dot(leg.segment))
                      / (start * leg.segment.dot(leg.segment) - along * leg.chart.dot(leg.segment)), 0.0, 1.0);
    return centre.dot(unit_point(leg.chart + leg.segment * share));
}

fn bond_nearest(leg: Leg, bond: BondSeen) -> f32 {
    let tail_reading = leg.plane & bond.tail;
    let head_reading = leg.plane & bond.head;
    let tail = bond.tail / tail_reading;
    let bond_span = bond.head / head_reading - tail;
    let offset = leg.chart - tail;
    let a = leg.segment.dot(leg.segment);
    let b = leg.segment.dot(bond_span);
    let c = bond_span.dot(bond_span);
    let d = leg.segment.dot(offset);
    let e = bond_span.dot(offset);
    let s = clamp((a * e - b * d) / max(a * c - b * b, 1e-20), 0.0, 1.0);
    return select(0.0, clamp((b * s - d) / a, 0.0, 1.0), tail_reading > 0.0 && head_reading > 0.0);
}

fn bond_share(leg: Leg, bond: BondSeen, reach: f32) -> f32 {
    let tail_reading = leg.plane & bond.tail;
    let head_reading = leg.plane & bond.head;
    if (tail_reading <= 0.0 || head_reading <= 0.0) {
        return 2.0;
    }
    let tail = bond.tail / tail_reading;
    let bond_span = bond.head / head_reading - tail;
    let offset = leg.chart - tail;
    let a = leg.segment.dot(leg.segment);
    let b = leg.segment.dot(bond_span);
    let c = bond_span.dot(bond_span);
    let d = leg.segment.dot(offset);
    let e = bond_span.dot(offset);
    let s = clamp((a * e - b * d) / max(a * c - b * b, 1e-20), 0.0, 1.0);
    let u_b = clamp((b * s - d) / a, 0.0, reach);
    let gap = offset + leg.segment * u_b - bond_span * s;
    return select(2.0, u_b, gap.dot(gap) < bond_radius_squared && u_b < reach);
}

fn faded(lit: Sample, distance: f32) -> Sample {
    return mix(background, lit, max(1.0 - distance / 3.14159, 0.0));
}

fn sample(pixel: vec2<f32>) -> Sample {
    let sight = sightline(pixel);
    var heading = unit_step(forward * sight.z + right * sight.x + up * sight.y);
    var place = start_place;
    var tet = start_tet;
    var entry = 4u;
    var travelled = 0.0;
    var elapsed_time = 0.0;
    for (var k = 0u; k < max_legs; k++) {
        let leg_time = eye_time - elapsed_time;
        let leg = next_leg(place, heading, tet, entry, leg_time);
        var nearest = 1.0;
        var hit_strut = 6u;
        var strut_normal = leg.chart;
        for (var edge = 0u; edge < 6u; edge++) {
            let ends = tet_edges[edge];
            let tail = visuals[tet].places[ends.x];
            let edge_span = visuals[tet].places[ends.y] - tail;
            let offset = leg.chart - tail;
            let radial_offset = offset - edge_span * (offset.dot(edge_span) / edge_span.dot(edge_span));
            let radial_segment = leg.segment - edge_span * (leg.segment.dot(edge_span) / edge_span.dot(edge_span));
            let a = radial_segment.dot(radial_segment);
            let b = radial_offset.dot(radial_segment);
            let c = radial_offset.dot(radial_offset) - visuals[tet].struts[edge].w;
            let disc = b * b - a * c;
            if (c > 0.0 && disc >= 0.0 && a > 0.0) {
                let share = (-b - sqrt(disc)) / a;
                if (share >= 0.0 && share < nearest) {
                    nearest = share;
                    hit_strut = edge;
                    strut_normal = radial_offset + radial_segment * share;
                }
            }
        }
        var hit_bead = 4u;
        var bead_normal = leg.chart;
        for (var corner = 0u; corner < 4u; corner++) {
            let offset = leg.chart - visuals[tet].places[corner];
            let a = leg.segment.dot(leg.segment);
            let b = offset.dot(leg.segment);
            let c = offset.dot(offset) - visuals[tet].beads[corner].w;
            let disc = b * b - a * c;
            if (c > 0.0 && disc >= 0.0 && a > 0.0) {
                let share = (-b - sqrt(disc)) / a;
                if (share >= 0.0 && share < nearest) {
                    nearest = share;
                    hit_strut = 6u;
                    hit_bead = corner;
                    bead_normal = offset + leg.segment * share;
                }
            }
        }
        let widening = sqrt(max(particle_radius_squared, bond_radius_squared)) * leg.plane.norm();
        var hit_particle = n_particles;
        var particle_time = leg_time;
        var hit_bond = n_bonds;
        var bond_time = leg_time;
        for (var crystal = 0u; crystal < n_crystals; crystal++) {
            if (nearest_cosine(leg, balls[crystal].centre) < cos(balls[crystal].reach + widening)) {
                continue;
            }
            for (var i = crystal * n_particles / n_crystals; i < (crystal + 1u) * n_particles / n_crystals; i++) {
                let near_time = leg_time - ball_nearest(leg, atom_at(i, leg_time)) * leg.dt;
                let first = ball_share(leg, atom_at(i, near_time), particle_radius_squared);
                let seen_time = select(near_time, leg_time - first * leg.dt, first <= 1.0);
                let share = select(first, ball_share(leg, atom_at(i, seen_time), particle_radius_squared),
                                   first <= 1.0);
                if (share < nearest) {
                    nearest = share;
                    hit_particle = i;
                    particle_time = seen_time;
                    hit_bond = n_bonds;
                }
            }
            for (var i = crystal * n_bonds / n_crystals; i < (crystal + 1u) * n_bonds / n_crystals; i++) {
                let near_time = leg_time - bond_nearest(leg, bond_at(i, leg_time)) * leg.dt;
                let first = bond_share(leg, bond_at(i, near_time), nearest);
                let seen_time = select(near_time, leg_time - first * leg.dt, first <= 1.0);
                let share = select(first, bond_share(leg, bond_at(i, seen_time), nearest), first <= 1.0);
                if (share < nearest) {
                    nearest = share;
                    hit_bond = i;
                    bond_time = seen_time;
                }
            }
        }
        let hit = unit_point(leg.chart + leg.segment * nearest);
        let distance = travelled + nearest * leg.length;
        let to_light = tangent(hit, light);
        if (hit_bond < n_bonds) {
            return faded(bond_at(hit_bond, bond_time).ink * (0.55 + 0.45 * max(tangent(hit, leg.segment).dot(to_light), 0.0)),
                         distance);
        }
        if (hit_particle < n_particles) {
            let normal = tangent(hit, hit - unit_point(atom_at(hit_particle, particle_time)));
            let to_eye = -tangent(hit, leg.segment);
            let lit = particle_ink * (0.30 + 0.50 * max(normal.dot(to_light), 0.0)
                      + 0.25 * max(normal.dot(to_eye), 0.0));
            return faded(lit, distance);
        }
        if (hit_bead < 4u) {
            let to_eye = -tangent(hit, leg.segment);
            let normal = tangent(hit, bead_normal);
            let halfway = tangent(hit, to_eye + to_light);
            let glint = pow(max(normal.dot(halfway), 0.0), 36.0);
            let lit = visuals[tet].beads[hit_bead].xyz * (0.22 + 0.56 * max(normal.dot(to_light), 0.0)
                      + 0.28 * max(normal.dot(to_eye), 0.0)) + vec3<f32>(0.95, 0.97, 1.0) * (0.36 * glint);
            return faded(lit, distance);
        }
        if (hit_strut < 6u) {
            let to_eye = -tangent(hit, leg.segment);
            let normal = tangent(hit, strut_normal);
            let facing = normal * select(-1.0, 1.0, normal.dot(to_eye) >= 0.0);
            let halfway = tangent(hit, to_eye + to_light);
            let glint = pow(max(facing.dot(halfway), 0.0), 36.0);
            let lit = visuals[tet].struts[hit_strut].xyz * (0.22 + 0.56 * max(facing.dot(to_light), 0.0)
                      + 0.28 * max(facing.dot(to_eye), 0.0)) + vec3<f32>(0.95, 0.97, 1.0) * (0.36 * glint);
            return faded(lit, distance);
        }
        heading = leg.heading;
        place = unit_point(leg.chart + leg.segment);
        tet = leg.tet;
        entry = leg.entry;
        travelled = travelled + leg.length;
        elapsed_time = elapsed_time + leg.dt;
        if (travelled > 3.14159) {
            break;
        }
    }
    return background;
}
'''

coframe_crystals_kept_source = '''
struct Bond {
    tail: u32,
    head: u32,
}

var<storage, read> bonds: array<Bond>;
var<storage, read> history: array<SpherePoint>;
var<storage, read> inks: array<vec4<f32>>;
var<uniform> kept_start: f32;
var<uniform> kept_step: f32;
var<uniform> n_kept: u32;

struct Moments {
    early: u32,
    late: u32,
    share: f32,
}

fn moments(time: f32) -> Moments {
    let level = clamp((time - kept_start) / kept_step, 0.0, f32(n_kept - 1u));
    let early = u32(floor(level));
    return Moments(early, min(early + 1u, n_kept - 1u), level - floor(level));
}

fn atom_at(i: u32, time: f32) -> SpherePoint {
    let kept = moments(time);
    return unit_point(
        history[kept.early * n_particles + i] * (1.0 - kept.share)
        + history[kept.late * n_particles + i] * kept.share
    );
}

fn bond_at(i: u32, time: f32) -> BondSeen {
    let kept = moments(time);
    let bond = bonds[i];
    let ink = mix(inks[kept.early * n_bonds + i], inks[kept.late * n_bonds + i], kept.share);
    return BondSeen(atom_at(bond.tail, time), atom_at(bond.head, time), ink.xyz);
}
'''


def coframe_mean_chord(topology: Simplicial, vertices: coframe.SpherePoint) -> float:
    """Mean chord length across all edges of `topology` in `x+ y+ z+ w+ t-` sets strut and bead radii."""
    chords = topology.d[0] * vertices                                           # SpherePoint-[E]
    return float(np.asarray(chords.antinorm().to_array()).mean())


def coframe_edge_styles(
    topology: Simplicial,
    vertices: coframe.SpherePoint,
    struts: np.ndarray,
    strut_inks: np.ndarray,
    ghosts: float,
) -> np.ndarray:
    """Highlighted `struts` receive `strut_inks` and rail radius while remaining edges receive `ghosts` radius in `[E, 4]`."""
    mean_edge = coframe_mean_chord(topology, vertices)
    edges = topology.elements[1]                                                # [E, 2]
    styles = np.tile(np.append(render.ghost_ink, (ghosts * mean_edge) ** 2), (len(edges), 1)).astype(np.float32)
    styles[lookup_simplices(edges, np.sort(struts, axis=-1))] = np.concatenate(
        [strut_inks, np.full((len(struts), 1), (render.rail_share * mean_edge) ** 2)], axis=-1
    )
    return styles


def coframe_bead_styles(
    topology: Simplicial,
    vertices: coframe.SpherePoint,
    beads: np.ndarray,
    bead_inks: np.ndarray,
) -> np.ndarray:
    """Selected `beads` receive `bead_inks` and scaled bead radius while unmarked vertices have zero radius in `[V, 4]`."""
    V, E, F, T = topology.n_elements
    mean_edge = coframe_mean_chord(topology, vertices)
    styles = np.zeros((V, 4), dtype=np.float32)
    radii_squared = np.full((len(beads), 1), (render.bead_scale * render.rail_share * mean_edge) ** 2)
    styles[beads] = np.concatenate([bead_inks, radii_squared], axis=-1)
    return styles


def coframe_tet_table(topology: Simplicial, gradients: coframe.SpherePlane) -> dict:
    """Corner indices, facet neighbours, entry facets, and simplex gradients `[4] SpherePlane+[T]` pack into `Tet` buffers."""
    neighbours, entries = topology.neighbours
    return dict(
        corners=topology.incidence_indices[3, 0],
        neighbours=neighbours,
        entries=entries,
        gradients=stack(tuple(gradients.batch()), axis=-1),
    )


def coframe_visual_table(
    topology: Simplicial,
    vertices: coframe.SpherePoint,
    styles: np.ndarray,
    beads: np.ndarray,
) -> dict:
    """Corner positions, vertex bead styles `[V, 4]`, and edge strut styles `[E, 4]` pack into `TetVisual` buffers."""
    corners = topology.incidence[3, 0] * vertices                               # [4] SpherePoint-[T]
    return dict(
        places=stack(tuple(corners.batch()), axis=-1),
        beads=beads[topology.incidence_indices[3, 0]],
        struts=styles[topology.incidence_indices[3, 1]],
    )


def coframe_crystal_balls(bonds: Simplicial, kept: coframe.SpherePoint) -> dict:
    """Bounding-ball centres and angular reaches enclose every stored moment of each tetrahedral crystal in `bonds`."""
    corners = bonds.incidence[3, 0][:, None] * kept                             # [4, ...] SpherePoint-[T]
    centres = corners.sum(axis=0).sum(axis=0)                                   # SpherePoint-[T]
    centres = centres / centres.antinorm()                                      # SpherePoint-[T]
    arcs = centres.dot(corners).arccos()                                        # [4, ...] Scalar+[T]
    return dict(centre=centres.batch(), reach=np.asarray(arcs.batch().to_array()).max(axis=(0, 1)))


def coframe_crystal_frames(
    bonds: Simplicial,
    kept_times: np.ndarray,
    states: Iterable[tuple[coframe.SpherePoint, coframe.Scalar]],
    eye_times: np.ndarray,
) -> Iterator[dict]:
    """Streams coframe crystal `states` on demand up to each `eye_time`, packing retarded atom history and bond inks."""
    V, E, F, T = bonds.n_elements
    tails, heads = bonds.elements[1].T
    states = iter(states)
    places, bond_inks = [], []
    for eye_time in eye_times:
        while len(places) < len(kept_times) and (not places or kept_times[len(places) - 1] < eye_time):
            positions, strains = next(states)
            pos_b = positions.batch()                                           # [V] SpherePoint-
            places.append(pos_b / pos_b.antinorm())
            bond_inks.append(render.inks(strains, render.strain_reach))
        n_kept = len(places)
        kept = stack(places)                                                    # [n_kept, V] SpherePoint-
        yield dict(
            bonds=dict(tail=tails, head=heads),
            history=kept.reshape(-1),
            inks=np.concatenate(bond_inks).reshape(-1, 4).astype(np.float32),
            kept_start=float(kept_times[0]),
            kept_step=float(kept_times[1] - kept_times[0]),
            n_kept=n_kept,
            n_particles=V,
            n_bonds=E,
            n_crystals=T,
            balls=coframe_crystal_balls(bonds, kept.field()),
        )


def coframe_wave_values(waves: coframe.CoframeWaves) -> dict:
    """Stored coframe wave tables, simplex gradients, and step constants assemble the coframe walk bindings."""
    V, E, F, T = waves.topology.n_elements
    return dict(
        gradients=waves.gradients,
        inverse_coframes=waves.inverse_coframes,
        squeezes=waves.squeezes,
        lapses=waves.lapses,
        shifts=waves.shifts,
        spin_connections=waves.spin_connections,
        lapse_accelerations=waves.lapse_accelerations,
        n_vertices=V,
        n_tets=T,
        n_levels=waves.n_levels,
        first_time=waves.first_time,
        level_step=waves.level_step,
        origin=coframe.origin,
        polar=coframe.polar,
        moving=coframe.moving.cast(coframe.Moving),
        step=coframe.coframe_wave_step,
        n_rolls=coframe.coframe_n_rolls,
    )


def coframe_waves_view(
    geometry: coframe.SphereGeometry,
    waves: coframe.CoframeWaves,
    eye: coframe.Motor,
    eye_times: np.ndarray,
    rails: np.ndarray,
    bonds: Simplicial,
    kept_times: np.ndarray,
    states: Iterable[tuple[coframe.SpherePoint, coframe.Scalar]],
    ghosts: float = render.wave_ghost_share,
    shape: tuple[int, int] = render.inside_shape,
) -> Iterator[np.ndarray]:
    """Yields supersampled interior 600-cell RGB frames ray-traced natively in `x+ y+ z+ w+ t-` from `eye` across
    `eye_times` showing retarded coframe-evolved crystal `states` and guardrail `rails`."""
    from numga.wgsl import Shader, supersampled

    topology = geometry.topology
    vertices = geometry.vertices
    shader = Shader(
        supersampled() + coframe.coframe_walk_source + coframe_inside_source
        + render.rest_sight_source + coframe_crystals_kept_source,
        coframe.ga,
        coframe_inside_types,
        dict(background=render.inside_background),
    )
    lamp = coframe_lamp_placement >> coframe.origin                             # [] SpherePoint-
    pick = numerical.sphere_picking(geometry.gradients)
    half_height = float(np.tan(render.fov_radians / 2) * shape[0] / shape[1])
    walk_values = coframe_wave_values(waves)
    walk_bindings = {name: value for name, value in walk_values.items() if name != "gradients"}
    styles = coframe_edge_styles(topology, vertices, *render.polygon_struts(rails), ghosts)
    beads = coframe_bead_styles(topology, vertices, *render.polygon_beads(rails))
    bindings = walk_bindings | dict(
        tets=coframe_tet_table(topology, walk_values["gradients"]),
        visuals=coframe_visual_table(topology, vertices, styles, beads),
        half_height=half_height,
        max_legs=render.max_legs,
        particle_ink=render.particle_ink,
        particle_radius_squared=render.particle_radius ** 2,
        bond_radius_squared=render.bond_radius ** 2,
    )
    place = eye >> coframe.origin                                               # [] SpherePoint-
    place = place / place.antinorm()                                            # [] SpherePoint-
    view = (coframe.frame(place).inverse() * eye) >> coframe.space_steps        # [3] SpaceStep-
    start_tet = int(pick(place[None])[0])
    light = eye >> lamp                                                         # [] SpherePoint-
    light = light / light.antinorm()                                            # [] SpherePoint-
    for eye_time, crystal in zip(eye_times, coframe_crystal_frames(bonds, kept_times, states, eye_times)):
        image = shader(
            shape,
            eye_time=float(eye_time),
            start_place=place,
            start_tet=start_tet,
            right=view[0],
            up=view[1],
            forward=view[2],
            light=light,
            **crystal,
            **bindings,
        )["image"]
        yield np.round(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


@charts.style()
def comparison_figure(
    times: np.ndarray,
    coframe_strain: coframe.Scalar,
    regge_strain: core.Scalar,
    lapse_shift: coframe.Scalar,
    scale_shift: coframe.Scalar,
) -> plt.Figure:
    """Two-panel chart comparing nonlinear coframe quadrupole stretch against linearized Regge calculus on the left,
    and plotting nonlinearly generated clock-rate `lapse - 1` and scale-factor `volume ** (1 / 3) - 1` breathing on
    the right."""
    figure, (left, right) = charts.subplots(*comparison_chart_px, ncols=2, layout="constrained")
    cf_arr = coframe_strain.to_array()
    rg_arr = regge_strain.to_array()
    reach = max(float(np.abs(cf_arr).max()), float(np.abs(rg_arr).max()), 1e-6)
    left.axhline(0.0, color="0.6", linewidth=charts.FRAME_WIDTH)
    left.plot(times, cf_arr, color=coframe_ink, label="coframe")
    left.plot(times, rg_arr, color=regge_ink, linestyle="--", label="Regge")
    left.set(
        xlabel="time", ylabel="quadrupole stretch",
        xlim=(times[0], times[-1]), ylim=(-1.15 * reach, 1.42 * reach),
    )
    left.spines[["top", "right"]].set_visible(False)
    left.legend(frameon=False, loc="upper right", ncol=2)

    right.axhline(0.0, color="0.6", linewidth=charts.FRAME_WIDTH)
    right.plot(times, lapse_shift.to_array(), color=lapse_ink, label="lapse - 1")
    right.plot(times, scale_shift.to_array(), color=volume_ink, linestyle="--", label="scale - 1")
    right.set(xlabel="time", ylabel="nonlinear modulation", xlim=(times[0], times[-1]))
    right.spines[["top", "right"]].set_visible(False)
    right.legend(frameon=False, loc="lower left")
    return figure


@charts.style()
def fp_convergence_figure(
    pass_counts: np.ndarray,
    reversibility: coframe.Scalar,
    hamiltonian_drift: coframe.Scalar,
) -> plt.Figure:
    """Two-panel semilog chart of single-step time-reversibility error on the left and multi-step Hamiltonian drift
    over one full quadrupole period on the right across local fixed-point midpoint pass counts `pass_counts`."""
    figure, (left, right) = charts.subplots(*convergence_chart_px, ncols=2, layout="constrained")
    left.semilogy(pass_counts, np.maximum(reversibility.to_array(), 1e-17), marker="o", color=reversibility_ink)
    left.set(xlabel="midpoint passes k", ylabel="reversibility error", xticks=pass_counts)
    left.spines[["top", "right"]].set_visible(False)

    right.semilogy(pass_counts, np.maximum(hamiltonian_drift.to_array(), 1e-17), marker="s", color=hamiltonian_ink)
    right.set(xlabel="midpoint passes k", ylabel="Hamiltonian drift", xticks=pass_counts)
    right.spines[["top", "right"]].set_visible(False)
    return figure
