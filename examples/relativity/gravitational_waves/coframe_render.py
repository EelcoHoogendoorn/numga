"""Rendering for nonlinear coframe gravitational waves on the 600-cell reuses the locked exterior Hopf base-sphere
and interior tetrahedral ray-tracing views of `render.py`, paired with shared-style comparison and convergence charts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import matplotlib.pyplot as plt
import numpy as np

from examples.relativity.gravitational_waves import coframe, core, render
from examples.util import charts
from numga import stack
from numga.render import meshes, simplices, solids
from numga.topology import Simplicial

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


def coframe_waves_table(
    cell_topology: Simplicial,
    cell_vertices: core.Point,
    states: list[coframe.CoframeState],
    first_time: float,
    level_step: float,
) -> core.Waves:
    """Converts a sequence of nonlinear `CoframeState` snapshots into a `core.Waves`-compatible history table for the
    shared interior 600-cell GPU ray tracer and resonant-crystal driver."""
    V, E, F, T = cell_topology.n_elements
    gradients = core.simplex_gradients(cell_topology, cell_vertices)            # [4] Plane+[T]
    tet_frames = core.frame(cell_topology.incidence[3, 0].mean(axis=0) * cell_vertices)   # Motor+[T]
    corner_planes = (tet_frames.inverse() >> gradients).cast(core.Through)      # [4] Plane+[T]
    s3_planes = stack((core.mv.x, core.mv.y, core.mv.z))                        # [3] Plane+
    basis_map = s3_planes[:, None] * (s3_planes[None, :] & core.Step)           # [3, 3] Plane+ <- Point-
    st_steps = coframe.space_steps.cast(coframe.SpacetimeStep)                  # [3] SpacetimeStep-
    st_planes = coframe.space_planes.cast(coframe.SpacetimePlane)               # [3] SpacetimePlane+

    level_strains = []
    level_rates = []
    level_turns = []
    for state in states:
        cf_v = coframe.coframe_map(state.coframe_steps.batch(), state.lapse.batch())
        metric_v = cf_v.adjugate()(coframe.flat_metric(cf_v))
        strain_v = metric_v - coframe.flat_metric                               # [V] SpacetimePlane+ <- SpacetimeStep-
        # Read the 3x3 spatial strain and symmetric metric rate in the left-isoclinic frame.
        strain_arr = np.asarray(
            (strain_v[:, None, None](st_steps[None, None, :]) & st_steps[None, :, None]).to_array()
        ).reshape(V, 3, 3)                                                      # [V, 3, 3]
        # Symmetric metric velocity `dot(g)` from the canonical momentum endomorphism.
        cf_adj = cf_v.adjugate()
        sh_mom = coframe.shifted_momentum(
            cf_adj, state.coframe_momentum.batch(), state.lapse.batch(), state.lapse_momentum.batch(),
        )
        vol_v = cf_v.det() / state.lapse.batch()
        tr_p = sh_mom.trace()
        rate_map = (2 * state.lapse.batch() / vol_v) * (sh_mom - coframe.dewitt_trace_coeff * tr_p * coframe.space_identity)
        rate_arr = np.asarray(
            (rate_map[:, None, None](st_planes[None, None, :]) & st_steps[None, :, None]).to_array()
        ).reshape(V, 3, 3)                                                      # [V, 3, 3]
        strain_s3 = (basis_map[None] * strain_arr).sum(axis=(-2, -1))           # [V] Plane+ <- Point-
        rate_s3 = (basis_map[None] * rate_arr).sum(axis=(-2, -1))               # [V] Plane+ <- Point-
        corner_strains = cell_topology.incidence[3, 0] * strain_s3.field()      # [4] (Plane+ <- Point-)[T]
        turn_s3 = (corner_planes ^ corner_strains).sum(axis=0).batch() / 2      # [T] Rate+ <- Point-
        level_strains.append(strain_s3)
        level_rates.append(rate_s3)
        level_turns.append(turn_s3)

    waves = object.__new__(core.Waves)
    waves.topology = cell_topology
    waves.first_time = first_time
    waves.level_step = level_step
    waves.gradients = gradients
    waves.strains = stack(level_strains)                                        # [..., V] Plane+ <- Point-
    waves.strain_rates = stack(level_rates)                                     # [..., V] Plane+ <- Point-
    waves.turns = stack(level_turns)                                            # [..., T] Rate+ <- Point-
    waves.traces = core.translating(waves.strains).trace()                      # [..., V] Scalar+
    return waves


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
