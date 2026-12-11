"""Fast coverage tests for simplicial coframe gravity on a 16-cell three-sphere: Cartan identity, traceless
quadrupole momentum, one midpoint and one Yoshida step, native coframe crystal stepping, and tiny exterior/interior
renders."""

from __future__ import annotations

import numpy as np
import pytest

from examples.relativity.gravitational_waves import (
    coframe,
    coframe_render,
    coframe_scenarios,
    core,
    numerical,
    render,
    scenarios,
)
from examples.util import shapes
from numga import stack
from numga.topology import Simplicial

pytestmark = pytest.mark.memory(gb=2)


def sixteen_cell() -> tuple[Simplicial, core.Point, coframe.SphereGeometry]:
    """Minimal 8-vertex, 16-tetrahedron closed triangulation of the unit three-sphere for lightweight coverage tests."""
    topology, coordinates = shapes.polytope((3, 3, 4))
    vertices_s3 = scenarios.cell_placement >> core.mv.vector(coordinates).dual().field()
    vertices_cf = coframe.ctx.include_from_algebra(vertices_s3.batch()).field()
    return topology, vertices_s3, coframe.sphere_geometry(topology, vertices_cf)


@pytest.fixture(scope="module")
def tiny_sphere():
    """Build the 16-cell coframe geometry once for all tests in this module."""
    return sixteen_cell()


def test_cartan_connection_structure_identity():
    """The algebraic Levi-Civita connection satisfies metric compatibility and Cartan's first structure equation."""
    mv = coframe.mv
    steps = coframe.space_steps + stack((
        0.12 * mv.y.dual(), 0.08 * mv.z.dual(), -0.06 * mv.x.dual(),
    )).cast(coframe.SpaceStep)
    lapse = mv.scalar([1.15])
    cf = coframe.coframe_map(steps, lapse)
    _, _, metric, inv_metric = coframe.spacetime_metric(cf, lapse)
    d_coframe = coframe.background_curl(cf.adjugate()) + (
        (0.15 * mv.xy - 0.09 * mv.zt) * (coframe.SpacetimePlane & mv.x.dual())
        + (0.11 * mv.yz + 0.07 * mv.xt) * (coframe.SpacetimePlane & mv.y.dual())
    )
    field = d_coframe(cf.inverse().adjugate())
    lowered_field = field(metric(coframe.SpacetimeStep))
    connection = 0.5 * (
        lowered_field + (coframe.SpacetimePlane ^ (lowered_field & coframe.SpacetimeStep)).trace(..., ..., coframe.SpacetimeStep)
    )
    connection_step = inv_metric(connection & coframe.SpacetimeStep)

    basis = stack((mv.x, mv.y, mv.z, mv.t)).cast(coframe.SpacetimePlane).dual()
    u, v, w = basis[:, None, None], basis[None, :, None], basis[None, None, :]
    compat = (metric(connection_step(u, v)) & w) + (metric(v) & connection_step(u, w))
    structure = (metric(connection_step(u, v) - connection_step(v, u)) & w) + ((lowered_field(w) & u) & v)
    assert (compat.abs() < 1e-12).all() and (structure.abs() < 1e-12).all()


def test_round_sphere_quadrupole_steps_and_exterior_render(tiny_sphere):
    """Round curvature, traceless quadrupole momentum, one midpoint/Yoshida step, and one exterior render."""
    mv = coframe.mv
    cell_topology, cell_vertices_s3, geometry = tiny_sphere
    rest = coframe.round_state(geometry)
    assert ((coframe.ricci_scalar(geometry, rest.coframe_steps, rest.lapse) - 6).abs() < 1e-9).all()

    turn_s3 = (core.mv.xw * (np.pi / 4)).exp()
    circling = coframe.ctx.include_from_algebra(turn_s3.log()).cast(coframe.SphereRate)
    lam, wall, ricci0 = coframe.stable_cosmological, coframe.stable_wall, coframe.unit_sphere_ricci
    freq = coframe_scenarios.quadrupole_frequency

    modulated = coframe.modulated_quadrupole_state(
        geometry, stack((mv.x,)), stack((mv.y,)), np.array([np.pi / 4]), 0.08, 0.3, circling, freq,
    )
    # Traceless canonical momentum: `tr(e^T pi) == 0` identically at every vertex.
    vertex_coframe = coframe.coframe_map(modulated.coframe_steps.batch(), modulated.lapse.batch())
    trace_pi = (modulated.coframe_momentum.batch() & vertex_coframe(coframe.space_steps[:, None])).sum(axis=0)
    assert (trace_pi.abs() < 1e-12).all()

    # `yoshida_stepper` composes `midpoint_stepper(geometry, 1, 1)`, covering both steppers with one compiled graph.
    yoshida = coframe.yoshida_stepper(geometry, 1, 1)(modulated, 0.04, lam, 0.0, wall, ricci0)
    assert np.isfinite(yoshida.lapse.batch().to_array()).all()

    pick = numerical.picking(cell_topology, cell_vertices_s3)
    sphere_topology, sphere_coords = shapes.polytope((3, 5))
    sphere_points_s3 = core.mv(core.Through, sphere_coords).dual().field()
    decagon_bases_s3 = sphere_points_s3.batch()[:2]
    tetrahedra, places, directions = coframe_scenarios.fibre_samples(pick, sphere_points_s3, turn_s3)
    stretch, shift = next(coframe_scenarios.fibre_averages(geometry, tetrahedra, places, directions, iter([rest])))
    frame = next(coframe_render.dual_sphere_views(sphere_topology, sphere_points_s3, decagon_bases_s3, [(stretch, shift)]))
    assert frame.ndim == 3 and frame.shape[-1] == 3


def test_coframe_crystals_and_tiny_gpu_view(tiny_sphere):
    """Coframe-native crystal stepping and a tiny `(4, 6)` native `x+ y+ z+ w+ t-` GPU ray-traced interior frame."""
    mv = coframe.mv
    _, _, geometry = tiny_sphere
    pick_cf = numerical.sphere_picking(geometry.gradients)
    freq = coframe_scenarios.quadrupole_frequency
    dt_level = 0.05

    cf_states = [
        coframe.quadrupole_state(geometry, stack((mv.x,)), stack((mv.y,)), np.array([freq * t_val]), 0.05, freq)
        for t_val in (0.0, dt_level)
    ]
    cw = coframe.CoframeWaves(geometry, cf_states, 0.0, dt_level)

    bonds, atoms_s3 = scenarios.crystals(scenarios.crystal_places()[:1])
    atoms_cf = coframe.ctx.include_from_algebra(atoms_s3.batch()).field()
    V_atoms, E_bonds, _, _ = bonds.n_elements
    rest_cf = coframe.round_steps(bonds, atoms_cf).antinorm()
    stiff_cf = mv.scalar(np.full((E_bonds, 1), freq ** 2 / 2)).field()
    damp_cf = mv.scalar(np.full((E_bonds, 1), 0.1)).field()
    at_rest_cf = (coframe.space_steps[0] * mv.scalar(np.zeros((V_atoms, 1)))).field()
    start_tets = pick_cf(atoms_cf.batch())

    times = np.array([0.0, dt_level])
    res_cf = list(coframe.massive(
        geometry, cw, bonds, rest_cf, stiff_cf, damp_cf, atoms_cf, at_rest_cf, start_tets, 0.0, 0.025, times,
    ))
    assert len(res_cf) == 2 and all(np.isfinite(s.batch().to_array()).all() for _, s in res_cf)

    eye_cf = coframe.ctx.include_from_algebra(scenarios.eye)
    rails = np.array([[0, 1, 2, 3]], dtype=np.int64)
    tiny_shape = (4, 6)
    img = next(coframe_render.coframe_waves_view(
        geometry, cw, eye_cf, np.array([times[-1]]), rails, bonds, times, iter(res_cf),
        render.wave_ghost_share, shape=tiny_shape,
    ))
    assert img.shape == (*tiny_shape, 3) and img.dtype == np.uint8
