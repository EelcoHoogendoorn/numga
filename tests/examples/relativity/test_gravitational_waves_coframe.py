"""Fast coverage tests for 600-cell coframe gravity: Cartan identity, curvature, one midpoint step, and one render."""

from __future__ import annotations

import numpy as np
import pytest

from examples.relativity.gravitational_waves import coframe, coframe_render, coframe_scenarios, numerical, scenarios
from numga import stack

pytestmark = pytest.mark.memory(gb=3)


@pytest.fixture(scope="module")
def shared_600_cell():
    """Build the 600-cell coframe geometry once for all tests in this module."""
    return coframe_scenarios.six_hundred_cell()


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
        lowered_field + (coframe.SpacetimePlane ^ (lowered_field & coframe.SpacetimeStep)).trace(1, 2)
    )
    connection_step = inv_metric(connection & coframe.SpacetimeStep)

    basis = stack((mv.x, mv.y, mv.z, mv.t)).cast(coframe.SpacetimePlane).dual()
    u, v, w = basis[:, None, None], basis[None, :, None], basis[None, None, :]
    compat = (metric(connection_step(u, v)) & w) + (metric(v) & connection_step(u, w))
    structure = (metric(connection_step(u, v) - connection_step(v, u)) & w) + ((lowered_field(w) & u) & v)
    assert (compat.abs() < 1e-12).all() and (structure.abs() < 1e-12).all()


def test_round_sphere_quadrupole_step_and_render(shared_600_cell):
    """Round 600-cell curvature, quadrupole state, one midpoint step, and one rendered view."""
    mv = coframe.mv
    geometry = shared_600_cell
    rest = coframe.round_state(geometry)
    assert ((coframe.ricci_scalar(geometry, rest.coframe_steps, rest.lapse) - 6).abs() < 1e-9).all()

    cell_topology, cell_vertices_s3 = scenarios.six_hundred_cell()
    turn_s3 = scenarios.circle_turn(cell_vertices_s3, scenarios.n_guardrail_sides)
    circling = coframe.ctx.include_from_algebra(turn_s3.log()).cast(coframe.SphereRate)
    modulated = coframe.modulated_quadrupole_state(
        geometry, stack((mv.x,)), stack((mv.y,)), coframe_scenarios.standing_lags, 0.06, 0.3,
        circling, coframe_scenarios.quadrupole_frequency,
    )
    lam, wall, ricci0 = coframe.stable_cosmological, coframe.stable_wall, coframe.unit_sphere_ricci
    dust = numerical.scalar_value(coframe.lapse_balance(geometry, modulated, lam, wall, ricci0))
    advance = coframe.midpoint_stepper(geometry, 1, 1)
    stepped = advance(modulated, 0.04, lam, dust, wall, ricci0)
    assert np.isfinite(float(coframe.hamiltonian(geometry, stepped, lam, dust, wall, ricci0).to_array()))

    pick = numerical.picking(cell_topology, cell_vertices_s3)
    decagon_bases_s3 = scenarios.decagon_bases(cell_vertices_s3, turn_s3.log())
    sphere_topology, sphere_points_s3 = scenarios.base_sphere()
    tetrahedra, places, directions = coframe_scenarios.fibre_samples(pick, sphere_points_s3, turn_s3)
    stretch, shift = next(coframe_scenarios.fibre_averages(geometry, tetrahedra, places, directions, iter([rest])))
    frame = next(coframe_render.dual_sphere_views(sphere_topology, sphere_points_s3, decagon_bases_s3, [(stretch, shift)]))
    assert frame.ndim == 3 and frame.shape[-1] == 3
