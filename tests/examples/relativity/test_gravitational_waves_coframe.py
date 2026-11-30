"""Coverage tests verify round three-sphere curvature, static cosmological equilibria, Cartan's connection identity,
quadrupole volume conservation, local symplectic midpoint stepping, and coframe rendering on the 600-cell."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.relativity.gravitational_waves import coframe, coframe_render, coframe_scenarios, core, numerical, scenarios
from numga import stack

pytestmark = pytest.mark.memory(gb=3)


def test_round_sphere_curvature_and_static_equilibria():
    """The unperturbed 600-cell yields constant Ricci scalar six on every tetrahedron and sits at exact zero rate
    for both Einstein's static dust universe and the stable domain-wall closed sphere."""
    geometry = coframe_scenarios.six_hundred_cell()
    rest = coframe.round_state(geometry)
    ricci = coframe.ricci_scalar(geometry, rest.coframe_steps, rest.lapse)      # [T] Scalar+
    assert ((ricci - 6).abs() < 1e-11).all()

    dust_rates = coframe.rates(
        geometry, rest, coframe.static_cosmological, coframe.static_dust, 0.0, coframe.unit_sphere_ricci,
    )
    wall_rates = coframe.rates(
        geometry, rest, coframe.stable_cosmological, 0.0, coframe.stable_wall, coframe.unit_sphere_ricci,
    )
    assert coframe_scenarios.state_max_norm(dust_rates) < 1e-11
    assert coframe_scenarios.state_max_norm(wall_rates) < 1e-11


def test_cartan_connection_structure_identity():
    """The one-line algebraic Levi-Civita connection constructed from a general coframe exterior derivative satisfies
    both metric compatibility and Cartan's first structure equation."""
    mv = coframe.mv
    steps = coframe.space_steps + stack((
        0.12 * mv.y.dual(),
        0.08 * mv.z.dual(),
        -0.06 * mv.x.dual(),
    )).cast(coframe.SpaceStep)                                                  # [3] SpaceStep-
    lapse = mv.scalar([1.15])                                                   # [] Scalar+
    cf = coframe.coframe_map(steps, lapse)                                      # [] SpacetimeStep- <- SpacetimeStep-
    _, _, metric, inv_metric = coframe.spacetime_metric(cf, lapse)
    d_coframe = coframe.background_curl(cf.adjugate()) + (
        (0.15 * mv.xy - 0.09 * mv.zt) * (coframe.SpacetimePlane & mv.x.dual())
        + (0.11 * mv.yz + 0.07 * mv.xt) * (coframe.SpacetimePlane & mv.y.dual())
    )                                                                           # [] SpacetimeBivector+ <- SpacetimePlane+

    field = d_coframe(cf.inverse().adjugate())                                  # [] SpacetimeBivector+ <- SpacetimePlane+
    lowered_field = field(metric(coframe.SpacetimeStep))                        # [] SpacetimeBivector+ <- SpacetimeStep-
    connection = 0.5 * (
        lowered_field + (coframe.SpacetimePlane ^ (lowered_field & coframe.SpacetimeStep)).trace(1, 2)
    )                                                                           # [] SpacetimeBivector+ <- SpacetimeStep-
    connection_step = inv_metric(connection & coframe.SpacetimeStep)            # [] SpacetimeStep- <- (SpacetimeStep-, SpacetimeStep-)

    basis = stack((mv.x, mv.y, mv.z, mv.t)).cast(coframe.SpacetimePlane).dual()   # [4] SpacetimeStep-
    u, v, w = basis[:, None, None], basis[None, :, None], basis[None, None, :]
    # Metric compatibility: `g(Gamma(u, v), w) + g(v, Gamma(u, w)) == 0`.
    compat = (metric(connection_step(u, v)) & w) + (metric(v) & connection_step(u, w))   # [4, 4, 4] Scalar+
    assert (compat.abs() < 1e-13).all()
    # Cartan first structure identity: antisymmetric part of `connection_step` matches `-lowered_field`.
    structure = (metric(connection_step(u, v) - connection_step(v, u)) & w) + ((lowered_field(w) & u) & v)
    assert (structure.abs() < 1e-13).all()


def test_quadrupole_wave_and_local_symplectic_midpoint_step():
    """The volume-preserving quadrupole state keeps unit volume, has positive wave energy balanced by `lapse_balance`,
    and steps reversibly under the local symplectic midpoint advancer."""
    mv = coframe.mv
    geometry = coframe_scenarios.six_hundred_cell()
    _, cell_vertices_s3 = scenarios.six_hundred_cell()
    turn_s3 = scenarios.circle_turn(cell_vertices_s3, scenarios.n_guardrail_sides)
    circling = coframe.ctx.include_from_algebra(turn_s3.log()).cast(coframe.SphereRate)   # [] SphereRate+

    stretched = stack((mv.x,))                                                  # [1] SpacePlane+
    squeezed = stack((mv.y,))                                                   # [1] SpacePlane+
    standing = coframe.quadrupole_state(
        geometry, stretched, squeezed, coframe_scenarios.standing_lags, 0.08, coframe_scenarios.quadrupole_frequency,
    )
    assert (coframe.state_volume(geometry, standing) - 1).abs() < 1e-12

    modulated = coframe.modulated_quadrupole_state(
        geometry, stretched, squeezed, coframe_scenarios.standing_lags, 0.06, 0.3,
        circling, coframe_scenarios.quadrupole_frequency,
    )
    lam, wall, ricci = coframe.stable_cosmological, coframe.stable_wall, coframe.unit_sphere_ricci
    dust_scalar = coframe.lapse_balance(geometry, modulated, lam, wall, ricci)  # [] Scalar+
    assert dust_scalar < 0
    dust = numerical.scalar_value(dust_scalar)

    advance = coframe.midpoint_stepper(geometry, 1, 6)
    step_dt = 0.04
    back = advance(advance(modulated, step_dt, lam, dust, wall, ricci), -step_dt, lam, dust, wall, ricci)
    assert coframe_scenarios.max_state_difference(back, modulated) < 1e-8

    states = list(coframe.evolve(advance, modulated, step_dt, 3, lam, dust, wall, ricci))
    energies = stack([coframe.hamiltonian(geometry, st, lam, dust, wall, ricci) for st in states])   # [3] Scalar+
    wave_energy = dust_scalar.abs() * geometry.tet_volumes.sum(axis=0)          # [] Scalar+
    assert ((energies - energies[0]).abs() < 1e-2 * wave_energy).all()


def test_coframe_render_views_and_charts():
    """Single-frame locked Hopf base-sphere views, cosmology views, interior wave table, and shared charts render
    cleanly without saving to disk."""
    geometry = coframe_scenarios.six_hundred_cell()
    cell_topology, cell_vertices_s3 = scenarios.six_hundred_cell()
    pick = numerical.picking(cell_topology, cell_vertices_s3)
    turn_s3 = scenarios.circle_turn(cell_vertices_s3, scenarios.n_guardrail_sides)
    decagon_bases_s3 = scenarios.decagon_bases(cell_vertices_s3, turn_s3.log())
    sphere_topology, sphere_points_s3 = scenarios.base_sphere()
    tetrahedra, places, directions = coframe_scenarios.fibre_samples(pick, sphere_points_s3, turn_s3)

    rest = coframe.round_state(geometry)
    stretch, shift = next(coframe_scenarios.fibre_averages(geometry, tetrahedra, places, directions, iter([rest])))
    dual_frame = next(coframe_render.dual_sphere_views(
        sphere_topology, sphere_points_s3, decagon_bases_s3, [(stretch, shift)],
    ))
    assert dual_frame.ndim == 3 and dual_frame.shape[-1] == 3

    vol = coframe.state_volume(geometry, rest)                                  # [] Scalar+
    cosmo_frame = next(coframe_render.cosmology_views(
        sphere_topology, sphere_points_s3, decagon_bases_s3, [(stretch, vol, stretch, vol)],
    ))
    assert cosmo_frame.shape == dual_frame.shape

    waves_table = coframe_render.coframe_waves_table(cell_topology, cell_vertices_s3, [rest, rest], 0.0, 0.1)
    assert waves_table.strains.shape[0] == 2

    times = np.array([0.0, 0.5, 1.0])
    zeros_cf = coframe.mv.scalar(np.zeros((3, 1)))                              # [3] Scalar+
    zeros_s3 = core.mv.scalar(np.zeros((3, 1)))                                 # [3] Scalar+
    plt.close(coframe_render.comparison_figure(times, zeros_cf, zeros_s3, zeros_cf, zeros_cf))

    pass_counts = np.array([1, 2, 4])
    errs = coframe.mv.scalar(np.array([[1e-3], [1e-5], [1e-8]]))                # [3] Scalar+
    plt.close(coframe_render.fp_convergence_figure(pass_counts, errs, errs))
