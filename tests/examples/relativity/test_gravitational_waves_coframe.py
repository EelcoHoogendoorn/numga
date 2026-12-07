"""Fast coverage tests for 600-cell coframe gravity: Cartan identity, traceless quadrupole momentum, midpoint and
Yoshida stepping, coframe-native crystals (low-amplitude Regge agreement and lapse reparametrization), and GPU rendering."""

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


def test_initial_quadrupole_traceless_momentum(shared_600_cell):
    """Finite-amplitude quadrupole states with both strain and velocity keep `frame_momentum` traceless (`d_lapse == 0`)."""
    mv = coframe.mv
    geometry = shared_600_cell
    lam, wall, ricci0 = coframe.stable_cosmological, coframe.stable_wall, coframe.unit_sphere_ricci
    freq = coframe_scenarios.quadrupole_frequency

    standing = coframe.quadrupole_state(
        geometry, stack((mv.x,)), stack((mv.y,)), np.array([np.pi / 4]), 0.12, freq,
    )
    dust = numerical.scalar_value(coframe.lapse_balance(geometry, standing, lam, wall, ricci0))
    rate = coframe.rates(geometry, standing, lam, dust, wall, ricci0)
    assert rate.lapse.abs().batch().max() < 1e-12

    cell_topology, cell_vertices_s3 = scenarios.six_hundred_cell()
    turn_s3 = scenarios.circle_turn(cell_vertices_s3, scenarios.n_guardrail_sides)
    circling = coframe.ctx.include_from_algebra(turn_s3.log()).cast(coframe.SphereRate)
    modulated = coframe.modulated_quadrupole_state(
        geometry, stack((mv.x,)), stack((mv.y,)), np.array([np.pi / 4]), 0.10, 0.35, circling, freq,
    )
    dust_m = numerical.scalar_value(coframe.lapse_balance(geometry, modulated, lam, wall, ricci0))
    rate_m = coframe.rates(geometry, modulated, lam, dust_m, wall, ricci0)
    assert rate_m.lapse.abs().batch().max() < 1e-12


def test_round_sphere_quadrupole_step_and_render(shared_600_cell):
    """Round 600-cell curvature, quadrupole state, midpoint and Yoshida steps, and one exterior render."""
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
    stepped = coframe.midpoint_stepper(geometry, 1, 1)(modulated, 0.04, lam, dust, wall, ricci0)
    assert np.isfinite(float(coframe.hamiltonian(geometry, stepped, lam, dust, wall, ricci0).to_array()))
    yoshida = coframe.yoshida_stepper(geometry, 1, 2)(modulated, 0.04, lam, dust, wall, ricci0)
    assert np.isfinite(float(coframe.hamiltonian(geometry, yoshida, lam, dust, wall, ricci0).to_array()))

    pick = numerical.picking(cell_topology, cell_vertices_s3)
    decagon_bases_s3 = scenarios.decagon_bases(cell_vertices_s3, turn_s3.log())
    sphere_topology, sphere_points_s3 = scenarios.base_sphere()
    tetrahedra, places, directions = coframe_scenarios.fibre_samples(pick, sphere_points_s3, turn_s3)
    stretch, shift = next(coframe_scenarios.fibre_averages(geometry, tetrahedra, places, directions, iter([rest])))
    frame = next(coframe_render.dual_sphere_views(sphere_topology, sphere_points_s3, decagon_bases_s3, [(stretch, shift)]))
    assert frame.ndim == 3 and frame.shape[-1] == 3


def test_coframe_crystals_regge_limit_reparametrization_and_gpu_view(shared_600_cell):
    """Coframe-native crystals agree with linearized Regge in the low-amplitude limit, stay invariant under exact
    lapse/coordinate-time reparametrization, and render natively through the coframe 600-cell GPU ray tracer."""
    mv = coframe.mv
    geometry = shared_600_cell
    cell_topology, cell_vertices_s3 = scenarios.six_hundred_cell()
    pick_cf = numerical.sphere_picking(geometry.gradients)
    pick_s3 = numerical.picking(cell_topology, cell_vertices_s3)

    freq = coframe_scenarios.quadrupole_frequency
    period = coframe_scenarios.quadrupole_period
    small_swing = 1e-3
    dt_level = period / 24
    ts_level = np.arange(10) * dt_level

    # Low-amplitude sin-phase standing quadrupole so both integrators start cleanly at rest and rest lengths.
    cf_states = [
        coframe.quadrupole_state(
            geometry, stack((mv.x,)), stack((mv.y,)), np.array([np.pi / 2 - freq * t_val]), small_swing, freq,
        )
        for t_val in ts_level
    ]
    cw = coframe.CoframeWaves(geometry, cf_states, 0.0, dt_level)

    _, _, onto_waves = core.gravitational_waves(cell_topology, cell_vertices_s3)
    pattern = onto_waves(scenarios.squash(cell_topology, cell_vertices_s3, stack((core.mv.x,)), stack((core.mv.y,)))[0])
    space = core.Space(cell_topology, cell_vertices_s3)
    grads = core.simplex_gradients(cell_topology, cell_vertices_s3)
    frames = core.frame(cell_topology.incidence[3, 0].mean(axis=0) * cell_vertices_s3)
    sv_pat, _ = core.strain_field(cell_topology, space, grads, frames, pattern)
    scale_r = 2.0 / float((sv_pat(core.mv.x.dual()) & core.mv.x.dual()).batch().mean(axis=0).to_array())
    rw = core.Waves(
        cell_topology, cell_vertices_s3,
        [small_swing * scale_r * np.sin(freq * t_val) * pattern for t_val in ts_level],
        [small_swing * scale_r * freq * np.cos(freq * t_val) * pattern for t_val in ts_level],
        0.0, dt_level,
    )

    bonds, atoms_s3 = scenarios.crystals(scenarios.crystal_places())
    atoms_cf = coframe.ctx.include_from_algebra(atoms_s3.batch()).field()
    V_atoms, E_bonds, F_bonds, T_crystals = bonds.n_elements
    rest_cf = coframe.round_steps(bonds, atoms_cf).antinorm()
    rest_rg = core.round_steps(bonds, atoms_s3).norm()
    stiffnesses = freq ** 2 / 2 * scenarios.tunings
    dampings = scenarios.critical_share * np.sqrt(2 * stiffnesses)
    n_each = E_bonds // len(scenarios.tunings)
    stiff_cf = mv.scalar(np.repeat(stiffnesses, n_each)[:, None]).field()
    damp_cf = mv.scalar(np.repeat(dampings, n_each)[:, None]).field()
    at_rest_cf = (coframe.space_steps[0] * mv.scalar(np.zeros((V_atoms, 1)))).field()
    start_tets = pick_cf(atoms_cf.batch())

    times = np.linspace(0.05, 0.35, 4)
    res_cf = list(coframe.massive(
        geometry, cw, bonds, rest_cf, stiff_cf, damp_cf, atoms_cf, at_rest_cf, start_tets, 0.0, 0.01, times,
    ))
    res_rg = list(core.massive(
        pick_s3, rw, bonds, rest_rg,
        core.mv.scalar(np.repeat(stiffnesses, n_each)[:, None]).field(),
        core.mv.scalar(np.repeat(dampings, n_each)[:, None]).field(),
        atoms_s3, core.mv(core.Through, np.zeros((V_atoms, 3))).dual().field(),
        0.0, 0.01, times,
    ))
    strains_cf = np.array([s.batch().to_array().reshape(-1) for _, s in res_cf])
    strains_rg = np.array([s.batch().to_array().reshape(-1) for _, s in res_rg])
    assert np.abs(strains_cf - strains_rg).max() < 1e-2 * np.abs(strains_rg).max()

    # Exact coordinate-time / lapse reparametrization invariance: (dt, lapse, shift) -> (dt / c, c * lapse, c * shift).
    c = 2.3
    scaled_states = [
        st._replace(lapse=c * st.lapse, lapse_momentum=st.lapse_momentum / c, shift=c * st.shift)
        for st in cf_states
    ]
    cw_scaled = coframe.CoframeWaves(geometry, scaled_states, 0.0, dt_level / c)
    res_scaled = list(coframe.massive(
        geometry, cw_scaled, bonds, rest_cf, stiff_cf, damp_cf, atoms_cf, at_rest_cf, start_tets,
        0.0, 0.01 / c, times / c,
    ))
    for (p1, s1), (p2, s2) in zip(res_cf, res_scaled):
        assert (p1 - p2).antinorm().batch().max() < 1e-12
        assert (s1 - s2).abs().batch().max() < 1e-12

    # Native 600-cell GPU ray-traced interior frame in `x+ y+ z+ w+ t-`.
    eye_cf = coframe.ctx.include_from_algebra(scenarios.eye)
    rails = scenarios.guardrails(cell_vertices_s3, scenarios.n_guardrail_sides)
    img = next(coframe_render.coframe_waves_view(
        geometry, cw, eye_cf, np.array([times[-1]]), rails, bonds, times, iter(res_cf), render.wave_ghost_share,
    ))
    assert img.shape == (*render.inside_shape, 3) and img.dtype == np.uint8 and int(img.max()) > 0
