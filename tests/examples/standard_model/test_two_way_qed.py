"""Fast coverage tests for two-way QED on 2D/3D simplicial domains and a planar cubical torus."""

from __future__ import annotations

import numpy as np

from examples.standard_model.two_way_qed import core, planar, planar_render, planar_scenarios, render, scenarios
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical


def test_unified_6d_algebra_and_midpoint_step():
    """Coboundary nilpotency, gauge invariance, one midpoint electron step, and 3D transverse projection."""
    dom2 = scenarios.disk_domain(radius=4.0, n_divisions=3)
    mx2 = core.maxwell_operators(dom2)
    V2, E2, _ = dom2.n_elements
    assert len(dom2.topology.coboundary * dom2.topology.coboundary) == 0

    rng = np.random.default_rng(19)
    phi_int = core.mv.scalar(rng.standard_normal((len(dom2.topology.interior[0]), 1))).field()
    assert mx2.magnetic_stiffness(mx2.d0_interior(phi_int)).antinorm().batch().max() < 1e-11

    a_edge = core.mv.scalar(rng.standard_normal((E2, 1)) * 0.25).field()
    phi_v = core.mv.scalar(rng.standard_normal((V2, 1)) * 0.20).field()
    phi_chain = dom2.topology.vertex_average(MultiChain(phi_v))
    quarter = core.quarter_turn >> core.phase_direction
    make_chain = lambda: MultiChain(*(
        (core.phase_direction * rng.standard_normal(c) + quarter * rng.standard_normal(c)).field()
        for c in dom2.n_elements
    ))
    electron_a, electron_b = make_chain(), make_chain()
    ops = core.electron_operators(dom2, a_edge, -1.6, 1.8)
    _ = core.electron_noether_current(dom2, ops, 2.0 * electron_a, electron_b, -1.6)
    _ = core.electron_energy(ops, phi_chain, electron_a, electron_b, -1.6)
    a1, b1, _ = core.midpoint_electron_step(dom2, ops, phi_chain, electron_a, electron_b, -1.6, 0.04, 2)
    assert np.isfinite(float(core.electron_norm_squared(ops, a1, b1).to_array()))

    dom3 = scenarios.graded_ball_domain(radius=6.0, levels=1, n_layers=2, radial_power=1.3)
    mx3 = core.maxwell_operators(dom3)
    pi_rand = core.mv.scalar(rng.standard_normal((len(dom3.topology.interior[1]), 1))).field().dual()
    pi_trans = core.project_transverse_momentum(mx3, pi_rand)
    assert (mx3.d0_interior.adjugate()(pi_trans)).antinorm().batch().max() < 1e-11


def test_radiative_moller_helium_steps_and_render_smoke():
    """Minimal-size radiative decay, Moller scattering, 3D helium screening, and one GPU frame each."""
    rad = scenarios.run_radiative_decay(
        n_frames_open=2, n_substeps_open=1, n_frames_closed=2, n_substeps_closed=1, n_divisions=8,
    )
    sc = scenarios.run_moller_scattering(n_frames=2, n_substeps=1, n_rings=4)
    he = scenarios.run_helium_screening_and_dynamics(n_frames=2, n_substeps=1, n_layers=3, n_hartree_iters=2)

    assert np.isfinite(float(sc.gauss_repel.max().to_array())) and np.isfinite(float(he.gauss_coupled.max().to_array()))
    rgb_he = next(render.render_helium_frames(
        he.domain, he.coupled_frames[:1], he.uncoupled_frames[:1], out_shape=(24, 24), samples_per_side=1,
    ))
    rgb_rad = next(render.render_radiative_decay_frames(
        rad.domain, rad.two_way_frames[:1], rad.one_way_frames[:1], scenarios.rad_sponge_radius, n_pixels=24,
    ))
    rgb_sc = next(render.render_moller_scattering_frames(
        sc.domain, sc.repel_frames[:1], sc.attract_frames[:1], scenarios.scat_impact_half, n_pixels=24,
    ))
    assert rgb_he.dtype == np.uint8 and rgb_rad.dtype == np.uint8 and rgb_sc.dtype == np.uint8


def test_planar_cubical_two_electrons_step_and_draw():
    """One coupled `MultiChain` step on a small periodic `Cubical` torus plus one frame."""
    cubical = Cubical.torus((6, 4))
    _, E, _ = cubical.n_elements
    positions = planar_scenarios.torus_positions(cubical, planar_scenarios.spacing)
    first, second, _ = planar_scenarios.two_electrons(cubical, planar_scenarios.spacing)
    density = planar.charge_density(cubical, planar_scenarios.spacing, first, second, planar_scenarios.charges)
    potential = planar.mv.scalar(np.zeros((len(planar_scenarios.charges), E, 1))).field()
    electric = planar.initial_electric(cubical, planar_scenarios.spacing, density)

    start = (first, second, potential, electric)
    states = list(planar.coupled_states(
        cubical, planar_scenarios.spacing, planar_scenarios.mass, planar_scenarios.charges,
        start, planar_scenarios.step, 1, 2,
    ))
    _ = planar.total_energy(cubical, planar_scenarios.spacing, planar_scenarios.mass, planar_scenarios.charges, states[-1])
    drawn = [stack((planar.vertex_densities(cubical, st[0]), planar.vertex_densities(cubical, st[1])), axis=1) for st in states[:1]]
    assert next(planar_render.electron_frames(cubical, positions, drawn)).ndim == 3
