"""Algebraic, spacetime, and qualitative nuclear-physics tests for eight-dimensional Skyrmions and
coupled DDGA Skyrme-Maxwell dynamics on the closed three-sphere."""

from __future__ import annotations

import gc

import jax
import numpy as np
import pytest

from numga import stack
from numga.backend.jax import derivative
from examples.standard_model.nuclear_skyrmions import core, gauged, plumbing, scenarios
from examples.standard_model.nuclear_skyrmions.numerics import equilibrium_profile

pytestmark = pytest.mark.memory(gb=2)

mv = core.mv


def reflect(mirror, value):
    """Normalized reflection `(m >> x) / (m * m.reverse())` covers both spacelike and timelike mirrors."""
    return (mirror >> value) / (mirror * mirror.reverse())


def norm_diff(first, second) -> float:
    diff = first - second
    return float(np.sqrt(np.max(np.abs(diff.scalar_norm_squared().to_array()))))


def test_core_variational_identities_and_degree():
    """Inertia matches kinetic-energy derivative, force matches Lagrangian derivative, degree counts winding,
    incoming rate differentiates the displaced hedgehog, and undamped dynamics conserves energy."""
    topology, vertices = plumbing.spherical_universe(mv, core.Plane)
    radius, pion_mass = 2.0, 0.7
    coframe, volumes, _, radial_scales = core.tetrahedra(topology, vertices, radius)
    field = scenarios.conformal_hedgehog(vertices, 1.5)
    rng = np.random.default_rng(12)
    planes = stack((mv.de, mv.ea, mv.ad))
    rate = (planes * rng.normal(size=(topology.n_vertices, 3))).sum(axis=-1).field()
    variation = (planes * rng.normal(size=(topology.n_vertices, 3))).sum(axis=-1).field()

    mass = core.inertia(topology, coframe, volumes, radius, field)
    momentum = mass(rate)
    kinetic = core.kinetic_energy(topology, coframe, volumes, radius, field, rate)
    np.testing.assert_allclose(kinetic.to_array(), ((rate & momentum).sites.sum() / 2).to_array(), rtol=1e-8)
    measured_kinetic = derivative(lambda value: core.kinetic_energy(topology, coframe, volumes, radius, field, value))(rate)(variation)
    np.testing.assert_allclose(measured_kinetic.to_array(), (variation & momentum).sites.sum().to_array(), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose((mass.batch().solve(momentum.batch()).field() - rate).norm().to_array(), 0.0, atol=1e-8)

    turn = (planes * rng.normal(size=(topology.n_vertices, 3))).sum(axis=-1).field()
    measured_lagrangian = derivative(
        lambda value: core.kinetic_energy(topology, coframe, volumes, radius, value, rate)
        - core.potential_energy(topology, coframe, volumes, radial_scales, radius, pion_mass, value)
    )(field)(turn * field)
    torque = core.force(topology, coframe, volumes, radial_scales, radius, pion_mass, field, rate)
    np.testing.assert_allclose(measured_lagrangian.to_array(), (turn & torque).sites.sum().to_array(), rtol=1e-8, atol=1e-8)

    # Exact degree and uniform baryon density on the identity map S^3 -> S^3.
    identity_field = core.rotor_of(vertices)
    degree = core.winding(topology, identity_field, scenarios.target)
    inverse_degree = core.winding(topology, identity_field.reverse(), scenarios.target)
    assert abs(float(degree.to_array())) == 1
    np.testing.assert_allclose((degree + inverse_degree).to_array(), 0.0)
    density = core.baryon_density(topology, coframe, vertices, radius, identity_field) & mv.xyzw.dual()
    np.testing.assert_allclose(density.to_array(), (degree / (2 * np.pi ** 2 * radius ** 3)).to_array(), rtol=1e-8)

    # Displaced hedgehog rate matches exact derivative.
    nodes, angles, slopes = equilibrium_profile(core.radial_equation, core.ga, 3.0, 0.7, 128, 0.002)
    point = (mv.xw * 0.31 + mv.yw * 0.12).exp() >> core.origin
    velocity = point.commutator(mv.yw)
    hedgehog = core.nucleon(point, 3.0, nodes, angles, slopes)
    measured_rate = derivative(lambda place: core.nucleon(place, 3.0, nodes, angles, slopes))(point)(velocity)
    expected_rate = core.nucleon_rate(point, velocity, 3.0, nodes, angles, slopes) * hedgehog
    np.testing.assert_allclose((measured_rate - expected_rate).norm().to_array(), 0.0, atol=1e-8)

    # Undamped dynamics conserves total energy.
    initial_rate = mv.de * (mv.y & vertices) * 0.2 + mv.ea * 0.1
    initial_momentum = core.inertia(topology, coframe, volumes, radius, field)(initial_rate)
    energies = []
    for step_field, step_momentum in core.dynamics(topology, coframe, volumes, radial_scales, radius, pion_mass, field, initial_momentum, 0.025, 2, 5):
        step_rate = core.inertia(topology, coframe, volumes, radius, step_field).batch().solve(step_momentum.batch()).field()
        energies.append(
            core.potential_energy(topology, coframe, volumes, radial_scales, radius, pion_mass, step_field)
            + (step_rate & step_momentum).sites.sum() / 2
        )
    energies_array = stack(energies).to_array()
    assert np.max(np.abs(energies_array / energies_array[0] - 1.0)) < 1e-3
    jax.clear_caches()
    gc.collect()


def test_faddeev_bound_binding_curve_and_multipole_symmetries():
    """Relaxed light nuclei B = 1, 2, 3, 4 satisfy E(B) > 12 pi^2 B, bind strictly tighter down to hollow
    cubic ^4He, and exhibit distinct rotation-invariant multipole symmetry fingerprints."""
    (
        topology, vertices, _, _, _,
        fields, _, epb, windings, moments,
    ) = scenarios.relax_light_nuclei()
    epb_array = epb.to_array()
    windings_array = windings.to_array()

    # Faddeev-Bogomolny lower bound, exact integer windings, and strict binding drop to alpha particle ^4He.
    assert np.all(epb_array > 1.0)
    assert epb_array[3] < epb_array[2] < epb_array[1] < epb_array[0]
    assert np.all(np.abs(windings_array) == scenarios.nuclei_baryons)

    # B = 1 solid sphere vs B = 2 oblate torus vs B = 3 tetrahedral octupole vs B = 4 hollow cubic hexadecapole.
    hollow = [float(moment[1].to_array()) for moment in moments]
    quad_anisotropy = [float((moment[0][-1] - moment[0][0]).to_array() / moment[0].sum().to_array()) for moment in moments]
    octupole = [float(moment[2].to_array()) for moment in moments]
    hexadecapole = [float(moment[3].to_array()) for moment in moments]

    assert hollow[0] > 0.7 and hollow[2] < 0.2 and hollow[3] < 0.2
    assert quad_anisotropy[1] > 0.12 and quad_anisotropy[1] > 2 * quad_anisotropy[3]
    assert octupole[2] > 0.08 and octupole[2] > 3 * max(octupole[0], octupole[1], octupole[3])
    assert hexadecapole[3] > 0.05 and hexadecapole[3] > 2 * hexadecapole[0]

    # Reuse the relaxed B = 1 and B = 4 nuclei to verify Gell-Mann-Nishijima Q = I_3 + B/2, mirrors, Gauss, and Coulomb.
    charges, gauss_residuals, unit_coulomb = scenarios.charged_nuclei_benchmark(topology, vertices, fields)
    proton_charge, neutron_charge, alpha_charge, mirror_charge = (float(value.to_array()) for value in charges)
    assert abs(proton_charge - 1.0) < 0.03
    assert abs(neutron_charge) < 0.03
    assert abs(alpha_charge - 2.0) < 0.05
    assert abs(mirror_charge) < 0.03
    assert float(gauss_residuals.max().to_array()) < 1e-13

    # Coulomb energy grows monotonically with alpha_em and is much larger for charged p and ^4He than neutral n.
    coulomb_proton = 4 * np.pi * scenarios.alpha_values * float(unit_coulomb[0].to_array())
    coulomb_neutron = 4 * np.pi * scenarios.alpha_values * float(unit_coulomb[1].to_array())
    coulomb_alpha = 4 * np.pi * scenarios.alpha_values * float(unit_coulomb[2].to_array())
    assert coulomb_proton[-1] > coulomb_proton[1] > coulomb_proton[0] == 0.0
    assert coulomb_alpha[-1] > coulomb_alpha[1] > coulomb_alpha[0] == 0.0
    assert coulomb_proton[-1] > 4 * coulomb_neutron[-1]
    jax.clear_caches()
    gc.collect()


def test_attractive_vs_repulsive_two_nucleon_channels():
    """Un-twisted nucleons repel and separate while a perpendicular pi-twist pulls them together and lowers
    static potential energy while conserving winding B = 2 in both channels."""
    topology, vertices, coframe, volumes, _, radial_scales, (rep_field, rep_mom), (att_field, att_mom) = scenarios.channel_initial_states()
    sep_rep_0 = float(core.two_nucleon_separation(topology, coframe, vertices, volumes, scenarios.channel_radius, mv.y, rep_field).to_array())
    sep_att_0 = float(core.two_nucleon_separation(topology, coframe, vertices, volumes, scenarios.channel_radius, mv.y, att_field).to_array())
    pot_att_0 = float(core.potential_energy(topology, coframe, volumes, radial_scales, scenarios.channel_radius, scenarios.channel_pion_mass, att_field).to_array())

    seps_rep, seps_att, pots_att = [sep_rep_0], [sep_att_0], [pot_att_0]
    for _ in range(24):
        rep_field, rep_mom = core.advance(topology, coframe, volumes, radial_scales, scenarios.channel_radius, scenarios.channel_pion_mass, rep_field, rep_mom, 0.065, 2)
        att_field, att_mom = core.advance(topology, coframe, volumes, radial_scales, scenarios.channel_radius, scenarios.channel_pion_mass, att_field, att_mom, 0.065, 2)
        seps_rep.append(float(core.two_nucleon_separation(topology, coframe, vertices, volumes, scenarios.channel_radius, mv.y, rep_field).to_array()))
        seps_att.append(float(core.two_nucleon_separation(topology, coframe, vertices, volumes, scenarios.channel_radius, mv.y, att_field).to_array()))
        pots_att.append(float(core.potential_energy(topology, coframe, volumes, radial_scales, scenarios.channel_radius, scenarios.channel_pion_mass, att_field).to_array()))

    assert seps_rep[-1] > sep_rep_0 + 0.15
    assert min(seps_att) < sep_att_0 - 0.08
    assert min(pots_att) < pot_att_0 - 10.0
    assert abs(float(core.winding(topology, rep_field, scenarios.target).to_array())) == 2
    assert abs(float(core.winding(topology, att_field, scenarios.target).to_array())) == 2
    jax.clear_caches()
    gc.collect()


def test_spacetime_maxwell_gauge_lorentz_mirrors_and_emission():
    """DDGA Maxwell identities, finite vertex U(1) gauge invariance, mirror and Lorentz covariance of the
    stress-energy duality map, minimal-U(1) Gauss conservation, and Q = I_3 + B/2 live photon emission all hold."""
    topology, vertices = plumbing.spherical_universe(mv, core.Plane)
    radius, pion_mass = 1.9, 0.55
    geometry = gauged.maxwell_operators(topology, vertices, radius, mv.t)
    V, E, F, T = topology.n_elements
    rng = np.random.default_rng(202)

    # Exact DDGA Maxwell identities: zero-sum tangent coframe, curl(grad) == 0, div(K_B) == 0, exact Gauss solve.
    np.testing.assert_allclose(geometry.tangent_coframe.sum(axis=0).norm().to_array(), 0.0, atol=1e-14)
    chi = (mv.scalar() * rng.normal(size=(V,))).field()
    pure_gauge = topology.d[0] * chi
    np.testing.assert_allclose(geometry.magnetic_map(pure_gauge).scalar_norm_squared().to_array(), 0.0, atol=1e-26)
    random_potential = (mv.scalar() * (rng.normal(size=(E,)) * 0.25)).field()
    np.testing.assert_allclose((topology.d[0].adjugate() * geometry.magnetic_stiffness(random_potential)).dual_inverse().to_array(), 0.0, atol=1e-12)
    uniform_potential = gauged.magnetic_potential(vertices, radius, mv.xy)
    assert norm_diff(gauged.magnetic_potential(reflect(mv.x, vertices), radius, reflect(mv.x, mv.xy)), reflect(mv.x, uniform_potential)) < 1e-14

    rho = rng.normal(size=(V,))
    rho -= rho.mean()
    charge_density = (mv.scalar().dual() * rho).field()
    for lumped in (False, True):
        _, electric_momentum, electric_edge = gauged.solve_gauss_initial(geometry, charge_density, lumped, 180)
        residual = gauged.gauss_residual(geometry, electric_momentum, charge_density)
        np.testing.assert_allclose(residual.dual_inverse().to_array(), 0.0, atol=1e-12)
        np.testing.assert_allclose(geometry.magnetic_map(electric_edge).scalar_norm_squared().to_array(), 0.0, atol=1e-24)

    # Exact finite vertex U(1) gauge invariance and reflection covariance (mv.x, mv.a, mv.t).
    charge = 0.85 * mv.ad
    chiral_coupling = 1.1 * core.chiral_unit
    field = scenarios.conformal_hedgehog(vertices, 1.45)
    planes = stack((mv.de, mv.ea, mv.ad))
    rate = (planes * rng.normal(size=(V, 3)) * 0.25).sum(axis=-1).field()
    gauge_rotor = (chi * charge).exp()
    shifted_potential = random_potential + pure_gauge
    np.testing.assert_allclose(
        gauged.skyrme_potential_energy(geometry, pion_mass, gauge_rotor >> field, shifted_potential, charge).to_array(),
        gauged.skyrme_potential_energy(geometry, pion_mass, field, random_potential, charge).to_array(),
        rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_allclose(
        gauged.skyrme_kinetic_energy(geometry, gauge_rotor >> field, gauge_rotor >> rate, shifted_potential, charge).to_array(),
        gauged.skyrme_kinetic_energy(geometry, field, rate, random_potential, charge).to_array(),
        rtol=1e-12, atol=1e-12,
    )

    random_electric = (mv.scalar() * (rng.normal(size=(E,)) * 0.2)).field()
    vertex_potential = (mv.scalar() * (rng.normal(size=(V,)) * 0.3)).field()
    electromagnetic = geometry.electric_map(random_electric) + geometry.magnetic_map(random_potential)
    maxwell_lagrangian = gauged.maxwell_lagrangian_density(electromagnetic)
    baryon_charge = gauged.spherical_baryon_charge(geometry, field, chiral_coupling, mv.t)
    cw_action = gauged.spacetime_cw_action(geometry, field, rate, vertex_potential, random_potential, chiral_coupling, mv.t)
    field_local = (3.0 * mv.xt - 1.2 * mv.yt) + (2.0 * mv.xy + 0.7 * mv.yz)
    stress_local = gauged.maxwell_stress_energy(field_local)
    np.testing.assert_allclose((stress_local.adjugate() - stress_local).kernel, 0.0, atol=1e-14)
    np.testing.assert_allclose((mv.t & stress_local(mv.t)).to_array(), 7.465, rtol=1e-12)

    for mirror in (mv.x, mv.a, mv.t):
        mirrored_vertices = reflect(mirror, vertices)
        mirrored_time = reflect(mirror, mv.t)
        mirrored_geometry = gauged.maxwell_operators(topology, mirrored_vertices, radius, mirrored_time)
        mirrored_field = mirrored_geometry.electric_map(reflect(mirror, random_electric)) + mirrored_geometry.magnetic_map(reflect(mirror, random_potential))
        assert norm_diff(mirrored_field, reflect(mirror, electromagnetic)) < 1e-12
        assert norm_diff(gauged.maxwell_lagrangian_density(mirrored_field), reflect(mirror, maxwell_lagrangian)) < 1e-12
        assert norm_diff(
            gauged.maxwell_stress_energy(reflect(mirror, field_local))(reflect(mirror, mv.t)),
            reflect(mirror, stress_local(mv.t)),
        ) < 1e-12
        assert norm_diff(
            gauged.spherical_baryon_charge(mirrored_geometry, reflect(mirror, field), reflect(mirror, chiral_coupling), mirrored_time),
            reflect(mirror, baryon_charge),
        ) < 1e-12
        assert norm_diff(
            gauged.spacetime_cw_action(
                mirrored_geometry, reflect(mirror, field), reflect(mirror, rate),
                reflect(mirror, vertex_potential), reflect(mirror, random_potential), reflect(mirror, chiral_coupling), mirrored_time,
            ),
            reflect(mirror, cw_action),
        ) < 1e-12

    # Lorentz boost invariance of Maxwell `field = electric + magnetic` and covariance of the stress-energy duality map.
    boost = (mv.xt * (0.55 / 2)).exp()
    field_boosted = boost >> field_local
    np.testing.assert_allclose(
        gauged.maxwell_lagrangian_density(field_boosted).to_array(),
        gauged.maxwell_lagrangian_density(field_local).to_array(),
        rtol=1e-13, atol=1e-13,
    )
    assert norm_diff(
        gauged.maxwell_stress_energy(field_boosted)(boost >> mv.t),
        boost >> stress_local(mv.t),
    ) < 1e-12

    # Minimal U(1) live Gauss conservation without per-step Poisson solves + full Q = I_3 + B/2 live photon emission.
    del mirrored_geometry
    jax.clear_caches()
    gc.collect()
    zero_potential = (mv.scalar() * np.zeros(E)).field()
    rate_spin = mv.ad * (mv.y & vertices) * 0.45 + mv.de * (mv.x & vertices) * 0.25
    zero_chiral = 0.0 * core.chiral_unit
    charge_u1 = 1.0 * mv.ad
    initial_momentum = gauged.skyrme_inertia(geometry, field, zero_potential, charge_u1)(rate_spin)
    step_coupled = jax.jit(
        lambda cur_f, cur_p, cur_a, cur_pi, ch: gauged.advance_coupled(
            geometry, pion_mass, cur_f, cur_p, cur_a, cur_pi, 0.015, 4, charge_u1, ch, mv.t, True, scenarios.n_cg_iterations,
        )
    )
    rho_min_0 = gauged.total_charge_density(geometry, field, initial_momentum, charge_u1, zero_chiral, mv.t)
    _, pi_min_0, _ = gauged.solve_gauss_initial(geometry, rho_min_0, True, 150)
    h_min_0 = sum(float(value.to_array()) for value in gauged.total_energy(geometry, pion_mass, field, initial_momentum, zero_potential, pi_min_0, charge_u1, zero_chiral, mv.t, True, scenarios.n_cg_iterations))
    field_m, mom_m, pot_m, pi_m = step_coupled(field, initial_momentum, zero_potential, pi_min_0, zero_chiral)
    rho_m = gauged.total_charge_density(geometry, field_m, mom_m, charge_u1, zero_chiral, mv.t)
    gauss_drift = float(gauged.gauss_residual(geometry, pi_m, rho_m - rho_min_0.sites.mean()).dual_inverse().abs().batch().max().to_array())
    ek, ep, ee, eb = (float(value.to_array()) for value in gauged.total_energy(geometry, pion_mass, field_m, mom_m, pot_m, pi_m, charge_u1, zero_chiral, mv.t, True, scenarios.n_cg_iterations))
    assert gauss_drift < 2e-6
    assert abs((ek + ep + ee + eb) / h_min_0 - 1.0) < 5e-4
    assert float((field_m.scalar_norm_squared() - 1.0).abs().batch().max().to_array()) < 1e-13
    assert eb > 1e-4

    # Full physical Q = I_3 + B/2 live coupled step conserves total energy and emits magnetic field.
    chiral_u1 = 1.0 * core.chiral_unit
    rho_full_0 = gauged.total_charge_density(geometry, field, initial_momentum, charge_u1, chiral_u1, mv.t)
    _, pi_full_0, _ = gauged.solve_gauss_initial(geometry, rho_full_0, True, 150)
    h_full_0 = sum(float(value.to_array()) for value in gauged.total_energy(geometry, pion_mass, field, initial_momentum, zero_potential, pi_full_0, charge_u1, chiral_u1, mv.t, True, scenarios.n_cg_iterations))
    field_f, mom_f, pot_f, pi_f = step_coupled(field, initial_momentum, zero_potential, pi_full_0, chiral_u1)
    ek_f, ep_f, ee_f, eb_f = (float(value.to_array()) for value in gauged.total_energy(geometry, pion_mass, field_f, mom_f, pot_f, pi_f, charge_u1, chiral_u1, mv.t, True, scenarios.n_cg_iterations))
    assert abs((ek_f + ep_f + ee_f + eb_f) / h_full_0 - 1.0) < 5e-4
    assert eb_f > 1e-4
    jax.clear_caches()
    gc.collect()


def test_volume_renderers_produce_finite_frames():
    """Both the Skyrmion and coupled spacetime Maxwell volume shaders render finite, non-constant frames."""
    from examples.standard_model.nuclear_skyrmions import render

    topology, vertices = plumbing.spherical_universe(mv, core.Plane)
    geometry = gauged.maxwell_operators(topology, vertices, 1.9, mv.t)
    field = scenarios.conformal_hedgehog(vertices, 1.8)
    density = core.baryon_density(topology, geometry.coframe, vertices, 1.9, field)
    pixels = next(render.animate(
        topology, geometry.coframe, geometry.volumes, geometry.cells, 1.6, np.radians(130),
        ((field, density),), out_shape=(64, 64),
    ))
    assert pixels.shape == (64, 64, 3) and np.all(np.isfinite(pixels)) and np.ptp(pixels) > 0

    V, E, F, T = topology.n_elements
    edge_potential = (mv.scalar() * np.linspace(-0.2, 0.2, E)).field()
    electric_momentum = (mv.scalar().dual() * np.linspace(0.1, 0.4, E)).field()
    electric_density, magnetic_density = gauged.electric_magnetic_densities(geometry, edge_potential, electric_momentum, True, scenarios.n_cg_iterations)
    skyrme_density = core.energy_density(topology, geometry.coframe, geometry.radial_scales, 1.9, 0.55, field, (field * 0).restrict[2])
    pair = next(render.animate_skyrme_maxwell(
        topology, geometry.coframe, geometry.volumes, geometry.cells, 1.6, np.radians(130),
        ((field, skyrme_density, electric_density, magnetic_density),), panel_shape=(64, 64),
    ))
    assert pair.shape == (64, 132, 3) and np.all(np.isfinite(pair)) and np.ptp(pair) > 0


def test_two_nucleons_in_the_plane_step_and_draw():
    import matplotlib.pyplot as plt

    from examples.standard_model.nuclear_skyrmions import planar, planar_render, planar_scenarios
    from numga.topology import Cubical

    cubical = Cubical.torus((24, 16))
    pion, aside = planar_scenarios.two_nucleons(cubical)
    start = (pion, (0 * pion).dual())
    states = list(planar.field_states(cubical, planar_scenarios.spacing, planar_scenarios.pion_mass, start, planar_scenarios.step, 1, 2))
    winding = stack([planar.windings(cubical, state[0]) for state in states])
    # Two nucleons wind twice, in either orientation, before and after a step.
    assert ((winding.sites.sum() - 2).abs() < 1e-9).all()
    # One symplectic adjoint Lie-midpoint step preserves S^2 unit norm and bounds energy.
    energy = stack([planar.energies(cubical, planar_scenarios.spacing, planar_scenarios.pion_mass, state) for state in states])
    assert ((energy[1] - energy[0]).abs() < 1e-5 * energy[0]).all()
    assert ((states[-1][0].scalar_norm_squared() - 1.0).abs() < 1e-13).all()
    frames = list(planar_render.field_frames(cubical, [state[0] for state in states]))
    assert len(frames) == 2
    apart = 2 * (winding * aside).sites.sum() / winding.sites.sum()
    plt.close(planar_render.distances_figure(planar_scenarios.times[:2], apart, planar_scenarios.case_names))
    plt.close(planar_render.field_figure(cubical, pion))
