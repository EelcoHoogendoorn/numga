"""Fast coverage tests for eight-dimensional Skyrmions, coupled DDGA Skyrme-Maxwell dynamics,
planar cubical Skyrmions, and volume rendering."""

from __future__ import annotations

import numpy as np
import pytest

from numga.topology import Cubical
from examples.standard_model.nuclear_skyrmions import core, gauged, plumbing, render, scenarios
from examples.standard_model.nuclear_skyrmions.numerics import equilibrium_profile

pytestmark = pytest.mark.memory(gb=3)

mv = core.mv


@pytest.fixture(scope="module")
def small_sphere():
    """Shared 600-cell (`120` vertices) with Skyrme and spacetime Maxwell operators."""
    topology, vertices = plumbing.spherical_universe(mv, core.Plane)
    radius, pion_mass = 2.0, 0.55
    geometry = gauged.maxwell_operators(topology, vertices, radius, mv.t)
    field = scenarios.conformal_hedgehog(vertices, 1.5)
    return topology, vertices, radius, pion_mass, geometry, field


def test_core_degree_and_single_step(small_sphere):
    """Exact winding on the identity map, radial profile seed, and one Skyrme dynamic step."""
    topology, vertices, radius, pion_mass, geometry, field = small_sphere
    coframe, volumes, cells, radial_scales = geometry.coframe, geometry.volumes, geometry.cells, geometry.radial_scales

    identity_field = core.rotor_of(vertices)
    assert abs(float(core.winding(topology, identity_field, scenarios.target).to_array())) == 1
    density = core.baryon_density(topology, coframe, vertices, radius, identity_field)
    assert np.all(np.isfinite((density & mv.xyzw.dual()).to_array()))

    nodes, angles, slopes = equilibrium_profile(core.radial_equation, core.ga, radius, pion_mass, 16, 0.01)
    point = (mv.xw * 0.31).exp() >> core.origin
    velocity = point.commutator(mv.yw)
    _ = core.nucleon(point, radius, nodes, angles, slopes)
    _ = core.nucleon_rate(point, velocity, radius, nodes, angles, slopes)
    _ = core.baryon_shape_moments(topology, coframe, vertices, volumes, cells, radius, field)

    initial_rate = mv.de * (mv.y & vertices) * 0.2 + mv.ea * 0.1
    initial_momentum = core.inertia(topology, coframe, volumes, radius, field)(initial_rate)
    stepped_field, stepped_momentum = core.advance(
        topology, coframe, volumes, radial_scales, radius, pion_mass, field, initial_momentum, 0.025, 1,
    )
    assert abs(float(core.winding(topology, stepped_field, scenarios.target).to_array())) == 1
    assert np.isfinite(float((initial_rate & stepped_momentum).sites.sum().to_array()))


def test_gauged_maxwell_coupled_step_and_render(small_sphere):
    """DDGA Maxwell U(1) gauge invariance, stress-energy boost invariance, one coupled step, and one volume frame."""
    topology, vertices, radius, pion_mass, geometry, field = small_sphere
    V, E, _, _ = topology.n_elements
    rng = np.random.default_rng(202)

    chi = (mv.scalar() * rng.normal(size=(V,))).field()
    pure_gauge = topology.d[0] * chi
    assert float(geometry.magnetic_map(pure_gauge).scalar_norm_squared().max().to_array()) < 1e-20

    random_potential = (mv.scalar() * (rng.normal(size=(E,)) * 0.25)).field()
    charge = 0.85 * mv.ad
    gauge_rotor = (chi * charge).exp()
    e0 = float(gauged.skyrme_potential_energy(geometry, pion_mass, field, random_potential, charge).to_array())
    e1 = float(gauged.skyrme_potential_energy(geometry, pion_mass, gauge_rotor >> field, random_potential + pure_gauge, charge).to_array())
    assert abs(e1 - e0) < 1e-8 * (1 + abs(e0))

    field_local = (3.0 * mv.xt - 1.2 * mv.yt) + (2.0 * mv.xy + 0.7 * mv.yz)
    boost = (mv.xt * (0.55 / 2)).exp()
    assert abs(float((gauged.maxwell_lagrangian_density(boost >> field_local) - gauged.maxwell_lagrangian_density(field_local)).to_array())) < 1e-10
    _ = gauged.maxwell_stress_energy(field_local)(mv.t)

    zero_potential = (mv.scalar() * np.zeros(E)).field()
    rate_spin = mv.ad * (mv.y & vertices) * 0.35
    chiral_u1 = 1.0 * core.chiral_unit
    initial_momentum = gauged.skyrme_inertia(geometry, field, zero_potential, 1.0 * mv.ad)(rate_spin)
    rho = gauged.total_charge_density(geometry, field, initial_momentum, 1.0 * mv.ad, chiral_u1, mv.t)
    _, pi_init, _ = gauged.solve_gauss_initial(geometry, rho, True, 12)
    field_f, mom_f, pot_f, pi_f = gauged.advance_coupled(
        geometry, pion_mass, field, initial_momentum, zero_potential, pi_init, 0.015, 1, 1.0 * mv.ad, chiral_u1, mv.t, True, 6,
    )
    assert float((field_f.scalar_norm_squared() - 1.0).abs().batch().max().to_array()) < 1e-10

    density = core.baryon_density(topology, geometry.coframe, vertices, radius, field_f)
    pixels = next(render.animate(
        topology, geometry.coframe, geometry.volumes, geometry.cells, 1.6, np.radians(130),
        ((field_f, density),), out_shape=(24, 24),
    ))
    assert pixels.shape == (24, 24, 3) and np.all(np.isfinite(pixels))


def test_two_nucleons_in_the_plane_single_step():
    """One planar cubical Skyrmion step preserves unit norm and renders one frame."""
    from examples.standard_model.nuclear_skyrmions import planar, planar_render, planar_scenarios

    cubical = Cubical.torus((12, 8))
    pion, _ = planar_scenarios.two_nucleons(cubical)
    start = (pion, (0 * pion).dual())
    states = list(planar.field_states(cubical, planar_scenarios.spacing, planar_scenarios.pion_mass, start, planar_scenarios.step, 1, 2))
    assert ((states[-1][0].scalar_norm_squared() - 1.0).abs() < 1e-10).all()
    assert next(planar_render.field_frames(cubical, [states[-1][0]])).ndim == 3
