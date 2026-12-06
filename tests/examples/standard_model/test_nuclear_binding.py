"""Fast coverage tests for nuclear binding: sextic Skyrme energy, DDGA Coulomb solve, dynamics, and one volume frame."""

from __future__ import annotations

import numpy as np
import pytest

from numga import stack
from examples.standard_model.nuclear_skyrmions import binding as core, binding_render as render, binding_scenarios as scenarios

pytestmark = pytest.mark.memory(gb=2)

mv = core.mv


@pytest.fixture(scope="module")
def shared_600_cell():
    topology, vertices = scenarios.spherical_universe()
    radius, pion_mass, sextic_value = 1.65, 0.55, 1800.0
    geom = core.simplicial_geometry(topology, vertices, radius, mv.t)
    field = scenarios.rational_map_skyrmion(vertices, radius, 1)
    return topology, vertices, radius, pion_mass, sextic_value, geom, field


def test_sextic_coulomb_step_and_render(shared_600_cell):
    """Lorentz invariance, sextic energy, DDGA Coulomb solve, Bethe-Weizsacker fit, one dynamic step, and one frame."""
    topology, vertices, radius, pion_mass, sextic_value, geom, field = shared_600_cell
    rng = np.random.default_rng(17)
    planes = stack((mv.de, mv.ea, mv.ad))
    spacetime_basis = stack((mv.x, mv.y, mv.z, mv.t))

    current_sample = (spacetime_basis[:, None] * planes[None, :] * rng.normal(size=(4, 3))).sum(axis=(0, 1))
    boost = (mv.xt * (0.42 / 2)).exp()
    assert (
        core.skyrme_lagrangian_density(boost >> current_sample, sextic_value)
        - core.skyrme_lagrangian_density(current_sample, sextic_value)
    ).abs() < 1e-10
    _ = core.skyrme_response(current_sample, sextic_value)

    energy_no_sextic = core.potential_energy(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, 0.0, field)
    energy_sextic = core.potential_energy(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, sextic_value, field)
    assert energy_sextic > energy_no_sextic > core.bogomolny_bound(1, 0.0, 0.0)
    _ = core.static_force(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, sextic_value, field)

    chiral_half = 0.5 * core.chiral_unit
    charge_a = core.spherical_baryon_charge(geom, field, chiral_half, mv.t)
    zero_potential = field.select[0] * 0
    potential_a, _, _ = core.solve_coulomb_potential(geom, charge_a, zero_potential, 12)
    _ = core.coulomb_force(geom, field, potential_a, 0.8, chiral_half, mv.t)

    baryons_syn = np.array([2, 4, 8, 16], dtype=float)
    charges_syn = baryons_syn / 2.0
    true_coeffs = np.array([1.15, 0.42, 0.06])
    y_syn = true_coeffs[0] + true_coeffs[1] * baryons_syn ** (-1 / 3) + true_coeffs[2] * (charges_syn ** 2 / baryons_syn) * baryons_syn ** (-1 / 3)
    fit_coeffs, _ = scenarios.fit_bethe_weizsacker(baryons_syn, charges_syn, y_syn)
    np.testing.assert_allclose(fit_coeffs, true_coeffs, rtol=1e-10, atol=1e-10)

    baryons_inner, baryons_outer = scenarios.iron_bracket_shells(56)
    heavy_seed = scenarios.two_shell_skyrmion(vertices, radius, baryons_inner, baryons_outer, 1.5 * radius)
    assert (heavy_seed.norm() - 1).abs().max() < 1e-10

    rate_iso = 0.25 * (core.isospin_plane - (field >> core.isospin_plane))
    momentum_iso = core.inertia(topology, geom.coframe, geom.volumes, radius, sextic_value, field)(rate_iso)
    field_dyn, _, _ = core.advance_coulomb_dynamics(
        geom, pion_mass, sextic_value, 0.0, 0.5, field, momentum_iso, zero_potential, 0.01, 1, 0,
    )
    assert (field_dyn.norm() - 1).abs().max() < 1e-10

    baryon_field = core.baryon_density(topology, geom.coframe, vertices, radius, field_dyn)
    gallery_frame = next(render.animate_binding_gallery(
        topology, geom.coframe, geom.volumes, geom.cells,
        [([(field_dyn, baryon_field)] * 2, 0.02, 0.06, 1.3)] * 2,
        field_of_view=np.radians(120), panel_shape=(24, 24), n_cols=2,
    ))
    assert gallery_frame.shape == (24, 52, 3) and np.all(np.isfinite(gallery_frame))
