"""Unit tests verify the nuclear binding curve, sextic BPS term, DDGA electrostatics, mirror splitting, and turnover."""

from __future__ import annotations

import gc
from dataclasses import replace

import jax
import numpy as np
import pytest

from numga import stack
from numga.backend.jax import derivative
from examples.standard_model.nuclear_skyrmions import binding as core, binding_scenarios as scenarios

pytestmark = pytest.mark.memory(gb=1)

mv = core.mv


def reflect(mirror, value):
    """Normalized reflection `(m >> x) / (m * m.reverse())` acts on both spacelike and timelike mirrors."""
    return (mirror >> value) / (mirror * mirror.reverse())


def test_algebraic_variational_coulomb_and_binding_physics():
    """Single 600-cell three-sphere verifies eight-dimensional Lorentz invariance and variational identities,
    DDGA Gauss's law and `Q^2 / R` Coulomb scaling, `^3He > ^3H` mirror splitting, sextic overbinding reduction,
    and Coulomb turnover within one CPU core and compact memory."""
    topology, vertices = scenarios.spherical_universe()
    radius, pion_mass, sextic_value = 1.65, 0.55, 1800.0
    geom = core.simplicial_geometry(topology, vertices, radius, mv.t)
    geom_wide = core.simplicial_geometry(topology, vertices, 2.2 * radius, mv.t)
    field = scenarios.rational_map_skyrmion(vertices, radius, 1)     # Chiral+[V]

    rng = np.random.default_rng(17)
    planes = stack((mv.de, mv.ea, mv.ad))                            # [3] Rate+
    spacetime_basis = stack((mv.x, mv.y, mv.z, mv.t))                # [4] SpacetimePlane+

    # Local eight-dimensional spacetime Lorentz invariance and exact first variation `dL == dJ & response.dual()`.
    current_sample = (spacetime_basis[:, None] * planes[None, :] * rng.normal(size=(4, 3))).sum(axis=(0, 1))   # [] Current+
    delta_current = (spacetime_basis[:, None] * planes[None, :] * rng.normal(size=(4, 3))).sum(axis=(0, 1))    # [] Current+
    boost = (mv.xt * (0.42 / 2)).exp()                               # [] Rotor+
    assert (
        core.skyrme_lagrangian_density(boost >> current_sample, sextic_value)
        - core.skyrme_lagrangian_density(current_sample, sextic_value)
    ).abs() < 1e-11
    measured_dl = derivative(lambda cur: core.skyrme_lagrangian_density(cur, sextic_value))(current_sample)(delta_current)   # [] Scalar+
    assert (measured_dl - (delta_current & core.skyrme_response(current_sample, sextic_value).dual())).abs() < 1e-11

    # Variational check of `static_force`, sextic positivity, and combined Faddeev–Bogomolny and sextic BPS bound.
    turn = (planes * rng.normal(size=(topology.n_vertices, 3)) * 0.15).sum(axis=-1).field()   # Rate+[V]
    eps = 1e-6
    field_plus = ((turn * eps).exp() * field).normalized()           # Chiral+[V]
    field_minus = ((turn * (-eps)).exp() * field).normalized()       # Chiral+[V]
    energy_plus = core.potential_energy(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, sextic_value, field_plus)   # [] Scalar+
    energy_minus = core.potential_energy(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, sextic_value, field_minus)   # [] Scalar+
    torque = core.static_force(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, sextic_value, field)   # Momentum-[V]
    assert (((energy_plus - energy_minus) / (2 * eps)) + (turn & torque).sites.sum()).abs() < 1e-6

    energy_without_sextic = core.potential_energy(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, 0.0, field)   # [] Scalar+
    energy_with_sextic = core.potential_energy(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, sextic_value, field)   # [] Scalar+
    assert energy_with_sextic > energy_without_sextic
    assert energy_with_sextic > core.bogomolny_bound(1, pion_mass, sextic_value)
    assert energy_without_sextic > core.bogomolny_bound(1, 0.0, 0.0)

    # Exact DDGA Maxwell identities, volume-weighted Gauss solve, mirror covariance, Coulomb torque, and `Q^2 / R` scaling.
    assert geom.tangential_coframe.sum(axis=0).norm().max() < 1e-13
    gauge_scalar = (mv.scalar() * rng.normal(size=topology.n_vertices)).field()   # Scalar+[V]
    assert geom.magnetic_operator(topology.d[0] * gauge_scalar).scalar_norm_squared().max() < 1e-24
    edge_potential = (mv.scalar() * (rng.normal(size=topology.n_elements[1]) * 0.2)).field()   # Scalar+[E]
    assert (topology.d[0].adjugate() * geom.magnetic_stiffness(edge_potential)).dual_inverse().abs().batch().max() < 1e-11

    chiral_half = 0.5 * core.chiral_unit                             # [] SpacetimeHanded-
    charge_a = core.spherical_baryon_charge(geom, field, chiral_half, mv.t)   # Antiscalar-[V]
    zero_potential = field.select[0] * 0                             # Scalar+[V]
    potential_a, flux_a, _ = core.solve_coulomb_potential(geom, charge_a, zero_potential, 160)
    assert (-(topology.d[0].adjugate() * flux_a) - core.neutralize_charge(geom, charge_a)).dual_inverse().abs().batch().max() < 1e-12

    alpha_test = 0.8
    charge_plus = core.spherical_baryon_charge(geom, field_plus, chiral_half, mv.t)     # Antiscalar-[V]
    charge_minus = core.spherical_baryon_charge(geom, field_minus, chiral_half, mv.t)   # Antiscalar-[V]
    potential_plus, _, _ = core.solve_coulomb_potential(geom, charge_plus, potential_a, 160)
    potential_minus, _, _ = core.solve_coulomb_potential(geom, charge_minus, potential_a, 160)
    coulomb_plus = 2 * np.pi * alpha_test * (potential_plus & charge_plus).sites.sum()     # [] Scalar+
    coulomb_minus = 2 * np.pi * alpha_test * (potential_minus & charge_minus).sites.sum()  # [] Scalar+
    coulomb_slope = (coulomb_plus - coulomb_minus) / (2 * eps)       # [] Scalar+
    coulomb_torque = core.coulomb_force(geom, field, potential_a, alpha_test, chiral_half, mv.t)   # Momentum-[V]
    assert (coulomb_slope + (turn & coulomb_torque).sites.sum()).abs() < 1e-7

    charge_double = 2 * charge_a                                     # Antiscalar-[V]
    potential_double, _, _ = core.solve_coulomb_potential(geom, charge_double, zero_potential, 160)
    coulomb_single = 2 * np.pi * alpha_test * (potential_a & charge_a).sites.sum()             # [] Scalar+
    coulomb_quadruple = 2 * np.pi * alpha_test * (potential_double & charge_double).sites.sum()   # [] Scalar+
    assert ((coulomb_quadruple / coulomb_single) - 4.0).abs() < 1e-10
    # Scaling the three-sphere radius by 2.2 scales the DDGA Laplacian by 2.2, scaling Coulomb energy as `1 / R`.
    laplacian_diff = (geom_wide.laplacian(potential_a) - 2.2 * geom.laplacian(potential_a)).dual_inverse().abs().batch().max()   # [] Scalar+
    assert laplacian_diff < 1e-12

    for mirror in (mv.x, mv.a):
        mirrored_vertices = reflect(mirror, vertices)                # Point-[V]
        _, _, _, _, mirrored_orientations = core.tetrahedra(topology, mirrored_vertices, radius)
        mirrored_geom = replace(geom, vertices=mirrored_vertices, corner_orientations=mirrored_orientations)
        mirrored_charge = core.spherical_baryon_charge(
            mirrored_geom, reflect(mirror, field), reflect(mirror, chiral_half), mv.t,
        )                                                            # Antiscalar-[V]
        assert (mirrored_charge - reflect(mirror, charge_a)).dual_inverse().abs().batch().max() < 1e-12

    # Light nuclear sequence `B = 1..4` on the 600-cell verifies the Faddeev bound and tighter alpha binding.
    baryons_seq = np.array([1, 2, 3, 4])                             # [4]
    charges_seq = np.array([1.0, 1.0, 1.5, 2.0])                     # [4]
    initial_seeds = scenarios.rational_map_seeds(geom, baryons_seq)
    fields_neutral, skyrme_neutral, _, winds_neutral, _ = scenarios.relax_sequence(
        geom, baryons_seq, charges_seq, pion_mass, 0.0, 0.0, 0.024, 28, 0, 0, initial_seeds,
    )
    assert ((winds_neutral.abs() - baryons_seq).abs()).max() < 0.5
    for index, baryon in enumerate(baryons_seq):
        assert skyrme_neutral[index] > core.bogomolny_bound(int(baryon), 0.0, 0.0)
    assert skyrme_neutral[3] / 4 < skyrme_neutral[0]

    # Mirror-nucleus Coulomb splitting lifts `^3He` (`Q = +2`) above `^3H` (`Q = +1`).
    q_h3, q_he3, strong_h3, strong_he3, rot_h3, rot_he3, coulomb_h3, coulomb_he3, gauss_max = scenarios.mirror_nuclei_splitting(
        geom, fields_neutral[2], pion_mass, 0.0, np.array([0.0, 0.5, 1.0]), 160,
    )
    assert (strong_he3 - strong_h3).abs() < 1e-11
    assert (rot_he3 - rot_h3).abs() < 1e-11
    assert (q_he3 - 2.0).abs() < 0.15 and (q_h3 - 1.0).abs() < 0.15
    assert (coulomb_he3[-1] - coulomb_h3[-1]) > 0
    assert coulomb_he3[-1] > 2.5 * coulomb_h3[-1]
    assert gauss_max < 1e-11

    # Sextic stabilization reduces the fractional `^4He` binding energy relative to the classic quadratic-quartic model.
    _, skyrme_sextic, _, winds_sextic, _ = scenarios.relax_sequence(
        geom, np.array([1, 4]), np.array([1.0, 2.0]), pion_mass, 2500.0, 0.0,
        0.015, 28, 0, 0, [fields_neutral[0], fields_neutral[3]],
    )
    assert ((winds_sextic.abs() - np.array([1, 4])).abs()).max() < 0.5
    assert (skyrme_sextic[0] - skyrme_sextic[1] / 4) / skyrme_sextic[0] < (skyrme_neutral[0] - skyrme_neutral[3] / 4) / skyrme_neutral[0]

    # Heavier `B = 4` carries greater total Coulomb energy than `B = 2` and raises equilibrium mass.
    _, skyrme_charged, coulomb_charged, _, gauss_charged = scenarios.relax_sequence(
        geom, np.array([2, 4]), np.array([1.0, 2.0]), pion_mass, 0.0, 25.0,
        0.018, 10, 8, 140, [fields_neutral[1], fields_neutral[3]],
    )
    assert gauss_charged.max() < 1e-10
    assert coulomb_charged[1] > coulomb_charged[0]
    assert (skyrme_charged[1] + coulomb_charged[1]) > skyrme_neutral[3]

    # Bethe-Weizsacker fit reproduces synthetic volume, surface, and Coulomb scaling exactly.
    baryons_syn = np.array([2, 4, 6, 8, 12, 16], dtype=float)        # [6]
    charges_syn = baryons_syn / 2.0                                  # [6]
    true_coeffs = np.array([1.15, 0.42, 0.06])                       # [3]
    y_syn = (
        true_coeffs[0]
        + true_coeffs[1] * baryons_syn ** (-1 / 3)
        + true_coeffs[2] * (charges_syn ** 2 / baryons_syn) * baryons_syn ** (-1 / 3)
    )                                                                # [6]
    fit_coeffs, _ = scenarios.fit_bethe_weizsacker(baryons_syn, charges_syn, y_syn)
    np.testing.assert_allclose(fit_coeffs, true_coeffs, rtol=1e-12, atol=1e-12)

    # Clear earlier relaxation XLA caches before compiling two-shell seeds and sextic Lie-midpoint dynamics so peak RAM stays under 1 GB.
    jax.clear_caches()
    gc.collect()

    # Exact vacuum winding vanishes cleanly, two-shell seeds stay unit rotors, and sextic dynamics conserves energy.
    vacuum_field = (field * 0 + 1).normalized()                      # Chiral+[V]
    assert core.winding(topology, vacuum_field, scenarios.target).abs() < 1e-12
    for baryon_heavy in (48, 56, 64):
        baryons_inner, baryons_outer = scenarios.iron_bracket_shells(baryon_heavy)
        assert baryons_inner + baryons_outer == baryon_heavy
        heavy_seed = scenarios.two_shell_skyrmion(vertices, radius, baryons_inner, baryons_outer, 1.5 * radius)   # Chiral+[V]
        assert (heavy_seed.norm() - 1).abs().max() < 1e-12
    rate_iso = 0.25 * (core.isospin_plane - (field >> core.isospin_plane))   # Rate+[V]
    momentum_iso = core.inertia(topology, geom.coframe, geom.volumes, radius, sextic_value, field)(rate_iso)   # Momentum-[V]
    energy_start = (
        core.potential_energy(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, sextic_value, field)
        + core.kinetic_energy(topology, geom.coframe, geom.volumes, radius, sextic_value, field, rate_iso)
    )                                                                # [] Scalar+
    field_dyn, momentum_dyn, _ = core.advance_coulomb_dynamics(
        geom, pion_mass, sextic_value, 0.0, 0.5, field, momentum_iso, zero_potential, 0.01, 4, 0,
    )
    rate_dyn = core.inertia(topology, geom.coframe, geom.volumes, radius, sextic_value, field_dyn).batch().solve(momentum_dyn.batch()).field()   # Rate+[V]
    energy_end = (
        core.potential_energy(topology, geom.coframe, geom.volumes, geom.radial_scales, radius, pion_mass, sextic_value, field_dyn)
        + core.kinetic_energy(topology, geom.coframe, geom.volumes, radius, sextic_value, field_dyn, rate_dyn)
    )                                                                # [] Scalar+
    assert ((energy_end - energy_start) / energy_start).abs() < 1e-4
    jax.clear_caches()
    gc.collect()


def test_renderers_produce_finite_frames_and_chart():
    """Volume shaders and shared-style summary chart build finite outputs without writing files."""
    import matplotlib.pyplot as plt
    from examples.standard_model.nuclear_skyrmions import binding_render as render

    topology, vertices = scenarios.spherical_universe()
    radius = 2.2
    geom = core.simplicial_geometry(topology, vertices, radius, mv.t)
    field = scenarios.rational_map_skyrmion(vertices, radius, 1)     # Chiral+[V]
    baryon_field = core.baryon_density(topology, geom.coframe, vertices, radius, field)   # [4] FourVolume+[T]
    cell_density = (baryon_field & mv.xyzw.dual()).mean(axis=0)      # Scalar+[T]
    electric_density = (topology.incidence[3, 0].adjugate() * (geom.volumes * cell_density.abs() / 4)).sum(axis=0) / geom.cells   # Scalar+[V]

    panel_size = 48
    gallery_frame = next(render.animate_binding_gallery(
        topology, geom.coframe, geom.volumes, geom.cells,
        [([(field, baryon_field)] * 2, 0.02, 0.06, 1.3)] * 2,
        field_of_view=np.radians(120), panel_shape=(panel_size, panel_size), n_cols=2,
    ))                                                               # [panel_size, 2 * panel_size + 4, 3]
    assert gallery_frame.shape == (panel_size, 2 * panel_size + 4, 3) and np.all(np.isfinite(gallery_frame)) and np.ptp(gallery_frame) > 0

    fission_frame = next(render.animate_fission(
        topology, geom.coframe, geom.volumes, geom.cells, iter(((field, baryon_field, electric_density),)),
        eye_distance=1.4, field_of_view=np.radians(120),
        baryon_range=(0.02, 0.06), electric_scale=0.05, panel_shape=(panel_size, panel_size),
    ))                                                               # [panel_size, 2 * panel_size + 4, 3]
    assert fission_frame.shape == (panel_size, 2 * panel_size + 4, 3) and np.all(np.isfinite(fission_frame)) and np.ptp(fission_frame) > 0

    poly_fig = render.draw_polyhedra(
        topology, geom.coframe, geom.volumes, geom.cells,
        np.array([1]), [field], [baryon_field],
    )
    assert poly_fig is not None
    plt.close(poly_fig)

    zero_momentum = (field * 0).restrict[2].dual()                   # Momentum-[V]
    zero_potential = field.select[0] * 0                             # Scalar+[V]
    breakup_frame = next(render.animate_breakup(
        topology, geom.coframe, vertices, geom.volumes, geom.cells, radius, geom.electric_operator,
        [(field, zero_momentum, zero_potential)],
    ))
    assert np.all(np.isfinite(breakup_frame)) and np.ptp(breakup_frame) > 0

    baryons_arr = np.array([1, 2, 3, 4])                             # [4]
    fig = render.draw_iron_peak_summary(
        baryons_arr, np.array([0.0, 0.5]),
        np.array([[0.0, 5.0, 7.0, 9.0], [0.0, 4.5, 5.5, 4.0]]),
        np.array([[0.0, 5.0, 7.0, 9.0], [0.0, 4.5, 5.5, 4.0]]),
        baryons_arr.astype(float),
        baryons_arr, np.array([0.0, 10000.0]),
        np.array([[0.0, 5.0, 7.0, 9.0], [0.0, 1.0, 1.5, 2.0]]),
        np.array([0.0, 0.9, 1.2, 0.8]),
        "charged",
        np.array([0.0, 0.5, 1.0]),
        np.array([0.0, 0.5, 1.0]),
        np.array([0.0, 2.0, 4.0]),
        np.array([0.0, -0.2, 0.1, 0.3]),
    )
    assert fig is not None
    plt.close(fig)

    baryons_fe = np.array([48.0, 56.0, 64.0])                        # [3]
    alphas_fe = np.array([0.0, 3.1, 9.3, 18.6])                      # [4]
    be_fe = np.array([
        [2.24, 1.90, 0.86],
        [2.13, 1.77, 0.72],
        [1.89, 1.50, 0.42],
        [1.52, 1.10, -0.02],
    ])                                                               # [4, 3]
    fig_fe = render.draw_iron56_bracket(
        baryons_fe, alphas_fe, be_fe, 3.1,
        np.array([1.0, 3.0, 4.0, 48.0, 56.0, 64.0]),
        np.array([1.57, 1.59, 1.57, 1.58, 1.59, 1.60]),
        np.array([0.16, 0.17, 0.19]),
        np.array([0.19, 0.20, 0.22]),
    )
    assert fig_fe is not None
    plt.close(fig_fe)
