"""Fast coverage tests for live `^1H` and `^4He` Skyrmion atoms on a compact closed three-sphere."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.standard_model.atoms import core, render, scenarios
from numga.chains import MultiChain


@pytest.fixture(scope="module")
def atom_domain():
    """Compact `n_axis = 3` focused three-sphere shared across tests."""
    return scenarios.build_atom_domain(3, scenarios.focus, scenarios.radius)


def test_maxwell_and_multichain_phase_covariance():
    """16-cell Maxwell Gauss solve, skew-adjointness, phase covariance, and one midpoint step."""
    small = core.polytope_sphere_domain("16cell", 2.0)
    maxwell = core.maxwell_operators(small)
    V, E, _, _ = small.n_elements
    assert len(small.topology.coboundary * small.topology.coboundary) == 0

    charges = np.zeros((V, 1), dtype=float)
    charges[small.north_index, 0] = 1.0
    charges[small.antipode_index, 0] = -1.0
    rho = core.mv.scalar(charges).field() * core.mv.scalar().dual()
    _, pi_edge, _ = core.solve_electrostatic(small, maxwell, rho)
    assert core.gauss_residual(small, pi_edge, rho).dual_inverse().abs().batch().max() < 1e-12

    rng = np.random.default_rng(11)
    q_e, mass, dt = -1.7, 2.2, 0.04
    a0 = core.mv.scalar(rng.standard_normal((E, 1)) * 0.35).field()
    phi = core.mv.scalar(rng.standard_normal((V, 1)) * 0.30).field()
    chi = core.mv.scalar(rng.standard_normal((V, 1)) * 0.45).field()
    make_chain = lambda: MultiChain(*(
        (
            core.real_electron * core.pmv.scalar(rng.standard_normal((count, 1)))
            + core.phase_electron * core.pmv.scalar(rng.standard_normal((count, 1)))
        ).field()
        for count in small.n_elements
    ))
    a_init, b_init = make_chain(), make_chain()
    ops0 = core.electron_operators(small, a0, q_e, mass)
    assert ((ops0.mass_derivative(a_init) & b_init) + (ops0.mass_derivative(b_init) & a_init)).abs() < 1e-12
    assert np.max(np.abs((ops0.derivative.to_linear_operator(a_init) @ a_init.pack()) - ops0.derivative(a_init).pack())) < 1e-12

    phi_p = core.phase_ctx.include_from_algebra(phi).batch()
    t_half = core.gauge_rotor_chain(small, core.phase_rotor(-0.5 * dt * q_e * phi_p))
    a_next, b_next = core.gauged_leapfrog_step(
        ops0.dirac_plus, ops0.dirac_minus, ops0.dirac_plus, t_half, t_half, a_init, b_init, dt,
    )
    ops0_g = core.electron_operators(small, core.gauge_transform_edge_potential(small, chi, a0), q_e, mass)
    g = core.gauge_rotor_chain(small, core.phase_rotor(q_e * core.phase_ctx.include_from_algebra(chi).batch()))
    a_g, _ = core.gauged_leapfrog_step(
        ops0_g.dirac_plus, ops0_g.dirac_minus, ops0_g.dirac_plus, t_half, t_half, g >> a_init, g >> b_init, dt,
    )
    diff_a = a_g - (g >> a_next)
    assert (ops0_g.hodge_map(diff_a) & diff_a) < 1e-20

    phi_chain_p = core.lift_vertex_potential(small, phi, True).map(core.phase_ctx.include_from_algebra)
    a_m, b_m, _ = core.midpoint_leapfrog_step(small, ops0, phi_chain_p, a_init, b_init, q_e, dt, 2)
    assert np.isfinite(float(core.electron_charge_density(small, ops0, a_m, b_m, q_e).dual_inverse().sites.sum().to_array()))


def test_hydrogen_helium_step_and_render_smoke(atom_domain):
    """Proton & alpha seeds, single-radius hydrogen shells, one helium dipole step, one frame, and chart."""
    domain, maxwell = atom_domain
    proton = core.skyrmion_field(domain, 1, 0.08)
    assert (core.skyrmion_winding(domain, proton) - 1).abs() < 1e-6
    alpha = core.skyrmion_field(domain, 4, scenarios.alpha_core_scale)
    assert (core.skyrmion_winding(domain, alpha) - 4).abs() < 1e-6
    _ = core.proton_charge_density(domain, proton, 1.0)
    _ = core.alpha_charge_density(domain, alpha, 1.0)

    fns = scenarios.run_hydrogen_fns_sweep(domain, maxwell, (0.09,), scenarios.electron_mass, scenarios.alpha_em)
    atom = scenarios.prepare_helium_atom(domain, maxwell, scenarios.alpha_core_scale, scenarios.electron_mass, scenarios.alpha_em)
    emission = scenarios.run_dipole_emission(domain, maxwell, atom, scenarios.electron_mass, 2, 1, 2, 0.08)

    assert atom.net_charge.abs() < 1e-10
    rgb = next(render.render_atom_frames(domain, atom.skyrmion, emission.frame_fields[:2], out_shape=(32, 32)))
    assert rgb.shape == (32, 32 * 2 + render.panel_gap, 3) and rgb.dtype == np.uint8

    plt.close(render.physics_tests_figure(
        scenarios.electron_mass, fns.r_rms, fns.e_1s, fns.e_2p, fns.e_2s,
        emission.times, emission.e_mag, emission.e_elec_dyn, emission.gauss_residuals, emission.continuity_residuals,
    ))
