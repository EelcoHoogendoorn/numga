"""Tests verify bound shells, finite nuclear size, phase covariance, conservation laws, `MultiChain`
operator identities, and rendering for live `^1H` and `^4He` Skyrmion atoms on a closed three-sphere."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.standard_model.atoms import core, render, scenarios
from numga.chains import MultiChain


@pytest.fixture(scope="module")
def atom_domain():
    """Focused three-sphere simplicial topology and discrete spacetime Maxwell operators shared across tests."""
    return scenarios.build_atom_domain(scenarios.n_axis, scenarios.focus, scenarios.radius)


@pytest.fixture(scope="module")
def fns_result(atom_domain):
    """Hydrogen bound-shell sweep across three `B = 1` proton radii for spectroscopy and chart tests."""
    domain, maxwell = atom_domain
    return scenarios.run_hydrogen_fns_sweep(
        domain, maxwell, (0.05, 0.09, 0.14), scenarios.electron_mass, scenarios.alpha_em,
    )


@pytest.fixture(scope="module")
def helium_emission(atom_domain):
    """Short coupled evolution of a neutral `^4He` hollow cubic alpha atom for emission and rendering tests."""
    domain, maxwell = atom_domain
    atom = scenarios.prepare_helium_atom(
        domain, maxwell, scenarios.alpha_core_scale, scenarios.electron_mass, scenarios.alpha_em,
    )
    emission = scenarios.run_dipole_emission(
        domain, maxwell, atom, scenarios.electron_mass, 8, 10, 14, 0.08,
    )
    return atom, emission


def test_maxwell_gauge_invariance_and_zero_jellium_gauss():
    """Magnetic stiffness annihilates exact gradients and closed-sphere Poisson solves neutral charges
    to machine-precision Gauss's law with zero background jellium."""
    small = core.polytope_sphere_domain("16cell", 2.0)
    maxwell = core.maxwell_operators(small)
    V, E, F, T = small.n_elements

    phi_grad = core.mv.scalar(np.arange(1, V + 1, dtype=float)[:, None]).field()   # Scalar+[V]
    assert maxwell.magnetic_stiffness(small.topology.d[0] * phi_grad).dual_inverse().abs().batch().max() < 1e-12

    charges = np.zeros((V, 1), dtype=float)
    charges[small.north_index, 0] = 1.0
    charges[small.antipode_index, 0] = -1.0
    rho = core.mv.scalar(charges).field() * core.mv.scalar().dual()           # Antiscalar-[V]
    _, pi_edge, _ = core.solve_electrostatic(small, maxwell, rho)
    assert core.gauss_residual(small, pi_edge, rho).dual_inverse().abs().batch().max() < 1e-13


def test_nuclear_skyrmions_proton_and_hollow_alpha(atom_domain):
    """Both a `B = 1` proton (`Q = I_3 + B / 2 = +1`) and a hollow cubic `B = 4` alpha (`Q = +2`)
    carry exact integer topological windings and expected charge decompositions."""
    domain, _ = atom_domain

    proton = core.skyrmion_field(domain, 1, 0.08)                             # Chiral+[V]
    assert (core.skyrmion_winding(domain, proton) - 1).abs() < 1e-9
    rho_i3, rho_b_half, rho_p = core.proton_charge_density(domain, proton, 1.0)
    assert (rho_i3.dual_inverse().sites.sum() - 0.5).abs() < 1e-12
    assert (rho_b_half.dual_inverse().sites.sum() - 0.5).abs() < 1e-12
    assert (rho_p.dual_inverse().sites.sum() - 1.0).abs() < 1e-12

    alpha = core.skyrmion_field(domain, 4, scenarios.alpha_core_scale)        # Chiral+[V]
    assert (core.skyrmion_winding(domain, alpha) - 4).abs() < 1e-9
    b_vert = core.baryon_vertex_density(domain, alpha).batch()                # [V] Scalar+
    assert b_vert[domain.north_index] / b_vert.max() < 0.05
    rho_a = core.alpha_charge_density(domain, alpha, 1.0)                     # Antiscalar-[V]
    assert (rho_a.dual_inverse().sites.sum() - 2.0).abs() < 1e-12


def test_real_electron_multichain_phase_covariance_and_noether():
    """Real `t-` electron `ChainMap` derivative in `s+a+` is skew-adjoint, explicit leapfrog is
    covariant under space-and-time local phase versor actions `G >> state`,
    `ChainMap.to_linear_operator` matches direct application, and midpoint stepping conserves
    discrete Noether continuity."""
    small = core.polytope_sphere_domain("16cell", 2.0)
    rng = np.random.default_rng(11)
    V, E, F, T = small.n_elements
    q_e, mass, dt = -1.7, 2.2, 0.04

    # Exact simplicial coboundary nilpotency d * d == 0 on the ChainMap level.
    d_chain = small.topology.coboundary
    assert len(d_chain * d_chain) == 0

    a0 = core.mv.scalar(rng.standard_normal((E, 1)) * 0.35).field()           # Scalar+[E]
    a1 = core.mv.scalar(rng.standard_normal((E, 1)) * 0.35).field()           # Scalar+[E]
    am = 0.5 * (a0 + a1)                                                      # Scalar+[E]
    phi = core.mv.scalar(rng.standard_normal((V, 1)) * 0.30).field()          # Scalar+[V]
    chi0 = core.mv.scalar(rng.standard_normal((V, 1)) * 0.45).field()         # Scalar+[V]
    chi1 = core.mv.scalar(rng.standard_normal((V, 1)) * 0.45).field()         # Scalar+[V]
    chim = 0.5 * (chi0 + chi1)                                                # Scalar+[V]

    def random_electron_chain() -> MultiChain:
        return MultiChain(*(
            (
                core.real_electron * core.pmv.scalar(rng.standard_normal((count, 1)))
                + core.phase_electron * core.pmv.scalar(rng.standard_normal((count, 1)))
            ).field()
            for count in small.n_elements
        ))

    a_init = random_electron_chain()
    b_init = random_electron_chain()
    assert a_init.even.grades == (0, 2) and a_init.odd.grades == (1, 3)

    ops0 = core.electron_operators(small, a0, q_e, mass)
    opsm = core.electron_operators(small, am, q_e, mass)
    ops1 = core.electron_operators(small, a1, q_e, mass)

    # Skew-adjointness via total MultiChain pairing: (mass_derivative(A) & B) + (mass_derivative(B) & A) == 0.
    skew_pair = (ops0.mass_derivative(a_init) & b_init) + (ops0.mass_derivative(b_init) & a_init)   # [] Scalar+
    assert skew_pair.abs() < 1e-13

    # Matrix-free ChainMap.to_linear_operator agrees with direct MultiChain application.
    lin_err = np.max(np.abs((ops0.derivative.to_linear_operator(a_init) @ a_init.pack()) - ops0.derivative(a_init).pack()))
    assert lin_err < 1e-13

    # Exact space-and-time local phase covariance of explicit real leapfrog in `s+a+`.
    phi_p = core.phase_ctx.include_from_algebra(phi).batch()                  # [V] Scalar+
    t_half = core.gauge_rotor_chain(small, core.phase_rotor(-0.5 * dt * q_e * phi_p))
    a_next, b_next = core.gauged_leapfrog_step(
        ops0.dirac_plus, opsm.dirac_minus, ops1.dirac_plus, t_half, t_half, a_init, b_init, dt,
    )
    ops0_g = core.electron_operators(small, core.gauge_transform_edge_potential(small, chi0, a0), q_e, mass)
    opsm_g = core.electron_operators(small, core.gauge_transform_edge_potential(small, chim, am), q_e, mass)
    ops1_g = core.electron_operators(small, core.gauge_transform_edge_potential(small, chi1, a1), q_e, mass)
    phi_g1 = core.phase_ctx.include_from_algebra(phi - (chim - chi0) / (0.5 * dt)).batch()   # [V] Scalar+
    phi_g2 = core.phase_ctx.include_from_algebra(phi - (chi1 - chim) / (0.5 * dt)).batch()   # [V] Scalar+
    t1_g = core.gauge_rotor_chain(small, core.phase_rotor(-0.5 * dt * q_e * phi_g1))
    t2_g = core.gauge_rotor_chain(small, core.phase_rotor(-0.5 * dt * q_e * phi_g2))
    g0 = core.gauge_rotor_chain(small, core.phase_rotor(q_e * core.phase_ctx.include_from_algebra(chi0).batch()))
    g1 = core.gauge_rotor_chain(small, core.phase_rotor(q_e * core.phase_ctx.include_from_algebra(chi1).batch()))
    a_g_next, b_g_next = core.gauged_leapfrog_step(
        ops0_g.dirac_plus, opsm_g.dirac_minus, ops1_g.dirac_plus, t1_g, t2_g, g0 >> a_init, g0 >> b_init, dt,
    )
    diff_a = a_g_next - (g1 >> a_next)
    diff_b = b_g_next - (g1 >> b_next)
    assert (ops0_g.hodge_map(diff_a) & diff_a) < 1e-24
    assert (ops0_g.hodge_map(diff_b) & diff_b) < 1e-24

    # Exact discrete Noether continuity of midpoint leapfrog in a spatially varying potential.
    phi_chain_p = core.lift_vertex_potential(small, phi, True).map(core.phase_ctx.include_from_algebra)
    a_m, b_m, j_half = core.midpoint_leapfrog_step(small, ops0, phi_chain_p, a_init, b_init, q_e, dt, 16)
    rho0 = core.electron_charge_density(small, ops0, a_init, b_init, q_e)     # Antiscalar-[V]
    rho1 = core.electron_charge_density(small, ops0, a_m, b_m, q_e)           # Antiscalar-[V]
    cont_err = ((rho1 - rho0) / dt - (small.topology.d[0].adjugate() * j_half)).dual_inverse().abs().batch().max()
    scale = rho0.dual_inverse().abs().batch().max() / dt
    assert cont_err / scale < 1e-13


def test_hydrogen_bound_shells_and_finite_nuclear_size_shift(fns_result):
    """Bound hydrogenic shells order as `1s < 2p (3-fold) < 2s < m_e` and finite-nuclear-size
    lifting `E(2s) - E(2p)` stays strictly positive and rises monotonically with nuclear radius."""
    shifts = fns_result.e_2s - fns_result.e_2p
    assert np.all(fns_result.e_1s < fns_result.e_2p)
    assert np.all(fns_result.e_2p < fns_result.e_2s)
    assert np.all(fns_result.e_2s < scenarios.electron_mass)
    assert fns_result.e_2p_split.max() < 1e-12
    assert np.all(fns_result.r_rms[1:] > fns_result.r_rms[:-1])
    assert np.all(shifts > 0)
    assert np.all(shifts[1:] > shifts[:-1])


def test_neutral_helium_atom_dipole_emission_and_conservation(helium_emission):
    """A neutral `^4He` atom holds zero net charge with zero background jellium, emits genuine
    magnetic and transverse electric energy from its orbiting `1s + 2p` dipole, and conserves
    discrete Gauss's law and Noether continuity to machine precision."""
    atom, emission = helium_emission
    assert atom.net_charge.abs() < 1e-12
    assert emission.gauss_residuals.max() < 1e-12
    assert emission.continuity_residuals.max() < 1e-12
    assert emission.e_mag.max() > 1e-4
    assert emission.e_elec_dyn.max() > 1e-4
    # Orbiting dipole rotates cleanly away from its initial orientation.
    d0, d_end = emission.dipoles[0], emission.dipoles[-1]
    assert (d_end - d0).squared().sum().square_root() > 0.15


def test_render_shader_and_chart_smoke(atom_domain, fns_result, helium_emission):
    """Both the three-sphere volumetric shader and the three-panel diagnostic chart render valid
    images in memory without writing files."""
    domain, _ = atom_domain
    atom, emission = helium_emission
    # Two frames: the fields of the first are zero, and a recording's exposure is its own.
    rgb = next(render.render_atom_frames(
        domain, atom.skyrmion, emission.frame_fields[:2], out_shape=(64, 64),
    ))
    assert rgb.shape == (64, 64 * 2 + render.panel_gap, 3)
    assert rgb.dtype == np.uint8
    assert int(rgb.max()) > 40 and int(rgb.min()) < int(rgb.max())

    fig = render.physics_tests_figure(
        scenarios.electron_mass, fns_result.r_rms, fns_result.e_1s, fns_result.e_2p, fns_result.e_2s,
        emission.times, emission.e_mag, emission.e_elec_dyn, emission.gauss_residuals, emission.continuity_residuals,
    )
    fig.canvas.draw()
    plt.close(fig)
