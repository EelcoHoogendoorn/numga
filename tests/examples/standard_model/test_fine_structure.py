"""Tests of the fine-structure electron's real algebra: its duality, its skew-adjoint generator and its
current."""

from __future__ import annotations

import numpy as np

from examples.standard_model.fine_structure import core


def test_real_algebra_duality_current_and_skew_adjoint_generator():
    """The complementary duality map `electron_duality = (t >> Electron).dual_inverse()` is unit
    positive definite on all 32 even basis blades, `dirac_generator` is skew-adjoint with `sa * G`
    symmetric, spin projectors partition probability density identically, and `probability_current`
    pairs with `t` and spatial planes."""
    n_basis = 32
    basis = core.context.extensor(core.Electron, np.eye(n_basis, dtype=np.float64))   # [n_basis] Electron+
    gram = (core.electron_duality(basis)[:, None] & basis[None, :]).select[0] # [n_basis, n_basis] Scalar+
    assert (gram - np.eye(n_basis)).abs().max() < 1e-13

    # Pointwise mass, electrostatic voltage, and symmetric-gauge magnetic potential are skew-adjoint.
    pos = (core.mv.x + 2.0 * core.mv.y - 0.5 * core.mv.z).dual()              # [] Point-
    pot = 0.4 * core.mv.t + core.magnetic_potential(pos, 0.7 * core.spin_plane)   # [] SpacetimeVector+
    zero_deriv = 0.0 * core.mv.x * basis                                      # [n_basis] OddElectron+
    gen = core.dirac_generator(basis, zero_deriv, core.mv.scalar(), pot)      # [n_basis] Electron+
    ham = core.dirac_hamiltonian(basis, zero_deriv, core.mv.scalar(), pot)    # [n_basis] Electron+
    g_left = (core.electron_duality(basis)[:, None] & gen[None, :]).select[0] # [n_basis, n_basis] Scalar+
    g_right = (core.electron_duality(gen)[:, None] & basis[None, :]).select[0]   # [n_basis, n_basis] Scalar+
    h_left = (core.electron_duality(basis)[:, None] & ham[None, :]).select[0] # [n_basis, n_basis] Scalar+
    h_right = (core.electron_duality(ham)[:, None] & basis[None, :]).select[0]   # [n_basis, n_basis] Scalar+
    assert (g_left + g_right).abs().max() < 1e-13
    assert (h_left - h_right).abs().max() < 1e-13

    # Spin-up and spin-down densities sum identically to total density, and four-current pairs cleanly.
    electron = basis[0] + 0.6 * basis[2] - 0.4 * basis[5]                     # [] Electron+
    rho = core.probability_density(electron)                                  # [] Scalar+
    rho_up, rho_dn = core.spin_densities(electron)                            # [] Scalar+, [] Scalar+
    assert ((rho_up + rho_dn) - rho).abs() < 1e-14
    curr = core.probability_current(electron)                                 # [] Current-
    assert ((core.mv.t & curr) - rho).abs() < 1e-13
    flux_direct = (core.electron_duality(electron)[..., None] & ((-core.mv.t * core.space_axes) * electron[..., None])).select[0]   # [3] Scalar+
    assert ((core.space_axes & curr[..., None]) - flux_direct).abs().max() < 1e-13
