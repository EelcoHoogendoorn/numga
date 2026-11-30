"""Coverage and salient physics tests for relativistic fine structure, anomalous Zeeman splitting,
and the Paschen–Back crossover."""

from __future__ import annotations

import numpy as np

from examples.standard_model.fine_structure import core, numerical, render


def test_real_algebra_duality_current_and_skew_adjoint_generator():
    """The complementary duality map `electron_duality = (t >> Electron).dual_inverse()` is unit
    positive definite on all 32 even basis blades, `dirac_generator` is skew-adjoint with `sa * G`
    symmetric, spin projectors partition probability density identically, and `probability_current`
    pairs with `t` and spatial planes."""
    n_basis = 32
    full_basis = core.context.extensor(core.Electron, np.eye(n_basis, dtype=np.float64))   # [n_basis] Electron+
    diag = (core.electron_duality(full_basis) & full_basis).select[0]         # [n_basis] Scalar+
    assert (diag - 1.0).abs().max() < 1e-14

    basis = core.sector_basis                                                 # [8] Electron+
    gram = (core.electron_duality(basis)[:, None] & basis[None, :]).select[0] # [8, 8] Scalar+
    assert (gram - np.eye(8)).abs().max() < 1e-13

    # Pointwise mass, electrostatic voltage, and symmetric-gauge magnetic potential are skew-adjoint.
    pos = (core.mv.x + 2.0 * core.mv.y - 0.5 * core.mv.z).dual()              # [] Point-
    pot = 0.4 * core.mv.t + core.magnetic_potential(pos, 0.7 * core.spin_plane)   # [] SpacetimeVector+
    zero_deriv = 0.0 * core.mv.x * basis                                      # [8] OddElectron+
    gen = core.dirac_generator(basis, zero_deriv, core.mv.scalar(), pot)      # [8] Electron+
    ham = core.dirac_hamiltonian(basis, zero_deriv, core.mv.scalar(), pot)    # [8] Electron+
    g_left = (core.electron_duality(basis)[:, None] & gen[None, :]).select[0] # [8, 8] Scalar+
    g_right = (core.electron_duality(gen)[:, None] & basis[None, :]).select[0]   # [8, 8] Scalar+
    h_left = (core.electron_duality(basis)[:, None] & ham[None, :]).select[0] # [8, 8] Scalar+
    h_right = (core.electron_duality(ham)[:, None] & basis[None, :]).select[0]   # [8, 8] Scalar+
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


def test_sommerfeld_fine_structure_breit_g_and_spin_symmetry():
    """High-rapidity Dirac–Coulomb shells match exact Sommerfeld fine structure and relativistic
    Breit Landé factors, while equal vector and scalar wells (`V = S`) cancel spin-orbit splitting."""
    mass = 1.0
    z_alpha = 0.40
    res = numerical.solve_coulomb_shells_and_g(z_alpha, mass, kappa_max=2, n_r=18)
    fs_num = res["e_2p32"] - res["e_2p12"]
    fs_exact = float(core.sommerfeld_energy(2, -2, z_alpha, mass) - core.sommerfeld_energy(2, +1, z_alpha, mass))
    assert abs(fs_num - fs_exact) / fs_exact < 2e-4
    assert abs(res["g_1s"] - float(core.breit_lande_g(1, -1, z_alpha, mass))) < 3e-3
    assert abs(res["g_2s"] - float(core.breit_lande_g(2, -1, z_alpha, mass))) < 3e-3
    assert abs(res["g_2p12"] - float(core.breit_lande_g(2, +1, z_alpha, mass))) < 3e-3
    assert abs(res["g_2p32"] - float(core.breit_lande_g(2, -2, z_alpha, mass))) < 2e-3

    # Equal vector and scalar wells (f = 0.5) cancel spin-orbit splitting.
    fractions = np.array([0.0, 0.5, 1.0])                                     # [3]
    p12, p32 = numerical.solve_spin_symmetry_sweep(fractions, 0.75, 4.0, mass, n_r=14, lam=0.55)
    split = p32 - p12
    assert split[0] > 0.015
    assert abs(split[1]) < 1e-8
    assert split[2] < -0.025


def test_zeeman_paschen_back_crossover_precession_and_render_smoke():
    """The `n = 2` magnetic sweep resolves allowed parity crossings, the `m_j = -1/2` avoided
    crossing, strong-field spin-orbit decoupling, live unitary midpoint agreement, 3D GA spin-density parity,
    and native-pixel rendering without writing files."""
    mass = 1.0
    za = 0.30
    lam = 0.65 * mass * za
    atom_odd = numerical.build_coulomb_atom(za, mass, -1, kappa_max=2, n_r=12, lam=lam)
    atom_even = numerical.build_coulomb_atom(za, mass, +1, kappa_max=2, n_r=12, lam=lam)
    delta_fs = float(core.sommerfeld_energy(2, -2, za, mass) - core.sommerfeld_energy(2, +1, za, mass))
    mu_b = 0.5 / mass
    xs = np.linspace(0.0, 3.0, 13)                                            # [13]
    cross = numerical.solve_zeeman_crossover(atom_odd, atom_even, xs * delta_fs / mu_b)

    assert float(cross["min_step_overlap"]) > 0.98
    gap = (cross["e_m_12_hi"] - cross["e_m_12_lo"]) / delta_fs
    assert 0.90 < float(gap.min()) < 0.98
    assert cross["lz_m_12_hi"][-1] < -0.88 and cross["sz2_m_12_hi"][-1] > 0.85
    assert abs(cross["lz_m_12_lo"][-1]) < 0.12 and cross["sz2_m_12_lo"][-1] < -0.85

    electron0 = numerical.prepare_2px_spin_up(atom_odd)
    err_mid, norm_mid, en_mid = numerical.midpoint_verify(atom_odd, 0.20 * delta_fs / mu_b, electron0, duration=1.0, n_steps=20)
    assert err_mid < 1e-7 and norm_mid < 1e-12 and en_mid < 1e-12

    # Exact consistency between direct 3D GA spin_densities(Electron) and fast grid evaluator.
    ev = numerical.make_grid_evaluator(atom_odd, half_width=24.0, n_grid=8)
    electron_3d = numerical.evaluate_electron_on_grid(ev, electron0)          # [8, 8, 8] Electron+
    direct_up, direct_dn = core.spin_densities(electron_3d)                   # [8, 8, 8] Scalar+, [8, 8, 8] Scalar+
    fast_up, fast_dn = numerical.evaluate_spin_densities(ev, electron0)       # [8, 8, 8] Scalar+, [8, 8, 8] Scalar+
    assert (direct_up - fast_up).abs().max() < 1e-14
    assert (direct_dn - fast_dn).abs().max() < 1e-14

    scale = render.calibrate_density_scale([(fast_up, fast_dn)], 98.0)
    panel = render.render_spin_panel(fast_up, fast_dn, scale, (40, 40), 24.0) # [40, 40, 3]
    assert panel.shape == (40, 40, 3) and panel.dtype == np.uint8 and panel.max() > 0


def test_planar_multichain_well_binds_steps_and_draws():
    """The planar `MultiChain` round well on `Cubical.torus` binds levels, splits aligned vs
    anti-aligned spin states, steps a dumbbell in time, and renders via `numga.render`."""
    import matplotlib.pyplot as plt

    from examples.standard_model.fine_structure import planar, planar_render, planar_scenarios as scenarios
    from numga import stack
    from numga.chains import MultiChain
    from numga.topology import Cubical

    cubical = Cubical.torus((8, 8))
    box_span = cubical.shape[0] * scenarios.spacing
    positions, envelope, well = scenarios.round_well(cubical)
    star = planar.hodge_star(cubical, positions, scenarios.spacing, box_span)
    fields = scenarios.fields[:2]
    angles = planar.field_angles(cubical, positions, scenarios.spacing, box_span, fields)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)

    hamiltonians = tuple(planar.well_hamiltonian(cubical, scenarios.spacing, scenarios.mass, well, angles[i]) for i in range(2))
    energy_rows, electron_rows, spin_rows = [], [], []
    for hamiltonian in hamiltonians:
        e_row, c_row = planar.bound_levels(hamiltonian, template, scenarios.floor, planar.n_copies)
        energy_rows.append(e_row)
        electron_rows.append(c_row)
        spin_rows.append(planar.spins(star, c_row))
    energies = stack(energy_rows)                                             # [2, 8] Scalar+
    spins = stack(spin_rows)                                                  # [2, 8] Scalar+
    assert energies.shape == spins.shape == (2, planar.n_copies)
    plt.close(planar_render.fan_figure(fields, energies, spins))

    seed_v = planar.ctx.include_from_algebra((planar.smv.x & positions) * envelope) * planar.at_rest
    seed = MultiChain(seed_v, template[1], template[2])
    dumbbell = planar.within(electron_rows[0], seed)
    states = list(planar.precession_states(hamiltonians, well, dumbbell, 0.1, 1, 2))
    densities = (
        stack(tuple(planar.spin_densities(cubical, star, state) for state in pair), axis=1)
        for pair in states
    )
    frames = list(planar_render.spin_frames(cubical, positions, densities))
    expected_width = 2 * planar_render.n_pixels + planar_render.panel_gap
    assert len(frames) == 2 and frames[0].shape == (planar_render.n_pixels, expected_width, 3)
