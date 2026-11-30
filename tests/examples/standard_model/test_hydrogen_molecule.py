"""Eight-dimensional real covalent hydrogen molecule algebra, molecular orbital symmetries, Skyrme
kinetic duality, coupled two-way conservation, volumetric rendering coverage, and planar Cubical
MultiChain covalent bond coverage."""

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.hydrogen_molecule import core, planar, planar_render, planar_scenarios, render, scenarios
from numga.topology import Cubical


def test_real_electron_subspace_and_molecular_symmetries():
    # Unified 8D algebra uses collision-free mass sphere s+a+d+e+ with chiral turning planes (de, ea, ad).
    assert (core.mv.de * core.mv.ea + core.mv.ad).scalar_norm_squared() < 1e-28
    assert (core.mv.de * core.mv.ea * core.mv.ad - 1.0).abs() < 1e-14

    # Rest electron seed is unit-normalized, satisfies parity == +1, axial C_2x == +1, and lies in the 8D electron sector.
    seed = core.rest_seed                                                     # [] Electron+
    assert ((core.electron_duality(seed) & seed).select[0] - 1.0).abs() < 1e-14
    parity_diff = core.parity_sign(seed) - seed                               # [] Electron+
    assert (core.electron_duality(parity_diff) & parity_diff).select[0] < 1e-28
    axial_diff = core.axial_rotation(seed) - seed                             # [] Electron+
    assert (core.electron_duality(axial_diff) & axial_diff).select[0] < 1e-28
    sector_diff = core.electron_sector(seed) - seed                           # [] Electron+
    assert (core.electron_duality(sector_diff) & sector_diff).select[0] < 1e-28

    # Spatial inversion parity and axial rotation C_2x commute identically with dirac_hamiltonian.
    cubical, lengths = scenarios.make_torus(9, 10.0)
    params = scenarios.cinema_parameters(2.0, 2.0)
    proton_pair = scenarios.proton_pair_field(3.6, 1.3, cubical, lengths)     # Chiral+[V]
    phi_nuclear = core.numerical.poisson(core.nuclear_charge_density(proton_pair, 2.0, cubical, lengths), cubical, lengths)
    effective_potential = -params.alpha_em * phi_nuclear                      # Scalar+[V]
    bonding = scenarios.trial_molecular_orbital(3.6, 1.8, +1, cubical, lengths)       # Electron+[V]
    antibonding = scenarios.trial_molecular_orbital(3.6, 1.8, -1, cubical, lengths)   # Electron+[V]

    # Parity projection preserves exact +1 / -1 eigenvalues under dirac_hamiltonian and forces a midplane node on sigma_u*.
    h_bonding = core.dirac_hamiltonian(bonding, params.electron_mass, effective_potential, cubical, lengths)
    h_antibonding = core.dirac_hamiltonian(antibonding, params.electron_mass, effective_potential, cubical, lengths)
    err_bonding = core.parity_symmetry_project(h_bonding, +1.0, cubical) - h_bonding
    err_antibonding = core.parity_symmetry_project(h_antibonding, -1.0, cubical) - h_antibonding
    assert (core.electron_duality(err_bonding) & err_bonding).select[0].batch().max() < 1e-24
    assert (core.electron_duality(err_antibonding) & err_antibonding).select[0].batch().max() < 1e-24

    mid = cubical.shape[0] // 2
    midplane = cubical.coordinates[:, 0] == mid
    assert core.upper_electron_density(antibonding).batch()[midplane].max() < 1e-28
    assert core.upper_electron_density(bonding).batch()[cubical.n_vertices // 2] > 1e-4


def test_skyrme_duality_baryon_winding_and_coupled_conservation():
    cubical, lengths = scenarios.make_torus(9, 10.0)
    params_h2 = scenarios.local_parameters(2.0, 2.0)
    params_bare = scenarios.local_parameters(0.0, 2.0)

    # Skyrme inertia duality map is symmetric positive-definite and inverts Momentum- -> Turning+ cleanly.
    proton_pair, initial_momentum = scenarios.boosted_proton_pair(4.0, 0.04, 1.65, params_h2, cubical, lengths)
    inertia = core.skyrme_inertia(proton_pair, params_h2, cubical, lengths)   # [V] Momentum- <- Turning+
    rate = inertia.solve(initial_momentum.batch()).field()                    # Turning+[V]
    momentum_residual = inertia(rate.batch()).field() - initial_momentum      # Momentum-[V]
    assert ((momentum_residual & core.turning_axes[0]).squared() + (momentum_residual & core.turning_axes[1]).squared()).batch().max() < 1e-24
    assert core.skyrme_kinetic_energy(proton_pair, rate, params_h2, cubical, lengths) > 0
    assert core.baryon_number(proton_pair, cubical, lengths) > 1.7

    # Bonding sigma_g sits strictly below antibonding sigma_u* with exact zero midplane density on sigma_u*.
    bonding, ev_bonding, res_bonding = core.solve_electron_orbital(
        proton_pair, scenarios.trial_molecular_orbital(4.0, scenarios.local_bohr_radius, +1, cubical, lengths),
        params_h2, +1.0, 14, cubical, lengths,
    )
    antibonding, ev_antibonding, res_antibonding = core.solve_electron_orbital(
        proton_pair, scenarios.trial_molecular_orbital(4.0, scenarios.local_bohr_radius, -1, cubical, lengths),
        params_h2, -1.0, 14, cubical, lengths,
    )
    assert ev_bonding < ev_antibonding
    assert res_bonding < 5e-2
    assert res_antibonding < 5e-2
    assert core.upper_electron_density(antibonding).batch()[cubical.n_vertices // 2] < 1e-24

    # Live zero-damping coupled symplectic evolution conserves total energy, electron norm, and baryon winding.
    states = list(core.coupled_evolution(proton_pair, initial_momentum, bonding, params_h2, cubical, lengths, 0.04, 2, 3, 0.0))
    energy_start, _, _, _ = core.total_energy(*states[0], params_h2, cubical, lengths)
    energy_end, _, _, _ = core.total_energy(*states[-1], params_h2, cubical, lengths)
    assert ((energy_end - energy_start) / energy_start.abs()).abs() < 1e-4
    final_electron = states[-1][2]                                            # Electron+[V]
    electron_norm = core.electron_inner(final_electron, final_electron, cubical, lengths)
    assert (electron_norm - 1.0).abs() < 1e-5
    baryon_start = core.baryon_number(states[0][0], cubical, lengths)
    baryon_end = core.baryon_number(states[-1][0], cubical, lengths)
    assert baryon_end > 1.7
    assert (baryon_end - baryon_start).abs() < 2e-2

    # Bare proton pair also evolves cleanly with zero electrons.
    bare_states = list(core.coupled_evolution(proton_pair, initial_momentum, bonding, params_bare, cubical, lengths, 0.04, 2, 2, 0.0))
    assert len(bare_states) == 2


def test_volumetric_rendering_and_verification_chart_coverage():
    cubical, lengths = scenarios.make_torus(9, 10.0)
    params_h2 = scenarios.cinema_parameters(2.0, 2.0)
    proton_pair, initial_momentum = scenarios.boosted_proton_pair(3.6, 0.0, 1.3, params_h2, cubical, lengths)
    bonding = scenarios.trial_molecular_orbital(3.6, 1.8, +1, cubical, lengths)
    antibonding = scenarios.trial_molecular_orbital(3.6, 1.8, -1, cubical, lengths)

    # Side-by-side stationary-eye frame renders to exact native RGB dimensions without disk writes.
    frame = next(
        render.bonding_vs_antibonding_frames(
            [(proton_pair, initial_momentum, bonding)],
            [(proton_pair, initial_momentum, antibonding)],
            cubical, lengths, panel_width=32, panel_height=32,
        )
    )
    assert frame.shape == (32, 66, 3)
    assert frame.dtype == np.uint8

    # Three-panel Morse verification figure builds cleanly from Scalar extensors without saving.
    seps = np.array([2.8, 4.4, 6.4])
    times = np.array([0.0, 1.0, 2.0])
    one = core.mv.scalar()                                                    # [] Scalar+
    fig = render.morse_verification_figure(
        seps,
        one * np.array([0.40, 0.06, 0.01]),
        one * np.array([0.35, -0.02, 0.00]),
        one * np.array([0.60, 0.24, 0.17]),
        times,
        one * np.array([6.4, 6.6, 7.0]),
        one * np.array([6.4, 5.8, 5.1]),
        one * np.array([6.4, 6.7, 7.2]),
        one * np.array([0.0, 1e-7, 2e-7]),
        one * np.array([2.0, 2.0, 2.0]),
        one * np.array([0.002, 0.005, 0.007]),
        one * np.array([0.0, 0.0, 0.0]),
    )
    plt.close(fig)


def test_planar_bond_levels_and_pictures():
    cubical = Cubical.torus((10, 10))
    positions = planar_scenarios.vertex_positions(cubical)
    steps_apart = np.array([2, 4])
    levels, states_list, repulsion, hamiltonians, cell_potentials = planar_scenarios.bond_levels(cubical, steps_apart)
    assert (levels[:, 0] < levels[:, 1]).all()

    bonding_seed, antibonding_seed = planar_scenarios.standing_orbital_seeds(cubical, positions, int(steps_apart[0]))
    bonding_orbital = planar.project_standing_orbital(states_list[0].map(lambda c: c[:planar.n_copies]), bonding_seed)
    antibonding_orbital = planar.project_standing_orbital(states_list[0].map(lambda c: c[planar.n_copies:]), antibonding_seed)
    mid = int(np.ravel_multi_index(np.array(cubical.shape) // 2, cubical.shape))
    antibonding_mid = antibonding_orbital[0].batch()[mid]
    bonding_mid = bonding_orbital[0].batch()[mid]
    assert (planar.electron_metric(antibonding_mid) & antibonding_mid).select[0] < 1e-10
    assert (planar.electron_metric(bonding_mid) & bonding_mid).select[0] > 1e-4

    proton_places = positions.batch()[planar_scenarios.proton_indices(cubical, np.array([int(steps_apart[0])]))[0]]
    states = planar.orbital_states(
        hamiltonians[0], cell_potentials[0], planar_scenarios.charge, (bonding_orbital, antibonding_orbital), levels[0], 2, 1,
    )
    frames = list(planar_render.orbital_frames(cubical, positions, proton_places, states))
    assert len(frames) == 2
    assert frames[0].dtype == np.uint8
    plt.close(planar_render.energies_figure(steps_apart * planar_scenarios.spacing, levels + repulsion[:, None], planar_scenarios.mass))
