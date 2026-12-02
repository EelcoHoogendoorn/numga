"""Coverage tests for a covalent hydrogen molecule: the electron's duality, Hamiltonian and molecular
symmetries on the cells of a cubical torus, Skyrme kinetic duality, coupled two-way conservation,
volumetric rendering, and the planar bond."""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.hydrogen_molecule import core, numerical, planar, planar_render, planar_scenarios, render, scenarios
from numga.chains import MultiChain
from numga.topology import Cubical


def test_electron_duality_hamiltonian_and_molecular_symmetries():
    # Unified 8D algebra uses collision-free mass sphere s+a+d+e+ with chiral turning planes (de, ea, ad).
    assert (core.mv.de * core.mv.ea + core.mv.ad).scalar_norm_squared() < 1e-28
    assert (core.mv.de * core.mv.ea * core.mv.ad - 1.0).abs() < 1e-14

    # The duality is unit positive definite on the four internal blades, and the rest electron is a unit of parity +1.
    blades = core.context.extensor(core.Electron, jnp.eye(4, dtype=jnp.float64))   # [4] Electron+
    assert ((core.electron_duality(blades) & blades).select[0] - 1.0).abs().max() < 1e-14
    seed = core.at_rest                                                       # [] Electron+
    assert ((core.electron_duality(seed) & seed).select[0] - 1.0).abs() < 1e-14
    parity_diff = core.rest_parity(seed) - seed                               # [] Electron+
    assert (core.electron_duality(parity_diff) & parity_diff).select[0] < 1e-28

    # The nuclear potential's lattice Laplacian is the protons' charge up to that charge's mean.
    cubical, spacing = scenarios.make_torus(9, 10.0)
    params = scenarios.cinema_parameters(2.0, 2.0)
    proton_pair = scenarios.proton_pair_field(3.6, 1.3, cubical, spacing)     # Chiral+[V]
    rho_nuclear = core.nuclear_charge_density(proton_pair, 2.0, cubical, spacing)   # Scalar+[V]
    phi_nuclear = numerical.lattice_poisson(rho_nuclear, cubical, spacing)    # Scalar+[V]
    d0 = cubical.d[0]                                                         # Scalar+[E <- V]
    excess = ((d0.adjugate() * d0) * phi_nuclear / spacing ** 2 - 4.0 * np.pi * rho_nuclear).batch()   # [V] Scalar+
    assert excess.max() - excess.min() < 1e-10

    # The Hamiltonian is symmetric under the electron's inner product.
    well = cubical.vertex_average(MultiChain(-params.alpha_em * phi_nuclear))
    hamiltonian = core.free_hamiltonian(cubical, spacing, params.electron_mass) + well
    bonding = scenarios.trial_molecular_orbital(3.6, 1.8, +1, cubical, spacing)
    antibonding = scenarios.trial_molecular_orbital(3.6, 1.8, -1, cubical, spacing)
    h_bonding, h_antibonding = hamiltonian(bonding), hamiltonian(antibonding)
    mixed, h_mixed = bonding + antibonding, h_bonding + h_antibonding
    asymmetry = core.electron_inner(h_mixed, hamiltonian(mixed), cubical, spacing) - core.electron_inner(hamiltonian(h_mixed), mixed, cubical, spacing)
    assert asymmetry.abs() < 1e-12

    # Inversion and the half turn about the bond are exact symmetries of the lattice: they commute with the Hamiltonian.
    err_bonding = core.parity_symmetry_project(h_bonding, +1.0, cubical) - h_bonding
    err_antibonding = core.parity_symmetry_project(h_antibonding, -1.0, cubical) - h_antibonding
    assert core.electron_inner(err_bonding, err_bonding, cubical, spacing) < 1e-24
    assert core.electron_inner(err_antibonding, err_antibonding, cubical, spacing) < 1e-24

    # The positive-energy part of sigma_u* vanishes on the vertices of the midplane, and sigma_g bridges it.
    midplane = cubical.coordinates[:, 0] == cubical.shape[0] // 2
    upper_antibonding = core.positive_energy_part(cubical, antibonding)[0]    # Electron+[V]
    assert (core.electron_duality(upper_antibonding) & upper_antibonding).select[0].batch()[midplane].max() < 1e-28
    assert render.middle_density(core.positive_energy_part(cubical, antibonding), cubical) < 1e-28
    assert render.middle_density(core.positive_energy_part(cubical, bonding), cubical) > 1e-4


def test_skyrme_duality_baryon_winding_and_coupled_conservation():
    cubical, spacing = scenarios.make_torus(9, 10.0)
    params_h2 = scenarios.local_parameters(2.0, 2.0)
    params_bare = scenarios.local_parameters(0.0, 2.0)

    # Skyrme inertia duality map is symmetric positive-definite and inverts Momentum- -> Turning+ cleanly.
    proton_pair, initial_momentum = scenarios.boosted_proton_pair(4.0, 0.04, 1.65, params_h2, cubical, spacing)
    inertia = core.skyrme_inertia(proton_pair, params_h2, cubical, spacing)   # [V] Momentum- <- Turning+
    rate = inertia.solve(initial_momentum.batch()).field()                    # Turning+[V]
    momentum_residual = inertia(rate.batch()).field() - initial_momentum      # Momentum-[V]
    assert ((momentum_residual & core.turning_axes[0]).squared() + (momentum_residual & core.turning_axes[1]).squared()).batch().max() < 1e-24
    assert core.skyrme_kinetic_energy(proton_pair, rate, params_h2, cubical, spacing) > 0
    assert core.baryon_number(proton_pair, cubical, spacing) > 1.7

    # Bonding sigma_g sits strictly below antibonding sigma_u*, whose positive-energy part vanishes at the middle vertex.
    bonding, ev_bonding, res_bonding = core.solve_electron_orbital(
        proton_pair, scenarios.trial_molecular_orbital(4.0, scenarios.local_bohr_radius, +1, cubical, spacing),
        params_h2, +1.0, 14, cubical, spacing,
    )
    antibonding, ev_antibonding, res_antibonding = core.solve_electron_orbital(
        proton_pair, scenarios.trial_molecular_orbital(4.0, scenarios.local_bohr_radius, -1, cubical, spacing),
        params_h2, -1.0, 14, cubical, spacing,
    )
    assert ev_bonding < ev_antibonding
    assert res_bonding < 5e-2
    assert res_antibonding < 5e-2
    assert render.middle_density(core.positive_energy_part(cubical, antibonding), cubical) < 1e-24

    # The state of the bonding level picked for display is a unit state.
    shown = scenarios.displayed_orbital(
        proton_pair, bonding, ev_bonding, +1, params_h2, cubical, spacing, lambda electron: render.edge_readings(electron, cubical, 1), 7,
    )
    assert (core.electron_inner(shown, shown, cubical, spacing) - 1.0).abs() < 1e-8

    # Live zero-damping coupled symplectic evolution conserves total energy, electron norm, and baryon winding.
    states = list(core.coupled_evolution(proton_pair, initial_momentum, bonding, params_h2, cubical, spacing, 0.04, 2, 3, 0.0))
    energy_start, _, _, _ = core.total_energy(*states[0], params_h2, cubical, spacing)
    energy_end, _, _, _ = core.total_energy(*states[-1], params_h2, cubical, spacing)
    assert ((energy_end - energy_start) / energy_start.abs()).abs() < 1e-4
    final_electron = states[-1][2]                                            # MultiChain
    electron_norm = core.electron_inner(final_electron, final_electron, cubical, spacing)
    assert (electron_norm - 1.0).abs() < 1e-5
    # Protons one and a half cells wide are read coarsely by two Gauss points a cube, so their winding holds loosely.
    baryon_start = core.baryon_number(states[0][0], cubical, spacing)
    baryon_end = core.baryon_number(states[-1][0], cubical, spacing)
    assert baryon_end > 1.7
    assert (baryon_end - baryon_start).abs() < 1e-1

    # Bare proton pair also evolves cleanly with zero electrons.
    bare_states = list(core.coupled_evolution(proton_pair, initial_momentum, bonding, params_bare, cubical, spacing, 0.04, 2, 2, 0.0))
    assert len(bare_states) == 2


def test_volumetric_rendering_and_verification_chart_coverage():
    cubical, spacing = scenarios.make_torus(9, 10.0)
    params_h2 = scenarios.cinema_parameters(2.0, 2.0)
    proton_pair, initial_momentum = scenarios.boosted_proton_pair(3.6, 0.0, 1.3, params_h2, cubical, spacing)
    # The free Hamiltonian carries a vertex trial orbital onto the edges, and a quarter turn in the charge plane onto their scalar parts.
    onto_edges = core.mv.sa * core.free_hamiltonian(cubical, spacing, params_h2.electron_mass)
    bonding = onto_edges(scenarios.trial_molecular_orbital(3.6, 1.8, +1, cubical, spacing))
    antibonding = onto_edges(scenarios.trial_molecular_orbital(3.6, 1.8, -1, cubical, spacing))

    # Side-by-side stationary-eye frame renders to exact native RGB dimensions without disk writes.
    frame = next(
        render.bonding_vs_antibonding_frames(
            [(proton_pair, initial_momentum, bonding)],
            [(proton_pair, initial_momentum, antibonding)],
            cubical, spacing, panel_width=32, panel_height=32,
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
        np.array([0.002, 0.005, 0.007]),
        np.array([0.0, 0.0, 0.0]),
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
