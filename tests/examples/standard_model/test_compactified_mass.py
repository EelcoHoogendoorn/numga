"""Compactified-mass fermion algebra, Skyrmion spectral flow, 3D volumetric rendering, and planar
`MultiChain` Landau levels, spin–orbit splitting, and mass-vortex zero modes on `Cubical.torus`."""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.compactified_mass import (
    core,
    landau_scenarios,
    numerical,
    planar,
    planar_render,
    render,
    scenarios,
    spin_orbit_scenarios,
    vortex_scenarios,
    zitterbewegung_scenarios,
)
from numga import stack
from numga.topology import Cubical


def test_algebra_duality_sector_decomposition_and_electron_dispersion():
    # Positive-definite complementary duality map pairs every even basis blade with +1 and zero off-diagonal.
    duality_pairing = (core.fermion_duality(core.Fermion) & core.Fermion).select[0]
    duality_mat = np.asarray(duality_pairing.kernel).reshape(128, 128)
    assert np.max(np.abs(duality_mat - np.eye(128))) < 1e-12

    # Closed-form eight-element orthonormal basis spans the 16-real-dim irreducible sector (P=+, R=+, Q=+).
    g_re = (core.sector_dual_basis[:, None] & core.sector_basis[None, :]).select[0]
    g_im = (core.sector_dual_basis[:, None] & core.sector_basis_i[None, :]).select[0]
    assert ((g_re - np.eye(8)).abs() < 1e-12).all()
    assert (g_im.abs() < 1e-12).all()
    assert ((core.chiral_phase(core.sector_basis) - core.charge_plane * core.sector_basis).scalar_norm_squared() < 1e-12).all()

    # Static linear extensors chiral_phase and spin_z satisfy J^2 = -1 and S_z^2 = 1/4.
    probe = core.sector_basis[0] + 0.5 * core.sector_basis_i[2] - 0.3 * core.sector_basis[4]
    assert (core.chiral_phase(core.chiral_phase(probe)) + probe).scalar_norm_squared() < 1e-12
    assert (core.spin_z(core.spin_z(probe)) - 0.25 * probe).scalar_norm_squared() < 1e-12

    # Intrinsic spacetime probability four-current reads density on t and spatial flux on x, y, z.
    current = core.probability_current(probe)
    probe_density = (core.fermion_duality(probe) & probe).select[0]
    assert ((core.mv.t & current) - probe_density).abs() < 1e-12
    assert ((core.mv.x & current) - (core.fermion_duality(probe) & (core.mv.xt * probe)).select[0]).abs() < 1e-12

    # Free electron dispersion in real geometric algebra with rotor mass direction: L(L(state)) == -(p^2 + M^2) * state.
    momentum = 0.8 * core.mv.x - 1.1 * core.mv.y + 0.5 * core.mv.z
    mass = 1.7
    mass_angle = 0.73
    mass_rotor = (core.charge_plane * (-mass_angle / 2)).exp()
    n_const = mass_rotor >> core.mv.s
    zero_pot = scenarios.zero_potential
    gen1 = core.compactified_generator(
        n_const, mass, core.sector_basis, momentum * (core.charge_plane * core.sector_basis), zero_pot
    )
    gen2 = core.compactified_generator(
        n_const, mass, gen1, momentum * (core.charge_plane * gen1), zero_pot
    )
    assert ((gen2 + ((momentum | momentum) + mass ** 2) * core.sector_basis).scalar_norm_squared() < 1e-12).all()

    # Opposite charge-conjugate sector Q = -1 flips sign between charge_plane * L and chiral_phase(L).
    basis_neg, _, _ = core.sector_orthonormal_basis(1, 1, -1)
    assert ((core.chiral_phase(basis_neg) + core.charge_plane * basis_neg).scalar_norm_squared() < 1e-12).all()
    gen_neg = core.compactified_generator(
        n_const, mass, basis_neg, momentum * (core.charge_plane * basis_neg), -core.mv.t
    )
    assert ((core.charge_plane * gen_neg + core.chiral_phase(gen_neg)).scalar_norm_squared() < 1e-12).all()


def test_mirrors_chiral_parity_and_u1_gauge_covariance():
    # Spatial mirror reflects x while preserving mass axes and U(1) charge plane sa, flipping xyzt.
    assert ((core.spatial_mirror >> core.mv.x) + core.mv.x).scalar_norm_squared() < 1e-12
    assert ((core.spatial_mirror >> core.mv.s) - core.mv.s).scalar_norm_squared() < 1e-12
    assert ((core.spatial_mirror >> core.charge_plane) - core.charge_plane).scalar_norm_squared() < 1e-12
    assert ((core.spatial_mirror >> core.spacetime_pseudoscalar) + core.spacetime_pseudoscalar).scalar_norm_squared() < 1e-12

    # Electron charge-conjugation mirror a leaves n = s fixed and reverses the U(1) charge plane sa.
    assert ((core.charge_mirror >> core.mv.s) - core.mv.s).scalar_norm_squared() < 1e-12
    assert ((core.charge_mirror >> core.charge_plane) + core.charge_plane).scalar_norm_squared() < 1e-12

    # Pion parity ade leaves s fixed and negates (a, d, e); combined chiral parity xade flips both pseudoscalars.
    assert ((core.pion_parity >> core.mv.s) - core.mv.s).scalar_norm_squared() < 1e-12
    assert ((core.pion_parity >> core.mv.a) + core.mv.a).scalar_norm_squared() < 1e-12
    assert ((core.chiral_parity >> core.spacetime_pseudoscalar) + core.spacetime_pseudoscalar).scalar_norm_squared() < 1e-12
    assert ((core.chiral_parity >> core.mass_pseudoscalar) + core.mass_pseudoscalar).scalar_norm_squared() < 1e-12

    # Exact U(1) gauge covariance under left-acting exp(phase * sa) over a wound B = +1 Skyrmion.
    cubical = Cubical.torus((5, 5, 5))
    lengths = (5.0, 5.0, 5.0)
    mass_field, fermion, potential, gauge_phase, grad_phase = scenarios.gauge_probe_scene(cubical, lengths, 1.1, 3)
    rotor = (core.charge_plane * gauge_phase).exp()

    deriv_before = numerical.spectral_derivative(fermion, core.space_axes, cubical, lengths)
    h_before = core.chiral_phase(core.compactified_generator(mass_field, 1.6, fermion, deriv_before, potential))
    fermion_gauged = rotor * fermion
    deriv_after = numerical.spectral_derivative(fermion_gauged, core.space_axes, cubical, lengths)
    h_after = core.chiral_phase(
        core.compactified_generator(mass_field, 1.6, fermion_gauged, deriv_after, potential + grad_phase)
    )
    assert ((h_after - rotor * h_before).scalar_norm_squared() < 1e-12).all()


def test_skyrmion_isospectral_parity_torque_and_2d_vortex():
    cubical = Cubical.torus((5, 5, 5))
    lengths = (5.0, 5.0, 5.0)
    volume = core.cell_volume(cubical, lengths)
    zero_pot = scenarios.zero_potential
    mass = 1.6

    # Wedge baryon charge reverses under spatial x-mirror.
    n_b1 = scenarios.skyrmion_mass_field(1, cubical, lengths, 1.25, np.pi)
    b1_charge = core.baryon_density(n_b1, numerical.spectral_gradient(n_b1, cubical, lengths)).sites.sum() * volume
    n_bm1 = scenarios.skyrmion_mass_field(-1, cubical, lengths, 1.25, np.pi)
    bm1_charge = core.baryon_density(n_bm1, numerical.spectral_gradient(n_bm1, cubical, lengths)).sites.sum() * volume
    assert b1_charge > 0.5
    assert (b1_charge + bm1_charge).abs() < 1e-10

    # Exact isospectral agreement with 7D classic two-flavour chiral quarks and B = -1 mirror symmetry.
    init_3d = scenarios.sector_seed_modes(cubical, 8, 7, single_flavour=False)
    ev_c, modes_c, res_c, mn_c = core.solve_compactified_modes(
        n_b1, mass, cubical, lengths, zero_pot, init_3d, 0.0, 6, 1e-4, 80, False, (1, 1, 1),
    )
    ev_m1, _, res_m1, mn_m1 = core.solve_compactified_modes(
        n_bm1, mass, cubical, lengths, zero_pot, init_3d, 0.0, 6, 1e-4, 80, False, (1, 1, 1),
    )
    init_ref = scenarios.reference_seed_modes(cubical, 8, 7)
    ev_ref, _, res_ref, mn_ref = core.solve_reference_chiral_quarks(n_b1, mass, cubical, lengths, init_ref, 6, 1e-4, 80)
    valid_c = (mn_c > 0.5) & (res_c < 5e-3)
    valid_ref = (mn_ref > 0.5) & (res_ref < 5e-3)
    valid_m1 = (mn_m1 > 0.5) & (res_m1 < 5e-3)
    e_c = np.sort(ev_c[valid_c].to_array())
    e_ref = np.sort(ev_ref[valid_ref].to_array())
    e_m1 = np.sort(ev_m1[valid_m1].to_array())
    assert np.max(np.abs(e_c[:4] - e_ref[:4])) < 1e-4
    assert np.max(np.abs(e_c[:4] + e_m1[::-1][:4])) < 1e-4

    # Bound valence quark exerts outward variational pressure (-dE/dR > 0) on the compact mass sphere.
    e_valid = ev_c[valid_c]
    val_state = modes_c[valid_c][int(e_valid.abs().argmin())]
    force = core.variational_mass_force(n_b1, mass, val_state)
    eps = 1e-3
    dn_dr = (
        scenarios.skyrmion_mass_field(1, cubical, lengths, 1.25 + eps, np.pi)
        - scenarios.skyrmion_mass_field(1, cubical, lengths, 1.25 - eps, np.pi)
    ) / (2 * eps)
    outward_pressure = (force | dn_dr).sites.sum() * volume
    assert outward_pressure > 0.5

    # Pure-real Strang-split staggered leapfrog preserves probability norm with zero secular drift.
    norm_before = (core.fermion_duality(val_state) & val_state).select[0].sites.sum() * volume
    stepped = core.leapfrog_step(val_state, n_b1, mass, zero_pot, cubical, lengths, 0.1)
    norm_after = (core.fermion_duality(stepped) & stepped).select[0].sites.sum() * volume
    assert (norm_after - norm_before).abs() < 1e-4

    # 2D Jackiw-Rossi vortex in the (s, a) electron circle traps exact E = 0 zero modes.
    cubical_2d = Cubical.torus((7, 7))
    lengths_2d = (8.0, 8.0)
    n_vortex = scenarios.vortex_mass_field_2d(cubical_2d, lengths_2d, 0.30)
    init_2d = scenarios.sector_seed_modes(cubical_2d, 8, 11, single_flavour=False)
    ev_2d, _, res_2d, mn_2d = core.solve_compactified_modes(
        n_vortex, 2.0, cubical_2d, lengths_2d, zero_pot, init_2d, 0.0, 4, 1e-4, 80, False, (1, 1, 1),
    )
    valid_2d = (mn_2d > 0.5) & (res_2d < 5e-3)
    assert ev_2d[valid_2d].abs().min() / 2.0 < 1e-3


def test_chart_and_small_3d_volumetric_render():
    mr = np.array([0.8, 1.93, 2.8])
    as_scalar = lambda arr: core.mv.scalar(jnp.asarray(arr, dtype=jnp.float64)[..., None])
    fig = render.spectral_flow_figure(
        mr,
        as_scalar([0.8, 0.0, -0.5]),
        as_scalar([-0.9, -0.7, -0.6]),
        as_scalar([-0.8, 0.0, 0.5]),
        as_scalar([0.95, 0.9, 0.88]),
        as_scalar([-0.95, -0.9, -0.88]),
        as_scalar([0.8, 0.0, -0.5]),
        1.93 * core.mv.scalar(),
    )
    plt.close(fig)

    cubical = Cubical.torus((5, 5, 5))
    lengths = (6.6, 6.6, 6.6)
    n_b2 = scenarios.skyrmion_mass_field(2, cubical, lengths, 1.5, np.pi)
    state_pair = (stack((core.sector_basis[0], core.sector_basis[0]), axis=0)[:, None] * jnp.ones((2, cubical.n_vertices))).field()
    frame = next(render.electron_to_baryon_frames(cubical, stack((n_b2, n_b2), axis=0), [state_pair], 3.3, 32))
    assert frame.shape == (32, 2 * 32 + render.panel_gap, 3)
    assert frame.dtype == np.uint8


def test_planar_landau_levels_run_and_draw():
    cubical = Cubical.torus((8, 8))
    positions = planar.smv.vector(cubical.coordinates.astype(float)).dual().field()
    eigenvalues = planar.landau_levels(cubical, 1.0, 1, 24)
    assert eigenvalues.shape == (24,)
    energies = (0.01 + eigenvalues).square_root()
    assert ((energies[:planar.n_copies] - 0.1).abs() < 0.01).all()
    plt.close(planar_render.levels_figure(energies, 0.1, 2 * np.pi / 64))
    plt.close(planar_render.links_figure(cubical, positions, 1.0, planar.landau_link_angles(cubical, 1)))


def test_a_winding_mass_holds_levels_and_draws():
    cubical = Cubical.torus((8, 8))
    positions = planar.smv.vector(cubical.coordinates.astype(float)).dual().field()
    masses = vortex_scenarios.winding_masses(cubical)
    energies, electron_sets = planar.winding_mass_levels(cubical, vortex_scenarios.spacing, masses, 16)
    assert energies.shape == (len(vortex_scenarios.windings), 16)
    vertex_masses = stack([case[0] for case in masses])
    densities = stack([planar.vertex_densities(cubical, electrons).sum(axis=0) for electrons in electron_sets])
    plt.close(planar_render.masses_figure(cubical, positions, vertex_masses, vortex_scenarios.mass))
    plt.close(planar_render.gap_figure(vortex_scenarios.windings, energies, vortex_scenarios.mass))
    plt.close(planar_render.densities_figure(cubical, positions, densities))


def test_a_mixed_well_binds_levels_and_draws():
    cubical = Cubical.torus((8, 8))
    box_span = 8.0 * spin_orbit_scenarios.spacing
    positions, well = spin_orbit_scenarios.round_well(cubical)
    masses = [well.map(lambda c, f=float(frac): spin_orbit_scenarios.mass + f * c) for frac in spin_orbit_scenarios.fractions]
    potentials = [well.map(lambda c, f=float(frac): (1.0 - f) * c) for frac in spin_orbit_scenarios.fractions]
    energies, electron_sets = planar.well_levels(
        cubical, spin_orbit_scenarios.spacing, masses, potentials,
        spin_orbit_scenarios.mass - spin_orbit_scenarios.depth, 8,
    )
    alignments = stack([
        planar.orbit_spin_alignments(cubical, spin_orbit_scenarios.spacing, positions, box_span, electrons)
        for electrons in electron_sets
    ])
    assert energies.shape == alignments.shape == (len(spin_orbit_scenarios.fractions), 8)
    densities = planar.vertex_densities(cubical, electron_sets[0])
    plt.close(planar_render.densities_figure(cubical, positions, densities))
    plt.close(planar_render.splittings_figure(spin_orbit_scenarios.fractions, alignments[:, 0]))


def test_free_fermion_has_one_energy_for_every_direction_of_the_mass():
    energies = scenarios.dispersion_relation()
    assert energies.shape == (len(scenarios.mass_directions), len(scenarios.relation_momenta))
    assert ((energies ** 2 - scenarios.relation_momenta ** 2 - scenarios.relation_mass ** 2).abs() < 1e-12).all()
    plt.close(render.relation_figure(scenarios.relation_momenta, energies, scenarios.relation_mass))


def test_zitterbewegung_packets_step_and_draw():
    cubical = Cubical.torus((8, 12))
    places, envelope = zitterbewegung_scenarios.packet_setup(cubical)
    initial = planar.boosted_packets(
        cubical, places, envelope, zitterbewegung_scenarios.mass, zitterbewegung_scenarios.rapidity,
    )
    states = list(planar.electron_states(
        cubical, zitterbewegung_scenarios.spacing, zitterbewegung_scenarios.mass,
        initial, zitterbewegung_scenarios.step, 2, 1,
    ))
    heights = planar.packet_centres(places, states)
    assert heights.shape == (3, 2)
    frame = next(planar_render.packet_frames(cubical, places[0], states[:1]))
    assert frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3
    plt.close(planar_render.centres_figure(np.arange(3) * zitterbewegung_scenarios.step, heights))
