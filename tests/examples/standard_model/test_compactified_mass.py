"""Compactified-mass fermion algebra, a fermion held on the cells of a three-dimensional `Cubical.torus`
with its levels, leapfrog stepping and volumetric rendering, the signed levels of a quark in a winding
solved on the vertices, and planar `MultiChain` Landau levels, spin–orbit splitting, and mass-vortex zero modes."""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.standard_model.compactified_mass import (
    core,
    landau_scenarios,
    planar,
    planar_render,
    render,
    scenarios,
    spin_orbit_scenarios,
    vortex_scenarios,
    zitterbewegung_scenarios,
)
from numga import stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

pytestmark = pytest.mark.memory(gb=3)


def test_algebra_duality_phase_and_electron_dispersion():
    # Positive-definite complementary duality map pairs every unit element of the even field with +1 and zero off-diagonal.
    units = core.mv(core.Fermion, jnp.eye(*2 * core.Fermion.structural_shape))
    duality_pairing = (core.fermion_duality(units)[:, None] & units[None]).select[0]
    assert np.max(np.abs(np.asarray(duality_pairing.to_array()) - np.eye(len(units)))) < 1e-12

    # Static linear extensors chiral_phase and spin_z satisfy J^2 = -1 and S_z^2 = 1/4 on the even field.
    rng = np.random.default_rng(5)
    probes = core.mv(core.Fermion, jnp.asarray(0.1 * rng.normal(size=(3,) + core.Fermion.structural_shape)))
    probe = probes[0]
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
        n_const, mass, probes, momentum * (core.charge_plane * probes), zero_pot
    )
    gen2 = core.compactified_generator(
        n_const, mass, gen1, momentum * (core.charge_plane * gen1), zero_pot
    )
    assert ((gen2 + ((momentum | momentum) + mass ** 2) * probes).scalar_norm_squared() < 1e-10).all()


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

    # U(1) gauge covariance under left-acting exp(phase * sa) for a mass direction off the axes: the turned fermion's
    # derivative follows the product rule, and the potential's shift by the phase gradient cancels the rotor's slope.
    rng = np.random.default_rng(3)
    fermion = core.mv(core.Fermion, jnp.asarray(rng.normal(size=core.Fermion.structural_shape)))
    derivative = core.mv(core.OddFermion, jnp.asarray(rng.normal(size=core.OddFermion.structural_shape)))
    mass_direction = (core.mv.s + 2 * core.mv.a - core.mv.d + 3 * core.mv.e).normalized()
    potential = 0.3 * core.mv.x - 0.2 * core.mv.y + 0.1 * core.mv.z + 0.25 * core.mv.t
    grad_phase = 0.4 * core.mv.x - 0.1 * core.mv.y + 0.3 * core.mv.z
    rotor = (core.charge_plane * 0.37).exp()

    h_before = core.chiral_phase(core.compactified_generator(mass_direction, 1.6, fermion, derivative, potential))
    fermion_gauged = rotor * fermion
    deriv_after = rotor * derivative + grad_phase * (core.charge_plane * fermion_gauged)
    h_after = core.chiral_phase(
        core.compactified_generator(mass_direction, 1.6, fermion_gauged, deriv_after, potential + grad_phase)
    )
    residual = h_after - rotor * h_before
    assert (core.fermion_duality(residual) & residual).select[0] < 1e-18


def test_fermion_on_the_cells_is_skew_symmetric_gauged_and_split():
    mv = core.mv
    # The positive-definite duality pairs every unit element of what a cell holds with +1 and zero off-diagonal.
    units = core.mv(core.CellFermion, jnp.eye(*2 * core.CellFermion.structural_shape))
    pairing = (core.cell_duality(units)[:, None] & units[None]).select[0]
    assert np.abs(np.asarray(pairing.to_array()) - np.eye(len(units))).max() < 1e-14

    cubical = Cubical.torus((5, 5, 5))
    spacing, mass = 1.32, 1.6
    coordinates = core.cell_coordinates(cubical, spacing)
    places = tuple(core.positions(centres) for centres in coordinates)
    well, links = scenarios.electron_well_potential(cubical, spacing, places)
    winding = MultiChain(*(scenarios.skyrmion_mass_field(1, centres, 1.6, np.pi) for centres in coordinates))
    dirac = core.dirac_operator(cubical, spacing, links)
    hamiltonian = core.fermion_hamiltonian(cubical, spacing, links, mass, winding, well)
    seeds = scenarios.seed_block(coordinates, 2.0, 2, 3)
    first, second = seeds.map(lambda chain: chain[0]), seeds.map(lambda chain: chain[1])
    size = core.inner_product(first, first)

    # The gauged spatial operator is skew-adjoint and the Hamiltonian symmetric under the duality.
    assert (core.inner_product(first, dirac(second)) + core.inner_product(dirac(first), second)).abs() < 1e-12 * size
    assert (core.inner_product(first, hamiltonian(second)) - core.inner_product(hamiltonian(first), second)).abs() < 1e-12 * size

    # Turning every cell by the rotor at its anchor vertex and every link by the rotors at its two ends turns the image.
    phase = core.mv.scalar(jnp.asarray(0.4 * np.sin(coordinates[0][:, :1]) * np.cos(coordinates[0][:, 1:2]))).field()
    gauge = cubical.anchor(MultiChain(phase)).map(lambda angle: (mv.sa * angle).exp())
    turned_links = (mv.sa * -(cubical.d[0] * phase)).exp() * links
    turned_hamiltonian = core.fermion_hamiltonian(cubical, spacing, turned_links, mass, winding, well)
    residual = turned_hamiltonian(gauge * first) - gauge * hamiltonian(first)
    assert core.inner_product(residual, residual) < 1e-20 * size

    # Without a potential the leapfrog's split anticommutes with the Hamiltonian, so its levels come in pairs of
    # opposite energy, whichever way the mass direction winds.
    free = MultiChain.zeros(core.context, cubical.n_elements, core.Scalar)
    unit_links = (mv.sa * np.zeros(cubical.n_elements[1])).exp()
    unbound = core.fermion_hamiltonian(cubical, spacing, unit_links, mass, winding, free)
    split = ChainMap.parity(cubical.n_elements) * (mv.t * core.CellFermion * mv.t.inverse())
    mirrored = split(unbound(first)) + unbound(split(first))
    assert core.inner_product(mirrored, mirrored) < 1e-20 * size

    # One wave along x on the vertices alone has the lattice's dispersion `E^2 = (2 sin(k h / 2) / h)^2 + M^2`,
    # for a mass direction between all four axes.
    tilted = (mv.s + mv.a + mv.d + mv.e) / 2
    uniform = MultiChain(*((tilted * np.ones(len(centres))).field() for centres in coordinates))
    free_hamiltonian = core.fermion_hamiltonian(cubical, spacing, unit_links, mass, uniform, free)
    wavenumber = 2.0 * np.pi / (cubical.shape[0] * spacing)
    profile = ((mv.x & places[0]) * wavenumber).cos()                         # Scalar+[V]
    empty = MultiChain.zeros(core.context, cubical.n_elements, core.CellFermion)
    plane_wave = MultiChain(
        (profile * (mv.scalar() + mv.ta)).batch().retyped(core.CellFermion).field(), empty[1], empty[2], empty[3],
    )
    squared = free_hamiltonian(free_hamiltonian(plane_wave))
    rayleigh = core.inner_product(plane_wave, squared) / core.inner_product(plane_wave, plane_wave)
    assert (rayleigh - ((2.0 * np.sin(0.5 * wavenumber * spacing) / spacing) ** 2 + mass ** 2)).abs() < 1e-12


def test_bound_electron_on_the_cells_turns_circles_steps_and_draws():
    mv = core.mv
    cubical = Cubical.torus((5, 5, 5))
    spacing, mass = 1.32, 1.6
    coordinates = core.cell_coordinates(cubical, spacing)
    places = tuple(core.positions(centres) for centres in coordinates)
    well, links = scenarios.electron_well_potential(cubical, spacing, places)
    mass_direction = MultiChain(*(scenarios.uniform_mass_field(len(centres)) for centres in coordinates))
    hamiltonian = core.fermion_hamiltonian(cubical, spacing, links, mass, mass_direction, well)
    seeds = scenarios.seed_block(coordinates, scenarios.electron_well_radius, 40, 7)
    energies, states, residuals = core.fermion_levels(hamiltonian, cubical, spacing, mass, seeds, 32, 25, 1e-4, 1e-2)
    levels = scenarios.degenerate_levels(energies, scenarios.level_tolerance * mass)
    assert len(levels) >= 2
    assert ((energies > 0.0) & (energies < mass)).all()

    # A bound state stepped by the staggered leapfrog stays close to the same state turned in the charge plane.
    lowest = states.map(lambda chain: chain[0])
    n_samples, n_substeps = 3, 20
    step = 0.5 * np.pi / float(energies[0].to_array()) / ((n_samples - 1) * n_substeps)
    stepped = list(core.fermion_states(hamiltonian, cubical, well, lowest, step, n_substeps, n_samples))
    difference = stepped[-1] - (mv.sa * (-0.5 * np.pi)).exp() * lowest
    assert core.inner_product(difference, difference).square_root() < 5e-2
    assert (core.inner_product(stepped[-1], stepped[-1]) - 1.0).abs() < 1e-2

    # A superposition of a state of the lowest level and one of the highest found is a unit fermion, stepped beside
    # itself and drawn.
    circling, strength = core.orbiting_superposition(
        states.map(lambda chain: chain[levels[0]]), states.map(lambda chain: chain[levels[-1]]), places, 1, 0.72, 0.69,
    )
    assert strength > 0.0
    assert (core.inner_product(circling, circling) - 1.0).abs() < 1e-10
    bound = scenarios.BoundFermion(mass_direction, well, hamiltonian, circling)
    drawn, crash_mark = scenarios.recorded_frames(scenarios.unitary_comparison_run(cubical, bound, bound, 2, 0.2, 2), 2)
    assert not crash_mark
    vertex_directions = stack((mass_direction[0], mass_direction[0]))
    frame = next(render.electron_to_baryon_frames(cubical, vertex_directions, drawn, 2.5 * spacing, 32))
    assert frame.shape == (32, 2 * 32 + render.panel_gap, 3)
    assert frame.dtype == np.uint8


def test_winding_reverses_under_a_mirror_and_signed_valence_level_on_the_vertices():
    cubical = Cubical.torus((5, 5, 5))
    lengths = (5.0, 5.0, 5.0)
    volume = core.cell_volume(cubical, lengths)
    zero_pot = scenarios.zero_potential
    mass = 1.6
    coordinates = core.site_coordinates(cubical, lengths)

    # The winding of the mass direction through the cubes reverses under spatial x-mirror.
    n_b1 = scenarios.skyrmion_mass_field(1, coordinates, 1.25, np.pi)
    n_bm1 = scenarios.skyrmion_mass_field(-1, coordinates, 1.25, np.pi)
    b1_charge = core.baryon_winding(n_b1, cubical).sites.sum()
    bm1_charge = core.baryon_winding(n_bm1, cubical).sites.sum()
    assert b1_charge > 0.5
    assert (b1_charge + bm1_charge).abs() < 1e-10

    # The valence level, its sign read by the chiral phase with the whole even field on the vertices, reverses under
    # the B = -1 mirror.
    n_copies = core.n_copies
    init_3d = scenarios.even_seed_modes(cubical, 2 * n_copies, 7)
    ev_c, modes_c, res_c, mn_c = core.solve_compactified_modes(
        n_b1, mass, cubical, lengths, zero_pot, init_3d, 0.0, n_copies, 1e-4, 80,
    )
    ev_m1, _, res_m1, mn_m1 = core.solve_compactified_modes(
        n_bm1, mass, cubical, lengths, zero_pot, init_3d, 0.0, n_copies, 1e-4, 80,
    )
    valid_c = (mn_c > 0.5) & (res_c < 5e-3)
    valid_m1 = (mn_m1 > 0.5) & (res_m1 < 5e-3)
    e_c = ev_c[valid_c].to_array()
    e_m1 = ev_m1[valid_m1].to_array()
    valence = e_c[np.abs(e_c).argmin()]
    assert abs(valence + e_m1[np.abs(e_m1).argmin()]) < 1e-3
    assert np.sum(np.abs(e_c - valence) < 1e-3) == n_copies

    # Bound valence quark exerts outward variational pressure (-dE/dR > 0) on the compact mass sphere.
    e_valid = ev_c[valid_c]
    val_state = modes_c[valid_c][int(e_valid.abs().argmin())]
    force = core.variational_mass_force(n_b1, mass, val_state)
    eps = 1e-3
    dn_dr = (
        scenarios.skyrmion_mass_field(1, coordinates, 1.25 + eps, np.pi)
        - scenarios.skyrmion_mass_field(1, coordinates, 1.25 - eps, np.pi)
    ) / (2 * eps)
    outward_pressure = (force | dn_dr).sites.sum() * volume
    assert outward_pressure > 0.5


def test_spectral_flow_chart_draws():
    mr = np.array([0.8, 1.93, 2.8])
    as_scalar = lambda arr: core.mv.scalar(jnp.asarray(arr, dtype=jnp.float64)[..., None])
    fig = render.spectral_flow_figure(
        mr,
        as_scalar([0.8, 0.0, -0.5]),
        as_scalar([-0.9, -0.7, -0.6]),
        as_scalar([-0.8, 0.0, 0.5]),
        as_scalar([0.95, 0.9, 0.88]),
        as_scalar([-0.95, -0.9, -0.88]),
        1.93 * core.mv.scalar(),
    )
    plt.close(fig)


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
