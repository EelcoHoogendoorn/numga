"""Tests for real six-dimensional `SU(3)` gluon planes, `Cubical` plaquette gauge covariance,
discrete non-abelian continuity, gauged coboundary adjugate identities, live three-dimensional
gluon collisions, coupled quark-gluon scattering, and volumetric rendering coverage."""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.qcd_dynamics import core, render, scenarios
from numga import stack
from numga.topology import Cubical


def test_su3_cubical_plaquette_covariance_and_gauss_conservation():
    # On a 3x3x3 Cubical.torus, every face's four oriented edges trace a closed 4-cycle so local
    # SU(3) gauge turns transform plaquettes covariantly, yang_mills_kick is divergence-free, and
    # Störmer-Verlet stepping conserves discrete non-abelian Gauss's law.
    rng = np.random.default_rng(42)
    topology = Cubical.torus((3, 3, 3))
    V, E, F, C = topology.n_elements
    spacing = 0.75
    coupling = 1.4
    mass = 0.8

    links = (core.gluons[:, None] * rng.normal(0.0, 0.3, (8, E))).sum(axis=0).exp(n=3).retyped(core.ColorRotor).field()
    gauge = (core.gluons[:, None] * rng.normal(0.0, 0.4, (8, V))).sum(axis=0).exp(n=3).retyped(core.ColorRotor).field()
    tail, head = topology.incidence[1, 0]                                     # Scalar+[E <- V], Scalar+[E <- V]
    origin_f = topology.incidence[2, 0][0]                                    # Scalar+[F <- V]

    transformed_links = ((tail * gauge) * links * (head * gauge).reverse()).batch().retyped(core.ColorRotor).field()
    holonomy = core.plaquettes(topology, links)                               # Even+[F]
    holonomy_transformed = core.plaquettes(topology, transformed_links)       # Even+[F]
    holonomy_covariant = ((origin_f * gauge) * holonomy * (origin_f * gauge).reverse()).batch().retyped(core.ColorRotor).field()
    assert holonomy_transformed.scalar_norm_squared().batch().max() > 0.0
    assert (holonomy_transformed - holonomy_covariant).scalar_norm_squared().batch().max() < 1e-28

    energy = (core.colour_planes & (holonomy >> core.colour_directions)).sum(axis=0)
    energy_transformed = (core.colour_planes & (holonomy_transformed >> core.colour_directions)).sum(axis=0)
    assert (energy_transformed - energy).abs().batch().max() < 1e-14

    kick = core.yang_mills_kick(topology, spacing, links, coupling)
    assert core.covariant_divergence(topology, spacing, links, kick).scalar_norm_squared().batch().max().square_root() < 1e-14

    electric = (core.gluons[:, None] * rng.normal(0.0, 0.25, (8, E))).sum(axis=0).retyped(core.GluonPlane).field()
    quark = (core.colour_directions[:, None] * rng.normal(0.0, 0.3, (3, V))).sum(axis=0).retyped(core.Quark).field()
    quark_momentum = (core.colour_directions[:, None] * rng.normal(0.0, 0.3, (3, V))).sum(axis=0).retyped(core.Quark).field()
    initial_gauss = core.covariant_divergence(topology, spacing, links, electric) - coupling * core.su3_charge_map(quark_momentum & quark)
    stepper = core.compiled_coupled_qcd_stepper(topology, spacing, mass, 0.03, 3)
    next_links, next_electric, next_quark, next_momentum = stepper(links, electric, quark, quark_momentum, jnp.float64(coupling))
    final_gauss = core.covariant_divergence(topology, spacing, next_links, next_electric) - coupling * core.su3_charge_map(next_momentum & next_quark)
    assert (final_gauss - initial_gauss).scalar_norm_squared().batch().max().square_root() < 1e-13


def test_su3_gluon_planes_commutator_and_cubical_continuity():
    # Fixing the baryon volume inside SO(6) splits its fifteen planes into 8 + 6 + 1.
    values = core.obstruction_values                                          # [n_planes] Scalar+
    assert len(core.gluons) == 8
    assert (values[:8].abs() < 1e-12).all()
    assert ((values[8:14] - 4).abs() < 1e-12).all()
    assert (values[14] - 12).abs() < 1e-12
    assert (core.colour_volume.squared() + 1.0).abs() < 1e-14
    assert core.phase_plane.commutator(core.gluons).scalar_norm_squared().max() < 1e-26

    # Non-abelian Lie bracket of rg_plane and gb_plane points strictly along rb_plane with norm 1 / sqrt(2).
    bracket = core.rg_plane.commutator(core.gb_plane)                         # [] Bivector+
    projection = bracket & core.rb_plane.dual()                               # [] Scalar+
    assert (projection.abs() - 1.0 / np.sqrt(2.0)).abs() < 1e-14
    assert (bracket - projection * core.rb_plane).scalar_norm_squared() < 1e-28

    # Charge conjugation preserves real quark states while flipping colour charge sign.
    ruby_direction = core.colour_directions[0]                                # [] Antivector-
    ruby_phase = core.phase_plane.commutator(ruby_direction)                  # [] Antivector-
    quark_charge = core.su3_charge_map(ruby_phase & ruby_direction)           # [] Bivector+
    antiquark_charge = core.su3_charge_map(
        (core.charge_conjugation >> ruby_phase) & (core.charge_conjugation >> ruby_direction),
    )                                                                         # [] Bivector+
    assert (quark_charge + antiquark_charge).scalar_norm_squared() < 1e-28

    # Gauged coboundary adjugate identity, zero divergence of plaquette kick, and discrete Noether continuity.
    rng = np.random.default_rng(11)
    n_grid = 4
    topology, spacing = Cubical.torus((n_grid, n_grid, n_grid)), 1.0
    V, E, F, C = topology.n_elements
    random_potential = (
        core.gluons[:, None] * rng.normal(0.0, 0.12, (8, E))
    ).sum(axis=0).field()                                                     # Bivector+[E]
    links = core.link_exponential(random_potential, jnp.float64(0.5))         # Even+[E]
    electric = (
        core.gluons[:, None] * rng.normal(0.0, 0.15, (8, E))
    ).sum(axis=0).field()                                                     # Bivector+[E]
    vertex_potential = (
        core.gluons[:, None] * rng.normal(0.0, 0.15, (8, V))
    ).sum(axis=0).field()                                                     # Bivector+[V]
    lhs = (core.covariant_gradient(topology, spacing, links, vertex_potential) & electric.dual()).sites.sum()  # [] Scalar+
    rhs = -(vertex_potential & core.covariant_divergence(topology, spacing, links, electric).dual()).sites.sum()  # [] Scalar+
    assert (lhs - rhs).abs() < 1e-13
    kick = core.yang_mills_kick(topology, spacing, links, 1.4)                # Bivector+[E]
    assert core.covariant_divergence(topology, spacing, links, kick).scalar_norm_squared().batch().max() < 1e-26

    quark = (core.colour_directions[:, None] * rng.normal(0.0, 0.3, (3, V))).sum(axis=0).field()  # Antivector-[V]
    charge_rate = core.su3_charge_map(core.covariant_laplacian(topology, spacing, links, quark) & quark)  # Bivector+[V]
    current_divergence = core.covariant_divergence(topology, spacing, links, core.matter_color_current(topology, spacing, links, quark))  # Bivector+[V]
    assert (charge_rate - current_divergence).scalar_norm_squared().batch().max() < 1e-26


def test_gluon_collision_coupled_qcd_and_rendering_coverage():
    # Minimal 6^3 gluon-gluon collision verifies zero rb in Maxwell against positive rb creation and Gauss conservation in SU(3).
    initial_potential, initial_links, initial_electric, collision_topology, collision_spacing = scenarios.gluon_collision_setup(
        6, scenarios.collision_box_length, 1.4, 3.0,
    )
    maxwell_states = list(core.maxwell_evolution(initial_potential, initial_electric, collision_topology, collision_spacing, 0.04, 2, 3))
    yang_mills_states = list(core.yang_mills_evolution(initial_links, initial_electric, 1.4, collision_topology, collision_spacing, 0.04, 2, 3))
    yang_mills_rb, maxwell_rb, collision_energy, collision_gauss = scenarios.collision_diagnostics(
        maxwell_states, yang_mills_states, 1.4, collision_topology, collision_spacing,
    )
    assert maxwell_rb.max() < 1e-24
    assert collision_gauss.max() < 1e-11
    assert ((collision_energy - collision_energy[0]).abs() / collision_energy[0]).max() < 1e-2

    # Minimal 6^3 coupled SU(3) Yang-Mills and real three-colour quark wavefield verifies Gauss's law and symplectic stability.
    scatter_links, scatter_electric, initial_quark, initial_quark_momentum, scatter_topology, scatter_spacing = scenarios.quark_gluon_setup(
        6, 8.4, 1.4, scenarios.scatter_quark_mass,
        scenarios.scatter_quark_wavenumber, 1.0, 6.0, 55,
    )
    coupled_states = list(core.coupled_qcd_evolution(
        scatter_links, scatter_electric, initial_quark, initial_quark_momentum,
        1.4, scenarios.scatter_quark_mass, scatter_topology, scatter_spacing, 0.03, 2, 3,
    ))
    ruby_share, emerald_share, sapphire_share, coupled_gauss, total_energy, matter_energy = scenarios.coupled_diagnostics(
        coupled_states, 1.4, scenarios.scatter_quark_mass, scatter_topology, scatter_spacing,
    )
    assert ruby_share[0] > 0.999
    assert sapphire_share.max() < 1e-24
    assert coupled_gauss.max() < 1e-9
    assert ((total_energy - total_energy[0]).abs() / total_energy[0]).max() < 1e-2

    # Minimal 1-frame coverage of both three-dimensional volumetric renderers and verification chart.
    panel_size = (24, 24)
    expected_shape = (24, 2 * 24 + render.panel_gap, 3)
    collision_frame = next(render.gluon_collision_frames(
        1.4, collision_topology, scenarios.collision_box_length, [(maxwell_states[0], yang_mills_states[0])],
        panel_size=panel_size,
    ))
    scatter_frame = next(render.quark_gluon_scattering_frames(
        1.4, scenarios.scatter_quark_mass, scatter_topology, 8.4, coupled_states[:1],
        panel_size=panel_size,
    ))
    assert collision_frame.shape == expected_shape and collision_frame.dtype == np.uint8
    assert scatter_frame.shape == expected_shape and scatter_frame.dtype == np.uint8

    peaks = core.mv.scalar() * np.array([1.0, 4.0])                           # [2] Scalar+
    times = np.array([0.0, 0.08, 0.16])
    figure = render.physics_tests_figure(
        times, yang_mills_rb, maxwell_rb, collision_energy, scenarios.scaling_couplings, peaks,
        times, ruby_share, emerald_share, matter_energy, collision_gauss, coupled_gauss, total_energy,
    )
    plt.close(figure)


def test_three_quarks_are_neutral_and_draw():
    n_grid = 4
    box_length = 6.0
    links, electric, quarks, quark_momenta, topology, spacing = scenarios.three_quark_setup(
        n_grid, box_length, scenarios.scatter_coupling, scenarios.baryon_quark_mass,
        scenarios.scatter_gluon_amplitude,
    )
    # A red, a green and a blue quark in one place carry no colour charge together.
    charge = core.su3_charge_map(quark_momenta & quarks).sum(axis=0)
    assert float(charge.scalar_norm_squared().batch().max().to_array()) < 1e-24
    turns = scenarios.site_turns(topology)
    turned = (turns >> quarks).select[5]
    densities = stack(((core.colour_planes[:, None] & quarks[0]).squared(), (core.colour_planes[:, None] & turned[0]).squared()))
    weight = stack((quarks[0].scalar_norm_squared(), turned[0].scalar_norm_squared()))
    frame = next(render.three_quark_frames(topology, box_length, [(densities, weight)], panel_size=(24, 24)))
    assert frame.shape == (2 * 24 + render.panel_gap, 2 * 24 + render.panel_gap, 3)
