"""Fast coverage tests for SU(3) gluon planes, cubical plaquette gauge covariance, coupled QCD step, and renderers."""

import jax.numpy as jnp
import numpy as np

from examples.standard_model.qcd_dynamics import core, render, scenarios
from numga import stack
from numga.topology import Cubical


def test_su3_algebra_plaquette_covariance_and_continuity():
    """Baryon-volume split, Lie bracket, plaquette covariance, and single coupled QCD Gauss step on 3^3."""
    assert len(core.gluons) == 8
    assert (core.obstruction_values[:8].abs() < 1e-11).all()
    bracket = core.rg_plane.commutator(core.gb_plane)
    assert ((bracket & core.rb_plane.dual()).abs() - 1.0 / np.sqrt(2.0)).abs() < 1e-12

    rng = np.random.default_rng(42)
    topology = Cubical.torus((3, 3, 3))
    V, E, _, _ = topology.n_elements
    spacing, coupling, mass = 0.75, 1.4, 0.8

    links = (core.gluons[:, None] * rng.normal(0.0, 0.3, (8, E))).sum(axis=0).exp(n=3).retyped(core.ColorRotor).field()
    gauge = (core.gluons[:, None] * rng.normal(0.0, 0.4, (8, V))).sum(axis=0).exp(n=3).retyped(core.ColorRotor).field()
    tail, head = topology.incidence[1, 0]
    origin_f = topology.incidence[2, 0][0]

    transformed_links = ((tail * gauge) * links * (head * gauge).reverse()).batch().retyped(core.ColorRotor).field()
    holonomy = core.plaquettes(topology, links)
    holonomy_transformed = core.plaquettes(topology, transformed_links)
    holonomy_covariant = ((origin_f * gauge) * holonomy * (origin_f * gauge).reverse()).batch().retyped(core.ColorRotor).field()
    assert (holonomy_transformed - holonomy_covariant).scalar_norm_squared().batch().max() < 1e-24

    electric = (core.gluons[:, None] * rng.normal(0.0, 0.25, (8, E))).sum(axis=0).retyped(core.GluonPlane).field()
    quark = (core.colour_directions[:, None] * rng.normal(0.0, 0.3, (3, V))).sum(axis=0).retyped(core.Quark).field()
    quark_momentum = (core.colour_directions[:, None] * rng.normal(0.0, 0.3, (3, V))).sum(axis=0).retyped(core.Quark).field()
    initial_gauss = core.covariant_divergence(topology, spacing, links, electric) - coupling * core.su3_charge_map(quark_momentum & quark)
    stepper = core.compiled_coupled_qcd_stepper(topology, spacing, mass, 0.03, 1)
    next_links, next_electric, next_quark, next_momentum = stepper(links, electric, quark, quark_momentum, jnp.float64(coupling))
    final_gauss = core.covariant_divergence(topology, spacing, next_links, next_electric) - coupling * core.su3_charge_map(next_momentum & next_quark)
    assert (final_gauss - initial_gauss).scalar_norm_squared().batch().max().square_root() < 1e-11


def test_qcd_evolutions_three_quarks_and_render_smoke():
    """Minimal 3^3 gluon collision, coupled quark-gluon step, colour-neutral three-quark setup, and one frame each."""
    n_grid = 3
    initial_potential, initial_links, initial_electric, col_top, col_sp = scenarios.gluon_collision_setup(
        n_grid, scenarios.collision_box_length, 1.4, 3.0,
    )
    maxwell_states = list(core.maxwell_evolution(initial_potential, initial_electric, col_top, col_sp, 0.04, 1, 1))
    ym_states = list(core.yang_mills_evolution(initial_links, initial_electric, 1.4, col_top, col_sp, 0.04, 1, 1))
    _, _, col_energy, _ = scenarios.collision_diagnostics(maxwell_states, ym_states, 1.4, col_top, col_sp)
    assert np.all(np.isfinite(col_energy.to_array()))

    s_links, s_elec, q0, pq0, sc_top, sc_sp = scenarios.quark_gluon_setup(
        n_grid, 8.4, 1.4, scenarios.scatter_quark_mass, scenarios.scatter_quark_wavenumber, 1.0, 6.0, 2,
    )
    coupled_states = list(core.coupled_qcd_evolution(
        s_links, s_elec, q0, pq0, 1.4, scenarios.scatter_quark_mass, sc_top, sc_sp, 0.03, 1, 1,
    ))
    _, _, _, _, tot_e, _ = scenarios.coupled_diagnostics(
        coupled_states, 1.4, scenarios.scatter_quark_mass, sc_top, sc_sp,
    )
    assert np.all(np.isfinite(tot_e.to_array()))

    panel_size = (24, 24)
    c_frame = next(render.gluon_collision_frames(
        1.4, col_top, scenarios.collision_box_length, [(maxwell_states[0], ym_states[0])], panel_size=panel_size,
    ))
    s_frame = next(render.quark_gluon_scattering_frames(
        1.4, scenarios.scatter_quark_mass, sc_top, 8.4, coupled_states[:1], panel_size=panel_size,
    ))
    assert c_frame.dtype == np.uint8 and s_frame.dtype == np.uint8

    _, _, quarks, quark_momenta, top3, _ = scenarios.three_quark_setup(
        n_grid, 6.0, scenarios.scatter_coupling, scenarios.baryon_quark_mass, scenarios.scatter_gluon_amplitude,
    )
    charge = core.su3_charge_map(quark_momenta & quarks).sum(axis=0)
    assert float(charge.scalar_norm_squared().batch().max().to_array()) < 1e-20
    turns = scenarios.site_turns(top3)
    turned = (turns >> quarks).select[5]
    densities = stack(((core.colour_planes[:, None] & quarks[0]).squared(), (core.colour_planes[:, None] & turned[0]).squared()))
    weight = stack((quarks[0].scalar_norm_squared(), turned[0].scalar_norm_squared()))
    frame3 = next(render.three_quark_frames(top3, 6.0, [(densities, weight)], panel_size=panel_size))
    assert frame3.dtype == np.uint8
