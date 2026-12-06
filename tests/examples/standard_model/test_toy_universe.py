"""Fast coverage tests for the fourteen-dimensional Standard Model toy universe on a small closed three-sphere."""

from __future__ import annotations

import numpy as np
import pytest

from examples.standard_model.toy_universe import core, render, scenarios, web


@pytest.fixture(scope="module")
def compact_setup() -> scenarios.UniverseSetup:
    """Shared `n_axis = 3` (`80` verts, `384` tets) setup with minimal relaxation for fast coverage."""
    sphere = core.focused_box_sphere(3, 0.44, 3.4)
    e_charge = float(np.sqrt(4.0 * np.pi * scenarios.alpha_em))
    u_seed = core.skyrmion_mass_direction(sphere, scenarios.proton_core_scale)
    mass_dir = core.relax_skyrmion(sphere, u_seed, scenarios.skyrme_c4, scenarios.skyrme_pion_mass, 2)
    vel = core.skyrmion_breathing_velocity(
        sphere, mass_dir, scenarios.proton_core_scale, scenarios.skyrme_breath_delta, scenarios.skyrme_breath_scale,
    )
    winding = core.skyrmion_winding(sphere, mass_dir)
    phi_nuc = core.solve_proton_potential(sphere, mass_dir, e_charge)
    shells = core.bound_electron_shells(sphere, phi_nuc, e_charge, scenarios.electron_mass, 0.78, 6)
    mq_v = core.skyrmion_quark_bag_mass(sphere, mass_dir, scenarios.quark_mass_vac, scenarios.quark_mass_core)
    e_q, quark_mode = core.bound_quark_core_mode(sphere, phi_nuc, mq_v, e_charge, 1.8, 2)
    u_e0, e_g0 = core.seed_su3_gluon_packet(
        sphere, scenarios.gluon_r_center, scenarios.gluon_width,
        scenarios.gluon_scale_rg, scenarios.gluon_scale_gb, scenarios.gluon_scale_rb,
    )
    return scenarios.UniverseSetup(
        sphere=sphere, e_charge=e_charge, mass_direction=mass_dir, skyrmion_velocity=vel,
        winding=winding, phi_nuc=phi_nuc, shells=shells, mass_q_vert=mq_v,
        e_quark=e_q, quark_mode=quark_mode, u_edge0=u_e0, e_gluon0=e_g0,
    )


def test_14d_algebra_higgs_weak_and_su3_identities():
    checks = core.verify_14d_algebra_identities()
    for name, err in checks._asdict().items():
        assert err < 1e-12, f"{name} residual={err}"
    em_rot = core.electromagnetic_rotor(core.mv.scalar([0.6]))
    assert (em_rot * core.nu_left - core.nu_left).scalar_norm_squared().abs().square_root() < 1e-12
    u6 = core.su3_exp((0.37 * core.color_gluons[0]).cast(core.ColorBivector), core.cmv.scalar().cast(core.ColorRotor))
    u14 = core.ctx.include_from_algebra(u6)
    b0 = core.baryon_singlet_determinant(core.u_red_left, core.u_green_left, core.u_blue_left)
    b1 = core.baryon_singlet_determinant(u14 * core.u_red_left, u14 * core.u_green_left, u14 * core.u_blue_left)
    assert (b1 - b0).scalar_norm_squared().abs().square_root() < 1e-10


def test_skyrmion_w_scattering_and_unified_atom_single_step(compact_setup):
    assert core.focused_16_cell(0.5, 3.0).n_elements == (8, 24, 32, 16)
    setup = compact_setup
    sphere = setup.sphere
    assert (core.skyrmion_winding(sphere, setup.mass_direction) - 1.0).abs() < 1e-6

    dynamics = core.skyrme_dynamics(sphere, scenarios.skyrme_c4, scenarios.skyrme_pion_mass)
    u_j, v_j = dynamics.verlet_step(
        setup.mass_direction.materialize(core.sade_jax_ctx),
        setup.skyrmion_velocity.materialize(core.sade_jax_ctx),
        0.025,
    )
    assert np.isfinite(float(dynamics.total_energy(u_j, v_j).materialize(core.sade_ctx).to_array()))

    a0, b0 = core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p,
        core.e_dirac, core.lepton_higgs_sector, scenarios.electron_p_weight,
    )
    w_init = core.seed_w_boson_packet(
        sphere, scenarios.w_r_center, scenarios.w_width, scenarios.w_k_radial, scenarios.w_mass, scenarios.w_target_charge,
    )
    w_frames = list(core.evolve_w_boson_scattering(
        sphere, setup.mass_direction, setup.phi_nuc, a0, b0, w_init,
        setup.e_charge, scenarios.electron_mass, scenarios.w_g_weak, scenarios.w_mass,
        scenarios.w_step, n_frames=2, n_substeps=1,
    ))
    assert len(w_frames) == 2 and float(w_frames[-1].gauss_error.to_array()) < 1e-8

    ym_diag = core.verify_su3_ym_gauss_conservation(sphere, setup.u_edge0, setup.e_gluon0, scenarios.g_ym, 0.008, 1)
    assert ym_diag.max_gauss_residual < 1.0

    a_q0, b_q0 = core.embed_core_quark(setup.quark_mode, core.u_red_left, core.unified_atom_sector)
    a_e0, b_e0 = core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p,
        core.e_dirac, core.unified_atom_sector, scenarios.electron_p_weight,
    )
    atom_frames = list(core.evolve_unified_atom(
        sphere, setup.mass_direction, setup.skyrmion_velocity, setup.phi_nuc,
        setup.u_edge0, setup.e_gluon0, a_q0 + a_e0, b_q0 + b_e0,
        setup.e_charge, scenarios.electron_mass, scenarios.quark_mass_vac, scenarios.quark_mass_core,
        scenarios.skyrme_c4, scenarios.skyrme_pion_mass, scenarios.g_ym, scenarios.g_strong,
        scenarios.atom_step, n_frames=2, n_substeps=1,
    ))
    assert len(atom_frames) == 2
    gauge = core.verify_baryon_singlet_gauge_invariance(sphere, atom_frames[-1].a_state, seed=7)
    assert gauge.baryon_singlet_invariance < 1e-10


def test_render_and_webgpu_smoke(compact_setup):
    setup = compact_setup
    sphere = setup.sphere
    a_l0, b_l0 = core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p,
        core.e_dirac, core.lepton_higgs_sector, scenarios.electron_p_weight,
    )
    a_q0, b_q0 = core.embed_core_quark(setup.quark_mode, core.u_red_left, core.quark_triplet_sector)
    e_v = core.species_density_vertices(sphere, a_l0, b_l0, core.e_left)
    q_v = core.species_density_vertices(sphere, a_q0, b_q0, core.u_red_left)
    g_v = core.gluon_energy_density(sphere, setup.u_edge0, setup.e_gluon0, scenarios.g_ym)
    r_c = core.skyrmion_core_radius(sphere, setup.mass_direction)

    w_frame = next(render.render_w_scattering_frames(sphere, [(e_v, e_v, e_v)], out_shape=(24, 24)))
    a_frame = next(render.render_unified_atom_frames(sphere, [(q_v, q_v, q_v, e_v, g_v, r_c)], out_shape=(24, 24)))
    assert w_frame.shape == (24, 50, 3) and a_frame.shape == (24, 50, 3)

    stats = web.validate_web_shaders()
    for key in (
        "lepton_storage_buffers", "ym_face_storage_buffers", "ym_edge_storage_buffers",
        "quark_storage_buffers", "quark_density_storage_buffers", "tracer_storage_buffers",
    ):
        assert stats[key] <= 8
    gpu = web.verify_web_gpu_physics(n_steps=2)
    assert np.isfinite(gpu["p_e"]) and gpu["img_max"] > 0
