"""Coverage tests for a fourteen-dimensional Standard Model toy universe on a closed three-sphere,
verifying 14D Higgs and gauge algebra, live Skyrmion breathing, live W^+ boson scattering with Maxwell
Gauss conservation, live SU(3)_C Yang–Mills and unified atom evolution, rendering, and WebGPU shaders."""

from __future__ import annotations

import gc

import jax
import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.standard_model.toy_universe import core, render, scenarios, web
from numga import stack


@pytest.fixture(autouse=True)
def _release_jax_cache():
    yield
    jax.clear_caches()
    gc.collect()


def compact_setup() -> scenarios.UniverseSetup:
    """Fast `n_axis = 3` (`80` verts, `384` tets) focused three-sphere setup for unit tests."""
    sphere = core.focused_box_sphere(3, 0.44, 3.4)
    e_charge = float(np.sqrt(4.0 * np.pi * scenarios.alpha_em))
    u_seed = core.skyrmion_mass_direction(sphere, scenarios.proton_core_scale)   # SadeVector+[V]
    mass_dir = core.relax_skyrmion(sphere, u_seed, scenarios.skyrme_c4, scenarios.skyrme_pion_mass, 80)   # SadeVector+[V]
    vel = core.skyrmion_breathing_velocity(
        sphere, mass_dir, scenarios.proton_core_scale, scenarios.skyrme_breath_delta, scenarios.skyrme_breath_scale,
    )                                                                         # SadeVector+[V]
    winding = core.skyrmion_winding(sphere, mass_dir)                         # [] SadeScalar+
    phi_nuc = core.solve_proton_potential(sphere, mass_dir, e_charge)         # SpaceScalar+[V]
    shells = core.bound_electron_shells(sphere, phi_nuc, e_charge, scenarios.electron_mass, 0.78, 12)
    mq_v = core.skyrmion_quark_bag_mass(sphere, mass_dir, scenarios.quark_mass_vac, scenarios.quark_mass_core)   # SpaceScalar+[V]
    e_q, quark_mode = core.bound_quark_core_mode(sphere, phi_nuc, mq_v, e_charge, 1.8, 8)
    u_e0, e_g0 = core.seed_su3_gluon_packet(
        sphere, scenarios.gluon_r_center, scenarios.gluon_width,
        scenarios.gluon_scale_rg, scenarios.gluon_scale_gb, scenarios.gluon_scale_rb,
    )
    return scenarios.UniverseSetup(
        sphere=sphere,
        e_charge=e_charge,
        mass_direction=mass_dir,
        skyrmion_velocity=vel,
        winding=winding,
        phi_nuc=phi_nuc,
        shells=shells,
        mass_q_vert=mq_v,
        e_quark=e_q,
        quark_mode=quark_mode,
        u_edge0=u_e0,
        e_gluon0=e_g0,
    )


def test_14d_algebra_higgs_weak_and_su3_identities():
    checks = core.verify_14d_algebra_identities()
    for name, err in checks._asdict().items():
        assert err < 1e-13, f"{name} residual={err}"

    # Higgs mass operator swaps e_L <-> e_R, leaves nu_L massless, and fixes e_dirac.
    assert (core.lepton_mass_operator * core.e_left - core.e_right).scalar_norm_squared().abs().square_root() < 1e-14
    assert (core.lepton_mass_operator * core.e_right - core.e_left).scalar_norm_squared().abs().square_root() < 1e-14
    assert (core.lepton_mass_operator * core.nu_left).scalar_norm_squared().abs().square_root() < 1e-14
    assert (core.lepton_mass_operator * core.e_dirac - core.e_dirac).scalar_norm_squared().abs().square_root() < 1e-14

    # Electromagnetic and factored charged-weak rotors act with exact charges and left-handed chirality.
    em_rot = core.electromagnetic_rotor(core.mv.scalar([0.6]))                # [] Even+
    assert (em_rot * core.nu_left - core.nu_left).scalar_norm_squared().abs().square_root() < 1e-14
    assert (em_rot * core.e_dirac - core.e_dirac * (-0.6 * core.phase_plane).exp()).scalar_norm_squared().abs().square_root() < 1e-14
    w_pi = core.mv.scalar([np.pi]).cast(core.WField)                          # [] WField+
    w_rot = (0.25 * (core.mv.sd * w_pi)).exp() * (-0.25 * (core.mv.ae * w_pi)).exp()   # [] Even+
    assert (w_rot * core.e_right - core.e_right).scalar_norm_squared().abs().square_root() < 1e-14
    assert (w_rot * core.e_left + core.nu_left).scalar_norm_squared().abs().square_root() < 1e-14

    # Exact 6D-to-14D colour action identity, su3_exp accuracy, and baryon singlet invariance.
    cmv = core.cmv
    u6_g0_exact = ((0.37 * 0.5 * cmv.rg).exp() * (0.37 * 0.5 * cmv.uv).exp()).cast(core.ColorRotor)   # [] ColorRotor+
    u6_g0_fast = core.su3_exp((0.37 * core.color_gluons[0]).cast(core.ColorBivector), cmv.scalar().cast(core.ColorRotor))
    assert (u6_g0_fast - u6_g0_exact).scalar_norm_squared().clip(0.0, None).square_root() < 1e-9
    u6_exact = (u6_g0_exact * (-0.23 * 0.5 * cmv.gb).exp() * (-0.23 * 0.5 * cmv.vw).exp()).cast(core.ColorRotor)
    u14 = core.ctx.include_from_algebra(u6_exact)                             # [] Even+
    rot_vecs = (u6_exact >> core.color_vec_basis).cast(core.ColorVector)      # [6] ColorVector+
    mat = rot_vecs[None, :].scalar_product(core.color_vec_basis[:, None])     # [6, 6] ColorScalar+
    for c in range(6):
        lhs = u14 * core.quark_basis_six[c]                                   # [] Even+
        rhs = (core.ctx.include_from_algebra(mat[:, c]) * core.quark_basis_six).sum(axis=0)   # [] Even+
        assert (lhs - rhs).scalar_norm_squared().abs().square_root() < 1e-14
    assert (u14 * core.e_dirac - core.e_dirac).scalar_norm_squared().abs().square_root() < 1e-14

    b0 = core.baryon_singlet_determinant(core.u_red_left, core.u_green_left, core.u_blue_left)
    b1 = core.baryon_singlet_determinant(u14 * core.u_red_left, u14 * core.u_green_left, u14 * core.u_blue_left)
    assert (b1 - b0).scalar_norm_squared().abs().square_root() < 1e-14


def test_focused_box_sphere_skyrmion_breathing_and_shells():
    cell16 = core.focused_16_cell(0.5, 3.0)
    assert cell16.n_elements == (8, 24, 32, 16)

    setup = compact_setup()
    sphere = setup.sphere
    assert sphere.n_elements == (80, 464, 768, 384)
    assert (core.skyrmion_winding(sphere, setup.mass_direction) - 1.0).abs() < 1e-12

    shells = setup.shells
    e_2p_split = shells.e_2p_triplet.max() - shells.e_2p_triplet.min()        # [] SpaceScalar+
    assert shells.e_1s < shells.e_2p < scenarios.electron_mass
    assert e_2p_split < 1e-12
    assert 0.0 < setup.e_quark < scenarios.quark_mass_vac

    # Live geodesic rotor Verlet breathing preserves B = +1 and total Skyrme energy.
    dynamics = core.skyrme_dynamics(sphere, scenarios.skyrme_c4, scenarios.skyrme_pion_mass)
    u_j = setup.mass_direction.materialize(core.sade_jax_ctx)
    v_j = setup.skyrmion_velocity.materialize(core.sade_jax_ctx)
    e0 = dynamics.total_energy(u_j, v_j).materialize(core.sade_ctx)           # [] SadeScalar+
    r0 = core.skyrmion_core_radius(sphere, setup.mass_direction)              # [] SpaceScalar+
    r_vals = [r0]
    for _ in range(24):
        u_j, v_j = dynamics.verlet_step(u_j, v_j, 0.025)
        u_np = u_j.materialize(core.sade_ctx)
        assert (core.skyrmion_winding(sphere, u_np) - 1.0).abs() < 1e-6
        r_vals.append(core.skyrmion_core_radius(sphere, u_np))
    e1 = dynamics.total_energy(u_j, v_j).materialize(core.sade_ctx)           # [] SadeScalar+
    assert ((e1 - e0) / e0).abs() < 1e-3
    assert (stack(r_vals).max() - stack(r_vals).min()) > 0.02


def test_live_w_boson_scattering_charge_and_maxwell_gauss():
    setup = compact_setup()
    sphere = setup.sphere
    n_frames = 16
    a0, b0 = core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p,
        core.e_dirac, core.lepton_higgs_sector, scenarios.electron_p_weight,
    )
    w_init = core.seed_w_boson_packet(
        sphere, scenarios.w_r_center, scenarios.w_width, scenarios.w_k_radial, scenarios.w_mass, scenarios.w_target_charge,
    )

    q_tot_list, pnu_list, rnu_list, gauss_list, emag_list = [], [], [], [], []
    for frame in core.evolve_w_boson_scattering(
        sphere, setup.mass_direction, setup.phi_nuc, a0, b0, w_init,
        setup.e_charge, scenarios.electron_mass, scenarios.w_g_weak, scenarios.w_mass,
        scenarios.w_step, n_frames=n_frames, n_substeps=4,
    ):
        q_tot_list.append(frame.q_lepton + frame.q_w)
        pnu, rnu = core.species_probability_and_radius(sphere, frame.a_state, frame.b_state, core.nu_left)
        pnu_list.append(pnu)
        rnu_list.append(rnu)
        gauss_list.append(frame.gauss_error)
        emag_list.append(frame.maxwell_e_mag)

    q_tot = stack(q_tot_list)                                                 # [n_frames] Scalar+
    assert (q_tot - q_tot[0]).abs().max() < 1e-11
    assert stack(gauss_list).max() < 1e-11
    assert stack(pnu_list).max() > 0.15
    assert stack(emag_list).max() > 1e-6


def test_live_unified_atom_su3_ym_skyrmion_and_gauge_invariance():
    setup = compact_setup()
    sphere = setup.sphere

    # Pure simplicial SU(3)_C Yang-Mills covariant Gauss conservation.
    ym_diag = core.verify_su3_ym_gauss_conservation(sphere, setup.u_edge0, setup.e_gluon0, scenarios.g_ym, 0.008, 12)
    assert ym_diag.max_gauss_residual < 1e-5
    assert ym_diag.max_energy_drift < 1e-2

    # Live 160-blade unified atom: single quark packet + Higgs-coupled electron + live Skyrmion + live YM.
    a_q0, b_q0 = core.embed_core_quark(setup.quark_mode, core.u_red_left, core.unified_atom_sector)
    a_e0, b_e0 = core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p,
        core.e_dirac, core.unified_atom_sector, scenarios.electron_p_weight,
    )
    pr, pg, pb, pe, b_vals = [], [], [], [], []
    last_a = a_q0 + a_e0
    for frame in core.evolve_unified_atom(
        sphere, setup.mass_direction, setup.skyrmion_velocity, setup.phi_nuc,
        setup.u_edge0, setup.e_gluon0, a_q0 + a_e0, b_q0 + b_e0,
        setup.e_charge, scenarios.electron_mass, scenarios.quark_mass_vac, scenarios.quark_mass_core,
        scenarios.skyrme_c4, scenarios.skyrme_pion_mass, scenarios.g_ym, scenarios.g_strong,
        scenarios.atom_step, n_frames=16, n_substeps=4,
    ):
        a_s, b_s = frame.a_state, frame.b_state
        last_a = a_s
        pr.append(core.species_probability_and_radius(sphere, a_s, b_s, core.u_red_left)[0])
        pg.append(core.species_probability_and_radius(sphere, a_s, b_s, core.u_green_left)[0])
        pb.append(core.species_probability_and_radius(sphere, a_s, b_s, core.u_blue_left)[0])
        pel = core.species_probability_and_radius(sphere, a_s, b_s, core.e_left)[0]
        per = core.species_probability_and_radius(sphere, a_s, b_s, core.e_right)[0]
        pe.append(pel + per)
        b_vals.append(frame.skyrmion_winding)

    assert stack(pr).max() > 0.90
    assert stack(pg).max() > 0.15 and stack(pb).max() > 0.10
    assert (stack(pe) - pe[0]).abs().max() < 2e-3
    assert (stack(b_vals) - 1.0).abs().max() < 1e-6

    gauge = core.verify_baryon_singlet_gauge_invariance(sphere, last_a, seed=7)
    assert gauge.quark_density_invariance < 1e-13
    assert gauge.baryon_singlet_invariance < 1e-13
    assert gauge.electron_colour_blindness < 1e-13


def test_render_smoke_and_diagnostics_figure():
    setup = compact_setup()
    sphere = setup.sphere
    a_l0, b_l0 = core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p,
        core.e_dirac, core.lepton_higgs_sector, scenarios.electron_p_weight,
    )
    a_q0, b_q0 = core.embed_core_quark(setup.quark_mode, core.u_red_left, core.quark_triplet_sector)
    e_v = (
        core.species_density_vertices(sphere, a_l0, b_l0, core.e_left)
        + core.species_density_vertices(sphere, a_l0, b_l0, core.e_right)
    )                                                                         # SpaceScalar+[V]
    q_v = core.species_density_vertices(sphere, a_q0, b_q0, core.u_red_left)  # SpaceScalar+[V]
    g_v = core.gluon_energy_density(sphere, setup.u_edge0, setup.e_gluon0, scenarios.g_ym)   # SpaceScalar+[V]
    r_c = core.skyrmion_core_radius(sphere, setup.mass_direction)             # [] SpaceScalar+
    z_v = e_v * 0                                                             # SpaceScalar+[V]

    setup_fig = render.draw_setup(sphere, g_v)
    setup_fig.canvas.draw()
    plt.close(setup_fig)

    w_frames = list(render.render_w_scattering_frames(
        sphere,
        [(e_v, z_v, e_v), (e_v * 0.5, e_v * 0.5, e_v * 0.7)],
        out_shape=(48, 48),
    ))
    assert len(w_frames) == 2 and w_frames[0].shape == (48, 98, 3) and w_frames[0].dtype == np.uint8

    a_frames = list(render.render_unified_atom_frames(
        sphere,
        [(q_v, z_v, z_v, e_v, g_v, r_c), (z_v, q_v, z_v, e_v, g_v, r_c * 1.1)],
        out_shape=(48, 48),
    ))
    assert len(a_frames) == 2 and a_frames[0].shape == (48, 98, 3) and a_frames[0].dtype == np.uint8

    t_arr = np.linspace(0.0, 2.0, 5)

    def space_series(arr: np.ndarray) -> core.SpaceScalar:
        return core.smv.scalar(np.asarray(arr, dtype=float)[:, None])

    def full_series(arr: np.ndarray) -> core.Scalar:
        return core.mv.scalar(np.asarray(arr, dtype=float)[:, None])

    bench = core.WidthBenchmark(
        labels=("1 state", "e_L,e_R,nu_L"),
        widths=np.array([32, 96], dtype=int),
        step_ms=np.array([0.9, 2.1], dtype=float),
        compile_s=np.array([0.5, 0.8], dtype=float),
        state_mb=np.array([2.9, 8.7], dtype=float),
        total_simplices=5664,
    )
    fig = render.diagnostics_figure(
        t_arr, full_series(np.linspace(-1.0, -0.5, 5)), full_series(np.linspace(2.0, 1.5, 5)),
        space_series(np.linspace(0.0, 0.5, 5)),
        space_series(np.full(5, 1.9)), space_series(np.linspace(1.9, 4.8, 5)), space_series(np.linspace(2.2, 1.8, 5)),
        1e-14, 2e-14,
        t_arr, space_series(np.cos(t_arr) ** 2), space_series(np.sin(t_arr) ** 2),
        space_series(0.2 * np.sin(2 * t_arr) ** 2), space_series(np.ones(5)),
        core.mv.scalar([1e-15]), core.mv.scalar([1e-16]), core.cmv.scalar([1e-5]),
        bench,
    )
    fig.canvas.draw()
    plt.close(fig)


def test_webgpu_14d_live_shaders_compile_and_evolve():
    stats = web.validate_web_shaders()
    for key in (
        "lepton_storage_buffers",
        "ym_face_storage_buffers",
        "ym_edge_storage_buffers",
        "quark_storage_buffers",
        "quark_density_storage_buffers",
        "tracer_storage_buffers",
    ):
        assert stats[key] <= 8, f"{key}={stats[key]} exceeds WebGPU baseline 8"
    assert stats["lepton_higgs_bytes"] > 10_000
    assert stats["ym_edge_bytes"] > 10_000
    assert stats["quark_bytes"] > 10_000

    gpu = web.verify_web_gpu_physics(n_steps=64)
    assert abs(gpu["quiet_q_w"]) < 1e-6 and abs(gpu["quiet_p_nu"]) < 1e-6
    assert gpu["p_nu"] > 0.10
    assert abs((gpu["p_e"] + gpu["p_nu"]) - 1.0) < 2e-3
    assert gpu["dq_tot"] < 1e-4
    assert gpu["p_qg"] > 0.12 and gpu["p_qb"] > 0.15
    assert abs(gpu["r_core_end"] - gpu["r_core_start"]) > 0.03
    assert gpu["img_max"] > 0.35 and gpu["img_mean"] < 0.30
    assert gpu["img_interior_max"] > 0.35
