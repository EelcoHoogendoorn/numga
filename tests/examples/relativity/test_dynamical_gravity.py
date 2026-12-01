"""Coverage tests for dimension-agnostic local symplectic dynamical gravity."""

from __future__ import annotations

import numpy as np
import pytest

from examples.relativity.dynamical_gravity import render, scenarios, skyrme_gpu

pytestmark = pytest.mark.memory(gb=4)


def test_cubical_gradients_across_dimensions() -> None:
    """Sparse `Cubical` forward, backward, and centered gradients match exact periodic finite differences
    in both 2+1D and 4+1D."""
    for sig, shape, lengths in (
        ("x+y+t-", (4, 5), (4.0, 5.0)),
        ("x+y+z+w+t-", (4, 3, 2, 4), (4.0, 3.0, 2.0, 2.0)),
    ):
        core = scenarios.core_for(sig)
        lattice = core.torus_lattice(shape, lengths, core.basis_planes)
        assert float(np.max(np.abs(((lattice.edge_planes & lattice.edge_steps) - 1.0).to_array()))) < 1e-14
        wavenumbers = np.array([2.0 * np.pi / length for length in lengths], dtype=np.float64)
        wave_plane = (wavenumbers * core.basis_planes).sum(axis=0)
        phase = wave_plane & lattice.positions                                  # Scalar+[V]
        field = phase.cos()                                                     # Scalar+[V]

        g_fwd = (lattice.grad_forward * field).batch()                          # [V] Vector+
        g_bwd = (lattice.grad_backward * field).batch()                         # [V] Vector+
        g_cent = (lattice.grad_centered * field).batch()                        # [V] Vector+
        assert float(np.max(np.abs((g_cent - 0.5 * (g_fwd + g_bwd)).kernel))) < 1e-14

        spacings = np.asarray(lengths, dtype=np.float64) / np.asarray(shape, dtype=np.float64)
        for axis, (k_a, h_a) in enumerate(zip(wavenumbers, spacings)):
            direction = core.basis_directions[axis]
            expected_fwd = (((phase + k_a * h_a).cos() - phase.cos()) / h_a).batch()
            expected_bwd = ((phase.cos() - (phase - k_a * h_a).cos()) / h_a).batch()
            expected_cent = (-phase.sin() * (np.sin(k_a * h_a) / h_a)).batch()
            assert float(np.max(np.abs(((g_fwd & direction) - expected_fwd).to_array()))) < 1e-13
            assert float(np.max(np.abs(((g_bwd & direction) - expected_bwd).to_array()))) < 1e-13
            assert float(np.max(np.abs(((g_cent & direction) - expected_cent).to_array()))) < 1e-13


def test_vacuum_step_across_dimensions() -> None:
    """The same `Cubical` duality-map core steps cleanly in 2+1D, 3+1D, and 4+1D."""
    cases = (
        ("x+y+t-", lambda c: c.colliding_waves((4, 4), (4.0, 4.0), 0.05)),
        ("x+y+z+t-", lambda c: c.colliding_waves((4, 4, 4), (4.0, 4.0, 4.0), 0.05)),
        ("x+y+z+w+t-", lambda c: c.plane_wave((4, 4), (4.0, 2.0), (1, 1), 0.05, (0, 3))),
    )
    for sig, build in cases:
        core = scenarios.core_for(sig)
        lattice, state0 = build(core)
        states = list(
            core.evolve(lattice, state0, 0.04, 1, 2, 4, 0.0, 0.0, core.zero_scalar, None, 0.0, 0.0)
        )
        d0 = core.diagnostics(lattice, states[0], 0.0, 0.0, core.zero_scalar)
        d1 = core.diagnostics(lattice, states[1], 0.0, 0.0, core.zero_scalar)
        assert np.isfinite(float(np.asarray(d0.hamiltonian.to_array())))
        assert np.isfinite(float(np.asarray(d1.hamiltonian.to_array())))
        assert float(np.asarray(d1.volume.batch().min().to_array())) > 0.0


def test_cartan_torsion_free_identity_across_dimensions() -> None:
    """The algebraically determined Levi-Civita `connection` satisfies Cartan's torsion-free identity
    `(connection(u) & v) - (connection(v) & u) == -metric(field.adjugate()(u & v))` in 2+1D, 3+1D, and 4+1D."""
    rng = np.random.default_rng(42)
    for sig, shape, lengths in (
        ("x+y+t-", (4, 4), (4.0, 4.0)),
        ("x+y+z+t-", (4, 4, 4), (4.0, 4.0, 4.0)),
        ("x+y+z+w+t-", (4, 3, 2, 4), (4.0, 3.0, 2.0, 2.0)),
    ):
        core = scenarios.core_for(sig)
        lattice, state0 = core.colliding_waves(shape, lengths, 0.12)
        lapse = core.scalar_field(1.0 + 0.08 * rng.standard_normal(lattice.topology.n_vertices))
        coframe = core.coframe_map(state0.coframe_steps, lapse)
        _, _, metric, _ = core.spacetime_metric(coframe, lapse)
        field = (lattice.grad_forward ^ coframe.adjugate().field()).batch()(coframe.inverse().adjugate())
        lowered_field = field(metric(core.Antivector))
        connection = 0.5 * (lowered_field + (core.Vector ^ (lowered_field & core.Antivector)).trace(1, 2))
        directions = (*core.basis_directions, core.time_direction)
        for u in directions:
            for v in directions:
                lhs = (connection(u) & v) - (connection(v) & u)
                rhs = -metric(field.adjugate()(u & v))
                assert float(np.max(np.abs((lhs - rhs).kernel))) < 1e-14


def test_gpu_coframe_curvature_matches_core() -> None:
    """The 3+1D WebGPU `coframe_curvature_vjp` midpoint step in `EinsteinSkyrmeGPU` matches `core`."""
    core3 = scenarios.core_for("x+y+z+t-")
    lattice, state0 = core3.colliding_waves((6, 6, 6), (6.0, 6.0, 6.0), 0.10)
    state_ref = list(
        core3.evolve(lattice, state0, 0.04, 1, 2, 6, 0.0, 0.0, core3.zero_scalar, None, 0.0, 0.0)
    )[1]
    eng = skyrme_gpu.EinsteinSkyrmeGPU(
        n_grid=6, length=6.0, c2=0.0, c4=0.0, m_pi=0.0, kappa_gh=0.0, use_sponge=False,
    )
    eng.upload_state(skyrme_gpu.pack_vacuum_state_from_core(core3, state0))
    eng.advance(1, 0.04, n_fixed_point=6, eps_ko=0.0, eps_ko_chiral=0.0)
    lap_gpu = np.asarray(eng.download_state()["lapse"], dtype=np.float64).reshape(6, 6, 6)
    lap_ref = np.asarray(state_ref.lapse.to_array(), dtype=np.float64).reshape(6, 6, 6)
    assert float(np.max(np.abs(lap_gpu - lap_ref))) < 5e-6


def test_coupled_scalar_step_and_render_smoke() -> None:
    """Symmetric coupled two-species 3+1D boson-star state steps one midpoint frame and renders one curved frame."""
    core3 = scenarios.core_for("x+y+z+t-")
    lattice, state0, profiles = core3.binary_boson_stars(
        n_grid=6, length=36.0, separation=12.0, u0_pair=(0.06, 0.06),
        mass=1.0, quartic=40.0, orbit_factor=0.8, infall_fraction=0.0,
        two_species=True, outer_sponge=True, r_in_frac=0.68, r_out_frac=0.98,
    )
    sponge = core3.spherical_sponge(lattice, 36.0, profiles, 0.68, 0.98, 0.25)
    states = list(
        core3.evolve(lattice, state0, 0.05, 1, 2, 3, 1.0, 40.0, core3.zero_scalar, sponge, 0.0, 0.0)
    )
    d1 = core3.diagnostics(lattice, states[1], 1.0, 40.0, core3.zero_scalar)
    assert np.isfinite(float(np.asarray(d1.hamiltonian.to_array())))
    view = render.locked_view((18.0, 18.0, 18.0), 32.0, 0.4, 0.3, 0.4, 60.0, (24, 24))
    frames = render.render_binary_frames(
        core3, lattice.topology.shape, [d1], 36.0, profiles[0].mass_adm + profiles[1].mass_adm, 0.68, view,
        n_steps=20, supersample=1,
    )
    assert len(frames) == 1 and frames[0].shape == (24, 24, 3)


def test_skyrme_gpu_step_and_render_smoke() -> None:
    """WebGPU 3+1D Einstein–Skyrme engine steps once and renders one side-by-side 3D + quadrupole frame."""
    state0, sponge, prof = skyrme_gpu.build_skyrmion_binary_state(
        n_grid=6, length=24.0, separation=8.0, c2=0.02, c4=1.15, m_pi=0.24,
        orbit_factor=0.7, infall_fraction=0.0, relative_isospin_z=np.pi,
        baryon_per_cluster=1, baryon_signs=(1, -1), isospin_axis="x",
        r_in_frac=0.70, r_out_frac=0.98, sigma_max=0.25,
    )
    eng = skyrme_gpu.EinsteinSkyrmeGPU(n_grid=6, length=24.0, c2=0.02, c4=1.15, m_pi=0.24, kappa_gh=0.03, use_sponge=True)
    eng.upload_state(state0)
    eng.upload_sponge(sponge)
    eng.advance(1, 0.05, n_fixed_point=2, eps_ko=0.02, eps_ko_chiral=0.0)
    obs = eng.prepare_observables(b_thresh=0.0)
    assert np.isfinite(obs["n_min"]) and np.isfinite(obs["baryon"])
    view = skyrme_gpu.locked_view((12.0, 12.0, 12.0), 20.0, 0.4, 0.4, 0.4, 42.0, (24, 24))
    frame = eng.render_frame(view, b_scale=max(obs["b_max"], 1e-4), m_tot=2.0 * prof.mass_adm, supersample=1, upsample_2x=False)
    combined = render.compose_skyrme_3d_quadrupole_frames(
        [frame], [dict(eq_htt=obs["eq_htt"], eq_baryon=obs["eq_baryon"])], crop_frac=1.0, pixels=24,
    )
    assert len(combined) == 1 and combined[0].shape == (24, 56, 3)
