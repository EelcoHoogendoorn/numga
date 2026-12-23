"""Fast coverage tests for dimension-agnostic local symplectic dynamical gravity."""

from __future__ import annotations

import numpy as np
import pytest

from examples.relativity.dynamical_gravity import render, scenarios, skyrme_gpu

pytestmark = pytest.mark.memory(gb=3)


def test_cubical_gradients_and_cartan_identity_across_dimensions() -> None:
    """Sparse `Cubical` gradients and Cartan's torsion-free identity hold across 2+1D, 3+1D, and 4+1D."""
    rng = np.random.default_rng(42)
    for sig, shape, lengths in (
        ("x+y+t-", (3, 3), (3.0, 3.0)),
        ("x+y+z+t-", (2, 2, 2), (2.0, 2.0, 2.0)),
        ("x+y+z+w+t-", (2, 2, 2, 2), (2.0, 2.0, 2.0, 2.0)),
    ):
        core = scenarios.core_for(sig)
        lattice = core.torus_lattice(shape, lengths, core.basis_planes)
        assert float(np.max(np.abs(((lattice.edge_planes & lattice.edge_steps) - 1.0).to_array()))) < 1e-12
        _, state0 = core.colliding_waves(shape, lengths, 0.10)
        lapse = core.scalar_field(1.0 + 0.05 * rng.standard_normal(lattice.topology.n_vertices))
        coframe = core.coframe_map(state0.coframe_steps, lapse)
        _, _, metric, _ = core.spacetime_metric(coframe, lapse)
        field = (lattice.grad_forward ^ coframe.adjugate().field()).batch()(coframe.inverse().adjugate())
        lowered_field = field(metric(core.Antivector))
        connection = 0.5 * (lowered_field + (core.Vector ^ (lowered_field & core.Antivector)).trace(..., ..., core.Antivector))
        u, v = core.basis_directions[0], core.time_direction
        lhs = (connection(u) & v) - (connection(v) & u)
        rhs = -metric(field.adjugate()(u & v))
        assert float(np.max(np.abs((lhs - rhs).kernel))) < 1e-12


def test_coupled_scalar_step_and_skyrme_gpu_smoke() -> None:
    """Single 3+1D coupled boson-star step and Einstein–Skyrme WebGPU step + frame render."""
    core3 = scenarios.core_for("x+y+z+t-")
    lattice, state0, profiles = core3.binary_boson_stars(
        n_grid=4, length=24.0, separation=8.0, u0_pair=(0.06, 0.06),
        mass=1.0, quartic=40.0, orbit_factor=0.8, infall_fraction=0.0,
        two_species=True, outer_sponge=True, r_in_frac=0.68, r_out_frac=0.98,
    )
    sponge = core3.spherical_sponge(lattice, 24.0, profiles, 0.68, 0.98, 0.25)
    states = list(core3.evolve(lattice, state0, 0.04, 1, 2, 1, 1.0, 40.0, core3.zero_scalar, sponge, 0.0, 0.0, 0.04))
    d1 = core3.diagnostics(lattice, states[1], 1.0, 40.0, core3.zero_scalar)
    assert np.isfinite(float(np.asarray(d1.hamiltonian.to_array())))

    skyrme0, g_sponge, prof = skyrme_gpu.build_skyrmion_binary_state(
        n_grid=4, length=20.0, separation=6.0, c2=0.02, c4=1.15, m_pi=0.24,
        orbit_factor=0.7, infall_fraction=0.0, relative_isospin_z=np.pi,
        baryon_per_cluster=1, baryon_signs=(1, -1), isospin_axis="x",
        r_in_frac=0.70, r_out_frac=0.98, sigma_max=0.25,
    )
    eng = skyrme_gpu.EinsteinSkyrmeGPU(n_grid=4, length=20.0, c2=0.02, c4=1.15, m_pi=0.24, kappa_gh=0.03, use_sponge=True)
    eng.upload_state(skyrme0)
    eng.upload_sponge(g_sponge)
    eng.advance(1, 0.05, n_fixed_point=1, eps_ko=0.0, eps_ko_chiral=0.0)
    obs = eng.prepare_observables(b_thresh=0.0)
    assert np.isfinite(obs["n_min"]) and np.isfinite(obs["baryon"])
    view = skyrme_gpu.locked_view((10.0, 10.0, 10.0), 18.0, 0.4, 0.4, 0.4, 42.0, (24, 24))
    frame = eng.render_frame(view, b_scale=max(obs["b_max"], 1e-4), m_tot=2.0 * prof.mass_adm, supersample=1, upsample_2x=False)
    assert frame.shape == (24, 24, 3)
