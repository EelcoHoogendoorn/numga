"""Tests for `examples.util.solvers` folded-spectrum preconditioned conjugate-gradient and LOBPCG
solvers on both `NumpyContext` and `JaxContext` over a periodic `Cubical` torus."""

from __future__ import annotations

import numpy as np
import pytest

from examples.util.solvers import (
    conjugate_gradient,
    lobpcg,
    solve_folded_ground_state,
    solve_self_consistent_ground_state,
    solve_shifted_modes,
)
from numga import Algebra, NumpyContext
from numga.topology import Cubical


def _run_1d_dirac_well(ctx):
    ga = ctx.algebra
    mv = ctx.multivector
    Electron = ga.gatype.even()
    electron_duality = (mv.t >> Electron).dual_inverse()
    mass = 1.0
    n_sites = 11
    span = 8.0
    spacing = span / n_sites
    cubical = Cubical.torus((n_sites,))
    tail, head = cubical.incidence[1, 0]
    centered = (tail.adjugate() * head - head.adjugate() * tail) / (2.0 * spacing)
    laplacian = -(cubical.d[0].adjugate() * cubical.d[0]) / (spacing ** 2)

    x_values = (np.arange(n_sites) - 0.5 * n_sites) * spacing
    x_coord = mv.scalar(x_values[:, None]).field()
    well = -0.6 * (-0.35 * (x_coord * x_coord)).exp()
    shift = 0.25 * mass

    def inner(left, right):
        return spacing * (electron_duality(left) & right).select[0].sites.sum()

    def hamiltonian(state, potential):
        grad = mv.x * (centered * state)
        return mv.sa * (mv.t * (grad + (potential * mv.t) * (mv.sa * state) + state * (mass * mv.s)))

    seed_proj = 0.5 * (mv.scalar() + mv.sat * mv.scalar() * mv.s)
    initial = (-0.25 * (x_coord * x_coord)).exp() * seed_proj

    fixed_state, fixed_ev, fixed_res = solve_folded_ground_state(
        lambda s: hamiltonian(s, well),
        initial,
        shift,
        inner,
        lambda g: g,
        lambda s: s,
        36,
        14,
    )
    assert 0.0 < float(fixed_ev.to_array()) < mass
    assert float(fixed_res.to_array()) < 1e-4
    np.testing.assert_allclose(float(inner(fixed_state, fixed_state).to_array()), 1.0, atol=1e-12)

    # Self-consistent repulsive Hartree term raises the orbital eigenvalue above the bare well.
    scf_state, scf_ev, scf_res = solve_self_consistent_ground_state(
        lambda s, phi: hamiltonian(s, well + 0.15 * phi),
        initial,
        0.0 * well,
        lambda s, prev, mix: (1.0 - mix) * prev + mix * (electron_duality(s) & s).select[0],
        shift,
        inner,
        lambda g: g,
        lambda s: s,
        36,
        14,
        0.4,
    )
    assert float(fixed_ev.to_array()) < float(scf_ev.to_array()) < mass
    assert float(scf_res.to_array()) < 1e-3
    np.testing.assert_allclose(float(inner(scf_state, scf_state).to_array()), 1.0, atol=1e-12)
    return float(fixed_ev.to_array()), float(scf_ev.to_array())


def test_folded_and_scf_ground_state_match_between_numpy_and_jax():
    ga = Algebra("x+t-") * Algebra("s+a+")
    np_ev, np_scf_ev = _run_1d_dirac_well(NumpyContext(ga, execution="sparse"))

    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from numga.backend.jax import JaxContext

    jax_ev, jax_scf_ev = _run_1d_dirac_well(JaxContext(ga, execution="sparse"))
    np.testing.assert_allclose(jax_ev, np_ev, atol=1e-10)
    np.testing.assert_allclose(jax_scf_ev, np_scf_ev, atol=1e-10)


def test_conjugate_gradient_lobpcg_and_shifted_modes_on_numpy_and_jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from numga.backend.jax import JaxContext

    ga = Algebra("x+t-") * Algebra("s+a+")
    n_sites = 11
    span = 8.0
    spacing = span / n_sites
    cubical = Cubical.torus((n_sites,))
    laplacian = -(cubical.d[0].adjugate() * cubical.d[0]) / (spacing ** 2)
    x_values = (np.arange(n_sites) - 0.5 * n_sites) * spacing

    for ctx in (NumpyContext(ga, execution="sparse"), JaxContext(ga, execution="sparse")):
        mv = ctx.multivector
        x_coord = mv.scalar(x_values[:, None]).field()

        # Linear conjugate gradient inverts (-laplacian + 1) cleanly on Scalar fields.
        rhs = (-0.4 * (x_coord * x_coord)).exp()
        sol = conjugate_gradient(
            lambda f: -(laplacian * f) + f,
            rhs,
            lambda a, b: (a * b).sites.sum(),
            30,
        )
        np.testing.assert_allclose((-(laplacian * sol) + sol - rhs).batch().to_array(), 0.0, atol=1e-10)

        # Block LOBPCG finds lowest 2 eigenvalues of (-laplacian + x^2/4) on Scalar fields.
        rng = np.random.default_rng(5)
        potential = 0.25 * (x_coord * x_coord)
        initial = ctx.extensor(ga.gatype.scalar(), rng.normal(size=(4, n_sites, 1))).field()
        evals, _, rel_res = lobpcg(
            lambda blk: -(laplacian * blk) + potential[None] * blk,
            lambda blk: blk,
            initial,
            2,
            60,
            1e-8,
        )
        assert float(rel_res.max().to_array()) < 1e-6
        assert float(evals[0].to_array()) < float(evals[1].to_array())

        # Shifted signed LOBPCG recovers the exact same lowest eigenvalue near shift = 0.0.
        signed_e, _, signed_res, _ = solve_shifted_modes(
            lambda blk: -(laplacian * blk) + potential[None] * blk,
            lambda blk: blk,
            initial,
            0.0,
            2,
            1e-7,
            60,
        )
        np.testing.assert_allclose(float(signed_e[0].to_array()), float(evals[0].to_array()), atol=1e-5)
        assert float(signed_res[0].to_array()) < 1e-4
