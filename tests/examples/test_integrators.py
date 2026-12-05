"""Tests for shared geometric and symplectic time integrators in `examples.util.integrators`."""

from __future__ import annotations

import numpy as np

from examples.util.integrators import (
    adjoint_lie_midpoint_step,
    evolve_adjoint_lie_midpoint,
    evolve_leapfrog,
    evolve_midpoint,
    evolve_strang_leapfrog,
    evolve_verlet,
    left_lie_midpoint_step,
    lie_verlet_step,
    strang_leapfrog_step,
)
from numga import Algebra, NumpyContext
from numga.backend.jax import JaxContext


def test_verlet_preserves_oscillator_energy_bound():
    ga = Algebra("x+y+")
    mv = NumpyContext(ga).multivector
    q0 = (mv.x, 0.5 * mv.y)
    p0 = (0.0 * mv.x, 0.0 * mv.y)
    history = list(evolve_verlet(q0, p0, lambda q: (-q[0], -4.0 * q[1]), 0.05, 4, 25))
    energies = [
        float((0.5 * (p[0].scalar_norm_squared() + p[1].scalar_norm_squared()
                      + q[0].scalar_norm_squared() + 4.0 * q[1].scalar_norm_squared())).to_array())
        for q, p in history
    ]
    assert max(energies) - min(energies) < 5e-3


def test_midpoint_preserves_unitary_norm_on_numpy_and_jax():
    ga = Algebra("s+a+")
    Antivector = ga.gatype.antivector()
    for context in (NumpyContext(ga), JaxContext(ga)):
        mv = context.multivector
        initial = mv.s.dual().cast(Antivector)
        omega = 1.7
        dt = 0.04
        states = list(evolve_midpoint(initial, lambda state: omega * (mv.sa * state), dt, 2, 30, n_passes=8))
        norms = [float(state.scalar_norm_squared().to_array()) for state in states]
        assert max(abs(n - 1.0) for n in norms) < 1e-12


def test_leapfrog_preserves_coupled_oscillator_energy():
    ga = Algebra("x+y+")
    mv = NumpyContext(ga).multivector
    history = list(evolve_leapfrog(mv.x, 0.0 * mv.x, lambda b: 2.0 * b, lambda a: -2.0 * a, 0.05, 2, 40))
    energies = [float((a.scalar_norm_squared() + b.scalar_norm_squared()).to_array()) for a, b in history]
    assert max(energies) - min(energies) < 1e-2


def test_strang_leapfrog_is_time_reversible_and_bounded_on_numpy_and_jax():
    ga = Algebra("t-s+a+")
    Even = ga.gatype.even()
    for context in (NumpyContext(ga), JaxContext(ga)):
        mv = context.multivector
        metric = (mv.t >> Even).dual_inverse()
        mass, well, dt = 1.3, 0.7, 0.04
        rate = lambda e: mv.t * e * (mass * mv.s)
        rotor = (0.5 * dt * well * mv.sa).exp()
        inv_rotor = (-0.5 * dt * well * mv.sa).exp()
        a0 = mv.scalar().cast(Even)
        b0 = (0.4 * mv.ts).cast(Even)
        a1, b1 = strang_leapfrog_step(a0, b0, rate, rate, lambda x: rotor * x, dt)
        a_back, b_back = strang_leapfrog_step(a1, b1, rate, rate, lambda x: inv_rotor * x, -dt)
        err = (metric(a_back - a0) & (a_back - a0)).select[0] + (metric(b_back - b0) & (b_back - b0)).select[0]
        assert float(err.to_array()) < 1e-26
        history = list(evolve_strang_leapfrog(a0, b0, rate, rate, lambda x: rotor * x, dt, 4, 25))
        norms = [float(((metric(a) & a).select[0] + (metric(b) & b).select[0]).to_array()) for a, b in history]
        assert max(norms) - min(norms) < 1e-3


def test_lie_verlet_stays_on_spin3_and_conserves_energy():
    ga = Algebra("a+d+e+")
    mv = NumpyContext(ga).multivector
    rotor = (mv.de * 0.25).exp()
    momentum = (mv.de * 0.4 + mv.ea * 0.7 + mv.ad * 0.2).dual()
    inv_inertia = lambda p: (p & mv.de) * mv.de + 0.5 * (p & mv.ea) * mv.ea + (1.0 / 3.0) * (p & mv.ad) * mv.ad
    energy_of = lambda p: float((0.5 * (inv_inertia(p) & p)).to_array())
    e0 = energy_of(momentum)
    for _ in range(80):
        rotor, momentum = lie_verlet_step(
            rotor,
            momentum,
            lambda _, p: inv_inertia(p),
            lambda _, r, p: 2.0 * p.commutator(r),
            0.02,
            n_passes=3,
        )
    assert abs(float(rotor.scalar_norm_squared().to_array()) - 1.0) < 1e-13
    assert abs(energy_of(momentum) - e0) < 1e-5


def test_left_lie_midpoint_stays_on_spin3_and_conserves_energy_on_jax():
    ga = Algebra("a+d+e+")
    mv = JaxContext(ga).multivector
    Rotor = ga.gatype.rotor()
    rotor = (mv.de * 0.25).exp().cast(Rotor)
    momentum = (mv.de * 0.4 + mv.ea * 0.7 + mv.ad * 0.2).dual()
    inv_inertia = lambda p: (p & mv.de) * mv.de + 0.5 * (p & mv.ea) * mv.ea + (1.0 / 3.0) * (p & mv.ad) * mv.ad
    energy_of = lambda p: float((0.5 * (inv_inertia(p) & p)).to_array())
    e0 = energy_of(momentum)

    def rates(_, p):
        r = inv_inertia(p)
        return r, 2.0 * r.commutator(p)

    for _ in range(40):
        rotor, momentum = left_lie_midpoint_step(rotor, momentum, rates, 0.02, n_passes=6)
    assert abs(float(rotor.scalar_norm_squared().to_array()) - 1.0) < 1e-13
    assert abs(energy_of(momentum) - e0) < 1e-7


def test_adjoint_lie_midpoint_stays_on_sphere_without_renormalization():
    ga = Algebra("a+d+e+")
    mv = JaxContext(ga).multivector
    Bivector = ga.gatype.bivector()
    Momentum = Bivector.derive.dual
    pion = ((mv.ad + 0.5 * mv.de).normalized()).cast(Bivector)
    momentum = (mv.de * 0.6 + mv.ea * 0.3).dual().cast(Momentum)
    inv_inertia = lambda p: (p & mv.de) * mv.de + 0.5 * (p & mv.ea) * mv.ea + (1.0 / 3.0) * (p & mv.ad) * mv.ad

    def rates(_, p):
        r = inv_inertia(p)
        return r, r.commutator(p)

    # Single step and generator evolution both stay strictly on the unit sphere.
    stepped, _ = adjoint_lie_midpoint_step(pion, momentum, rates, 0.04, n_passes=6)
    assert abs(float(stepped.scalar_norm_squared().to_array()) - 1.0) < 1e-13
    history = list(evolve_adjoint_lie_midpoint(pion, momentum, rates, 0.04, 2, 10, n_passes=6))
    norms = [float(p.scalar_norm_squared().to_array()) for p, _ in history]
    assert max(abs(n - 1.0) for n in norms) < 1e-13
