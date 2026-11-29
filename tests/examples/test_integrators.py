"""Tests for shared orthogonal time integrators in `examples.util.integrators`."""

from __future__ import annotations

import numpy as np

from examples.util.integrators import (
    evolve_leapfrog,
    evolve_midpoint,
    evolve_rk4,
    evolve_verlet,
    lie_verlet_step,
    rk4_step,
)
from numga import Algebra, NumpyContext


def test_rk4_tracks_harmonic_rotation_on_extensors_and_tuples():
    ga = Algebra("s+a+")
    mv = NumpyContext(ga).multivector
    initial = mv.s.dual()
    omega = 1.7
    dt = 0.02
    n_steps = 50
    states = list(evolve_rk4(initial, lambda state: omega * (mv.sa * state), dt, 1, n_steps + 1))
    expected = (mv.sa * (0.5 * omega * dt * n_steps)).exp() >> initial
    np.testing.assert_allclose(
        (states[-1] - expected).scalar_norm_squared().to_array(), 0.0, atol=1e-12,
    )

    # Tuple states advance both channels simultaneously.
    pair_next = rk4_step((initial, 2.0 * initial), lambda pair: (mv.sa * pair[0], -mv.sa * pair[1]), dt)
    assert len(pair_next) == 2
    np.testing.assert_allclose(
        (pair_next[0].scalar_norm_squared() - 1.0).to_array(), 0.0, atol=1e-10,
    )
    np.testing.assert_allclose(
        (pair_next[1].scalar_norm_squared() - 4.0).to_array(), 0.0, atol=1e-10,
    )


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


def test_midpoint_preserves_unitary_norm_to_machine_precision():
    ga = Algebra("s+a+")
    mv = NumpyContext(ga).multivector
    initial = mv.s.dual()
    omega = 1.7
    dt = 0.04
    states = list(evolve_midpoint(initial, lambda state: omega * (mv.sa * state), dt, 1, 60, n_passes=10))
    norms = [float(state.scalar_norm_squared().to_array()) for state in states]
    assert max(abs(n - 1.0) for n in norms) < 1e-12


def test_leapfrog_preserves_coupled_oscillator_energy():
    ga = Algebra("x+y+")
    mv = NumpyContext(ga).multivector
    history = list(evolve_leapfrog(mv.x, 0.0 * mv.x, lambda b: 2.0 * b, lambda a: -2.0 * a, 0.05, 2, 40))
    energies = [float((a.scalar_norm_squared() + b.scalar_norm_squared()).to_array()) for a, b in history]
    assert max(energies) - min(energies) < 1e-2


def test_lie_verlet_stays_on_spin3_and_conserves_energy():
    ga = Algebra("a+d+e+")
    mv = NumpyContext(ga).multivector
    rotor = (mv.de * 0.25).exp()
    momentum = (mv.de * 0.4 + mv.ea * 0.7 + mv.ad * 0.2).dual()
    inertia = lambda r: (r & mv.de.dual()) * mv.de.dual() + 2.0 * (r & mv.ea.dual()) * mv.ea.dual() + 3.0 * (r & mv.ad.dual()) * mv.ad.dual()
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
