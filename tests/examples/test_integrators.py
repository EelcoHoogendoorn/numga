"""Tests for shared orthogonal time integrators in `examples.util.integrators`."""

from __future__ import annotations

import numpy as np

from examples.util.integrators import evolve_rk4, evolve_verlet, rk4_step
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
