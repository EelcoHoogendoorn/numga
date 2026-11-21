"""Step the GENERIC damped oscillator once and render its first frame."""

from __future__ import annotations

from numga import dim
from examples.thermodynamics.generic import core, render, scenarios


def test_release_runs():
    dt = core.mv.scalar(0.04, unit=dim.time)
    states = list(scenarios.release(2, 1, dt))
    kinetic, elastic, internal = scenarios.energies_of(states[-1])
    assert kinetic.unit == core.energy_dim
    assert elastic.unit == core.energy_dim
    assert internal.unit == core.energy_dim
    assert (core.mv.s & states[-1]).unit == core.entropy_dim
    next(render.damping(scenarios.energies_of, scenarios.surface_entropy_of, dt, iter(states)))
