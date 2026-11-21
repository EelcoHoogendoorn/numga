"""Tests for a cellular flame check energy conservation along the reaction direction and step and render one frame on a
coarse triangulated disc."""

import numpy as np

from numga import dim
from examples.thermodynamics.flame import core, render, scenarios

mv = core.mv


def test_reaction_conserves_enthalpy():
    reaction = scenarios.adiabatic_rise * core.heat - core.fuel
    pairing = scenarios.energy & reaction
    assert pairing.unit == dim.temperature
    np.testing.assert_allclose(pairing.to_array(), 0.0, atol=1e-15)


def test_burning_runs_and_draws():
    topology, vertices, frames = scenarios.flame_states(4, scenarios.n_unshown + 1, 1)
    parcels, reaction_rate = next(frames)
    assert (mv.h & parcels).unit == dim.temperature
    assert (mv.f & parcels).unit == dim.none
    assert reaction_rate.unit == 1 / dim.time
    next(render.animate(topology, vertices, scenarios.radius, scenarios.energy, [(parcels, reaction_rate)]))
