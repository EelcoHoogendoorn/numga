"""Smoke and dimensional checks for van der Waals coexistence and isobaric heating."""
import numpy as np

from numga import dim
from examples.thermodynamics.phase_change import core, render, scenarios


def test_heating_runs_and_draws():
    temperature = scenarios.boiling_temperature
    states = list(scenarios.heating(temperature, scenarios.cold_temperature, scenarios.hot_temperature, 3))
    volume, fluid_temperature, enthalpy, liquid_volume = states[0]
    assert volume.gatype.unit == dim.volume
    assert fluid_temperature.gatype.unit == dim.temperature
    assert enthalpy.gatype.unit == dim.energy
    assert liquid_volume.gatype.unit == dim.volume
    next(render.heating(scenarios.pressure_at, scenarios.enthalpy_at, scenarios.coexistence_at, scenarios.isobar_at,
                        temperature, iter(states)))


def test_coexistence_units_and_residual():
    temperature = scenarios.boiling_temperature
    state = scenarios.coexistence_at(temperature)
    assert state.gatype.unit == dim.volume
    liquid, vapour = core.liquid_volume(state), core.vapour_volume(state)
    saturation = scenarios.pressure_at(liquid, temperature)
    assert saturation.gatype.unit == core.pressure_dim
    residual = core.mismatch(state, temperature, scenarios.capacity, scenarios.attraction, scenarios.exclusion,
                             scenarios.gas_constant)
    np.testing.assert_allclose(core.liquid_volume(residual).to_array(), 0, atol=1e-10)
    np.testing.assert_allclose(core.vapour_volume(residual).to_array(), 0, atol=1e-10)
