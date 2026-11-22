"""Tests for the air-conditioning psychrometric chart example."""
import numpy as np

from numga import dim
from examples.thermodynamics.property_charts import core, render, scenarios


def test_conditioning_balances_and_renders():
    path, key_states, directions, (cooling, condensate, reheating, supply) = scenarios.conditioning(5)
    inlet, outlet = key_states[0], key_states[1]
    supply_state = path[-1]
    outlet_slope = core.relative_humidity_slope(outlet, scenarios.pressure)

    energy_tol = core.mv.scalar(1e-10, unit=core.specific_energy_dim)
    slope_tol = core.mv.scalar(1e-12, unit=1 / dim.temperature)
    assert not np.shares_memory(directions.kernel, np.empty(0)) and directions.kernel.size == 4
    assert (((core.mv.t & directions) - 1).abs() < 1e-12).all()
    assert ((core.mv.w & directions[0]).abs() < slope_tol).all()
    assert ((outlet_slope & directions[1]).abs() < slope_tol).all()
    assert (((core.mv.w & inlet) - (core.mv.w & supply_state) - condensate).abs() < 1e-12).all()
    assert ((core.enthalpy(inlet) - core.enthalpy(supply_state) - cooling
             - condensate * core.liquid_heat * scenarios.coil_temperature + reheating).abs() < energy_tol).all()
    assert (scenarios.relative_humidity_of(path) <= 1 + 1e-10).all()
    assert supply < scenarios.inlet_relative_humidity

    frame = next(render.conditioning(scenarios.relative_humidity_of, core.enthalpy, path, key_states, directions,
                                     scenarios.air_states(path)))
    assert frame.ndim == 3 and frame.shape[2] == 3
