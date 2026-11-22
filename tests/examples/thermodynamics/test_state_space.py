"""Checks that constrained heating of the latched and loaded cylinders steps cleanly and renders a frame."""
from numga import dim
from examples.thermodynamics.state_space import core, render, scenarios


def test_heating_runs_and_draws():
    total_heat = core.mv.scalar(2.4, unit=dim.energy)
    stages = list(scenarios.equal_heating(total_heat, 1))
    assert scenarios.temperature_of(stages[-1][0]).unit == dim.temperature
    assert scenarios.pressure_of(stages[-1][0]).unit == core.pressure_dim
    next(render.heating(scenarios.temperature_of, scenarios.pressure_of, iter(stages)))
