"""Checks that a four-stroke Carnot cycle satisfies energy balance, Maxwell equality, and renders cleanly."""
from examples.thermodynamics.heat_cycles import core, render, scenarios
from numga import dim


def test_cycle_runs_and_draws():
    states, step_heat, step_work = scenarios.cycle(4)
    net_heat = step_heat.sites.sum()
    net_work = step_work.sites.sum()
    expected_work = (scenarios.hot - scenarios.cold) * scenarios.entropy_span
    assert (net_heat - expected_work).abs() < core.mv.scalar(1e-10, unit=dim.energy)
    assert (net_work - expected_work).abs() < core.mv.scalar(1e-10, unit=dim.energy)
    heat_area, work_area = core.circulations(states, scenarios.capacity)
    assert (((heat_area - work_area) & core.unit_patch).abs() < core.mv.scalar(1e-10, unit=dim.temperature / dim.volume)).all()
    next(render.animate_cycle(scenarios.temperature_of, scenarios.pressure_of, states, scenarios.cycle_states(states)))
