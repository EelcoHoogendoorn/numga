"""Step the two-body heat exchange once and render its first frame."""

from numga import dim
from examples.thermodynamics.entropy_production import core, render, scenarios


def test_exchange_runs_and_draws():
    states = list(scenarios.exchange(2, 1))
    state, elapsed = states[-1]
    assert state.unit == dim.energy
    assert elapsed.unit == dim.time
    assert scenarios.entropy_of(state).unit == core.entropy_dim
    assert scenarios.temperatures_of(state).unit == dim.temperature
    next(
        render.exchange(
            scenarios.entropy_of,
            scenarios.entropy_potential_of,
            scenarios.temperatures_of,
            core.transfer,
            scenarios.capacities,
            iter(states),
        )
    )
