"""Heat conduction through a crystal whose axes are turned against the cubical grid it is computed on."""

from examples.thermodynamics.lattice_conduction import core, render, scenarios


def test_a_heated_spot_steps_and_draws():
    topology, positions = scenarios.grid(6)
    heating = scenarios.heated_spot(positions)
    conduction_map, dual_areas = core.conduction(
        topology, positions, core.crystal_conductivity(scenarios.tilt, scenarios.conductivities),
    )
    states = list(core.heated_states(conduction_map, dual_areas, scenarios.capacity, heating, scenarios.step, 1))
    frames = list(render.temperature_frames(topology.shape, scenarios.hottest, states))
    assert len(frames) == 2 and frames[0].shape == (6, 6, 3)
    assert (states[-1] > 0).all()
