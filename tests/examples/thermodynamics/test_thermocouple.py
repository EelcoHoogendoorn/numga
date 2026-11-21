"""Coarse-grid checks verify transport symmetry, positive dissipation, transient Seebeck-Peltier equality, and thermocouple rendering."""

import matplotlib.pyplot as plt
import numpy as np

from numga import dim, stack
from examples.thermodynamics.thermocouple import core, render, scenarios

mv = core.mv
coarse_spacing = 0.1
n_steps = 2


def test_response_symmetry_and_dissipation() -> None:
    responses = core.response(scenarios.charges, scenarios.entropies, scenarios.mobilities)   # [2] Flux- <- Drive+
    power_density = core.energy_dim / (dim.length**2 * dim.time)
    asymmetry = responses.adjugate() - responses
    electric_drives = stack((mv.xt, mv.yt)) * (dim.voltage / dim.length)                      # [2] Drive+, voltage/length
    thermal_drives = stack((mv.xs, mv.ys)) * (dim.temperature / dim.length)                   # [2] Drive+, temperature/length
    for drives in (electric_drives, thermal_drives):
        dissipation = drives & responses[:, None](drives)
        assert dissipation.unit == power_density
        assert (dissipation > mv.scalar(0.0, unit=power_density)).all()
        assert ((drives & asymmetry[:, None](drives)).abs() < mv.scalar(1e-12, unit=power_density)).all()
    cross = (electric_drives & responses[:, None](thermal_drives)) - (thermal_drives & responses[:, None](electric_drives))
    assert cross.unit == power_density
    assert (cross.abs() < mv.scalar(1e-12, unit=power_density)).all()


def test_seebeck_voltage_matches_peltier_cooling() -> None:
    topology, vertices, metals, first_foot, second_foot, junction_vertices = scenarios.hairpin(coarse_spacing)
    loss_map, storage_map = scenarios.operators(topology, vertices, metals, second_foot)
    states = [
        state
        for state, _ in zip(
            scenarios.states(topology, loss_map, storage_map, first_foot, second_foot, junction_vertices),
            range(n_steps),
        )
    ]
    voltage, cooling = scenarios.readings(topology, second_foot, junction_vertices, states)
    assert voltage.unit == core.reading_dim and cooling.unit == core.reading_dim
    assert ((voltage - cooling).abs() < mv.scalar(1e-9, unit=core.reading_dim)).all()
    assert voltage[-1] > mv.scalar(0.0, unit=core.reading_dim)
    coarse_resolution = mv.scalar(60.0, unit=dim.pixel / dim.length)
    next(iter(render.animation(topology, vertices, metals, (first_foot, second_foot), coarse_resolution, states[-1], states)))
    plt.close(render.hairpin_figure(topology, vertices, metals, (first_foot, second_foot), coarse_resolution))
    plt.close(render.readings_figure(scenarios.time_step * np.arange(n_steps), voltage, cooling))
