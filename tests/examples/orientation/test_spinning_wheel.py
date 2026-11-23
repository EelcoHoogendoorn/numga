"""Tests angular momentum, kinetic energy, torque, power, reflection symmetry, and rendering for spinning wheels in the plane and in space."""

import matplotlib.pyplot as plt
import numpy as np

from numga import dim
from examples import instantiate
from examples.orientation.spinning_wheel import render, scenarios


def test_wheels_in_the_plane_and_in_space():
    for scene in (scenarios.wheel_in_the_plane, scenarios.wheel_in_space):
        points, pushes, rates, momenta, energies, torques, powers = scene()
        core = instantiate(scenarios.CORE, rates.algebra, units=True)
        wheel_masses = scenarios.masses * core.mv.scalar(1.0, unit=dim.mass)

        assert ((energies / scenarios.energy_dim - scenarios.masses.sum() * scenarios.speed ** 2 / 2).abs() < 1e-9).all()
        assert ((powers / scenarios.power_dim - scenarios.push_strength * scenarios.speed).abs() < 1e-9).all()
        assert (momenta[1] - (core.mv.x >> momenta[0])).antinorm() / scenarios.momentum_dim < 1e-9
        assert (torques[1] - (core.mv.x >> torques[0])).antinorm() / scenarios.energy_dim < 1e-9

        state = next(core.turning(points, pushes, rates, np.zeros(1) * core.mv.scalar(1.0, unit=dim.time)))
        figure = render.draw_wheels(points, rates, wheel_masses, state)
        figure.canvas.draw()
        plt.close(figure)
