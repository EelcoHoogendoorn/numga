"""This module defines scenario parameters and the entry point for a steadily heated spot in a
crystal turned against its cubical grid.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.thermodynamics.lattice_conduction import core
from examples.util import shapes
from numga.topology import Cubical

mv = core.mv

# Vertices along each axis of the grid, and the step between neighbouring vertices.
n_sites, spacing = 128, 1.0
# The crystal's turn against the grid, and its conductivities along its two directions.
tilt = np.pi / 6
conductivities = np.array([4.0, 0.5])                                         # [2]
# Heat capacity per area, the heated spot's width, and the heat received in a unit of time.
capacity, spot_width, power = 1.0, 2.0, 1.0
# The step in time, and the frames of the animation, one a step.
step, n_frames = 2.0, 60
n_steps = n_frames - 1
frame_duration_ms = 40
# The temperature at the top of the colour scale, the spot's at the end of the run.
hottest = 0.24


def grid(n_grid: int) -> tuple[Cubical, core.Point]:
    """The open cubical grid holds an origin-centred topology of `n_grid` vertices per axis and
    their vertex positions."""
    axis = (np.arange(n_grid) - n_grid // 2) * spacing                        # [n_grid]
    topology, coordinates = shapes.cubical_box([axis, axis])
    return topology, mv.vector(coordinates).dual().field()


def heated_spot(positions: core.Point) -> core.Antiscalar:
    """The steady heat source deposits power around the origin in a round Gaussian spot."""
    spot = (-0.5 * (positions.antinorm() / spot_width).squared()).exp()       # Scalar+[V]
    return (power * spot / spot.sites.sum()).dual()


def heated_crystal() -> tuple[Cubical, core.Point, core.Scalar, Iterator[core.Scalar]]:
    """The heated-crystal scenario pairs the cubical topology, vertex positions, and control areas
    with the stream of temperatures."""
    topology, positions = grid(n_sites)
    heating = heated_spot(positions)                                          # Antiscalar-[V]
    conduction_map, dual_areas = core.conduction(
        topology, positions, core.crystal_conductivity(tilt, conductivities),
    )
    return topology, positions, dual_areas, core.heated_states(
        conduction_map, dual_areas, capacity, heating, step, n_steps,
    )


def main() -> None:
    from examples.thermodynamics.lattice_conduction import render
    from examples.util.animation import save_animation

    topology, positions, dual_areas, states = heated_crystal()
    drawn = []

    def recorded() -> Iterator[core.Scalar]:
        for temperature in states:
            drawn.append(temperature)
            yield temperature

    save_animation(render.temperature_frames(topology.shape, hottest, recorded()), "lattice_conduction",
                   frame_duration_ms)

    # checks
    last = drawn[-1]                                                          # Scalar+[V]
    # The crystal has kept every unit of heat it was given.
    assert ((capacity * dual_areas * last).sites.sum() / (power * step * n_steps) - 1).abs() < 1e-6
    # The warm region is long along the crystal's well-conducting direction and short across it.
    turn = (mv.xy * (-tilt / 2)).exp()                                        # [] Rotor+
    reaches = ((turn >> core.axes) & positions).squared()                     # [2] Scalar+[V]
    spreads = (reaches * dual_areas * last).sites.sum()                       # [2] Scalar+
    assert spreads[0] > 4 * spreads[1]


if __name__ == "__main__":
    main()
