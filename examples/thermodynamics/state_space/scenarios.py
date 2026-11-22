"""Two cylinders take in equal slices of heat, one latched at fixed volume and one loaded under a weight at fixed
pressure."""
from __future__ import annotations

from collections.abc import Iterator

from numga import dim
from examples.thermodynamics.state_space import core

thermal_capacity = 1.5 * core.gas_constant                                    # [] Scalar+
n_cylinders = 2


# --- math -----------------------------------------------------------------------------
def temperature_of(states: core.State) -> core.Scalar:
    """Temperatures of the gas states."""
    return core.response(states, thermal_capacity)[0]


def pressure_of(states: core.State) -> core.Scalar:
    """Pressures of the gas states."""
    return core.response(states, thermal_capacity)[1]


def initial() -> core.State:
    """Initial states of both cylinders at unit volume, unit temperature, and zero reference entropy."""
    zero_entropy = 0 * core.gas_constant                                      # [] Scalar+
    return (core.mv.s.dual() * zero_entropy + core.mv.v.dual() * core.reference_volume)[None].broadcast_to((n_cylinders,))   # [n_cylinders] State-


def equal_heating(total_heat: core.Scalar, n_steps: int) -> Iterator[tuple[core.State, core.State, core.Scalar]]:
    """Yields the latched and loaded cylinders' states, their heating directions, and the cumulative heat added at each
    step."""
    states = initial()
    for step in range(n_steps + 1):
        directions, _ = core.heating_direction(states, core.constraints(states, thermal_capacity), thermal_capacity)
        yield states, directions, step * total_heat / n_steps
        states = core.heating_step(states, total_heat / n_steps, thermal_capacity)


if __name__ == "__main__":
    from examples.util.animation import save_animation, save_figure
    from examples.thermodynamics.state_space import render

    total_heat = core.mv.scalar(2.4, unit=dim.energy)                         # [] Scalar+
    n_steps, frame_duration_ms = 97, 40
    first, directions, _ = next(equal_heating(total_heat, n_steps))
    save_figure(render.draw_directions(temperature_of, pressure_of, first, directions), "thermodynamics_heating_charts")
    save_animation(render.heating(temperature_of, pressure_of, equal_heating(total_heat, n_steps)),
                   "thermodynamics_heating", frame_duration_ms)
