"""A reversible Carnot engine heated and cooled between two thermal reservoirs."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.thermodynamics.heat_cycles import core
from numga import dim, stack
from numga.topology import Topology

capacity = core.mv.scalar(1.5, unit=core.entropy_dim)                                     # [] Scalar+, energy/temperature
hot = core.mv.scalar(1.5, unit=dim.temperature)                                           # [] Scalar+, temperature
cold = core.mv.scalar(1.0, unit=dim.temperature)                                          # [] Scalar+, temperature
entropy_span = core.mv.scalar(1.0, unit=core.entropy_dim)                                 # [] Scalar+, energy/temperature
n_steps, frame_duration_ms = 28, 40


# --- math -----------------------------------------------------------------------------
def corners() -> tuple[Topology, core.Scalar, core.Scalar]:
    """Corner loop topology and corner entropies and temperatures for the four Carnot strokes."""
    zero_entropy = core.mv.scalar(0.0, unit=core.entropy_dim)                             # [] Scalar+, energy/temperature
    corner_entropy = stack((zero_entropy, entropy_span, entropy_span, zero_entropy)).field()   # Scalar+[V], energy/temperature
    corner_temperature = stack((hot, hot, cold, cold)).field()                            # Scalar+[V], temperature
    return Topology.loops([corner_entropy.sites.count]), corner_entropy, corner_temperature


def cycle(n_steps: int) -> tuple[core.State, core.Scalar, core.Scalar]:
    """Closed loop of states across all strokes, with midpoint heat absorbed and work done along each step."""
    around, corner_entropy, corner_temperature = corners()
    V, E = around.n_elements
    starts = core.mv.scalar(np.tile(np.arange(n_steps) / n_steps, E)[:, None]).field()            # Scalar+[E * n_steps]
    middles = core.mv.scalar(np.tile((np.arange(n_steps) + 0.5) / n_steps, E)[:, None]).field()   # Scalar+[E * n_steps]
    states, _ = core.stroke_samples(starts, around, corner_entropy, corner_temperature, capacity, n_steps)
    mid_states, tangents = core.stroke_samples(middles, around, corner_entropy, corner_temperature, capacity, n_steps)
    heat_rate, work_rate = core.exchanges(mid_states, tangents, capacity)                 # Scalar+[E * n_steps], Scalar+[E * n_steps]
    return states, heat_rate / n_steps, work_rate / n_steps


def temperature_of(states: core.State) -> core.Scalar:
    """Absolute temperature at each gas state."""
    return core.temperature_of(states, capacity)


def pressure_of(states: core.State) -> core.Scalar:
    """Pressure at each gas state."""
    return core.pressure_of(states, capacity)


def cycle_states(states: core.State) -> Iterator[core.State]:
    """Yield each gas state in turn around the cycle."""
    for state in states.batch():
        yield state


def main() -> None:
    from examples.thermodynamics.heat_cycles import render
    from examples.util.animation import save_animation, save_figure

    states, _, _ = cycle(n_steps)
    save_figure(render.draw_cycle(temperature_of, pressure_of, states), "thermodynamics_heat_cycle")
    save_animation(render.animate_cycle(temperature_of, pressure_of, states, cycle_states(states)),
                   "thermodynamics_heat_cycle", frame_duration_ms)


if __name__ == "__main__":
    main()
