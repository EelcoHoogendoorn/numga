"""Cools a van der Waals fluid along its critical isochore toward the critical point and tracks its fluctuation metric
and scalar curvature."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from numga import dim
from examples.thermodynamics.ruppeiner import core

mv = core.mv
unit_temperature = mv.scalar(1.0, unit=dim.temperature)                           # [] Scalar+, temperature
unit_volume = mv.scalar(1.0, unit=dim.volume)                                     # [] Scalar+, volume
attraction = mv.scalar(9 / 8, unit=core.attraction_dim)                           # [] Scalar+, energy*volume
exclusion = mv.scalar(1 / 3, unit=dim.volume)                                     # [] Scalar+, volume
capacity = mv.scalar(1.5, unit=core.entropy_dim)                                  # [] Scalar+, energy/temperature


# --- math -----------------------------------------------------------------------------
def metric_of(states: core.State) -> core.Metric:
    return core.metric(states, attraction, exclusion, capacity)


def curvature_of(states: core.State) -> core.Scalar:
    return core.thermodynamic_curvature(states, attraction, exclusion, capacity)


def pressure_of(states: core.State) -> core.Scalar:
    return core.pressure(states, attraction, exclusion)


def cooling_path(temperatures: core.Scalar) -> Iterator[core.State]:
    """Generates states along the critical volume cooling steadily through the given temperatures."""
    for frame in range(len(temperatures)):
        yield mv.t.dual() * temperatures[frame] + mv.v.dual() * unit_volume


def main() -> None:
    from examples.util.animation import save_animation, save_figure
    from examples.thermodynamics.ruppeiner import render

    n_frames, frame_duration_ms, n_samples = 96, 40, 100
    warm_state = mv.t.dual() * (1.8 * unit_temperature) + mv.v.dual() * unit_volume             # [] State-
    temperatures = unit_temperature * np.linspace(1.8, 1.02, n_frames)                          # [n_frames] Scalar+, temperature
    offsets = np.geomspace(0.002, 0.8, n_samples)
    supercritical_states = mv.t.dual() * ((1 + offsets) * unit_temperature) + mv.v.dual() * unit_volume  # [n_samples] State-
    save_figure(render.draw_landscape(metric_of, curvature_of, pressure_of, warm_state), "ruppeiner_landscape")
    save_animation(render.fluctuations(metric_of, curvature_of, pressure_of, cooling_path(temperatures)),
                   "ruppeiner_fluctuations", frame_duration_ms)
    save_figure(render.draw_scaling(supercritical_states, curvature_of), "ruppeiner_scaling")

    # checks
    path_states = mv.t.dual() * temperatures + mv.v.dual() * unit_volume                        # [n_frames] State-
    thermal_scale = capacity / unit_temperature.squared()                                       # [] Scalar+, energy/temperature^3
    assert (((metric_of(path_states)(mv.t.dual()) & mv.t.dual())
             - capacity / temperatures ** 2).abs() < 1e-12 * thermal_scale).all()
    assert ((metric_of(path_states)(mv.t.dual()) & mv.v.dual()).abs() < 1e-12).all()
    assert (curvature_of(supercritical_states[0]) * (2 * capacity * offsets[0] ** 2) - 1).abs() < 0.01


if __name__ == "__main__":
    main()
