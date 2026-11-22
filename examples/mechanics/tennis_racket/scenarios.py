"""Scenarios for the tennis racket theorem across Euclidean dimensions and Lie-group integrators."""

from __future__ import annotations

from collections.abc import Iterator

from numga import Algebra, dim
from examples import instantiate

dimension = 4
step = 0.25
runtime = 200.0
seed = 42
compared_dimensions = (3, 4, 5)
comparison_runtime = 100.0
integrators = ("verlet", "rk4", "rkmk4")


# --- math -----------------------------------------------------------------------------
def spinning_racket(dimension: int, dt: float, runtime: float, seed: int):
    """Torque-free motion in `dimension` dimensions yields the rates and kinetic energies."""
    n_steps = int(runtime / dt)
    core = instantiate("examples.mechanics.tennis_racket.core", Algebra.from_pqr(dimension, 0, 0), units=True)
    motors, rates, inertia, inverse_inertia = core.racket(seed)
    step_dt = core.mv.scalar(dt, unit=dim.time)                                                 # [] Scalar+
    _, step_rates = core.simulated_trajectory(motors, rates, inertia, inverse_inertia, core.lie.explicit_verlet, step_dt, n_steps)  # [n_steps + 1, ...] Motor+, Rate+
    return step_rates, core.lie.kinetic_energy(step_rates, inertia)


def integrator_comparison(dimensions: tuple[int, ...], dt: float, runtime: float, seed: int) -> Iterator:
    """Yields `(dimension, name, drift)` with world-momentum drift per integrator."""
    n_steps = int(runtime / dt)
    for space_dim in dimensions:
        core = instantiate("examples.mechanics.tennis_racket.core", Algebra.from_pqr(space_dim, 0, 0), units=True)
        motors, rates, inertia, inverse_inertia = core.racket(seed)
        step_dt = core.mv.scalar(dt, unit=dim.time)                                             # [] Scalar+
        for name in integrators:
            integrator = getattr(core.lie, f"explicit_{name}")
            step_motors, step_rates = core.simulated_trajectory(motors, rates, inertia, inverse_inertia, integrator, step_dt, n_steps)
            yield space_dim, name, core.momentum_drift(step_motors, step_rates, inertia)


# --- plumbing -------------------------------------------------------------------------
def main() -> None:
    from examples.util.animation import save_figure
    from examples.mechanics.tennis_racket import render

    rates, energies = spinning_racket(dimension, step, runtime, seed)
    save_figure(render.trajectories_figure(rates, energies), "tennis_racket")
    curves = list(integrator_comparison(compared_dimensions, step, comparison_runtime, seed))
    save_figure(render.integrator_comparison_figure(curves, step), "tennis_racket_integrators")

    # checks
    # Every body keeps its kinetic energy to step accuracy, and Munthe-Kaas keeps world momentum far better than Verlet or RK4.
    assert ((energies / energies[0] - 1).abs() < 1e-4).all()
    worst = {(space_dim, name): drift.max() for space_dim, name, drift in curves}
    for space_dim in compared_dimensions:
        assert bool(worst[space_dim, "rkmk4"] < 0.1 * worst[space_dim, "verlet"])
        assert bool(worst[space_dim, "rkmk4"] < 0.1 * worst[space_dim, "rk4"])


if __name__ == "__main__":
    main()
