"""Two insulated bodies at different temperatures exchange heat until their temperatures equalize."""

from __future__ import annotations

from collections.abc import Iterator

from numga import dim, stack
from examples.thermodynamics.entropy_production import core

mv = core.mv
capacity_a = mv.scalar(1.0, unit=core.entropy_dim)                                # [] Scalar+, energy/temperature
capacity_b = mv.scalar(2.0, unit=core.entropy_dim)                                # [] Scalar+, energy/temperature
capacities = stack((capacity_a, capacity_b))                                      # [2] Scalar+, energy/temperature
conductance = mv.scalar(0.6, unit=core.conductance_dim)                           # [] Scalar+, energy/(temperature*time)
initial_temperature_a = mv.scalar(2.8, unit=dim.temperature)                      # [] Scalar+, temperature
initial_temperature_b = mv.scalar(0.6, unit=dim.temperature)                      # [] Scalar+, temperature

initial_state = (
    mv.a.dual() * (capacity_a * initial_temperature_a)
    + mv.b.dual() * (capacity_b * initial_temperature_b)
)                                                                                 # [] State-, energy
relaxation_time = 1 / (conductance * (1 / capacity_a + 1 / capacity_b))           # [] Scalar+, time


# --- math -----------------------------------------------------------------------------
def entropy_of(states: core.State) -> core.Scalar:
    """Total entropy of the two-body pair at each state."""
    return core.entropy(states, capacity_a, capacity_b)


def entropy_potential_of(states: core.State) -> core.Potential:
    """Entropic potential of the two-body pair at each state."""
    return core.entropy_potential(states, capacity_a, capacity_b)


def temperatures_of(states: core.State) -> core.Scalar:
    """Temperatures of the two bodies stacked along their trailing axis."""
    return stack(core.temperatures(states, capacity_a, capacity_b), axis=-1)


def exchange(n_frames: int, n_relaxation_times: float) -> Iterator[tuple[core.State, core.Scalar]]:
    """Yield the state and elapsed time at each frame over `n_relaxation_times` relaxation times."""
    dt = n_relaxation_times * relaxation_time / (n_frames - 1)
    state = initial_state
    for frame in range(n_frames):
        yield state, frame * dt
        state = core.advance(state, capacity_a, capacity_b, conductance, dt)


def main() -> None:
    from examples.thermodynamics.entropy_production import render
    from examples.util.animation import save_animation, save_figure

    n_frames, n_relaxation_times, frame_duration_ms = 135, 5, 40
    frames = list(exchange(n_frames, n_relaxation_times))
    first_state, _ = frames[0]                                                    # [] State-, energy
    save_figure(
        render.draw(entropy_of, entropy_potential_of, temperatures_of, core.transfer, capacities, first_state),
        "entropy_production",
    )
    save_animation(
        render.exchange(entropy_of, entropy_potential_of, temperatures_of, core.transfer, capacities, iter(frames)),
        "entropy_production",
        frame_duration_ms,
    )

    # checks
    states = stack([state for state, _ in frames])                                # [n_frames] State-, energy
    entropies = entropy_of(states)                                                # [n_frames] Scalar+, energy/temperature
    assert (((core.energy_potential & states) - (core.energy_potential & initial_state)).abs()
            < mv.scalar(1e-6, unit=dim.energy)).all()
    assert (entropies[1:] - entropies[:-1] >= mv.scalar(-1e-6, unit=core.entropy_dim)).all()
    energy_flow = core.mobility(initial_state, capacity_a, capacity_b, conductance)(core.energy_potential)
    flow_tol = mv.scalar(1e-6, unit=dim.energy * dim.temperature / dim.time)
    assert ((mv.a & energy_flow).abs() < flow_tol).all() and ((mv.b & energy_flow).abs() < flow_tol).all()
    equilibrium = (capacity_a * initial_temperature_a + capacity_b * initial_temperature_b) / (capacity_a + capacity_b)
    assert ((temperatures_of(states[-1]) - equilibrium).abs() < mv.scalar(1e-2, unit=dim.temperature)).all()


if __name__ == "__main__":
    main()
