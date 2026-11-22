"""A Carnot engine: an ideal gas taken around a closed cycle between a hot and a cold reservoir converts part of the
heat absorbed from the hot reservoir into mechanical work.

A gas state is modelled as an antivector in the exterior algebra `s0 v0` of entropy and volume, `entropies * entropy +
volumes * volume`, and the gas's internal energy is a scalar function of its state. At each state, temperature and
pressure are extrinsic potentials along `s` and `v`, so the heat absorbed along a state tangent is `(temperature * s) &
tangent` and the work done is `(pressure * v) & tangent`. Their difference equals the differential of the internal
energy, whereas neither one-form alone is the gradient of a state function, so heat and work depend on the path while
their difference depends only on the endpoints. Wedging each potential's state gradient with its direction gives the two
cycle-area two-forms, `temperature_slope ^ s` and `pressure_slope ^ v`. Because both potentials come from one internal
energy, their mixed slopes cancel and the two area forms are identical, so around any closed cycle the area enclosed on
the temperature-entropy chart equals the area enclosed on the pressure-volume chart.

Entropy is measured in units of nR, volume and temperature in reference values, and energy in units of nRT_0; work is
positive when the gas expands.
"""
from __future__ import annotations

import numpy as np

from numga import Algebra, NumpyContext, dim
from numga.topology import Topology

ga = Algebra("s0v0")
mv = NumpyContext(ga, units=True).multivector
Scalar = ga.gatype.scalar()                                 # Scalar+
State = ga.gatype.antivector()                              # Antivector-
Potential = ga.gatype.vector()                              # Vector+
AreaForm = ga.gatype.bivector()                             # Bivector+

entropy_dim = dim.energy / dim.temperature
pressure_dim = dim.energy / dim.volume
gas_constant = mv.scalar(1.0, unit=entropy_dim)             # [] Scalar+, energy/temperature
reference_temperature = mv.scalar(1.0, unit=dim.temperature)   # [] Scalar+, temperature
reference_volume = mv.scalar(1.0, unit=dim.volume)          # [] Scalar+, volume

entropy = mv.s.dual()                                       # [] State-
volume = mv.v.dual()                                        # [] State-
unit_patch = entropy & volume                               # [] Antibivector-


# --- math -----------------------------------------------------------------------------
def energy(
    state: State,
    capacity: Scalar,
    gas_constant: Scalar = gas_constant,
    reference_temperature: Scalar = reference_temperature,
    reference_volume: Scalar = reference_volume,
) -> Scalar:
    """Internal energy of an ideal gas with constant heat capacity at fixed volume."""
    return capacity * reference_temperature * (
        ((mv.s & state) - gas_constant * ((mv.v & state) / reference_volume).log()) / capacity
    ).exp()


def temperature_of(
    state: State,
    capacity: Scalar,
    gas_constant: Scalar = gas_constant,
    reference_temperature: Scalar = reference_temperature,
    reference_volume: Scalar = reference_volume,
) -> Scalar:
    """Absolute temperature of the ideal gas at each state."""
    return energy(state, capacity, gas_constant, reference_temperature, reference_volume) / capacity


def pressure_of(
    state: State,
    capacity: Scalar,
    gas_constant: Scalar = gas_constant,
    reference_temperature: Scalar = reference_temperature,
    reference_volume: Scalar = reference_volume,
) -> Scalar:
    """Pressure of the ideal gas at each state."""
    return gas_constant * temperature_of(
        state, capacity, gas_constant, reference_temperature, reference_volume
    ) / (mv.v & state)


def equilibrium_states(
    entropies: Scalar,
    temperatures: Scalar,
    capacity: Scalar,
    gas_constant: Scalar = gas_constant,
    reference_temperature: Scalar = reference_temperature,
    reference_volume: Scalar = reference_volume,
) -> State:
    """Equilibrium states of the ideal gas at the given entropies and temperatures."""
    volumes = reference_volume * (
        (entropies - capacity * (temperatures / reference_temperature).log()) / gas_constant
    ).exp()                                                                               # [...] Scalar+, volume
    return entropy * entropies + volume * volumes


def stroke_samples(
    fractions: Scalar,
    around: Topology,
    corner_entropy: Scalar,
    corner_temperature: Scalar,
    capacity: Scalar,
    n_steps: int,
    gas_constant: Scalar = gas_constant,
    reference_temperature: Scalar = reference_temperature,
    reference_volume: Scalar = reference_volume,
) -> tuple[State, State]:
    """States and stroke tangents at the given step fractions around the closed loop of corners."""
    V, E = around.n_elements
    by_stroke = around.reading(np.repeat(np.arange(E), n_steps), 1)                       # Scalar+[E * n_steps <- E]
    entropy_starts = by_stroke * (around.incidence[1, 0][0] * corner_entropy)             # Scalar+[E * n_steps], energy/temperature
    entropy_steps = by_stroke * (around.d[0] * corner_entropy)                            # Scalar+[E * n_steps], energy/temperature
    temperature_starts = by_stroke * (around.incidence[1, 0][0] * corner_temperature)     # Scalar+[E * n_steps], temperature
    temperature_steps = by_stroke * (around.d[0] * corner_temperature)                    # Scalar+[E * n_steps], temperature
    entropies = entropy_starts + entropy_steps * fractions                                # Scalar+[E * n_steps], energy/temperature
    temperatures = temperature_starts + temperature_steps * fractions                     # Scalar+[E * n_steps], temperature
    states = equilibrium_states(
        entropies, temperatures, capacity, gas_constant, reference_temperature, reference_volume
    )                                                                                     # State-[E * n_steps]
    # Differentiating V = V_0 exp((S - C_V ln(T / T_0)) / nR) along a linear (S, T) stroke gives dV = V (dS - C_V dT / T) / nR.
    volumes = mv.v & states                                                               # Scalar+[E * n_steps], volume
    volume_steps = volumes * ((entropy_steps - capacity * temperature_steps / temperatures) / gas_constant)
    tangents = entropy * entropy_steps + volume * volume_steps
    return states, tangents


def exchanges(
    states: State,
    tangents: State,
    capacity: Scalar,
    gas_constant: Scalar = gas_constant,
    reference_temperature: Scalar = reference_temperature,
    reference_volume: Scalar = reference_volume,
) -> tuple[Scalar, Scalar]:
    """Heat absorbed and work done along each state tangent."""
    heat_form = temperature_of(
        states, capacity, gas_constant, reference_temperature, reference_volume
    ) * mv.s                                                                              # [...] Potential+
    work_form = pressure_of(
        states, capacity, gas_constant, reference_temperature, reference_volume
    ) * mv.v                                                                              # [...] Potential+
    return heat_form & tangents, work_form & tangents


def potential_slopes(
    state: State,
    capacity: Scalar,
    gas_constant: Scalar = gas_constant,
    reference_temperature: Scalar = reference_temperature,
    reference_volume: Scalar = reference_volume,
) -> tuple[Potential, Potential]:
    """State gradients of temperature and pressure across entropy and volume."""
    temperatures = temperature_of(state, capacity, gas_constant, reference_temperature, reference_volume)
    volumes = mv.v & state                                                                # [...] Scalar+, volume
    pressures = gas_constant * temperatures / volumes                                     # [...] Scalar+, energy/volume
    temperature_slope = (temperatures / capacity) * (mv.s - (gas_constant / volumes) * mv.v)
    pressure_slope = (pressures / capacity) * mv.s - (pressures * (1 + gas_constant / capacity) / volumes) * mv.v
    return temperature_slope, pressure_slope


def circulations(
    state: State,
    capacity: Scalar,
    gas_constant: Scalar = gas_constant,
    reference_temperature: Scalar = reference_temperature,
    reference_volume: Scalar = reference_volume,
) -> tuple[AreaForm, AreaForm]:
    """Heat and work two-forms circulated per oriented patch of state space."""
    temperature_slope, pressure_slope = potential_slopes(
        state, capacity, gas_constant, reference_temperature, reference_volume
    )                                                                                     # [...] Potential+, Potential+
    return temperature_slope ^ mv.s, pressure_slope ^ mv.v
