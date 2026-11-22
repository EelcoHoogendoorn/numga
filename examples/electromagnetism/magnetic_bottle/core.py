"""Charged particles gyrate, bounce, or escape through the loss cone of a two-coil magnetic bottle in
spacetime geometric algebra.

Events, four-velocities, spatial separations, and steady wire current elements are modelled as intrinsic
antivectors, while the magnetic field is modelled as an extrinsic bivector built from the coil segments
by the Biot–Savart commutator `currents.commutator(separation)`. Pairing the field with the four-velocity
via `magnetic & velocity` yields the Lorentz four-force covector, whose spacetime dual
`velocity.commutator(magnetic)` gives the proper-time rate of turn integrated by a rotor step at exact
unit speed.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from numga import Algebra, NumpyContext, dim, stack

ga = Algebra("x+y+z+t-")
mv = NumpyContext(ga, units=True).multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Field = ga.gatype.bivector()                                                  # Bivector+
Antivector = ga.gatype.antivector()                                           # Antivector-
speed_dim = dim.length / dim.time
magnetic_dim = dim.mass / (dim.current * dim.time ** 2)
permeability_dim = dim.mass * dim.length / (dim.current ** 2 * dim.time ** 2)
charge_to_mass_dim = dim.current * dim.time / dim.mass
light_speed = mv.scalar(1.0, unit=speed_dim)                                  # [] Scalar+, length/time
permeability_factor = mv.scalar(1.0, unit=permeability_dim)                   # [] Scalar+, length*mass/(current^2*time^2)
charge_to_mass = mv.scalar(1.0, unit=charge_to_mass_dim)                      # [] Scalar+, current*time/mass
particle_mass = mv.scalar(1.0, unit=dim.mass)                                 # [] Scalar+, mass

# Dualizing the spacetime basis planes gives laboratory time and orthonormal spatial axes.
time = -mv.t.dual()                                                           # [] Antivector-
x_axis, y_axis, z_axis = stack([mv.x, mv.y, mv.z]).dual()                     # [] Antivector-, Antivector-, Antivector-


# --- math -----------------------------------------------------------------------------
def coils(radius: Scalar, heights: Scalar, current: Scalar, n_pieces: int) -> tuple[Antivector, Antivector]:
    """Circular coils of `radius` (`length`) and `current` (`current`) at `heights` (`[n_coils]`, `length`)
    discretize into straight current elements (`current*length`) and their midpoints (`length`)."""
    n_coils = len(heights)
    angles = np.linspace(0, 2 * np.pi, n_pieces + 1)
    turns = (mv.xy * (-angles / 2)).exp()                                     # [n_pieces + 1] Rotor+
    rim = turns >> (x_axis * radius)                                          # [n_pieces + 1] Antivector-, length
    wire = rim + z_axis * heights[:, None]                                    # [n_coils, n_pieces + 1] Antivector-, length
    currents = current * (wire[:, 1:] - wire[:, :-1]).reshape(n_coils * n_pieces)   # [n_coils * n_pieces] Antivector-, current*length
    midpoints = ((wire[:, 1:] + wire[:, :-1]) / 2).reshape(n_coils * n_pieces)      # [n_coils * n_pieces] Antivector-, length
    return currents, midpoints


def field(
    events: Antivector,
    currents: Antivector,
    midpoints: Antivector,
    permeability_factor: Scalar = permeability_factor,
) -> Field:
    """Steady wire `currents` (`current*length`) and `midpoints` (`length`) produce the Biot–Savart magnetic field
    (`[...] Field+, mass/(current*time^2)`) at `events` (`[...] Antivector-, length`)."""
    # Intersecting each event's laboratory worldline with the constant-time hyperplane reads its spatial position.
    position = mv.t ^ (events & time)                                         # [...] Antivector-, length
    separation = position[..., None] - midpoints                              # [...] Antivector-, length
    distance = separation.antinorm()                                          # [...] Scalar+, length
    # The commutator of two spatial antivectors spans their extrinsic magnetic plane.
    planes = currents.commutator(separation)                                  # [...] Field+, current*length^2
    return permeability_factor * (planes / (distance * distance.squared())).sum(axis=-1)   # [...] Field+, mass/(current*time^2)


def step(
    event: Antivector,
    velocity: Antivector,
    currents: Antivector,
    midpoints: Antivector,
    proper_step: Scalar,
    charge_to_mass: Scalar = charge_to_mass,
) -> tuple[Antivector, Antivector]:
    """Leapfrog proper-time integration advances `event` (`length`) and turns `velocity` (`length/time`) through
    `proper_step` (`time`) at `charge_to_mass` (`current*time/mass`)."""
    midpoint_event = event + velocity * (proper_step / 2)                     # [...] Antivector-, length
    magnetic = field(midpoint_event, currents, midpoints)                     # [...] Field+, mass/(current*time^2)
    # Exponentiating half the gyro-angle step integrates velocity.commutator(charge_to_mass * magnetic) at exact speed.
    turn = (charge_to_mass * magnetic * (proper_step / 2)).exp()              # [...] Rotor+
    velocity = turn >> velocity                                               # [...] Antivector-, length/time
    return midpoint_event + velocity * (proper_step / 2), velocity


def evolve(
    event: Antivector,
    velocity: Antivector,
    currents: Antivector,
    midpoints: Antivector,
    proper_step: Scalar,
    n_steps: int,
    charge_to_mass: Scalar = charge_to_mass,
) -> Iterator[tuple[Antivector, Antivector]]:
    """Yields the particle events (`length`) and four-velocities (`length/time`) across `n_steps`
    proper-time steps."""
    for _ in range(n_steps):
        yield event, velocity
        event, velocity = step(event, velocity, currents, midpoints, proper_step, charge_to_mass)


def moment(velocity: Antivector, magnetic: Field, mass: Scalar = particle_mass) -> Scalar:
    """The Lorentz four-force covector `magnetic & velocity` determines the orbital magnetic moment
    (`[...] Scalar+, current*length^2`) for a particle of `mass`."""
    force = magnetic & velocity                                               # [...] Vector+, length*mass/(current*time^3)
    strength = magnetic.scalar_norm_squared().square_root()                   # [...] Scalar+, mass/(current*time^2)
    # For a purely magnetic field, the spatial force covector squares to perpendicular four-velocity squared times field squared.
    return mass * force.squared() / (2 * strength * strength.squared())       # [...] Scalar+, current*length^2
