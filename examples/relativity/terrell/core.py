"""Spacetime light-cone geometry models Terrell rotation of relativistic passing bodies.

Light reaching a camera at one instant leaves farther parts of a moving body earlier than nearer parts. Transforming the camera's past light cone into the body's rest frame reduces each relativistic photograph to a stationary perspective view rotated backward by aberration while preserving circular sphere outlines on the sky.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from numga import NumpyContext, dim, stack
from numga.algebras import STA as ga

mv = NumpyContext(ga, units=True).multivector
Scalar = ga.gatype.scalar()                         # Scalar+
Antivector = ga.gatype.antivector()                 # Antivector-
Plane = ga.gatype.vector()                          # Vector+
Rotor = ga.gatype.rotor()                           # Rotor+
Event = Antivector.derive.unit(dim.length)          # Antivector-, length
Direction = Antivector.derive.unit(dim.none)        # Antivector-, 1
Length = Scalar.derive.unit(dim.length)             # Scalar+, length
speed_dim = dim.length / dim.time

time = -mv.t.dual()                                 # [] Direction-
space = stack([mv.x, mv.y, mv.z]).dual()            # [3] Direction-
travel, line_of_sight, up = space


def boost_rotors(speeds: Scalar, light_speed: Scalar) -> Rotor:
    """Hyperbolic turns in the travel-time plane map the body's rest frame to moving frames (`[...] Rotor+`)."""
    beta = speeds / light_speed                                                 # [...] Scalar+
    rapidity = ((1 + beta) / (1 - beta)).log() / 2                              # [...] Scalar+
    return ((travel & time).dual() * (rapidity / 2)).exp()                      # [...] Rotor+


def sighting_events(distance: Scalar, angles: np.ndarray) -> Antivector:
    """Past-light-cone rays back from the camera reach the track at `distance` along each sighting angle (`[...] Event-`)."""
    turn = (mv.xy * (-angles / 2)).exp()                                        # [...] Rotor+
    sight = turn >> travel                                                      # [...] Direction-
    return (sight - time) * (distance / (mv.y & sight))                         # [...] Event-


def rest_camera(frame: Rotor, centre: Antivector) -> Antivector:
    """Boosting the emission event `centre` into the body's frame gives the camera's spatial offset (`[...] Event-`)."""
    camera = -(frame << centre)                                                 # [...] Event-
    return camera - (mv.t & camera) * time                                      # [...] Event-


def camera_positions(frame: Rotor, distance: Scalar, angles: np.ndarray) -> Iterator[Antivector]:
    """Yields the camera's spatial position in each body frame (`[...] Event-`) across the sequence of sighting `angles`."""
    for angle in angles:
        yield rest_camera(frame, sighting_events(distance, angle))


def rest_rays(camera: Antivector, points: Antivector) -> Antivector:
    """Null rays in the body's rest frame run straight from `points` to `camera` (`[...] Event-`)."""
    offsets = camera - points                                                   # [...] Event-
    return offsets + time * offsets.antinorm()                                  # [...] Event-


def grazing_outline(camera: Antivector, centre: Antivector, radius: Scalar, angles: np.ndarray) -> Antivector:
    """Rays from `camera` graze a sphere around `centre` along a spatial circle (`[...] Event-`)."""
    offset = camera - centre                                                    # [...] Event-
    distance = offset.antinorm()                                                # [...] Scalar+
    # Build the grazing ring around `-line_of_sight` and rotate it onto the direction from the sphere to the camera.
    alignment = ((offset / distance) * (-line_of_sight).inverse()).square_root()  # [...] Rotor+
    nearest = (radius / distance) * -line_of_sight + (1 - (radius / distance).squared()).square_root() * up
    ring_rotors = (mv.zx * (angles / 2)).exp()                                  # [...] Rotor+
    ring = ring_rotors >> nearest[..., None]                                    # [...] Direction-
    return centre + radius * (alignment[..., None] >> ring)                     # [...] Event-
