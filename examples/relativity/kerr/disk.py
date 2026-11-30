"""Relativistic thin accretion disk kinematics, temperature, optical depth, polarization, and orbital clump flow in Kerr spacetime.

Equatorial gas orbits a rotating black hole at Keplerian coordinate angular speed down to the innermost stable circular orbit of Bardeen, Press and Teukolsky (1972) and radiates with the Page and Thorne (1974) thin-disk temperature profile. Pairing a ray's conserved covector momentum with the static camera's four-velocity and with the orbiting gas determines both the observed-to-emitted frequency shift and the slant optical depth in the gas rest frame, while Gelles et al. (2021)'s toroidal magnetic field pattern defines the unit-intensity polarization covariance across each transported orthonormal camera screen.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from numga import where
from examples.relativity.kerr.core import (
    Antivector,
    Bivector,
    Scalar,
    Screen,
    ScreenFrame,
    ScreenSlice,
    Spin,
    Vector,
    field_components,
    ga,
    mv,
    space,
    time,
)

# The light's polarization covariance, from the slices that read the screen to screen directions.
Coherency = ga.gatype((Screen, ScreenSlice))                                                # Screen- <- ScreenSlice+


# --- math -----------------------------------------------------------------------------
def innermost_stable_orbit(orbit: Bivector, spin: Spin, mass: float) -> Scalar:
    """The innermost stable circular equatorial orbit radius (`[] Scalar+`) of Bardeen, Press and Teukolsky (1972)."""
    ratio = (orbit & spin) / mass                                                           # [] Scalar+
    plus = ((1 + ratio).log() / 3).exp()                                                    # [] Scalar+
    minus = ((1 - ratio).log() / 3).exp()                                                   # [] Scalar+
    first = 1 + plus * minus * (plus + minus)                                               # [] Scalar+
    second = (3 * ratio**2 + first**2).square_root()                                        # [] Scalar+
    # Gas orbiting with the hole reaches inward of the radius without spin; gas orbiting against it stays further out.
    reach = ((3 - first) * (3 + first + 2 * second)).square_root()                          # [] Scalar+
    return mass * (3 + second - where(ratio < 0, -reach, reach))                            # [] Scalar+


def orbital_speed(radius: Scalar, orbit: Bivector, spin: Spin, mass: float) -> Scalar:
    """Keplerian coordinate angular speed (`[...] Scalar+`) of equatorial gas orbiting in `orbit`."""
    alignment = orbit & spin                                                                # [] Scalar+
    return np.sqrt(mass) / (radius * radius.square_root() + alignment * np.sqrt(mass))      # [...] Scalar+


def orbiting_gas(position: Antivector, orbit: Bivector, spin: Spin, mass: float) -> Antivector:
    """Unit four-velocity (`[...] Antivector-`) of equatorial gas on a circular orbit in `orbit`."""
    radius, profile, null, _, _, _ = field_components(position, spin, mass)
    angular_speed = orbital_speed(radius, orbit, spin, mass)                                # [...] Scalar+
    # A point turned by `(orbit * (-angle / 2)).exp()` moves by its commutator with the orbit's plane.
    orbital_flow = time + angular_speed * space(position).commutator(orbit)                 # [...] Antivector-
    local_flow = orbital_flow - profile * null * (-null.dual() & orbital_flow)              # [...] Antivector-
    return orbital_flow / (-local_flow.squared()).square_root()                             # [...] Antivector-


def frequency_ratio(position: Antivector, momentum: Vector, camera: Antivector, orbit: Bivector,
                    spin: Spin, mass: float) -> Scalar:
    """Observed-to-emitted frequency ratio (`[...] Scalar+`) between a static camera at `camera` and orbiting gas."""
    gas = orbiting_gas(position, orbit, spin, mass)                                         # [...] Antivector-
    _, camera_profile, camera_null, _, _, _ = field_components(camera, spin, mass)
    camera_time = time - camera_profile * camera_null * (-camera_null.dual() & time)        # [] Antivector-
    at_rest = time / (-camera_time.squared()).square_root()                                 # [] Antivector-
    # The momentum paired with `time` is conserved along the ray, so the camera's frequency reads at the disk.
    return (momentum & at_rest) / (momentum & gas)                                          # [...] Scalar+


def temperature(radius: Scalar, orbit: Bivector, spin: Spin, mass: float, scale: float) -> Scalar:
    """The Page and Thorne (1974) thin-disk rest-frame temperature (`[...] Scalar+`) at each oblate `radius`."""
    ratio = (orbit & spin) / mass                                                           # [] Scalar+
    root_radius = (radius / mass).square_root()                                             # [...] Scalar+
    edge = (innermost_stable_orbit(orbit, spin, mass) / mass).square_root()                 # [] Scalar+
    # Roots of `root_radius**3 - 3 * root_radius + 2 * ratio` and their weights in the relativistic torque.
    roots = 2 * ((ratio.arccos() + np.array([-np.pi, np.pi, 3 * np.pi])) / 3).cos()         # [3] Scalar+
    weights = (roots - ratio) ** 2 / (roots * (roots ** 2 - 1))                             # [3] Scalar+
    # Torque vanishes at the innermost stable orbit; round-off is clipped to stay non-negative.
    torque = (root_radius - edge - 1.5 * ratio * (root_radius / edge).log()
              - (weights * ((root_radius[..., None] - roots) / (edge - roots)).log()).sum(axis=-1)).clip(0, np.inf)  # [...] Scalar+
    flux = 3 / (8 * np.pi) * torque / (root_radius ** 4 * (root_radius ** 3 - 3 * root_radius + 2 * ratio))  # [...] Scalar+
    return scale * flux.square_root().square_root()                                         # [...] Scalar+


def emission_temperature(position: Antivector, radius: Scalar, momentum: Vector, camera: Antivector,
                         orbit: Bivector, spin: Spin, mass: float, scale: float) -> Scalar:
    """Observed blackbody temperature (`[...] Scalar+`) shifted by gravitational and Doppler redshift from `position` to `camera`."""
    shift = frequency_ratio(position, momentum, camera, orbit, spin, mass)                  # [...] Scalar+
    return shift * temperature(radius, orbit, spin, mass, scale)                            # [...] Scalar+


def depth(radius: Scalar, inner_radius: Scalar, outer_radius: float, inner_depth: float) -> Scalar:
    """Perpendicular optical depth (`[...] Scalar+`) tapering quadratically from `inner_depth` at `inner_radius` to zero at `outer_radius`."""
    fraction = (radius - inner_radius) / (outer_radius - inner_radius)                      # [...] Scalar+
    return inner_depth * (1 - fraction) * (1 - fraction)                                    # [...] Scalar+


def opacity(position: Antivector, momentum: Vector, optical_depth: Scalar, normal: Vector,
            orbit: Bivector, spin: Spin, mass: float) -> Scalar:
    """Absorbed fraction (`[...] Scalar+`) of a ray crossing the disk at slant optical depth in the gas rest frame."""
    gas = orbiting_gas(position, orbit, spin, mass)                                         # [...] Antivector-
    slant = ((momentum & gas) / (momentum & normal.dual())).abs()                           # [...] Scalar+
    return 1 - (-optical_depth * slant).exp()                                               # [...] Scalar+


def slant_opacity(position: Antivector, momentum: Vector, radius: Scalar, inner_radius: Scalar,
                  outer_radius: float, inner_depth: float, normal: Vector,
                  orbit: Bivector, spin: Spin, mass: float) -> Scalar:
    """Absorbed fraction (`[...] Scalar+`) combining the quadratic radial depth profile with slant path length in the gas frame."""
    optical_depth = depth(radius, inner_radius, outer_radius, inner_depth)                  # [...] Scalar+
    return opacity(position, momentum, optical_depth, normal, orbit, spin, mass)            # [...] Scalar+


def coherency(position: Antivector, local_heading: Antivector, local_screen: ScreenFrame,
              normal: Vector, polarization_degree: float) -> Coherency:
    """Unit-intensity polarization covariance (`[...] Screen- <- ScreenSlice+`) on the transported local orthonormal screen."""
    direction = space(local_heading) / (mv.t & local_heading)                               # [...] Antivector-
    # The magnetic direction circles `normal`; emission is polarized perpendicular to it across the ray.
    meridian = space(position).dual() ^ normal                                              # [...] Bivector+
    polarization_axis = meridian.commutator(direction) / meridian.norm()                    # [...] Antivector-
    polarization = local_screen.adjoint()(polarization_axis)                                # [...] Screen-
    # Polarization vanishes smoothly when looking along the magnetic direction.
    polarized_fraction = polarization_degree * polarization.squared()                       # [...] Scalar+
    # Unpolarized light is isotropic through `ScreenSlice.dual()`, while the polarized part projects onto `polarization`.
    return ((1 - polarized_fraction) / 2 * ScreenSlice.dual()
            + polarization_degree * polarization * (ScreenSlice & polarization))            # [...] Screen- <- ScreenSlice+


def orbital_origins(position: Antivector, radius: Scalar, orbit: Bivector, spin: Spin, mass: float,
                    distance: float, elapsed: np.ndarray) -> Antivector:
    """Disk crossing events (`[...] Antivector-`) turned backward along their Keplerian orbits through `elapsed` plus light-travel delay."""
    emitted = elapsed[..., None] + (mv.t & position) + distance                             # [...] Scalar+
    angle = orbital_speed(radius, orbit, spin, mass) * emitted                              # [...] Scalar+
    rotors = (orbit * (angle / 2)).exp()                                                    # [...] Rotor+
    return rotors >> position                                                               # [...] Antivector-


def flow_states(points: Antivector, radii: Scalar, orbit: Bivector, spin: Spin, mass: float,
                distance: float, flow_time: float, n_loop_frames: int) -> Iterator[Antivector]:
    """Yields retrodicted disk crossing positions (`[2, ...] Antivector-`) for the current and preceding orbital loops."""
    for elapsed in np.linspace(0, flow_time, n_loop_frames, endpoint=False):
        yield orbital_origins(points, radii, orbit, spin, mass, distance, np.array([elapsed, elapsed - flow_time]))
