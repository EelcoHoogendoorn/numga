"""Radial profiles of a gravitational wave with one wavelength around a compact circle.

The wave oscillates between two transverse shears with a common radial envelope. In this
reduced model the envelope, spatial scale, circumference and clock rate depend on radius
alone. A regular centre fixes their first derivatives. The frequency is chosen so that the
envelope decays without a change of sign. Stability in the full equations is a separate question.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.integrate import solve_ivp


class Profile(NamedTuple):
    """The shear envelope and local rulers and clocks, normalized at large radius."""

    radius: np.ndarray
    shear: np.ndarray
    stretch: np.ndarray
    clock: np.ndarray
    frequency: float
    spatial_mass: float
    clock_mass: float


def _trial(central_shear: float, frequency: float, outer_radius: float):
    """The inverse compact wave number at the centre sets the radial unit."""
    def radial_rates(radius, fields):
        shear, slope, scale, expansion, circle, dilation, clock, redshift = fields
        # The three geometric fields are logarithms. A slower clock raises the local
        # frequency, while a longer circumference reduces the compact wave number.
        motion = frequency ** 2 * np.exp(2 * (scale - clock))
        compact = np.exp(2 * (scale - circle))
        potential = compact - motion
        curvature = expansion ** 2 + 2 * expansion * (dilation + redshift) + dilation * redshift
        sources = np.array([
            potential * shear,
            curvature / 2 + (potential * shear ** 2 - slope ** 2) / 4,
            -compact * shear ** 2,
            motion * shear ** 2,
        ])
        slopes = fields[1::2]
        # At a regular centre the radial Laplacian is three times the second derivative.
        if radius == 0:
            second = sources / 3
        else:
            second = sources - (2 / radius + expansion + dilation + redshift) * slopes
        return np.stack((slopes, second), axis=-1).ravel()

    def node(radius, fields):
        return fields[0]

    def divergent(radius, fields):
        return 5 * central_shear - fields[0]

    node.terminal = divergent.terminal = True
    initial = np.zeros(8)
    initial[0] = central_shear
    return solve_ivp(radial_rates, (0, outer_radius), initial, events=(node, divergent),
                     rtol=1e-9, atol=1e-11, max_step=0.1)


def radial_profile(central_shear: float, circumference: float, outer_radius: float) -> Profile:
    """The nodeless mode matches the far geometry through its inverse-radius tails."""
    if central_shear <= 0 or circumference <= 0 or outer_radius <= 0:
        raise ValueError("Central shear, circumference and outer radius must be positive")
    lower, upper = 1.0, 4.0
    while not _trial(central_shear, upper, outer_radius).t_events[0].size:
        upper *= 1.5
        if upper > 100:
            raise RuntimeError("The frequency interval does not bracket the first node")
    for _ in range(46):
        frequency = (lower + upper) / 2
        trial = _trial(central_shear, frequency, outer_radius)
        if trial.t_events[0].size:
            upper = frequency
        else:
            lower = frequency

    # A finite shooting error eventually excites the growing solution. Read the
    # geometry on the decaying side, before the envelope turns back up.
    solution = _trial(central_shear, lower, outer_radius)
    if not solution.success:
        raise RuntimeError(solution.message)
    end = int(np.argmin(solution.y[0]))
    radius = solution.t[end]
    shear, scale, circle, clock = solution.y[::2, :end + 1]
    slopes = solution.y[3::2, end]
    scale_far, circle_far, clock_far = solution.y[2::2, end] + radius * slopes
    unit = circumference * np.exp(scale_far - circle_far) / (2 * np.pi)
    frequency = lower * np.exp(circle_far - clock_far) * (2 * np.pi / circumference)

    # At infinity each logarithm has a constant part and a coefficient of 1/r.
    # Reduction along the circle multiplies the four-dimensional metric by its
    # relative circumference. In units G4 = 1 this adds half the circle coefficient
    # to the spatial mass and subtracts it from the mass inferred from the lapse.
    spatial_tail, circle_tail, clock_tail = -radius ** 2 * unit * slopes
    return Profile(
        solution.t[:end + 1] * unit, shear, np.exp(circle - circle_far), np.exp(clock - clock_far),
        frequency, spatial_tail + circle_tail / 2, -clock_tail - circle_tail / 2,
    )
