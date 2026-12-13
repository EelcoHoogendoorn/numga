"""Compact gravitational waves on a small torus and a single radial profile."""

import numpy as np
import pytest

from examples.relativity.dynamical_gravity import compact, compact_collision, geon
from numga import stack

pytestmark = pytest.mark.memory(gb=2)


def test_compact_packet():
    core, mv = compact.core, compact.mv
    lengths = (4, 4)
    lattice = core.torus_lattice((4, 4), lengths, stack((mv.x, mv.w)))
    x = (mv.x & lattice.positions).batch()                                      # [V] Scalar+
    w = (mv.w & lattice.positions).batch()                                      # [V] Scalar+
    envelope = (-x.squared()).exp()                                             # [V] Scalar+
    impulse = 0.04 * envelope * (w * (np.pi / 2)).cos()
    state = compact.initial_slice(lattice, lengths, impulse, 1)
    density, width, lapse, circumference = compact.shear_profile(lattice, state, lengths)
    assert density[2] > density[0]
    assert width > 0 and lapse.min() > 0 and circumference.min() > 0

    # Both harmonics start with the same transverse profile.
    predicted = compact.linear_width(lattice, lengths, envelope, np.array([0], dtype=np.float64))
    assert (predicted[0, 0] - predicted[0, 1]).abs() < 0.01


def test_compact_collision():
    from examples.relativity.dynamical_gravity import compact_render

    core, mv = compact_collision.core, compact_collision.mv
    shape, lengths = (4, 4, 4), (8, 8, 4)
    lattice = core.torus_lattice(shape, lengths, stack((mv.x, mv.y, mv.w)))
    state = compact_collision.collision_slice(lattice, lengths, 4, 1, 1, 0.08, 0.2)
    fields = compact_collision.collision_fields(state, shape)
    variance, lapse, stretch, mean = fields
    assert variance.max() > 0
    assert lapse.min() < 1 and stretch.max() > 1
    assert mean.abs().max() < 1e-5

    # The left packet travels to the right. Its positive current gives a negative
    # initial shift there and the opposite shift at the other packet.
    shift = (mv.x & state.shift).batch().reshape(*shape)
    assert shift[1, 2, 0] < 0 < shift[3, 2, 0]
    frame, = compact_render.collision_frames([fields], lengths[:2])
    assert frame.size > 0


def test_radial_wave():
    circumference = 5
    profile = geon.radial_profile(0.5, circumference, 8)
    assert profile.shear[0] > profile.shear[-1]
    assert profile.clock[0] < 1 < profile.stretch[0]
    assert 0 < profile.frequency < 2 * np.pi / circumference
    assert 0 < profile.spatial_mass and 0 < profile.clock_mass
    assert abs(profile.spatial_mass - profile.clock_mass) < 0.1 * profile.spatial_mass
