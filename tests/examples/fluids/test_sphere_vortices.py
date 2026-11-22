"""Vortices on the sphere: a vortex's flow is irrotational away from its two points; two vortices alone turn rigidly by their pair's rotor; the two time steps keep the impulse; and the travelling pairs step once, their first frame drawn."""

from __future__ import annotations

import numpy as np

from examples.fluids.sphere_vortices import core, render, scenarios
from numga import dim

circulation_unit = scenarios.circulation_unit
sphere_radius = core.sphere_radius
time_unit = core.mv.scalar(1.0, unit=dim.time)


def test_a_vortex_flow_is_irrotational_away_from_its_two_points():
    """The circulation around every circle about the vortex is the vortex's own."""
    angles = np.array([0.2, 1.0, np.pi / 2, 2.6])
    places = scenarios.sphere_points(angles, np.zeros(len(angles)))                  # [places] Pivot+
    vortex = core.mv.xy * circulation_unit                                           # [] Pivot+
    angular_flow = vortex / (2 * np.pi * sphere_radius.squared() * (places & core.mv.xy).norm_squared())
    speeds = sphere_radius * places.commutator(angular_flow).norm()                  # [places] Scalar+
    assert ((speeds * (2 * np.pi * sphere_radius * np.sin(angles)) - circulation_unit).abs() < 1e-12 * circulation_unit).all()


def test_two_vortices_alone_turn_rigidly():
    """The pair's rotor keeps the angle between two vortices and their impulse, over a long step."""
    pair = core.mv.bivector([[1, 0, 0.3], [1, 0.4, -0.2]]).normalized() * (circulation_unit * np.array([1.0, 0.6]))
    successors = core.pair_step(pair, scenarios.schedule(2), 0.05 * sphere_radius, 3.0 * time_unit)
    squared_sines = (successors[0].normalized() & successors[1].normalized()).norm_squared()
    assert (squared_sines - (pair[0].normalized() & pair[1].normalized()).norm_squared()).abs() < 1e-12
    assert (successors.sum(axis=-1) - pair.sum(axis=-1)).norm() < 1e-12 * circulation_unit


def test_the_steps_keep_the_impulse():
    """One step of five vortices by the pairs' rotors keeps their impulse to round-off, the midpoint turns closely."""
    rng = np.random.default_rng(1)
    vortices = core.mv.bivector(rng.normal(size=(5, 3))).normalized() * (circulation_unit * np.array([1.0, -0.7, 0.5, 1.2, -1.0]))
    impulse = vortices.sum(axis=-1)                                                  # [] Pivot+
    assert (core.pair_step(vortices, scenarios.schedule(5), 0.05 * sphere_radius, 0.1 * time_unit).sum(axis=-1) - impulse).norm() < 1e-12 * circulation_unit
    assert (core.midpoint_step(vortices, 0.05 * sphere_radius, 0.1 * time_unit, 4).sum(axis=-1) - impulse).norm() < 1e-3 * circulation_unit


def test_the_travelling_pairs_step_once_and_draw():
    next(render.animate(scenarios.travelling_pairs(1), scenarios.travel_view, 1))
