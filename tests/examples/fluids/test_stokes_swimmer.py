"""Low-Reynolds-number swimming and Stokeslets in PGA2D: every step is free of force and torque, the
reciprocal stroke comes back to where it started while Purcell's advances, and the first frame of the flow draws."""

from __future__ import annotations

import numpy as np

from numga import dim, stack
from examples.fluids.stokes_swimmer import core, render, scenarios


def test_strokes_are_force_free_and_only_the_loop_advances():
    _, sites, forces, motors, positions, _, _ = scenarios.strokes()
    assert forces.unit == dim.force
    rigid_velocities = sites.commutator(core.Twist)
    net_forques = rigid_velocities.adjugate()(forces)
    probe_twists = stack((core.mv.xw * dim.length, core.mv.yw * dim.length, core.mv.xy))
    assert ((probe_twists & net_forques[..., None]).abs() < core.mv.scalar(1e-9, unit=dim.force * dim.length)).all()
    every_cycle = slice(None, None, scenarios.n_steps_per_cycle)
    # The tolerance tests the steps per cycle.
    cycle_motors = motors[every_cycle, 1]
    flapper_start = sites[0, 1].batch()
    flapper_returns = (cycle_motors[1:, None] >> flapper_start) - flapper_start
    assert (flapper_returns.antinorm() < core.mv.scalar(1e-4, unit=dim.length)).all()
    cycle_centres = positions[every_cycle, 0]
    cycle_advances = core.mv.x & (cycle_centres[1:] - cycle_centres[:-1])
    assert cycle_advances.unit == dim.length
    assert (cycle_advances.abs() > core.mv.scalar(0.04, unit=dim.length)).all()


def test_the_first_frame_of_the_flow_draws():
    _, _, _, _, positions, world_sites, world_forces = scenarios.strokes()
    grid = scenarios.sample_grid()
    flow = next(scenarios.flows(world_sites, world_forces, grid))
    assert flow.unit == dim.length / dim.time
    next(render.animate_swimmers(positions[:2], world_sites[:1], grid, [flow], 1))
