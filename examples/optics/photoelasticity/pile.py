"""A box of rubbery, transparent beads pressed by a lid, moved by the discrete element method in the plate's algebra.

The beads are discs poured into a box under gravity and pressed by a lid, whose guide damps its motion as a press's
does. Two beads that overlap push apart along the
line between their centres, with a force proportional to their overlap and a damping that resists their approach; the
floor, the two walls and the lid push on the beads the same way. Each contact also holds by static friction: a spring
across the contact stretches as long as the two surfaces slip against each other, and pulls them back, until its pull
reaches the friction coefficient times the push and the surfaces slide. The friction turns the beads, which spin in
the plate's plane.

A position is an intrinsic antivector and a force an extrinsic form: the push along a line of centres is the unit
direction between them read through the metric, `directions.dual_inverse()`, it does the work `push & displacement`,
and it accelerates a bead through the metric back, `forces.dual() / masses`. A bead at rest has its contact forces in
balance up to its weight, so the stress inside it follows from them alone.

Lengths are in mm, masses in g and times in ms, so that forces are in N.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from numga import concatenate, stack, where
from numga.backend.jax import JaxContext
from examples.optics.photoelasticity.core import Cut, Planar, Scalar, ga

jax.config.update("jax_enable_x64", True)
mv = JaxContext(ga, dtype=np.float64).multivector
# The floor, the left and right walls and the lid, each as the form reading how far a place lies inside it.
walls = stack((mv.y, mv.x, -mv.x, -mv.y))                                      # [4] Cut+
# Only the lid moves, along y.
moving_wall = np.array([0, 0, 0, 1])
# A quarter turn takes the push across a contact to the direction along it.
quarter_turn = (mv.xy * (-np.pi / 4)).exp()                                     # [] Rotor+


class Pile(NamedTuple):
    """The beads' centres and their rates (`[n_beads] Planar-` each), their rates of turning in the plate's plane
    (`[n_beads] Scalar+`), the stretch of the friction spring across each contact (`[n_beads, n_beads + 4] Scalar+`),
    and the lid's height and its rate (`[] Scalar+` each)."""
    positions: Planar
    velocities: Planar
    spins: Scalar
    stretches: Scalar
    lid: Scalar
    lid_rate: Scalar


class Beads(NamedTuple):
    """The beads' radii, masses and moments of inertia (`[n_beads]` each), the box's half-width, the contacts' stiffness
    and damping across and along them, the friction coefficient, and the lid's mass and the damping of its guide."""
    radii: jnp.ndarray
    masses: jnp.ndarray
    inertias: jnp.ndarray
    half_width: float
    stiffness: float
    damping: float
    shear_stiffness: float
    shear_damping: float
    friction: float
    lid_mass: float
    lid_damping: float


# --- math -----------------------------------------------------------------------------
def contacts(pile: Pile, beads: Beads, dt: float) -> tuple[Cut, Scalar, Scalar, Scalar]:
    """Each bead's contacts with every other bead and with the floor, the walls and the lid, over a step of `dt`: the
    unit form of the push across each (`[n_beads, n_beads + 4] Cut+`), the push, the friction along it, and the
    friction spring's stretch after the step (`[n_beads, n_beads + 4] Scalar+` each), nothing where nothing
    touches."""
    n_beads = beads.radii.shape[0]
    offsets = pile.positions[:, None] - pile.positions[None, :]                 # [n_beads, n_beads] Planar-
    # A bead's offset from itself is nothing; reading it as a unit length keeps its direction finite.
    distances = offsets.antinorm() + np.eye(n_beads)                            # [n_beads, n_beads] Scalar+
    pushes = concatenate(((offsets / distances).dual_inverse(), walls.broadcast_to((n_beads, 4))), axis=1)  # [n_beads, n_beads + 4] Cut+
    along = quarter_turn >> pushes                                              # [n_beads, n_beads + 4] Cut+

    # The floor and walls stand still at their heights; the lid moves, and a place's depth below it is its height less
    # the place's own.
    wall_heights = jnp.stack([0.0, -beads.half_width, -beads.half_width])
    pair_overlaps = beads.radii[:, None] + beads.radii[None, :] - distances     # [n_beads, n_beads] Scalar+
    wall_overlaps = beads.radii[:, None] - ((walls[:3] & pile.positions[:, None]) - wall_heights)   # [n_beads, 3] Scalar+
    lid_overlaps = beads.radii - (pile.lid - (mv.y & pile.positions))           # [n_beads] Scalar+
    overlaps = concatenate((pair_overlaps, wall_overlaps, lid_overlaps[:, None]), axis=1)    # [n_beads, n_beads + 4] Scalar+
    wall_velocities = mv.y.dual() * (pile.lid_rate * moving_wall)               # [4] Planar-
    relative = concatenate((pile.velocities[:, None] - pile.velocities[None, :],
                            pile.velocities[:, None] - wall_velocities), axis=1)  # [n_beads, n_beads + 4] Planar-

    # The surfaces slip past each other by the relative motion along the contact, less what the two spins carry.
    other_radii = jnp.concatenate([jnp.broadcast_to(beads.radii, (n_beads, n_beads)), jnp.zeros((n_beads, 4))], axis=1)
    other_spins = concatenate((pile.spins[None, :].broadcast_to((n_beads, n_beads)),
                               0 * pile.spins[:, None].broadcast_to((n_beads, 4))), axis=1)    # [n_beads, n_beads + 4] Scalar+
    slip = (along & relative) - (beads.radii[:, None] * pile.spins[:, None] + other_radii * other_spins)
    approach = -(pushes & relative)                                             # [n_beads, n_beads + 4] Scalar+

    pressing = beads.stiffness * overlaps + beads.damping * approach            # [n_beads, n_beads + 4] Scalar+
    # A contact only pushes, and only while the two overlap; no bead touches itself.
    touching = (overlaps > 0) & (pressing > 0) & ~np.eye(n_beads, n_beads + 4, dtype=bool)
    pressing = where(touching, pressing, 0)
    stretches = where(touching, pile.stretches + dt * slip, 0)
    holding = -beads.shear_stiffness * stretches - beads.shear_damping * slip
    # Static friction holds up to its limit; beyond it the surfaces slide and the spring gives to the limit.
    limit = beads.friction * pressing
    sliding = holding.abs() > limit
    friction = where(sliding, limit * holding / holding.abs(), where(touching, holding, 0))
    stretches = where(sliding, -(friction + beads.shear_damping * slip) / beads.shear_stiffness, stretches)
    return pushes, pressing, friction, stretches


@partial(jax.jit, static_argnames=("n_steps",))
def advance(pile: Pile, beads: Beads, loads: jnp.ndarray, gravity: float, dt: float, n_steps: int) -> Pile:
    """The pile after `n_steps` steps of `dt`, by semi-implicit Euler, with the lid pressed by a load changing linearly
    from `loads[0]` to `loads[1]` across them."""
    fall = -gravity * mv.y.dual()                                               # [] Planar-

    def step(index: int, pile: Pile) -> Pile:
        pushes, pressing, friction, stretches = contacts(pile, beads, dt)
        forces = (pressing * pushes + friction * (quarter_turn >> pushes)).sum(axis=1)   # [n_beads] Cut+
        accelerations = forces.dual() / beads.masses + fall                     # [n_beads] Planar-
        # Friction at a bead's rim turns it against the direction it pulls the rim.
        turning = -(beads.radii * friction.sum(axis=1)) / beads.inertias          # [n_beads] Scalar+
        load = loads[0] + (loads[1] - loads[0]) * index / n_steps
        # The beads push the lid up as hard as it pushes them down; its guide damps its motion, implicitly.
        lid_acceleration = (pressing[:, -1].sum() - load) / beads.lid_mass - gravity   # [] Scalar+
        velocities = (pile.velocities + dt * accelerations).retyped(Planar)    # [n_beads] Planar-
        spins = (pile.spins + dt * turning).retyped(Scalar)                    # [n_beads] Scalar+
        lid_rate = (pile.lid_rate + dt * lid_acceleration) / (1 + dt * beads.lid_damping / beads.lid_mass)   # [] Scalar+
        return Pile((pile.positions + dt * velocities).retyped(Planar), velocities, spins, stretches.retyped(Scalar),
                    pile.lid + dt * lid_rate, lid_rate)

    return jax.lax.fori_loop(0, n_steps, step, pile)
