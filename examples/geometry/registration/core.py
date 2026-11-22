"""Point-cloud registration recovers the rigid motor aligning two corresponding point sets from the one-sided motor eigenproblem.

A motor carrying each source point onto its target satisfies `target * Motor - Motor * source == 0`, which is linear in the motor, so the whole motion, turn and shift together, is the flattest direction of one quadratic form on motors. Measured against the motor's own metric, which in flat space has no unit for a shift, the eigensolver finds for each turn the shift that fits best, centring the clouds without picking an origin so that moving the whole scene moves the fit with it.

The algebra stays open at module scope and `examples.instantiate` supplies `ga` per scene, running the same lines in three-dimensional projective space and on the three-sphere.
"""

from __future__ import annotations

import numpy as np

from numga import Algebra, stack
from numga.backend.context import Context


# Supplied by examples.instantiate.
ga: Algebra
ctx: Context
mv = ctx.multivector
Scalar = ga.gatype.scalar()                         # Scalar+
Point = ga.gatype.antivector()                      # Point-
Bivector = ga.gatype.bivector()                     # Bivector+
Motor = ga.gatype.rotor()                           # Motor+


# --- math -----------------------------------------------------------------------------
def fitted_motor(source: Point, target: Point) -> Motor:
    """The one-sided motor eigenproblem recovers the unit motor aligning `source` onto `target`."""
    source, target = source.normalized(), target.normalized()                  # [...] Point-, [...] Point-
    # target * Motor == Motor * source is linear in the motor, giving a linear map on motors per pair.
    residual = target * Motor - Motor * source                                 # [...] Point- <- Motor+

    # On normalized points in flat space the non-ideal part of the residual vanishes identically while
    # the ideal part carries every mismatch; on the three-sphere the complement is an isometry, so the
    # dual's squared norm measures the full mismatch in both spaces.
    misfit = residual.dual().scalar_norm_squared().sum(axis=0)                 # [] Scalar+ <- (Motor+, Motor+)
    # Against the motor's own metric, which in flat space has no unit for a shift, eigh picks for each turn
    # the shift that fits best, centring the clouds without choosing an origin.
    values, motors = misfit.eigh()                                             # [8] Scalar+, [8] Motor+
    return motors[values.argmin()].normalized()                                # [] Motor+


# --- plumbing -------------------------------------------------------------------------
def point_cloud(n_points: int, spread: Scalar, rng: np.random.Generator) -> Point:
    """Gaussian coordinates scaled by `spread` form an anisotropic cloud of `n_points` unit points."""
    coordinates = rng.normal(size=(n_points, ga.dimension - 1)) * spread       # [n_points, 3] Scalar+
    return ((stack((mv.x, mv.y, mv.z)) * coordinates).sum(axis=-1) + mv.w).dual().normalized()  # [n_points] Point-


def noisy_cloud(points: Point, shift_sigma: Scalar, turn_sigma: float, rng: np.random.Generator) -> Point:
    """Independent Gaussian shift and turn generators perturb each point."""
    shifts = (stack((mv.xw, mv.yw, mv.zw)) * rng.normal(size=(*points.shape, 3))).sum(axis=-1) * (shift_sigma / 2)  # [...] Bivector+
    turns = (stack((mv.xy, mv.yz, mv.zx)) * rng.normal(scale=turn_sigma / 2, size=(*points.shape, 3))).sum(axis=-1)  # [...] Bivector+
    perturbations = (shifts + turns).exp()                                     # [...] Motor+
    return perturbations >> points                                             # [...] Point-
