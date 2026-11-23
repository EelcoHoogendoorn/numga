"""Camera pose recovery by gradient descent differentiates the reprojection misfit through the motor exponential and projective camera map.

A pinhole camera is modelled as the projective map `(origin & Point) ^ screen`, joining each world point with the optical centre into a sight ray and meeting that ray with the image plane, so pulling world points into the rig's frame `rig << world_points` projects them onto the rig's screen. Two unit-weight image points on the screen differ by an ideal displacement whose antinorm equals their Euclidean separation, and `derivative` differentiates that mean squared misfit with respect to an incremental world-frame twist into a linear slope form on bivectors that solves directly against a point-mass inertia form centred on the observed cloud.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from numga import dim
from numga.algebras import PGA3D
from numga.backend.jax import JaxContext, derivative


ga = PGA3D
ctx = JaxContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Point = ga.gatype.antivector()                                                # Antivector-
Bivector = ga.gatype.bivector()                                               # Bivector+
Motor = ga.gatype.rotor()                                                     # Rotor+
focal_length = mv.scalar(1.0, unit=dim.length)                                # [] Scalar+
unit_axes = mv.direction([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])  # [6] Direction-


# --- math -----------------------------------------------------------------------------
def screen_images(world_points: Point, generator: Bivector) -> Point:
    """Projecting `world_points` (`[n_points] Point-`) into the rig's frame at `generator.exp()` places unit-weight image points (`[n_points] Point-`) on its screen."""
    origin = mv.w.dual()                                                      # [] Point-
    screen = mv.z - mv.w * focal_length                                       # [] Plane+
    camera = (origin & Point) ^ screen                                        # [] Point- <- Point-
    rig = generator.exp()                                                     # [] Motor+
    local_points = rig << world_points                                        # [n_points] Point-
    return camera(local_points).normalized()                                  # [n_points] Point-


def reprojection_misfit(world_points: Point, target_images: Point, generator: Bivector) -> Scalar:
    """Mean squared Euclidean separation (`[] Scalar+`) compares `screen_images(world_points, generator)` against `target_images` (`[n_points] Point-`)."""
    # Two unit-weight screen points differ by an ideal point whose antinorm squared is their squared screen distance.
    displacements = screen_images(world_points, generator) - target_images    # [n_points] Point-
    return displacements.dual().norm_squared().mean(axis=0)                   # [] Scalar+


def fitted_generator(
    world_points: Point,
    target_images: Point,
    initial_generator: Bivector,
    n_steps: int,
    step_size: float,
) -> Bivector:
    """`n_steps` inertia-weighted gradient-descent updates of size `step_size` on `reprojection_misfit` refine `initial_generator` (`[] Bivector+`) toward the camera pose."""
    origin = mv.w.dual()                                                      # [] Point-
    screen = mv.z - mv.w * focal_length                                       # [] Plane+
    camera = (origin & Point) ^ screen                                        # [] Point- <- Point-
    # Six unit masses placed at `focal_length` around the cloud centroid define a unit- and origin-invariant inertia metric on incremental twists.
    masses = world_points.mean(axis=0) + unit_axes * focal_length             # [6] Point-
    inertia = Bivector.regressive(masses.regressive(masses.commutator(Bivector)).sum(axis=0)) / 4  # [] Scalar+ <- (Bivector+, Bivector+)

    # Full projective generator and motor types carry units through `derivative` and `jax.lax.scan`.
    Generator = Bivector.derive.projective(dim.length)
    WorldMotor = Motor.derive.projective(dim.length)
    zero_delta = mv.zeros(Generator)                                          # [] Bivector+

    def step_misfit(delta: Bivector, rig: Motor) -> Scalar:
        displacements = camera((delta.exp() * rig) << world_points).normalized() - target_images
        return displacements.dual().norm_squared().mean(axis=0)               # [] Scalar+

    @jax.jit
    def descent_step(rig: Motor) -> Motor:
        slope = derivative(lambda delta: step_misfit(delta, rig))(zero_delta)  # [] Scalar+ <- Bivector+
        # Solving the slope form against the cloud inertia yields the least-action incremental twist.
        delta = -step_size * inertia.solve(slope)                             # [] Bivector+
        return (delta.exp() * rig).normalized().retyped(WorldMotor)           # [] Motor+

    final_rig, _ = jax.lax.scan(
        lambda state, _: (descent_step(state), None),
        initial_generator.exp().retyped(WorldMotor),
        None,
        length=n_steps,
    )
    return final_rig.log()


# --- plumbing -------------------------------------------------------------------------
def main() -> None:
    """Fits a synthetic six-degree-of-freedom camera pose from 30 world points and checks turn and shift recovery."""
    n_points = 30
    n_steps = 600
    step_size = 0.25

    rng = np.random.default_rng(0)
    world_points = mv.point(jnp.asarray(rng.normal(size=(n_points, 3))), unit=dim.length)  # [n_points] Point-
    true_generator = (
        mv.yz * 0.1 - mv.zx * 0.2 + mv.xy * 0.15
        + (mv.xw * 0.3 - mv.yw * 0.1 + mv.zw * 2.5) * focal_length
    )                                                                         # [] Bivector+
    target_images = screen_images(world_points, true_generator)               # [n_points] Point-
    initial_generator = (
        true_generator + (mv.yz + mv.zx + mv.xy) * 0.3 + (mv.xw + mv.yw + mv.zw) * (0.3 * focal_length)
    )                                                                         # [] Bivector+
    generator = fitted_generator(world_points, target_images, initial_generator, n_steps, step_size)  # [] Bivector+

    initial_misfit = reprojection_misfit(world_points, target_images, initial_generator)  # [] Scalar+
    final_misfit = reprojection_misfit(world_points, target_images, generator)  # [] Scalar+

    # Comparing motors directly through the logarithm of their quotient separates Euclidean rotation error from ideal translation error.
    pose_error = (true_generator.exp().inverse() * generator.exp()).log()     # [] Bivector+
    turn_error = pose_error.scalar_norm_squared().square_root()               # [] Scalar+
    shift_error = pose_error.dual().scalar_norm_squared().square_root()       # [] Scalar+

    print(f"mean squared image misfit: {float(initial_misfit.to_array()):.2e} -> {float(final_misfit.to_array()):.2e}")
    print(f"pose error: turn {float(turn_error.to_array()):.4f}, shift {float(shift_error.to_array()):.4f}")

    # checks
    assert (final_misfit < 1e-4 * initial_misfit).all()
    assert (turn_error < 0.02).all()
    assert (shift_error < 0.02 * focal_length).all()


if __name__ == "__main__":
    main()
