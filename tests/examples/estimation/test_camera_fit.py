"""Coverage test runs one gradient-descent step on the camera reprojection misfit."""

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("jax")

from numga import dim
from examples.estimation.camera_fit import fitted_generator, focal_length, mv, reprojection_misfit, screen_images


def test_one_descent_step_reduces_reprojection_misfit() -> None:
    """One JAX gradient-descent step reduces the reprojection misfit on a four-point scene."""
    world_points = mv.point(jnp.asarray(np.random.default_rng(0).normal(size=(4, 3))), unit=dim.length)
    true_generator = mv.yz * 0.1 - mv.zx * 0.2 + mv.zw * (2.5 * focal_length)
    target_images = screen_images(world_points, true_generator)
    initial_generator = true_generator + mv.yz * 0.2 + (mv.xw + mv.zw) * (0.2 * focal_length)
    updated_generator = fitted_generator(world_points, target_images, initial_generator, 1, 0.25)
    assert (reprojection_misfit(world_points, target_images, updated_generator)
            < reprojection_misfit(world_points, target_images, initial_generator)).all()

    # Translating the entire scene and camera together produces the same relative update (origin invariance).
    shift = (mv.xw * (25.0 * focal_length)).exp()
    shifted_points = shift >> world_points
    shifted_initial = (shift * initial_generator.exp()).log()
    shifted_updated = fitted_generator(shifted_points, target_images, shifted_initial, 1, 0.25)
    relative_error = ((shift * updated_generator.exp()).inverse() * shifted_updated.exp()).log()
    assert float(relative_error.scalar_norm_squared().to_array()) < 1e-12
    assert float((relative_error.dual().scalar_norm_squared() / focal_length**2).to_array()) < 1e-12
