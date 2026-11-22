"""Coverage tests for gravitational lensing by point masses in the plane of the sky."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from numga import dim, stack
from examples.relativity.gravitational_lensing import core, render, scenarios

mv = core.mv
angle_unit = mv.scalar(1.0, unit=dim.angle)
single_position = mv.vector(np.array([[0.0, 0.0]]), unit=dim.angle).dual()     # [1] Point-
unit_mass = np.array([1.0]) * angle_unit.squared()                             # [1] Scalar+


def test_single_lens_images_have_analytic_stretches_orientation_and_magnification():
    """A single point mass produces two collinear images with analytic stretches `1 +- 1/r^2` and point magnification."""
    einstein_squared = unit_mass[0]                                            # [] Scalar+
    source = (0.3 * mv.x + 0.2 * mv.y).dual() * angle_unit                     # [] Point-
    radius = (source | source).square_root()                                   # [] Scalar+
    direction = source / radius                                                # [] Point-
    image_radii = stack((
        (radius + (radius.squared() + 4 * einstein_squared).square_root()) / 2,
        (radius - (radius.squared() + 4 * einstein_squared).square_root()) / 2,
    ))                                                                         # [2] Scalar+
    images = direction * image_radii                                           # [2] Point-
    local = core.local_map(images, single_position, unit_mass)                 # [2] Point- <- Point-
    area = local.det()                                                         # [2] Scalar+
    assert local.gatype.unit == dim.none
    assert area.gatype.unit == dim.none
    tangent = direction * mv.xy                                                # [] Point-

    recovered_source = core.source_direction(images, single_position, unit_mass)
    assert recovered_source.gatype.unit == dim.angle
    assert ((recovered_source - source).scalar_norm_squared() < 1e-24 * einstein_squared).all()
    assert ((local(direction) - direction * (1 + einstein_squared / image_radii.squared())).scalar_norm_squared() < 1e-24).all()
    assert ((local(tangent) - tangent * (1 - einstein_squared / image_radii.squared())).scalar_norm_squared() < 1e-24).all()
    assert bool(area[0] > 0) and bool(area[1] < 0)
    magnification = (1 / area).abs().sum()                                     # [] Scalar+
    expected = (radius.squared() + 2 * einstein_squared) / (radius * (radius.squared() + 4 * einstein_squared).square_root())  # [] Scalar+
    assert (magnification - expected).abs() < 1e-12


def test_local_map_turns_covariantly_with_the_lens():
    """Rotating observed directions, lens positions, and displacements rotates the local Jacobian's output identically."""
    positions = mv.vector(np.array([[-0.4, 0.1], [0.6, -0.2], [-0.1, 0.7]]), unit=dim.angle).dual()  # [n_masses] Point-
    masses = np.array([0.2, 0.5, 0.3]) * angle_unit.squared()                                        # [n_masses] Scalar+
    observed = mv.vector(np.array([[-1.2, 0.8], [0.3, -0.9], [1.5, 1.2], [-0.8, -1.4]]), unit=dim.angle).dual()  # [n_probes] Point-
    step_direction = mv.vector(np.array([[0.3, 0.8], [-0.6, 0.1], [0.4, -0.7], [0.9, 0.2]])).dual()  # [n_probes] Point-
    rotor = (mv.xy * 0.37).exp()                                                                     # [] Rotor+
    turned_output = core.local_map(rotor >> observed, rotor >> positions, masses)(rotor >> step_direction)  # [n_probes] Point-
    expected_output = rotor >> core.local_map(observed, positions, masses)(step_direction)           # [n_probes] Point-
    assert ((turned_output - expected_output).scalar_norm_squared() < 1e-18).all()


def test_finite_source_light_integrates_to_the_radial_magnification():
    """Integrating lensed surface brightness over the sky matches the radially integrated point-source magnification."""
    width = 0.15
    n_grid = 128
    half_width = 2.0 * angle_unit
    directions = core.sky_grid(half_width, n_grid)                             # [n_grid, n_grid] Point-
    flux = core.source_brightness(
        core.source_direction(directions, single_position, unit_mass), 0 * single_position[0], width * angle_unit,
    ).sum() * (2 * half_width / n_grid).squared()                              # [] Scalar+
    expected = (2 * np.pi * quad(
        lambda distance: (distance**2 + 2) / np.sqrt(distance**2 + 4) * np.exp(-distance**2 / (2 * width**2)),
        0,
        np.inf,
        epsabs=1e-12,
    )[0]) * angle_unit.squared()
    assert (flux - expected).abs() < 1e-10 * angle_unit.squared()


def test_local_map_is_undone_by_its_trace_two_inverse():
    """A planar map with trace two is inverted by `(2 * Point - local) / area`."""
    n_grid = 5
    spread = np.linspace(-1.25, 1.25, n_grid) * angle_unit
    centres = (mv.x * spread[None, :] + mv.y * spread[:, None]).dual()         # [n_grid, n_grid] Point-
    local = core.local_map(centres, scenarios.positions, scenarios.masses)     # [n_grid, n_grid] Point- <- Point-
    area = local.det()                                                         # [n_grid, n_grid] Scalar+
    offsets = mv.vector([[0.3, -0.2], [-0.1, 0.4]]).dual()                     # [n_offsets] Point-
    solved = local[..., None].solve(offsets)                                   # [n_grid, n_grid, n_offsets] Point-
    analytic_inverse = ((2 * core.Point - local) / area)[..., None](offsets)   # [n_grid, n_grid, n_offsets] Point-
    assert ((solved - analytic_inverse).scalar_norm_squared() < 1e-20).all()


def test_the_binary_scene_runs_and_draws():
    """The binary scene builds a coarse grid, draws a static figure, and yields one animation frame."""
    directions, area, _ = scenarios.binary_lens_grid(8)
    exposure = next(core.path_exposures(scenarios.path[:1], scenarios.positions, scenarios.masses, scenarios.source_width))
    fig = render.lensing_figure(directions, area, scenarios.binary_source_direction, scenarios.positions, exposure)
    plt.close(fig)
    frames = list(render.lensing_animation(directions, area, scenarios.binary_source_direction, scenarios.positions, [exposure]))
    assert len(frames) == 1
