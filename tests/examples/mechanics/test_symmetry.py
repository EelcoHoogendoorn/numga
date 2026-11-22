"""Coverage tests for material symmetry: cube rotations, group-averaged invariants, and GPU figure builders."""

from __future__ import annotations

import matplotlib.pyplot as plt

from examples.mechanics.symmetry import core, render, scenarios
from examples.mechanics.symmetry.core import mv


def test_cube_rotations_are_24_distinct_rotations():
    """Every pair among the 24 cube rotors differs even up to sign."""
    n_cube = 24
    cube = core.cube_rotations()                                                # [n_cube] Rotor+
    overlap = (~cube[:, None]).scalar_product(cube[None, :]).abs()              # [n_cube, n_cube] Scalar+
    assert cube.shape == (n_cube,)
    assert ((overlap > 1 - 1e-9).sum(axis=1) == 1).all()


def test_group_averages_enforce_neumann_invariants():
    """Cube rotations make conduction isotropic, lattice stiffness stays cubic, and spatial inversion cancels rotary power."""
    responses, surfaces, _, _ = scenarios.heat_conduction()
    assert ((surfaces[-1] - scenarios.sphere_directions * scenarios.gains.mean()).norm() < mv.scalar(1e-7, unit=core.conductivity_dim)).all()
    assert (((mv.x & responses[2](mv.x)) - (mv.y & responses[2](mv.y))).abs() < mv.scalar(1e-6, unit=core.conductivity_dim)).all()

    _, _, _, _, _, conductivity, elasticity = scenarios.crystal_lattice()
    assert (((scenarios.unit_fields & conductivity(scenarios.unit_fields)) - mv.scalar(2 / 3, unit=core.conductivity_dim)).abs() < mv.scalar(1e-7, unit=core.conductivity_dim)).all()
    octahedral_face = (mv.x + mv.y + mv.z).normalized()
    assert ((elasticity(mv.x, mv.x, mv.x, mv.x) - mv.scalar(1 / 2, unit=core.modulus_dim)).abs() < mv.scalar(1e-7, unit=core.modulus_dim)).all()
    assert ((elasticity(octahedral_face, octahedral_face, octahedral_face, octahedral_face) - mv.scalar(1 / 3, unit=core.modulus_dim)).abs() < mv.scalar(1e-7, unit=core.modulus_dim)).all()

    _, rotary_surfaces = scenarios.optical_activity()
    assert (rotary_surfaces[5].norm() < mv.scalar(1e-9, unit=core.rotary_dim)).all()
    mean_power = mv(core.RotaryPower, [scenarios.rotary_values.mean()], unit=core.rotary_dim)
    assert ((rotary_surfaces[4] - mean_power).norm() < mv.scalar(1e-9, unit=core.rotary_dim)).all()


def test_figures_render():
    """All three symmetry figure builders execute and return matplotlib figures without saving files."""
    responses, _, driving, fluxes = scenarios.heat_conduction()
    centre, axial, diagonal, corners, stiffness_surface, conductivity, _ = scenarios.crystal_lattice()
    gyrations, _ = scenarios.optical_activity()
    for fig in (
        render.conduction_figure(responses[:2], driving, fluxes[:2]),
        render.crystal_figure(centre, axial, diagonal, corners, conductivity, stiffness_surface),
        render.optical_activity_figure(gyrations[:2]),
    ):
        assert fig.axes
        plt.close(fig)
