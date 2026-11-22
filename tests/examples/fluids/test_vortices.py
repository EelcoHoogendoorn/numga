"""Mirror equivariance of the vortex gas, and single-step rendering of leapfrogging frames and worldlines."""

import matplotlib.pyplot as plt

from numga import dim
from examples.fluids.vortices import core, render, scenarios


def test_mirror_image_of_gas_moves_as_mirror_image():
    scene = scenarios.gas()
    mirror = (core.mv.x + 0.4 * core.mv.y).normalized()
    dt = core.mv.scalar(0.01, unit=dim.time)
    # Reflecting across a line reverses every circulation bivector along with every vortex centre.
    stepped = core.step(scene.centres, scene.circulations, scene.core_radius, scene.copies, dt)
    mirrored_stepped = core.step(
        mirror >> scene.centres,
        mirror >> scene.circulations,
        scene.core_radius,
        mirror >> scene.copies,
        dt,
    )
    assert stepped.unit == dim.length
    assert (((mirror >> stepped) - mirrored_stepped).norm() < core.mv.scalar(1e-9, unit=dim.length)).all()


def test_pairs_step_once_and_draw():
    scene = scenarios.leapfrog()
    *_, final_centres = core.trajectory(
        scene.centres, scene.circulations, scene.core_radius, scene.copies, 2, 1, scene.dt
    )
    grad = core.gradient(final_centres, scene.circulations, scene.core_radius, scene.copies, final_centres)
    assert core.derivative(grad).unit == 1 / dim.time
    assert core.swirl(grad).unit == 1 / dim.time**2
    next(
        render.animate(
            scene.circulations,
            scene.core_radius,
            scene.copies,
            scene.half_height,
            (8, 12),
            scene.vorticity_scale,
            [final_centres],
        )
    )
    plt.close(render.braids(scenarios.braid_worldlines(1, 1), scenarios.braid_height))
