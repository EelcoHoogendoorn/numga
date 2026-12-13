"""Coverage test for the planar vortex-antivortex separation sweep, periodicity, zero-separation
cancellation, and rendering."""

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.compactified_mass import planar, vortex_separation_render, vortex_separation_scenarios
from numga import stack
from numga.topology import Cubical


def test_vortex_pair_periodicity_and_zero_separation_cancellation():
    cubical = Cubical.torus((6, 6))
    period = cubical.shape[0] * vortex_separation_scenarios.spacing
    positions = planar.smv.vector(cubical.coordinates.astype(float) * vortex_separation_scenarios.spacing).dual().field()

    # At finite separation, the periodic image sum keeps the mass field smooth across both torus seams.
    winding_mass, _ = vortex_separation_scenarios.pair_masses(cubical, period / 2.0)
    edge_steps = cubical.d[0] * positions                                     # SpacePoint-[E]
    raw_step = (planar.smv.x & edge_steps).abs() + (planar.smv.y & edge_steps).abs()  # SpaceScalar+[E]
    seam = raw_step > 1.5 * vortex_separation_scenarios.spacing               # [E]
    mass_jumps = (cubical.d[0] * winding_mass[0]).norm().batch()              # [E] Scalar+
    assert mass_jumps[seam].max() < mass_jumps[~seam].max() * 1.2

    # At zero separation, the winding phase cancels identically and the spectrum matches the zero-winding control.
    _, zero_angles = vortex_separation_scenarios.vortex_pair(cubical, 0.0)
    for grade_angles in zero_angles:
        assert np.allclose(grade_angles, 0.0, atol=1e-12)
    zero_winding, zero_control = vortex_separation_scenarios.pair_masses(cubical, 0.0)
    energies, _ = planar.winding_mass_levels(cubical, vortex_separation_scenarios.spacing, [zero_winding, zero_control], planar.n_copies)
    assert np.allclose(np.sort(energies[0].abs().to_array()), np.sort(energies[1].abs().to_array()), atol=1e-10)


def test_separation_sweep_and_render_coverage():
    cubical = Cubical.torus((6, 6))
    positions = planar.smv.vector(cubical.coordinates.astype(float) * vortex_separation_scenarios.spacing).dual().field()
    tiny_sweep = np.array([3.0, 0.0])
    results = list(vortex_separation_scenarios.separation_states(cubical, tiny_sweep, planar.n_copies))

    fields = [(vertex_mass, density) for vertex_mass, density, _, _ in results]
    frames = list(vortex_separation_render.separation_frames(cubical, positions, vortex_separation_scenarios.mass, fields))
    expected_width = 2 * vortex_separation_render.panel_pixels + vortex_separation_render.panel_gap
    assert len(frames) == len(tiny_sweep)
    assert frames[0].shape == (vortex_separation_render.panel_pixels, expected_width, 3)
    assert frames[0].dtype == np.uint8

    winding_energies = stack([item[2] for item in results])                   # [2, 8] Scalar+
    control_energies = stack([item[3] for item in results])                   # [2, 8] Scalar+
    figure = vortex_separation_render.levels_figure(
        tiny_sweep, winding_energies, control_energies, vortex_separation_scenarios.mass,
    )
    plt.close(figure)
