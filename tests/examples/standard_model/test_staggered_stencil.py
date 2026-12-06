"""Coverage and algebraic checks for the pure-NumPy staggered roll stencils."""

import numpy as np

from examples.standard_model.staggered_leapfrog import stencil, stencil_render, stencil_scenarios


def test_roll_stencils_conserve_energy_and_match_compact_mass():
    shape = (4, 4, 4)
    coords = np.meshgrid(*[np.linspace(-1.0, 1.0, 4, endpoint=False)] * 3, indexing="ij")
    mass = 0.5 + sum(c ** 2 for c in coords)
    initial = np.random.default_rng(0).normal(size=(16, 4, 4, 4))

    for local_mass in (0.0, mass):
        step = lambda phi, m_=local_mass: stencil.step_xyzt(phi, m_, stencil_scenarios.xyzt_dt)
        after = initial.copy()
        for _ in range(3):
            step(after)
        assert abs(stencil.shifted_energy(step, after) / stencil.shifted_energy(step, initial) - 1.0) < 1e-12

    x = np.linspace(-1.0, 1.0, 8, endpoint=False)
    m = 0.15 + 0.6 * x ** 2
    full = np.random.default_rng(1).normal(size=(4, 8))
    relabel = stencil_scenarios.line_relabel
    compact = relabel[:, None, None] * np.array([1.0, -1.0])[:, None] * full[:, None]
    for _ in range(3):
        stencil.step_xt_mass(full, m, stencil_scenarios.line_dt)
        stencil.step_wxt_even(compact, m, stencil_scenarios.line_dt)
    alternating = relabel[:, None] * (compact[:, 0] - compact[:, 1]) / 2.0
    assert np.max(np.abs(alternating - full)) < 1e-12 * np.max(np.abs(full))

    frames = list(stencil_render.slice_frames([(initial[[8, 9, 1], :, :, 2], initial[[8, 9, 1], :, :, 2])], 2))
    assert frames[0].shape == (8, 8 * 2 + stencil_render.panel_gap, 3)
    figure = stencil_render.spacetime_figure([full[[2, 1, 3]]], [np.abs(compact[[2, 1, 3]]).mean(axis=1)], 2)
    figure.clf()
