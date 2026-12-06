"""Scenarios for the pure-NumPy staggered roll-stencil wave equations.

Run as `python -m examples.standard_model.staggered_leapfrog.stencil_scenarios` to render
`staggered_stencil_xyzt.gif` and `staggered_stencil_mass_vs_compact.png` into `plots/`.
"""

from __future__ import annotations

import numpy as np

from examples.standard_model.staggered_leapfrog import stencil

n_3d = 48
xyzt_dt = 0.35
n_line = 160
line_dt = 0.5
frame_duration_ms = 40
line_relabel = np.array([1.0, -1.0, 1.0, -1.0])


def main() -> None:
    from examples.standard_model.staggered_leapfrog import stencil_render
    from examples.util.animation import save_animation, save_figure

    coords = np.meshgrid(*[np.linspace(-1.0, 1.0, n_3d, endpoint=False)] * 3, indexing="ij")
    r2 = sum(c ** 2 for c in coords)
    mass = 0.5 + r2
    initial = np.random.default_rng(0).normal(size=(16, 1, 1, 1)) * np.exp(-r2 / 0.16 ** 2)

    massless, massive = initial.copy(), initial.copy()
    slices = []
    for _ in range(96):
        slices.append((massless[[8, 9, 1], :, :, n_3d // 2].copy(), massive[[8, 9, 1], :, :, n_3d // 2].copy()))
        for _ in range(2):
            stencil.step_xyzt(massless, 0.0, xyzt_dt)
            stencil.step_xyzt(massive, mass, xyzt_dt)
    save_animation(stencil_render.slice_frames(slices, pixel_scale=4), "staggered_stencil_xyzt", frame_duration_ms)

    x = np.linspace(-1.0, 1.0, n_line, endpoint=False)
    m = 0.15 + 0.6 * x ** 2
    full = np.random.default_rng(0).normal(size=(4, 1)) * np.exp(-(x / 0.05) ** 2)
    uniform = 0.5 * np.random.default_rng(1).normal(size=(4, 1, 1)) * np.exp(-(x / 0.05) ** 2)
    compact = line_relabel[:, None, None] * np.array([1.0, -1.0])[:, None] * full[:, None] + uniform

    left, right = [], []
    for _ in range(160):
        left.append(full[[2, 1, 3]].copy())
        right.append(np.abs(compact[[2, 1, 3]]).mean(axis=1))
        for _ in range(2):
            stencil.step_xt_mass(full, m, line_dt)
            stencil.step_wxt_even(compact, m, line_dt)
    save_figure(stencil_render.spacetime_figure(left, right, pixel_scale=2), "staggered_stencil_mass_vs_compact")

    # checks
    for local_mass, final in ((0.0, massless), (mass, massive)):
        step = lambda phi, m_=local_mass: stencil.step_xyzt(phi, m_, xyzt_dt)
        assert abs(stencil.shifted_energy(step, final) / stencil.shifted_energy(step, initial) - 1.0) < 1e-12
    alternating = line_relabel[:, None] * (compact[:, 0] - compact[:, 1]) / 2.0
    assert np.max(np.abs(alternating - full)) < 1e-12 * np.max(np.abs(full))


if __name__ == "__main__":
    main()
