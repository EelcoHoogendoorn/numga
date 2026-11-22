"""Coverage and spacetime ray-tracing checks for the primary and secondary rainbows."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from examples.optics.rainbow import core, render, scenarios


def test_internal_bounces_reflect_across_surface_and_keep_chord_angles() -> None:
    """Turning an internal wavevector by `bounce_rotor` matches specular reflection across the rim
    normal, and every chord meets the drop surface at equal incidence angles at both ends."""
    radius = scenarios.drop_radius
    offsets = scenarios.up * (radius * np.linspace(0.1, 0.95, 7))             # [rays] Direction-
    vertex = core.entry_point(scenarios.forward, offsets, radius)             # [rays] Direction-
    inward_face = (-vertex / radius).dual_inverse()                           # [rays] Plane+
    inside_wave = core.refracted_wavevector(core.sunlight_wave, inward_face, np.array(1.333))   # [rays] Wavevector+
    turn = core.bounce_rotor(vertex, inside_wave)                             # [rays] Rotor+
    next_vertex = turn >> vertex                                              # [rays] Direction-
    next_face = (next_vertex / radius).dual_inverse()                         # [rays] Plane+
    residual = (turn >> inside_wave) - (next_face >> inside_wave)             # [rays] Wavevector+
    tol = 1e-12 * core.wavenumber
    assert residual.cast(core.Plane).norm().max() < tol
    assert (residual & core.time).abs().max() < tol
    assert ((inside_wave | inward_face) - (inside_wave | next_face)).abs().max() < tol


def test_sky_figure_and_one_sweep_frame_render() -> None:
    """Both `sky_figure` and one streamed frame of `sweep_animation` render without error."""
    radius = scenarios.drop_radius
    offsets = scenarios.up * (radius * np.array([0.3, 0.86]))                 # [rays] Direction-
    sight_cosines, flux = core.sky_bows(offsets, radius, scenarios.indices, scenarios.n_reflections)   # [orders, colours, rays] Scalar+, Scalar+
    sky = render.sky_figure(sight_cosines, flux, scenarios.wavelengths, scenarios.sun_elevation, scenarios.sun_width)
    plt.close(sky)
    bundle = core.ray_bundle(offsets, radius, scenarios.drawn_index, scenarios.n_reflections)
    states = core.swept_ray_states(offsets[:1], radius, scenarios.drawn_index, scenarios.n_reflections)
    frame = next(render.sweep_animation(bundle, offsets, radius, sight_cosines, scenarios.wavelengths, states))
    assert frame.ndim == 3 and frame.shape[-1] == 3
