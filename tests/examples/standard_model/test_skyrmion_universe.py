"""Fast coverage tests for the three-sphere polyhedral Skyrmion universe, dual-mode renderer, and WebGPU shaders."""

from __future__ import annotations

import numpy as np
import pytest

from examples.standard_model.nuclear_skyrmions import universe as core, universe_render as render, universe_scenarios as scenarios, universe_web as web

mv = core.mv


@pytest.fixture(scope="module")
def small_universe():
    """Shared lightweight uniform three-sphere (`n_axis = 4`) for fast coverage checks."""
    return core.uniform_universe(4)


def test_skyrmion_relax_kicks_step_and_dual_render(small_universe):
    """Rational-map seed, short relaxation, modal & translational kicks, one Verlet step, and dual-mode render."""
    topology, vertices = small_universe
    radius, pion_mass = 2.2, 0.28
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    seed = core.rational_map_skyrmion(vertices, radius, 1, scenarios.rational_cutoff(1, radius))
    assert (core.winding(topology, seed, scenarios.target) - 1).abs() < 1e-4

    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells, radius, pion_mass, seed, 0.04, 1,
    )
    modal = core.modal_kick(
        topology, coframe, volumes, cells, vertices, relaxed,
        mv.scalar(), 0.65, 0.16, 0.12, mv.xy * 0.05, mv.ad * 0.10,
    )
    poke = core.translational_kick(
        topology, coframe, volumes, cells, vertices, relaxed,
        core.origin, mv.x.dual(), 0.70, 0.45, 0.12,
    )
    evolved, rate_end = core.advance(
        topology, coframe, volumes, radial_scales, cells, radius, pion_mass, relaxed, modal + poke, 0.012, 1,
    )
    assert (core.winding(topology, evolved, scenarios.target) - 1).abs() < 1e-4
    _ = core.baryon_centroid_coordinate(topology, coframe, vertices, volumes, radius, mv.x, evolved)

    baryon = core.baryon_density(topology, coframe, vertices, radius, evolved)
    potential = core.potential_density(topology, coframe, radial_scales, radius, pion_mass, evolved)
    kinetic = rate_end & rate_end.dual()
    scales = render.read_scales(topology, volumes, cells, baryon, potential, kinetic)
    eye, _ = render.camera_frame(float(np.pi / 2.0), 0.0, 0.0)
    pair = render.render_dual_modes(
        topology, coframe, volumes, cells, eye, evolved, baryon, potential, kinetic,
        np.radians(92.0), scales, panel_shape=(24, 24), alpha_scale=7.4,
    )
    assert pair.shape == (24, 24 * 2 + 4, 3) and pair.dtype == np.uint8 and pair.max() > 0


def test_polyhedral_zoo_and_webgpu_shaders(small_universe):
    """Multi-nucleus zoo scene steps once and all twelve WebGPU shaders compile within storage limits."""
    topology, vertices = small_universe
    zoo = scenarios.zoo_scene(topology, vertices, 1, False)
    evolved, _ = core.advance(
        topology, zoo.coframe, zoo.volumes, zoo.radial_scales, zoo.cells,
        zoo.radius, zoo.pion_mass, zoo.field, zoo.rate, zoo.dt, 1,
    )
    assert np.isfinite(float(core.winding(topology, evolved, scenarios.target).to_array()))

    validation = web.validate_web_shaders(n_axis=4)
    assert validation.max_storage_buffers <= 8
