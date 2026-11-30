"""Tests for the three-sphere polyhedral Skyrmion universe physics, dual-mode renderer, and WebGPU shaders."""

from __future__ import annotations

import numpy as np
import pytest

from examples.standard_model.nuclear_skyrmions import universe as core, universe_render as render, universe_scenarios as scenarios, universe_web as web

mv = core.mv


@pytest.fixture(scope="module")
def universe_n7():
    """Shared lightweight uniform three-sphere (`n_axis = 7`: `V = 1,776, T = 10,368`) for fast unit checks."""
    return core.uniform_universe(7)


@pytest.mark.parametrize("baryon_number,radius", [(1, 1.8), (4, 2.5), (7, 2.8)])
def test_single_nucleus_winding_and_verlet_conservation(universe_n7, baryon_number, radius):
    """Rational-map seeds (`B = 1, 4, 7`) conserve exact integer baryon winding through relaxation and live Verlet."""
    topology, vertices = universe_n7
    pion_mass = 0.28
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    cutoff = scenarios.rational_cutoff(baryon_number, radius)
    seed = core.rational_map_skyrmion(vertices, radius, baryon_number, cutoff)
    assert (core.winding(topology, seed, scenarios.target) - baryon_number).abs() < 1e-6

    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells, radius, pion_mass, seed, 0.05, 80,
    )
    assert (core.winding(topology, relaxed, scenarios.target) - baryon_number).abs() < 1e-6
    potential_start = (
        volumes * core.potential_density(topology, coframe, radial_scales, radius, pion_mass, relaxed)
    ).sites.sum()
    assert potential_start > 0.9 * 12 * np.pi ** 2 * baryon_number

    kick = core.modal_kick(
        topology, coframe, volumes, cells, vertices, relaxed,
        mv.scalar(), 0.65, 0.16, 0.12, mv.xy * 0.05, mv.ad * 0.10,
    )
    energy_start = potential_start + (cells * (kick & kick.dual())).sites.sum()
    evolved, rate_end = core.advance(
        topology, coframe, volumes, radial_scales, cells, radius, pion_mass, relaxed, kick, 0.012, 30,
    )
    assert (core.winding(topology, evolved, scenarios.target) - baryon_number).abs() < 1e-6
    potential_end = (
        volumes * core.potential_density(topology, coframe, radial_scales, radius, pion_mass, evolved)
    ).sites.sum()
    energy_end = potential_end + (cells * (rate_end & rate_end.dual())).sites.sum()
    assert (energy_end - energy_start).abs() < 5e-3 * energy_start


def test_polyhedral_zoo_exact_winding(universe_n7):
    """Multi-nucleus Polyhedral Zoo preserves exact integer total baryon winding through relaxation and live steps."""
    topology, vertices = universe_n7
    zoo = scenarios.zoo_scene(topology, vertices, 80, False)
    assert (core.winding(topology, zoo.field, scenarios.target) - zoo.baryon_expected).abs() < 1e-6

    evolved, _ = core.advance(
        topology, zoo.coframe, zoo.volumes, zoo.radial_scales, zoo.cells,
        zoo.radius, zoo.pion_mass, zoo.field, zoo.rate, zoo.dt, 20,
    )
    assert (core.winding(topology, evolved, scenarios.target) - zoo.baryon_expected).abs() < 1e-6


def test_translational_poke_recoils_and_conserves_winding(universe_n7):
    """Localized directional derivative kick imparts positive kinetic energy and centroid recoil at fixed winding."""
    topology, vertices = universe_n7
    radius, pion_mass = 2.5, 0.28
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    seed = core.rational_map_skyrmion(vertices, radius, 4, scenarios.rational_cutoff(4, radius))
    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells, radius, pion_mass, seed, 0.05, 80,
    )
    x_before = core.baryon_centroid_coordinate(topology, coframe, vertices, volumes, radius, mv.x, relaxed)
    kick = core.translational_kick(
        topology, coframe, volumes, cells, vertices, relaxed,
        core.origin, mv.x.dual(), 0.70, 0.45, 0.12,
    )
    assert (cells * (kick & kick.dual())).sites.sum() > 1.0

    moved, _ = core.advance(
        topology, coframe, volumes, radial_scales, cells, radius, pion_mass, relaxed, kick, 0.012, 40,
    )
    assert (core.winding(topology, moved, scenarios.target) - 4).abs() < 1e-6
    x_after = core.baryon_centroid_coordinate(topology, coframe, vertices, volumes, radius, mv.x, moved)
    assert x_after > x_before + 0.02


def test_dual_mode_rendering_distinct_palettes(universe_n7):
    """Pion RGB Glass and Blue-Gold Energy & Pressure render clean distinct native-pixel frames without whiteout."""
    topology, vertices = universe_n7
    radius, pion_mass = 2.5, 0.28
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    seed = core.rational_map_skyrmion(vertices, radius, 4, scenarios.rational_cutoff(4, radius))
    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells, radius, pion_mass, seed, 0.05, 50,
    )
    rate = core.translational_kick(
        topology, coframe, volumes, cells, vertices, relaxed,
        core.origin, mv.y.dual(), 0.65, 0.40, 0.14,
    )
    baryon = core.baryon_density(topology, coframe, vertices, radius, relaxed)
    potential = core.potential_density(topology, coframe, radial_scales, radius, pion_mass, relaxed)
    kinetic = rate & rate.dual()
    scales = render.read_scales(topology, volumes, cells, baryon, potential, kinetic)
    eye, _ = render.camera_frame(float(np.pi / 2.0), 0.0, 0.0)
    pair = render.render_dual_modes(
        topology, coframe, volumes, cells, eye, relaxed, baryon, potential, kinetic,
        np.radians(92.0), scales, panel_shape=(96, 96), alpha_scale=7.4,
    )
    assert pair.shape == (96, 96 * 2 + 4, 3)
    assert pair.dtype == np.uint8
    left = pair[:, :96]
    right = pair[:, 100:]
    assert left.max() > 60 and right.max() > 60
    assert float(left.mean()) < 180.0 and float(right.mean()) < 180.0
    assert float(np.abs(left.astype(float) - right.astype(float)).mean()) > 4.0


def test_webgpu_shaders_compile_and_verify_physics():
    """All twelve pure `numga.wgsl` shaders compile within 8 storage buffers and pass live GPU physics verification."""
    validation = web.validate_web_shaders(n_axis=8)
    assert validation.max_storage_buffers <= 8
    verification = web.verify_web_gpu_physics(
        n_steps=20, render_size=(96, 64), n_axis=8, n_relax=65, render_all_scenes=False,
    )
    assert round(verification.winding_start) == 6
    assert round(verification.winding_after_steps) == 6
    assert round(verification.winding_after_poke) == 6
    assert verification.energy_rel_drift < 2e-2
    assert verification.ek_after_poke > verification.ek_before_poke + 0.2
    rgb_img, bg_img = verification.scene_renders["zoo"]
    assert rgb_img.shape == (64, 96, 3) and bg_img.shape == (64, 96, 3)
    assert rgb_img.max() > 40 and bg_img.max() > 40
