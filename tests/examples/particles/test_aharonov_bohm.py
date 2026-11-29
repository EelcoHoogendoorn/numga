"""Aharonov–Bohm MultiChain electron around a flux tube on a periodic cubical torus."""

import matplotlib.pyplot as plt
import numpy as np

from examples.particles.aharonov_bohm import core, render, scenarios
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical


def test_aharonov_bohm_ring_steps_and_draws():
    cubical = Cubical.torus((8, 8))
    fluxes = np.array([0.0, np.pi])
    positions = core.smv.vector(cubical.coordinates * scenarios.spacing - 4.0).dual().field()
    box_span = cubical.shape[0] * scenarios.spacing
    centres = core.cell_centres(cubical, positions, box_span)
    masses = MultiChain(*(
        core.mv.scalar(np.zeros((len(c.batch()), 1))).field() for c in centres
    ))
    V, E, F = cubical.n_elements
    pulse_rest = MultiChain(
        (core.real_electron * np.ones(V)).retyped(core.Electron).field(),
        core.mv.vector(np.zeros((E, 2))).dual().retyped(core.Electron).field(),
        core.mv.vector(np.zeros((F, 2))).dual().retyped(core.Electron).field(),
    )
    pulse_move = MultiChain.zeros(core.ctx, (V, E, F), core.Electron)

    crossing = core.cut_edges(cubical, positions, scenarios.spacing, box_span)
    is_x_edge, is_y_edge = core.edge_axes(cubical, positions, scenarios.spacing, box_span)
    links = core.tube_links(crossing, fluxes)
    turns = core.face_holonomy(cubical, links)
    assert (((1 - turns.select[0]).abs() > 1e-12).sum(axis=-1) == np.array([0, 2])).all()

    states = list(
        core.electron_states(cubical, masses, links, pulse_rest, pulse_move, scenarios.spacing, scenarios.step, 2, 1)
    )
    norm0 = core.symplectic_norm(cubical, masses, links[1], states[0][0].map(lambda c: c[1]), states[0][1].map(lambda c: c[1]), scenarios.spacing, scenarios.step)
    norm1 = core.symplectic_norm(cubical, masses, links[1], states[-1][0].map(lambda c: c[1]), states[-1][1].map(lambda c: c[1]), scenarios.spacing, scenarios.step)
    assert ((norm1 - norm0).abs() / norm0) < 1e-12

    frames = list(render.electron_frames(
        cubical, positions,
        (core.grade_strengths(cubical, is_x_edge, is_y_edge, rest, move) for rest, move in states),
    ))
    assert len(frames) == 3 and frames[0].shape == (render.n_pixels, 2 * render.n_pixels + render.panel_gap, 3)

    meeting_density = stack([(rest[0].scalar_norm_squared() + move[0].scalar_norm_squared()).sites.sum() for rest, move in states])
    plt.close(render.fringe_figure(fluxes, meeting_density[1], meeting_density[1]))
    plt.close(render.ring_figure(cubical, positions, masses[0], crossing))


def test_gauged_dirac_covariance_on_cubical_torus():
    cubical = Cubical.torus((4, 4))
    V, E, F = cubical.n_elements
    rng = np.random.default_rng(7)
    edge_rotors = (core.mv.sa * (0.5 * rng.normal(scale=0.4, size=(E,)))).exp().cast(core.PhaseRotor)
    site_rotors = (core.mv.sa * (0.5 * rng.normal(scale=0.5, size=(V,)))).exp().cast(core.PhaseRotor)
    edges = cubical.elements[1]
    transformed_links = (site_rotors[edges[:, 1]] * edge_rotors * site_rotors[edges[:, 0]].reverse()).cast(core.PhaseRotor)

    dirac, _ = core.dirac_operator(cubical, edge_rotors, scenarios.spacing)
    dirac_prime, _ = core.dirac_operator(cubical, transformed_links, scenarios.spacing)
    gauge = cubical.anchor(MultiChain(site_rotors.field()))
    electron = MultiChain(*(
        core.mv.vector(rng.normal(size=(n, 2))).dual().retyped(core.Electron).field()
        for n in (V, E, F)
    ))

    diff = (gauge >> dirac(electron)) - dirac_prime(gauge >> electron)
    for k in diff.grades:
        assert diff[k].scalar_norm_squared().sites.sum() < 1e-24
