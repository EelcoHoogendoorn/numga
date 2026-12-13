"""Coverage test for the winding-versus-folding planar mass comparison on a tiny periodic torus."""

from __future__ import annotations

import matplotlib.pyplot as plt

from examples.standard_model.compactified_mass import (
    planar,
    winding_folding_render as render,
    winding_folding_scenarios as scenarios,
)
from numga import stack
from numga.topology import Cubical


def test_winding_vs_folding_identities_and_render():
    cubical = Cubical.torus((6, 6))
    masses = scenarios.comparison_masses(cubical)
    uniform, folded, winding = masses

    # Pointwise mass magnitude agrees across all three fields on vertices, edges, and faces.
    for case in (uniform, folded):
        for grade in range(3):
            diff = (case[grade].norm() - winding[grade].norm()).abs().batch().max()
            assert diff < 1e-12

    # Linkwise mass difference magnitude agrees between folded and winding across every coboundary pair.
    for grade in range(2):
        folded_link = (folded[grade + 1][None] - cubical.incidence[grade + 1, grade] * folded[grade]).norm()
        winding_link = (winding[grade + 1][None] - cubical.incidence[grade + 1, grade] * winding[grade]).norm()
        assert (folded_link - winding_link).abs().batch().max() < 1e-12
    edge_diff = ((cubical.d[0] * folded[0]).norm() - (cubical.d[0] * winding[0]).norm()).abs().batch().max()
    assert edge_diff < 1e-12

    # Folded stays in the upper `a >= 0` half-plane while winding visits both signs of `a`.
    assert (planar.mv.a.scalar_product(folded[0]).batch().min() >= -1e-12)
    assert (planar.mv.a.scalar_product(winding[0]).batch().min() < -0.1 * scenarios.mass)

    # Solver and render coverage at tiny grid and pixel sizes.
    energies, electron_sets = planar.winding_mass_levels(cubical, scenarios.spacing, masses, planar.n_copies)
    densities = stack([planar.vertex_densities(cubical, electrons).sum(axis=0) for electrons in electron_sets])
    vertex_masses = stack([case[0] for case in masses])

    for fig in (
        render.masses_figure(cubical, vertex_masses, scenarios.mass, n_pixels=16),
        render.levels_figure(scenarios.case_names, energies, scenarios.mass),
        render.densities_figure(cubical, densities, n_pixels=16),
    ):
        plt.close(fig)
