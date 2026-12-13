"""Lightweight coverage tests for the mirror-baryon handedness and chiral-energy readout."""

from __future__ import annotations

import subprocess
import sys

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.standard_model.compactified_mass import core, mirror_baryon_render, mirror_baryon_scenarios, scenarios
from examples.util import solvers, staggered
from numga import stack
from numga.chains import ChainMap
from numga.topology import Cubical

pytestmark = pytest.mark.memory(gb=2)


def test_handedness_involution_and_mirror_anticommutation():
    rng = np.random.default_rng(0)
    psi = core.mv(core.Fermion, jnp.asarray(rng.normal(size=(4,) + core.Fermion.structural_shape), dtype=core.context.dtype))
    # `chiral_phase` squares to -1 and `handedness` is a real involution.
    np.testing.assert_allclose(core.chiral_phase(core.chiral_phase(psi)).kernel, -psi.kernel, atol=1e-5)
    np.testing.assert_allclose(core.handedness(core.handedness(psi)).kernel, psi.kernel, atol=1e-5)
    # Spatial x-mirror `x * psi * x` anticommutes with `handedness`.
    mirrored = core.spatial_mirror * psi * core.spatial_mirror
    handed_then_mirrored = core.spatial_mirror * core.handedness(psi) * core.spatial_mirror
    np.testing.assert_allclose(core.handedness(mirrored).kernel, -handed_then_mirrored.kernel, atol=1e-5)


def test_chiral_energies_mirror_sign_flip_on_tiny_torus():
    cubical = Cubical.torus((4, 4, 4))
    rng = np.random.default_rng(3)
    # Spatially uniform seed has zero Nyquist component so `colocated` is exact on an even `4x4x4` torus.
    raw = core.mv(core.Fermion, jnp.asarray(rng.normal(size=core.Fermion.structural_shape), dtype=core.context.dtype))
    plus_handed = 0.5 * (raw + core.handedness(raw))
    minus_handed = core.mv.t * plus_handed * core.mv.t.inverse()
    pair_local = stack((plus_handed, minus_handed))                           # [2] Fermion+

    elements = tuple(
        (pair_local[:, None] * jnp.ones((1, n_cells), dtype=core.context.dtype)).field()
        for n_cells in cubical.n_elements
    )
    raw_chain = staggered.on_cells(elements, cubical, core.space_axes, core.mv.t, core.CellFermion)
    norms = core.inner_product(raw_chain, raw_chain).square_root()            # [2] Scalar+
    states = raw_chain.map(lambda chain: (chain.batch() / norms[:, None]).field())
    energies = core.context.with_dtype(np.float64).multivector.scalar([[0.4], [-0.4]])

    # Verify handedness eigenvalues are +-1 and pointwise chiral density matches the global Gram diagonal.
    handed_eigs = mirror_baryon_scenarios.handedness_spectrum(states, cubical)
    np.testing.assert_allclose(handed_eigs.to_array().ravel(), [-1.0, 1.0], atol=1e-5)
    at_vertices = staggered.colocated(states, cubical, core.space_axes, core.mv.t)
    pointwise = (core.fermion_duality(at_vertices) & core.handedness(at_vertices)).select[0].sites.sum()
    gram_diag = np.diag(np.asarray(solvers.inner_gram(at_vertices, core.handedness(at_vertices)).to_array()))
    np.testing.assert_allclose(pointwise.to_array().ravel(), gram_diag, atol=1e-5)

    # Opposite-energy S-partners share one signed chiral energy, which flips sign under spatial x-mirror.
    chiral_plus = core.chiral_energies(states, energies, cubical)
    np.testing.assert_allclose(chiral_plus.to_array().ravel(), [0.4, 0.4], atol=1e-5)
    mirror = staggered.reflection_pullback(cubical, (0,))
    chiral_minus = core.chiral_energies(mirror(states), energies, cubical)
    np.testing.assert_allclose(chiral_minus.to_array().ravel(), [-0.4, -0.4], atol=1e-5)

    # Warm-start helpers preserve fixed seed block size and resting-half projection under `split`.
    coords = core.cell_coordinates(cubical, 1.0)
    fresh = scenarios.seed_block(coords, 1.5, 4, 9)
    split = ChainMap.parity(cubical.n_elements) * (core.mv.t * core.CellFermion * core.mv.t.inverse())
    warm = mirror_baryon_scenarios.warm_seeds(states, energies, fresh, 4, 2)
    resting = mirror_baryon_scenarios.warm_resting_seeds(states, energies, split, fresh, 4, 3)
    assert warm.shape == (4,) and resting.shape == (4,)
    np.testing.assert_allclose((resting + -1.0 * split(resting)).pack(), 0.0, atol=1e-6)

    # Baryon winding flips sign under B -> -B on the tiny torus.
    vertices = coords[0]
    w_plus = core.baryon_winding(scenarios.skyrmion_mass_field(1, vertices, 1.0, np.pi), cubical).sites.sum()
    w_minus = core.baryon_winding(scenarios.skyrmion_mass_field(-1, vertices, 1.0, np.pi), cubical).sites.sum()
    np.testing.assert_allclose((w_plus + w_minus).to_array(), 0.0, atol=1e-5)


def test_mirror_baryon_chart_and_tiny_frame_render():
    mr = np.array([0.8, 1.9, 2.8])
    scalar = core.context.with_dtype(np.float64).multivector.scalar
    ord_p = scalar([[[-0.5], [0.5]], [[-0.05], [0.05]], [[-0.4], [0.4]]])
    chi_p = scalar([[[-0.5], [-0.5]], [[0.0], [0.0]], [[0.4], [0.4]]])
    chi_m = scalar([[[0.5], [0.5]], [[0.0], [0.0]], [[-0.4], [-0.4]]])
    lump = scalar([[[-0.9], [0.9]], [[-0.88], [0.88]], [[-0.86], [0.86]]])
    cross_mr = mirror_baryon_scenarios.crossing_size(mr, chi_p.mean(axis=1))
    assert 1.5 < cross_mr < 2.2
    fig = mirror_baryon_render.mirror_chiral_flow_figure(mr, ord_p, ord_p, lump, chi_p, chi_m, lump, cross_mr)
    plt.close(fig)

    # Tiny 4x4x4 grid and 8x8 panel coverage test for the volumetric mode renderer.
    cubical = Cubical.torus((4, 4, 4))
    coords = core.cell_coordinates(cubical, 1.0)
    seed = scenarios.seed_block(coords, 1.5, 2, 1)
    energies = scalar([[0.3], [-0.3]])
    frame = next(mirror_baryon_render.mirror_baryon_mode_frames(
        cubical, [(seed, energies)], [(seed, energies)], 1.0, 2.0, 8,
    ))
    assert frame.shape == (8, 2 * 8 + 4, 3) and frame.dtype == np.uint8


def test_mirror_baryon_scenarios_imports_without_plotting():
    probe = (
        "import sys; "
        "import examples.standard_model.compactified_mass.mirror_baryon_scenarios; "
        "print([m for m in sys.modules if m.split('.')[0] in ('matplotlib', 'PIL')])"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout
