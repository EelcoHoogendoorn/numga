"""Lightweight coverage test for the vortex core-filling experiment in `Algebra("t-s+a+d+")`."""

import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.compactified_mass import (
    core_filling,
    core_filling_render as render,
    core_filling_scenarios as scenarios,
    numerical,
)
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical


def test_core_filling_algebra_and_render_coverage():
    cubical = Cubical.torus((8, 8))
    V, E, F = cubical.n_elements
    spacing, mass = 1.0, 0.5
    positions = core_filling.smv.vector(cubical.coordinates.astype(float) * spacing).dual().field()

    # Filling textures have identical `|m(x)|` everywhere and strictly constant `mass` at `filling = 1`.
    fill_values = np.array([0.0, 1.0])
    same_masses = scenarios.torus_filling_masses(cubical, spacing, mass, fill_values, same_sign=True)
    opp_masses = scenarios.torus_filling_masses(cubical, spacing, mass, fill_values, same_sign=False)
    for case in (same_masses[-1], opp_masses[-1]):
        for chain in case:
            assert ((chain.scalar_norm_squared().square_root() - mass).abs() < 1e-12).all()

    # Discrete `S^2` Skyrmion winding vanishes for same-sign filling and equals `+2` for opposite-sign filling.
    q_same = core_filling.skyrmion_winding(same_masses[-1][0], cubical).sites.sum()
    q_opp = core_filling.skyrmion_winding(opp_masses[-1][0], cubical).sites.sum()
    assert q_same.abs() < 1e-4
    assert (q_opp - 2.0).abs() < 5e-3

    # Hamiltonian is symmetric and `sector_eigsh` matches direct `chain_eigsh` on the full 8-component space.
    hamiltonian = core_filling.filling_hamiltonian(cubical, spacing, opp_masses[-1])
    template = MultiChain.zeros(core_filling.ctx, cubical.n_elements, core_filling.Electron)
    matrix = numerical._chainmap_to_csc(hamiltonian, template)
    assert abs(matrix - matrix.T).max() < 1e-12

    n_states = 8
    sector_e, sector_modes = core_filling.sector_eigsh(hamiltonian, template, n_states)
    full_e, _ = numerical.chain_eigsh(hamiltonian, template, n_states, shift=0.0)
    np.testing.assert_allclose(sector_e.abs().to_array(), full_e.abs().to_array(), atol=1e-10)
    applied = hamiltonian(sector_modes)
    for grade in range(3):
        residual = applied[grade] - sector_e * sector_modes[grade]
        assert float(np.abs(residual.kernel).max()) < 1e-10

    # Levels and densities render cleanly without saving any files.
    same_e, same_m = core_filling.filling_levels(cubical, spacing, same_masses, n_states)
    opp_e, opp_m = core_filling.filling_levels(cubical, spacing, opp_masses, n_states)
    same_rho = stack([core_filling.band_density(cubical, m, e, 4) for m, e in zip(same_m, same_e)])
    opp_rho = stack([core_filling.band_density(cubical, m, e, 4) for m, e in zip(opp_m, opp_e)])
    same_ipr = V * core_filling.inverse_participation(same_rho)
    opp_ipr = V * core_filling.inverse_participation(opp_rho)
    same_fl = scenarios.mass_magnitude_floors(same_masses)
    opp_fl = scenarios.mass_magnitude_floors(opp_masses)

    fig = render.levels_figure(fill_values, same_e, opp_e, same_fl, opp_fl, same_ipr, opp_ipr, mass, 4)
    plt.close(fig)

    frames = list(render.modes_animation(
        cubical, positions, stack([c[0] for c in same_masses]), stack([c[0] for c in opp_masses]),
        same_rho, opp_rho, mass,
    ))
    assert len(frames) == 2
    assert frames[0].ndim == 3 and frames[0].shape[-1] == 3


def test_core_filling_math_imports_without_plotting():
    probe = (
        "import sys; "
        "import examples.standard_model.compactified_mass.core_filling; "
        "import examples.standard_model.compactified_mass.core_filling_scenarios; "
        "print([m for m in sys.modules if m.split('.')[0] in ('matplotlib', 'PIL')])"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout
