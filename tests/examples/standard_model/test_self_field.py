"""Lightweight coverage tests for the 3D self-interacting Maxwell–Dirac electron (`float32`)."""

from __future__ import annotations

import numpy as np

from examples.standard_model.self_field import core, numerical, render
from numga.topology import Cubical


def test_3d_self_field_gauss_and_unitarity():
    """One 3D Strang-split Maxwell–Dirac step on a tiny 4x4x4 torus conserves norm, discrete 3D Gauss's law,
    and stays strictly in float32."""
    cubical = Cubical.torus((4, 4, 4))
    spacing, mass, omega, charge = 1.0, 1.2, 0.3, 1.5
    well = core.harmonic_well(cubical, spacing, mass, omega, voltage_cap=1.4)
    zero_e = core.mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()

    rng = np.random.default_rng(3)
    psi0 = core.normalize(
        core.project_copy(
            core.MultiChain(*(
                core.mv(core.Electron, rng.standard_normal((count, 4)).astype(np.float32)).field()
                for count in cubical.n_elements
            ))
        )
    )
    e0 = core.initial_electric(cubical, spacing, charge, psi0)
    assert e0.batch().kernel.dtype == np.float32
    assert psi0[0].batch().kernel.dtype == np.float32

    frames = list(
        core.evolve(
            cubical, spacing, mass, well, charge, (psi0, zero_e, e0),
            zero_e, step=0.1, n_substeps=1, n_frames=2, n_passes=4, transverse_only=False,
        )
    )
    psi1, a1, e1 = frames[-1]
    assert abs(float(core.inner(psi1, psi1).to_array()) - 1.0) < 1e-4

    # Discrete 3D Gauss's law: -(d0^T E)/h == rho - mean(rho).
    rho1 = core.charge_density(cubical, spacing, charge, psi1)
    rho1 = rho1 - rho1.sites.sum() / cubical.n_vertices
    div_e1 = core.enclosed_charge(cubical, spacing, e1)
    gauss_err = float(np.sqrt(float((div_e1 - rho1).squared().sites.sum().to_array())))
    assert gauss_err < 1e-4

    # Transverse Helmholtz projection removes vertex divergence identically.
    e_trans = numerical.transverse_edges_3d(cubical, spacing, e1)
    div_trans = float(np.sqrt(float(core.enclosed_charge(cubical, spacing, e_trans).squared().sites.sum().to_array())))
    assert div_trans < 1e-4

    # Temporal-to-Coulomb gauge transformation preserves exact kinetic energy `<psi | H(A) | psi>`.
    a_trans = numerical.transverse_edges_3d(cubical, spacing, a1)
    psi1_c = core.to_coulomb_gauge(cubical, spacing, charge, psi1, a1)
    h_temp, _ = core.hamiltonian_action(cubical, spacing, mass, well, charge, a1, psi1)
    h_coul, _ = core.hamiltonian_action(cubical, spacing, mass, well, charge, a_trans, psi1_c)
    assert abs(float(core.inner(psi1, h_temp).to_array()) - float(core.inner(psi1_c, h_coul).to_array())) < 1e-4

    # Discrete 3D Gauss's law holds identically even with an active outer absorbing sponge!
    sponge = core.radial_sponge(cubical, spacing, inner_radius=0.5, strength=2.0)
    sp_frames = list(
        core.evolve(
            cubical, spacing, mass, well, charge, (psi0, zero_e, e0),
            sponge, step=0.1, n_substeps=2, n_frames=2, n_passes=4, transverse_only=False,
        )
    )
    psi_sp, _, e_sp = sp_frames[-1]
    rho_sp = core.charge_density(cubical, spacing, charge, psi_sp)
    rho_sp = rho_sp - rho_sp.sites.sum() / cubical.n_vertices
    gauss_sp = float(np.sqrt(float((core.enclosed_charge(cubical, spacing, e_sp) - rho_sp).squared().sites.sum().to_array())))
    assert gauss_sp < 1e-4

    # Tiny 8x8 two-row house volume render smoke test (no files saved).
    frame = next(render.render_tiles(cubical, spacing, [frames[:1]], [True], [charge], size_px=8))
    assert frame.shape == (18, 8, 3) and frame.dtype == np.uint8
