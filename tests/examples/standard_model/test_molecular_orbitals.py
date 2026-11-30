"""Coverage and salient physics tests for three-dimensional relativistic molecular orbitals."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from examples.standard_model.molecular_orbitals import core, render, scenarios
from numga import stack


def test_electron_duality_current_and_skew_adjoint_generator():
    """The complementary duality map `electron_duality = (t >> Electron).dual_inverse()` is unit
    positive definite on all 32 even basis blades, `probability_current` pairs with `t` and spatial
    planes, and `compactified_generator` is skew-adjoint with exact doubler-free dispersion
    `E^2 = k^2 + m^2`."""
    n_basis = 32
    basis = core.context.extensor(core.Electron, jnp.eye(n_basis, dtype=jnp.float64))   # [n_basis] Electron+
    diag = (core.electron_duality(basis) & basis).select[0]                   # [n_basis] Scalar+
    assert (diag - 1.0).abs().max() < 1e-14

    n_grid = 7
    cubical, lengths = scenarios.make_torus(n_grid, 10.0)
    origin_nucleus = core.mv(core.SpatialVector, [[0, 0, 0]]).dual()          # [1] Position-
    empty_nuclei = core.mv(core.SpatialVector, np.zeros((0, 3))).dual()       # [0] Position-
    mass = 1.5
    zero_potential = core.nuclear_potential(empty_nuclei, np.zeros((0,)), 0.5, cubical, lengths)
    full_potential = (
        core.nuclear_potential(origin_nucleus, np.array([0.7]), 0.6, cubical, lengths)
        + core.axial_magnetic_potential(0.08 * core.mv.yz, 4.0, cubical, lengths)
    )

    seeds = core.localized_seed_block(origin_nucleus, 2, cubical, lengths, seed=3)   # [4] Electron+[V]
    u, v = seeds[0], seeds[1]                                                 # Electron+[V], Electron+[V]
    for potential in (zero_potential, full_potential):
        gu = core.compactified_generator(u, mass, potential, cubical, lengths)   # Electron+[V]
        gv = core.compactified_generator(v, mass, potential, cubical, lengths)   # Electron+[V]
        skew_error = (core.inner_product(u, gv) + core.inner_product(gu, v)).abs()   # [] Scalar+
        assert skew_error < 1e-12

    # Intrinsic spacetime four-current pairs with t to give probability density and with x, y, z to give spatial flux.
    current = core.probability_current(u)                                     # Current-[V]
    density = (core.electron_duality(u) & u).select[0]                        # Scalar+[V]
    assert ((core.mv.t & current) - density).abs().batch().max() < 1e-12
    space_axes = stack((core.mv.x, core.mv.y, core.mv.z))                     # [3] SpacetimeVector+
    flux_direct = (core.electron_duality(u)[None] & ((-core.mv.t * space_axes) * u[None])).select[0]   # [3] Scalar+[V]
    assert ((space_axes & current[None]) - flux_direct).abs().batch().max() < 1e-12

    # Single spatial Fourier mode k = (2 pi / L, 0, 0) has exact eigenvalue E^2 = k^2 + m^2.
    wavenumber = 2.0 * np.pi / lengths[0]
    positions = core.site_positions(cubical, lengths)                         # Position-[V]
    seed_electron = core.electron_projector(core.mv.scalar() + core.mv.xz)    # [] Electron+
    plane_electron = ((core.mv.x & positions) * wavenumber).cos() * seed_electron   # Electron+[V]
    g2_electron = -core.compactified_generator(
        core.compactified_generator(plane_electron, mass, zero_potential, cubical, lengths),
        mass, zero_potential, cubical, lengths,
    )                                                                         # Electron+[V]
    rayleigh = core.inner_product(plane_electron, g2_electron) / core.inner_product(plane_electron, plane_electron)   # [] Scalar+
    expected = wavenumber ** 2 + mass ** 2
    assert (rayleigh - expected).abs() < 1e-12


def test_single_nucleus_fine_structure_and_finite_size_shift():
    """A single positive finite-size nucleus resolves `1s_{1/2}`, `2p_{1/2}`, `2s_{1/2}`, and
    `2p_{3/2}` inside the mass gap with positive spin-orbit and finite-nucleus splittings."""
    radii = np.array([1.05, 1.35])                                            # [2]
    e1s, e2p12, e2s12, e2p32 = scenarios.single_nucleus_shells(
        radii, n_grid=11, length=22.0, mass=1.6, charge=0.78, max_iter=35, tol=1e-5,
    )                                                                         # [2] Scalar+, [2] Scalar+, [2] Scalar+, [2] Scalar+
    assert (e1s < e2p12).all()
    assert (e2p12 < e2s12).all()
    assert (e2p12 < e2p32).all()
    assert (e2p32 < 1.6).all()
    # Finite-nuclear-size 2s - 2p shift grows with nuclear charge radius while spin-orbit softens.
    assert (e2s12[1] - e2p12[1]) > (e2s12[0] - e2p12[0])
    assert (e2p32[0] - e2p12[0]) > (e2p32[1] - e2p12[1])


def test_diatomic_molecular_orbitals_rotor_and_leapfrog_evolution():
    """Two positive nuclei yield bound bonding and antibonding `1s` and `2p` molecular shells whose
    exact U(1) phase-rotor evolution matches live staggered leapfrog stepping."""
    n_grid = 11
    solution = scenarios.solve_diatomic_orbitals(
        separation=4.2, n_grid=n_grid, length=22.0, mass=1.6, charge=0.62, radius=0.55,
        max_iter=35, tol=1e-5,
    )
    assert solution.max_residual < 1e-4
    assert solution.sigma_1s_g.energy < solution.sigma_1s_u.energy
    assert solution.pi_2p_u12.energy < solution.pi_2p_u32.energy
    assert solution.pi_2p_u32.energy < solution.pi_2p_g32.energy
    assert (solution.pi_2p_u32.j_max - 1.5).abs() < 0.08
    assert (solution.pi_2p_g32.j_max - 1.5).abs() < 0.08

    # Check exact positive-energy Dirac eigenvalue equation G(u) + E * (charge_plane * u) == 0 and staggered leapfrog evolution.
    mode = solution.pi_2p_u32.top_mode                                        # Electron+[V]
    energy = solution.pi_2p_u32.energy                                        # [] Scalar+
    eigen_residual = (
        core.compactified_generator(mode, 1.6, solution.potential, solution.cubical, solution.lengths)
        + energy * (core.charge_plane * mode)
    )                                                                         # Electron+[V]
    assert core.inner_product(eigen_residual, eigen_residual).square_root() < 1e-4

    _, leap_errors, leap_norms = scenarios.leapfrog_verification(
        mode, energy, 1.6, solution.potential, solution.cubical, solution.lengths,
        n_cycles=0.25, n_samples=5, substeps_per_sample=12,
    )                                                                         # [5], [5] Scalar+, [5] Scalar+
    assert leap_errors.max() < 1e-5
    assert leap_norms.max() < 1e-6


def test_adiabatic_sigma_g_avoided_crossing():
    """The two same-symmetry `|J_x| = 1/2` gerade branches (`2 sigma_g`, `3 sigma_g`) stay strictly
    separated across internuclear separation without an artificial level crossing."""
    separations = np.array([2.4, 4.4, 6.4])                                   # [3]
    mol_1sg, mol_1su, mol_piu12, mol_piu32, mol_2sigg, mol_3sigg, mol_pig = scenarios.separation_energy_sweep(
        separations, n_grid=11, length=22.0, mass=1.6, charge=0.62, radius=1.15, max_iter=35, tol=1e-5,
    )
    assert (mol_1sg < mol_1su).all()
    assert (mol_piu12 < mol_piu32).all()
    assert (mol_piu32 < mol_pig).all()
    assert (mol_2sigg < mol_3sigg).all()
    # Avoided crossing narrows at intermediate separation before widening again.
    gap = mol_3sigg - mol_2sigg                                               # [3] Scalar+
    assert gap[1] < gap[0] and gap[1] < gap[2]


def test_bivector_rgb_rendering_smoke():
    """An electron state as a volume and as the surface of its density, both in bivector RGB, come
    out as native-pixel RGB arrays without saving files."""
    cubical, lengths = scenarios.make_torus(7, 16.0)
    nuclei = core.mv(core.SpatialVector, [[-2, 0, 0], [2, 0, 0]]).dual()      # [2] Position-
    electron = core.localized_seed_block(nuclei, 1, cubical, lengths, seed=5)[0]   # Electron+[V]
    exposure, density_peak = render.per_mode_exposure([electron], core.rgb_phase_planes, cubical, 99.0)
    n_px = 48
    vol_img = render.render_state_panel(
        electron, core.rgb_phase_planes, cubical, lengths, nuclei, exposure, density_peak,
        panel_size=(n_px, n_px), surface_mode=False, camera_distance=9.0, half_angle=0.44,
        opacity=0.65, iso_fraction=0.25, azimuth=1.2, elevation=-0.3, nuclear_radius=0.35,
    )                                                                         # [n_px, n_px, 3]
    iso_img = render.render_state_panel(
        electron, core.rgb_phase_planes, cubical, lengths, nuclei, exposure, density_peak,
        panel_size=(n_px, n_px), surface_mode=True, camera_distance=9.0, half_angle=0.44,
        opacity=0.65, iso_fraction=0.25, azimuth=1.2, elevation=-0.3, nuclear_radius=0.35,
    )                                                                         # [n_px, n_px, 3]
    assert vol_img.shape == (n_px, n_px, 3) and vol_img.dtype == np.uint8 and vol_img.max() > 0
    assert iso_img.shape == (n_px, n_px, 3) and iso_img.dtype == np.uint8 and iso_img.max() > 0
