"""Scene data, magnetized two-torus benchmark parameters, measured mass and mixing ratios, and
entry points build the 3D magnetized two-torus zero-mode figure, the relativistic
three-generation propagation and CKM flavour oscillation animation on the cells of a periodic
ring, and the four-panel physics verification chart."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.three_generations import core, numerical
from examples.util import staggered
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

# Cubical two-torus parameters for the Atiyah-Singer index and Kaluza-Klein Landau gap scan.
n_torus_axis = 12
flux_quanta = (1, 2, 3, 4)
n_index_modes = 8
n_quadrature_grid = 48
n_theta_terms = 8
theta_shifts = np.arange(-n_theta_terms, n_theta_terms + 1, dtype=float)      # [2 * n_theta_terms + 1]

# Shared tilted two-torus modulus tau = tau_r + tau_i * de and flux counts (M_L, M_R, M_H) = (3, 3, -6).
m_left, m_right, m_higgs = 3, 3, 6
tau_r_benchmark = 0.20
tau_i_benchmark = 2.61974
quad_zeta_left = (0.12, 0.21)
quad_zeta_right = (-0.19, 0.07)

# Charged-lepton benchmark on the shared torus: single Higgs mode k = 0 and one Wilson-line shift.
lepton_dz1 = 0.0
lepton_dz2 = 0.161872
lepton_higgs_weights = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

# Up-quark and down-quark Wilson-line shifts and unit-normalized real 4-mode Higgs VEV directions on the same torus.
up_dz1 = -0.371947
up_dz2 = -0.019428
down_dz1 = 0.660320
down_dz2 = -0.270171
up_higgs_weights = np.array([0.901185, 0.424024, 0.012550, 0.0, 0.0, 0.088948])
down_higgs_weights = np.array([0.763587, -0.051080, -0.000875, 0.0, 0.0, -0.643681])

# Torus aspect-ratio sweep illustrating exponential mass suppression over five decades from O(1) geometry.
n_tau_sweep = 41
tau_i_sweep = np.linspace(0.5, 3.0, n_tau_sweep)                              # [n_tau_sweep]

# Empirical PDG 2024 charged-lepton mass ratios, running quark mass ratios at M_Z, CKM magnitudes, and J_CP.
pdg_lepton_ratios = np.array([2.87585e-4, 5.94635e-2])
pdg_up_ratios = np.array([7.40e-6, 3.61e-3])
pdg_down_ratios = np.array([9.37e-4, 1.88e-2])
pdg_ckm_abs = np.array([
    [0.97435, 0.22501, 0.00373],
    [0.22487, 0.97349, 0.04183],
    [0.00858, 0.04111, 0.99912],
])
pdg_ckm_key = np.array([0.2243, 0.0408, 0.00382])
pdg_jarlskog = 3.12e-5

# 3D torus surface render resolution (major and minor cycles) on the benchmark torus aspect ratio.
n_torus_major = 96
n_torus_minor = 64
torus_vis_tau_i = tau_i_benchmark
torus_quad_tau_i = 1.45
torus_vis_zeta_left = (0.0, 0.0)
torus_vis_zeta_right = (0.0, -lepton_dz2)

# Live 1+1D relativistic Dirac fermion parameters: torus Yukawa spectrum at tau_i = 0.70 scaled to m_3 = 5.0.
fermion_torus_tau_i = 0.70
fermion_mass_scale = 5.0
n_ring_sites = 256
ring_domain = 32.0
launch_x = -12.2
mass_width = 1.35
flavour_width = 1.95
launch_momentum = 2.6
step_dt = 0.042
n_substeps = 5
n_frames = 96
frame_dt = step_dt * n_substeps
frame_duration_ms = 40
n_animation_colours = 240


# --- plumbing -------------------------------------------------------------------------
def torus_grid(n_major: int, n_minor: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniform periodic coordinate grids `(x1, x2)` cover the unit square on `[n_major, n_minor]`
    samples."""
    axis_1 = np.arange(n_major, dtype=float) / n_major
    axis_2 = np.arange(n_minor, dtype=float) / n_minor
    return np.broadcast_arrays(axis_1[:, None], axis_2[None, :])


def fermion_ring(n_sites: int, domain: float) -> tuple[Cubical, tuple[np.ndarray, ...], float]:
    """A closed periodic ring of `n_sites` vertices and as many edges (`Cubical.torus((n_sites,))`)
    across `domain`, the place of the middle of each of its vertices and edges measured from the
    ring's middle (`[n_sites]` for each grade), and the spacing of its vertices."""
    ring = Cubical.torus((n_sites,))
    spacing = domain / n_sites
    sites = ring.coordinates[:, 0]                                            # [n_sites]
    places = []
    for anchors, corners in zip(ring.anchors, ring.elements):
        # An edge reaches one step from its anchor to its far corner, and a vertex none.
        spans = (sites[corners[:, -1]] - sites[anchors]) % n_sites
        places.append((sites[anchors] + 0.5 * spans - n_sites // 2) * spacing)
    return ring, tuple(places), spacing


def packet_profiles(
    places: tuple[np.ndarray, ...],
    center: float,
    sigma_mass: float,
    sigma_flavour: float,
    momentum: float,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Gaussian mass-eigenstate and weak-flavour envelopes together with wrapped carrier phase
    angles at the middle of every cell (`[N[k]]` for each grade `k` of `places`) define packets
    centred at `center` with spatial momentum `momentum`."""
    displacements = tuple(place - center for place in places)
    mass_envelopes = tuple(np.exp(-0.5 * (displacement / sigma_mass) ** 2) for displacement in displacements)
    flavour_envelopes = tuple(np.exp(-0.5 * (displacement / sigma_flavour) ** 2) for displacement in displacements)
    carrier_angles = tuple((momentum * displacement + np.pi) % (2.0 * np.pi) - np.pi for displacement in displacements)
    return mass_envelopes, flavour_envelopes, carrier_angles


# --- math -----------------------------------------------------------------------------
def index_scan(
    n_axis: int,
    fluxes: tuple[int, ...],
    n_modes: int,
) -> list[tuple[int, core.Scalar, core.Scalar]]:
    """Evaluating the cubical torus spectrum across `fluxes` collects the lowest eigenvalues and
    chiralities of a chiral fermion on a unit cubical torus of `n_axis` vertices a side."""
    cubical = Cubical.torus((n_axis, n_axis))
    results = []
    for n_flux in fluxes:
        eigenvalues, chiralities, _ = core.torus_spectrum(cubical, n_flux, n_modes)
        results.append((n_flux, eigenvalues, chiralities))
    return results


def hierarchy_sweep(
    tau_i_values: np.ndarray,
    dz2: float,
    tau_r: float,
    shifts: np.ndarray,
) -> core.Scalar:
    """Sweeping torus aspect ratios `tau_i_values` computes normalized generation mass ratios
    `(m_1 / m_3, m_2 / m_3)` (`[..., 2] Scalar+`) for the single Higgs mode `k = 0`."""
    rows = []
    for tau_i in tau_i_values:
        tensor = core.analytic_yukawa_tensor(m_left, m_right, 0.0, dz2, tau_r, float(tau_i), shifts)
        yukawa = (tensor * lepton_higgs_weights).sum(axis=-1)                 # [3, 3] Phase+
        _, sigmas, _ = numerical.phase_svd(yukawa)                            # [3] Scalar+
        rows.append(sigmas[:2] / sigmas[2])
    return stack(rows)


def standard_model_benchmark(
    shifts: np.ndarray,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Phase, core.Scalar]:
    """Evaluating the shared tilted two-torus yields charged-lepton (`[2] Scalar+`), up-quark
    (`[2] Scalar+`), and down-quark (`[2] Scalar+`) mass ratios, the `de`-unitary CKM matrix
    (`[3, 3] Phase+`), and the Jarlskog CP invariant (`[] Scalar+`)."""
    tensor_lepton = core.analytic_yukawa_tensor(
        m_left, m_right, lepton_dz1, lepton_dz2, tau_r_benchmark, tau_i_benchmark, shifts,
    )
    tensor_up = core.analytic_yukawa_tensor(
        m_left, m_right, up_dz1, up_dz2, tau_r_benchmark, tau_i_benchmark, shifts,
    )
    tensor_down = core.analytic_yukawa_tensor(
        m_left, m_right, down_dz1, down_dz2, tau_r_benchmark, tau_i_benchmark, shifts,
    )
    yukawa_lepton = (tensor_lepton * lepton_higgs_weights).sum(axis=-1)       # [3, 3] Phase+
    yukawa_up = (tensor_up * up_higgs_weights).sum(axis=-1)                   # [3, 3] Phase+
    yukawa_down = (tensor_down * down_higgs_weights).sum(axis=-1)             # [3, 3] Phase+
    _, masses_lepton, _ = numerical.phase_svd(yukawa_lepton)                  # [3] Scalar+
    masses_up, masses_down, v_ckm, jarlskog = core.ckm_and_masses(yukawa_up, yukawa_down)
    return (
        masses_lepton[:2] / masses_lepton[2],
        masses_up[:2] / masses_up[2],
        masses_down[:2] / masses_down[2],
        v_ckm,
        jarlskog,
    )


def generation_masses_from_torus(tau_i: float, mass_scale: float, shifts: np.ndarray) -> core.Scalar:
    """Three hierarchical generation masses (`[3] Scalar+`) follow from the magnetized two-torus
    overlap matrix at aspect ratio `tau_i`, scaled so the third generation equals `mass_scale`."""
    tensor = core.analytic_yukawa_tensor(m_left, m_right, 0.0, lepton_dz2, 0.0, tau_i, shifts)
    yukawa = (tensor * lepton_higgs_weights).sum(axis=-1)                     # [3, 3] Phase+
    _, sigmas, _ = numerical.phase_svd(yukawa)                                # [3] Scalar+
    return mass_scale * (sigmas / sigmas[2])


def main() -> None:
    """Runs the cubical two-torus flux-spectrum scan, verifies zero-mode quadrature against the
    Jacobi theta overlap formula, evaluates the shared-torus mass and quark-mixing benchmark,
    renders the 3D magnetized two-torus figure, streams the relativistic three-generation
    propagation and CKM flavour oscillation animation, draws the four-panel verification chart,
    and checks all mathematical and physical invariants."""
    from examples.standard_model.three_generations import render
    from examples.util.animation import save_animation, save_figure

    # Cubical two-torus Atiyah-Singer index across positive fluxes and opposite sign M = -3.
    index_results = index_scan(n_torus_axis, flux_quanta, n_index_modes)
    index_levels = stack([eigenvalues / (2 * np.pi * n_flux) for n_flux, eigenvalues, _ in index_results])  # [4, n_index_modes] Scalar+
    save_figure(render.levels_figure(np.array(flux_quanta), index_levels), "three_generations_levels")
    eigenvalues_neg3, chiralities_neg3, _ = core.torus_spectrum(
        Cubical.torus((n_torus_axis, n_torus_axis)), -3, n_index_modes,
    )

    # Exact tilted-torus zero modes: orthonormality, quasi-periodicity, and quadrature vs analytic overlaps.
    x1_quad, x2_quad = torus_grid(n_quadrature_grid, n_quadrature_grid)
    quad_zeta_higgs = (
        (m_left * quad_zeta_left[0] + m_right * quad_zeta_right[0]) / m_higgs,
        (m_left * quad_zeta_left[1] + m_right * quad_zeta_right[1]) / m_higgs,
    )
    left_quad = core.torus_zero_mode_basis(
        m_left, x1_quad, x2_quad, quad_zeta_left[0], quad_zeta_left[1],
        tau_r_benchmark, torus_quad_tau_i, theta_shifts,
    )
    right_quad = core.torus_zero_mode_basis(
        m_right, x1_quad, x2_quad, quad_zeta_right[0], quad_zeta_right[1],
        tau_r_benchmark, torus_quad_tau_i, theta_shifts,
    )
    higgs_quad = core.torus_zero_mode_basis(
        m_higgs, x1_quad, x2_quad, quad_zeta_higgs[0], quad_zeta_higgs[1],
        tau_r_benchmark, torus_quad_tau_i, theta_shifts,
    )
    yukawa_quadrature = core.quadrature_yukawa_tensor(
        left_quad, right_quad, higgs_quad, torus_quad_tau_i,
    )                                                                         # [3, 3, 6] Phase+
    yukawa_analytic = core.analytic_yukawa_tensor(
        m_left, m_right, quad_zeta_left[0] - quad_zeta_right[0], quad_zeta_left[1] - quad_zeta_right[1],
        tau_r_benchmark, torus_quad_tau_i, theta_shifts,
    )                                                                         # [3, 3, 6] Phase+

    # 3D magnetized two-torus zero-mode render (3 localized generation bands + localized Higgs peak).
    x1_surface, x2_surface = torus_grid(n_torus_major, n_torus_minor)
    vis_zeta_higgs = (
        (m_left * torus_vis_zeta_left[0] + m_right * torus_vis_zeta_right[0]) / m_higgs,
        (m_left * torus_vis_zeta_left[1] + m_right * torus_vis_zeta_right[1]) / m_higgs,
    )
    left_surface = core.torus_zero_mode_basis(
        m_left, x1_surface, x2_surface, torus_vis_zeta_left[0], torus_vis_zeta_left[1],
        0.0, torus_vis_tau_i, theta_shifts,
    )                                                                         # [3, n_torus_major, n_torus_minor] Phase+
    higgs_surface = core.torus_zero_mode(
        m_higgs, 0, x1_surface, x2_surface, vis_zeta_higgs[0], vis_zeta_higgs[1],
        0.0, torus_vis_tau_i, theta_shifts,
    )                                                                         # [n_torus_major, n_torus_minor] Phase+
    save_figure(
        render.torus_modes_figure(left_surface, higgs_surface),
        "three_generations_torus",
    )

    # Exponential hierarchy sweep and shared tilted-torus Standard Model mass and CKM benchmark.
    sweep_ratios = hierarchy_sweep(tau_i_sweep, lepton_dz2, tau_r_benchmark, theta_shifts)
    lepton_ratios, up_ratios, down_ratios, v_ckm, jarlskog = standard_model_benchmark(theta_shifts)

    # Live 1+1D relativistic three-generation fermion propagation and CKM flavour oscillation on the ring's cells.
    ring, places, spacing = fermion_ring(n_ring_sites, ring_domain)
    positions = places[0]                                                     # [n_ring_sites]
    mass_envelopes, flavour_envelopes, carrier_angles = packet_profiles(
        places, launch_x, mass_width, flavour_width, launch_momentum,
    )
    generation_masses = generation_masses_from_torus(fermion_torus_tau_i, fermion_mass_scale, theta_shifts)
    initial_mass = core.generation_packets(
        ring, mass_envelopes, carrier_angles, spacing, launch_momentum, generation_masses,
    )
    initial_flavour = core.weak_flavour_fermion(
        ring, flavour_envelopes, carrier_angles, spacing, launch_momentum, generation_masses[0], v_ckm,
    )
    fermion_history = []

    def recorded_fermions() -> Iterator[tuple[MultiChain, MultiChain]]:
        for state in core.evolve_three_generations(
            ring, initial_mass, initial_flavour, generation_masses, spacing,
            step_dt, n_substeps, n_frames,
        ):
            fermion_history.append(state)
            yield state

    save_animation(
        render.propagation_frames(ring, positions, v_ckm, launch_x, frame_dt, recorded_fermions()),
        "three_generations_propagation",
        frame_duration_ms,
        colors=n_animation_colours,
    )

    # Four-panel physics verification chart.
    save_figure(
        render.physics_tests_figure(
            index_results,
            tau_i_sweep, sweep_ratios, tau_i_benchmark,
            lepton_ratios, up_ratios, down_ratios,
            pdg_lepton_ratios, pdg_up_ratios, pdg_down_ratios,
            v_ckm, jarlskog, pdg_ckm_abs, pdg_jarlskog,
        ),
        "three_generations_physics_tests",
    )

    # checks
    # Cubical Atiyah-Singer index: exactly |M| near-zero chiral modes separated by the 2|B| Landau gap.
    for n_flux, eigenvalues, chiralities in index_results:
        magnetic_field = 2.0 * np.pi * n_flux
        assert (eigenvalues[:n_flux] / magnetic_field < 0.05).all()
        assert (chiralities[:n_flux] > 0.95).all()
        assert eigenvalues[n_flux] / magnetic_field > 1.50
    magnetic_field_3 = 2.0 * np.pi * 3
    assert (eigenvalues_neg3[:3] / magnetic_field_3 < 0.05).all()
    assert (chiralities_neg3[:3] < -0.95).all()
    assert eigenvalues_neg3[3] / magnetic_field_3 > 1.50

    # Exact zero-mode orthonormality, quasi-periodicity, and quadrature agreement with Jacobi theta formula.
    gram = (
        left_quad.reverse()[:, None, :, :] * left_quad[None, :, :, :]
    ).sum(axis=(-2, -1)) * (torus_quad_tau_i / (n_quadrature_grid ** 2))      # [3, 3] Phase+
    gram_error = (gram - np.eye(m_left) * core.mv.scalar()).scalar_norm_squared().max().square_root()
    assert gram_error < 1e-13
    left_shift_1 = core.torus_zero_mode(
        m_left, 1, x1_quad + 1.0, x2_quad, quad_zeta_left[0], quad_zeta_left[1],
        tau_r_benchmark, torus_quad_tau_i, theta_shifts,
    )
    left_shift_2 = core.torus_zero_mode(
        m_left, 1, x1_quad, x2_quad + 1.0, quad_zeta_left[0], quad_zeta_left[1],
        tau_r_benchmark, torus_quad_tau_i, theta_shifts,
    )
    angle_1 = (np.pi * m_left * (x2_quad + quad_zeta_left[1]) + np.pi) % (2.0 * np.pi) - np.pi
    angle_2 = (-np.pi * m_left * (x1_quad + quad_zeta_left[0]) + np.pi) % (2.0 * np.pi) - np.pi
    assert (left_shift_1 - (angle_1 * core.mv.de).exp() * left_quad[1]).scalar_norm_squared().max().square_root() < 1e-13
    assert (left_shift_2 - (angle_2 * core.mv.de).exp() * left_quad[1]).scalar_norm_squared().max().square_root() < 1e-13
    assert (yukawa_quadrature - yukawa_analytic).scalar_norm_squared().max().square_root() < 1e-12

    # Shared tilted-torus benchmark matches PDG lepton/quark ratios, CKM unitarity, and Jarlskog invariant.
    assert ((lepton_ratios / pdg_lepton_ratios - 1).abs() < 0.01).all()
    assert ((up_ratios / pdg_up_ratios - 1).abs() < 0.02).all()
    assert ((down_ratios / pdg_down_ratios - 1).abs() < 0.02).all()
    unitarity = (v_ckm.reverse()[:, :, None] * v_ckm[:, None, :]).sum(axis=0)  # [3, 3] Phase+
    assert (unitarity - np.eye(3) * core.mv.scalar()).scalar_norm_squared().max().square_root() < 1e-13
    v_magnitudes = v_ckm.scalar_norm_squared().square_root()                  # [3, 3] Scalar+
    assert (v_magnitudes[0, 1] - pdg_ckm_key[0]).abs() < 0.005
    assert (v_magnitudes[1, 2] - pdg_ckm_key[1]).abs() < 0.005
    assert (v_magnitudes[0, 2] - pdg_ckm_key[2]).abs() < 0.001
    assert (jarlskog - pdg_jarlskog).abs() / pdg_jarlskog < 0.02

    # Turning off torus tilt and Wilson-line phase eliminates CP violation identically.
    yukawa_up_untilted = (
        core.analytic_yukawa_tensor(m_left, m_right, 0.0, up_dz2, 0.0, tau_i_benchmark, theta_shifts)
        * up_higgs_weights
    ).sum(axis=-1)
    yukawa_down_untilted = (
        core.analytic_yukawa_tensor(m_left, m_right, 0.0, down_dz2, 0.0, tau_i_benchmark, theta_shifts)
        * down_higgs_weights
    ).sum(axis=-1)
    _, _, _, jarlskog_untilted = core.ckm_and_masses(yukawa_up_untilted, yukawa_down_untilted)
    assert jarlskog_untilted < 1e-14

    # The packets keep their weight on the cells, separate by mass, and the mixed quark oscillates between flavours.
    final_mass, _ = fermion_history[-1]
    final_weights = (core.cell_duality(final_mass) & final_mass).select[0] * spacing   # [3] FermionScalar+
    assert ((final_weights - 1).abs() < 5e-3).all()
    final_at_vertices = staggered.colocated(final_mass, ring, core.ring_axes, core.fmv.t)   # [3] Fermion+[V]
    final_densities = core.dirac_adjoint(final_at_vertices).scalar_product(final_at_vertices)   # [3] FermionScalar+[V]
    final_centers = (final_densities.batch() * positions).sum(axis=-1) * spacing / final_weights   # [3] FermionScalar+
    assert final_centers[0] > final_centers[1] + 2.0
    assert final_centers[1] > final_centers[2] + 3.0
    flavour_history = MultiChain(*(
        stack([flavour[grade] for _, flavour in fermion_history]) for grade in range(ring.n_dim + 1)
    ))                                                                        # [n_frames, 3] MultiChain(CellFermion+)
    strange_probabilities = (
        core.flavour_densities(flavour_history, v_ckm, ring)[:, 1].sites.sum() * spacing
    )                                                                         # [n_frames] FermionScalar+
    assert strange_probabilities[0] < 1e-14
    assert strange_probabilities.max() > 0.14


if __name__ == "__main__":
    main()
