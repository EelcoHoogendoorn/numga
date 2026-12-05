"""This module defines scene parameters, domain-wall spectral checks, live two-dimensional chiral
weak-link scattering, a split-fermion Yukawa hierarchy scan, and the entry point producing the
animation, extra-dimensional profile figure, and four-panel verification chart."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.domain_wall import core
from numga import stack

# Test 1: Brillouin-zone dispersion and Nielsen-Ninomiya doubler elimination on a Shamir slab.
n_disp_slab = 12
n_wavenumbers = 65
disp_wavenumbers = np.linspace(-np.pi, np.pi, n_wavenumbers)
disp_bulk_mass = 0.55
wilson_s = 1.0

# Test 2: Exponential chiral protection m_res(L_s) across increasing slab thicknesses.
chiral_slab_lengths = (4, 6, 8, 10, 12, 16, 20)
m_res_bulk_mass = 0.50

# Test 3: Live 2D (x, s) gauge-covariant simplicial weak W_L scattering across a Shamir slab.
n_slab_x = 96
n_slab_s = 14
live_bulk_mass = 0.45
launch_left_x = 20.0
launch_right_x = 76.0
packet_width_x = 5.5
barrier_center_x = 48.0
barrier_width_x = 5.5
barrier_total_angle = 0.5 * np.pi
barrier_wall_cutoff = 0.5 * n_slab_s - 0.5
barrier_wall_taper = 1.1
step_dt = 0.20
n_substeps = 3
n_frames = 84
frame_dt = step_dt * n_substeps
frame_duration_ms = 40
n_animation_colours = 240

# Test 4: Arkani-Hamed-Schmaltz split-fermion kinks on an extra-dimensional interval.
n_split_sites = 44
split_kink_mass = 0.50
split_kink_width = 0.80
split_profile_sep = 8.0
split_separations = np.arange(0.0, 20.5, 2.0)

# Empirical PDG 2024 charged-lepton mass ratios (m_e / m_tau, m_mu / m_tau) for split-fermion scale reference.
pdg_lepton_ratios = np.array([2.87585e-4, 5.94635e-2])


# --- math -----------------------------------------------------------------------------
def dispersion_comparison(
    n_s: int,
    wavenumbers: np.ndarray,
    bulk_mass: float,
    r_s: float,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """The returned six-tuple holds energies, chiralities, and mean extra-dimensional positions
    across `wavenumbers` for `r_x = 0` and `r_x = 1` on a domain-wall slab of thickness `n_s`."""
    interval = core.interval_domain(n_s)
    naive_e, naive_chi, naive_s = core.dispersion_bands(interval, wavenumbers, bulk_mass, 0.0, r_s)
    wilson_e, wilson_chi, wilson_s_pos = core.dispersion_bands(interval, wavenumbers, bulk_mass, 1.0, r_s)
    return naive_e, naive_chi, naive_s, wilson_e, wilson_chi, wilson_s_pos


def main() -> None:
    """Runs the zone-edge dispersion comparison, exponential `m_res(L_s)` protection scan,
    split-fermion hierarchy scan, `4+1D` chirality algebraic check, and live `2D` `(x, s)`
    simplicial weak `W_L` scattering simulation, saving the animation, wall and kink profile
    figure, and four-panel verification chart while checking all physical invariants."""
    from examples.standard_model.domain_wall import render
    from examples.util.animation import save_animation, save_figure

    # 1. Brillouin-zone dispersion comparing r_x = 0 doubler against Kaplan-Shamir r_x = 1.
    naive_e, naive_chi, naive_s, wilson_e, wilson_chi, wilson_s_pos = dispersion_comparison(
        n_disp_slab, disp_wavenumbers, disp_bulk_mass, wilson_s,
    )

    # 2. Exponential chiral protection m_res(L_s) across L_s = 4 .. 20.
    m_res_vals, overlap_vals = core.residual_mass_scan(
        chiral_slab_lengths, m_res_bulk_mass, wilson_s,
    )

    # 3. Static wall profiles on the live slab and split-fermion kink profiles across separations.
    _, slab_left_mode, slab_right_mode, _ = core.shamir_wall_modes(
        core.interval_domain(n_slab_s), live_bulk_mass, wilson_s,
    )
    split_interval = core.interval_domain(n_split_sites)
    split_center = 0.5 * (n_split_sites - 1)
    s_left_kink = split_center - 0.5 * split_profile_sep
    s_right_kink = split_center + 0.5 * split_profile_sep
    split_left_mode, split_right_mode, _ = core.split_fermion_modes(
        split_interval, s_left_kink, s_right_kink, split_kink_mass, split_kink_width, wilson_s,
    )
    split_yukawas = core.split_fermion_scan(
        split_interval, split_separations, split_kink_mass, split_kink_width, wilson_s,
    )
    save_figure(
        render.profiles_figure(
            slab_left_mode, slab_right_mode, live_bulk_mass,
            split_left_mode, split_right_mode, s_left_kink, s_right_kink,
            split_kink_mass, split_kink_width,
        ),
        "domain_wall_profiles",
    )

    # 4. Live 2D (x, s) gauge-covariant simplicial weak W_L scattering animation.
    slab = core.slab_domain(n_slab_x, n_slab_s)
    barrier_angles = core.weak_link_profile(
        n_slab_x, n_slab_s, barrier_center_x, barrier_width_x,
        barrier_total_angle, barrier_wall_cutoff, barrier_wall_taper,
    )
    weak_links = core.weak_link_rotors(
        n_slab_x, n_slab_s, barrier_center_x, barrier_width_x,
        barrier_total_angle, barrier_wall_cutoff, barrier_wall_taper,
    )
    initial_fermion = core.initial_wall_packets(
        slab, live_bulk_mass, launch_left_x, launch_right_x, packet_width_x,
    )
    history: list[core.Fermion] = []

    def recorded_states() -> Iterator[core.Fermion]:
        for fermion in core.evolve_domain_wall(
            slab, initial_fermion, weak_links, live_bulk_mass, 1.0, wilson_s,
            step_dt, n_substeps, n_frames,
        ):
            history.append(fermion)
            yield fermion

    save_animation(
        render.chirality_frames(n_slab_x, n_slab_s, barrier_angles, recorded_states()),
        "domain_wall_chirality",
        frame_duration_ms,
        colors=n_animation_colours,
    )

    # Read time-series weak conversion probabilities directly from the recorded live states.
    frame_times = np.arange(n_frames, dtype=float) * frame_dt
    obs_list = [core.slab_observables(st, slab) for st in history]
    u_probs = stack([obs[0] for obs in obs_list])                             # [n_frames, 2] Scalar+
    d_probs = stack([obs[1] for obs in obs_list])                             # [n_frames, 2] Scalar+
    final_chirality = obs_list[-1][2]                                         # [2] Scalar+
    final_mean_s = obs_list[-1][3]                                            # [2] Scalar+

    # 5. Four-panel physics verification chart.
    save_figure(
        render.physics_tests_figure(
            disp_wavenumbers, naive_e, naive_chi, naive_s, wilson_e, wilson_chi, wilson_s_pos,
            chiral_slab_lengths, m_res_vals, overlap_vals, m_res_bulk_mass,
            frame_times, u_probs[:, 0], u_probs[:, 1],
            split_separations, split_yukawas, split_kink_mass, pdg_lepton_ratios,
        ),
        "domain_wall_physics_tests",
    )

    # 6. 4+1D real Weyl chirality algebraic check in Algebra("x+y+z+t-s+a+").
    err_5d = core.verify_5d_chirality_algebra()

    # checks
    # Test 1: Naive r_x = 0 leaves a near-zero doubler at k_x = pi, whereas Kaplan-Shamir r_x = 1 gaps it above 1.4.
    assert naive_e[-1].abs().min() < 1e-3
    assert wilson_e[-1].abs().min() > 1.40
    # At k_x = 0, both walls host a single gapless chiral mode (|E| < 1e-3).
    mid_k = n_wavenumbers // 2
    assert wilson_e[mid_k].abs().min() < 1e-3

    # Test 2: Residual chiral-mixing mass matches the analytic transfer-matrix law M (2 - M) (1 - M)^{L_s}.
    analytic_mres = (
        m_res_bulk_mass * (2.0 - m_res_bulk_mass)
        * (1.0 - m_res_bulk_mass) ** np.asarray(chiral_slab_lengths, dtype=float)
    )
    assert ((m_res_vals / analytic_mres - 1).abs() < 0.02).all()
    assert m_res_vals[-1] < 1e-6

    # Test 3: Live 2D W_L scattering conserves norm, converts d_L -> u_L (> 0.99), leaves d_R untouched (< 1e-3),
    # keeps both packets tightly bound to their opposite walls, and preserves pure opposite chiralities.
    total_norms = u_probs[-1] + d_probs[-1]                                   # [2] Scalar+
    assert ((total_norms - 1).abs() < 1e-5).all()
    assert u_probs[-1, 0] > 0.995
    assert u_probs[-1, 1] < 1e-3
    assert final_chirality[0] > 0.99
    assert final_chirality[1] < -0.99
    assert final_mean_s[0] < 1.0
    assert final_mean_s[1] > n_slab_s - 2.0

    # Test 4: Split-fermion kinks suppress effective Yukawa coupling exponentially over 4+ decades.
    assert split_yukawas[0] > 0.90
    assert split_yukawas[-1] < 5e-5
    assert (split_yukawas[1:] < split_yukawas[:-1]).all()

    # 4+1D real Weyl chirality check: all six algebraic residuals vanish to machine precision.
    for residual in err_5d:
        assert residual < 1e-13


if __name__ == "__main__":
    main()
