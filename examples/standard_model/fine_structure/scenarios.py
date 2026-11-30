"""This module defines the scenarios and entry point for relativistic hydrogen fine structure, anomalous Zeeman splitting, the Paschen–Back crossover, and live real-time spin-orbit precession.

Running `python -m examples.standard_model.fine_structure.scenarios` computes high-rapidity hydrogen fine structure and relativistic Breit Landé factors across `Z alpha in [0.15, 0.55]`, checks spin symmetry (`V = S`) in a three-dimensional Gaussian well, traces the eight-level `n = 2` Zeeman to Paschen–Back crossover with intermediate avoided crossings and spin-orbit decoupling, verifies fourth-order unitary midpoint stepping and beat frequencies against eigenvalue differences, and writes the animation and benchmark charts.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.fine_structure import core, numerical

# Shared animation pacing (40 ms / 25 fps forward-only).
frame_duration_ms = 40
n_animation_colours = 256

# Relativistic Dirac–Coulomb hydrogen parameters (high rapidity: Z*alpha = 0.30, scan up to 0.55).
electron_mass = 1.0
z_alpha_main = 0.30
z_alpha_scan = np.array([0.15, 0.25, 0.30, 0.35, 0.45, 0.55])                 # [6]
n_z_alpha_fine = 120
z_alpha_fine = np.linspace(0.12, 0.57, n_z_alpha_fine)                        # [n_z_alpha_fine]

# Zeeman -> intermediate avoided crossings -> strong-field Paschen–Back sweep range.
n_zeeman_points = 41
x_zeeman_max = 3.5
x_zeeman_grid = np.linspace(0.0, x_zeeman_max, n_zeeman_points)               # [n_zeeman_points]

# Weak Zeeman vs strong Paschen–Back fields for live real-time |2p_x, up> precession.
x_field_weak = 0.20
x_field_strong = 2.80
n_precession_frames = 75
n_spectrum_samples = 240
n_spectrum_cycles = 4.0

# 3D Gaussian well spin-symmetry sweep parameters (V = (1 - f) U, S = f U).
well_depth = 0.75
well_radius = 4.0
well_fractions = np.array([0.0, 0.25, 0.5, 0.75, 1.0])                        # [5]
well_radial_scale = 0.55
well_n_r = 18

# Spectral basis resolution, and the cubic grid about the nucleus on which the pictures read a state.
kappa_max_sweep = 2
kappa_max_crossover = 3
n_r_sweep = 20
n_r_crossover = 16
render_grid_n = 32
display_half = 27.0
animation_panel_size = (280, 280)
portrait_panel_size = (240, 240)


# --- math -----------------------------------------------------------------------------
def rapidity_sweep(
    z_alphas: np.ndarray,
    mass: float,
    kappa_max: int,
    n_r: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The coupling sweep computes relativistic `2P_{3/2} - 2P_{1/2}` fine-structure splittings and weak-field Breit Landé factors (`g_1s`, `g_2s`, `g_2p12`, `g_2p32`) across `z_alphas`."""
    n_pts = len(z_alphas)
    fs_num = np.empty(n_pts, dtype=np.float64)
    g_num = {key: np.empty(n_pts, dtype=np.float64) for key in ("g_1s", "g_2s", "g_2p12", "g_2p32")}
    for idx, za in enumerate(z_alphas):
        res = numerical.solve_coulomb_shells_and_g(float(za), mass, kappa_max, n_r)
        fs_num[idx] = res["e_2p32"] - res["e_2p12"]
        for key in g_num:
            g_num[key][idx] = res[key]
    return fs_num, g_num


def analytic_rapidity_curves(z_alphas: np.ndarray, mass: float) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Analytic benchmarks give the Sommerfeld splitting, the leading `(Z alpha)^4 / 32` asymptote, and the relativistic Breit–Margenau Landé `g_J` curves over `z_alphas`."""
    fs_exact = core.sommerfeld_energy(2, -2, z_alphas, mass) - core.sommerfeld_energy(2, +1, z_alphas, mass)
    fs_leading = mass * (z_alphas ** 4) / 32.0
    g_exact = {
        "g_1s": core.breit_lande_g(1, -1, z_alphas, mass),
        "g_2s": core.breit_lande_g(2, -1, z_alphas, mass),
        "g_2p12": core.breit_lande_g(2, +1, z_alphas, mass),
        "g_2p32": core.breit_lande_g(2, -2, z_alphas, mass),
    }
    return fs_exact, fs_leading, g_exact


def spin_density_sequence(
    evaluator: numerical.GridElectronEvaluator,
    coeffs_seq: np.ndarray,
) -> Iterator[tuple[core.Scalar, core.Scalar]]:
    """Each yielded pair holds typed `(rho_up, rho_dn)` scalar density volumes reconstructed from one frame of `coeffs_seq` (`[n_frames, ...]`)."""
    for idx in range(coeffs_seq.shape[0]):
        yield numerical.evaluate_spin_densities(evaluator, coeffs_seq[idx])


def main() -> None:
    from examples.standard_model.fine_structure import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    # High-rapidity Sommerfeld fine structure and relativistic Breit Landé g_J sweep.
    fs_num, g_num = rapidity_sweep(z_alpha_scan, electron_mass, kappa_max_sweep, n_r_sweep)
    fs_exact_fine, fs_lead_fine, g_exact_fine = analytic_rapidity_curves(z_alpha_fine, electron_mass)
    fs_exact_scan, _, g_exact_scan = analytic_rapidity_curves(z_alpha_scan, electron_mass)

    # Spin-symmetry null check in a 3D Gaussian well split between V = (1 - f) U and S = f U.
    well_p12, well_p32 = numerical.solve_spin_symmetry_sweep(
        well_fractions, well_depth, well_radius, electron_mass, well_n_r, well_radial_scale,
    )
    well_splitting = well_p32 - well_p12

    # Full eight-level n = 2 (2S_{1/2}, 2P_{1/2}, 2P_{3/2}) Zeeman -> Paschen–Back crossover at Z*alpha = 0.30.
    lam_main = 0.65 * electron_mass * z_alpha_main
    atom_odd = numerical.build_coulomb_atom(
        z_alpha_main, electron_mass, -1, kappa_max_crossover, n_r_crossover, lam_main,
    )
    atom_even = numerical.build_coulomb_atom(
        z_alpha_main, electron_mass, +1, kappa_max_sweep, n_r_crossover, lam_main,
    )
    delta_fs = float(
        core.sommerfeld_energy(2, -2, z_alpha_main, electron_mass)
        - core.sommerfeld_energy(2, +1, z_alpha_main, electron_mass)
    )
    mu_b = 0.5 / electron_mass
    b_fields = x_zeeman_grid * delta_fs / mu_b
    crossover = numerical.solve_zeeman_crossover(atom_odd, atom_even, b_fields)
    analytic_br = core.breit_rabi_2p(
        b_fields,
        float(crossover["e_2p12"]),
        float(crossover["e_2p32"]),
        float(crossover["g_12"]),
        float(crossover["g_32"]),
        float(crossover["g_off"]),
        electron_mass,
    )

    # Live real-time Dirac precession of |2p_x, up> in weak Zeeman vs strong Paschen–Back fields.
    electron_2px_up = numerical.prepare_2px_spin_up(atom_odd)
    b_weak = x_field_weak * delta_fs / mu_b
    b_strong = x_field_strong * delta_fs / mu_b
    t_fs_period = 2.0 * np.pi / delta_fs
    anim_times = np.linspace(0.0, t_fs_period, n_precession_frames, endpoint=False)
    weak_evo = numerical.evolve_precession(atom_odd, b_weak, electron_2px_up, anim_times)
    strong_evo = numerical.evolve_precession(atom_odd, b_strong, electron_2px_up, anim_times)

    # Direct unitary midpoint integration of d_t electron = G(B) electron over one relativistic Compton cycle and beat spectrum.
    midpoint_err, midpoint_norm, midpoint_energy = numerical.midpoint_verify(
        atom_odd, b_weak, electron_2px_up, duration=6.0, n_steps=120,
    )

    spec_times = np.linspace(0.0, n_spectrum_cycles * t_fs_period, n_spectrum_samples, endpoint=False)
    weak_long = numerical.evolve_precession(atom_odd, b_weak, electron_2px_up, spec_times)
    strong_long = numerical.evolve_precession(atom_odd, b_strong, electron_2px_up, spec_times)
    n_omega = 420
    omega_ratio = np.linspace(0.05, 7.2, n_omega)                             # [n_omega]
    omega_grid = omega_ratio * delta_fs                                       # [n_omega]
    psd_weak_sz = numerical.real_cosine_sine_spectrum(weak_long["sz2"], spec_times, omega_grid)
    psd_strong_xy = numerical.real_cosine_sine_spectrum(strong_long["xy_quad"], spec_times, omega_grid)

    # Exact eigenvalue beat frequencies interpolated at the weak and strong magnetic fields.
    exact_weak_beat = float(np.interp(x_field_weak, x_zeeman_grid, crossover["e_m_12_hi"] - crossover["e_m_12_lo"]) / delta_fs)
    exact_strong_beat = float(np.interp(x_field_strong, x_zeeman_grid, crossover["e_p_32"] - crossover["e_m_12_hi"]) / delta_fs)
    peak_weak_beat = float(omega_ratio[int(np.argmax(psd_weak_sz))])
    peak_strong_beat = float(omega_ratio[int(np.argmax(psd_strong_xy))])

    # Render live 3D animation (plots/fine_structure_zeeman.gif) and stationary 2P orbital portraits.
    evaluator = numerical.make_grid_evaluator(atom_odd, display_half, render_grid_n)
    cal_idx = np.linspace(0, n_precession_frames - 1, 8, dtype=int)
    cal_pairs = [
        numerical.evaluate_spin_densities(evaluator, weak_evo["coeffs"][i]) for i in cal_idx
    ] + [
        numerical.evaluate_spin_densities(evaluator, strong_evo["coeffs"][i]) for i in cal_idx
    ]
    rho_scale = render.calibrate_density_scale(cal_pairs, 98.5)
    frames = render.zeeman_precession_frames(
        spin_density_sequence(evaluator, weak_evo["coeffs"]),
        spin_density_sequence(evaluator, strong_evo["coeffs"]),
        rho_scale, animation_panel_size, display_half,
    )
    save_animation(frames, "fine_structure_zeeman", SMOOTH_DURATION_MS, colors=n_animation_colours)

    s_2p12_p12, s_2p32_p12, s_2p32_p32 = numerical.stationary_2p_portraits(atom_odd)
    portraits = render.orbital_portraits_image(
        (
            numerical.evaluate_spin_densities(evaluator, s_2p12_p12),
            numerical.evaluate_spin_densities(evaluator, s_2p32_p12),
            numerical.evaluate_spin_densities(evaluator, s_2p32_p32),
        ),
        portrait_panel_size, display_half,
    )
    render.save_native_rgb(portraits, "fine_structure_orbitals")

    # Render shared-style physics benchmark and scaling charts.
    phys_fig = render.physics_tests_figure(
        x_zeeman_grid, crossover, analytic_br,
        z_alpha_scan, g_num, g_exact_fine, z_alpha_fine,
        anim_times / t_fs_period, weak_evo, strong_evo,
    )
    save_figure(phys_fig, "fine_structure_physics_tests")
    render.close_figure(phys_fig)

    scale_fig = render.scaling_and_symmetry_figure(
        z_alpha_scan, fs_num, z_alpha_fine, fs_exact_fine, fs_lead_fine,
        well_fractions, well_splitting,
        omega_ratio, psd_weak_sz, psd_strong_xy, exact_weak_beat, exact_strong_beat,
    )
    save_figure(scale_fig, "fine_structure_scaling")
    render.close_figure(scale_fig)

    # checks
    assert np.max(np.abs(fs_num - fs_exact_scan) / fs_exact_scan) < 2e-4
    for key in ("g_1s", "g_2s", "g_2p12", "g_2p32"):
        assert np.max(np.abs(g_num[key] - g_exact_scan[key])) < 6e-3
    # Spin-symmetry null crossing: positive at f = 0, zero at f = 0.5, negative at f = 1.
    assert well_splitting[0] > 0.015
    assert abs(well_splitting[2]) < 1e-8
    assert well_splitting[-1] < -0.025
    # Adiabatic overlap continuation stays near unity across every step.
    assert float(crossover["min_step_overlap"]) > 0.995
    # Zero-field 2S_{1/2} = 2P_{1/2} Dirac degeneracy holds, while 2S_{1/2} crosses 2P at finite B.
    assert abs(float(crossover["e_2s_p12"][0] - crossover["e_2p12"])) / delta_fs < 0.01
    assert crossover["e_2s_p12"][-1] > crossover["e_p_12_lo"][-1]
    # Avoided crossing minimum gap on m_j = -1/2 matches relativistic Breit–Rabi.
    gap_num = (crossover["e_m_12_hi"] - crossover["e_m_12_lo"]) / delta_fs
    gap_an = (analytic_br["m_12_hi"] - analytic_br["m_12_lo"]) / delta_fs
    assert abs(float(gap_num.min()) - float(gap_an.min())) < 0.01
    assert 0.90 < float(gap_num.min()) < 0.96
    # Strong-field spin-orbit decoupling on m_j = -1/2 branches.
    assert crossover["lz_m_12_hi"][-1] < -0.92 and crossover["sz2_m_12_hi"][-1] > 0.90
    assert abs(crossover["lz_m_12_lo"][-1]) < 0.08 and crossover["sz2_m_12_lo"][-1] < -0.90
    # Live precession regime contrast, exact beat frequencies, and unitary midpoint accuracy.
    assert float(weak_evo["sz2"].min()) < 0.10 and float(strong_evo["sz2"].min()) > 0.86
    assert abs(peak_weak_beat - exact_weak_beat) < 0.08
    assert abs(peak_strong_beat - exact_strong_beat) < 0.08
    assert midpoint_err < 1e-6 and midpoint_norm < 1e-12 and midpoint_energy < 1e-12
    assert np.max(np.abs(weak_evo["norm"] - 1.0)) < 1e-10
    assert np.max(np.abs(strong_evo["norm"] - 1.0)) < 1e-10


if __name__ == "__main__":
    main()
