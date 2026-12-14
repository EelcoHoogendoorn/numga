"""Planar (`24 x 24`) Maxwell–Dirac self-field scenarios and notebook scene data, strictly in `float32`.

Runs fast on CPU or GPU to demonstrate the discrete differential geometry scheme:
1. Static self-consistent electrostatic swelling and permanent `1s` spin magnetic dipole `B_z`
   (`self_field_planar_swelling.gif`, `self_field_planar_equilibrium.png`).
2. Live planar `1s + 2p` radiative decay contrasting uncoupled, transverse-only, and full self-field
   evolution alongside closed-cavity energy and discrete Gauss's law conservation
   (`self_field_planar_decay.gif`, `self_field_planar_conservation.png`).
"""

from __future__ import annotations

import time

import numpy as np

from examples.standard_model.self_field import numerical, planar
from numga.chains import MultiChain
from numga.topology import Cubical

mv = planar.mv

# Shared planar periodic torus and harmonic well (`v/c = 0.52`, oscillator length `ell = 1.60`).
box_shape = (24, 24)
spacing = 1.0
ell = 1.60
mass_omega = 1.0 / (ell ** 2)
velocity_default = 0.52
mass_default = float(np.sqrt(mass_omega) / velocity_default)
omega_default = float(np.sqrt(mass_omega) * velocity_default)
voltage_cap = 1.4

# Time step (`~5x` inside planar Yee CFL `spacing / sqrt(2)`), outer sponge rim, and full-settling span.
dt = 0.14
n_passes = 6
sponge_inner = 6.2
sponge_strength = 1.1
charge_decay = 1.05
n_decay_frames = 96
n_decay_substeps = 14


def split_1s_2p(eigs: np.ndarray, modes: list[MultiChain], omega: float) -> tuple[list[MultiChain], list[MultiChain], int]:
    """Splits planar bound eigenstates by energy gap into the `1s` ground shell and the `2p` shell."""
    gap_thresh = eigs[0] + 0.35 * omega
    idx_1s = [i for i, e in enumerate(eigs) if e < gap_thresh]
    idx_2p = [i for i, e in enumerate(eigs) if gap_thresh <= e < eigs[0] + 1.5 * omega]
    return [modes[i] for i in idx_1s], [modes[i] for i in idx_2p], idx_2p[0]


def align_in_shell(target: MultiChain, shell: list[MultiChain]) -> MultiChain:
    """Projects `target` onto an orthonormal `shell` and normalizes."""
    weights = [float(planar.inner(m, target).to_array()) for m in shell]
    if sum(w * w for w in weights) < 1e-8:
        return shell[0]
    combined = MultiChain(*(sum(w * m[g] for w, m in zip(weights, shell)) for g in range(len(target))))
    return planar.normalize(combined)


def pick_dipole_pair(
    cubical: Cubical,
    spacing_val: float,
    shell_1s: list[MultiChain],
    shell_2p: list[MultiChain],
) -> tuple[MultiChain, MultiChain]:
    """Selects one `1s` mode and the `2p` combination maximizing `<1s | x | 2p>`."""
    ground = shell_1s[0]
    middles = planar.cell_middles(cubical, spacing_val)
    box = planar.smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing_val))).dual()
    x_w = [planar.ctx.include_from_algebra(planar.smv.x & planar.periodic_displacements(mid, box)) for mid in middles]
    target = MultiChain(*(w * c for w, (_, c) in zip(x_w, ground.items())))
    return ground, align_in_shell(target, shell_2p)


def excited_occupancy(electron: MultiChain, shell_1s: list[MultiChain]) -> float:
    """Excited-state occupancy `1 - sum_{m in 1s} <m | electron>^2` relative to the complete `1s` shell."""
    norm2 = float(planar.inner(electron, electron).to_array())
    p_1s = sum(float(planar.inner(mode, electron).to_array()) ** 2 for mode in shell_1s) / max(norm2, 1e-12)
    return max(0.0, 1.0 - p_1s)


def notebook_scene() -> dict:
    """Precomputed planar cubical torus, harmonic well, absorbing sponge, and bare/self-consistent
    `1s` and `2p` states used by `self_field.ipynb`."""
    cubical = Cubical.torus(box_shape)
    well = planar.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    sponge = planar.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    solver = planar.make_bound_mode_solver(cubical, spacing)
    target_e = mass_default + 1.2 * omega_default
    eigs_0, modes_0 = solver(mass_default, well, 0.0, zero_e, target_e, 10, 70, 7, None, 14)
    shell_1s, shell_2p, _ = split_1s_2p(eigs_0, modes_0, omega_default)
    ground_1s, dipole_2p = pick_dipole_pair(cubical, spacing, shell_1s, shell_2p)
    superpos = planar.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(ground_1s.items(), dipole_2p.items()))))

    res_sc = planar.solve_self_consistent(
        cubical, spacing, mass_default, well, charge_decay, target_e, 0, 8, 0.55, modes_0[:10], solver,
    )
    shell_1s_sc = res_sc["basis"][:len(shell_1s)]
    shell_2p_sc = res_sc["basis"][len(shell_1s):]
    g_sc, p_sc = pick_dipole_pair(cubical, spacing, shell_1s_sc, shell_2p_sc)
    superpos_sc = planar.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(g_sc.items(), p_sc.items()))))
    return dict(
        cubical=cubical,
        well=well,
        sponge=sponge,
        zero_edges=zero_e,
        eigs_0=eigs_0,
        shell_1s=shell_1s,
        shell_1s_sc=shell_1s_sc,
        ground_1s=ground_1s,
        dipole_2p=dipole_2p,
        superpos=superpos,
        superpos_sc=superpos_sc,
        a_self_sc=res_sc["a_self"],
    )


def main() -> None:
    from examples.standard_model.self_field import planar_render as render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    t_start = time.perf_counter()
    cubical = Cubical.torus(box_shape)
    well = planar.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    solver = planar.make_bound_mode_solver(cubical, spacing)
    target_e = mass_default + 1.2 * omega_default
    eigs_0, modes_0 = solver(mass_default, well, 0.0, zero_e, target_e, 10, 75, 7, None, 14)
    shell_1s, shell_2p, idx_2p0 = split_1s_2p(eigs_0, modes_0, omega_default)
    ground_1s, dipole_2p = pick_dipole_pair(cubical, spacing, shell_1s, shell_2p)
    print(
        f"Planar {box_shape} | mass={mass_default:.3f}, omega={omega_default:.3f}, v/c={velocity_default:.2f} | "
        f"n_1s={len(shell_1s)} ({eigs_0[0]:.4f}), n_2p={len(shell_2p)} ({eigs_0[idx_2p0]:.4f})",
        flush=True,
    )

    # --- Study 1: Static electrostatic swelling and spin magnetic dipole vs (v/c)^2 ---
    charges_sweep = np.linspace(0.0, 1.4, 8)
    radii_1s = []
    swell_states: list[planar.State] = []
    seed = modes_0[:10]
    ref_1s = ground_1s
    for q_val in charges_sweep:
        res = planar.solve_self_consistent(
            cubical, spacing, mass_default, well, float(q_val), target_e, 0,
            7 if q_val > 0 else 1, 0.55, seed, solver,
        )
        seed = res["basis"]
        psi_1s = align_in_shell(ref_1s, seed[:len(shell_1s)])
        ref_1s = psi_1s
        radii_1s.append(float(res["rms_radius"].to_array()))
        swell_states.append((psi_1s, res["a_self"], res["electric"]))

    vc_vals = np.array([0.28, 0.38, 0.48, 0.58])
    eb_over_ee = []
    a_tiny = planar.external_magnetic_potential(cubical, spacing, 0.01, 4.5, 7.5)
    q1_s = mv.scalar(np.array([1.0], dtype=np.float32))
    for vc in vc_vals:
        m_v = float(np.sqrt(mass_omega) / vc)
        w_v = float(np.sqrt(mass_omega) * vc)
        well_v = planar.harmonic_well(cubical, spacing, m_v, w_v, voltage_cap)
        _, modes_v = solver(m_v, well_v, 1.0, a_tiny, m_v + 1.1 * w_v, 6, 75, 7, None, 14)
        g_v = modes_v[0]
        e_v = planar.initial_electric(cubical, spacing, 1.0, g_v)
        j_v = solver.current(g_v, q1_s, zero_e)
        a_v = numerical.edge_poisson(cubical, spacing, numerical.transverse_edges(cubical, spacing, j_v))
        b_v = (cubical.d[1] * a_v) / float(spacing)
        eb_over_ee.append(float(b_v.squared().sites.sum().to_array()) / max(float(e_v.squared().sites.sum().to_array()), 1e-12))

    save_animation(
        render.render_tiles(cubical, spacing, [swell_states], [False], [0.0], shared_field_exposure=False),
        "self_field_planar_swelling",
        duration_ms=160,
        stepped=True,
    )
    save_figure(
        render.draw_equilibrium_charts(charges_sweep, np.array(radii_1s), vc_vals, np.array(eb_over_ee)),
        "self_field_planar_equilibrium",
    )

    # --- Study 2: Live planar `1s + 2p` radiative decay + closed-cavity conservation ---
    evolver = planar.make_evolver(cubical, spacing, mass_default, dt, n_passes)
    sponge = planar.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)
    superpos = planar.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(ground_1s.items(), dipole_2p.items()))))

    res_sc = planar.solve_self_consistent(
        cubical, spacing, mass_default, well, charge_decay, target_e, 0, 8, 0.55, modes_0[:10], solver,
    )
    shell_1s_sc = res_sc["basis"][:len(shell_1s)]
    shell_2p_sc = res_sc["basis"][len(shell_1s):]
    g_sc, p_sc = pick_dipole_pair(cubical, spacing, shell_1s_sc, shell_2p_sc)
    superpos_sc = planar.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(g_sc.items(), p_sc.items()))))

    def run_track(init_psi: MultiChain, q_val: float, sp: planar.Scalar, trans: bool, n_f: int, n_sub: int, ref_1s: list[MultiChain], init_a: planar.Scalar):
        e0 = zero_e if (q_val == 0.0 or trans) else planar.initial_electric(cubical, spacing, q_val, init_psi)
        states = list(evolver(well, q_val, (init_psi, init_a, e0), sp, n_sub, n_f, trans))
        p_exc = np.array([
            excited_occupancy(planar.to_coulomb_gauge(cubical, spacing, q_val, st[0], st[1]), ref_1s)
            for st in states
        ])
        return states, p_exc

    st_unc, p_unc = run_track(superpos, 0.0, sponge, True, n_decay_frames, n_decay_substeps, shell_1s, zero_e)
    st_tr, p_tr = run_track(superpos, charge_decay, sponge, True, n_decay_frames, n_decay_substeps, shell_1s, zero_e)
    st_ful, p_ful = run_track(superpos_sc, charge_decay, sponge, False, n_decay_frames, n_decay_substeps, shell_1s_sc, res_sc["a_self"])
    _, p_pur = run_track(dipole_2p, charge_decay, sponge, True, n_decay_frames, n_decay_substeps, shell_1s, zero_e)

    st_cls, _ = run_track(superpos, charge_decay, zero_e, False, n_decay_frames, 4, shell_1s, zero_e)
    e_elec_cls, e_phot_cls, gauss_errs = [], [], []
    m_s = mv.scalar(np.array([mass_default], dtype=np.float32))
    qd_s = mv.scalar(np.array([charge_decay], dtype=np.float32))
    area = 0.5 * (spacing ** 2)
    for st in st_cls:
        h_psi = solver.apply_h(st[0], m_s, well, qd_s, st[1])
        ee = float(planar.inner(st[0], h_psi).to_array())
        mag = (cubical.d[1] * st[1]) / float(spacing)
        e_elec_cls.append(ee)
        e_phot_cls.append(area * float((st[2].squared().sites.sum() + mag.squared().sites.sum()).to_array()))
        rho_c = planar.charge_density(cubical, spacing, charge_decay, st[0])
        rho_c = rho_c - rho_c.sites.sum() / cubical.n_vertices
        div_e = planar.enclosed_charge(cubical, spacing, st[2])
        gauss_errs.append(float(np.sqrt(float((div_e - rho_c).squared().sites.sum().to_array()))))

    save_animation(
        render.render_tiles(cubical, spacing, [st_unc, st_tr, st_ful], [True, True, True], [0.0, charge_decay, charge_decay]),
        "self_field_planar_decay",
        duration_ms=SMOOTH_DURATION_MS,
    )
    times = np.arange(n_decay_frames, dtype=float) * dt * n_decay_substeps
    closed_times = np.arange(n_decay_frames, dtype=float) * dt * 4
    save_figure(
        render.draw_conservation_charts(times, p_unc, p_tr, p_ful, p_pur, closed_times, np.array(e_elec_cls), np.array(e_phot_cls)),
        "self_field_planar_conservation",
    )

    e_tot = np.array(e_elec_cls) + np.array(e_phot_cls)
    e_drift = float(np.max(np.abs(e_tot - e_tot[0])))
    print(
        f"Planar scenarios done in {time.perf_counter() - t_start:.1f}s | "
        f"R_1s: {radii_1s[0]:.3f} -> {radii_1s[-1]:.3f} (+{(radii_1s[-1]/radii_1s[0]-1)*100:.1f}%) | "
        f"1s E_B/E_E(%)={[round(x * 100, 2) for x in eb_over_ee]} | "
        f"p_2p end: unc={p_unc[-1]:.3f}, pure={p_pur[-1]:.3f}, trans={p_tr[-1]:.3f}, full={p_ful[-1]:.3f} | "
        f"closed dE={e_drift:.2e}, max Gauss err={max(gauss_errs):.2e}",
        flush=True,
    )

    # checks
    assert radii_1s[-1] > radii_1s[0] * 1.03, "Electrostatic self-repulsion should swell 1s radius"
    assert eb_over_ee[-1] > eb_over_ee[0] * 2.0, "Permanent 1s spin magnetic ratio should grow with (v/c)^2"
    assert p_tr[-1] < p_unc[-1] - 0.15, "Transverse self-field should damp 1s + 2p toward 1s"
    assert p_ful[-1] < p_unc[-1] - 0.10, "Full self-field should damp 1s + 2p toward 1s"
    assert p_pur[-1] > 0.90, "Pure 2p eigenstate with zero 1s seed should remain perched"
    assert max(gauss_errs) < 1e-4, "Discrete planar Gauss law should hold to float32 round-off"


if __name__ == "__main__":
    main()
