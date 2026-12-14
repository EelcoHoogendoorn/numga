"""Three-dimensional self-interacting Maxwell-Dirac scenarios on a `20 x 20 x 20` periodic cubical torus,
running strictly in `float32` on GPU:

1. Static self-consistent equilibrium sweep (`self_field_swelling.gif`, `self_field_equilibrium.png`):
   sweeps coupling `alpha` from `0` to `1.0` for `1s` and `2p` orbitals, showing electrostatic swelling (`R(alpha)`),
   positive electric self-energy (`+alpha / R`), and relativistic magnetic self-pinch (`|E_mag| / E_elec ~ (v/c)^2`).
2. Live 3D `1s + 2p` radiative decay (`self_field_decay.gif`, `self_field_controls.gif`, `self_field_decay_curves.png`):
   compares uncoupled (`alpha = 0`), transverse-only (`div E = 0`), and full self-field (`E_long + E_trans, B`)
   evolution with an absorbing outer rim, plus `2 * alpha` Larmor scaling, pure-`2p` neoclassical stability, and
   closed-cavity energy and discrete 3D Gauss's law conservation.
3. Live 3D displaced harmonic oscillator (`self_field_oscillator.gif`):
   releases an off-centre `1s` wavepacket in the 3D well, contrasting undamped oscillation (`alpha = 0`) against
   3D dipole electromagnetic radiation and self-field Larmor damping.
"""

from __future__ import annotations

import time

import numpy as np

from examples.standard_model.self_field import core, numerical
from numga.chains import MultiChain
from numga.topology import Cubical

mv = core.mv

# Shared 3D cubical torus and relativistic harmonic well (`v/c = 0.58`, oscillator length `ell = 1.45`).
box_shape = (20, 20, 20)
spacing = 1.0
ell = 1.45
mass_omega = 1.0 / (ell ** 2)
velocity_default = 0.58
mass_default = float(np.sqrt(mass_omega) / velocity_default)
omega_default = float(np.sqrt(mass_omega) * velocity_default)
voltage_cap = 1.4

# Time step (`~4x` inside 3D Yee CFL `spacing / sqrt(3)`), sponge rim, and full-settling coupling span.
dt = 0.14
n_passes = 6
sponge_inner = 5.2
sponge_strength = 1.2
alpha_decay = 1.0
n_decay_frames = 96
n_decay_substeps = 30
n_osc_frames = 96
n_osc_substeps = 30


def split_1s_2p(eigs: np.ndarray, modes: list[MultiChain], omega: float) -> tuple[list[MultiChain], list[MultiChain], int]:
    """Splits the lowest bound eigenstates cleanly by energy gap into the `1s` ground shell and the `2p` shell."""
    gap_thresh = eigs[0] + 0.35 * omega
    idx_1s = [i for i, e in enumerate(eigs) if e < gap_thresh]
    idx_2p = [i for i, e in enumerate(eigs) if gap_thresh <= e < eigs[0] + 1.5 * omega]
    return [modes[i] for i in idx_1s], [modes[i] for i in idx_2p], idx_2p[0]


def pick_dipole_pair(cubical: Cubical, spacing_val: float, shell_1s: list[MultiChain], shell_2p: list[MultiChain]) -> tuple[MultiChain, MultiChain]:
    """Selects one `1s` ground mode and the `2p` mode with largest `<1s | x | 2p>` dipole coupling along `x`."""
    ground = shell_1s[0]
    middles = core.cell_middles(cubical, spacing_val)
    box = core.smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing_val))).dual()
    x_weights = [core.ctx.include_from_algebra(core.smv.x & core.periodic_displacements(mid, box)) for mid in middles]

    def x_transition(a: MultiChain, b: MultiChain) -> float:
        val = sum(
            (xw * (core.electron_metric(ca) & cb).select[0]).sites.sum()
            for xw, (_, ca), (_, cb) in zip(x_weights, a.items(), b.items())
        )
        return abs(float(val.to_array()))

    best_idx = max(range(len(shell_2p)), key=lambda i: x_transition(ground, shell_2p[i]))
    return ground, shell_2p[best_idx]


def make_circulating_2p(cubical: Cubical, spacing_val: float, shell_1s: list[MultiChain], shell_2p: list[MultiChain]) -> MultiChain:
    """Forms a complex-like `sa`-phased circulating `2p` current ring `(p_x + sa * p_y) / sqrt(2)` from the `2p` shell."""
    ground = shell_1s[0]
    middles = core.cell_middles(cubical, spacing_val)
    box = core.smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing_val))).dual()
    x_w = [core.ctx.include_from_algebra(core.smv.x & core.periodic_displacements(mid, box)) for mid in middles]
    y_w = [core.ctx.include_from_algebra(core.smv.y & core.periodic_displacements(mid, box)) for mid in middles]

    def overlap(w_list, a: MultiChain, b: MultiChain) -> float:
        return abs(float(sum(
            (w * (core.electron_metric(ca) & cb).select[0]).sites.sum()
            for w, (_, ca), (_, cb) in zip(w_list, a.items(), b.items())
        ).to_array()))

    ix = max(range(len(shell_2p)), key=lambda i: overlap(x_w, ground, shell_2p[i]))
    iy = max((i for i in range(len(shell_2p)) if i != ix), key=lambda i: overlap(y_w, ground, shell_2p[i]))
    px, py = shell_2p[ix], shell_2p[iy]
    ring = MultiChain(*(a + mv.sa * b for (_, a), (_, b) in zip(px.items(), py.items())))
    return core.normalize(ring)


def align_in_shell(target: MultiChain, shell: list[MultiChain]) -> MultiChain:
    """Projects `target` onto the orthonormal degenerate `shell` and normalizes so orbital identity and
    colour orientation vary smoothly across a static coupling sweep."""
    weights = [float(core.inner(m, target).to_array()) for m in shell]
    if sum(w * w for w in weights) < 1e-8:
        return shell[0]
    combined = MultiChain(*(
        sum(w * m[g] for w, m in zip(weights, shell))
        for g in range(len(target))
    ))
    return core.normalize(combined)


def excited_occupancy(electron: MultiChain, shell_1s: list[MultiChain]) -> float:
    """Excited-state occupancy `1 - sum_{m in 1s} <m | electron>^2` relative to the complete orthonormal `1s` shell."""
    norm2 = float(core.inner(electron, electron).to_array())
    p_1s = sum(float(core.inner(mode, electron).to_array()) ** 2 for mode in shell_1s) / max(norm2, 1e-12)
    return max(0.0, 1.0 - p_1s)


def main() -> None:
    from examples.standard_model.self_field import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    t_start = time.perf_counter()
    cubical = Cubical.torus(box_shape)
    well = core.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()

    print(f"3D Cubical {box_shape} | mass={mass_default:.3f}, omega={omega_default:.3f}, ell={ell:.2f}, v/c={velocity_default:.2f}")

    # Find uncoupled `1s` and `2p` bound eigenstates using fixed block size `16` (compiled once).
    t0 = time.perf_counter()
    target_e = mass_default + 1.5 * omega_default
    solver = core.make_bound_mode_solver(cubical, spacing)
    eigs_0, modes_0 = solver(mass_default, well, 0.0, zero_e, target_e, 12, 45, 7, None, 16)
    shell_1s, shell_2p, idx_2p0 = split_1s_2p(eigs_0, modes_0, omega_default)
    ground_1s, dipole_2p = pick_dipole_pair(cubical, spacing, shell_1s, shell_2p)
    print(
        f"Bound modes solved in {time.perf_counter() - t0:.1f}s | "
        f"n_1s={len(shell_1s)} ({eigs_0[0]:.4f}), n_2p={len(shell_2p)} ({eigs_0[idx_2p0]:.4f}..{eigs_0[idx_2p0 + len(shell_2p) - 1]:.4f})",
        flush=True,
    )

    # --- Study 1: Static 3D self-consistent equilibrium sweep -------------------------
    t0 = time.perf_counter()
    alphas = np.linspace(0.0, 1.0, 11)
    radii_1s, e_elec_1s, e_mag_1s = [], [], []
    radii_2p = []
    swell_1s_states: list[core.State] = []
    swell_2p_states: list[core.State] = []
    seed_1s = modes_0[:12]
    seed_2p = modes_0[:12]
    ref_1s = ground_1s
    ref_2p = dipole_2p
    for a_val in alphas:
        res_1s = core.solve_self_consistent(
            cubical, spacing, mass_default, well, float(a_val), target_e, 0,
            6 if a_val > 0 else 1, 0.55,
            True, True, seed_1s, solver,
        )
        seed_1s = res_1s["basis"]
        psi_1s = align_in_shell(ref_1s, seed_1s[:len(shell_1s)])
        ref_1s = psi_1s
        radii_1s.append(float(res_1s["rms_radius"].to_array()))
        e_elec_1s.append(float(res_1s["electric_self_energy"].to_array()))
        e_mag_1s.append(abs(float(res_1s["magnetic_self_energy"].to_array())))
        swell_1s_states.append((psi_1s, res_1s["a_self"], res_1s["electric"]))

        res_2p = core.solve_self_consistent(
            cubical, spacing, mass_default, well, float(a_val), target_e + omega_default, idx_2p0,
            6 if a_val > 0 else 1, 0.55,
            True, True, seed_2p, solver,
        )
        seed_2p = res_2p["basis"]
        psi_2p = align_in_shell(ref_2p, seed_2p[idx_2p0:])
        ref_2p = psi_2p
        radii_2p.append(float(res_2p["rms_radius"].to_array()))
        swell_2p_states.append((psi_2p, res_2p["a_self"], res_2p["electric"]))

    # Relativistic (v/c)^2 sweep at fixed `ell` and `alpha = 0.40` comparing magnetic vs electric self-energy.
    vc_vals = np.array([0.25, 0.35, 0.45, 0.55])
    mag_over_elec_1s, mag_over_elec_2p = [], []
    for vc in vc_vals:
        m_v = float(np.sqrt(mass_omega) / vc)
        w_v = float(np.sqrt(mass_omega) * vc)
        well_v = core.harmonic_well(cubical, spacing, m_v, w_v, voltage_cap)
        eigs_v, modes_v = solver(m_v, well_v, 0.0, zero_e, m_v + 1.5 * w_v, 12, 30, 7, None, 16)
        s1_v, s2_v, _ = split_1s_2p(eigs_v, modes_v, w_v)
        q_v = float(np.sqrt(4.0 * np.pi * 0.40))
        q_vs = mv.scalar(np.array([q_v], dtype=np.float32))
        for state_v, store in ((s1_v[0], mag_over_elec_1s), (make_circulating_2p(cubical, spacing, s1_v, s2_v), mag_over_elec_2p)):
            e_f = core.initial_electric(cubical, spacing, q_v, state_v)
            cur_v = solver.current(state_v, q_vs, zero_e)
            a_v = core.numerical.edge_poisson_3d(cubical, spacing, core.numerical.transverse_edges_3d(cubical, spacing, cur_v))
            b_v = (cubical.d[1] * a_v) / float(spacing)
            ee = float(e_f.squared().sites.sum().to_array())
            eb = float(b_v.squared().sites.sum().to_array())
            store.append(eb / max(ee, 1e-12))

    save_animation(
        render.render_tiles(
            cubical, spacing, [swell_1s_states, swell_2p_states], [False, False], [0.0, 0.0],
            shared_field_exposure=False, radial_boost=False,
        ),
        "self_field_swelling",
        duration_ms=160,
        stepped=True,
    )
    save_figure(
        render.draw_equilibrium_charts(
            alphas, np.array(radii_1s), np.array(e_elec_1s), np.array(e_mag_1s), np.array(radii_2p),
            vc_vals, np.array(mag_over_elec_1s), np.array(mag_over_elec_2p),
        ),
        "self_field_equilibrium",
    )
    print(
        f"Study 1 done in {time.perf_counter() - t0:.1f}s | "
        f"1s radius: {radii_1s[0]:.3f} -> {radii_1s[-1]:.3f} (+{(radii_1s[-1]/radii_1s[0]-1)*100:.1f}%) | "
        f"2p mag/elec: {mag_over_elec_2p[0]*100:.2f}% -> {mag_over_elec_2p[-1]*100:.2f}%",
        flush=True,
    )

    # --- Study 2: Live 3D 1s + 2p radiative decay + controls --------------------------
    t0 = time.perf_counter()
    evolver = core.make_evolver(cubical, spacing, mass_default, dt, n_passes)
    sponge = core.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)
    zero_sponge = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    superpos = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(ground_1s.items(), dipole_2p.items()))))
    q1 = float(np.sqrt(4.0 * np.pi * alpha_decay))
    q2 = float(np.sqrt(4.0 * np.pi * (2.0 * alpha_decay)))

    # Reuse the self-consistent `alpha = 1.0` equilibrium shell from Study 1 so full self-field decay starts
    # without a `t = 0` monopole breathing quench.
    res_sc = core.solve_self_consistent(
        cubical, spacing, mass_default, well, alpha_decay, target_e, 0,
        8, 0.55, True, True, modes_0[:12], solver,
    )
    shell_1s_sc = res_sc["basis"][:len(shell_1s)]
    shell_2p_sc = res_sc["basis"][len(shell_1s):]
    ground_1s_sc, dipole_2p_sc = pick_dipole_pair(cubical, spacing, shell_1s_sc, shell_2p_sc)
    superpos_sc = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(ground_1s_sc.items(), dipole_2p_sc.items()))))

    def run_and_track(
        init_psi: MultiChain,
        charge_val: float,
        sp: core.Scalar,
        trans: bool,
        n_f: int,
        n_sub: int,
        ref_1s: list[MultiChain],
        init_a: core.Scalar,
    ):
        e0 = zero_e if (charge_val == 0.0 or trans) else core.initial_electric(cubical, spacing, charge_val, init_psi)
        init_st = (init_psi, init_a, e0)
        states = list(evolver(well, charge_val, init_st, sp, n_sub, n_f, trans))
        p_exc = np.array([
            excited_occupancy(core.to_coulomb_gauge(cubical, spacing, charge_val, st[0], st[1]), ref_1s)
            for st in states
        ])
        return states, p_exc

    st_unc, p2p_unc = run_and_track(superpos, 0.0, sponge, True, n_decay_frames, n_decay_substeps, shell_1s, zero_e)
    st_tr1, p2p_tr1 = run_and_track(superpos, q1, sponge, True, n_decay_frames, n_decay_substeps, shell_1s, zero_e)
    st_ful, p2p_ful = run_and_track(superpos_sc, q1, sponge, False, n_decay_frames, n_decay_substeps, shell_1s_sc, res_sc["a_self"])
    st_tr2, p2p_tr2 = run_and_track(superpos, q2, sponge, True, n_decay_frames, n_decay_substeps, shell_1s, zero_e)
    st_pur, p2p_pur = run_and_track(dipole_2p, q1, sponge, True, n_decay_frames, n_decay_substeps, shell_1s, zero_e)

    # Closed-cavity conservation run (rendered into `self_field_controls.gif` alongside 2*alpha and pure 2p!).
    st_cls, _ = run_and_track(superpos, q1, zero_sponge, False, n_decay_frames, 4, shell_1s, zero_e)
    e_elec_cls, e_phot_cls, gauss_errs = [], [], []
    m_s = mv.scalar(np.array([mass_default], dtype=np.float32))
    q1_s = mv.scalar(np.array([q1], dtype=np.float32))
    vol_3d = float(0.5 * (spacing ** 3))
    for st in st_cls:
        h_psi = solver.apply_h(st[0], m_s, well, q1_s, st[1])
        ee = float(core.inner(st[0], h_psi).to_array())
        mag = (cubical.d[1] * st[1]) / float(spacing)
        ef = vol_3d * float(st[2].squared().sites.sum().to_array())
        eb = vol_3d * float(mag.squared().sites.sum().to_array())
        e_elec_cls.append(ee)
        e_phot_cls.append(ef + eb)
        rho_c = core.charge_density(cubical, spacing, q1, st[0])
        rho_c = rho_c - rho_c.sites.sum() / cubical.n_vertices
        div_e = core.enclosed_charge(cubical, spacing, st[2])
        gauss_errs.append(float(np.sqrt(float((div_e - rho_c).squared().sites.sum().to_array()))))

    save_animation(
        render.render_tiles(
            cubical, spacing, [st_unc, st_tr1, st_ful], [True, True, True], [0.0, q1, q1],
            shared_field_exposure=True, radial_boost=True,
        ),
        "self_field_decay",
        duration_ms=SMOOTH_DURATION_MS,
    )
    save_animation(
        render.render_tiles(
            cubical, spacing, [st_tr2, st_pur, st_cls], [True, True, True], [q2, q1, q1],
            shared_field_exposure=False, radial_boost=True,
        ),
        "self_field_controls",
        duration_ms=SMOOTH_DURATION_MS,
    )
    times_decay = np.arange(n_decay_frames, dtype=float) * dt * n_decay_substeps
    times_closed = np.arange(n_decay_frames, dtype=float) * dt * 4
    save_figure(
        render.draw_decay_charts(
            times_decay, p2p_unc, p2p_tr1, p2p_tr2, p2p_ful, p2p_pur,
            times_closed, np.array(e_elec_cls), np.array(e_phot_cls),
        ),
        "self_field_decay_curves",
    )
    e_tot_cls = np.array(e_elec_cls) + np.array(e_phot_cls)
    e_drift = float(np.max(np.abs(e_tot_cls - e_tot_cls[0])))
    print(
        f"Study 2 done in {time.perf_counter() - t0:.1f}s | "
        f"p2p end: uncoupled={p2p_unc[-1]:.3f}, pure2p={p2p_pur[-1]:.3f}, trans(a)={p2p_tr1[-1]:.3f}, "
        f"trans(2a)={p2p_tr2[-1]:.3f}, full(a)={p2p_ful[-1]:.3f} | "
        f"closed dE={e_drift:.2e}, max Gauss err={max(gauss_errs):.2e}"
    )

    # --- Study 3: Live 3D displaced oscillating wavepacket ----------------------------
    t0 = time.perf_counter()
    displaced = numerical.shift_multichain_x(cubical, ground_1s, shift_cells=2)
    st_osc_0, _ = run_and_track(displaced, 0.0, sponge, True, n_osc_frames, n_osc_substeps, shell_1s, zero_e)
    st_osc_q, _ = run_and_track(displaced, q1, sponge, True, n_osc_frames, n_osc_substeps, shell_1s, zero_e)
    x_osc_0 = np.array([float(core.dipole_x(cubical, spacing, st[0]).to_array()) for st in st_osc_0])
    x_osc_q = np.array([float(core.dipole_x(cubical, spacing, st[0]).to_array()) for st in st_osc_q])
    save_animation(
        render.render_tiles(
            cubical, spacing, [st_osc_0, st_osc_q], [True, True], [0.0, q1],
            shared_field_exposure=True, radial_boost=True,
        ),
        "self_field_oscillator",
        duration_ms=SMOOTH_DURATION_MS,
    )
    amp_0_end = float(np.max(np.abs(x_osc_0[-20:])))
    amp_q_end = float(np.max(np.abs(x_osc_q[-20:])))
    print(
        f"Study 3 done in {time.perf_counter() - t0:.1f}s | "
        f"oscillator tail amplitude: uncoupled={amp_0_end:.3f} vs radiating={amp_q_end:.3f} | total={time.perf_counter()-t_start:.1f}s"
    )

    # checks
    assert radii_1s[-1] > radii_1s[0] * 1.04, "Electrostatic self-repulsion should swell 1s radius"
    assert mag_over_elec_2p[-1] > mag_over_elec_2p[0] * 2.0, "Magnetic/electric self-energy ratio should grow with (v/c)^2"
    assert p2p_tr1[-1] < p2p_unc[-1] - 0.05, "Transverse self-field should damp 1s + 2p toward 1s"
    assert p2p_tr2[-1] < p2p_tr1[-1], "Doubling alpha should accelerate Larmor radiative decay"
    assert p2p_pur[-1] > 0.95, "Pure 2p eigenstate with zero 1s seed should stay stationary"
    assert max(gauss_errs) < 1e-4, "Discrete 3D Gauss law should hold to float32 round-off"
    assert amp_q_end < amp_0_end, "Displaced oscillating packet should damp via radiation reaction"


def diagnose_long_settling() -> None:
    """Long-time (`T = 0..2000`) energy-momentum stationarity probe for `1s + 2p` decay in transverse-only
    and full self-field modes, writing `self_field_settling_log.png` and `self_field_long_settling.gif`."""
    from examples.standard_model.self_field import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    cubical = Cubical.torus(box_shape)
    well = core.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    target_e = mass_default + 1.5 * omega_default
    solver = core.make_bound_mode_solver(cubical, spacing)
    eigs_0, modes_0 = solver(mass_default, well, 0.0, zero_e, target_e, 12, 45, 7, None, 16)
    shell_1s, shell_2p, _ = split_1s_2p(eigs_0, modes_0, omega_default)
    ground_1s, dipole_2p = pick_dipole_pair(cubical, spacing, shell_1s, shell_2p)
    superpos = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(ground_1s.items(), dipole_2p.items()))))

    q1 = float(np.sqrt(4.0 * np.pi * alpha_decay))
    q1_s = mv.scalar(np.array([q1], dtype=np.float32))
    m_s = mv.scalar(np.array([mass_default], dtype=np.float32))

    # Self-consistent start for full self-field AND equilibrium magnetostatic start for transverse-only.
    res_sc = core.solve_self_consistent(
        cubical, spacing, mass_default, well, alpha_decay, target_e, 0,
        8, 0.55, True, True, modes_0[:12], solver,
    )
    shell_1s_sc = res_sc["basis"][:len(shell_1s)]
    shell_2p_sc = res_sc["basis"][len(shell_1s):]
    ground_1s_sc, dipole_2p_sc = pick_dipole_pair(cubical, spacing, shell_1s_sc, shell_2p_sc)
    superpos_sc = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(ground_1s_sc.items(), dipole_2p_sc.items()))))

    evolver = core.make_evolver(cubical, spacing, mass_default, dt, n_passes)
    sponge = core.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)
    # 80 frames x 180 substeps x 0.14 = T = 2016
    n_f, n_sub = 80, 180
    times = np.arange(n_f, dtype=float) * dt * n_sub

    st_tr = list(evolver(well, q1, (superpos, zero_e, zero_e), sponge, n_sub, n_f, True))
    e0_sc = core.initial_electric(cubical, spacing, q1, superpos_sc)
    st_fu = list(evolver(well, q1, (superpos_sc, res_sc["a_self"], e0_sc), sponge, n_sub, n_f, False))

    vol_3d = float(0.5 * (spacing ** 3))

    def measure(states: list[core.State], ref_1s: list[MultiChain]):
        e_tot, p_rad, p_exc, d_rho, d_j, d_b, dip_x = [], [], [], [], [], [], []
        prev_rho = prev_j = prev_b = None
        for st in states:
            psi, pot, elec = st
            h_psi = solver.apply_h(psi, m_s, well, q1_s, pot)
            ee = float(core.inner(psi, h_psi).to_array())
            mag = (cubical.d[1] * pot) / float(spacing)
            e_tr = numerical.transverse_edges_3d(cubical, spacing, elec)
            e_tot.append(ee + vol_3d * float((elec.squared().sites.sum() + mag.squared().sites.sum()).to_array()))
            p_rad.append(float((sponge * e_tr.squared()).sites.sum().to_array()))
            p_exc.append(excited_occupancy(core.to_coulomb_gauge(cubical, spacing, q1, psi, pot), ref_1s))
            dip_x.append(abs(float(core.dipole_x(cubical, spacing, psi).to_array())))

            rho = core.vertex_probability(cubical, psi)
            cur = solver.current(psi, q1_s, pot)
            if prev_rho is None:
                d_rho.append(0.0)
                d_j.append(0.0)
                d_b.append(0.0)
            else:
                d_rho.append(float(np.sqrt(float((rho - prev_rho).squared().sites.sum().to_array()) / max(float(rho.squared().sites.sum().to_array()), 1e-12))))
                d_j.append(float(np.sqrt(float((cur - prev_j).squared().sites.sum().to_array()) / max(float(cur.squared().sites.sum().to_array()), 1e-12))))
                d_b.append(float(np.sqrt(float((mag - prev_b).squared().sites.sum().to_array()) / max(float(mag.squared().sites.sum().to_array()), 1e-12))))
            prev_rho, prev_j, prev_b = rho, cur, mag
        return (np.array(e_tot), np.array(p_rad), np.array(p_exc), np.array(d_rho), np.array(d_j), np.array(d_b), np.array(dip_x))

    et_tr, pr_tr, pe_tr, dr_tr, dj_tr, db_tr, dx_tr = measure(st_tr, shell_1s)
    et_fu, pr_fu, pe_fu, dr_fu, dj_fu, db_fu, dx_fu = measure(st_fu, shell_1s_sc)

    # Also compute true self-consistent 1s ground-state energy for reference!
    e_1s_bare = float(eigs_0[0])
    e_1s_sc = float(res_sc["total_energy"].to_array())
    for k in (0, 5, 10, 20, 40, 60, 79):
        print(
            f"t={times[k]:6.1f} | "
            f"TR: E-E1s={et_tr[k]-e_1s_bare:+.4f}, p_exc={pe_tr[k]:.3f}, Prad={pr_tr[k]:.2e}, drho={dr_tr[k]:.3f}, dJ={dj_tr[k]:.3f}, dB={db_tr[k]:.3f} | "
            f"FU: E-Esc={et_fu[k]-e_1s_sc:+.4f}, p_exc={pe_fu[k]:.3f}, Prad={pr_fu[k]:.2e}, drho={dr_fu[k]:.3f}, dJ={dj_fu[k]:.3f}, dB={db_fu[k]:.3f}",
            flush=True,
        )

    save_figure(
        render.draw_settling_log_chart(
            times,
            et_tr - min(float(et_tr.min()), e_1s_bare) + 1e-6,
            et_fu - min(float(et_fu.min()), e_1s_sc) + 1e-6,
            pr_tr, pr_fu, dr_tr, dr_fu, dj_tr, dj_fu, db_tr, db_fu,
        ),
        "self_field_settling_log",
    )
    save_animation(
        render.render_tiles(cubical, spacing, [st_tr, st_fu], [True, True], [q1, q1], shared_field_exposure=True, radial_boost=True),
        "self_field_long_settling",
        duration_ms=SMOOTH_DURATION_MS,
    )


if __name__ == "__main__":
    main()
