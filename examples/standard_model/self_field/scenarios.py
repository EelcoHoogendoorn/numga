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

import sys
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


# Unified LOBPCG block size across all 3D studies so XLA compiles `batch_folded` once per process.
solver_block_size = 24
_ENGINE_CACHE: dict[str, object] = {}


def _shared_engine():
    """Returns a cached `(cubical, solver, evolver)` compiled once and reused across 3D entry points."""
    if not _ENGINE_CACHE:
        cubical = Cubical.torus(box_shape)
        _ENGINE_CACHE["cubical"] = cubical
        _ENGINE_CACHE["solver"] = core.make_bound_mode_solver(cubical, spacing)
        _ENGINE_CACHE["evolver"] = core.make_evolver(cubical, spacing, mass_default, dt, n_passes)
    return _ENGINE_CACHE["cubical"], _ENGINE_CACHE["solver"], _ENGINE_CACHE["evolver"]


def run_core() -> None:
    from examples.standard_model.self_field import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    t_start = time.perf_counter()
    cubical, solver, evolver = _shared_engine()
    well = core.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()

    print(f"3D Cubical {box_shape} | mass={mass_default:.3f}, omega={omega_default:.3f}, ell={ell:.2f}, v/c={velocity_default:.2f}")

    # Find uncoupled `1s` and `2p` bound eigenstates using unified `solver_block_size` (compiled once).
    t0 = time.perf_counter()
    target_e = mass_default + 1.5 * omega_default
    eigs_0, modes_0 = solver(mass_default, well, 0.0, zero_e, target_e, 12, 45, 7, None, solver_block_size)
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
        eigs_v, modes_v = solver(m_v, well_v, 0.0, zero_e, m_v + 1.5 * w_v, 12, 30, 7, None, solver_block_size)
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

    cubical, solver, evolver = _shared_engine()
    well = core.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    target_e = mass_default + 1.5 * omega_default
    eigs_0, modes_0 = solver(mass_default, well, 0.0, zero_e, target_e, 12, 45, 7, None, solver_block_size)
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
    # checks
    assert float(et_tr[-1] - e_1s_bare) > 0.0 and float(et_tr[-1] - e_1s_bare) < 0.04
    assert float(et_fu[-1] - e_1s_sc) > 0.0 and float(et_fu[-1] - e_1s_sc) < 0.05


def run_triggered_decay() -> None:
    """Study A: Pure `2p` saddle-point metastability and triggered stimulated-emission S-curve avalanche.
    Launches a gentle, finite-duration (`0 <= t <= T_drive`, then strictly off) multi-cycle free-space EM
    wave train from a divergence-free boundary antenna across a converged pure `2p_x` eigenstate,
    contrasting no-pulse, off-resonant, and resonant excitation, plus a 7-point resonance sweep."""
    from examples.standard_model.self_field import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    t0 = time.perf_counter()
    cubical, solver, evolver = _shared_engine()
    well = core.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()

    # Tightly converge bare eigenstates (120 LOBPCG iterations) so pure `2p` has negligible `1s` residual.
    target_e = mass_default + 1.5 * omega_default
    eigs_0, modes_0 = solver(mass_default, well, 0.0, zero_e, target_e, 12, 120, 7, None, solver_block_size)
    shell_1s, shell_2p, idx_2p0 = split_1s_2p(eigs_0, modes_0, omega_default)
    ground_1s, dipole_2p = pick_dipole_pair(cubical, spacing, shell_1s, shell_2p)
    omega_0 = float(eigs_0[idx_2p0] - eigs_0[0])

    # Verify residual of `dipole_2p` on bare Hamiltonian so we know how cleanly perched the saddle start is.
    m_s = mv.scalar(np.array([mass_default], dtype=np.float32))
    q0_s = mv.scalar(np.array([0.0], dtype=np.float32))
    h2p = solver.apply_h(dipole_2p, m_s, well, q0_s, zero_e)
    e2p = float(core.inner(dipole_2p, h2p).to_array())
    res_2p = float(np.sqrt(max(float(core.inner(h2p - e2p * dipole_2p, h2p - e2p * dipole_2p).to_array()), 0.0)))

    # Radiative coupling `alpha = 1.6`, 3.7-cycle Hanning-windowed boundary current sheet at `z = -4.0`.
    alpha_trig = 1.6
    q_trig = float(np.sqrt(4.0 * np.pi * alpha_trig))
    antenna = core.antenna_patch(cubical, spacing, z_center=-4.0, sigma_z=0.75, sigma_xy=3.8)
    drive_duration = 85.0
    drive_amp = 0.025
    omega_off = 1.85 * omega_0

    sponge = core.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)
    # `T = 363` captures the full resonant S-curve collapse while no-pulse and off-resonant stay perched > 0.90.
    n_f, n_sub = 96, 27
    times = np.arange(n_f, dtype=float) * dt * n_sub
    seed_frame = int(np.searchsorted(times, drive_duration + 12.0))

    def run_driven(omega_p: float | None):
        amp = 0.0 if omega_p is None else drive_amp
        om = 0.0 if omega_p is None else omega_p
        dur = 0.0 if omega_p is None else drive_duration
        states = list(evolver(
            well, q_trig, (dipole_2p, zero_e, zero_e), sponge, n_sub, n_f, True,
            drive_spatial=antenna, drive_amp=amp, drive_omega=om, drive_duration=dur,
        ))
        p2p = np.array([
            excited_occupancy(core.to_coulomb_gauge(cubical, spacing, q_trig, st[0], st[1]), shell_1s)
            for st in states
        ])
        return states, p2p

    st_no, p2p_no = run_driven(None)
    st_off, p2p_off = run_driven(omega_off)
    st_res, p2p_res = run_driven(omega_0)

    # Fit textbook Jaynes logistic S-curve `p(t) = 1 / (1 + exp(Gamma * (t - t_half)))` on the active avalanche.
    mask = (times > drive_duration + 15.0) & (p2p_res > 0.42) & (p2p_res < 0.85)
    if np.count_nonzero(mask) >= 4:
        logit = np.log((1.0 - p2p_res[mask]) / p2p_res[mask])
        gamma_fit, intercept = np.polyfit(times[mask], logit, 1)
        t_half_fit = -intercept / max(gamma_fit, 1e-6)
        logistic_fit = 1.0 / (1.0 + np.exp(np.clip(gamma_fit * (times - t_half_fit), -40.0, 40.0)))
    else:
        gamma_fit, t_half_fit = 0.0, 0.0
        logistic_fit = p2p_res.copy()

    # 7-point frequency resonance sweep across `0.45 * omega_0 .. 1.85 * omega_0` (reusing 1.00 and 1.85 runs).
    ratios = np.array([0.45, 0.70, 0.85, 1.00, 1.15, 1.40, 1.85])
    seed_p1s, final_p1s = [], []
    for r in ratios:
        if abs(r - 1.00) < 1e-6:
            p2p_r = p2p_res
        elif abs(r - 1.85) < 1e-6:
            p2p_r = p2p_off
        else:
            _, p2p_r = run_driven(float(r * omega_0))
        seed_p1s.append(1.0 - p2p_r[seed_frame])
        final_p1s.append(1.0 - p2p_r[-1])

    seed_p1s_arr = np.array(seed_p1s)
    final_p1s_arr = np.array(final_p1s)
    print(
        f"Study A (triggered decay) done in {time.perf_counter() - t0:.1f}s | "
        f"omega_0={omega_0:.4f}, ||(H-E)2p||={res_2p:.2e} | "
        f"p2p(seed t={times[seed_frame]:.0f}): no={p2p_no[seed_frame]:.4f}, off={p2p_off[seed_frame]:.4f}, res={p2p_res[seed_frame]:.4f} | "
        f"p2p end: no={p2p_no[-1]:.3f}, off={p2p_off[-1]:.3f}, res={p2p_res[-1]:.3f} | "
        f"logistic Gamma={gamma_fit:.4f}, t_half={t_half_fit:.1f} | "
        f"seed_1s(%)={[round(float(x * 100), 2) for x in seed_p1s_arr]} | "
        f"final_1s(%)={[round(float(x * 100), 1) for x in final_p1s_arr]}",
        flush=True,
    )

    save_animation(
        render.render_tiles(
            cubical, spacing, [st_no, st_off, st_res], [True, True, True], [q_trig, q_trig, q_trig],
            shared_field_exposure=True, radial_boost=True,
        ),
        "self_field_triggered",
        duration_ms=SMOOTH_DURATION_MS,
    )
    save_figure(
        render.draw_triggered_charts(
            times, p2p_no, p2p_off, p2p_res, logistic_fit, ratios, seed_p1s_arr, final_p1s_arr,
        ),
        "self_field_triggered_curves",
    )
    # checks
    assert int(np.argmax(seed_p1s_arr)) == int(np.argmin(np.abs(ratios - 1.0))), "Resonance seed should peak at omega_0"
    assert seed_p1s_arr[3] > 5.0 * seed_p1s_arr[-1], "Resonant seed should dominate off-resonant seed"
    assert p2p_res[-1] < p2p_no[-1] - 0.15, "Resonant pulse should trigger avalanche collapse ahead of controls"


def run_zeeman_dynamics() -> None:
    """Study B: External uniform magnetic field `B_0` — 3D staggered Dirac Zeeman level fan,
    Dirac `g = 2` gyromagnetic ratio vs `(v/c)^2`, tilted `1s` Larmor spin precession, and
    helical circularly polarized `2p(m = +1) -> 1s` vs linear `2p_x -> 1s` emission."""
    from examples.standard_model.self_field import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    t0 = time.perf_counter()
    cubical, solver, evolver = _shared_engine()
    well = core.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    target_e = mass_default + 1.5 * omega_default

    # 1. Zeeman level fan across `q * B_0 in [0.00, 0.16]`.
    # On the 3D staggered cubical lattice, `1s` holds 8 real modes (4 spin-down + 4 spin-up), and `2p` begins at index 8.
    n_fan_modes = 20
    b0_vals = np.array([0.0, 0.04, 0.08, 0.12, 0.16])
    eigs_fan = np.zeros((len(b0_vals), n_fan_modes), dtype=float)
    warm_basis = None
    modes_b_dyn = None
    eigs_0 = None
    modes_0 = None
    for i, b_val in enumerate(b0_vals):
        a_ext = core.external_magnetic_potential(cubical, spacing, float(b_val)) if b_val > 0 else zero_e
        eigs_b, modes_b = solver(
            mass_default, well, 1.0 if b_val > 0 else 0.0, a_ext, target_e, n_fan_modes,
            75 if i == 0 else 32, 7, warm_basis, 24,
        )
        warm_basis = modes_b
        eigs_fan[i] = eigs_b[:n_fan_modes]
        if i == 0:
            eigs_0, modes_0 = eigs_b, modes_b
        if abs(b_val - 0.12) < 1e-6:
            modes_b_dyn = modes_b

    # 2. Measure Dirac `g_1s = 2 * mass * (E(1s_up) - E(1s_down)) / (q * B_0)` across `v/c = [0.30, 0.40, 0.50, 0.58]`.
    vc_vals = np.array([0.30, 0.40, 0.50, 0.58])
    g_1s_vals = np.zeros(len(vc_vals), dtype=float)
    b_probe = 0.08
    a_probe = core.external_magnetic_potential(cubical, spacing, b_probe)
    for i, vc in enumerate(vc_vals):
        m_v = float(np.sqrt(mass_omega) / vc)
        w_v = float(np.sqrt(mass_omega) * vc)
        well_v = core.harmonic_well(cubical, spacing, m_v, w_v, voltage_cap)
        eigs_v, _ = solver(m_v, well_v, 1.0, a_probe, m_v + 1.15 * w_v, 8, 95, 7, None, 24)
        # Modes 0..3 are `1s_down`, modes 4..7 are `1s_up`.
        delta_e_1s = float(np.mean(eigs_v[4:8]) - np.mean(eigs_v[0:4]))
        g_1s_vals[i] = (2.0 * m_v * delta_e_1s) / b_probe

    # 3. Live 3D Zeeman dynamics at `q * B_0 = 0.12` (`alpha = 1.0`, `q1 = sqrt(4*pi)`).
    q1 = float(np.sqrt(4.0 * np.pi * alpha_decay))
    a_ext_dyn = core.external_magnetic_potential(cubical, spacing, 0.12 / q1)
    assert modes_b_dyn is not None and modes_0 is not None and eigs_0 is not None
    spin_down = modes_b_dyn[0]
    # Pick the `1s_up` partner from `modes_b_dyn[4:8]` that matches `spin_down`'s staggered taste (largest `<x>`/`<1>` spin overlap).
    spin_up = modes_b_dyn[4]
    tilted_1s = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(spin_down.items(), spin_up.items()))))

    # Project `x * 1s` cleanly onto `shell_2p` at `B_0 = 0` for pure linear `x`-polarized E1 emission,
    # and `(x + sa * y) * 1s_down` onto `2p` Zeeman shell (`modes_b_dyn[8:]`) for pure circular `sigma+` helical emission!
    middles = core.cell_middles(cubical, spacing)
    box = core.smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing))).dual()
    x_w = [core.ctx.include_from_algebra(core.smv.x & core.periodic_displacements(mid, box)) for mid in middles]
    y_w = [core.ctx.include_from_algebra(core.smv.y & core.periodic_displacements(mid, box)) for mid in middles]

    def mult_coord(weights, psi: MultiChain) -> MultiChain:
        return MultiChain(*(w * c for w, (_, c) in zip(weights, psi.items())))

    shell_1s_0, shell_2p_0, _ = split_1s_2p(eigs_0, modes_0, omega_default)
    ground_0 = shell_1s_0[0]
    linear_2px = align_in_shell(mult_coord(x_w, ground_0), shell_2p_0)
    lin_super = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(ground_0.items(), linear_2px.items()))))

    shell_2p_b = modes_b_dyn[8:]
    x_down = mult_coord(x_w, spin_down)
    y_down = mult_coord(y_w, spin_down)
    circ_target = MultiChain(*(a + mv.sa * b for (_, a), (_, b) in zip(x_down.items(), y_down.items())))
    circ_2p = align_in_shell(circ_target, shell_2p_b)
    circ_super = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(spin_down.items(), circ_2p.items()))))

    sponge = core.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)
    # 96 frames x 24 substeps x 0.14 = T = 322 (~4 Larmor precessions & helical emission waves).
    n_f, n_sub = 96, 24
    st_precess = list(evolver(well, q1, (tilted_1s, zero_e, zero_e), sponge, n_sub, n_f, True, potential_ext=a_ext_dyn))
    st_linear = list(evolver(well, q1, (lin_super, zero_e, zero_e), sponge, n_sub, n_f, True))
    st_helical = list(evolver(well, q1, (circ_super, zero_e, zero_e), sponge, n_sub, n_f, True, potential_ext=a_ext_dyn))

    # Measure far-field electric field `(E_x, E_y)` at a `+z` probe patch `(x=0, y=0, z=+3.5)` for Lissajous trace.
    edge_mids = core.cell_middles(cubical, spacing)[1]
    disp_e = core.periodic_displacements(edge_mids, box)
    disp_p = core.periodic_displacements(edge_mids - 3.5 * core.smv.z.dual(), box)
    w_probe = (-0.5 * (((core.smv.x & disp_e) / 1.2).squared() + ((core.smv.y & disp_e) / 1.2).squared() + ((core.smv.z & disp_p) / 0.9).squared())).exp()
    spans = core.staggered.cell_kinds(cubical, 1)[np.arange(cubical.n_elements[1]) // cubical.n_vertices]
    e_dir = core.smv.vector(spans.astype(np.float32)).dual().field()
    wx = core.ctx.include_from_algebra(w_probe * (core.smv.x & e_dir))
    wy = core.ctx.include_from_algebra(w_probe * (core.smv.y & e_dir))
    wx_norm = float(wx.sites.sum().to_array())
    wy_norm = float(wy.sites.sum().to_array())

    def probe_xy(states: list[core.State]) -> tuple[np.ndarray, np.ndarray]:
        ex = np.array([float((wx * st[2]).sites.sum().to_array()) / max(wx_norm, 1e-8) for st in states])
        ey = np.array([float((wy * st[2]).sites.sum().to_array()) / max(wy_norm, 1e-8) for st in states])
        return ex, ey

    # Dense 160-point Lissajous probe over `t = 0..134` (`n_sub = 6`, `dt = 0.14`, ~6 optical cycles).
    st_lin_dense = list(evolver(well, q1, (lin_super, zero_e, zero_e), sponge, 6, 160, True))
    st_cir_dense = list(evolver(well, q1, (circ_super, zero_e, zero_e), sponge, 6, 160, True, potential_ext=a_ext_dyn))
    ex_lin, ey_lin = probe_xy(st_lin_dense[20:])
    ex_circ, ey_circ = probe_xy(st_cir_dense[20:])

    g_intercept = float(np.polyfit(vc_vals ** 2, g_1s_vals, 1)[1])
    lin_ratio = float(np.std(ey_lin) / max(np.std(ex_lin), 1e-12))
    circ_ratio = float(min(np.std(ex_circ), np.std(ey_circ)) / max(np.std(ex_circ), np.std(ey_circ), 1e-12))
    print(
        f"Study B (Zeeman & g=2) done in {time.perf_counter() - t0:.1f}s | "
        f"g_1s(v/c)={[round(float(x), 3) for x in g_1s_vals]} -> g(0)={g_intercept:.3f} | "
        f"Delta E_1s(qB=0.12)={eigs_fan[3, 4] - eigs_fan[3, 0]:.4f} | "
        f"probe Ey/Ex: linear={lin_ratio:.3f}, helical={circ_ratio:.3f}",
        flush=True,
    )

    save_animation(
        render.render_tiles(
            cubical, spacing, [st_precess, st_linear, st_helical], [True, True, True], [q1, q1, q1],
            shared_field_exposure=False, radial_boost=True,
        ),
        "self_field_zeeman",
        duration_ms=SMOOTH_DURATION_MS,
    )
    save_figure(
        render.draw_zeeman_charts(b0_vals, eigs_fan, vc_vals, g_1s_vals, ex_lin, ey_lin, ex_circ, ey_circ),
        "self_field_zeeman_curves",
    )
    # checks
    assert 1.70 < g_intercept < 2.05, "Extrapolated lattice Dirac g-factor should approach 2"
    assert np.all(np.diff(g_1s_vals) < 0.0), "Relativistic Breit g_1s should decrease monotonically with (v/c)^2"
    assert circ_ratio > lin_ratio + 0.30, "Helical 2p(m=+1) probe should be strongly circularly polarized"


def run_larmor_scaling() -> None:
    """Measure three-dimensional transverse self-field scaling laws across frequency (`omega_0^3` Larmor fit),
    coupling strength (`alpha`), and relativistic speed (`1s` spin magnetic-to-electric energy ratio),
    rendering a side-by-side animation across `v/c = [0.30, 0.50, 0.66]` and summary charts."""
    from examples.standard_model.self_field import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    t0 = time.perf_counter()
    cubical, solver, evolver = _shared_engine()
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    sponge = core.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)

    middles = core.cell_middles(cubical, spacing)
    box = core.smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing))).dual()
    x_w = [core.ctx.include_from_algebra(core.smv.x & core.periodic_displacements(mid, box)) for mid in middles]

    def mult_x(psi: MultiChain) -> MultiChain:
        return MultiChain(*(w * c for w, (_, c) in zip(x_w, psi.items())))

    # 1. Sweep `v/c` at fixed `ell = 1.45` and `alpha = 1.0`: measure `omega_0`, `|d_x|`, `Gamma`, and `E_B(1s) / E_E(1s)`.
    # Use a tiny `b_tiny = 0.008` symmetry-breaking field when selecting `g_1s` so it is 100% spin-polarized (`m_s = -1/2`).
    vc_vals = np.array([0.30, 0.40, 0.50, 0.58, 0.66])
    omega_vals, gamma_over_ad2, eb_over_ee_1s = [], [], []
    q1 = float(np.sqrt(4.0 * np.pi * alpha_decay))
    q1_s = mv.scalar(np.array([q1], dtype=np.float32))
    vol_3d = float(0.5 * (spacing ** 3))
    a_tiny = core.external_magnetic_potential(cubical, spacing, 0.008)
    anim_vc = []

    for vc in vc_vals:
        m_v = float(np.sqrt(mass_omega) / vc)
        w_v = float(np.sqrt(mass_omega) * vc)
        well_v = core.harmonic_well(cubical, spacing, m_v, w_v, voltage_cap)
        eigs_v, modes_v = solver(m_v, well_v, 1.0, a_tiny, m_v + 1.5 * w_v, 14, 85, 7, None, solver_block_size)
        s1_v, s2_v, idx_2p_v = split_1s_2p(eigs_v, modes_v, w_v)
        g_1s = s1_v[0]
        p_2px = align_in_shell(mult_x(g_1s), s2_v)
        omega_0 = float(eigs_v[idx_2p_v] - eigs_v[0])
        dx_12 = abs(float(core.inner(p_2px, mult_x(g_1s)).to_array()))

        # Permanent `1s` spin magnetic-to-electric self-energy ratio `E_B(1s) / E_E(1s)` (pure spin-polarized `m_s = -1/2`).
        e_1s = core.initial_electric(cubical, spacing, q1, g_1s)
        j_1s = solver.current(g_1s, q1_s, zero_e)
        a_1s = numerical.edge_poisson_3d(cubical, spacing, numerical.transverse_edges_3d(cubical, spacing, j_1s))
        b_1s = (cubical.d[1] * a_1s) / float(spacing)
        eb_ee = float(b_1s.squared().sites.sum().to_array()) / max(float(e_1s.squared().sites.sum().to_array()), 1e-12)

        # Open-rim radiative decay rollout to measure exact initial Larmor decay rate `Gamma` (one shared XLA compile!).
        super_v = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(g_1s.items(), p_2px.items()))))
        n_f_v, n_sub_v = (96, 20) if vc in (0.30, 0.50, 0.66) else (36, 20)
        states_v = list(evolver(well_v, q1, (super_v, zero_e, zero_e), sponge, n_sub_v, n_f_v, True, mass_override=m_v))
        if vc in (0.30, 0.50, 0.66):
            anim_vc.append(states_v)

        # Measure energy decay rate `Gamma = -(dE_tot / dt) / (omega_0 * p_1s * p_2p)` over clean post-transient window.
        m_vs = mv.scalar(np.array([m_v], dtype=np.float32))
        n_win = min(len(states_v), 36)
        t_win = np.arange(n_win, dtype=float) * dt * n_sub_v
        e_win = []
        p_win = []
        for st in states_v[:n_win]:
            h_psi = solver.apply_h(st[0], m_vs, well_v, q1_s, st[1])
            ee = float(core.inner(st[0], h_psi).to_array())
            mag = (cubical.d[1] * st[1]) / float(spacing)
            e_win.append(ee + vol_3d * float((st[2].squared().sites.sum() + mag.squared().sites.sum()).to_array()))
            p_win.append(excited_occupancy(core.to_coulomb_gauge(cubical, spacing, q1, st[0], st[1]), s1_v))
        e_win_arr = np.array(e_win)
        p_win_arr = np.array(p_win)
        i0, i1 = 7, min(24, n_win - 1)
        rate_e = -(e_win_arr[i1] - e_win_arr[i0]) / max(t_win[i1] - t_win[i0], 1e-8)
        p_prod = float(np.mean(p_win_arr[i0:i1 + 1] * (1.0 - p_win_arr[i0:i1 + 1])))
        gamma_v = max(rate_e / max(omega_0 * p_prod, 1e-10), 1e-8)

        omega_vals.append(omega_0)
        gamma_over_ad2.append(gamma_v / max(alpha_decay * (dx_12 ** 2), 1e-10))
        eb_over_ee_1s.append(eb_ee)

    # 2. Sweep `alpha` at fixed `v/c = 0.58` to verify linear `Gamma ~ alpha`.
    well_0 = core.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    eigs_0, modes_0 = solver(mass_default, well_0, 0.0, zero_e, mass_default + 1.5 * omega_default, 14, 55, 7, None, solver_block_size)
    s1_0, s2_0, idx_2p_0 = split_1s_2p(eigs_0, modes_0, omega_default)
    g1_0 = s1_0[0]
    p2_0 = align_in_shell(mult_x(g1_0), s2_0)
    sup_0 = core.normalize(MultiChain(*(a + b for (_, a), (_, b) in zip(g1_0.items(), p2_0.items()))))
    w0_def = float(eigs_0[idx_2p_0] - eigs_0[0])
    m0_s = mv.scalar(np.array([mass_default], dtype=np.float32))

    alpha_vals = np.array([0.25, 0.50, 1.00, 1.50, 2.00])
    gamma_alpha = []
    for a_v in alpha_vals:
        qa = float(np.sqrt(4.0 * np.pi * a_v))
        qa_s = mv.scalar(np.array([qa], dtype=np.float32))
        st_a = list(evolver(well_0, qa, (sup_0, zero_e, zero_e), sponge, 20, 20, True, mass_override=mass_default))
        t_a = np.arange(len(st_a), dtype=float) * dt * 20
        e_a, p_a = [], []
        for st in st_a:
            h_psi = solver.apply_h(st[0], m0_s, well_0, qa_s, st[1])
            ee = float(core.inner(st[0], h_psi).to_array())
            mag = (cubical.d[1] * st[1]) / float(spacing)
            e_a.append(ee + vol_3d * float((st[2].squared().sites.sum() + mag.squared().sites.sum()).to_array()))
            p_a.append(excited_occupancy(core.to_coulomb_gauge(cubical, spacing, qa, st[0], st[1]), s1_0))
        e_a_arr, p_a_arr = np.array(e_a), np.array(p_a)
        rate_a = -(e_a_arr[14] - e_a_arr[3]) / max(t_a[14] - t_a[3], 1e-8)
        p_prod_a = float(np.mean(p_a_arr[3:15] * (1.0 - p_a_arr[3:15])))
        gamma_alpha.append(max(rate_a / max(w0_def * p_prod_a, 1e-10), 1e-8))

    omega_arr = np.array(omega_vals)
    g_ad2_arr = np.array(gamma_over_ad2)
    eb_arr = np.array(eb_over_ee_1s)
    ga_arr = np.array(gamma_alpha)
    slope_log = float(np.polyfit(np.log(omega_arr), np.log(g_ad2_arr), 1)[0])
    print(
        f"Study C (Larmor scaling) done in {time.perf_counter() - t0:.1f}s | "
        f"omega_0={[round(float(x), 3) for x in omega_arr]} | "
        f"Gamma/(alpha*d^2)={[round(float(x), 4) for x in g_ad2_arr]} (log-log slope={slope_log:.2f}, Larmor=3.00) | "
        f"Gamma(alpha)={[round(float(x), 4) for x in ga_arr]} | "
        f"1s E_B/E_E(%)={[round(float(x * 100), 2) for x in eb_arr]}",
        flush=True,
    )

    save_animation(
        render.render_tiles(
            cubical, spacing, anim_vc, [True, True, True], [q1, q1, q1],
            shared_field_exposure=True, radial_boost=True,
        ),
        "self_field_larmor_vc",
        duration_ms=SMOOTH_DURATION_MS,
    )
    save_figure(
        render.draw_larmor_scaling_charts(omega_arr, g_ad2_arr, vc_vals, eb_arr, alpha_vals, ga_arr),
        "self_field_larmor_scaling",
    )
    # checks
    assert 2.2 < slope_log < 3.6, "Larmor log-log frequency slope should track omega_0^3"
    assert np.all(np.diff(ga_arr) > 0.0), "Decay rate Gamma should increase linearly with alpha"
    assert np.all(np.diff(eb_arr) > 0.0), "Spin-polarized 1s E_B/E_E should grow monotonically with (v/c)^2"


def run_double_well() -> None:
    """Study D: 3D double potential well — (1) single-electron radiative tunneling capture into the
    symmetric bonding orbital `sigma_g` vs undamped uncoupled tunneling, and (2) two-electron parallel
    (`up-up`) vs antiparallel (`up-down`) relativistic Breit magnetic spin-spin interaction (`+/- C / R^3`)
    and live coupled 3D magnetic flux topology."""
    from examples.standard_model.self_field import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    t0 = time.perf_counter()
    cubical, solver, ev_1e = _shared_engine()
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    sponge = core.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)

    # --- Part D1: Single-electron radiative molecular bonding (`sigma_g + sigma_u* -> sigma_g`) ---
    half_sep_1e = 1.65
    dw_1e = core.double_well(cubical, spacing, mass_default, omega_default, half_sep_1e, voltage_cap)
    # Solve lowest 16 modes (`8` bonding `sigma_g` + `8` antibonding `sigma_u*`) cleanly.
    eigs_dw, modes_dw = solver(mass_default, dw_1e, 0.0, zero_e, mass_default + 1.1 * omega_default, 16, 85, 7, None, solver_block_size)
    shell_g = modes_dw[:8]
    shell_u = modes_dw[8:16]
    omega_tunnel = float(np.mean(eigs_dw[8:16]) - np.mean(eigs_dw[:8]))

    middles = core.cell_middles(cubical, spacing)
    box = core.smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing))).dual()
    x_w = [core.ctx.include_from_algebra(core.smv.x & core.periodic_displacements(mid, box)) for mid in middles]

    def mult_x(psi: MultiChain) -> MultiChain:
        return MultiChain(*(w * c for w, (_, c) in zip(x_w, psi.items())))

    sigma_g = shell_g[0]
    sigma_u = align_in_shell(mult_x(sigma_g), shell_u)
    psi_left = core.normalize(MultiChain(*(a - b for (_, a), (_, b) in zip(sigma_g.items(), sigma_u.items()))))

    alpha_dw = 1.5
    q_dw = float(np.sqrt(4.0 * np.pi * alpha_dw))
    n_f, n_sub = 96, 24
    times = np.arange(n_f, dtype=float) * dt * n_sub

    st_1e_unc = list(ev_1e(dw_1e, 0.0, (psi_left, zero_e, zero_e), sponge, n_sub, n_f, True))
    st_1e_rad = list(ev_1e(dw_1e, q_dw, (psi_left, zero_e, zero_e), sponge, n_sub, n_f, True))

    x_unc = np.array([float(core.dipole_x(cubical, spacing, st[0]).to_array()) for st in st_1e_unc])
    x_rad = np.array([float(core.dipole_x(cubical, spacing, st[0]).to_array()) for st in st_1e_rad])
    p_u_unc = np.array([excited_occupancy(st[0], shell_g) for st in st_1e_unc])
    p_u_rad = np.array([
        excited_occupancy(core.to_coulomb_gauge(cubical, spacing, q_dw, st[0], st[1]), shell_g)
        for st in st_1e_rad
    ])

    # --- Part D2: Two-electron (`up-up` vs `up-down`) magnetic Breit spin-spin interaction ---
    # Prepare pure `1s_down` and `1s_up` spin eigenstates in a single well via tiny symmetry-breaking `B_z`.
    well_sw = core.harmonic_well(cubical, spacing, mass_default, omega_default, voltage_cap)
    a_tiny = core.external_magnetic_potential(cubical, spacing, 0.02)
    _, modes_sw = solver(mass_default, well_sw, 1.0, a_tiny, mass_default + 1.15 * omega_default, 8, 80, 7, None, solver_block_size)
    spin_down, spin_up = modes_sw[0], modes_sw[4]

    q1 = float(np.sqrt(4.0 * np.pi * alpha_decay))
    q1_s = mv.scalar(np.array([q1], dtype=np.float32))
    vol_b = float(spacing ** 3)

    # Magnetostatic Breit spin-spin cross-energy `U_mag(R) = -integral B_1 . B_2 d^3x` across `R = 2, 4, 6, 8` cells.
    shifts = np.array([1, 2, 3, 4])
    seps = 2.0 * shifts.astype(float)
    u_par, u_anti = [], []
    for sh in shifts:
        p1 = numerical.shift_multichain_x(cubical, spin_down, shift_cells=-int(sh))
        p2_par = numerical.shift_multichain_x(cubical, spin_down, shift_cells=int(sh))
        p2_ant = numerical.shift_multichain_x(cubical, spin_up, shift_cells=int(sh))
        j1 = solver.current(p1, q1_s, zero_e)
        j2_p = solver.current(p2_par, q1_s, zero_e)
        j2_a = solver.current(p2_ant, q1_s, zero_e)
        a1 = numerical.edge_poisson_3d(cubical, spacing, numerical.transverse_edges_3d(cubical, spacing, j1))
        a2_p = numerical.edge_poisson_3d(cubical, spacing, numerical.transverse_edges_3d(cubical, spacing, j2_p))
        a2_a = numerical.edge_poisson_3d(cubical, spacing, numerical.transverse_edges_3d(cubical, spacing, j2_a))
        b1 = (cubical.d[1] * a1) / float(spacing)
        b2_p = (cubical.d[1] * a2_p) / float(spacing)
        b2_a = (cubical.d[1] * a2_a) / float(spacing)
        # Side-by-side parallel spins have `B_1 . B_2 < 0` in each other's core, so `-integral B_1 . B_2 > 0` (repulsive).
        u_par.append(-vol_b * float((b1 * b2_p).sites.sum().to_array()))
        u_anti.append(-vol_b * float((b1 * b2_a).sites.sum().to_array()))

    # Live coupled two-electron 3D Maxwell-Dirac evolution in a `half_sep = 2.0` double well (`up-up` vs `up-down`).
    dw_2e = core.double_well(cubical, spacing, mass_default, omega_default, 2.0, voltage_cap)
    psi_l = numerical.shift_multichain_x(cubical, spin_down, shift_cells=-2)
    psi_r_par = numerical.shift_multichain_x(cubical, spin_down, shift_cells=+2)
    psi_r_ant = numerical.shift_multichain_x(cubical, spin_up, shift_cells=+2)
    j_l = solver.current(psi_l, q1_s, zero_e)
    a_par0 = numerical.edge_poisson_3d(cubical, spacing, numerical.transverse_edges_3d(cubical, spacing, j_l + solver.current(psi_r_par, q1_s, zero_e)))
    a_ant0 = numerical.edge_poisson_3d(cubical, spacing, numerical.transverse_edges_3d(cubical, spacing, j_l + solver.current(psi_r_ant, q1_s, zero_e)))

    ev_2e = core.make_two_electron_evolver(cubical, spacing, mass_default, dt, n_passes)
    e_l0 = core.initial_electric(cubical, spacing, q1, psi_l)
    e_par0 = e_l0 + core.initial_electric(cubical, spacing, q1, psi_r_par)
    e_ant0 = e_l0 + core.initial_electric(cubical, spacing, q1, psi_r_ant)
    st_2e_par = list(ev_2e(dw_2e, q1, ((psi_l, psi_r_par), a_par0, e_par0), sponge, n_sub, n_f, False))
    st_2e_ant = list(ev_2e(dw_2e, q1, ((psi_l, psi_r_ant), a_ant0, e_ant0), sponge, n_sub, n_f, False))

    # Measure total magnetic energy difference `E_B(up-up)` vs `E_B(up-down)` along the live evolution.
    eb_par_end = 0.5 * vol_b * float((((cubical.d[1] * st_2e_par[-1][1]) / float(spacing)).squared().sites.sum()).to_array())
    eb_ant_end = 0.5 * vol_b * float((((cubical.d[1] * st_2e_ant[-1][1]) / float(spacing)).squared().sites.sum()).to_array())
    u_par_arr, u_anti_arr = np.array(u_par), np.array(u_anti)
    print(
        f"Study D (Double well & 2e spins) done in {time.perf_counter() - t0:.1f}s | "
        f"omega_tunnel={omega_tunnel:.4f} | "
        f"1e p(sigma_u*) end: unc={p_u_unc[-1]:.3f}, rad={p_u_rad[-1]:.3f} | "
        f"1e |<x>| tail: unc={np.max(np.abs(x_unc[-20:])):.3f}, rad={np.max(np.abs(x_rad[-20:])):.3f} | "
        f"U_Breit(up-up)={[round(float(x), 5) for x in u_par_arr]} | "
        f"U_Breit(up-down)={[round(float(x), 5) for x in u_anti_arr]} | "
        f"live E_B end: up-up={eb_par_end:.5f}, up-down={eb_ant_end:.5f}",
        flush=True,
    )

    save_animation(
        render.render_tiles(
            cubical, spacing, [st_1e_unc, st_1e_rad, st_2e_par, st_2e_ant], [True, True, True, True],
            [0.0, q_dw, q1, q1], shared_field_exposure=False, radial_boost=True,
        ),
        "self_field_double_well",
        duration_ms=SMOOTH_DURATION_MS,
    )
    save_figure(
        render.draw_double_well_charts(times, x_unc, x_rad, p_u_unc, p_u_rad, seps, u_par_arr, u_anti_arr),
        "self_field_double_well_curves",
    )
    # checks
    assert p_u_rad[-1] < p_u_unc[-1] - 0.15, "Self-field should radiatively capture tunneling electron into sigma_g"
    assert u_par_arr[0] < 0.0 and u_anti_arr[0] > 0.0, "Overlapping cores should show Fermi-contact ferromagnetic sign"
    assert u_par_arr[1] > 0.0 and u_anti_arr[1] < 0.0, "Separated side-by-side dipoles should flip to dipole-dipole sign"
    assert eb_par_end > eb_ant_end * 1.15, "Live 2e parallel spins should carry larger magnetic field energy"


def run_logistic_universality() -> None:
    """Study E: Initial ground-state admixture sweep over four orders of magnitude (`p_0 = 1e-4 .. 1e-1`)
    under transverse-only self-field feedback in an anharmonic 3D softened Coulomb well (detuning upward
    `2p -> 3d/2s` self-absorption so the `2p_{1/2} -> 1s` transition stays cleanly two-state). Tests whether
    all four decay curves collapse onto one universal curve under time translation `t - t_half`, and compares
    the shift rate `gamma_shift` against the independent radiated-power rate `gamma_rad = 4 * (-dE_tot/dt) / omega_0`
    and local half-transfer slope `gamma_slope = 4 * (dp_1s/dt)`."""
    from examples.standard_model.self_field import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    t0 = time.perf_counter()
    cubical, solver, evolver = _shared_engine()
    well = core.coulomb_well(cubical, spacing, z_charge=1.85, r_soft=1.10)
    zero_e = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()
    sponge = core.radial_sponge(cubical, spacing, sponge_inner, sponge_strength)

    alpha_log = 1.10
    q_log = float(np.sqrt(4.0 * np.pi * alpha_log))
    q_log_s = mv.scalar(np.array([q_log], dtype=np.float32))
    m_s = mv.scalar(np.array([mass_default], dtype=np.float32))
    vol_3d = float(0.5 * (spacing ** 3))

    middles = core.cell_middles(cubical, spacing)
    box = core.smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing))).dual()
    x_w = [core.ctx.include_from_algebra(core.smv.x & core.periodic_displacements(mid, box)) for mid in middles]

    def mult_x(psi: MultiChain) -> MultiChain:
        return MultiChain(*(w * c for w, (_, c) in zip(x_w, psi.items())))

    # Tightly converge bare parity-pure `1s` and `2p_{1/2}` modes so even `p_0 = 1e-4` starts cleanly with
    # exact parity separation and negligible leakage into `2s` or `3d`.
    target_e = mass_default + 0.85
    eigs_0, modes_0 = solver(mass_default, well, 0.0, zero_e, target_e, 16, 150, 7, None, solver_block_size)
    shell_1s_0 = modes_0[:8]
    shell_2p_0 = [modes_0[i] for i in range(8, len(eigs_0)) if eigs_0[i] < eigs_0[8] + 0.02]
    ground_1s = shell_1s_0[0]
    dipole_2p = align_in_shell(mult_x(ground_1s), shell_2p_0)
    omega_0 = float(eigs_0[8] - eigs_0[0])

    p0_vals = np.array([1e-4, 1e-3, 1e-2, 1e-1], dtype=float)
    # 84 frames x 165 substeps x 0.14 = T = 1940.4 (carries all 4 decades at `alpha = 1.1` through `p = 0.50` and tail).
    n_f, n_sub = 84, 165
    times = np.arange(n_f, dtype=float) * dt * n_sub

    all_states: list[list[core.State]] = []
    p1s_curves: list[np.ndarray] = []
    t_halfs: list[float] = []
    gamma_rads: list[float] = []
    gamma_slopes: list[float] = []
    max_p_hi: list[float] = []

    for p0 in p0_vals:
        c1 = float(np.sqrt(p0))
        c2 = float(np.sqrt(1.0 - p0))
        init_psi = core.normalize(MultiChain(*(c1 * a + c2 * b for (_, a), (_, b) in zip(ground_1s.items(), dipole_2p.items()))))
        states = list(evolver(well, q_log, (init_psi, zero_e, zero_e), sponge, n_sub, n_f, True))
        all_states.append(states)
        p1s, p_hi_track, e_tot = [], [], []
        for st in states:
            cg = core.to_coulomb_gauge(cubical, spacing, q_log, st[0], st[1])
            occ_1s = 1.0 - excited_occupancy(cg, shell_1s_0)
            occ_2p = sum(float(core.inner(m, cg).to_array()) ** 2 for m in shell_2p_0)
            p1s.append(occ_1s)
            p_hi_track.append(max(0.0, 1.0 - occ_1s - occ_2p))
            ee = float(core.inner(st[0], solver.apply_h(st[0], m_s, well, q_log_s, st[1])).to_array())
            mag = (cubical.d[1] * st[1]) / float(spacing)
            e_tot.append(ee + vol_3d * float((st[2].squared().sites.sum() + mag.squared().sites.sum()).to_array()))
        p1s_arr = np.array(p1s)
        e_tot_arr = np.array(e_tot)
        p1s_curves.append(p1s_arr)
        max_p_hi.append(float(np.max(p_hi_track)))

        # Interpolate exact crossing time `t_half` where `p_1s` crosses `0.50`.
        above = np.flatnonzero(p1s_arr >= 0.50)
        if len(above) > 0 and above[0] > 0:
            idx = int(above[0])
            frac = (0.50 - p1s_arr[idx - 1]) / max(p1s_arr[idx] - p1s_arr[idx - 1], 1e-12)
            th = float(times[idx - 1] + frac * (times[idx] - times[idx - 1]))
            # Exact radiated power `-dE_tot / dt` and local slope `dp_1s / dt` across a 5-frame window around `t_half`.
            w0, w1 = max(idx - 2, 0), min(idx + 3, n_f)
            p_rad_mid = float(-np.polyfit(times[w0:w1], e_tot_arr[w0:w1], 1)[0])
            dp_dt_mid = float(np.polyfit(times[w0:w1], p1s_arr[w0:w1], 1)[0])
        else:
            th = float(times[-1])
            p_rad_mid = 0.0
            dp_dt_mid = 0.0
        t_halfs.append(th)
        gamma_rads.append(4.0 * p_rad_mid / max(omega_0, 1e-8))
        gamma_slopes.append(4.0 * dp_dt_mid)

    t_halfs_arr = np.array(t_halfs)
    logits = np.log((1.0 - p0_vals) / p0_vals)
    slope_t, _ = np.polyfit(logits, t_halfs_arr, 1)
    gamma_shift = float(1.0 / max(slope_t, 1e-8))
    gamma_rad_mean = float(np.mean(gamma_rads))
    gamma_slope_mean = float(np.mean(gamma_slopes))

    # Measure RMS discrepancy among the time-shifted curves over `t - t_half in [-180, +240]`.
    grid_dt = np.linspace(-180.0, 240.0, 71)
    interp_curves = np.array([np.interp(grid_dt, times - th, curve) for th, curve in zip(t_halfs_arr, p1s_curves)])
    collapse_rms = float(np.sqrt(np.mean(np.var(interp_curves, axis=0))))

    print(
        f"Study E (Coulomb logistic universality, alpha={alpha_log:.1f}) done in {time.perf_counter() - t0:.1f}s | omega_0={omega_0:.4f} | "
        f"t_half={[round(float(x), 1) for x in t_halfs_arr]} | p1s_end={[round(float(c[-1]), 3) for c in p1s_curves]} | "
        f"max_p_hi={[round(x, 3) for x in max_p_hi]} | "
        f"gamma_shift={gamma_shift:.4f}, gamma_slope={gamma_slope_mean:.4f}, gamma_rad={gamma_rad_mean:.4f} "
        f"(per-seed gamma_rad={[round(float(x), 4) for x in gamma_rads]}, "
        f"gamma_slope={[round(float(x), 4) for x in gamma_slopes]}) | collapse_rms={collapse_rms:.4f}",
        flush=True,
    )

    save_animation(
        render.render_tiles(
            cubical, spacing, all_states, [True, True, True, True], [q_log] * 4,
            shared_field_exposure=True, radial_boost=True,
        ),
        "self_field_logistic",
        duration_ms=SMOOTH_DURATION_MS,
    )
    save_figure(
        render.draw_logistic_universality_charts(times, p0_vals, p1s_curves, t_halfs_arr, gamma_shift, gamma_rad_mean),
        "self_field_logistic_universality",
    )
    # checks
    assert np.all(np.diff(t_halfs_arr) < 0.0), "Larger initial 1s admixture should reach half-transfer earlier"
    assert collapse_rms < 0.03, "Shifted curves across four decades of p_0 should collapse onto one master curve"
    assert np.max(max_p_hi) < 0.18, "Anharmonic Coulomb well should suppress upward harmonic-ladder pumping"
    assert 0.75 < gamma_rad_mean / max(gamma_slope_mean, 1e-8) < 1.25, "Radiated-power gamma_rad should match local half-transfer slope"
    assert gamma_shift > 0.0 and gamma_rad_mean > 0.0, "Both shift rate and radiated-power rate should be positive"


ENTRY_POINTS = {
    "core": run_core,
    "triggered": run_triggered_decay,
    "logistic": run_logistic_universality,
    "zeeman": run_zeeman_dynamics,
    "larmor": run_larmor_scaling,
    "double_well": run_double_well,
    "settling": diagnose_long_settling,
}


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for the 3D GPU Maxwell–Dirac experimental suite:
    `python -m examples.standard_model.self_field.scenarios [core|triggered|logistic|zeeman|larmor|double_well|settling|all]`."""
    args = sys.argv[1:] if argv is None else argv
    selected = list(ENTRY_POINTS) if ("all" in args) else (args or ["core"])
    unknown = [name for name in selected if name not in ENTRY_POINTS]
    if unknown:
        raise SystemExit(f"Unknown study {unknown}; choose from {list(ENTRY_POINTS) + ['all']}")
    for name in selected:
        ENTRY_POINTS[name]()


if __name__ == "__main__":
    main()
