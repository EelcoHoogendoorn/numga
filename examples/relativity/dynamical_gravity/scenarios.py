"""Scenarios for dimension-agnostic local symplectic dynamical gravity.

Runs 2+1D and 3+1D nonlinear vacuum gravitational waves, checks the 4+1D relativistic mass shell with
the same dimension-agnostic `core.py` instantiated across Lorentzian spacetime algebras
`Algebra('x+y+t-')`, `Algebra('x+y+z+t-')`, and `Algebra('x+y+z+w+t-')`, and evolves symmetric 3+1D
WebGPU gravitating Skyrmion deuteron fusion and matter–antimatter annihilation with curved ray tracing.
"""

from __future__ import annotations

import argparse
import gc
import time

import jax
import jax.numpy as jnp
import numpy as np

from examples import instantiate
from numga import Algebra, stack
from numga.backend.jax import JaxContext


class JaxContext32(JaxContext):
    """Single-precision JAX context for high-resolution 3+1D GPU scenarios."""

    def __init__(self, algebra: Algebra, dtype: object = np.float32, *, execution: str = "dense") -> None:
        super().__init__(algebra, dtype=np.float32, execution=execution)


def core_for(signature: str, single_precision: bool = False):
    """Instantiates `dynamical_gravity.core` in `signature` with `float64` or `float32` JAX execution."""
    context = JaxContext32 if single_precision else JaxContext
    return instantiate("examples.relativity.dynamical_gravity.core", Algebra(signature), context)


def colliding_waves_2d_setup(
    n_grid: int,
    length: float,
    amplitude: float,
):
    """Scene data for 2+1D colliding vacuum gravitational waves on a periodic `Cubical` torus:
    returns `(topology, edge_steps, cell_volume, initial_state)` as typed GA vertex fields."""
    core2 = core_for("x+y+t-")
    lattice, state0 = core2.colliding_waves((n_grid, n_grid), (length, length), amplitude)
    return lattice.topology, lattice.edge_steps, lattice.cell_volume, state0[:6]


def plane_wave_4d_setup(
    nx: int,
    nw: int,
    lx: float,
    lw: float,
    amplitude: float,
):
    """Scene data for a 4+1D Kaluza–Klein graviton plane wave on a periodic `(x, w)` `Cubical` torus:
    returns `(topology, edge_steps, cell_volume, initial_state)` as typed GA vertex fields."""
    core4 = core_for("x+y+z+w+t-")
    lattice, state0 = core4.plane_wave((nx, nw), (lx, lw), (1, 1), amplitude, (0, 3))
    return lattice.topology, lattice.edge_steps, lattice.cell_volume, state0[:6]


def vacuum_waves_2d(
    n_grid: int = 24,
    length: float = 8.0,
    amplitude: float = 0.10,
    time_step: float = 0.04,
    stride: int = 4,
    n_frames: int = 48,
):
    """2+1D nonlinear colliding gravitational waves on a periodic `Cubical` square torus."""
    core2 = core_for("x+y+t-")
    lattice, state0 = core2.colliding_waves((n_grid, n_grid), (length, length), amplitude)
    states = list(
        core2.evolve(
            lattice, state0, time_step, stride, n_frames, 6,
            0.0, 0.0, core2.zero_scalar, None, 0.0, 0.0, 0.0,
        )
    )
    diags = [core2.diagnostics(lattice, st, 0.0, 0.0, core2.zero_scalar) for st in states]
    return core2, lattice, states, diags


def vacuum_waves_3d(
    n_grid: int = 12,
    length: float = 8.0,
    amplitude: float = 0.10,
    time_step: float = 0.05,
    stride: int = 5,
    n_frames: int = 48,
):
    """3+1D nonlinear colliding gravitational waves across three orthogonal slices on a `Cubical` torus."""
    core3 = core_for("x+y+z+t-")
    lattice, state0 = core3.colliding_waves((n_grid, n_grid, n_grid), (length, length, length), amplitude)
    states = list(
        core3.evolve(
            lattice, state0, time_step, stride, n_frames, 6,
            0.0, 0.0, core3.zero_scalar, None, 0.0, 0.0, 0.0,
        )
    )
    diags = [core3.diagnostics(lattice, st, 0.0, 0.0, core3.zero_scalar) for st in states]
    return core3, lattice, states, diags


def dispersion_4d(
    nx: int = 8,
    nw: int = 6,
    lx: float = 8.0,
    lw: float = 4.0,
    n_x: int = 1,
    n_w: int = 1,
    time_step: float = 0.05,
    n_steps: int = 120,
) -> tuple[float, float]:
    """Measures the 4+1D Kaluza–Klein graviton oscillation frequency against the discrete relativistic shell."""
    core4 = core_for("x+y+z+w+t-")
    lattice, state0 = core4.plane_wave((nx, nw), (lx, lw), (n_x, n_w), 1e-4, (0, 3))
    states = list(
        core4.evolve(
            lattice, state0, time_step, 1, n_steps + 1, 6,
            0.0, 0.0, core4.zero_scalar, None, 0.0, 0.0, 0.0,
        )
    )
    center = (nx // 2) * nw + (nw // 2)
    signal = np.array([
        float(np.asarray((core4.basis_planes[1] & st.coframe_steps[1]).to_array())[center]) - 1.0
        for st in states
    ])
    ts = np.arange(len(signal), dtype=np.float64) * time_step
    crossings = np.where(signal[:-1] * signal[1:] < 0.0)[0]
    t_zero = [ts[i] - signal[i] * time_step / (signal[i + 1] - signal[i]) for i in crossings]
    omega_measured = float(np.pi / np.mean(np.diff(t_zero))) if len(t_zero) >= 2 else 0.0
    hx, hw = lx / nx, lw / nw
    kx = 2.0 * np.pi * n_x / lx
    kw = 2.0 * np.pi * n_w / lw
    omega_exact = float(np.sqrt((2.0 * np.sin(0.5 * kx * hx) / hx) ** 2
                                + (2.0 * np.sin(0.5 * kw * hw) / hw) ** 2))
    return omega_measured, omega_exact


def binary_inspiral_3d(
    n_grid: int = 32,
    length: float = 78.0,
    separation: float = 27.0,
    u0_pair: tuple[float, float] = (0.048, 0.048),
    mass: float = 1.0,
    quartic: float = 40.0,
    orbit_factor: float = 0.86,
    infall_fraction: float = 0.03,
    time_step: float = 0.16,
    stride: int = 24,
    n_frames: int = 128,
    r_in_frac: float = 0.68,
    r_out_frac: float = 0.98,
    sigma_max: float = 0.28,
    eps_ko: float = 0.0,
    eps_ko_matter: float = 0.0,
    kappa_gh: float = 0.04,
    pixels: int = 360,
    name: str = "symplectic_gravity_inspiral_3d",
):
    """3+1D compact two-species boson-star inspiral, coalescence, and smooth spinning ringdown.

    Two independent `U(1) x U(1)` scalar species share one `SO(4)` quartic self-interaction so they
    interact solely through Einstein gravity during inspiral (no scalar interference bridge) and stay
    comfortably below the Kaup maximum mass after coalescence, producing a smooth, non-collapsing
    ringdown with pronounced mutual Einstein-crescent lensing.
    """
    t0 = time.perf_counter()
    core3 = core_for("x+y+z+t-", single_precision=True)
    lattice, state0, profiles = core3.binary_boson_stars(
        n_grid=n_grid, length=length, separation=separation, u0_pair=u0_pair,
        mass=mass, quartic=quartic, orbit_factor=orbit_factor, infall_fraction=infall_fraction,
        two_species=True, outer_sponge=True, r_in_frac=r_in_frac, r_out_frac=r_out_frac,
    )
    m_tot = profiles[0].mass_adm + profiles[1].mass_adm
    print(
        f"3+1D Two-Species Binary ({n_grid}^3, float32, devices={jax.devices()}): "
        f"M1={profiles[0].mass_adm:.3f} (R={profiles[0].r_half:.1f}, N0={np.exp(profiles[0].nu[0]):.3f}), "
        f"M2={profiles[1].mass_adm:.3f} (R={profiles[1].r_half:.1f}, N0={np.exp(profiles[1].nu[0]):.3f}), "
        f"M_tot={m_tot:.3f}, sep={separation:.1f}, L={length:.1f}",
        flush=True,
    )
    sponge_data = core3.spherical_sponge(lattice, length, profiles, r_in_frac, r_out_frac, sigma_max)

    diag_fn = jax.jit(lambda st: core3.diagnostics(lattice, st, mass, quartic, core3.zero_scalar))
    diags = []
    crashed = False
    t_sim = time.perf_counter()
    for idx, st in enumerate(
        core3.evolve(
            lattice, state0, time_step, stride, n_frames, 6,
            mass, quartic, core3.zero_scalar, sponge_data, eps_ko, eps_ko_matter, kappa_gh,
        )
    ):
        dg = diag_fn(st)
        jax.block_until_ready(dg.lapse.kernel)
        n_min = float(np.asarray(dg.lapse.batch().min().to_array()))
        hc_rms = float(np.sqrt(np.mean(np.asarray(dg.hamiltonian_constraint.to_array()) ** 2)))
        if not (np.isfinite(n_min) and np.isfinite(hc_rms) and n_min > 0.08):
            print(
                f"  [stopped early at frame {idx + 1}/{n_frames} (t={idx * time_step * stride:5.1f}): "
                f"N_min={n_min:.3f}, H_rms={hc_rms:.2e}]",
                flush=True,
            )
            crashed = True
            break
        diags.append(dg)
        if idx > 0 and (idx % 20 == 0 or idx == n_frames - 1):
            print(
                f"  frame {idx + 1:3d}/{n_frames} (t={idx * time_step * stride:5.1f}, "
                f"{time.perf_counter() - t_sim:5.1f}s) | N_min={n_min:.3f} | H_rms={hc_rms:.2e}",
                flush=True,
            )

    from examples.relativity.dynamical_gravity import render

    mid = 0.5 * length
    view = render.locked_view(
        target=(mid, mid, mid),
        distance=0.92 * length,
        azimuth=0.55,
        elevation=0.38,
        half_angle=0.40,
        reach=1.85 * length,
        shape=(pixels, pixels),
    )
    t_ren = time.perf_counter()
    frames = render.render_binary_frames(core3, lattice.topology.shape, diags, length, m_tot, r_in_frac, view)
    print(f"  rendered {len(frames)} frames ({pixels}x{pixels}, 2x2 SS + 2x cubic) in {time.perf_counter() - t_ren:.1f}s", flush=True)

    from examples.util.animation import SMOOTH_DURATION_MS, save_animation
    out_name = f"{name}_crashed_f{len(diags)}of{n_frames}" if crashed else name
    gif_path = save_animation(frames, out_name, duration_ms=SMOOTH_DURATION_MS, colors=128)
    diag_path = render.save_binary_diagnostics(lattice.topology.shape, diags, length, time_step * stride, r_in_frac, f"{out_name}_diag")
    print(f"Saved {gif_path} and {diag_path} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    del diags, frames
    gc.collect()
    return gif_path, diag_path


def skyrme_inspiral_3d(
    n_grid: int = 64,
    length: float = 64.0,
    separation: float = 20.0,
    c2: float = 0.0218,
    c4: float = 0.28,
    m_pi: float = 0.0,
    orbit_factor: float = 1.15,
    infall_fraction: float = 0.0,
    relative_isospin_z: float = 1.00,
    baryon_per_cluster: int = 1,
    baryon_signs: tuple[int, int] = (1, 1),
    isospin_axis: str = "z",
    auto_circular: bool = False,
    time_step: float = 0.145,
    stride: int = 50,
    n_frames: int = 300,
    warmup_time: float = 14.5,
    n_fixed_point: int = 4,
    r_in_frac: float = 0.74,
    r_out_frac: float = 0.98,
    sigma_max: float = 0.16,
    eps_ko: float = 0.0,
    eps_ko_chiral: float = 0.0,
    kappa_gh: float = 0.04,
    gamma_chiral: float = 0.0,
    crop_frac: float = 0.66,
    pixels: int = 340,
    azimuth: float = 0.42,
    elevation: float = 0.54,
    distance_frac: float = 0.78,
    supersample: int = 2,
    panel_mode: str = "3d",
    outer_grid: int = 0,
    outer_ratio: int = 4,
    pion_glow: float | None = None,
    cache_dir: str | None = None,
    save_volumes: bool = False,
    name: str = "dynamical_gravity_inspiral_3d",
):
    """High-resolution 3+1D gravitating Skyrmion inspiral, `B = 1 + 1 -> 2` deuteron fusion (or `p + pbar` annihilation), and ringdown."""
    import os
    from pathlib import Path
    from examples.relativity.dynamical_gravity import render, skyrme_gpu as gpu

    t0 = time.perf_counter()
    eng = gpu.EinsteinSkyrmeGPU(
        n_grid=n_grid, length=length, c2=c2, c4=c4, m_pi=m_pi,
        rho_torus=0.0, kappa_gh=kappa_gh, gamma_chiral=gamma_chiral, use_sponge=True,
    )

    v_orb_override = None
    v_circ_info = ""
    if auto_circular and orbit_factor > 0.0:
        st_rest, sp_rest, prof_r = gpu.build_skyrmion_binary_state(
            n_grid=n_grid, length=length, separation=separation, c2=c2, c4=c4, m_pi=m_pi,
            orbit_factor=0.0, infall_fraction=0.0, relative_isospin_z=relative_isospin_z,
            baryon_per_cluster=baryon_per_cluster, baryon_signs=baryon_signs, isospin_axis=isospin_axis,
            r_in_frac=r_in_frac, r_out_frac=r_out_frac, sigma_max=sigma_max,
        )
        eng.active = 0
        eng.upload_state(st_rest)
        eng.upload_sponge(sp_rest)
        bt_cal = 0.20 * eng.prepare_observables(b_thresh=0.0)["b_max"]
        q0 = eng.prepare_observables(b_thresh=bt_cal)["qsep"]
        dt_cal = min(time_step, 0.12)
        n_cal = 32
        t_cal = dt_cal * n_cal
        eng.advance(n_cal, dt_cal, n_fixed_point=n_fixed_point, eps_ko=eps_ko, eps_ko_chiral=eps_ko_chiral)
        q1 = eng.prepare_observables(b_thresh=bt_cal)["qsep"]
        a_rel = max(-2.0 * (q1 - q0) / (t_cal * t_cal), 1e-6)
        v_circ = 0.5 * float(np.sqrt(q0 * a_rel))
        v_newt = float(np.sqrt(prof_r.mass_adm / max(2.0 * separation, 1e-6)))
        v_orb_override = orbit_factor * v_circ
        v_circ_info = f", v_circ={v_circ:.4f} ({v_circ/max(v_newt,1e-8):.2f}xNewt), v_orb={v_orb_override:.4f}"

    state0, sponge_vec4, prof = gpu.build_skyrmion_binary_state(
        n_grid=n_grid, length=length, separation=separation, c2=c2, c4=c4, m_pi=m_pi,
        orbit_factor=orbit_factor, infall_fraction=infall_fraction,
        relative_isospin_z=relative_isospin_z, baryon_per_cluster=baryon_per_cluster,
        baryon_signs=baryon_signs, isospin_axis=isospin_axis, v_orb_override=v_orb_override,
        r_in_frac=r_in_frac, r_out_frac=r_out_frac, sigma_max=sigma_max,
    )
    b_scale_mass = float(baryon_per_cluster) * (0.95 if baryon_per_cluster == 2 else 1.0)
    m_tot = 2.0 * b_scale_mass * prof.mass_adm
    h = length / n_grid
    dt_frame = time_step * stride
    n_warmup_frames = int(round(max(warmup_time, 0.0) / dt_frame))
    n_total_frames = n_warmup_frames + n_frames
    print(
        f"3+1D WebGPU Einstein–Skyrme ({n_grid}^3, h={h:.3f}, R_half={prof.r_half:.2f}={prof.r_half/h:.2f}h, "
        f"sep={separation:.1f}={separation/prof.r_half:.2f}R, 2M={m_tot:.3f}, N(0)={np.exp(prof.nu[0]):.3f}, "
        f"signs={baryon_signs}, iso={isospin_axis}:{relative_isospin_z:.2f}, ofac={orbit_factor:.2f}{v_circ_info}, "
        f"dt={time_step:.3f}, stride={stride}, warmup={n_warmup_frames}f/{n_warmup_frames*dt_frame:.1f}, "
        f"rec={n_frames}f, T={dt_frame*(n_total_frames-1):.1f})",
        flush=True,
    )

    eng.active = 0
    eng.upload_state(state0)
    eng.upload_sponge(sponge_vec4)

    eng_outer = None
    outer_sub_cnt = 0
    if outer_grid > 0 and outer_ratio >= 2:
        outer_len = float(outer_grid) * float(outer_ratio) * h
        eng_outer = gpu.EinsteinSkyrmeGPU(
            n_grid=outer_grid, length=outer_len, c2=0.0, c4=0.0, m_pi=0.0,
            rho_torus=0.0, kappa_gh=kappa_gh, gamma_chiral=0.0, use_sponge=True,
        )
        st_out0, sp_out0, _ = gpu.build_skyrmion_binary_state(
            n_grid=outer_grid, length=outer_len, separation=separation, c2=c2, c4=c4, m_pi=m_pi,
            orbit_factor=orbit_factor, infall_fraction=infall_fraction,
            relative_isospin_z=relative_isospin_z, baryon_per_cluster=baryon_per_cluster,
            baryon_signs=baryon_signs, isospin_axis=isospin_axis, v_orb_override=v_orb_override,
            r_in_frac=0.76, r_out_frac=0.97, sigma_max=sigma_max, vacuum_only=True,
        )
        eng_outer.active = 0
        eng_outer.upload_state(st_out0)
        eng_outer.upload_sponge(sp_out0)
        # Disable static gravity damping on inner rim (`sp.x = 0`, keeping chiral pion sponge `sp.w > 0`)
        # because `sync_inner_rim` relaxes the inner gravity rim smoothly to `eng_outer`.
        sp_chiral_only = sponge_vec4.copy()
        sp_chiral_only[..., 0] = 0.0
        eng.upload_sponge(sp_chiral_only)
        eng.inject_into_outer(
            eng_outer, scale_ratio=outer_ratio,
            r_core=0.42 * (0.5 * length), r_hand=0.64 * (0.5 * length), relax=1.0,
        )
        print(f"  + Coupled outer 3+1D vacuum wave box: {outer_grid}^3, L_out={outer_len:.1f}, h_out={outer_ratio * h:.2f}", flush=True)

    obs0 = eng.prepare_observables(b_thresh=0.0)
    b_scale = max(obs0["b_max"] * 0.88, 1e-6)
    b_thresh = 0.20 * obs0["b_max"]
    obs0 = eng.prepare_observables(b_thresh=b_thresh)
    n_min_init = obs0["n_min"]
    n_sponge_edge = 1.0 - float(sponge_vec4[n_grid // 2, n_grid // 2, 0, 2])
    is_antimatter = (baryon_signs[0] * baryon_signs[1]) < 0
    eff_pion_glow = (0.72 if is_antimatter else 0.0) if pion_glow is None else float(pion_glow)

    mid = 0.5 * length
    view = gpu.locked_view(
        target=(mid, mid, mid),
        distance=distance_frac * length,
        azimuth=azimuth,
        elevation=elevation,
        half_angle=0.38,
        reach=1.85 * length,
        shape=(pixels, pixels),
    )
    r_eff = prof.r_half * (1.25 if baryon_per_cluster == 2 else 1.0)
    opacity = 3.8 / max(r_eff, 1.0)
    r_blend = (max(0.56, r_in_frac - 0.02), 0.94)

    wave_n = outer_grid if eng_outer is not None else n_grid
    wave_h = (outer_ratio * h) if eng_outer is not None else h
    wave_mid = 0.5 * wave_n * wave_h
    obs_off = int(round((0.62 * 0.76 * wave_mid) / wave_h))
    obs_c = wave_n // 2
    obs_x = min(wave_n - 2, obs_c + obs_off)
    obs_y = min(wave_n - 2, obs_c + obs_off)

    frames_3d = []
    eq_slices = []
    vol_readings, vol_diag, vol_off = [], [], []
    eff_cache_dir = cache_dir if cache_dir is not None else os.environ.get("NUMGA_SIM_CACHE")
    baryons, baryons_abs, n_mins, seps, angs, h_obs = [], [], [], [], [], []
    prev_ang = None
    acc_deg = 0.0
    t_sim_acc = 0.0
    t_ren_acc = 0.0

    for f_idx in range(n_total_frames):
        if f_idx > 0:
            ts0 = time.perf_counter()
            if eng_outer is None:
                eng.advance(stride, time_step, n_fixed_point=n_fixed_point, eps_ko=eps_ko, eps_ko_chiral=eps_ko_chiral)
            else:
                outer_sub_cnt = eng.advance_coupled(
                    eng_outer, scale_ratio=outer_ratio, sub_cnt=outer_sub_cnt,
                    n_steps=stride, dt=time_step,
                    r_core=0.42 * mid, r_hand=0.64 * mid, relax=0.65,
                    n_fixed_point=n_fixed_point, eps_ko=eps_ko, eps_ko_chiral=eps_ko_chiral,
                )
            obs = eng.prepare_observables(b_thresh=b_thresh)
            obs_w = eng_outer.read_eq_slice_only() if eng_outer is not None else obs
            t_sim_acc += time.perf_counter() - ts0
        else:
            obs = obs0
            obs_w = eng_outer.read_eq_slice_only() if eng_outer is not None else obs0

        if f_idx >= n_warmup_frames:
            tr0 = time.perf_counter()
            if is_antimatter:
                well_cur = max((1.0 - obs["n_min"]) - n_sponge_edge, 0.0)
                well_ref = max((1.0 - n_min_init) - n_sponge_edge, 1e-4)
                m_eff = m_tot * float(np.clip(well_cur / well_ref, 0.0, 1.4))
            else:
                m_eff = m_tot
            frame = eng.render_frame(
                view, b_scale=b_scale, m_tot=m_eff, r_blend_fracs=r_blend,
                level=0.26, depth_of_glass=0.36, opacity=opacity,
                web_spacing_frac=0.20, web_width=1.05, web_strength=0.38,
                pion_glow=eff_pion_glow, supersample=supersample, upsample_2x=True,
            )
            t_ren_acc += time.perf_counter() - tr0
            frames_3d.append(frame)
            eq_slices.append(dict(
                eq_htt=obs_w["eq_htt"], eq_lapse=obs_w["eq_lapse"],
                eq_baryon=obs["eq_baryon"], eq_ktt=obs_w["eq_ktt"],
            ))
            if eff_cache_dir and save_volumes:
                vols = eng.download_render_volumes()
                vol_readings.append(vols["readings"])
                vol_diag.append(vols["opt_diag"])
                vol_off.append(vols["opt_off"])

        ang = obs["ang_deg"]
        if obs["sep"] > 0.05 and prev_ang is not None:
            acc_deg += ((ang - prev_ang + 90.0) % 180.0) - 90.0
        if obs["sep"] > 0.05:
            prev_ang = ang
        baryons.append(obs["baryon"])
        baryons_abs.append(obs["b_abs"])
        n_mins.append(obs["n_min"])
        seps.append(obs["sep"])
        angs.append(acc_deg)
        eq_h = obs_w["eq_htt"]
        h_obs.append(0.5 * float(eq_h[obs_x, obs_c] - eq_h[obs_c, obs_y]))

        if f_idx == 0 or (f_idx + 1) % 24 == 0 or f_idx == n_total_frames - 1:
            t_cur = f_idx * dt_frame
            ms_st = 1000.0 * t_sim_acc / max(1, f_idx * stride)
            ms_fr = 1000.0 * t_ren_acc / max(1, len(frames_3d))
            tag = "REC" if f_idx >= n_warmup_frames else "WRM"
            b_str = f"B={obs['baryon']:+.3f}(|B|={obs['b_abs']:.2f})" if is_antimatter else f"B={obs['baryon']:.3f}"
            print(
                f"  [{tag}] f={f_idx + 1:3d}/{n_total_frames} t={t_cur:5.1f} | {b_str} "
                f"deg={acc_deg:+6.1f} sep={obs['sep']:5.2f} qsep={obs['qsep']:5.2f} N_min={obs['n_min']:.3f} "
                f"com=({obs['cx']:+.3f},{obs['cy']:+.3f}) | {ms_st:.2f} ms/step, {ms_fr:.1f} ms/frame",
                flush=True,
            )
        if not (np.isfinite(obs["n_min"]) and np.isfinite(obs["baryon"]) and obs["n_min"] > 0.08):
            print(f"  [stopped early at frame {f_idx + 1}: N_min={obs['n_min']:.3f}, B={obs['baryon']:.3f}]", flush=True)
            break

    if not frames_3d:
        frames_3d.append(eng.render_frame(view, b_scale=b_scale, m_tot=m_tot, r_blend_fracs=r_blend, supersample=1, upsample_2x=True))
        eq_slices.append(dict(eq_htt=obs0["eq_htt"], eq_lapse=obs0["eq_lapse"], eq_baryon=obs0["eq_baryon"], eq_ktt=obs0["eq_ktt"]))

    times = np.arange(len(seps), dtype=np.float64) * dt_frame
    if eff_cache_dir:
        cdir = Path(eff_cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        rc_path = cdir / f"{name}_render_cache.npz"
        np.savez_compressed(
            rc_path,
            frames_3d=np.asarray(frames_3d, dtype=np.uint8),
            eq_htt=np.asarray([s["eq_htt"] for s in eq_slices], dtype=np.float32),
            eq_ktt=np.asarray([s["eq_ktt"] for s in eq_slices], dtype=np.float32),
            eq_lapse=np.asarray([s["eq_lapse"] for s in eq_slices], dtype=np.float32),
            eq_baryon=np.asarray([s["eq_baryon"] for s in eq_slices], dtype=np.float32),
            times=times, seps=np.asarray(seps), angs=np.asarray(angs),
            baryons=np.asarray(baryons), baryons_abs=np.asarray(baryons_abs),
            n_mins=np.asarray(n_mins), h_obs=np.asarray(h_obs),
            meta=np.array([
                dt_frame, n_warmup_frames * dt_frame, length, float(n_grid), m_tot, b_scale,
                r_blend[0], r_blend[1], opacity, float(pixels), crop_frac, azimuth, elevation, distance_frac,
            ], dtype=np.float64),
        )
        print(f"Cached render snapshot {rc_path}", flush=True)
        if save_volumes and vol_readings:
            vc_path = cdir / f"{name}_volumes.npz"
            np.savez_compressed(
                vc_path,
                readings=np.asarray(vol_readings, dtype=np.float16),
                opt_diag=np.asarray(vol_diag, dtype=np.float16),
                opt_off=np.asarray(vol_off, dtype=np.float16),
            )
            print(f"Cached 3D GPU volumes {vc_path}", flush=True)

    frames = render.compose_skyrme_3d_quadrupole_frames(
        frames_3d, eq_slices, crop_frac=crop_frac, pixels=pixels, dt_frame=dt_frame,
        panel_mode=panel_mode, azimuth=azimuth, elevation=elevation,
    )
    out_name = f"{name}_crashed_f{len(frames_3d)}of{n_frames}" if len(seps) < n_total_frames else name
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation
    gif_path = save_animation(frames, out_name, duration_ms=SMOOTH_DURATION_MS, colors=256)
    compact_path = render.save_compact_gif(frames, f"{out_name}_compact", colors=28 if panel_mode == "3d" else 20, deadband=8)
    import shutil
    if shutil.which("ffmpeg") is not None:
        render.save_mp4_animation(frames, out_name, crf=19)
    diag_path = render.save_skyrme_diagnostics(
        times, np.asarray(seps), np.asarray(angs), np.asarray(baryons), np.asarray(n_mins), f"{out_name}_diag",
        h_obs=np.asarray(h_obs), t_warmup=n_warmup_frames * dt_frame,
        baryons_abs=np.asarray(baryons_abs) if is_antimatter else None,
    )
    print(f"Saved {gif_path}, {compact_path}, and {diag_path} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    return gif_path, diag_path, frames


def rerender_skyrme_cache(
    cache_path: str,
    name: str,
    panel_mode: str = "3d",
    crop_frac: float | None = None,
    volumes_path: str | None = None,
    azimuth: float | None = None,
    elevation: float | None = None,
    distance_frac: float | None = None,
    pixels: int | None = None,
    n_frames: int | None = None,
    supersample: int = 2,
):
    """Re-renders `.gif`, `_compact.gif`, and `.mp4` from a saved simulation cache without re-running physics."""
    import shutil
    from examples.relativity.dynamical_gravity import render, skyrme_gpu as gpu

    t0 = time.perf_counter()
    data = np.load(cache_path)
    meta = data["meta"]
    dt_frame, _, length, n_grid_f, m_tot, b_scale, rb0, rb1, opacity, pix_f, cf_0, az_0, el_0, df_0 = [float(x) for x in meta]
    pix = int(round(pix_f)) if pixels is None else int(pixels)
    cf = cf_0 if crop_frac is None else float(crop_frac)

    if volumes_path is not None:
        vdata = np.load(volumes_path)
        n_grid = int(round(n_grid_f))
        eng = gpu.EinsteinSkyrmeGPU(n_grid=n_grid, length=length, c2=0.02, c4=0.3, m_pi=0.0)
        mid = 0.5 * length
        view = gpu.locked_view(
            target=(mid, mid, mid),
            distance=(df_0 if distance_frac is None else float(distance_frac)) * length,
            azimuth=az_0 if azimuth is None else float(azimuth),
            elevation=el_0 if elevation is None else float(elevation),
            half_angle=0.38,
            reach=1.85 * length,
            shape=(pix, pix),
        )
        rd_all, od_all, oo_all = vdata["readings"], vdata["opt_diag"], vdata["opt_off"]
        frames_3d = []
        for idx in range(len(rd_all)):
            eng.upload_render_volumes(rd_all[idx], od_all[idx], oo_all[idx])
            frames_3d.append(
                eng.render_frame(
                    view, b_scale=b_scale, m_tot=m_tot, r_blend_fracs=(rb0, rb1),
                    level=0.26, depth_of_glass=0.36, opacity=opacity,
                    web_spacing_frac=0.20, web_width=1.05, web_strength=0.38,
                    supersample=supersample, upsample_2x=True,
                )
            )
    else:
        f3d_arr = data["frames_3d"]
        frames_3d = [f3d_arr[i] for i in range(len(f3d_arr))]

    has_ktt = "eq_ktt" in data
    htt_arr = data["eq_htt"]
    lap_arr = data["eq_lapse"]
    bar_arr = data["eq_baryon"]
    ktt_arr = data["eq_ktt"] if has_ktt else None
    eq_slices = [
        dict(
            eq_htt=htt_arr[i],
            eq_lapse=lap_arr[i],
            eq_baryon=bar_arr[i],
            **(dict(eq_ktt=ktt_arr[i]) if ktt_arr is not None else {}),
        )
        for i in range(len(htt_arr))
    ]
    if n_frames is not None and n_frames > 0:
        frames_3d = frames_3d[:n_frames]
        eq_slices = eq_slices[:n_frames]
        if "times" in data and "seps" in data:
            n_warm = int(round(float(meta[1]) / max(dt_frame, 1e-6)))
            n_tot = n_warm + len(frames_3d)
            b_abs_arr = data["baryons_abs"][:n_tot] if "baryons_abs" in data else None
            is_anti = b_abs_arr is not None and abs(float(data["baryons"][0])) < 0.5
            render.save_skyrme_diagnostics(
                data["times"][:n_tot], data["seps"][:n_tot], data["angs"][:n_tot],
                data["baryons"][:n_tot], data["n_mins"][:n_tot], f"{name}_diag",
                h_obs=data["h_obs"][:n_tot] if "h_obs" in data else None,
                t_warmup=float(meta[1]),
                baryons_abs=b_abs_arr if is_anti else None,
            )
    data.close()
    frames = render.compose_skyrme_3d_quadrupole_frames(
        frames_3d, eq_slices, crop_frac=cf, pixels=pix, dt_frame=dt_frame,
        panel_mode=panel_mode,
        azimuth=az_0 if azimuth is None else float(azimuth),
        elevation=el_0 if elevation is None else float(elevation),
    )
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation
    gif_path = save_animation(frames, name, duration_ms=SMOOTH_DURATION_MS, colors=256)
    compact_path = render.save_compact_gif(frames, f"{name}_compact", colors=28 if panel_mode == "3d" else 20, deadband=8)
    if shutil.which("ffmpeg") is not None:
        render.save_mp4_animation(frames, name, crf=19)
    print(f"Re-rendered {gif_path} and {compact_path} from cache in {time.perf_counter() - t0:.1f}s", flush=True)
    return gif_path, compact_path


def crop_skyrme_left_panel(source_name: str, out_name: str, panel_width: int = 340):
    """Extracts the native-pixel left 3D Skyrmion panel from `PLOT_DIR/<source_name>` with zero resampling."""
    import shutil
    from examples.relativity.dynamical_gravity import render

    t0 = time.perf_counter()
    frames = render.crop_left_panel_frames(source_name, panel_width=panel_width)
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation
    gif_path = save_animation(frames, out_name, duration_ms=SMOOTH_DURATION_MS, colors=256)
    compact_path = render.save_compact_gif(frames, f"{out_name}_compact", colors=36, deadband=6)
    mp4_path = render.save_mp4_animation(frames, out_name, crf=19) if shutil.which("ffmpeg") is not None else None
    print(f"Saved solo 3D panel {gif_path}, {compact_path}, and {mp4_path} ({len(frames)} frames, {frames[0].shape[1]}x{frames[0].shape[0]}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return gif_path, compact_path, mp4_path


def _curved_wave_all_fields(core2, n_grid: int, length: float, amplitude: float):
    """Curved 2+1D Lorentzian wave activating all six canonical gravity pairs (coframe, lapse, shift)."""
    lattice, state0 = core2.colliding_waves((n_grid, n_grid), (length, length), amplitude)
    x = core2.basis_planes[0] & lattice.positions                               # Scalar+[V]
    y = core2.basis_planes[1] & lattice.positions                               # Scalar+[V]
    k_w = 2.0 * np.pi / 4.0
    dx, dy = core2.basis_directions[0], core2.basis_directions[1]
    bx, by = core2.basis_planes[0], core2.basis_planes[1]
    sh_x = 0.04 * (k_w * x).sin() * (k_w * y).cos()                             # Scalar+[V]
    sh_y = -0.04 * (k_w * x).cos() * (k_w * y).sin()                            # Scalar+[V]
    psh_x = 0.03 * (k_w * (x + y)).cos()                                        # Scalar+[V]
    psh_y = 0.03 * (k_w * (x - y)).sin()                                        # Scalar+[V]
    plap = 0.04 * (k_w * (x + y)).sin()                                         # Scalar+[V]
    shift = sh_x * dx + sh_y * dy                                               # Antivector-[V]
    shift_mom = psh_x * bx + psh_y * by                                         # Vector+[V]
    return lattice, core2.carry_typed(state0._replace(
        lapse_momentum=plap,
        shift=shift,
        shift_momentum=shift_mom,
    ))


def fixed_point_convergence(
    cfl: float = 0.08,
    amplitude: float = 0.16,
    max_passes: int = 14,
    n_grid_drift: int = 16,
    n_steps_drift: int = 400,
    n_frames_anim: int = 60,
    name: str = "symplectic_gravity_fp_convergence",
):
    """Measures exponential symplecticity convergence vs local fixed-point pass count and lattice size,
    together with long-time nonlinear Hamiltonian drift and the 2+1D colliding-wave animation."""
    from examples.relativity.dynamical_gravity import render

    t0 = time.perf_counter()
    core2 = core_for("x+y+t-")
    bx, by = core2.basis_planes[0], core2.basis_planes[1]
    dx, dy = core2.basis_directions[0], core2.basis_directions[1]
    sq2 = np.sqrt(2.0)
    inv_sq2 = 1.0 / sq2

    # Pack/unpack the 6 symmetric canonical coordinate-momentum pairs per site for exact Jacobian checks.
    def make_codecs(n_sites: int):
        def pack(state):
            s_xx = (bx & state.coframe_steps[0]).to_array()
            s_yy = (by & state.coframe_steps[1]).to_array()
            s_xy = 0.5 * ((bx & state.coframe_steps[1]).to_array() + (by & state.coframe_steps[0]).to_array())
            p_xx = (state.coframe_momentum[0] & dx).to_array()
            p_yy = (state.coframe_momentum[1] & dy).to_array()
            p_xy = 0.5 * ((state.coframe_momentum[0] & dy).to_array() + (state.coframe_momentum[1] & dx).to_array())
            lap = state.lapse.to_array()
            plp = state.lapse_momentum.to_array()
            shx = (bx & state.shift).to_array()
            shy = (by & state.shift).to_array()
            psx = (state.shift_momentum & dx).to_array()
            psy = (state.shift_momentum & dy).to_array()
            q = jnp.stack((s_xx, s_yy, sq2 * s_xy, lap, shx, shy), axis=-1).reshape(-1)
            p = jnp.stack((p_xx, p_yy, sq2 * p_xy, plp, psx, psy), axis=-1).reshape(-1)
            return jnp.concatenate((q, p))

        def unpack(z):
            half = z.shape[0] // 2
            q = z[:half].reshape(n_sites, 6)
            p = z[half:].reshape(n_sites, 6)
            s_xx, s_yy, s_xy = q[..., 0], q[..., 1], q[..., 2] * inv_sq2
            p_xx, p_yy, p_xy = p[..., 0], p[..., 1], p[..., 2] * inv_sq2

            def sc(arr):
                return core2.ctx.extensor(core2.Scalar, arr[..., None]).field()

            cf0 = (sc(s_xx) * dx + sc(s_xy) * dy).batch()
            cf1 = (sc(s_xy) * dx + sc(s_yy) * dy).batch()
            pm0 = (sc(p_xx) * bx + sc(p_xy) * by).batch()
            pm1 = (sc(p_xy) * bx + sc(p_yy) * by).batch()
            sh = sc(q[..., 4]) * dx + sc(q[..., 5]) * dy
            psh = sc(p[..., 4]) * bx + sc(p[..., 5]) * by
            return core2.carry_typed(core2.GravityState(
                stack((cf0, cf1), axis=0).field(),
                stack((pm0, pm1), axis=0).field(),
                sc(q[..., 3]), sc(p[..., 3]), sh, psh, None, None,
            ))

        return pack, unpack

    # Single compiled Hamiltonian vector field and its exact Jacobian on the 4x4 (192-D) canonical state.
    n_jac = 4
    lattice_jac, st_jac = _curved_wave_all_fields(core2, n_jac, float(n_jac), amplitude)
    dt_jac = cfl * float(np.sqrt(lattice_jac.cell_volume))
    pack_jac, unpack_jac = make_codecs(lattice_jac.topology.n_vertices)
    adv_one = core2.compiled_stepper(lattice_jac, dt_jac, 1, 1, 0.0, 0.0, False, False, 0.0, 0.0, 0.0)

    def rhs_z(z):
        # One fixed-point pass returns `z + dt * f(z)` because `m_1 = z + 0.5*dt*f(z)` and `z_1 = 2*m_1 - z`.
        return (pack_jac(adv_one(unpack_jac(z), core2.zero_scalar)) - z) / dt_jac

    rhs_and_jac = jax.jit(lambda z: (rhs_z(z), jax.jacfwd(rhs_z)(z)))
    z0 = pack_jac(st_jac)
    m_dim = z0.shape[0] // 2
    eye_2m = jnp.eye(2 * m_dim, dtype=jnp.float64)
    eye_m = jnp.eye(m_dim, dtype=jnp.float64)
    omega = jnp.block([[jnp.zeros((m_dim, m_dim)), eye_m], [-eye_m, jnp.zeros((m_dim, m_dim))]])

    passes = np.arange(1, max_passes + 1, dtype=int)
    symp_defect = np.zeros(max_passes, dtype=np.float64)
    mid_z = z0
    d_mid = eye_2m
    for idx in range(max_passes):
        f_val, df_val = rhs_and_jac(mid_z)
        mid_z = z0 + 0.5 * dt_jac * f_val
        d_mid = eye_2m + 0.5 * dt_jac * (df_val @ d_mid)
        jac_k = 2.0 * d_mid - eye_2m
        symp_defect[idx] = float(jnp.max(jnp.abs(jac_k.T @ omega @ jac_k - omega)))

    # Time-reversibility defect `max |Phi_{-dt}(Phi_{+dt}(z)) - z|` across lattice sizes at fixed `h = 1, dt = cfl`.
    rev_errors: dict[int, np.ndarray] = {}
    for n_grid in (4, 16, 32):
        lattice_n, st_n = _curved_wave_all_fields(core2, n_grid, float(n_grid), amplitude)
        dt_n = cfl * float(np.sqrt(lattice_n.cell_volume))
        pack_n, unpack_n = make_codecs(lattice_n.topology.n_vertices)
        adv_n = core2.compiled_stepper(lattice_n, dt_n, 1, 1, 0.0, 0.0, False, False, 0.0, 0.0, 0.0)
        rhs_n = jax.jit(lambda z, adv=adv_n, pk=pack_n, up=unpack_n, dt=dt_n: (pk(adv(up(z), core2.zero_scalar)) - z) / dt)
        z_init = pack_n(st_n)
        errs = np.zeros(max_passes, dtype=np.float64)
        for idx, k_pass in enumerate(passes):
            m_fwd = z_init
            for _ in range(int(k_pass)):
                m_fwd = z_init + 0.5 * dt_n * rhs_n(m_fwd)
            z_fwd = 2.0 * m_fwd - z_init
            m_bwd = z_fwd
            for _ in range(int(k_pass)):
                m_bwd = z_fwd - 0.5 * dt_n * rhs_n(m_bwd)
            z_back = 2.0 * m_bwd - z_fwd
            errs[idx] = float(jnp.max(jnp.abs(z_back - z_init)))
        rev_errors[n_grid] = errs

    print(f"Symplecticity convergence (dt/h = {cfl:.2f}, amplitude = {amplitude:.2f}):", flush=True)
    for idx, k_pass in enumerate(passes):
        print(
            f"  k={k_pass:2d} | symp_defect(4x4)={symp_defect[idx]:.3e} | "
            f"rev(4x4)={rev_errors[4][idx]:.3e} | rev(16x16)={rev_errors[16][idx]:.3e} | rev(32x32)={rev_errors[32][idx]:.3e}",
            flush=True,
        )

    # Long-time nonlinear Hamiltonian drift across pass counts on 16x16 colliding waves (zero damping, zero sponge).
    lattice_d, st_d0 = core2.colliding_waves((n_grid_drift, n_grid_drift), (8.0, 8.0), 0.06)
    torus_bal = core2.torus_zero_mode(lattice_d, st_d0, 0.0, 0.0)
    dt_d = cfl * float(np.sqrt(lattice_d.cell_volume))
    pack_d, unpack_d = make_codecs(lattice_d.topology.n_vertices)
    adv_d1 = core2.compiled_stepper(lattice_d, dt_d, 1, 1, 0.0, 0.0, False, False, 0.0, 0.0, 0.0)

    def rhs_d(z):
        return (pack_d(adv_d1(unpack_d(z), torus_bal)) - z) / dt_d

    def ham_d(z):
        return core2.total_hamiltonian(lattice_d, unpack_d(z), 0.0, 0.0, torus_bal, True).to_array()

    @jax.jit
    def rollout_k(z_init, k_pass):
        def one_step(z, _):
            mid = jax.lax.fori_loop(0, k_pass, lambda _, m: z + 0.5 * dt_d * rhs_d(m), z)
            z_next = 2.0 * mid - z
            return z_next, ham_d(z_next)

        _, h_seq = jax.lax.scan(one_step, z_init, None, length=n_steps_drift)
        return h_seq

    stride_anim = max(1, n_steps_drift // (n_frames_anim - 1))

    @jax.jit
    def rollout_states(z_init, k_pass):
        def one_chunk(z, _):
            def one_step(cur, _):
                mid = jax.lax.fori_loop(0, k_pass, lambda _, m: cur + 0.5 * dt_d * rhs_d(m), cur)
                return 2.0 * mid - cur, None

            z_next, _ = jax.lax.scan(one_step, z, None, length=stride_anim)
            return z_next, z_next

        _, z_frames = jax.lax.scan(one_chunk, z_init, None, length=n_frames_anim - 1)
        return z_frames

    z_d0 = pack_d(st_d0)
    h0 = float(ham_d(z_d0))
    times = np.arange(n_steps_drift + 1, dtype=np.float64) * dt_d
    ham_drift: dict[int, np.ndarray] = {}
    for k_pass in (1, 2, 3, 4, 6, 12):
        h_seq = np.asarray(rollout_k(z_d0, int(k_pass)), dtype=np.float64)
        vals = np.concatenate(([0.0], np.abs(h_seq - h0) / max(abs(h0), 1e-12)))
        ham_drift[k_pass] = vals
        finite = vals[np.isfinite(vals)]
        print(
            f"  16x16 drift ({n_steps_drift} steps, T={times[-1]:.1f}, H0={h0:.4f}) k={k_pass:2d}: "
            f"finite={len(finite)}/{len(vals)}, max={finite.max():.3e}, end={vals[-1]:.3e}",
            flush=True,
        )

    # Save the genuine animation from the `k = 6` run alongside the convergence chart.
    z_frames = np.asarray(rollout_states(z_d0, 6), dtype=np.float64)
    anim_states = [st_d0] + [unpack_d(jnp.asarray(zf)) for zf in z_frames]
    anim_diags = [core2.diagnostics(lattice_d, st, 0.0, 0.0, torus_bal) for st in anim_states]
    min_vol = min(float(np.asarray(dg.volume.batch().min().to_array())) for dg in anim_diags)
    print(f"  16x16 k=6 animation min(volume)={min_vol:.3f}", flush=True)

    fig_path = render.save_fixed_point_convergence(passes, symp_defect, rev_errors, times, ham_drift, name)
    anim_path = render.save_wave_animation(
        render.wave_frames_2d(core2, lattice_d.topology.shape, anim_states, anim_diags),
        "symplectic_gravity_fp_waves",
    )
    print(f"Saved {fig_path} and {anim_path} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    return fig_path, anim_path


def main() -> None:
    from examples.relativity.dynamical_gravity import render

    parser = argparse.ArgumentParser(description="Dimension-agnostic symplectic dynamical gravity scenarios.")
    parser.add_argument("--fp-convergence", action="store_true", help="Run the fixed-point symplecticity convergence study.")
    parser.add_argument("--gpu-inspiral", action="store_true", help="Run the symmetric 3+1D two-species boson-star inspiral.")
    parser.add_argument("--skyrme-gpu", action="store_true", help="Run the WebGPU 3+1D gravitating Skyrmion inspiral.")
    parser.add_argument("--n-grid", type=int, default=None)
    parser.add_argument("--n-frames", type=int, default=None)
    parser.add_argument("--orbit-factor", type=float, default=None)
    parser.add_argument("--infall", type=float, default=0.0)
    parser.add_argument("--quartic", type=float, default=None)
    parser.add_argument("--u0-primary", type=float, default=None)
    parser.add_argument("--u0-secondary", type=float, default=None)
    parser.add_argument("--antimatter", action="store_true")
    parser.add_argument("--relative-phase", type=float, default=None)
    parser.add_argument("--warmup-time", type=float, default=None)
    parser.add_argument("--n-fixed-point", type=int, default=4)
    parser.add_argument("--eps-ko", type=float, default=0.0)
    parser.add_argument("--eps-ko-matter", type=float, default=None)
    parser.add_argument("--separation", type=float, default=None)
    parser.add_argument("--length", type=float, default=None)
    parser.add_argument("--time-step", type=float, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--kappa-gh", type=float, default=None)
    parser.add_argument("--c2", type=float, default=None)
    parser.add_argument("--c4", type=float, default=None)
    parser.add_argument("--m-pi", type=float, default=None)
    parser.add_argument("--sigma-max", type=float, default=None)
    parser.add_argument("--eps-ko-spin", type=float, default=None)
    parser.add_argument("--gamma-chiral", type=float, default=0.0)
    parser.add_argument("--crop-frac", type=float, default=0.66)
    parser.add_argument("--azimuth", type=float, default=0.42)
    parser.add_argument("--elevation", type=float, default=0.54)
    parser.add_argument("--distance-frac", type=float, default=0.78)
    parser.add_argument("--isospin-axis", type=str, default="z")
    parser.add_argument("--auto-circular", action="store_true")
    parser.add_argument("--outer-grid", type=int, default=0, help="Wide outer 3+1D vacuum wave grid size (e.g. 96 or 128).")
    parser.add_argument("--outer-ratio", type=int, default=4, help="Outer-to-inner cell spacing ratio (e.g. 4 or 3).")
    parser.add_argument("--pion-glow", type=float, default=None, help="Chiral pion radiation glow strength.")
    parser.add_argument("--panel-mode", type=str, default=None, choices=("both", "3d", "hsv_disk", "luma_disk"))
    parser.add_argument("--solo-3d", action="store_true", help="Render only the 3D curved-space Skyrmion panel.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory to store simulation render/volume caches.")
    parser.add_argument("--save-volumes", action="store_true", help="Also store float16 3D GPU volumes in cache-dir.")
    parser.add_argument("--rerender-cache", type=str, default=None, help="Re-render from a saved *_render_cache.npz.")
    parser.add_argument("--volumes-cache", type=str, default=None, help="Optional *_volumes.npz for 3D camera re-raytracing.")
    parser.add_argument("--crop-left-panel", type=str, default=None, help="Extract native left 3D panel from PLOT_DIR/<source>.")
    parser.add_argument("--panel-width", type=int, default=340)
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    def pick(val, fallback):
        return fallback if val is None else val

    eff_panel_mode = "3d" if args.solo_3d else pick(args.panel_mode, "3d")

    if args.crop_left_panel:
        crop_skyrme_left_panel(
            source_name=args.crop_left_panel,
            out_name=pick(args.name, f"{args.crop_left_panel}_3d"),
            panel_width=args.panel_width,
        )
        return

    if args.rerender_cache:
        rerender_skyrme_cache(
            cache_path=args.rerender_cache,
            name=pick(args.name, "dynamical_gravity_rerender"),
            panel_mode=eff_panel_mode,
            crop_frac=args.crop_frac,
            volumes_path=args.volumes_cache,
            azimuth=args.azimuth if "--azimuth" in __import__("sys").argv else None,
            elevation=args.elevation if "--elevation" in __import__("sys").argv else None,
            distance_frac=args.distance_frac if "--distance-frac" in __import__("sys").argv else None,
            pixels=args.panel_width if "--panel-width" in __import__("sys").argv else None,
            n_frames=args.n_frames,
        )
        return

    if args.fp_convergence:
        fixed_point_convergence(name=pick(args.name, "symplectic_gravity_fp_convergence"))
        return

    if args.skyrme_gpu:
        b_signs = (1, -1) if args.antimatter else (1, 1)
        skyrme_inspiral_3d(
            n_grid=pick(args.n_grid, 64), length=pick(args.length, 64.0),
            separation=pick(args.separation, 20.0),
            c2=pick(args.c2, 0.0218), c4=pick(args.c4, 0.28), m_pi=pick(args.m_pi, 0.0),
            orbit_factor=pick(args.orbit_factor, 1.15), infall_fraction=args.infall,
            relative_isospin_z=pick(args.relative_phase, 1.00),
            baryon_signs=b_signs, isospin_axis=args.isospin_axis,
            auto_circular=args.auto_circular,
            time_step=pick(args.time_step, 0.145), stride=pick(args.stride, 50),
            n_frames=pick(args.n_frames, 300), warmup_time=pick(args.warmup_time, 14.5),
            n_fixed_point=args.n_fixed_point, sigma_max=pick(args.sigma_max, 0.16),
            eps_ko=args.eps_ko, eps_ko_chiral=pick(args.eps_ko_spin, 0.0),
            kappa_gh=pick(args.kappa_gh, 0.04), gamma_chiral=args.gamma_chiral,
            crop_frac=args.crop_frac,
            azimuth=args.azimuth, elevation=args.elevation, distance_frac=args.distance_frac,
            panel_mode=eff_panel_mode, outer_grid=args.outer_grid, outer_ratio=args.outer_ratio,
            pion_glow=args.pion_glow, cache_dir=args.cache_dir, save_volumes=args.save_volumes,
            pixels=args.panel_width,
            name=pick(args.name, "dynamical_gravity_inspiral_3d"),
        )
        return

    if args.gpu_inspiral:
        binary_inspiral_3d(
            n_grid=pick(args.n_grid, 32), length=pick(args.length, 78.0),
            separation=pick(args.separation, 27.0),
            u0_pair=(pick(args.u0_primary, 0.048), pick(args.u0_secondary, 0.048)),
            quartic=pick(args.quartic, 40.0), orbit_factor=pick(args.orbit_factor, 0.86),
            infall_fraction=args.infall, time_step=pick(args.time_step, 0.16),
            stride=pick(args.stride, 24), n_frames=pick(args.n_frames, 128),
            eps_ko=args.eps_ko, eps_ko_matter=pick(args.eps_ko_matter, 0.0),
            kappa_gh=pick(args.kappa_gh, 0.04),
            name=pick(args.name, "symplectic_gravity_inspiral_3d"),
        )
        return

    core2, lattice2, states2, diags2 = vacuum_waves_2d()
    path2 = render.save_wave_animation(
        render.wave_frames_2d(core2, lattice2.topology.shape, states2, diags2),
        "symplectic_gravity_waves_2d",
    )
    print(f"Saved {path2}")

    core3, lattice3, states3, diags3 = vacuum_waves_3d()
    path3 = render.save_wave_animation(
        render.wave_frames_3d(core3, lattice3.topology.shape, states3, diags3),
        "symplectic_gravity_waves_3d",
    )
    print(f"Saved {path3}")

    om_m, om_e = dispersion_4d()
    print(f"4+1D Kaluza-Klein graviton dispersion: measured={om_m:.4f}, exact={om_e:.4f}")

    # checks
    h2 = np.array([float(np.asarray(dg.hamiltonian.to_array())) for dg in diags2])
    h3 = np.array([float(np.asarray(dg.hamiltonian.to_array())) for dg in diags3])
    assert np.max(np.abs(h2 - h2[0])) < 0.05 * max(abs(h2[0]), 1.0)
    assert np.max(np.abs(h3 - h3[0])) < 0.05 * max(abs(h3[0]), 1.0)
    assert abs(om_m - om_e) / om_e < 0.03


if __name__ == "__main__":
    main()
