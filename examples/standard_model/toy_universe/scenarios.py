"""Scenarios and entry point for a fourteen-dimensional toy universe on a closed three-sphere.

Running this module writes three visual deliverables to the shared `plots/` directory.
`toy_universe_w_scattering` (GIF and MP4) evolves a localized positively charged `W^+` boson packet scattering
off a bound Higgs-coupled electron around a `B = +1` Skyrmion proton with live simplicial Maxwell fields while
conserving `Q_lepton + Q_W` and discrete Gauss's law. `toy_universe_atom_with_quarks` (GIF and MP4) evolves a
single 160-blade 14D fermion field holding a three-colour quark packet and a Higgs-coupled orbiting electron
coupled live to a breathing `B = +1` Skyrmion proton and a live simplicial Yang–Mills gluon field.
`toy_universe_diagnostics.png` plots `W^+` charge conservation, radial neutrino escape, unified-atom RGB quark
mixing, and 14D blade-width scaling on the focused simplicial three-sphere.
"""

from __future__ import annotations

import gc
from typing import NamedTuple

import jax
import numpy as np

from examples.standard_model.toy_universe import core
from numga import stack
from numga.chains import MultiChain
from numga.extensor import Extensor

# Focused hypercube-boundary three-sphere geometry (`n_axis = 4`: 240 vertices, 1,296 tets, 5,664 simplices).
sphere_n_axis = 4
sphere_focus = 0.38
sphere_radius = 3.4

# Topological B = +1 Skyrmion proton equilibrium and radial breathing parameters.
proton_core_scale = 0.34
skyrme_c4 = 1.0
skyrme_pion_mass = 0.55
skyrme_relax_steps = 160
skyrme_breath_delta = 0.05
skyrme_breath_scale = 1.2

# Atomic Coulomb coupling and Higgs-coupled Dirac electron mass.
alpha_em = 1.25
electron_mass = 1.85
electron_p_weight = 0.48

# Experiment 1: Live W^+ boson scattering + Higgs e_L <-> e_R + live DEC Maxwell (72 frames x 3 substeps).
w_r_center = 2.2
w_width = 0.72
w_k_radial = 0.90
w_mass = 0.25
w_g_weak = 18.0
w_target_charge = 2.0
w_step = 0.025
w_n_frames = 72
w_n_substeps = 3
notebook_w_frames = 72
notebook_w_substeps = 3

# Experiment 2: Unified 160-blade 14D atom + live Skyrmion proton + live simplicial SU(3)_C Yang–Mills.
quark_mass_vac = 4.2
quark_mass_core = 0.30
gluon_r_center = 0.85
gluon_width = 0.70
gluon_scale_rg = 1.90
gluon_scale_gb = 1.40
gluon_scale_rb = 0.0
g_ym = 0.65
g_strong = 1.0
atom_step = 0.025
atom_n_frames = 72
atom_n_substeps = 3
notebook_atom_frames = 72
notebook_atom_substeps = 3

# Animation palette and benchmark step counts.
n_animation_colours = 192
n_bench_steps = 8
n_ym_gauss_steps = 20

# Re-export scoped solver and Lie-exponential escapes for the notebooks.
solve_closed_poisson = core.solve_maxwell_electrostatic
su3_exp = core.su3_exp


class UniverseSetup(NamedTuple):
    """Focused simplicial three-sphere, relaxed Skyrmion proton, Coulomb potential, bound orbitals, and gluon seed."""

    sphere: core.SphereDomain
    e_charge: float
    mass_direction: core.SadeVector                                           # SadeVector+[V]
    skyrmion_velocity: core.SadeVector                                        # SadeVector+[V]
    winding: core.SadeScalar                                                  # [] SadeScalar+
    phi_nuc: core.SpaceScalar                                                 # SpaceScalar+[V]
    shells: core.ElectronShells
    mass_q_vert: core.SpaceScalar                                             # SpaceScalar+[V]
    e_quark: core.SpaceScalar                                                 # [] SpaceScalar+
    quark_mode: MultiChain
    u_edge0: core.ColorRotor                                                  # ColorRotor+[E]
    e_gluon0: core.ColorBivector                                              # ColorBivector+[E]


class WScatteringResult(NamedTuple):
    """Per-frame vertex densities and conservation diagnostics for live `W^+` boson scattering."""

    times: np.ndarray                                                         # [n_frames]
    frames: list[tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]]
    q_lepton: core.Scalar                                                     # [n_frames] Scalar+
    q_w: core.Scalar                                                          # [n_frames] Scalar+
    max_dq_tot: core.Scalar                                                   # [] Scalar+
    max_gauss_err: core.SpaceScalar                                           # [] SpaceScalar+
    pe_left: core.SpaceScalar                                                 # [n_frames] SpaceScalar+
    pe_right: core.SpaceScalar                                                # [n_frames] SpaceScalar+
    pnu_left: core.SpaceScalar                                                # [n_frames] SpaceScalar+
    re_dirac: core.SpaceScalar                                                # [n_frames] SpaceScalar+
    rnu_left: core.SpaceScalar                                                # [n_frames] SpaceScalar+
    rw_packet: core.SpaceScalar                                               # [n_frames] SpaceScalar+
    maxwell_e_mag: core.SpaceScalar                                           # [n_frames] SpaceScalar+


class UnifiedAtomResult(NamedTuple):
    """Per-frame vertex densities, colour mixing, Skyrmion breathing, and gauge checks for the unified atom."""

    times: np.ndarray                                                         # [n_frames]
    frames: list[tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]]
    quark_r: core.SpaceScalar                                                 # [n_frames] SpaceScalar+
    quark_g: core.SpaceScalar                                                 # [n_frames] SpaceScalar+
    quark_b: core.SpaceScalar                                                 # [n_frames] SpaceScalar+
    atom_elec: core.SpaceScalar                                               # [n_frames] SpaceScalar+
    skyrmion_winding: core.SadeScalar                                         # [n_frames] SadeScalar+
    skyrmion_radius: core.SpaceScalar                                         # [n_frames] SpaceScalar+
    invariants: core.GaugeInvarianceCheck
    ym_gauss: core.YangMillsGaussCheck


class WFrameReadout(NamedTuple):
    """Per-frame vertex densities and scalar conservation readouts for one `W^+` scattering state."""

    densities: tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]
    q_lepton: core.Scalar                                                     # [] Scalar+
    q_w: core.Scalar                                                          # [] Scalar+
    p_nu: core.SpaceScalar                                                    # [] SpaceScalar+
    gauss_error: core.SpaceScalar                                             # [] SpaceScalar+


class AtomFrameReadout(NamedTuple):
    """Per-frame vertex densities and colour/winding readouts for one unified-atom state."""

    densities: tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]
    p_red: core.SpaceScalar                                                   # [] SpaceScalar+
    p_green: core.SpaceScalar                                                 # [] SpaceScalar+
    p_blue: core.SpaceScalar                                                  # [] SpaceScalar+
    winding: core.SadeScalar                                                  # [] SadeScalar+


# --- plumbing -------------------------------------------------------------------------
def proton_baryon_charge(sphere: core.SphereDomain, mass_direction: core.SadeVector) -> core.SpaceScalar:
    """Topological proton baryon charge per vertex (`SpaceScalar+[V]`), summing to one."""
    q_vert, _ = core.skyrmion_baryon_charge(sphere, mass_direction)
    return q_vert


def skyrme_dynamics(sphere: core.SphereDomain) -> core.SkyrmeDynamics:
    """Compiled Skyrme geodesic Verlet stepper and energy for the proton on `sphere`."""
    return core.skyrme_dynamics(sphere, skyrme_c4, skyrme_pion_mass)


def loop_curvature_density(sphere: core.SphereDomain, u_edge: core.ColorRotor) -> core.SpaceScalar:
    """Gauge-invariant Wilson plaquette curvature averaged from faces onto vertices (`SpaceScalar+[V]`)."""
    return core.wilson_curvature_density(sphere, u_edge)


def initial_orbiting_electron(setup: UniverseSetup, sector: Extensor) -> tuple[MultiChain, MultiChain]:
    """Orbiting `1s + 2p` Dirac electron state `(a0, b0)` embedded into `sector`."""
    return core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p, core.e_dirac, sector, electron_p_weight,
    )


def initial_unified_atom_state(setup: UniverseSetup) -> tuple[MultiChain, MultiChain]:
    """Unified 160-blade initial state `(a0, b0)` combining the core up-quark mode and orbiting electron."""
    a_q0, b_q0 = core.embed_core_quark(setup.quark_mode, core.u_red_left, core.unified_atom_sector)
    a_e0, b_e0 = initial_orbiting_electron(setup, core.unified_atom_sector)
    return a_q0 + a_e0, b_q0 + b_e0


def initial_w_packet(sphere: core.SphereDomain) -> tuple[core.WField, core.WField]:
    """Incoming positively charged `W^+` boson packet `(W, Pi)` in the `de` weak-isospin plane."""
    return core.seed_w_boson_packet(
        sphere, w_r_center, w_width, w_k_radial, w_mass, w_target_charge,
    )


def initial_gluon_packet(sphere: core.SphereDomain) -> tuple[core.ColorRotor, core.ColorBivector]:
    """Initial non-abelian magnetic gluon packet `(U_edge, E_gluon)` around the proton core."""
    return core.seed_su3_gluon_packet(
        sphere, gluon_r_center, gluon_width, gluon_scale_rg, gluon_scale_gb, gluon_scale_rb,
    )


def w_frame_readout(
    sphere: core.SphereDomain,
    q_proton_v: core.SpaceScalar,
    rho_bg: core.SpaceScalar,
    e_charge: float,
    a_state: MultiChain,
    b_state: MultiChain,
    w_field: core.WField,
    w_momentum: core.WField,
    pi_em: core.Scalar,
) -> WFrameReadout:
    """Vertex densities and charge/Gauss readouts extracted from one yielded `W^+` scattering state."""
    rho_e = (
        core.species_density_vertices(sphere, a_state, b_state, core.e_left)
        + core.species_density_vertices(sphere, a_state, b_state, core.e_right)
    )                                                                         # SpaceScalar+[V]
    rho_nu = core.species_density_vertices(sphere, a_state, b_state, core.nu_left)   # SpaceScalar+[V]
    rho_w = core.space_ctx.include_from_algebra(w_field.scalar_norm_squared())       # SpaceScalar+[V]
    q_lep_v = core.lepton_vertex_charge(sphere, a_state, b_state)             # Scalar+[V]
    q_w_v = (w_field * core.weak_charge_plane).scalar_product(w_momentum.reverse())  # Scalar+[V]
    rho_tot = e_charge * (q_proton_v + core.space_ctx.include_from_algebra(q_lep_v + q_w_v))   # SpaceScalar+[V]
    pi_em_space = core.space_ctx.include_from_algebra(pi_em)                  # SpaceScalar+[E]
    gauss_err = core.maxwell_gauss_residual(sphere, pi_em_space, rho_tot, rho_bg).abs().max()  # [] SpaceScalar+
    p_nu, _ = core.species_probability_and_radius(sphere, a_state, b_state, core.nu_left)
    return WFrameReadout(
        densities=(rho_e, rho_nu, rho_w),
        q_lepton=q_lep_v.sites.sum(),
        q_w=q_w_v.sites.sum(),
        p_nu=p_nu,
        gauss_error=gauss_err,
    )


def atom_frame_readout(
    sphere: core.SphereDomain,
    mass_direction: core.SadeVector,
    u_edge: core.ColorRotor,
    e_gluon: core.ColorBivector,
    a_state: MultiChain,
    b_state: MultiChain,
) -> AtomFrameReadout:
    """Vertex densities, colour shares, and proton winding extracted from one yielded unified-atom state."""
    rho_r = core.species_density_vertices(sphere, a_state, b_state, core.u_red_left)     # SpaceScalar+[V]
    rho_g = core.species_density_vertices(sphere, a_state, b_state, core.u_green_left)   # SpaceScalar+[V]
    rho_b = core.species_density_vertices(sphere, a_state, b_state, core.u_blue_left)    # SpaceScalar+[V]
    rho_e = (
        core.species_density_vertices(sphere, a_state, b_state, core.e_left)
        + core.species_density_vertices(sphere, a_state, b_state, core.e_right)
    )                                                                         # SpaceScalar+[V]
    gluon_rho = core.gluon_energy_density(sphere, u_edge, e_gluon, g_ym)      # SpaceScalar+[V]
    core_radius = core.skyrmion_core_radius(sphere, mass_direction)           # [] SpaceScalar+
    p_r, _ = core.species_probability_and_radius(sphere, a_state, b_state, core.u_red_left)
    p_g, _ = core.species_probability_and_radius(sphere, a_state, b_state, core.u_green_left)
    p_b, _ = core.species_probability_and_radius(sphere, a_state, b_state, core.u_blue_left)
    return AtomFrameReadout(
        densities=(rho_r, rho_g, rho_b, rho_e, gluon_rho, core_radius),
        p_red=p_r,
        p_green=p_g,
        p_blue=p_b,
        winding=core.skyrmion_winding(sphere, mass_direction),
    )


# --- math -----------------------------------------------------------------------------
def build_universe_setup() -> UniverseSetup:
    """Focused hypercube-boundary three-sphere, relaxed `B = +1` Skyrmion proton, discrete Hodge
    Coulomb potential, bound electron shells, bound quark core mode, and initial gluon packet."""
    sphere = core.focused_box_sphere(sphere_n_axis, sphere_focus, sphere_radius)
    e_charge = float(np.sqrt(4.0 * np.pi * alpha_em))
    u_seed = core.skyrmion_mass_direction(sphere, proton_core_scale)          # SadeVector+[V]
    mass_dir = core.relax_skyrmion(sphere, u_seed, skyrme_c4, skyrme_pion_mass, skyrme_relax_steps)   # SadeVector+[V]
    skyrmion_vel = core.skyrmion_breathing_velocity(
        sphere, mass_dir, proton_core_scale, skyrme_breath_delta, skyrme_breath_scale,
    )                                                                         # SadeVector+[V]
    winding = core.skyrmion_winding(sphere, mass_dir)                         # [] SadeScalar+
    phi_nuc = core.solve_proton_potential(sphere, mass_dir, e_charge)         # SpaceScalar+[V]

    shells = core.bound_electron_shells(sphere, phi_nuc, e_charge, electron_mass, 0.78, 12)
    mass_q_vert = core.skyrmion_quark_bag_mass(sphere, mass_dir, quark_mass_vac, quark_mass_core)   # SpaceScalar+[V]
    e_quark, quark_mode = core.bound_quark_core_mode(sphere, phi_nuc, mass_q_vert, e_charge, 1.8, 8)
    u_edge0, e_gluon0 = initial_gluon_packet(sphere)                          # ColorRotor+[E], ColorBivector+[E]

    return UniverseSetup(
        sphere=sphere,
        e_charge=e_charge,
        mass_direction=mass_dir,
        skyrmion_velocity=skyrmion_vel,
        winding=winding,
        phi_nuc=phi_nuc,
        shells=shells,
        mass_q_vert=mass_q_vert,
        e_quark=e_quark,
        quark_mode=quark_mode,
        u_edge0=u_edge0,
        e_gluon0=e_gluon0,
    )


def run_w_scattering_experiment(
    setup: UniverseSetup,
    n_frames: int,
    n_substeps: int,
) -> WScatteringResult:
    """Per-frame vertex densities and conservation diagnostics for live `W^+` boson scattering off a
    bound Higgs-coupled `e_L <-> e_R` Dirac electron with live simplicial Maxwell fields."""
    sphere = setup.sphere
    a0, b0 = core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p, core.e_dirac, core.lepton_higgs_sector, electron_p_weight,
    )
    w_init = initial_w_packet(sphere)

    r_v = sphere.radii                                                        # SpaceScalar+[V]
    w_v = sphere.hodge[0]                                                     # SpaceScalar+[V]
    vis_frames = []
    q_lep_list, q_w_list = [], []
    pe_l_list, pe_r_list, pnu_list = [], [], []
    re_list, rnu_list, rw_list = [], [], []
    gauss_list, emag_list = [], []

    for frame in core.evolve_w_boson_scattering(
        sphere, setup.mass_direction, setup.phi_nuc, a0, b0, w_init,
        setup.e_charge, electron_mass, w_g_weak, w_mass, w_step, n_frames, n_substeps,
    ):
        a_s, b_s = frame.a_state, frame.b_state
        rho_el = core.species_density_vertices(sphere, a_s, b_s, core.e_left)     # SpaceScalar+[V]
        rho_er = core.species_density_vertices(sphere, a_s, b_s, core.e_right)    # SpaceScalar+[V]
        rho_nu = core.species_density_vertices(sphere, a_s, b_s, core.nu_left)    # SpaceScalar+[V]
        rho_w = frame.w_density                                                   # SpaceScalar+[V]
        vis_frames.append((rho_el + rho_er, rho_nu, rho_w))

        pel, rel = core.species_probability_and_radius(sphere, a_s, b_s, core.e_left)     # [] SpaceScalar+
        per, rer = core.species_probability_and_radius(sphere, a_s, b_s, core.e_right)    # [] SpaceScalar+
        pnu, rnu = core.species_probability_and_radius(sphere, a_s, b_s, core.nu_left)    # [] SpaceScalar+
        w_tot = (w_v * rho_w).sites.sum()                                         # [] SpaceScalar+
        rw = (w_v * rho_w * r_v).sites.sum() / w_tot                              # [] SpaceScalar+

        pe_l_list.append(pel)
        pe_r_list.append(per)
        pnu_list.append(pnu)
        re_list.append((pel * rel + per * rer) / (pel + per))
        rnu_list.append(rnu)
        rw_list.append(rw)
        q_lep_list.append(frame.q_lepton)
        q_w_list.append(frame.q_w)
        gauss_list.append(frame.gauss_error)
        emag_list.append(frame.maxwell_e_mag)

    times = np.linspace(0.0, (n_frames - 1) * (w_step * n_substeps), n_frames)
    q_lep_arr = stack(q_lep_list)                                             # [n_frames] Scalar+
    q_w_arr = stack(q_w_list)                                                 # [n_frames] Scalar+
    q_tot_arr = q_lep_arr + q_w_arr                                           # [n_frames] Scalar+
    max_dq_tot = (q_tot_arr - q_tot_arr[0]).abs().max()                       # [] Scalar+
    max_gauss = stack(gauss_list).max()                                       # [] SpaceScalar+
    return WScatteringResult(
        times=times,
        frames=vis_frames,
        q_lepton=q_lep_arr,
        q_w=q_w_arr,
        max_dq_tot=max_dq_tot,
        max_gauss_err=max_gauss,
        pe_left=stack(pe_l_list),
        pe_right=stack(pe_r_list),
        pnu_left=stack(pnu_list),
        re_dirac=stack(re_list),
        rnu_left=stack(rnu_list),
        rw_packet=stack(rw_list),
        maxwell_e_mag=stack(emag_list),
    )


def run_unified_atom_experiment(
    setup: UniverseSetup,
    n_frames: int,
    n_substeps: int,
) -> UnifiedAtomResult:
    """Per-frame vertex densities, colour probabilities, live Skyrmion breathing, and gauge invariants
    for one unified 160-blade 14D fermion equation evolving one three-colour quark packet and one
    Higgs-coupled orbiting electron coupled to live simplicial Yang–Mills gluon fields."""
    sphere = setup.sphere
    a_q0, b_q0 = core.embed_core_quark(setup.quark_mode, core.u_red_left, core.unified_atom_sector)
    a_e0, b_e0 = core.embed_orbiting_electron(
        setup.shells.electron_1s, setup.shells.electron_2p, core.e_dirac, core.unified_atom_sector, electron_p_weight,
    )
    a0, b0 = a_q0 + a_e0, b_q0 + b_e0

    vis_frames = []
    pr_list, pg_list, pb_list, pe_list = [], [], [], []
    b_list, rcore_list = [], []
    mid_state = a0
    for idx, frame in enumerate(core.evolve_unified_atom(
        sphere, setup.mass_direction, setup.skyrmion_velocity, setup.phi_nuc,
        setup.u_edge0, setup.e_gluon0, a0, b0,
        setup.e_charge, electron_mass, quark_mass_vac, quark_mass_core,
        skyrme_c4, skyrme_pion_mass, g_ym, g_strong, atom_step, n_frames, n_substeps,
    )):
        a_s, b_s = frame.a_state, frame.b_state
        rho_r = core.species_density_vertices(sphere, a_s, b_s, core.u_red_left)       # SpaceScalar+[V]
        rho_g = core.species_density_vertices(sphere, a_s, b_s, core.u_green_left)     # SpaceScalar+[V]
        rho_b = core.species_density_vertices(sphere, a_s, b_s, core.u_blue_left)      # SpaceScalar+[V]
        rho_e = (
            core.species_density_vertices(sphere, a_s, b_s, core.e_left)
            + core.species_density_vertices(sphere, a_s, b_s, core.e_right)
        )                                                                     # SpaceScalar+[V]
        vis_frames.append((rho_r, rho_g, rho_b, rho_e, frame.gluon_density, frame.skyrmion_radius))

        pr, _ = core.species_probability_and_radius(sphere, a_s, b_s, core.u_red_left)      # [] SpaceScalar+
        pg, _ = core.species_probability_and_radius(sphere, a_s, b_s, core.u_green_left)    # [] SpaceScalar+
        pb, _ = core.species_probability_and_radius(sphere, a_s, b_s, core.u_blue_left)     # [] SpaceScalar+
        pel, _ = core.species_probability_and_radius(sphere, a_s, b_s, core.e_left)         # [] SpaceScalar+
        per, _ = core.species_probability_and_radius(sphere, a_s, b_s, core.e_right)        # [] SpaceScalar+
        pr_list.append(pr)
        pg_list.append(pg)
        pb_list.append(pb)
        pe_list.append(pel + per)
        b_list.append(frame.skyrmion_winding)
        rcore_list.append(frame.skyrmion_radius)
        if idx == n_frames // 2:
            mid_state = a_s

    invariants = core.verify_baryon_singlet_gauge_invariance(sphere, mid_state, seed=7)
    ym_gauss = core.verify_su3_ym_gauss_conservation(sphere, setup.u_edge0, setup.e_gluon0, g_ym, 0.015, n_ym_gauss_steps)
    times = np.linspace(0.0, (n_frames - 1) * (atom_step * n_substeps), n_frames)
    return UnifiedAtomResult(
        times=times,
        frames=vis_frames,
        quark_r=stack(pr_list),
        quark_g=stack(pg_list),
        quark_b=stack(pb_list),
        atom_elec=stack(pe_list),
        skyrmion_winding=stack(b_list),
        skyrmion_radius=stack(rcore_list),
        invariants=invariants,
        ym_gauss=ym_gauss,
    )


def main() -> None:
    """Runs both 3D 14D live-field experiments, writes locked-camera GIFs, MP4s, and the 2x2
    diagnostic chart to `plots/`, and verifies all conservation invariants."""
    from examples.standard_model.toy_universe import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    alg_checks = core.verify_14d_algebra_identities()
    setup = build_universe_setup()
    sphere = setup.sphere

    w_res = run_w_scattering_experiment(setup, w_n_frames, w_n_substeps)
    w_rgb = list(render.render_w_scattering_frames(sphere, w_res.frames))
    save_animation(w_rgb, "toy_universe_w_scattering", duration_ms=SMOOTH_DURATION_MS, colors=n_animation_colours)
    render.save_mp4(w_rgb, "toy_universe_w_scattering")
    del w_rgb
    jax.clear_caches()
    gc.collect()

    atom_res = run_unified_atom_experiment(setup, atom_n_frames, atom_n_substeps)
    atom_rgb = list(render.render_unified_atom_frames(sphere, atom_res.frames))
    save_animation(atom_rgb, "toy_universe_atom_with_quarks", duration_ms=SMOOTH_DURATION_MS, colors=n_animation_colours)
    render.save_mp4(atom_rgb, "toy_universe_atom_with_quarks")
    del atom_rgb
    jax.clear_caches()
    gc.collect()

    bench = core.benchmark_14d_widths(sphere, n_bench_steps)

    max_dq_f = float(render.scalar_array(w_res.max_dq_tot))
    max_gauss_f = float(render.scalar_array(w_res.max_gauss_err))
    fig = render.diagnostics_figure(
        w_res.times, w_res.q_lepton, w_res.q_w, w_res.pnu_left,
        w_res.re_dirac, w_res.rnu_left, w_res.rw_packet, max_dq_f, max_gauss_f,
        atom_res.times, atom_res.quark_r, atom_res.quark_g, atom_res.quark_b,
        atom_res.atom_elec, atom_res.invariants.baryon_singlet_invariance,
        atom_res.invariants.electron_colour_blindness, atom_res.ym_gauss.max_gauss_residual,
        bench,
    )
    save_figure(fig, "toy_universe_diagnostics")

    e2p = render.scalar_array(setup.shells.e_2p_triplet)
    e2p_split = float(np.max(e2p) - np.min(e2p))
    pnu_max = float(np.max(render.scalar_array(w_res.pnu_left)))
    pnu_end = float(render.scalar_array(w_res.pnu_left)[-1])
    rnu_arr = render.scalar_array(w_res.rnu_left)
    mask_nu = render.scalar_array(w_res.pnu_left) > 0.02
    rnu_start = float(rnu_arr[mask_nu][0])
    rnu_end = float(rnu_arr[mask_nu][-1])
    qw_arr = render.scalar_array(w_res.q_w)
    qlep_arr = render.scalar_array(w_res.q_lepton)
    qr_arr = render.scalar_array(atom_res.quark_r)
    qg_arr = render.scalar_array(atom_res.quark_g)
    qb_arr = render.scalar_array(atom_res.quark_b)
    b_arr = render.scalar_array(atom_res.skyrmion_winding)
    rc_arr = render.scalar_array(atom_res.skyrmion_radius)
    ym_g = float(render.scalar_array(atom_res.ym_gauss.max_gauss_residual))

    print(
        f"[14D Universe] S3 box-border n={sphere_n_axis} {sphere.n_elements} ({sum(sphere.n_elements)} simplices), "
        f"B={float(render.scalar_array(setup.winding)):+.1f}, 2p_split={e2p_split:.2e}, "
        f"E_q={float(render.scalar_array(setup.e_quark)):.3f} < {quark_mass_vac}"
    )
    print(
        f"[Exp 1 W+ Scattering] P(nu_L) max={pnu_max:.4f} end={pnu_end:.4f}, "
        f"<r>(nu_L): {rnu_start:.2f} -> {rnu_end:.2f}, "
        f"Q_W: {qw_arr[0]:+.3f} -> {qw_arr[-1]:+.3f}, Q_lep: {qlep_arr[0]:+.3f} -> {qlep_arr[-1]:+.3f}, "
        f"max|dQ_tot|={max_dq_f:.2e}, Maxwell Gauss={max_gauss_f:.2e}"
    )
    print(
        f"[Exp 2 Unified Atom] max(R,G,B)=({qr_arr.max():.3f}, {qg_arr.max():.3f}, {qb_arr.max():.3f}), "
        f"B_live={b_arr.min():+.1f}..{b_arr.max():+.1f}, core <r>={rc_arr.min():.2f}..{rc_arr.max():.2f}, "
        f"baryon_inv={float(render.scalar_array(atom_res.invariants.baryon_singlet_invariance)):.2e}, "
        f"e_blind={float(render.scalar_array(atom_res.invariants.electron_colour_blindness)):.2e}, "
        f"YM Gauss={ym_g:.2e}"
    )
    for lbl, w, ms, mb in zip(bench.labels, bench.widths, bench.step_ms, bench.state_mb):
        print(f"  [Scale] {lbl:12s} ({w:3d} blades): {ms:.2f} ms/step, {mb:.2f} MB state")

    # checks
    for name, err in alg_checks._asdict().items():
        assert err < 1e-13, f"14D algebra check {name} failed"
    assert (setup.winding - 1.0).abs() < 1e-6
    assert (setup.shells.e_2p_triplet.max() - setup.shells.e_2p_triplet.min()) < 1e-12
    assert w_res.pnu_left.max() > 0.20
    assert w_res.max_dq_tot < 1e-11
    assert w_res.max_gauss_err < 1e-11
    assert atom_res.quark_g.max() > 0.25 and atom_res.quark_b.max() > 0.25
    assert (atom_res.skyrmion_winding - 1.0).abs().max() < 1e-6
    for inv_name, err in atom_res.invariants._asdict().items():
        assert err < 1e-12, f"Gauge invariance check {inv_name} failed"


if __name__ == "__main__":
    main()
