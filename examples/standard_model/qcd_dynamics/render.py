"""Volumetric views from inside the periodic box and verification charts render gluon collisions,
coupled quark-gluon scattering, and three-quark colour-neutral evolution.

Every animation frame shows energy and colour densities evolved by the symplectic field equations
as strengths at the vertices of the cubical torus, each drawn in its own ink. Each field is
upsampled three times in the torus's Fourier basis and traced by `numga.render.volumes.torus`
from a fixed viewpoint, so the periodic repetitions of the box appear behind it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
import subprocess

import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from examples import PLOT_DIR
from examples.standard_model.qcd_dynamics import core
from examples.util import charts
from examples.util.panels import image_figure
from numga.render import volumes
from numga.topology import Cubical

ruby_hex = "#dc2626"
emerald_hex = "#059669"
amethyst_hex = "#7c3aed"
gold_hex = "#d97706"
slate_hex = "#64748b"
ink_hex = "#0f172a"

# Movie 1 (gluon collision): Ruby-Magenta (rg), Cyan-Emerald (gb), Molten Gold (created rb).
collision_rg_rgb = np.array([1.00, 0.14, 0.44], dtype=np.float32)             # [3]
collision_gb_rgb = np.array([0.04, 0.90, 0.74], dtype=np.float32)             # [3]
collision_rb_rgb = np.array([1.00, 0.72, 0.05], dtype=np.float32)             # [3]

# Movie 2 (coupled quark-gluon scattering): Ruby / Emerald quarks + Amethyst / Gold / Cyan gluon channels.
quark_ruby_rgb = np.array([1.00, 0.10, 0.22], dtype=np.float32)               # [3]
quark_emerald_rgb = np.array([0.04, 0.94, 0.42], dtype=np.float32)            # [3]
gluon_mist_rgb = np.array([0.56, 0.14, 1.00], dtype=np.float32)               # [3]
gluon_rg_rgb = np.array([0.94, 0.16, 0.84], dtype=np.float32)                 # [3]
gluon_cartan_rgb = np.array([1.00, 0.70, 0.06], dtype=np.float32)             # [3]
gluon_secondary_rgb = np.array([0.08, 0.84, 1.00], dtype=np.float32)          # [3]

panel_gap = 4
gap_rgb = np.array([12, 16, 28], dtype=np.uint8)                              # [3]
physics_chart_size = (780, 260)
notebook_panel_size = (180, 180)


# How many times as finely as its cubical grid a field is read before it is traced.
refinement = 3
# The eye's bearing and how far it stands from the middle of the box, in box lengths; its picture's half angle; how
# far its rays run on, in box lengths.
azimuth, elevation = np.radians(-74.0), np.radians(21.0)
eye_distance, half_angle, reach = 0.62, 0.66, 1.15
floor, opacity = 0.08, 1.3
# The level of all strengths together at which a surface is drawn, and how much a box length of it hides.
surface_level, surface_opacity = 0.3, 400.0
# The finishes set side by side for comparison: flat, shaded, shaded with a rim, with a glint as well, and the
# field as a shaded surface in place of a volume.
finishes = (dict(shading=0.0), dict(shading=0.6), dict(shading=0.6, rim=0.6), dict(shading=0.6, rim=0.6, gloss=0.5),
            dict(shading=0.6, surface=True))


# --- plumbing -------------------------------------------------------------------------
def traced_panel(strengths: np.ndarray, inks: np.ndarray, box_length: float, panel_size: tuple[int, int],
                 shading: float = 0.6, rim: float = 0.0, gloss: float = 0.0, surface: bool = False) -> np.ndarray:
    """This function ray-traces one panel of vertex strengths on a cubical torus, scaled so unit
    strength reaches full ink, seen from a fixed viewpoint inside the periodic box."""
    readings = volumes.upsample(np.moveaxis(strengths, 0, -1), refinement)   # [..., 3]
    width, height = panel_size
    # Vertex `i` sits `i` spacings along each axis, so the middle of the box is half a spacing short of half way.
    middle = volumes.mv.vector(np.full(3, 0.5 * box_length * (1 - 1 / strengths.shape[1]))).dual()   # [] Point-
    view = volumes.looking(middle, eye_distance * box_length, azimuth, elevation, half_angle, reach * box_length, (height, width))
    look = volumes.Look(inks, exposure=1.0, floor=floor, opacity=opacity,
                        shading=shading, rim=rim, gloss=gloss)
    periods = np.full(3, box_length)
    spacing = volumes.grid_spacing(strengths.shape[1:], periods, view.reach)
    if surface:
        # The surface on which the strengths together cross a level, coloured by them.
        crisp = look._replace(opacity=surface_opacity / box_length)
        return volumes.torus_surface(readings, np.abs(readings).sum(axis=-1), surface_level, periods, crisp, view, volumes.Web(), spacing)
    return volumes.torus(readings, periods, look, view, volumes.Web(), spacing)


def save_mp4(
    frames: Iterable[np.ndarray],
    name: str,
    width: int,
    height: int,
    fps: int = 25,
    crf: int = 16,
) -> Path:
    """This function streams `uint8` RGB frames into an H.264 MP4 movie at `PLOT_DIR/<name>.mp4`."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{name}.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", str(crf), "-preset", "medium", "-movflags", "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        proc.stdin.close()
    finally:
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with status {ret} while writing {path}")
    print(f"Saved {path}")
    return path


# --- Volumetric QCD animation frame generators ----------------------------------------
def gluon_collision_frames(
    coupling: float,
    topology: Cubical,
    box_length: float,
    paired_states: Iterable[tuple[tuple[core.GluonPlane, core.GluonPlane], tuple[core.ColorRotor, core.GluonPlane]]],
    *,
    panel_size: tuple[int, int] = notebook_panel_size,
    shading: float = 0.6,
    rim: float = 0.0,
    gloss: float = 0.0,
    surface: bool = False,
) -> Iterator[np.ndarray]:
    """This generator yields side-by-side frames from inside the periodic box comparing a
    non-interacting field on the left with colliding self-interacting gluons on the right. Magenta
    marks `rg` gluon energy, cyan marks `gb` gluon energy, and gold marks radiated `rb` gluon
    energy."""
    spacing = box_length / topology.shape[0]
    _, height = panel_size
    divider = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)
    read_maxwell = core.compiled_maxwell_observables(topology, spacing)
    read_yang_mills = core.compiled_yang_mills_observables(topology, spacing)
    coupling_scalar = jnp.float64(coupling)
    inks = np.stack((collision_rg_rgb, collision_gb_rgb, collision_rb_rgb))   # [3, 3]
    # The radiated `rb` channel is shown this much stronger than the two incoming ones.
    strengths = np.array([1.0, 1.0, 4.4])[:, None, None, None]

    maxwell_scale = 1.0
    yang_mills_scale = 1.0
    for frame_index, ((potential, maxwell_electric), (links, yang_mills_electric)) in enumerate(paired_states):
        maxwell_channels, _, _ = read_maxwell(potential, maxwell_electric)
        yang_mills_channels, _, _, _ = read_yang_mills(links, yang_mills_electric, coupling_scalar)

        maxwell_strengths = np.sqrt(np.maximum(np.asarray(maxwell_channels.batch().to_array(), dtype=np.float64).reshape((-1,) + topology.shape), 0.0))
        yang_mills_strengths = np.sqrt(np.maximum(np.asarray(yang_mills_channels.batch().to_array(), dtype=np.float64).reshape((-1,) + topology.shape), 0.0))

        # Anchor each panel once to its initial peak so Maxwell and SU(3) enter at matched brightness.
        if frame_index == 0:
            maxwell_scale = max(float(maxwell_strengths[:2].max()) * 0.72, 1e-6)
            yang_mills_scale = max(float(yang_mills_strengths[:2].max()) * 0.72, 1e-6)

        left_img = traced_panel(strengths * maxwell_strengths[:3] / maxwell_scale, inks, box_length, panel_size, shading, rim, gloss, surface)
        right_img = traced_panel(strengths * yang_mills_strengths[:3] / yang_mills_scale, inks, box_length, panel_size, shading, rim, gloss, surface)
        yield np.concatenate((left_img, divider, right_img), axis=1)


def looks_figure(coupling: float, topology: Cubical, box_length: float, first_states: tuple, shown_states: tuple,
                 panel_size: tuple[int, int]) -> Figure:
    """The figure stacks one pair of states rendered with each entry of `finishes` from top to
    bottom, using `first_states` to set the brightness scale as in the animation."""
    rows = [list(gluon_collision_frames(coupling, topology, box_length, [first_states, shown_states], panel_size=panel_size, **finish))[1]
            for finish in finishes]
    return image_figure(np.concatenate(rows, axis=0))


def quark_gluon_scattering_frames(
    coupling: float,
    mass: float,
    topology: Cubical,
    box_length: float,
    states: Iterable[tuple[core.ColorRotor, core.GluonPlane, core.Quark, core.Quark]],
    *,
    panel_size: tuple[int, int] = notebook_panel_size,
) -> Iterator[np.ndarray]:
    """This generator yields side-by-side frames from inside the periodic box for coupled
    quark-gluon scattering. The left panel shows the red and green quark densities over a faint
    violet outline of the incoming gluon pulse, and the right panel shows the gluon energy across
    the `rg` channel in magenta, the neutral channels in gold, and secondary channels in cyan."""
    spacing = box_length / topology.shape[0]
    _, height = panel_size
    divider = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)
    read_observables = core.compiled_coupled_observables(topology, spacing, mass)
    coupling_scalar = jnp.float64(coupling)
    quark_inks = np.stack((quark_ruby_rgb, quark_emerald_rgb, gluon_mist_rgb))   # [3, 3]
    gluon_inks = np.stack((gluon_rg_rgb, gluon_cartan_rgb, gluon_secondary_rgb))   # [3, 3]

    quark_scale = 1.0
    gluon_scale = 1.0
    for frame_index, (links, electric, quark, quark_momentum) in enumerate(states):
        colour_densities, channel_energies, _, _, _, _ = read_observables(links, electric, quark, quark_momentum, coupling_scalar)

        densities = np.asarray(colour_densities.batch().to_array(), dtype=np.float64).reshape((-1,) + topology.shape)
        channels = np.asarray(channel_energies.batch().to_array(), dtype=np.float64).reshape((-1,) + topology.shape)
        amp_r = np.sqrt(np.maximum(densities[0], 0.0))
        amp_g = np.sqrt(np.maximum(densities[1], 0.0))
        amp_rg = np.sqrt(np.maximum(channels[0], 0.0))
        amp_cartan = np.sqrt(np.maximum(channels[3], 0.0))
        amp_secondary = np.sqrt(np.maximum(channels[1] + channels[2], 0.0))

        if frame_index == 0:
            quark_scale = max(float(amp_r.max()) * 0.72, 1e-6)
            gluon_scale = max(float(amp_rg.max()) * 0.76, 1e-6)

        # Left panel: Ruby and Emerald quark densities with a delicate amethyst gluon cue.
        quark_readings = np.stack((amp_r / quark_scale, 1.55 * amp_g / quark_scale, 0.28 * amp_rg / gluon_scale))
        left_img = traced_panel(quark_readings, quark_inks, box_length, panel_size)
        # Right panel: live rg-gluon pulse (magenta), quark-sourced Cartan recoil (gold), secondary (cyan).
        gluon_readings = np.stack((amp_rg, 1.45 * amp_cartan, 2.20 * amp_secondary)) / gluon_scale
        right_img = traced_panel(gluon_readings, gluon_inks, box_length, panel_size)
        yield np.concatenate((left_img, divider, right_img), axis=1)


def three_quark_frames(
    topology: Cubical, box_length: float, states: Iterable[tuple[core.Scalar, core.Scalar]],
    *, panel_size: tuple[int, int] = (140, 140),
) -> Iterator[np.ndarray]:
    """This generator yields side-by-side frames for two three-quark runs stacked as two rows, seen
    from inside the periodic box. The left column shows the first quark's red, green, and blue
    densities, and the right column shows the colour-neutral three-quark density in white, scaled
    to the initial peaks of the first run."""
    _, height = panel_size
    across = np.full((height, panel_gap, 3), gap_rgb, dtype=np.uint8)
    white = np.ones((1, 3), dtype=np.float32)
    scales = None
    for colours, singlets in states:
        shades = np.sqrt(np.asarray(colours.batch().to_array(), dtype=np.float64)).reshape((-1, 3) + topology.shape)   # [..., 3, n, n, n]
        whole = np.sqrt(np.asarray(singlets.batch().to_array(), dtype=np.float64)).reshape((-1, 1) + topology.shape)   # [..., 1, n, n, n]
        scales = (max(0.8 * shades[0].max(), 1e-12), max(0.8 * whole[0].max(), 1e-12)) if scales is None else scales
        rows = [
            np.concatenate((
                traced_panel(shade / scales[0], volumes.blade_inks, box_length, panel_size), across,
                traced_panel(one / scales[1], white, box_length, panel_size),
            ), axis=1)
            for shade, one in zip(shades, whole)
        ]
        between = np.full((panel_gap, rows[0].shape[1], 3), gap_rgb, dtype=np.uint8)
        yield np.concatenate([piece for row in rows for piece in (row, between)][:-1], axis=0)


def colour_shares_figure(times: np.ndarray, shares: core.Scalar) -> Figure:
    """The figure plots the share of the first quark in red, green, and blue against time."""
    figure, axis = charts.subplots(340, 240)
    for share, colour in zip(np.asarray(shares.to_array()).T, (ruby_hex, emerald_hex, "#2563eb")):
        axis.plot(times, share, color=colour)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("time")
    axis.set_ylabel("share of the first quark")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return figure


# --- Three-panel QCD verification chart -----------------------------------------------
def plain_axes(axis: plt.Axes) -> None:
    """A quantity chart keeps faint left and bottom spines with compact ticks."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("0.75")
    axis.tick_params(color="0.75")


def sci_tex(value: float) -> str:
    """This helper formats a positive scalar in LaTeX scientific notation."""
    if value <= 0.0:
        return "0"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / (10.0 ** exponent)
    return rf"{mantissa:.1f}\times 10^{{{exponent}}}"


@charts.style()
def physics_tests_figure(
    collision_times: np.ndarray,
    ym_rb_energy: core.Scalar,
    maxwell_rb_energy: core.Scalar,
    ym_total_energy: core.Scalar,
    scaling_couplings: np.ndarray,
    scaling_peak_rb: core.Scalar,
    scatter_times: np.ndarray,
    quark_r_share: core.Scalar,
    quark_g_share: core.Scalar,
    matter_energy: core.Scalar,
    ym_gauss_residual: core.Scalar,
    coupled_gauss_residual: core.Scalar,
    coupled_total_energy: core.Scalar,
) -> Figure:
    """The figure plots three verification panels covering radiated `rb` gluon energy and
    weak-coupling scaling against the non-interacting control on the left, red-to-green quark
    colour transfer and quark energy change in the middle, and Gauss-law and total-energy
    conservation across both runs on the right."""
    rb_ym = np.asarray(ym_rb_energy.to_array(), dtype=np.float64)
    rb_mx = np.asarray(maxwell_rb_energy.to_array(), dtype=np.float64)
    h_ym_col = np.asarray(ym_total_energy.to_array(), dtype=np.float64)
    peaks = np.asarray(scaling_peak_rb.to_array(), dtype=np.float64)
    pr = np.asarray(quark_r_share.to_array(), dtype=np.float64)
    pg = np.asarray(quark_g_share.to_array(), dtype=np.float64)
    h_mat = np.asarray(matter_energy.to_array(), dtype=np.float64)
    g_ym = np.asarray(ym_gauss_residual.to_array(), dtype=np.float64)
    g_cp = np.asarray(coupled_gauss_residual.to_array(), dtype=np.float64)
    h_cp = np.asarray(coupled_total_energy.to_array(), dtype=np.float64)

    figure, (ax_col, ax_sc, ax_con) = charts.subplots(
        *physics_chart_size,
        ncols=3,
        gridspec_kw={"width_ratios": [1.08, 1.08, 1.04]},
        layout="constrained",
    )

    # Panel (a): Spontaneous rb creation E_rb(t) in SU(3) vs zero in Maxwell control + g^2 slope.
    t1_end = float(collision_times[-1])
    rb_pct = 100.0 * rb_ym / max(float(h_ym_col[0]), 1e-12)
    mx_pct = 100.0 * rb_mx / max(float(h_ym_col[0]), 1e-12)
    ax_col.plot(collision_times, rb_pct, color=gold_hex, zorder=3)
    ax_col.plot(collision_times, mx_pct, color=slate_hex, linestyle="--", zorder=2)
    slope_g = float(np.log(max(peaks[1], 1e-30) / max(peaks[0], 1e-30)) / np.log(scaling_couplings[1] / scaling_couplings[0]))
    y_top_a = max(float(rb_pct.max()) * 1.24, 1.0)
    peak_i = int(np.argmax(rb_pct))
    ax_col.text(
        float(collision_times[peak_i]),
        float(rb_pct[peak_i]) + 0.05 * y_top_a,
        r"$\mathrm{SU}(3)\; E_{rb}$",
        color=gold_hex, ha="center", va="bottom",
    )
    ax_col.text(0.96 * t1_end, 0.07 * y_top_a, "Maxwell = 0", color=slate_hex, ha="right", va="bottom")
    ax_col.text(
        0.05 * t1_end, 0.86 * y_top_a,
        rf"$E_{{rb}} \propto g^{{{slope_g:.2f}}}$",
        color=ink_hex, ha="left", va="center",
    )
    ax_col.set_xlim(0.0, t1_end)
    ax_col.set_ylim(-0.04 * y_top_a, y_top_a)
    ax_col.set_xlabel(r"time $t$")
    ax_col.set_ylabel(r"$E_{rb} / H_0$ (%)")
    plain_axes(ax_col)

    # Panel (b): Live Ruby -> Emerald colour conversion P_r(t), P_g(t) and matter energy shift dH_mat / H_mat(0).
    t2_end = float(scatter_times[-1])
    dh_mat_frac = (h_mat - h_mat[0]) / max(float(h_mat[0]), 1e-12)
    ax_sc.plot(scatter_times, pr, color=ruby_hex, zorder=3)
    ax_sc.plot(scatter_times, pg, color=emerald_hex, zorder=3)
    ax_sc.plot(scatter_times, np.abs(dh_mat_frac), color=amethyst_hex, linestyle="--", zorder=2)
    ax_sc.text(0.05 * t2_end, 0.90, r"$P_r$", color=ruby_hex, ha="left", va="top")
    ax_sc.text(0.96 * t2_end, float(pg[-1]) + 0.05, r"$P_g$", color=emerald_hex, ha="right", va="bottom")
    mid_i = len(dh_mat_frac) // 2
    ax_sc.text(
        0.38 * t2_end,
        float(np.abs(dh_mat_frac[mid_i])) + 0.09,
        r"$|\Delta H_{\mathrm{q}}|/H_{\mathrm{q}0}$",
        color=amethyst_hex, ha="center", va="bottom",
    )
    ax_sc.set_xlim(0.0, t2_end)
    ax_sc.set_ylim(-0.04, 1.12)
    ax_sc.set_yticks([0.0, 0.5, 1.0])
    ax_sc.set_xlabel(r"time $t$")
    ax_sc.set_ylabel("colour share")
    plain_axes(ax_sc)

    # Panel (c): Log-scale conservation of symplectic total energy and discrete non-abelian Gauss's law.
    dh_ym = np.maximum(np.abs(h_ym_col - h_ym_col[0]) / max(float(h_ym_col[0]), 1e-12), 1e-16)
    dh_cp = np.maximum(np.abs(h_cp - h_cp[0]) / max(float(h_cp[0]), 1e-12), 1e-16)
    g_ym_pos = np.maximum(g_ym, 1e-16)
    g_cp_pos = np.maximum(g_cp, 1e-16)
    tau_col = collision_times / max(t1_end, 1e-12)
    tau_sc = scatter_times / max(t2_end, 1e-12)
    ax_con.semilogy(tau_col, dh_ym, color=gold_hex, zorder=3)
    ax_con.semilogy(tau_sc, dh_cp, color=ruby_hex, linestyle="--", zorder=3)
    ax_con.semilogy(tau_col, g_ym_pos, color=amethyst_hex, zorder=4)
    ax_con.semilogy(tau_sc, g_cp_pos, color=emerald_hex, linestyle="--", zorder=4)
    ax_con.text(0.52, 2.5e-3, r"$|\Delta H|/H_0$", color=ink_hex, ha="center", va="bottom")
    ax_con.text(
        0.97, 3.5e-11,
        rf"$|D\!\cdot\!E - g\rho| \leq {sci_tex(float(max(g_ym.max(), g_cp.max())))}$",
        color=ink_hex, ha="right", va="bottom",
    )
    ax_con.set_xlim(0.0, 1.0)
    ax_con.set_ylim(1e-16, 1e-1)
    ax_con.set_yticks([1e-14, 1e-9, 1e-4])
    ax_con.set_xlabel(r"run fraction $t / T$")
    ax_con.set_ylabel("conservation error")
    plain_axes(ax_con)
    return figure


def log_physics_summary(
    ym_rb_energy: core.Scalar,
    maxwell_rb_energy: core.Scalar,
    ym_total_energy: core.Scalar,
    scaling_couplings: np.ndarray,
    scaling_peak_rb: core.Scalar,
    quark_r_share: core.Scalar,
    quark_g_share: core.Scalar,
    quark_b_share: core.Scalar,
    matter_energy: core.Scalar,
    ym_gauss_residual: core.Scalar,
    coupled_gauss_residual: core.Scalar,
    coupled_total_energy: core.Scalar,
) -> None:
    """This function prints the verification metrics for the gluon-collision and quark-scattering
    runs."""
    rb_ym = np.asarray(ym_rb_energy.to_array(), dtype=np.float64)
    rb_mx = np.asarray(maxwell_rb_energy.to_array(), dtype=np.float64)
    h_ym = np.asarray(ym_total_energy.to_array(), dtype=np.float64)
    peaks = np.asarray(scaling_peak_rb.to_array(), dtype=np.float64)
    pr = np.asarray(quark_r_share.to_array(), dtype=np.float64)
    pg = np.asarray(quark_g_share.to_array(), dtype=np.float64)
    pb = np.asarray(quark_b_share.to_array(), dtype=np.float64)
    h_mat = np.asarray(matter_energy.to_array(), dtype=np.float64)
    g_ym = float(np.max(np.asarray(ym_gauss_residual.to_array(), dtype=np.float64)))
    g_cp = float(np.max(np.asarray(coupled_gauss_residual.to_array(), dtype=np.float64)))
    h_cp = np.asarray(coupled_total_energy.to_array(), dtype=np.float64)
    slope_g = float(np.log(max(peaks[1], 1e-30) / max(peaks[0], 1e-30)) / np.log(scaling_couplings[1] / scaling_couplings[0]))
    dh_ym = float(np.max(np.abs(h_ym - h_ym[0])) / max(h_ym[0], 1e-12))
    dh_cp = float(np.max(np.abs(h_cp - h_cp[0])) / max(h_cp[0], 1e-12))
    print(
        f"QCD summary | Sim 1 collision: E_rb(0)={rb_ym[0]:.1e}, peak E_rb/H_init={100*rb_ym.max()/h_ym[0]:.2f}% "
        f"(Maxwell max={rb_mx.max():.1e}), weak g^p slope={slope_g:.3f}, "
        f"max|D.E|={g_ym:.2e}, |dH/H_init|={dh_ym:.2e} | "
        f"Sim 2 coupled Q+G: P_r={pr[0]:.3f}->{pr[-1]:.3f}, P_g={pg[0]:.3f}->peak {pg.max():.3f}->{pg[-1]:.3f}, "
        f"P_b max={pb.max():.1e}, H_mat={h_mat[0]:.2f}->{h_mat[-1]:.2f} (peak {h_mat.max():.2f}), "
        f"max|D.E-g*rho|={g_cp:.2e}, |dH/H_init|={dh_cp:.2e}"
    )
