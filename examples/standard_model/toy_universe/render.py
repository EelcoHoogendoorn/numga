"""Pictures of a fourteen-dimensional toy universe on a focused simplicial three-sphere, seen by an eye inside
it, and the shared-style diagnostic charts.

The three-sphere panels are traced by `numga.render.volumes` along great circles through its tetrahedra from
fixed viewpoints, with a 600-cell's great circles for reference. Each panel renders vertex probability and
gluon densities as volumes in distinct colours, showing the electron cloud, the `W^+` packet and the escaping
neutrino in `render_w_scattering_frames`, and the quark packet's red, green and blue colour densities, the
electron cloud and the gluon field density in `render_unified_atom_frames`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache
import itertools
import os
from pathlib import Path
import subprocess

from matplotlib.figure import Figure
import numpy as np

from examples import PLOT_DIR
from examples.standard_model.toy_universe import core
from examples.util import charts
from examples.util.panels import image_figure
from numga import stack
from numga.extensor import Extensor
from numga.render import volumes as tracing

panel_shape = (280, 280)
notebook_panel_shape = (180, 180)
setup_panel_shape = (200, 200)
panel_gap = 2
gap_rgb = np.array([16, 20, 34], dtype=np.uint8)
# The colour of empty space and the tetrahedra a ray may cross, which the example's web page shares.
scene_background = np.array([0.008, 0.012, 0.024], dtype=np.float32)
n_portal_steps = 128
# How far around the sphere a ray runs on.
view_distance = 2.95
# The share of full intensity below which a density shows nothing, and how much a unit angle of it at full intensity
# hides.
floor, opacity = 0.15, 2.5
# The share of a recording's readings that lie below the one shown at full intensity.
exposure_percentile = 99.3
# The inks of the electron's, the neutrino's and the `W^+` boson's probability densities, and of the gluon field's
# density; a quark's three colour densities are red, green and blue, beside which the electron's and the gluon
# field's inks are pale.
electron_ink = np.array([0.62, 0.86, 1.00])                                   # [3]
neutrino_ink = np.array([1.00, 0.66, 0.12])                                   # [3]
weak_ink = np.array([1.00, 0.20, 0.70])                                       # [3]
gluon_ink = np.array([0.86, 0.78, 0.60])                                      # [3]
# The share of its full intensity at which the gluon field is shown beside a quark's colours: a haze around them.
gluon_share = 0.75

blue = "#0072B2"
orange = "#D55E00"
teal = "#009E73"
purple = "#882255"
red = "#CC3344"
green = "#1B9E55"
royal = "#2868D8"
muted = "#6E7681"


# --- plumbing -------------------------------------------------------------------------
def scalar_array(value: object) -> np.ndarray:
    """Reading a scalar extensor or numeric sequence produces a flat `float64` array strictly at the
    plotting boundary."""
    if isinstance(value, Extensor):
        val = value.batch() if value.gatype.fields else value
        return np.asarray(val.to_array(), dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


def save_mp4(frames: Iterable[np.ndarray], name: str, fps: int = 25) -> Path:
    """Encoding native-pixel `[H, W, 3]` uint8 RGB frames via `ffmpeg` writes `PLOT_DIR/<name>.mp4`."""
    path = PLOT_DIR / f"{name}.mp4"
    frame_list = list(frames)
    if os.environ.get("NUMGA_NO_PLOT_WRITES") == "1" or not frame_list:
        return path
    height, width, _ = frame_list[0].shape
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frame_list:
        proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret} writing {path}")
    print(f"Saved {path}")
    return path


# =============================================================================
# 1. Views from inside the three-sphere (numga.render.volumes)
# =============================================================================

# The example's live web page (`web.py`) draws with a 600-cell's vertices and edges, the observer's lamps and a
# shell's gain, which are kept here beside the observer both share.
@cache
def build_600_cell_web() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtle symmetry-broken 600-cell geodesic arcs and vertices in `(w, x, y, z)` coordinates."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi
    verts = []
    for axis in range(4):
        for sign in (-1.0, 1.0):
            coord = [0.0, 0.0, 0.0, 0.0]
            coord[axis] = sign
            verts.append(coord)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        verts.append(list(signs))
    base = [phi / 2.0, 0.5, inv_phi / 2.0, 0.0]
    for perm in itertools.permutations(range(4)):
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        if inv % 2 != 0:
            continue
        for s0, s1, s2 in itertools.product((-1.0, 1.0), repeat=3):
            vals = [s0 * base[0], s1 * base[1], s2 * base[2], 0.0]
            verts.append([vals[perm.index(k)] for k in range(4)])

    v_arr = np.unique(np.round(np.array(verts, dtype=np.float64), 10), axis=0)
    pts = (
        core.smv.w.dual() * v_arr[:, 0]
        + core.smv.x.dual() * v_arr[:, 1]
        + core.smv.y.dual() * v_arr[:, 2]
        + core.smv.z.dual() * v_arr[:, 3]
    )                                                                         # [V] Point-
    rot = ((core.smv.xw * (0.317 / 2.0)).exp() * (core.smv.yz * (0.473 / 2.0)).exp()).cast(core.Motor)   # [] Motor+
    pts_rot = rot >> pts                                                      # [V] Point-
    vr = (core.spatial_planes[None, :] & pts_rot[:, None]).to_array()
    dots = vr @ vr.T
    ii, jj = np.where((dots > phi / 2.0 - 1e-4) & (dots < phi / 2.0 + 1e-4))
    mask = ii < jj
    return vr, vr[ii[mask]], vr[jj[mask]]


def points_from_wxyz(arr: np.ndarray) -> core.Point:
    """Packing `[N, 4]` `(w, x, y, z)` coordinates produces typed `core.Point` extensors."""
    return (
        core.smv.w.dual() * arr[:, 0]
        + core.smv.x.dual() * arr[:, 1]
        + core.smv.y.dual() * arr[:, 2]
        + core.smv.z.dual() * arr[:, 3]
    )


def s3_camera_frame(eye_distance: float, azimuth: float, elevation: float) -> tuple[core.Motor, core.Point, core.Point]:
    """Locked observer motor placed at geodesic distance `eye_distance` on `S^3` looking toward
    `origin` together with warm key and cool fill lamps."""
    base = (core.smv.xw * (-eye_distance / 2.0)).exp()                        # [] Motor+
    orbit = (core.smv.xy * (azimuth / 2.0)).exp() * (core.smv.xz * (elevation / 2.0)).exp()   # [] Motor+
    eye = (orbit * base).cast(core.Motor)                                     # [] Motor+
    key_offset = core.origin + core.smv.x.dual() * 0.14 + core.smv.y.dual() * 0.56 + core.smv.z.dual() * 0.50    # [] Point-
    fill_offset = core.origin - core.smv.x.dual() * 0.10 - core.smv.y.dual() * 0.62 - core.smv.z.dual() * 0.34   # [] Point-
    key_lamp = eye >> (key_offset / key_offset.dual_inverse().norm())         # [] Point-
    fill_lamp = eye >> (fill_offset / fill_offset.dual_inverse().norm())      # [] Point-
    return eye, key_lamp, fill_lamp


def radial_shell_gain(sphere: core.SphereDomain) -> core.SpaceScalar:
    """Three-sphere shell area factor highlighting expanding spherical neutrino fronts across `S^3`."""
    height = (core.smv.w & sphere.vertices).clip(-1.0, 1.0)                   # SpaceScalar+[V]
    sin_sq = (1.0 - height.squared()).clip(0.0, None)                         # SpaceScalar+[V]
    return 0.25 + 2.2 * sin_sq.square_root() * sin_sq.square_root().square_root()


def view_of(eye: core.Motor, field_of_view: float, shape: tuple[int, int], fisheye: bool) -> tracing.View:
    """The observer `eye`'s place on the sphere and the three directions it faces along, across and up, its
    picture spanning `field_of_view` from bottom to top through a straight lens or a `fisheye`."""
    place, toward, across, up = eye >> stack((core.origin, core.smv.x.dual(), core.smv.y.dual(), core.smv.z.dual()))
    return tracing.View(place, toward, across, up, field_of_view / 2, view_distance, shape, fisheye)


@cache
def reference_circles() -> core.Point:
    """The great circles of a 600-cell's edges (`[n_circles, 2] Point-`), tilted so that none lies along the eye's
    own directions."""
    tilt = (core.smv.xw * 0.16).exp() * (core.smv.yz * 0.24).exp()            # [] Motor+
    frame = tilt >> stack((core.smv.w, core.smv.x, core.smv.y, core.smv.z)).dual()   # [4] Point-
    return tracing.six_hundred_cell(frame)


def volume_panel(sphere: core.SphereDomain, readings: np.ndarray, inks: np.ndarray, view: tracing.View) -> np.ndarray:
    """One panel (`uint8` RGB `[rows, columns, 3]`) of densities at the vertices (`[V, n]`, full intensity at one)
    as a volume, each in its ink."""
    look = tracing.Look(inks, exposure=1.0, floor=floor, opacity=opacity,
                        background=scene_background)
    return tracing.sphere(tracing.crossed(sphere.topology, sphere.coframe), readings, look, view, tracing.Web(),
                          reference_circles())


def exposed(recording: np.ndarray) -> np.ndarray:
    """A recording of densities (`[n_frames, ..., V]`) as shares of the one shown at full intensity."""
    return recording / np.percentile(recording, exposure_percentile)


def compose_pair(left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
    """Joining two equal-height RGB panels across a two-pixel dark divider builds one side-by-side frame."""
    divider = np.broadcast_to(gap_rgb, (left_rgb.shape[0], panel_gap, 3))
    return np.concatenate((left_rgb, divider, right_rgb), axis=1)


def render_w_scattering_frames(
    sphere: core.SphereDomain,
    frames: Iterable[tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]],
    out_shape: tuple[int, int] = panel_shape,
) -> Iterator[np.ndarray]:
    """Yields side-by-side locked-camera 3D frames of live `W^+` boson scattering off a Higgs-coupled electron,
    drawing the electron, `W^+`, and neutrino densities as volumes on the left beside the same view of `W^+`
    and the neutrino alone on the right."""
    recording = np.stack([[scalar_array(density).reshape(-1) for density in frame] for frame in frames])   # [n_frames, 3, V]
    # One exposure for the whole recording, each species its own.
    electron, neutrino, weak = (exposed(recording[:, species]) for species in range(3))   # [n_frames, V]
    # The view spans more than a quarter turn, which only a fisheye shows without stretching its edges.
    view = view_of(s3_camera_frame(1.57, 0.56, 0.46)[0], np.radians(110.0), out_shape, fisheye=True)
    for rho_e, rho_nu, rho_w in zip(electron, neutrino, weak):
        yield compose_pair(
            volume_panel(sphere, np.stack((rho_e, rho_nu, rho_w), axis=-1), np.stack((electron_ink, neutrino_ink, weak_ink)), view),
            volume_panel(sphere, np.stack((rho_nu, rho_w), axis=-1), np.stack((neutrino_ink, weak_ink)), view))


def render_unified_atom_frames(
    sphere: core.SphereDomain,
    frames: Iterable[tuple[core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar, core.SpaceScalar]],
    out_shape: tuple[int, int] = panel_shape,
) -> Iterator[np.ndarray]:
    """Yields side-by-side locked-camera 3D frames of the unified 14D atom, drawing the quark packet's red, green
    and blue colour densities inside the electron cloud on the left beside a nearer view of those colour
    densities inside the gluon field density on the right. Each frame's trailing Skyrmion radius is omitted."""
    recording = np.stack([[scalar_array(density).reshape(-1) for density in frame[:5]] for frame in frames])   # [n_frames, 5, V]
    # One exposure for the whole recording: the three colours share theirs, so their shares stay what they are.
    colours = np.moveaxis(exposed(recording[:, :3]), 1, -1)                   # [n_frames, V, 3]
    electron, gluon = exposed(recording[:, 3]), gluon_share * exposed(recording[:, 4])   # [n_frames, V]
    atom_view = view_of(s3_camera_frame(1.57, 0.58, 0.44)[0], np.radians(90.0), out_shape, fisheye=False)
    core_view = view_of(s3_camera_frame(1.22, 1.72, 0.34)[0], np.radians(70.0), out_shape, fisheye=False)
    for rgb, rho_e, density in zip(colours, electron, gluon):
        yield compose_pair(
            volume_panel(sphere, np.concatenate((rgb, rho_e[:, None]), axis=-1), np.concatenate((tracing.blade_inks, electron_ink[None])), atom_view),
            volume_panel(sphere, np.concatenate((rgb, density[:, None]), axis=-1), np.concatenate((tracing.blade_inks, gluon_ink[None])), core_view))


def frame_figure(rgb: np.ndarray) -> Figure:
    """Wrapping a rendered RGB frame in a borderless figure displays a three-sphere view inline."""
    return image_figure(rgb)


def draw_setup(sphere: core.SphereDomain, vertex_density: core.SpaceScalar) -> Figure:
    """Locked three-sphere view of a scalar vertex density field on the focused simplicial three-sphere,
    as a volume."""
    density = scalar_array(vertex_density).reshape(-1)                        # [V]
    view = view_of(s3_camera_frame(1.48, 0.54, 0.44)[0], np.radians(102.0), setup_panel_shape, fisheye=True)
    return frame_figure(volume_panel(sphere, (density / density.max())[:, None], gluon_ink[None], view))


# =============================================================================
# 2. Shared-style 2x2 quantitative diagnostic verification chart
# =============================================================================

@charts.style()
def diagnostics_figure(
    w_times: np.ndarray,
    q_lepton: core.Scalar,
    q_w: core.Scalar,
    pnu_left: core.SpaceScalar,
    re_dirac: core.SpaceScalar,
    rnu_left: core.SpaceScalar,
    rw_packet: core.SpaceScalar,
    max_dq_tot: float,
    max_gauss_err: float,
    atom_times: np.ndarray,
    quark_r: core.SpaceScalar,
    quark_g: core.SpaceScalar,
    quark_b: core.SpaceScalar,
    atom_elec: core.SpaceScalar,
    baryon_inv_err: core.Scalar,
    elec_blind_err: core.Scalar,
    ym_gauss_err: core.ColorScalar,
    bench: core.WidthBenchmark,
) -> Figure:
    """Shared-style 2x2 verification chart displaying live `W^+ + e^- -> nu_e` charge conservation, radial
    neutrino escape against the bound electron and `W^+` packet, unified-atom RGB quark mixing under live
    gluon fields with a colour-blind electron, and 14D blade-width scaling on the focused three-sphere."""
    fig, axes = charts.subplots(780, 600, nrows=2, ncols=2, layout="constrained")
    ax_conv, ax_rad = axes[0]
    ax_atom, ax_scale = axes[1]

    # (a) Live W^+ + e^- -> nu_e charge conservation: Q_W, Q_lepton, Q_lepton + Q_W, and P(nu_L).
    t_w = np.asarray(w_times, dtype=float)
    ql_arr = scalar_array(q_lepton)
    qw_arr = scalar_array(q_w)
    qtot_arr = ql_arr + qw_arr
    pnu_arr = scalar_array(pnu_left)

    ax_conv.plot(t_w, qw_arr, color=purple, label=r"$Q_W$")
    ax_conv.plot(t_w, ql_arr, color=blue, label=r"$Q_{\mathrm{lep}}$")
    ax_conv.plot(t_w, qtot_arr, color=teal, linestyle="--", label=r"$Q_{\mathrm{lep}} + Q_W$")
    ax_conv.plot(t_w, pnu_arr, color=orange, label=r"$P(\nu_L)$")
    ax_conv.text(
        0.50, 0.03,
        f"$\\max|\\Delta Q_{{\\mathrm{{tot}}}}|$: {max_dq_tot:.1e}  |  Gauss: {max_gauss_err:.1e}",
        transform=ax_conv.transAxes,
        va="bottom",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D0D7DE", alpha=0.94),
    )
    ax_conv.set_xlabel("Time $t$")
    ax_conv.set_ylabel("Charge / Probability")
    y_lo = min(float(np.min(ql_arr)) - 0.50, -1.50)
    y_hi = max(float(np.max(qw_arr)) + 0.85, 2.85)
    ax_conv.set_ylim(y_lo, y_hi)
    ax_conv.set_title(r"(a) Live $W^+ + e^- \to \nu_L$ charge conservation")
    ax_conv.legend(frameon=False, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.4)

    # (b) Radial escape: <r>(nu_L) streaming outward vs bound <r>(e_L <-> e_R) and live <r>(W^+).
    re_arr = scalar_array(re_dirac)
    rnu_arr = scalar_array(rnu_left)
    rw_arr = scalar_array(rw_packet)
    mask_nu = pnu_arr > 0.02

    if np.any(mask_nu):
        ax_rad.plot(t_w[mask_nu], rnu_arr[mask_nu], color=orange, label=r"$\langle r \rangle(\nu_L)$ escaping")
        r_max = max(float(np.max(rnu_arr[mask_nu])), float(np.max(rw_arr)), float(np.max(re_arr)))
    else:
        r_max = max(float(np.max(rw_arr)), float(np.max(re_arr)))
    ax_rad.plot(t_w, re_arr, color=blue, label=r"$\langle r \rangle(e_L \leftrightarrow e_R)$")
    ax_rad.plot(t_w, rw_arr, color=purple, linestyle="--", label=r"$\langle r \rangle(W^+)$ packet")
    ax_rad.set_xlabel("Time $t$")
    ax_rad.set_ylabel(r"Mean geodesic radius $\langle r \rangle$")
    ax_rad.set_ylim(0.0, r_max * 1.18)
    ax_rad.set_title(r"(b) Neutral $\nu_L$ escape vs bound electron & $W^+$")
    ax_rad.legend(frameon=False, loc="lower right")

    # (c) Unified atom: single quark packet RGB mixing under live SU(3)_C gluons + colour-blind electron.
    t_a = np.asarray(atom_times, dtype=float)
    pr_arr = scalar_array(quark_r)
    pg_arr = scalar_array(quark_g)
    pb_arr = scalar_array(quark_b)
    pe_a_arr = scalar_array(atom_elec)
    ax_atom.plot(t_a, pr_arr, color=red, label=r"$P(u_{rL})$")
    ax_atom.plot(t_a, pg_arr, color=green, label=r"$P(u_{gL})$")
    ax_atom.plot(t_a, pb_arr, color=royal, label=r"$P(u_{bL})$")
    ax_atom.plot(t_a, pe_a_arr, color=muted, linestyle="--", label=r"$P(e_L+e_R)$")
    ax_atom.text(
        0.50, 0.03,
        f"Baryon inv: {float(scalar_array(baryon_inv_err)):.1e}  |  $\\max\\|G_a e\\|$: {float(scalar_array(elec_blind_err)):.1e}",
        transform=ax_atom.transAxes,
        va="bottom",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D0D7DE", alpha=0.94),
    )
    ax_atom.set_xlabel("Time $t$")
    ax_atom.set_ylabel("Species probability")
    ax_atom.set_ylim(-0.18, 1.24)
    ax_atom.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_atom.set_title(r"(c) Unified 14D atom ($u_{r,g,bL}$ + $e_L \leftrightarrow e_R$)")
    ax_atom.legend(frameon=False, loc="upper center", ncol=4, columnspacing=0.8, handlelength=1.3)

    # (d) 3D 14D active blade-width scaling & pure SU(3) YM covariant Gauss check.
    widths = np.asarray(bench.widths, dtype=int)
    step_ms = np.asarray(bench.step_ms, dtype=float)
    state_mb = np.asarray(bench.state_mb, dtype=float)
    x_pos = np.linspace(0.0, len(widths) - 1, len(widths))

    bars = ax_scale.bar(x_pos - 0.18, step_ms, width=0.36, color=blue, alpha=0.88, label="Step time (ms)")
    ax_scale.set_xticks(x_pos)
    ax_scale.set_xticklabels([str(w) for w in widths])
    ax_scale.set_xlabel("Active 14D blades per simplex")
    ax_scale.set_ylabel("1-core step time (ms)", color=blue)
    ax_scale.tick_params(axis="y", labelcolor=blue)
    ax_scale.set_ylim(0.0, float(np.max(step_ms)) * 1.38)
    for bar, val in zip(bars, step_ms):
        ax_scale.text(bar.get_x() + bar.get_width() / 2.0, val + float(np.max(step_ms)) * 0.03,
                      f"{val:.1f}", ha="center", va="bottom", color=blue)

    ax_mem = ax_scale.twinx()
    ax_mem.plot(x_pos + 0.18, state_mb, "-o", color=orange, label="State RAM (MB)")
    ax_mem.set_ylabel("State footprint (MB, f64)", color=orange)
    ax_mem.tick_params(axis="y", labelcolor=orange)
    ax_mem.set_ylim(0.0, float(np.max(state_mb)) * 1.38)
    ax_mem.spines["top"].set_visible(False)

    ax_scale.text(
        0.04, 0.94,
        f"S3 box-border ({bench.total_simplices} simplices)\n"
        f"YM Gauss $\\|D_U^* E\\|$: {float(scalar_array(ym_gauss_err)):.1e}",
        transform=ax_scale.transAxes,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D0D7DE", alpha=0.92),
    )
    ax_scale.set_title("(d) 14D blade scaling & YM Gauss check")
    return fig
