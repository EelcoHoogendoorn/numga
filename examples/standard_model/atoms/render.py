"""This module renders Skyrmion atoms on the three-sphere from locked viewpoints and plots the shared-style atomic verification charts.

The three-sphere panels are traced by `numga.render.volumes` along great circles through its tetrahedra from locked eyes, with a 600-cell's great circles for reference. `nucleus_panel` shows a nucleus as the surface on which its baryon density crosses a level, coloured by the chiral field's three pion planes `(de, ea, ad)` as red, green, and blue. `render_atom_frames` sets the atom beside its emitted photon field, placing that surface inside the electron's probability density as a volume (`atom_light`) on the left and the strengths of the transverse electric and magnetic fields in amber and blue on the right.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache

from matplotlib.figure import Figure
import numpy as np

from examples.standard_model.atoms import core
from examples.util import charts
from examples.util.panels import image_figure
from numga import stack
from numga.extensor import Extensor
from numga.render import volumes as tracing

# --- plumbing -------------------------------------------------------------------------
panel_shape = (280, 280)
panel_gap = 2
gap_rgb = np.array([18, 22, 36], dtype=np.uint8)
# How far around the sphere a ray runs on.
view_distance = 2.95
# How much of what lies behind it a unit angle of a surface hides: enough to close it within a tetrahedron.
surface_opacity = 60.0
# The share of a nucleus's largest baryon density at which its surface is drawn.
nucleus_share = 0.35
# The chiral field's three pion planes, shown as red, green, and blue.
pion_planes = stack((core.mv.de, core.mv.ea, core.mv.ad))                     # [3] Rate+
# The inks of the electron's probability density, and of the electric and magnetic field strengths.
cloud_ink = np.array([0.62, 0.86, 1.00])                                      # [3]
field_inks = np.array([[1.00, 0.66, 0.12], [0.10, 0.40, 1.00]])               # [2, 3]
# Threshold floor and optical opacity for the electron cloud and photon field volumes.
cloud_floor, cloud_opacity = 0.3, 2.0
field_floor, field_opacity = 0.3, 2.0
# Exposure percentile over a recording's vertex readings.
exposure_percentile = 99.3

# What a stretch of a ray gathers in the atom's panel. A reading holds the chiral field's three pion components and
# the electron's probability density; the relief is the nucleus's baryon density. The electron's density shows as a
# volume in its ink, and where the baryon density stands above its level the ray stops on the nucleus, coloured by
# the pion components and lit as `volumes.skin` lights a surface.
atom_light = tracing.Gathering(tracing.inking + """
var<uniform> level: f32;
var<uniform> band: f32;
var<uniform> cloud_floor: f32;
var<uniform> cloud_opacity: f32;

fn gathered(light: Light, reading: vec4<f32>, height: f32, surface: vec3<f32>, stretch: f32, depth: f32) -> Light {
    let cloud = max(abs(reading.w) / exposure - cloud_floor, 0.0) / (1.0 - cloud_floor);
    let veiled = 1.0 - exp(-cloud_opacity * cloud * stretch);
    let through = Light(light.colour + light.passing * veiled * ink_3, light.passing * (1.0 - veiled));
    let inside = smoothstep(level, level + band, height);
    let hidden = 1.0 - exp(-opacity * inside * stretch);
    let nucleus = lighted(inked(vec4<f32>(abs(reading.xyz), 0.0)), surface);
    return Light(through.colour + through.passing * hidden * nucleus, through.passing * (1.0 - hidden));
}
""", {}, {})


def _as_array(value: object) -> np.ndarray:
    """This helper reads a flat `float64` array from a scalar extensor or numeric sequence at the plotting boundary."""
    if isinstance(value, Extensor):
        val = value.batch() if value.gatype.fields else value
        return np.asarray(val.to_array(), dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


# --- views from inside the three-sphere (numga.render.volumes) ------------------------
def view_of(eye_distance: float, azimuth: float, elevation: float, field_of_view: float, shape: tuple[int, int],
            fisheye: bool) -> tracing.View:
    """A three-sphere view places the eye `eye_distance` from `origin` facing it, turned by `azimuth` and `elevation`, spanning `field_of_view` vertically through a straight or fisheye lens."""
    orbit = (core.mv.xy * (azimuth / 2)).exp() * (core.mv.xz * (elevation / 2)).exp()   # [] Motor+
    eye = (orbit * (core.mv.xw * (-eye_distance / 2)).exp()).cast(core.Motor)  # [] Motor+
    place, toward, across, up = eye >> stack((core.origin, core.mv.x.dual(), core.mv.y.dual(), core.mv.z.dual()))
    return tracing.View(place, toward, across, up, field_of_view / 2, view_distance, shape, fisheye)


@cache
def reference_circles() -> core.Point:
    """The great circles of a 600-cell's edges (`[n_circles, 2] Point-`) tilt off the eye axes to provide spatial orientation."""
    tilt = ((core.mv.xw * 0.16).exp() * (core.mv.yz * 0.24).exp()).cast(core.Motor)   # [] Motor+
    frame = tilt >> stack((core.mv.w, core.mv.x, core.mv.y, core.mv.z)).dual()   # [4] Point-
    return tracing.six_hundred_cell(frame)


def nucleus_readings(domain: core.AtomDomain, skyrmion: core.Chiral) -> tuple[np.ndarray, np.ndarray]:
    """Vertex readings supply baryon density normalized to its maximum (`[V]`) and the chiral field's three pion plane components (`[V, 3]`)."""
    baryon = core.baryon_vertex_density(domain, skyrmion).batch()             # [V] Scalar+
    density = np.asarray((baryon / baryon.max()).to_array()).reshape(-1)
    pion = np.stack([np.asarray(plane.reverse().scalar_product(skyrmion.batch()).to_array()).reshape(-1)
                     for plane in pion_planes], axis=-1)
    return density, pion


def nucleus_panel(domain: core.AtomDomain, skyrmion: core.Chiral, view: tracing.View) -> np.ndarray:
    """An RGB panel (`uint8` `[rows, columns, 3]`) draws a nucleus where its baryon density crosses `nucleus_share` of its peak, coloured by the chiral field's three pion planes."""
    density, pion = nucleus_readings(domain, skyrmion)
    look = tracing.Look(tracing.blade_inks, exposure=1.0, opacity=surface_opacity)
    return tracing.sphere_surface(tracing.crossed(domain.topology, domain.coframe), pion, density, nucleus_share,
                                  look, view, tracing.Web(), reference_circles())


def compose_atom_pair(left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
    """A side-by-side RGB frame joins two equal-height panels across a two-pixel dark divider."""
    divider = np.broadcast_to(gap_rgb, (left_rgb.shape[0], panel_gap, 3))
    return np.concatenate((left_rgb, divider, right_rgb), axis=1)


def render_atom_frames(
    domain: core.AtomDomain,
    skyrmion: core.Chiral,
    frames: Iterable[tuple[core.Scalar, core.Scalar, core.Scalar]],
    out_shape: tuple[int, int] = panel_shape,
) -> Iterator[np.ndarray]:
    """Each yielded side-by-side RGB frame shows the atom from two locked viewpoints, with the nucleus surface inside the electron's cloud on the left and the transverse electric and magnetic field strengths in amber and blue on the right."""
    cells = tracing.crossed(domain.topology, domain.coframe)
    web, circles = tracing.Web(), reference_circles()
    density, pion = nucleus_readings(domain, skyrmion)
    # Both eyes stand a quarter of the way around the sphere from the nucleus; the wider view uses a fisheye lens.
    atom_view = view_of(1.57, 0.58, 0.50, np.radians(90.0), out_shape, fisheye=False)
    wide_view = view_of(1.57, 0.42, 0.44, np.radians(118.0), out_shape, fisheye=True)

    recording = np.stack([[_as_array(field).reshape(-1) for field in frame] for frame in frames])   # [n_frames, 3, V]
    cloud = recording[:, 0]                                                   # [n_frames, V]
    # A field's strength is the square root of its energy density.
    strengths = np.sqrt(np.maximum(recording[:, 1:], 0.0))                    # [n_frames, 2, V]
    # One exposure for the whole recording, each field its own.
    cloud_exposure = np.percentile(cloud, exposure_percentile)
    field_exposure = np.percentile(strengths, exposure_percentile, axis=(0, 2))[:, None]   # [2, 1]
    atom_values = tracing.skinned(
        tracing.Look(np.concatenate((tracing.blade_inks, cloud_ink[None])), exposure=1.0, opacity=surface_opacity),
        nucleus_share) | dict(cloud_floor=np.float32(cloud_floor), cloud_opacity=np.float32(cloud_opacity))
    field_look = tracing.Look(field_inks, exposure=1.0, floor=field_floor, opacity=field_opacity)

    for electron, (electric, magnetic) in zip(cloud / cloud_exposure, strengths / field_exposure):
        atom = tracing.trace_sphere(cells, np.concatenate((pion, electron[:, None]), axis=-1), density, atom_view, web,
                                    circles, atom_light, atom_values)
        photon = tracing.sphere(cells, np.stack((electric, magnetic), axis=-1), field_look, wide_view, web, circles)
        yield compose_atom_pair(atom, photon)


def atom_frame_figure(rgb: np.ndarray) -> Figure:
    """A borderless figure wraps a rendered three-sphere RGB frame for inline display."""
    return image_figure(rgb)


def draw_nucleus(domain: core.AtomDomain, skyrmion: core.Chiral) -> Figure:
    """A locked-viewpoint still figure draws `skyrmion` at the north pole as the baryon-density surface coloured by its pion planes."""
    view = view_of(1.18, 0.58, 0.50, np.radians(72.0), panel_shape, fisheye=False)
    return atom_frame_figure(nucleus_panel(domain, skyrmion, view))


# --- shared-style three-panel atomic verification figure ------------------------------
blue = "#0072B2"
orange = "#D55E00"
teal = "#009E73"
purple = "#882255"
muted = "#6E7681"


def _draw_levels(
    ax_spec,
    ax_fns,
    mass: float,
    r_rms_values: core.Scalar,
    e_1s_values: core.Scalar,
    e_2p_values: core.Scalar,
    e_2s_values: core.Scalar,
) -> None:
    """This helper plots bound levels around a compact and a wide proton beside the `2s - 2p` gap against squared nuclear charge radius."""
    r_rms = _as_array(r_rms_values)
    r_sq = r_rms ** 2
    e_1s = _as_array(e_1s_values)
    e_2p = _as_array(e_2p_values)
    e_2s = _as_array(e_2s_values)
    shift_mev = (e_2s - e_2p) * 1e3

    # Panel (a): Relativistic 1H bound-state energy levels for compact vs wide B = 1 proton Skyrmion.
    ax_spec.axhline(mass, color=muted, linestyle="--", zorder=1)
    ax_spec.text(1.42, mass + 0.005, r"$m_e$", color=muted, ha="right", va="bottom")
    cols_x = (0.30, 1.06)
    indices = (0, len(r_rms) - 1)
    col_labels = (f"compact\n$r={r_rms[0]:.2f}$", f"wide\n$r={r_rms[-1]:.2f}$")
    for x0, idx in zip(cols_x, indices):
        span = 0.22
        ax_spec.hlines(e_1s[idx], x0 - span, x0 + span, color=blue, linewidth=2.4)
        ax_spec.hlines(e_2p[idx], x0 - span, x0 + span, color=teal, linewidth=2.4)
        ax_spec.hlines(e_2s[idx], x0 - span, x0 + span, color=orange, linewidth=2.4)
        bx = x0 + span + 0.04
        ax_spec.plot([bx, bx], [e_2p[idx], e_2s[idx]], color=orange, linewidth=1.2)
        ax_spec.plot([bx - 0.025, bx + 0.025], [e_2p[idx], e_2p[idx]], color=orange, linewidth=1.0)
        ax_spec.plot([bx - 0.025, bx + 0.025], [e_2s[idx], e_2s[idx]], color=orange, linewidth=1.0)
    ax_spec.text(cols_x[0] - 0.25, e_1s[0], "$1s$", color=blue, ha="right", va="center")
    ax_spec.text(cols_x[0] - 0.25, e_2p[0] - 0.004, "$2p$", color=teal, ha="right", va="top")
    ax_spec.text(cols_x[0] - 0.25, e_2s[0] + 0.004, "$2s$", color=orange, ha="right", va="bottom")
    ax_spec.set_xlim(-0.18, 1.46)
    ax_spec.set_ylim(float(e_1s.min()) - 0.04, mass + 0.04)
    ax_spec.set_xticks(cols_x)
    ax_spec.set_xticklabels(col_labels)
    ax_spec.set_ylabel("Energy $E$")
    ax_spec.set_title("$^1$H bound shells")

    # Panel (b): Finite-nuclear-size shift E(2s) - E(2p) vs squared Skyrmion charge radius.
    ax_fns.plot(r_sq, shift_mev, "-o", color=orange, label="$E(2s) - E(2p)$")
    ax_fns.fill_between(r_sq, 0.0, shift_mev, color=orange, alpha=0.12)
    ax_fns.set_xlabel(r"Squared nuclear radius $r_{\mathrm{rms}}^2$")
    ax_fns.set_ylabel(r"$[E(2s) - E(2p)] \times 10^3$")
    ax_fns.set_ylim(0.0, float(shift_mev.max()) * 1.18)
    ax_fns.set_title("Finite-nuclear-size shift")
    ax_fns.legend(frameon=False, loc="lower right")
    for ax in (ax_spec, ax_fns):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def _draw_emission(
    ax_em,
    ax_cons,
    times_values: core.Scalar,
    e_mag_values: core.Scalar,
    e_elec_dyn_values: core.Scalar,
    gauss_values: core.Scalar,
    continuity_values: core.Scalar,
) -> None:
    """This helper plots emitted photon field energies against time above the Gauss and Noether charge-conservation residuals."""
    # Panel (c, top): Live 1s + 2p dipole magnetic energy E_B(t) and transverse electric energy E_{E,perp}(t).
    times = _as_array(times_values)
    e_mag = _as_array(e_mag_values) * 1e3
    e_dyn = _as_array(e_elec_dyn_values) * 1e3
    ax_em.plot(times, e_mag, color=teal, label=r"$E_B$")
    ax_em.plot(times, e_dyn, color=orange, linestyle="--", label=r"$E_{E,\perp}$")
    peak_em = max(float(e_mag.max()), float(e_dyn.max()), 1e-6)
    ax_em.set_ylim(0.0, peak_em * 1.42)
    ax_em.set_ylabel(r"$E_{\mathrm{photon}} \times 10^3$")
    ax_em.set_title("Emission & conservation")
    ax_em.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.1, columnspacing=0.7)
    ax_em.tick_params(labelbottom=False)

    # Panel (c, bottom): Machine-precision discrete Gauss's law and Noether current continuity residuals.
    gauss = np.maximum(_as_array(gauss_values), 1e-17)
    cont = np.maximum(_as_array(continuity_values), 1e-17)
    ax_cons.semilogy(times, gauss, color=blue, label="Gauss")
    ax_cons.semilogy(times[1:], cont[1:], color=purple, linestyle=":", label="Noether")
    ax_cons.set_xlabel("Time $t$")
    ax_cons.set_ylabel("Residual")
    ax_cons.set_ylim(1e-16, 4e-11)
    ax_cons.set_yticks([1e-16, 1e-14, 1e-12])
    ax_cons.legend(
        frameon=False, loc="upper left", ncol=2,
        handlelength=0.9, handletextpad=0.35, columnspacing=0.5, borderaxespad=0.25,
    )

    for ax in (ax_em, ax_cons):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


@charts.style()
def levels_figure(
    mass: float,
    r_rms: core.Scalar,
    e_1s: core.Scalar,
    e_2p: core.Scalar,
    e_2s: core.Scalar,
) -> Figure:
    """A two-panel chart compares bound electron levels around a compact and a wide proton beside the `2s - 2p` gap against squared nuclear charge radius."""
    fig, (ax_spec, ax_fns) = charts.subplots(540, 310, nrows=1, ncols=2, layout="constrained")
    _draw_levels(ax_spec, ax_fns, mass, r_rms, e_1s, e_2p, e_2s)
    return fig


@charts.style()
def emission_figure(
    times: core.Scalar,
    e_mag: core.Scalar,
    e_elec_dyn: core.Scalar,
    gauss_residuals: core.Scalar,
    continuity_residuals: core.Scalar,
) -> Figure:
    """A stacked chart plots emitted photon field energies against time above the Gauss and Noether charge-conservation residuals."""
    fig, (ax_em, ax_cons) = charts.subplots(320, 310, nrows=2, ncols=1, sharex=True, layout="constrained", height_ratios=[1.2, 1.0])
    _draw_emission(ax_em, ax_cons, times, e_mag, e_elec_dyn, gauss_residuals, continuity_residuals)
    return fig


@charts.style()
def physics_tests_figure(
    mass: float,
    r_rms: core.Scalar,
    e_1s: core.Scalar,
    e_2p: core.Scalar,
    e_2s: core.Scalar,
    times: core.Scalar,
    e_mag: core.Scalar,
    e_elec_dyn: core.Scalar,
    gauss_residuals: core.Scalar,
    continuity_residuals: core.Scalar,
) -> Figure:
    """A three-panel verification figure shows hydrogenic bound shells, monotonic finite-nuclear-size `E(2s) - E(2p)` shifts, and live dipole photon emission with Gauss's law and Noether current conservation."""
    fig, axes = charts.subplots(800, 310, nrows=1, ncols=3, layout="constrained")
    ax_spec, ax_fns, ax_em_panel = axes
    spec_grid = ax_em_panel.get_subplotspec().subgridspec(2, 1, height_ratios=[1.2, 1.0], hspace=0.14)
    ax_em_panel.remove()
    ax_em = fig.add_subplot(spec_grid[0])
    ax_cons = fig.add_subplot(spec_grid[1], sharex=ax_em)
    _draw_levels(ax_spec, ax_fns, mass, r_rms, e_1s, e_2p, e_2s)
    _draw_emission(ax_em, ax_cons, times, e_mag, e_elec_dyn, gauss_residuals, continuity_residuals)
    return fig
