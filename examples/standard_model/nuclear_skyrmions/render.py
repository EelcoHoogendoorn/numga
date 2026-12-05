"""Pictures of nuclear Skyrmions on the three-sphere, seen by an eye inside it, and the charts of their benchmarks.

Every picture is traced by `numga.render.volumes` along great circles through the sphere's tetrahedra. A nucleus is
glass wherever its baryon density or energy density lies above a level, tinted by the direction of the chiral field's
pion bivector `(de, ea, ad)` there, which the shader function `pion_glass` says in full. The coupled Maxwell field
appears as a volume beside it with electric energy density in gold and magnetic energy density in cyan. The eye stays
fixed in every animation, and the great circles of a 600-cell's edges mark the closed geometry.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache, partial

import jax
import numpy as np
from matplotlib.figure import Figure

from numga import Extensor, stack
from numga.render import volumes as tracing
from numga.topology import Simplicial
from examples.standard_model.nuclear_skyrmions import core
from examples.util import charts
from examples.util.panels import image_figure

Motor = core.ga.gatype.rotor().derive.within(core.space)             # Rotor+

shape = (280, 280)
gallery_panel_shape = (190, 190)
gallery_views = ((0.50, 0.36), (1.75, 0.56))
background = np.array([0.02, 0.026, 0.045], dtype=np.float32)
density_floor, density_scale, opacity = 0.042, 0.088, 4.6
skyrme_coupled_opacity, em_coupled_opacity = 5.0, 0.88
view_distance = 2.6
# The chiral field's three pion planes.
pion_planes = stack((core.mv.de, core.mv.ea, core.mv.ad))            # [3] Rate+
# The inks of the electric and the magnetic energy density, and the share of full strength below which neither shows.
em_inks = np.array([[1.00, 0.72, 0.16], [0.14, 0.90, 1.00]])         # [2, 3]
em_floor_share = 0.14

# What a stretch of a ray gathers from a nucleus. A reading holds the density and the chiral field's three pion
# components; the relief is the density, so the glass's surfaces are its level sets.
pion_glass = tracing.Gathering("""
var<uniform> level: f32;
var<uniform> depth_of_glass: f32;
var<uniform> opacity: f32;

// The direction of the pion bivector as a colour: around the `ad` axis a wheel of hues, towards it and away from it
// two colours of their own, so that opposite directions never share one.
fn pion_colour(pion: Turning) -> vec3<f32> {
    let unit = pion / max(pion.norm(), 1e-6);
    let on_de = unit & patch_de;
    let on_ea = unit & patch_ea;
    let on_ad = unit & patch_ad;
    let around = 1.0 / max(sqrt(max(1.0 - on_ad * on_ad, 0.0)), 0.14);
    let wheel = 0.5 + 0.5 * clamp(vec3<f32>(on_de, -0.5 * on_de + 0.8660254 * on_ea, -0.5 * on_de - 0.8660254 * on_ea) * around,
                                  vec3<f32>(-1.0), vec3<f32>(1.0));
    let pole = select(vec3<f32>(1.00, 0.34, 0.20), vec3<f32>(0.36, 0.94, 1.00), on_ad >= 0.0);
    return mix(pow(wheel, vec3<f32>(0.80)), pole, pow(abs(on_ad), 1.25) * 0.72);
}

fn gathered(light: Light, reading: vec4<f32>, height: f32, surface: vec3<f32>, stretch: f32, depth: f32) -> Light {
    // How far above the level the density stands, in the depths over which the glass thickens.
    let excess = max(height - level, 0.0) / depth_of_glass;
    if (excess <= 1e-4) { return light; }
    // The pion bivector again, from its three components.
    let tint = pion_colour((turning_planes * reading.yzw).sum());
    let rim = pow(1.0 - surface.y, 2.3);
    let lit = tint * (0.36 + 0.56 * surface.x + 0.44 * rim) + vec3<f32>(0.96, 0.98, 1.0) * (0.38 * pow(surface.z, 24.0));
    // A thin skin just above the level, and a glow of its own where the density stands high.
    let skin = 0.58 * exp(-20.0 * (excess - 0.42) * (excess - 0.42));
    let inner = tint * (0.56 * smoothstep(0.50, 1.55, excess)) + vec3<f32>(0.16) * smoothstep(1.15, 2.25, excess);
    let hidden = 1.0 - exp(-opacity * (pow(excess, 1.45) + skin) * stretch);
    return Light(light.colour + light.passing * hidden * (lit + inner) * exp(-0.14 * depth), light.passing * (1.0 - hidden));
}
""", dict(Turning=core.Rate), dict(turning_planes=pion_planes, patch_de=core.mv.de.dual(), patch_ea=core.mv.ea.dual(),
                                   patch_ad=core.mv.ad.dual()))


# --- plumbing -------------------------------------------------------------------------
def camera_frame(eye_distance: float, azimuth: float = 0.0, elevation: float = 0.0) -> Motor:
    """Static interior three-sphere observer frame looking toward `origin`."""
    placement = (core.mv.zw * (eye_distance / 2)).exp()              # [] Motor+
    look = placement * (core.mv.xz * (np.pi / 4)).exp()              # [] Motor+
    view_turn = (core.mv.zx * (azimuth / 2)).exp() * (core.mv.yz * (elevation / 2)).exp()   # [] Motor+
    return view_turn * look


def view_of(eye: Motor, field_of_view: float, panel_shape: tuple[int, int]) -> tracing.View:
    """The observer's place on the sphere and the three directions it faces along, across and up, its picture
    spanning `field_of_view` from left to right."""
    place, toward, across, up = eye >> stack((core.origin, core.mv.x.dual(), core.mv.y.dual(), core.mv.z.dual()))
    rows, columns = panel_shape
    # These views span more than a quarter turn, which only a fisheye shows without stretching its edges.
    return tracing.View(place, toward, across, up, field_of_view / 2 * rows / columns, view_distance, panel_shape, fisheye=True)


@cache
def reference_circles() -> core.Point:
    """The great circles of a 600-cell's edges (`[n_circles, 2] Point-`), tilted so that none lies along the eye's
    own directions."""
    tilt = ((core.mv.xw * 0.17 + core.mv.yz * 0.23).exp() * (core.mv.xy * 0.13).exp()).normalized()   # [] Motor+
    frame = tilt >> stack((core.mv.w, core.mv.x, core.mv.y, core.mv.z)).dual()   # [4] Point-
    return tracing.six_hundred_cell(frame)


@partial(jax.jit, static_argnames=("topology",))
def glass_readings(topology: Simplicial, volumes: core.Scalar, cells: core.Scalar, field: core.Chiral,
                   density: Extensor) -> tuple[core.Scalar, core.Scalar]:
    """Vertex magnitude (`[V] Scalar+`) of a tetrahedral `density` and the field's components on the three pion
    planes (`[V, 3] Scalar+`) for the pion-glass tracer."""
    incidence = topology.incidence[3, 0]                             # [4] Scalar+[T <- V]
    # Signed density is shared out to the vertices by volume before its size is taken, so opposite charges cancel.
    relief = ((incidence.adjugate() * (volumes * density / 4)).sum(axis=0) / cells).norm()   # Scalar+[V]
    # Nothing in the vacuum and at a Skyrmion's centre.
    pion = pion_planes.reverse().scalar_product(field.batch()[..., None])   # [V, 3] Scalar+
    return relief.batch(), pion


def trace_frame(
    crossed: tracing.Cells,
    relief: core.Scalar,
    pion: core.Scalar,
    view: tracing.View,
    floor: float,
    scale: float,
    alpha_scale: float,
) -> np.ndarray:
    """Traces one RGB frame of the pion glass from a locked interior observer, rendering glass wherever `relief`
    exceeds `floor`, thickening over `scale`, and tinted by the direction of `pion`."""
    height = np.asarray(relief.to_array())                           # [V]
    readings = np.concatenate((height[:, None], np.asarray(pion.to_array())), axis=-1)   # [V, 4]
    return tracing.trace_sphere(
        crossed, readings, height, view, tracing.Web(), reference_circles(), pion_glass,
        dict(level=np.float32(floor), depth_of_glass=np.float32(scale), opacity=np.float32(alpha_scale),
             background=background))


def animate(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye_distance: float,
    field_of_view: float,
    frames: Iterable[tuple[core.Chiral, Extensor]],
    floor: float = density_floor,
    scale: float = density_scale,
    alpha_scale: float = opacity,
    out_shape: tuple[int, int] = shape,
) -> Iterator[np.ndarray]:
    """Yields native-pixel RGB frames of a chiral field and its baryon density from one locked interior observer."""
    crossed = tracing.crossed(topology, coframe)
    view = view_of(camera_frame(eye_distance), field_of_view, out_shape)
    for field, density in frames:
        yield trace_frame(crossed, *glass_readings(topology, volumes, cells, field, density), view, floor, scale, alpha_scale)


def animate_pair(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye_distance: float,
    field_of_view: float,
    frames: Iterable[tuple[core.Chiral, core.SpatialVolume4, core.Chiral, core.SpatialVolume4]],
    floor: float = density_floor,
    scale: float = density_scale,
    alpha_scale: float = opacity,
    panel_shape: tuple[int, int] = shape,
) -> Iterator[np.ndarray]:
    """Yields side-by-side native-pixel RGB frames comparing two Skyrmion evolutions with a locked camera."""
    crossed = tracing.crossed(topology, coframe)
    view = view_of(camera_frame(eye_distance), field_of_view, panel_shape)
    panel_height, _ = panel_shape
    gap = np.full((panel_height, 4, 3), np.round(background * 255).astype(np.uint8), dtype=np.uint8)
    for left_field, left_density, right_field, right_density in frames:
        left = trace_frame(crossed, *glass_readings(topology, volumes, cells, left_field, left_density), view, floor, scale, alpha_scale)
        right = trace_frame(crossed, *glass_readings(topology, volumes, cells, right_field, right_density), view, floor, scale, alpha_scale)
        yield np.concatenate((left, gap, right), axis=1)


def draw_nuclei_gallery(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    baryon_numbers: np.ndarray,
    fields: list[core.Chiral],
    densities: list[core.SpatialVolume4],
    eye_distance: float,
    field_of_view: float,
    views: tuple[tuple[float, float], ...] = gallery_views,
    panel_shape: tuple[int, int] = gallery_panel_shape,
) -> Figure:
    """Renders a static multi-view gallery of relaxed light nuclei from locked viewpoints."""
    crossed = tracing.crossed(topology, coframe)
    prepared = []
    for baryon_number, field, density in zip(baryon_numbers, fields, densities):
        peak = float((density & core.mv.xyzw.dual()).abs().batch().max().to_array())
        floor_share = 0.22 if int(baryon_number) <= 2 else 0.32
        prepared.append((*glass_readings(topology, volumes, cells, field, density), floor_share * peak, 0.44 * peak))
    panel_height, _ = panel_shape
    background_u8 = np.round(background * 255).astype(np.uint8)
    column_gap = np.full((panel_height, 4, 3), background_u8, dtype=np.uint8)
    rows = []
    for azimuth, elevation in views:
        view = view_of(camera_frame(eye_distance, azimuth=azimuth, elevation=elevation), field_of_view, panel_shape)
        row_panels = []
        for index, (relief, pion, floor, scale) in enumerate(prepared):
            if index > 0:
                row_panels.append(column_gap)
            row_panels.append(trace_frame(crossed, relief, pion, view, floor, scale, 5.2))
        rows.append(np.concatenate(row_panels, axis=1))
    row_gap = np.full((4, rows[0].shape[1], 3), background_u8, dtype=np.uint8)
    stitched = rows[0]
    for row in rows[1:]:
        stitched = np.concatenate((stitched, row_gap, row), axis=0)
    return image_figure(stitched)


def animate_skyrme_maxwell(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    eye_distance: float,
    field_of_view: float,
    frames: Iterable[tuple[core.Chiral, core.Scalar, core.Scalar, core.Scalar]],
    panel_shape: tuple[int, int] = shape,
    skyrme_opacity: float = skyrme_coupled_opacity,
    em_opacity: float = em_coupled_opacity,
) -> Iterator[np.ndarray]:
    """Yields side-by-side 3D views of Skyrmion energy density (left) and spacetime electromagnetic density (right) with a locked camera."""
    frame_list = list(frames)
    energy_ref = float(np.percentile(frame_list[0][1].to_array(), 98.0))
    electric_ref = float(np.percentile(np.concatenate([electric.to_array() for _, _, electric, _ in frame_list]), 98.0))
    magnetic_ref = float(np.percentile(np.concatenate([magnetic.to_array() for _, _, _, magnetic in frame_list]), 98.0))
    skyrme_floor, skyrme_scale = 0.44 * energy_ref, 0.54 * energy_ref
    em_scales = np.array([1.15 * max(electric_ref, 1e-6), 1.10 * max(magnetic_ref, 1e-6)])   # [2]

    crossed = tracing.crossed(topology, coframe)
    view = view_of(camera_frame(eye_distance), field_of_view, panel_shape)
    em_look = tracing.Look(em_inks, exposure=1.0, floor=em_floor_share, opacity=em_opacity, background=background)
    panel_height, _ = panel_shape
    gap = np.full((panel_height, 4, 3), np.round(background * 255).astype(np.uint8), dtype=np.uint8)

    for field, skyrme_density, electric_vertex, magnetic_vertex in frame_list:
        left = trace_frame(
            crossed, *glass_readings(topology, volumes, cells, field, skyrme_density), view,
            skyrme_floor, skyrme_scale, skyrme_opacity,
        )
        # Each energy density as a share of its own full strength over the whole recording.
        energies = np.stack((electric_vertex.to_array(), magnetic_vertex.to_array()), axis=-1) / em_scales   # [V, 2]
        right = tracing.sphere(crossed, energies, em_look, view, tracing.Web(), reference_circles())
        yield np.concatenate((left, gap, right), axis=1)


# --- shared-style charts --------------------------------------------------------------
@charts.style()
def draw_binding_curve(
    baryon_numbers: np.ndarray,
    energy_per_baryon: core.Scalar,
    names: tuple[str, ...],
) -> Figure:
    """Plots relaxed Skyrme energy per nucleon `E / (12 π² B)` above the Faddeev-Bogomolny bound."""
    values = energy_per_baryon.to_array()
    fig, ax = charts.subplots(380, 210, layout="constrained")
    ax.plot(baryon_numbers, values, "o-", color="#1d3557")
    ax.axhline(1.0, color="#2a9d8f", linestyle="--", linewidth=charts.FRAME_WIDTH)
    ax.text(4.35, 1.015, "Faddeev bound", ha="right", va="bottom", color="#2a9d8f")
    for baryon_number, energy_value, label in zip(baryon_numbers, values, names):
        offset_y = 8 if int(baryon_number) < 4 else -14
        ax.annotate(label, (baryon_number, energy_value), textcoords="offset points", xytext=(0, offset_y), ha="center", color="#1d3557")
    ymin = 0.96
    ymax = max(float(np.max(values)) * 1.07, 1.42)
    ax.set(xlim=(0.6, 4.4), ylim=(ymin, ymax), xticks=baryon_numbers, xlabel="baryon number B", ylabel="E / (12π²B)")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_channel_separation(
    times: np.ndarray,
    separation_repulsive: core.Scalar,
    separation_attractive: core.Scalar,
    potential_repulsive: core.Scalar,
    potential_attractive: core.Scalar,
) -> Figure:
    """Compares separation and static potential energy across the repulsive and attractive two-nucleon channels."""
    sep_rep, sep_att = separation_repulsive.to_array(), separation_attractive.to_array()
    pot_rep, pot_att = potential_repulsive.to_array(), potential_attractive.to_array()
    fig, axes = charts.subplots(540, 200, ncols=2, layout="constrained")

    ax = axes[0]
    ax.plot(times, sep_rep, color="#c85a32", label="0 twist (repulsive)")
    ax.plot(times, sep_att, color="#1d5f8a", label="π twist (attractive)")
    ymin = min(float(np.min(sep_att)), float(np.min(sep_rep))) * 0.94
    ymax = max(float(np.max(sep_att)), float(np.max(sep_rep))) * 1.12
    ax.set(xlabel="time", ylabel="separation", ylim=(ymin, ymax))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    ax.plot(times, pot_rep, color="#c85a32")
    ax.plot(times, pot_att, color="#1d5f8a")
    ax.set(xlabel="time", ylabel="V / (24π²)")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_field_energies(times: np.ndarray, electric_energy: core.Scalar, magnetic_energy: core.Scalar) -> Figure:
    """The energy of the electric and of the magnetic part of the field against time."""
    fig, ax = charts.subplots(360, 230)
    ax.plot(times, electric_energy.to_array(), color="#d98218", label="electric")
    ax.plot(times, magnetic_energy.to_array(), color="#1591a8", label="magnetic")
    ax.set_ylim(0, None)
    ax.set(xlabel="time", ylabel="energy of the field")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


@charts.style()
def draw_charged_diagnostics(
    times: np.ndarray,
    electric_energy: core.Scalar,
    magnetic_energy: core.Scalar,
    relative_drift: core.Scalar,
    alpha_values: np.ndarray,
    coulomb_proton: core.Scalar,
    coulomb_neutron: core.Scalar,
    coulomb_alpha: core.Scalar,
) -> Figure:
    """Plots live electromagnetic energy exchange alongside Coulomb energy scaling with `alpha_em`."""
    e_elec, e_mag = electric_energy.to_array(), magnetic_energy.to_array()
    drift = relative_drift.to_array()
    c_proton, c_neutron, c_alpha = coulomb_proton.to_array(), coulomb_neutron.to_array(), coulomb_alpha.to_array()
    fig, axes = charts.subplots(620, 210, ncols=2, layout="constrained")

    ax = axes[0]
    line_e, = ax.plot(times, e_elec, color="#d98218", label="electric")
    line_b, = ax.plot(times, e_mag, color="#1591a8", label="magnetic")
    ax.axhline(0, color="0.6", linewidth=charts.FRAME_WIDTH)
    ymax = max(float(np.max(e_elec)), float(np.max(e_mag)), 1e-6)
    ax.set(xlabel="time", ylabel="EM energy", ylim=(-0.05 * ymax, 1.58 * ymax))
    ax.spines[["top", "right"]].set_visible(False)
    ax_right = ax.twinx()
    line_h, = ax_right.plot(times, drift * 1e6, color="#263850", linestyle="--", label="ΔH/H₀")
    max_drift = max(1.0, 1.8 * float(np.max(np.abs(drift * 1e6))))
    ax_right.set(ylim=(-max_drift, max_drift), ylabel="ΔH / H₀ (×10⁻⁶)")
    ax_right.spines["top"].set_visible(False)
    ax.legend(handles=[line_e, line_b, line_h], frameon=False, loc="upper left", ncol=2, columnspacing=0.9)

    ax = axes[1]
    ax.plot(alpha_values, c_proton, "o-", color="#c85a32", label="p (Q = +1)")
    ax.plot(alpha_values, c_alpha, "s--", color="#1d5f8a", label="⁴He (Q = +2)")
    ax.plot(alpha_values, c_neutron, "^:", color="#5a6b7c", label="n (Q = 0)")
    ax.axhline(0, color="0.6", linewidth=charts.FRAME_WIDTH)
    ax.set(xlabel=r"$\alpha_{\mathrm{em}}$", ylabel="Coulomb energy")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    return fig


@charts.style()
def draw_physics_tests(
    baryon_numbers: np.ndarray,
    energy_per_baryon: core.Scalar,
    nuclei_names: tuple[str, ...],
    times: np.ndarray,
    separation_repulsive: core.Scalar,
    separation_attractive: core.Scalar,
    alpha_values: np.ndarray,
    coulomb_proton: core.Scalar,
    coulomb_neutron: core.Scalar,
    coulomb_alpha: core.Scalar,
    charges_summary: tuple[core.Scalar, core.Scalar, core.Scalar],
    gauss_residual_max: core.Scalar,
) -> Figure:
    """Plots nuclear binding above the Faddeev bound, two-nucleon channel separation, and Coulomb scaling."""
    epb_vals = energy_per_baryon.to_array()
    sep_rep, sep_att = separation_repulsive.to_array(), separation_attractive.to_array()
    c_proton, c_neutron, c_alpha = coulomb_proton.to_array(), coulomb_neutron.to_array(), coulomb_alpha.to_array()
    proton_charge, neutron_charge, alpha_charge = (float(value.to_array()) for value in charges_summary)
    residual_val = float(gauss_residual_max.to_array())
    fig, axes = charts.subplots(780, 240, ncols=3, layout="constrained")

    ax = axes[0]
    ax.plot(baryon_numbers, epb_vals, "o-", color="#1d3557")
    ax.axhline(1.0, color="#2a9d8f", linestyle="--", linewidth=charts.FRAME_WIDTH)
    ax.text(4.35, 1.018, "Faddeev bound", ha="right", va="bottom", color="#2a9d8f")
    for baryon_number, energy_value, label in zip(baryon_numbers, epb_vals, nuclei_names):
        offset_y = 8 if int(baryon_number) != 4 else -14
        ax.annotate(label, (baryon_number, energy_value), textcoords="offset points", xytext=(0, offset_y), ha="center", color="#1d3557")
    ax.set(
        xlim=(0.55, 4.45),
        ylim=(0.95, float(np.max(epb_vals)) * 1.09),
        xticks=baryon_numbers,
        xlabel="baryon number B",
        ylabel="E / (12π²B)",
    )
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.plot(times, sep_rep, color="#c85a32", label="0 twist (repel)")
    ax.plot(times, sep_att, color="#1d5f8a", label="π twist (fuse)")
    ymin = min(float(np.min(sep_att)), float(np.min(sep_rep))) * 0.92
    ymax = max(float(np.max(sep_att)), float(np.max(sep_rep))) * 1.08
    ax.set(xlabel="time", ylabel="separation", ylim=(ymin, ymax))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[2]
    ax.plot(alpha_values, c_proton, "o-", color="#c85a32", label=f"p (Q={proton_charge:+.2f})")
    ax.plot(alpha_values, c_alpha, "s--", color="#1d5f8a", label=f"⁴He (Q={alpha_charge:+.2f})")
    ax.plot(alpha_values, c_neutron, "^:", color="#5a6b7c", label=f"n (Q={neutron_charge:+.2f})")
    ax.axhline(0, color="0.6", linewidth=charts.FRAME_WIDTH)
    ymax_coulomb = max(float(np.max(c_proton)), float(np.max(c_alpha)), 1e-6)
    ax.set(xlabel=r"$\alpha_{\mathrm{em}}$", ylabel="Coulomb energy", ylim=(-0.06 * ymax_coulomb, 1.38 * ymax_coulomb))
    ax.text(
        0.04, 0.56,
        f"Gauss {residual_val:.0e}",
        transform=ax.transAxes, ha="left", va="center", color="#263850",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    return fig
