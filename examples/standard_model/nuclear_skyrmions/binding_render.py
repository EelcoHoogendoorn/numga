"""Pictures of Skyrmion nuclei on the three-sphere, seen by an eye inside it, and the charts of their binding curves.

Every picture is traced by `numga.render.volumes` along great circles through the sphere's tetrahedra. A nucleus is
glass wherever its baryon density lies above a level, tinted by the direction of the chiral field's pion bivector
`(de, ea, ad)` there, which the shader function `pion_glass` says in full. The electrostatic field of a nucleus
breaking up is drawn beside it as an amber volume showing the energy density `-(electric & electric.dual()) / 2` of
the temporal electric bivector. The eye stays fixed in every animation, and the great circles of a 600-cell's edges
mark the closed geometry.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache, partial

import jax
import numpy as np
from matplotlib.figure import Figure

from numga import stack
from numga.render import volumes as tracing
from numga.sparse import SparseExtensor
from numga.topology import Simplicial
from examples.standard_model.nuclear_skyrmions import binding as core
from examples.util import charts
from examples.util.panels import image_figure

background = np.array([0.02, 0.026, 0.045], dtype=np.float32)        # [3]
view_distance = 2.8
# The chiral field's three pion planes.
pion_planes = stack((core.mv.de, core.mv.ea, core.mv.ad))            # [3] Rate+
# The ink of the electric energy density, and the share of full strength below which it does not show.
electric_ink = np.array([[1.00, 0.66, 0.16]])                        # [1, 3]
electric_floor_share = 0.10

# Notebook seed-gallery and diproton-breakup locked-camera framing.
seed_panel_shape = (152, 152)
seed_fov = np.radians(114)
seed_azimuth, seed_elevation, seed_alpha = 0.56, 0.56, 6.2
seed_eye_distances = {1: 0.76, 2: 0.90, 3: 1.02, 4: 1.08, 7: 1.14, 8: 1.22, 12: 1.38, 16: 1.54}
breakup_panel_shape = (220, 220)
breakup_eye_distance, breakup_fov = 1.86, np.radians(122)
breakup_alpha, breakup_electric_opacity = 5.6, 1.15

# What a stretch of a ray gathers from a nucleus. A reading holds the baryon density and the chiral field's three
# pion components; the relief is the baryon density, so the glass's surfaces are its level sets.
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
    // How far above the level the baryon density stands, in the depths over which the glass thickens.
    let excess = max(height - level, 0.0) / depth_of_glass;
    if (excess <= 1e-4) { return light; }
    // The pion bivector again, from its three components.
    let tint = pion_colour((turning_planes * reading.yzw).sum());
    let rim = pow(max(1.0 - surface.y, 0.0), 2.3);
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
def pack_chiral(field: core.Chiral) -> np.ndarray:
    """Scalar projection against `rotor_axes` packs four chiral rotor components at the serialization boundary."""
    return core.rotor_axes.reverse().scalar_product(field.batch()[..., None]).to_array().astype(np.float32)


def unpack_chiral(components: np.ndarray) -> core.Chiral:
    """Summing `rotor_axes` weighted by serialized components rebuilds a unit chiral rotor field."""
    unnormalized = (core.rotor_axes * np.asarray(components, dtype=np.float64)).sum(axis=-1)   # [V] Chiral+
    return unnormalized.normalized().field()


def locked_camera(eye_distance: float, azimuth: float = 0.52, elevation: float = 0.40) -> core.Motor:
    """Fixed interior three-sphere observer holds constant distance, azimuth, and elevation across every frame."""
    look = (core.mv.zw * (eye_distance / 2)).exp() * (core.mv.xz * (np.pi / 4)).exp()   # [] Motor+
    view = (core.mv.zx * (azimuth / 2)).exp() * (core.mv.yz * (elevation / 2)).exp()    # [] Motor+
    return view * look


def view_of(eye: core.Motor, field_of_view: float, panel_shape: tuple[int, int]) -> tracing.View:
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
                   density: core.FourVolume) -> tuple[core.Scalar, core.Scalar]:
    """Vertex magnitude (`[V] Scalar+`) of the corner baryon `density` and the field's components on the three
    pion planes (`[V, 3] Scalar+`) for the pion-glass tracer."""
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
    """Traces one native-pixel RGB frame of the pion glass from an interior observer, rendering glass wherever
    `relief` exceeds `floor`, thickening over `scale`, and tinted by the direction of `pion`."""
    height = np.asarray(relief.to_array())                           # [V]
    readings = np.concatenate((height[:, None], np.asarray(pion.to_array())), axis=-1)   # [V, 4]
    return tracing.trace_sphere(
        crossed, readings, height, view, tracing.Web(), reference_circles(), pion_glass,
        dict(level=np.float32(floor), depth_of_glass=np.float32(scale), opacity=np.float32(alpha_scale),
             background=background))


def stitch_panels(panels: list[np.ndarray], panel_shape: tuple[int, int], n_cols: int) -> np.ndarray:
    """Packs equal-sized RGB panels into an `n_cols`-column grid separated by 4-pixel background gaps."""
    panel_height, panel_width = panel_shape
    n_rows = (len(panels) + n_cols - 1) // n_cols
    background_u8 = np.round(background * 255).astype(np.uint8)      # [3]
    column_gap = np.full((panel_height, 4, 3), background_u8, dtype=np.uint8)   # [panel_height, 4, 3]
    row_width = n_cols * panel_width + (n_cols - 1) * 4
    row_gap = np.full((4, row_width, 3), background_u8, dtype=np.uint8)         # [4, row_width, 3]
    blank = np.full((panel_height, panel_width, 3), background_u8, dtype=np.uint8)   # [panel_height, panel_width, 3]
    padded = list(panels) + [blank] * (n_rows * n_cols - len(panels))
    rows = []
    for row_index in range(n_rows):
        row_items = padded[row_index * n_cols:(row_index + 1) * n_cols]
        stitched = row_items[0]
        for panel in row_items[1:]:
            stitched = np.concatenate((stitched, column_gap, panel), axis=1)
        rows.append(stitched)
    grid = rows[0]
    for row in rows[1:]:
        grid = np.concatenate((grid, row_gap, row), axis=0)
    return grid


def animate_binding_gallery(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    items: list[tuple[list[tuple[core.Chiral, core.FourVolume]], float, float, float]],
    field_of_view: float,
    panel_shape: tuple[int, int] = (190, 190),
    n_cols: int = 4,
    azimuth: float = 0.52,
    elevation: float = 0.40,
) -> Iterator[np.ndarray]:
    """Yields a text-free locked-camera gallery grid of live evolving Skyrmion nuclei."""
    crossed = tracing.crossed(topology, coframe)
    # Lock one dead-still view per panel outside the frame loop so zero camera motion ever occurs.
    views = [view_of(locked_camera(distance, azimuth, elevation), field_of_view, panel_shape) for _, _, _, distance in items]
    n_frames = min(len(trajectory) for trajectory, _, _, _ in items)

    for frame_index in range(n_frames):
        panels = []
        for (trajectory, floor, scale, _), view in zip(items, views):
            field, density = trajectory[frame_index]
            panels.append(trace_frame(crossed, *glass_readings(topology, volumes, cells, field, density), view, floor, scale, 5.4))
        yield stitch_panels(panels, panel_shape, n_cols)


def render_polyhedral_gallery(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    items: list[tuple[core.Chiral, core.FourVolume, float, float, float]],
    field_of_view: float,
    panel_shape: tuple[int, int] = (256, 256),
    n_cols: int = 3,
    azimuth: float = 0.56,
    elevation: float = 0.56,
    alpha_scale: float = 5.6,
) -> np.ndarray:
    """Single locked-camera native-pixel grid displays polyhedral Skyrmions."""
    crossed = tracing.crossed(topology, coframe)
    panels = []
    for field, density, floor, scale, distance in items:
        view = view_of(locked_camera(distance, azimuth, elevation), field_of_view, panel_shape)
        panels.append(trace_frame(crossed, *glass_readings(topology, volumes, cells, field, density), view, floor, scale, alpha_scale))
    return stitch_panels(panels, panel_shape, n_cols)


def draw_polyhedra(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    baryons: np.ndarray,
    fields: list[core.Chiral],
    densities: list[core.FourVolume],
) -> Figure:
    """Single-row locked-camera figure displays polyhedral nuclei across `baryons` at native pixels."""
    items = []
    for baryon, field, density in zip(baryons, fields, densities):
        baryon_int = int(baryon)
        peak = float((density & core.mv.xyzw.dual()).abs().batch().max().to_array())
        floor_share = 0.20 if baryon_int <= 2 else 0.26
        eye_distance = seed_eye_distances.get(baryon_int, 0.96)
        items.append((field, density, floor_share * peak, 0.34 * peak, eye_distance))
    grid = render_polyhedral_gallery(
        topology, coframe, volumes, cells, items,
        field_of_view=seed_fov, panel_shape=seed_panel_shape, n_cols=len(items),
        azimuth=seed_azimuth, elevation=seed_elevation, alpha_scale=seed_alpha,
    )
    return image_figure(grid)


def animate_fission(
    topology: Simplicial,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    frames: Iterator[tuple[core.Chiral, core.FourVolume, core.Scalar]],
    eye_distance: float,
    field_of_view: float,
    baryon_range: tuple[float, float],
    electric_scale: float,
    panel_shape: tuple[int, int] = (280, 280),
    alpha_scale: float = 5.2,
    electric_opacity: float = 1.1,
    elevation: float = 0.34,
    azimuth: float = 0.42,
) -> Iterator[np.ndarray]:
    """Yields side-by-side locked-camera views of Coulomb-driven nuclear breakup on the left and electric density on the right."""
    crossed = tracing.crossed(topology, coframe)
    view = view_of(locked_camera(eye_distance, azimuth, elevation=elevation), field_of_view, panel_shape)
    electric_look = tracing.Look(electric_ink, exposure=electric_scale, floor=electric_floor_share, opacity=electric_opacity, background=background)
    panel_height, _ = panel_shape
    gap = np.full((panel_height, 4, 3), np.round(background * 255).astype(np.uint8), dtype=np.uint8)   # [panel_height, 4, 3]

    for field, baryon_density, electric_density in frames:
        left = trace_frame(
            crossed, *glass_readings(topology, volumes, cells, field, baryon_density), view,
            baryon_range[0], baryon_range[1], alpha_scale,
        )                                                            # [..., ..., 3]
        energy = np.asarray(electric_density.to_array())[:, None]    # [V, 1]
        right = tracing.sphere(crossed, energy, electric_look, view, tracing.Web(), reference_circles())   # [..., ..., 3]
        yield np.concatenate((left, gap, right), axis=1)


def animate_breakup(
    topology: Simplicial,
    coframe: core.Plane,
    vertices: core.Point,
    volumes: core.Scalar,
    cells: core.Scalar,
    radius: float,
    electric_operator: SparseExtensor,
    states: Iterable[tuple[core.Chiral, core.Momentum, core.Scalar]],
) -> Iterator[np.ndarray]:
    """Yields side-by-side locked-camera breakup frames directly from a `(field, momentum, potential)` state stream."""
    incidence = topology.incidence[3, 0]

    def visual_frames(stream: Iterable[tuple[core.Chiral, core.Momentum, core.Scalar]]):
        for field, _, potential in stream:
            baryon_field = core.baryon_density(topology, coframe, vertices, radius, field)   # [4] FourVolume+[T]
            electric_field = electric_operator(-(topology.d[0] * potential))                 # Field+[T]
            cell_energy = -(electric_field & electric_field.dual()) / 2                      # Scalar+[T]
            electric_density = (incidence.adjugate() * (volumes * cell_energy / 4)).sum(axis=0) / cells   # Scalar+[V]
            yield field, baryon_field, electric_density

    iterator = visual_frames(states)
    first_field, first_baryon, first_electric = next(iterator)
    baryon_peak = float((first_baryon & core.mv.xyzw.dual()).abs().batch().max().to_array())
    electric_reference = float(np.percentile(first_electric.to_array(), 98.0))

    def all_frames():
        yield first_field, first_baryon, first_electric
        yield from iterator

    yield from animate_fission(
        topology, coframe, volumes, cells, all_frames(),
        eye_distance=breakup_eye_distance,
        field_of_view=breakup_fov,
        baryon_range=(0.15 * baryon_peak, 0.28 * baryon_peak),
        electric_scale=0.58 * max(electric_reference, 1e-6),
        panel_shape=breakup_panel_shape,
        alpha_scale=breakup_alpha,
        electric_opacity=breakup_electric_opacity,
    )


# --- shared-style publication charts --------------------------------------------------
@charts.style()
def binding_figure(baryons: np.ndarray, alphas: np.ndarray, binding: core.Scalar) -> Figure:
    """The binding for each nucleon against the number of nucleons, one curve for each coupling of charge to
    field (`[n_alphas, n_nuclei] Scalar+`), as a share of one nucleon's energy."""
    figure, axis = charts.subplots(360, 250)
    for share, alpha in zip(np.asarray(binding.to_array()), alphas):
        axis.plot(baryons, 100 * share, marker="o", markersize=charts.MARKER_SIZE, label="no charge" if alpha == 0 else f"coupling {alpha:.0f}")
    axis.axhline(0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    axis.set_xticks(baryons)
    axis.set_xlabel("nucleons")
    axis.set_ylabel("binding for each nucleon (%)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    return figure


@charts.style()
def draw_iron_peak_summary(
    baryons_main: np.ndarray,
    alpha_sweep: np.ndarray,
    binding_pct_curves: np.ndarray,
    bw_fit_pct_curves: np.ndarray,
    baryons_grid: np.ndarray,
    baryons_l6: np.ndarray,
    sextic_values: np.ndarray,
    l6_binding_pct: np.ndarray,
    l6_charged_pct: np.ndarray,
    l6_charged_label: str,
    mirror_alphas: np.ndarray,
    mirror_e_h3: np.ndarray,
    mirror_e_he3: np.ndarray,
    bw_residuals_pct: np.ndarray,
) -> Figure:
    """Three-column figure displays the Iron-peak Coulomb turnover, sextic overbinding cure, and mirror splitting."""
    fig = charts.subplots(800, 300, layout="constrained")[0]
    fig.clear()
    outer = fig.add_gridspec(1, 3, width_ratios=(1.12, 1.0, 1.0))
    ax_a = fig.add_subplot(outer[0])
    ax_b = fig.add_subplot(outer[1])
    right = outer[2].subgridspec(2, 1, height_ratios=(1.35, 1.0))
    ax_c_top = fig.add_subplot(right[0])
    ax_c_bot = fig.add_subplot(right[1])

    # Binding energy per nucleon across the baryon sequence compares the neutral climb against three Coulomb turnovers.
    palette = ("#1d3557", "#2a9d8f", "#d98218", "#c84b31")
    markers = ("o", "s", "^", "D")
    for idx, (alpha_val, y_data, y_fit) in enumerate(zip(alpha_sweep, binding_pct_curves, bw_fit_pct_curves)):
        col = palette[idx % len(palette)]
        mk = markers[idx % len(markers)]
        lbl = "neutral" if alpha_val == 0 else rf"$\alpha={alpha_val:.3g}$"
        ax_a.plot(baryons_grid, y_fit, color=col, alpha=0.50, linestyle="--")
        ax_a.plot(baryons_main, y_data, mk, color=col, label=lbl, zorder=4)
        if alpha_val > 0:
            peak_i = int(np.argmax(y_data))
            ax_a.plot(
                baryons_main[peak_i], y_data[peak_i], "o",
                markerfacecolor="none", markeredgecolor=col, markersize=9.5, markeredgewidth=1.4, zorder=5,
            )
    ax_a.axhline(0, color="0.6", linewidth=charts.FRAME_WIDTH)
    ymin_a = min(-1.5, float(np.min(binding_pct_curves)) - 1.2)
    leg_loc_a = "lower left" if ymin_a < -4.0 else "upper left"
    ymax_a = float(np.max(binding_pct_curves)) * (1.22 if leg_loc_a == "lower left" else 1.48)
    ticks_a = [int(b) for b in (1, 4, 8, 12, 16) if b <= float(np.max(baryons_main))]
    if len(ticks_a) < 3:
        ticks_a = [int(b) for b in baryons_main]
    ax_a.set(
        xlim=(0.4, float(np.max(baryons_main)) + 0.8),
        ylim=(ymin_a, ymax_a),
        xticks=ticks_a,
        xlabel="baryon number B",
        ylabel=r"$B_E / (B \, M_1)$ (%)",
    )
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.legend(frameon=False, loc=leg_loc_a, ncol=2 if leg_loc_a == "upper left" else 1, handlelength=1.2, labelspacing=0.2)

    # Sextic stabilization lowers classic overbinding toward realistic levels while keeping the alpha jump and turnover.
    l6_colors = ("#1d3557", "#2a9d8f", "#d98218", "#7b2cbf")
    for idx, (c6_val, y_l6) in enumerate(zip(sextic_values, l6_binding_pct)):
        col = l6_colors[idx % len(l6_colors)]
        lbl = r"$c_6=0$" if c6_val == 0 else rf"$c_6={c6_val:.0f}$"
        ax_b.plot(baryons_l6, y_l6, "o-", color=col, label=lbl)
    ax_b.plot(baryons_l6, l6_charged_pct, "s--", color="#c84b31", label=l6_charged_label)
    ax_b.axhspan(0.7, 1.8, color="#2a9d8f", alpha=0.14)
    ax_b.axhline(0, color="0.6", linewidth=charts.FRAME_WIDTH)
    ymax_b = max(max(float(np.max(l6_binding_pct)), float(np.max(l6_charged_pct))) * 1.52, 2.8)
    ymin_b = min(-0.6, float(np.min(l6_charged_pct)) - 0.6)
    ax_b.set(
        xlim=(0.6, float(np.max(baryons_l6)) + 0.5),
        ylim=(ymin_b, ymax_b),
        xticks=baryons_l6,
        xlabel="baryon number B",
        ylabel=r"$B_E / (B \, M_1)$ (%)",
    )
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.legend(frameon=False, loc="upper left", handlelength=1.1, labelspacing=0.14)

    # Mirror-nucleus Coulomb mass splitting lifts helium-3 above tritium linearly in electromagnetic coupling.
    delta_mirror = mirror_e_he3 - mirror_e_h3                        # [...]
    ax_c_top.plot(mirror_alphas, mirror_e_he3, "o-", color="#c84b31", label=r"$^3\mathrm{He}$")
    ax_c_top.plot(mirror_alphas, mirror_e_h3, "s--", color="#1d5f8a", label=r"$^3\mathrm{H}$")
    ax_c_top.plot(mirror_alphas, delta_mirror, "^:", color="#2a9d8f", label=r"$\Delta M$")
    ax_c_top.axhline(0, color="0.6", linewidth=charts.FRAME_WIDTH)
    ymax_c = max(float(np.max(mirror_e_he3)) * 1.24, 1e-4)
    ax_c_top.set(
        xlabel=r"$\alpha_{\mathrm{em}}$",
        ylabel=r"$E_C$",
        ylim=(-0.06 * ymax_c, ymax_c),
    )
    ax_c_top.spines[["top", "right"]].set_visible(False)
    ax_c_top.legend(frameon=False, loc="upper left", handlelength=1.2, labelspacing=0.16)

    # Bethe-Weizsacker fit residuals highlight magic shell excess across the multi-baryon sequence.
    b_res = baryons_main[baryons_main >= 2] if len(bw_residuals_pct) == int(np.sum(baryons_main >= 2)) else baryons_main
    ax_c_bot.axhline(0, color="0.6", linewidth=charts.FRAME_WIDTH)
    ax_c_bot.vlines(b_res, 0, bw_residuals_pct, color="#1d3557", alpha=0.65)
    ax_c_bot.plot(b_res, bw_residuals_pct, "o", color="#1d3557")
    res_lim = max(0.35, float(np.max(np.abs(bw_residuals_pct))) * 1.38)
    ticks_res = [int(b) for b in (2, 4, 8, 12, 16) if b <= float(np.max(baryons_main))]
    if len(ticks_res) < 3:
        ticks_res = [int(b) for b in b_res]
    ax_c_bot.set(
        xlim=(1.2, float(np.max(baryons_main)) + 0.8),
        ylim=(-res_lim, res_lim),
        xticks=ticks_res,
        xlabel="baryon number B",
        ylabel="BW res. (%)",
    )
    ax_c_bot.spines[["top", "right"]].set_visible(False)
    return fig


@charts.style()
def draw_iron56_bracket(
    baryons: np.ndarray,
    alphas: np.ndarray,
    be_pct_curves: np.ndarray,
    alpha_phys: float,
    sat_baryons: np.ndarray,
    sat_r_over_b13: np.ndarray,
    ec_phys_real_pct: np.ndarray,
    ec_phys_sym_pct: np.ndarray,
) -> Figure:
    """Two-column figure displays the Iron-56 binding bracket, cube-root nuclear saturation, and calibrated Coulomb energy."""
    fig = charts.subplots(800, 320, layout="constrained")[0]
    fig.clear()
    outer = fig.add_gridspec(1, 2, width_ratios=(1.18, 1.0))
    ax_a = fig.add_subplot(outer[0])
    right = outer[1].subgridspec(2, 1, height_ratios=(1.0, 1.05))
    ax_b_top = fig.add_subplot(right[0])
    ax_b_bot = fig.add_subplot(right[1])

    # Binding energy per nucleon across titanium-48, iron-56, and zinc-64 across four electromagnetic couplings.
    palette = ("#1d3557", "#2a9d8f", "#d98218", "#c84b31")
    markers = ("o", "s", "^", "D")
    for idx, (alpha_val, y_data) in enumerate(zip(alphas, be_pct_curves)):
        col = palette[idx % len(palette)]
        mk = markers[idx % len(markers)]
        if alpha_val == 0.0:
            lbl = "neutral"
        elif np.isclose(alpha_val, alpha_phys, rtol=1e-2):
            lbl = rf"$\alpha_{{\mathrm{{phys}}}}={alpha_val:.2f}$"
        else:
            lbl = rf"$\alpha={alpha_val:.2f}$"
        ax_a.plot(baryons, y_data, f"{mk}-", color=col, label=lbl, zorder=4)
    ax_a.axhline(0.0, color="0.6", linewidth=charts.FRAME_WIDTH)
    y_min_a = min(-0.25, float(np.min(be_pct_curves)))
    y_max_a = float(np.max(be_pct_curves))
    span_a = max(y_max_a - y_min_a, 0.5)
    ax_a.set(
        xlim=(float(baryons[0]) - 3.0, float(baryons[-1]) + 3.0),
        ylim=(y_min_a - 0.14 * span_a, y_max_a + 0.50 * span_a),
        xticks=baryons,
        xlabel="baryon number B",
        ylabel=r"$B_E / (B \, M_1)$ (%)",
    )
    ax_a.set_xticklabels([r"$^{48}\mathrm{Ti}$" + "\n(48)", r"$^{56}\mathrm{Fe}$" + "\n(56)", r"$^{64}\mathrm{Zn}$" + "\n(64)"])
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.legend(frameon=False, loc="upper right", ncol=2, handlelength=1.2, columnspacing=0.9, labelspacing=0.2)

    # Incompressible nuclear-matter saturation holds `R_rms / B^(1/3)` flat from `B = 1` through `B = 64`.
    mean_radius = float(np.mean(sat_r_over_b13))
    ax_b_top.axhline(mean_radius, color="#2a9d8f", linestyle="--", alpha=0.75, label=rf"mean {mean_radius:.3f}")
    ax_b_top.plot(sat_baryons, sat_r_over_b13, "o-", color="#1d3557", zorder=4)
    ax_b_top.set(
        xscale="log",
        xlim=(0.8, 85.0),
        ylim=(mean_radius * 0.90, mean_radius * 1.12),
        xticks=[1, 4, 48, 56, 64],
        xlabel="baryon number B",
        ylabel=r"$R_{\mathrm{rms}} / B^{1/3}$",
    )
    ax_b_top.set_xticklabels(["1", "4", "48", "", "64"])
    ax_b_top.spines[["top", "right"]].set_visible(False)
    ax_b_top.legend(frameon=False, loc="upper right", handlelength=1.2)

    # Calibrated DDGA Coulomb energy per nucleon compares beta-stability valley charges against symmetric charges.
    ax_b_bot.plot(baryons, ec_phys_real_pct, "s-", color="#c84b31", label=r"valley $Z=22,26,30$")
    ax_b_bot.plot(baryons, ec_phys_sym_pct, "^--", color="#1d5f8a", label=r"symmetric $Z=B/2$")
    y_min_c = float(np.min(ec_phys_real_pct))
    y_max_c = float(np.max(ec_phys_sym_pct))
    span_c = max(y_max_c - y_min_c, 0.04)
    ax_b_bot.set(
        xlim=(float(baryons[0]) - 3.0, float(baryons[-1]) + 3.0),
        ylim=(y_min_c - 0.25 * span_c, y_max_c + 0.72 * span_c),
        xticks=baryons,
        xlabel="baryon number B",
        ylabel=r"$E_C(\alpha_{\mathrm{phys}}) / (B M_1)$ (%)",
    )
    ax_b_bot.set_xticklabels([r"$^{48}\mathrm{Ti}$", r"$^{56}\mathrm{Fe}$", r"$^{64}\mathrm{Zn}$"])
    ax_b_bot.spines[["top", "right"]].set_visible(False)
    ax_b_bot.legend(frameon=False, loc="upper left", handlelength=1.2, labelspacing=0.16)
    return fig
