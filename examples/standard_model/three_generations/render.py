"""GPU 3D magnetized two-torus rendering, relativistic three-generation fermion animations, and
four-panel verification charts visualize the magnetized torus model.

`torus_modes_figure` renders two locked three-dimensional GPU views of the compact two-torus
carrying the three localized generation zero-mode bands (cyan, amber-gold, rose-magenta) beneath
a translucent raised emerald-pearl Higgs zero-mode shell peaking over generation 3.
`propagation_frames` renders four synchronized dark-canvas lanes tracking the three relativistic
generation fermion packets against a moving light-cone guide above the CKM-rotated weak-flavour
quark oscillation chamber, reading every density on the fermion brought from the ring's cells to
its vertices by half-cell shifts. `physics_tests_figure` draws the four-panel benchmark chart covering
the flux-counted chiral zero modes and energy gap on the cubical torus, the exponential hierarchy
versus torus aspect ratio, computed versus measured lepton and quark mass ratios, and the
three-by-three CKM matrix alongside the Jarlskog CP invariant.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import chain

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
import numpy as np

from examples.standard_model.three_generations import core
from examples.util import charts, panels, staggered
from examples.util.animation import capture
from numga.chains import MultiChain
from numga.render import Scene, meshes, solids
from numga.topology import Cubical, Simplicial

# Shared jewel palette across the 3D torus, live fermion animation, and verification charts.
obsidian_bg = "#0a0f1e"
obsidian_rgb = np.array([10, 15, 30], dtype=float) / 255.0
seam_rgb = np.array([26, 36, 58], dtype=np.uint8)
lane_divider = "#1e293b"
chamber_divider = "#334155"
baseline_colour = "#334155"
light_cone_colour = "#94a3b8"

gen1_colour = "#0284c7"
gen1_glow = "#38bdf8"
gen2_colour = "#d97706"
gen2_glow = "#fbbf24"
gen3_colour = "#e11d48"
gen3_glow = "#fb7185"

higgs_colour = "#10b981"
down_flavour_colour = "#2563eb"
down_flavour_glow = "#60a5fa"
strange_flavour_colour = "#10b981"
strange_flavour_glow = "#34d399"
ink_colour = "#0f172a"
muted_colour = "#64748b"

# Locked 3D torus camera views (elevation, azimuth in degrees), radii, and panel pixel dimensions.
torus_major_radius = 1.0
torus_minor_radius = 0.37
higgs_standoff = 0.024
higgs_ridge_height = 0.20
torus_panel_px = 320
torus_views = ((38.0, -58.0), (16.0, 56.0))
torus_margin = 0.05

propagation_size = (560, 340)
physics_chart_size = (780, 520)

# Custom GPU fragment shaders for the 3-generation torus shell and the translucent raised Higgs halo.
torus_bands_colour = meshes.Colour(
    """
fn colour(values: vec4<f32>, face_values: vec4<f32>, corner: vec3<f32>, front: bool) -> vec4<f32> {
    let base = vec3<f32>(0.070, 0.095, 0.165);
    let c1 = vec3<f32>(0.08, 0.80, 1.00);
    let c2 = vec3<f32>(1.00, 0.72, 0.10);
    let c3 = vec3<f32>(1.00, 0.16, 0.42);
    let w1 = pow(clamp(values.x, 0.0, 1.0), 1.05);
    let w2 = pow(clamp(values.y, 0.0, 1.0), 1.05);
    let w3 = pow(clamp(values.z, 0.0, 1.0), 1.05);
    let total = clamp(w1 + w2 + w3, 0.0, 1.0);
    let weighted = c1 * w1 + c2 * w2 + c3 * w3;
    let tint = weighted / max(w1 + w2 + w3, 1e-4);
    // Subtle meridian guide lines read the compact torus geometry across dark gaps between bands.
    let grid = smoothstep(0.96, 0.995, abs(cos(values.w * 37.6991118)));
    let body = mix(base, vec3<f32>(0.15, 0.20, 0.32), grid * 0.32);
    let blended = mix(body, tint, total * 0.96);
    return vec4<f32>(blended, 1.0);
}
""",
    {},
)

higgs_halo_colour = meshes.Colour(
    """
fn colour(values: vec4<f32>, face_values: vec4<f32>, corner: vec3<f32>, front: bool) -> vec4<f32> {
    let h = clamp(values.x, 0.0, 1.0);
    let mask = smoothstep(0.05, 0.88, h);
    if (mask <= 0.002) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let emerald = vec3<f32>(0.06, 0.92, 0.56);
    let mint = vec3<f32>(0.55, 1.00, 0.84);
    let col = mix(emerald, mint, pow(h, 1.3) * 0.52);
    return vec4<f32>(col, 0.62 * mask);
}
""",
    {},
)


# --- plumbing -------------------------------------------------------------------------
def plain_axes(axis: plt.Axes) -> None:
    """A quantity chart keeps faint left and bottom spines with compact ticks."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("0.75")
    axis.tick_params(color="0.75")


def torus_surface_geometry(
    n_major: int,
    n_minor: int,
) -> tuple[Simplicial, solids.Point, solids.Point, np.ndarray]:
    """Composing `PGA3D` rotors builds a closed oriented 3D torus topology, surface vertices
    (`[V] Point-`), unit outward surface normals (`[V] Point-`), and minor-cycle coordinate values
    (`[V]`)."""
    topology = Simplicial.torus((n_major, n_minor))
    theta = 2.0 * np.pi * (np.arange(n_major, dtype=float) / n_major)         # [n_major]
    phi = 2.0 * np.pi * (np.arange(n_minor, dtype=float) / n_minor)           # [n_minor]
    minor_rotors = (solids.mv.zx * (phi / 2)).exp()                           # [n_minor] Motor+
    major_rotors = (solids.mv.xy * (theta / 2)).exp()                         # [n_major] Motor+
    radial_x = solids.mv.x.dual()                                             # [] Point-
    minor_directions = minor_rotors >> radial_x                               # [n_minor] Point-
    minor_ring = solids.origin + torus_major_radius * radial_x + torus_minor_radius * minor_directions  # [n_minor] Point-
    points = (major_rotors[:, None] >> minor_ring[None, :]).reshape(-1)       # [V] Point-
    outward = (major_rotors[:, None] >> minor_directions[None, :]).reshape(-1)  # [V] Point-
    phi_values = np.broadcast_to((phi / (2.0 * np.pi))[None, :], (n_major, n_minor)).reshape(-1)
    return topology, points, outward, phi_values


def torus_modes_figure(
    left_fermions: core.Phase,
    higgs: core.Phase,
) -> Figure:
    """Renders two locked 3D GPU views of the magnetized compact two-torus showing the three
    localized generation zero-mode bands (cyan, gold, rose) beneath a translucent raised emerald
    Higgs density shell."""
    # Map the localization cycle x2 onto the major torus angle so all three bands read simultaneously.
    gen_density = left_fermions.scalar_norm_squared().to_array()              # [3, ...]
    higgs_density = higgs.scalar_norm_squared().to_array()                    # [...]
    # Transpose so major axis = x2 (generation strip position) and minor axis = x1.
    gen_norm = np.transpose(gen_density, (0, 2, 1))                           # [3, n_major, n_minor]
    gen_norm = gen_norm / np.maximum(gen_norm.max(axis=(1, 2), keepdims=True), 1e-12)
    higgs_norm = higgs_density.T                                              # [n_major, n_minor]
    higgs_norm = higgs_norm / max(float(higgs_norm.max()), 1e-12)
    n_major, n_minor = higgs_norm.shape

    topology, points, outward, phi_values = torus_surface_geometry(n_major, n_minor)
    faces = topology.elements[2]                                              # [F, 3]
    # Reorder (j = 1, 2, 0) -> (gen 1 cyan, gen 2 gold, gen 3 rose) matching ascending mass at positive dz2.
    vertex_bands = np.stack((
        gen_norm[1].reshape(-1),
        gen_norm[2].reshape(-1),
        gen_norm[0].reshape(-1),
        phi_values,
    ), axis=-1)                                                               # [V, 4]
    corner_bands = vertex_bands[faces]                                        # [F, 3, 4]

    higgs_flat = higgs_norm.reshape(-1)                                       # [V]
    higgs_points = points + (higgs_standoff + higgs_ridge_height * higgs_flat) * outward  # [V] Point-
    corner_higgs = np.zeros((len(faces), 3, 4), dtype=float)
    corner_higgs[:, :, 0] = higgs_flat[faces]
    face_zeros = np.zeros((len(faces), 4), dtype=float)

    torus_normals = meshes.smooth(points, topology)
    higgs_normals = meshes.smooth(higgs_points, topology)

    panels_rgb = []
    for elev_deg, azim_deg in torus_views:
        frame = solids.view(
            [higgs_points], 0.02, np.radians(elev_deg), np.radians(azim_deg + 90.0),
            torus_margin, torus_panel_px,
        ).squared()
        torus_draw = meshes.samples(
            points, faces, corner_bands, torus_normals, frame, face_zeros, torus_bands_colour, gloss=0.58,
        )
        higgs_draw = meshes.samples(
            higgs_points, faces, corner_higgs, higgs_normals, frame, face_zeros, higgs_halo_colour, gloss=0.72,
        )
        scene = Scene(frame, obsidian_rgb, [], [(torus_draw, 1.0), (higgs_draw, 0.68)], inks=[], translucent=[])
        panels_rgb.append(scene.draw([], inks=[], translucent=[], meshes=[]))

    seam = np.broadcast_to(seam_rgb[None, None, :], (panels_rgb[0].shape[0], 2, 3))
    combined = np.concatenate((panels_rgb[0], seam, panels_rgb[1]), axis=1)
    return panels.image_figure(combined)


def fermion_densities(fermion: MultiChain, ring: Cubical) -> np.ndarray:
    """The observer reverse reads positive-definite spatial probability densities (`[3, V]`) at the
    vertices of `ring` from `fermion` (`[3] MultiChain(CellFermion+)`), its edges brought there by
    half a step."""
    at_vertices = staggered.colocated(fermion, ring, core.ring_axes, core.fmv.t)   # [3] Fermion+[V]
    return core.dirac_adjoint(at_vertices).scalar_product(at_vertices).batch().to_array()


def flavour_densities(fermion_mass: MultiChain, v_ckm: core.Phase, ring: Cubical) -> np.ndarray:
    """Rotating `fermion_mass` by `v_ckm` yields the weak-flavour spatial probability densities
    (`[3, V]`) at the vertices of `ring`."""
    return core.flavour_densities(fermion_mass, v_ckm, ring).batch().to_array()


def propagation_frames(
    ring: Cubical,
    positions: np.ndarray,
    v_ckm: core.Phase,
    launch_x: float,
    frame_dt: float,
    states: Iterable[tuple[MultiChain, MultiChain]],
) -> Iterator[np.ndarray]:
    """Yields `[340, 560, 3]` `uint8` RGB frames of four synchronized lanes showing three
    relativistic generation fermion packets on the cells of `ring`, read at its vertices
    `positions`, racing from `launch_x` beside a moving light-cone guide in the top three lanes
    above the CKM-rotated weak-flavour quark oscillation chamber in the bottom lane."""
    x_limit = float(np.abs(positions).max())
    y_top = 1.18
    gen_colours = (gen1_glow, gen2_glow, gen3_glow)
    gen_fills_rgb = (gen1_colour, gen2_colour, gen3_colour)

    iterator = iter(states)
    first_mass, first_flavour = next(iterator)
    gen_peak = max(float(fermion_densities(first_mass, ring).max()), 1e-12)
    osc_peak = max(float(flavour_densities(first_flavour, v_ckm, ring)[0].max()), 1e-12)

    with charts.style():
        figure, axes = charts.subplots(*propagation_size, nrows=4, sharex=True)
        figure.patch.set_facecolor(obsidian_bg)
        figure.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.03, hspace=0.14)

        zeros = np.zeros_like(positions)
        gen_strokes, gen_glows, gen_fills, cones = [], [], [], []
        for idx in range(3):
            axis = axes[idx]
            axis.set_facecolor(obsidian_bg)
            axis.set_xlim(-x_limit, x_limit)
            axis.set_ylim(-0.05, y_top)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if idx > 0:
                axis.axhline(y_top * 0.99, color=lane_divider, linewidth=0.9, zorder=0)
            axis.axhline(0.0, color=baseline_colour, linewidth=0.8, zorder=1)
            cone = axis.axvline(launch_x, color=light_cone_colour, linestyle="--", linewidth=0.95, alpha=0.55, zorder=2)
            glow, = axis.plot(positions, zeros, color=gen_colours[idx], linewidth=3.8, alpha=0.25, zorder=4)
            stroke, = axis.plot(positions, zeros, color=gen_colours[idx], linewidth=1.7, zorder=5)
            fill = axis.fill_between(positions, 0.0, zeros, color=gen_fills_rgb[idx], alpha=0.45, linewidth=0, zorder=3)
            gen_strokes.append(stroke)
            gen_glows.append(glow)
            gen_fills.append(fill)
            cones.append(cone)

        # Bottom chamber: live CKM weak-flavour quark oscillation (d cobalt <-> s emerald-gold).
        ax_osc = axes[3]
        ax_osc.set_facecolor(obsidian_bg)
        ax_osc.set_xlim(-x_limit, x_limit)
        ax_osc.set_ylim(-0.05, y_top)
        ax_osc.set_xticks([])
        ax_osc.set_yticks([])
        for spine in ax_osc.spines.values():
            spine.set_visible(False)
        ax_osc.axhline(y_top * 0.99, color=chamber_divider, linewidth=1.3, zorder=0)
        ax_osc.axhline(0.0, color=baseline_colour, linewidth=0.8, zorder=1)
        osc_cone = ax_osc.axvline(launch_x, color=light_cone_colour, linestyle="--", linewidth=0.95, alpha=0.55, zorder=2)
        down_fill = ax_osc.fill_between(positions, 0.0, zeros, color=down_flavour_colour, alpha=0.46, linewidth=0, zorder=3)
        strange_fill = ax_osc.fill_between(positions, 0.0, zeros, color=strange_flavour_colour, alpha=0.78, linewidth=0, zorder=4)
        down_glow, = ax_osc.plot(positions, zeros, color=down_flavour_glow, linewidth=3.4, alpha=0.24, zorder=5)
        down_line, = ax_osc.plot(positions, zeros, color=down_flavour_glow, linewidth=1.55, zorder=6)
        strange_glow, = ax_osc.plot(positions, zeros, color=strange_flavour_glow, linewidth=3.6, alpha=0.30, zorder=7)
        strange_line, = ax_osc.plot(positions, zeros, color=strange_flavour_glow, linewidth=1.75, zorder=8)

        figure.canvas.draw()
        stream = chain(((first_mass, first_flavour),), iterator)
        for frame_index, (mass_state, flavour_state) in enumerate(stream):
            front = launch_x + frame_index * frame_dt
            mass_densities = fermion_densities(mass_state, ring)              # [3, ...]
            for idx in range(3):
                profile = mass_densities[idx] / gen_peak
                gen_strokes[idx].set_ydata(profile)
                gen_glows[idx].set_ydata(profile)
                gen_fills[idx].remove()
                gen_fills[idx] = axes[idx].fill_between(
                    positions, 0.0, profile, color=gen_fills_rgb[idx], alpha=0.45, linewidth=0, zorder=3,
                )
                cones[idx].set_xdata([front, front])

            weak_densities = flavour_densities(flavour_state, v_ckm, ring)    # [3, ...]
            down_profile = weak_densities[0] / osc_peak
            strange_profile = weak_densities[1] / osc_peak
            down_fill.remove()
            strange_fill.remove()
            down_fill = ax_osc.fill_between(
                positions, 0.0, down_profile, color=down_flavour_colour, alpha=0.46, linewidth=0, zorder=3,
            )
            strange_fill = ax_osc.fill_between(
                positions, 0.0, strange_profile, color=strange_flavour_colour, alpha=0.78, linewidth=0, zorder=4,
            )
            down_glow.set_ydata(down_profile)
            down_line.set_ydata(down_profile)
            strange_glow.set_ydata(np.where(strange_profile > 0.008, strange_profile, np.nan))
            strange_line.set_ydata(np.where(strange_profile > 0.008, strange_profile, np.nan))
            osc_cone.set_xdata([front, front])
            yield capture(figure)
        plt.close(figure)


@charts.style()
def physics_tests_figure(
    index_results: list[tuple[int, core.Scalar, core.Scalar]],
    tau_i_sweep: np.ndarray,
    sweep_ratios: core.Scalar,
    tau_i_ref: float,
    lepton_ratios: core.Scalar,
    up_ratios: core.Scalar,
    down_ratios: core.Scalar,
    pdg_lepton: np.ndarray,
    pdg_up: np.ndarray,
    pdg_down: np.ndarray,
    v_ckm: core.Phase,
    jarlskog: core.Scalar,
    pdg_ckm_abs: np.ndarray,
    pdg_jarlskog: float,
) -> Figure:
    """Draws the four-panel verification chart showing the flux-counted chiral zero modes and
    energy gap on the cubical torus at top-left, exponential mass suppression versus torus aspect
    ratio at top-right, computed versus measured lepton and quark mass ratios at bottom-left, and
    the CKM matrix magnitudes alongside the Jarlskog CP invariant at bottom-right."""
    ratio_values = sweep_ratios.to_array()                                    # [..., 2]
    lepton_values = lepton_ratios.to_array()                                  # [2]
    up_values = up_ratios.to_array()                                          # [2]
    down_values = down_ratios.to_array()                                      # [2]
    ckm_magnitudes = v_ckm.scalar_norm_squared().square_root().to_array()     # [3, 3]
    jarlskog_value = float(jarlskog.to_array())

    figure, ((ax_idx, ax_hier), (ax_mass, ax_ckm)) = charts.subplots(
        *physics_chart_size,
        nrows=2,
        ncols=2,
        layout="constrained",
    )

    # Panel (a): Cubical two-torus Atiyah-Singer index N_gen = |M| and 2|B| Kaluza-Klein Landau gap.
    ax_idx.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    ax_idx.axhline(2.0, color=muted_colour, linestyle="--", linewidth=charts.FRAME_WIDTH, zorder=1)
    for n_flux, eigenvalues, _ in index_results:
        scaled_energies = eigenvalues.to_array() / (2.0 * np.pi * n_flux)
        zeros = scaled_energies[:n_flux]
        excited = scaled_energies[n_flux:n_flux + 3]
        spread = np.linspace(-0.18, 0.18, n_flux) if n_flux > 1 else np.array([0.0])
        ax_idx.plot(
            n_flux + spread, zeros, linestyle="none", marker="o",
            color=gen3_colour, markeredgecolor="white", markeredgewidth=0.6,
            markersize=charts.MARKER_SIZE * 1.15, zorder=4,
        )
        excited_spread = np.linspace(-0.14, 0.14, len(excited))
        ax_idx.plot(
            n_flux + excited_spread, excited, linestyle="none", marker="o",
            markerfacecolor="white", markeredgecolor=gen1_colour, markeredgewidth=1.2,
            markersize=charts.MARKER_SIZE * 0.95, zorder=3,
        )
    ax_idx.text(4.48, 2.12, r"$2 |B_{\mathrm{int}}|$ KK gap", color=muted_colour, ha="right", va="bottom")
    ax_idx.text(2.65, 0.25, r"$N_{\mathrm{gen}} = |M|$ chiral zero modes", color=gen3_colour, ha="center", va="bottom")
    ax_idx.set_xlim(0.5, 4.55)
    ax_idx.set_ylim(-0.22, 4.15)
    ax_idx.set_xticks([1, 2, 3, 4])
    ax_idx.set_yticks([0, 2, 4])
    ax_idx.set_xlabel(r"flux quanta $M$")
    ax_idx.set_ylabel(r"$E^2 / |B_{\mathrm{int}}|$")
    plain_axes(ax_idx)

    # Panel (b): Exponential mass hierarchy vs torus aspect ratio tau_i (single Higgs mode k = 0).
    ax_hier.axvline(tau_i_ref, color=muted_colour, linestyle=":", linewidth=charts.FRAME_WIDTH, zorder=1)
    ax_hier.semilogy(tau_i_sweep, ratio_values[:, 1], color=gen2_colour, zorder=3)
    ax_hier.semilogy(tau_i_sweep, ratio_values[:, 0], color=gen1_colour, zorder=3)
    ax_hier.semilogy(
        [tau_i_ref, tau_i_ref], [pdg_lepton[0], pdg_lepton[1]], linestyle="none", marker="o",
        color=ink_colour, markeredgecolor="white", markeredgewidth=0.7,
        markersize=charts.MARKER_SIZE * 1.05, zorder=5,
    )
    ax_hier.text(1.25, 0.28, r"$m_2 / m_3$", color=gen2_colour, ha="left", va="bottom")
    ax_hier.text(1.25, 0.0085, r"$m_1 / m_3$", color=gen1_colour, ha="left", va="top")
    ax_hier.text(tau_i_ref - 0.07, 1.5e-4, r"$\tau_i = 2.62$", color=muted_colour, ha="right", va="top")
    ax_hier.set_xlim(0.45, 3.05)
    ax_hier.set_ylim(4e-5, 1.3)
    ax_hier.set_xticks([0.5, 1.5, 2.62])
    ax_hier.set_xticklabels(["0.5", "1.5", "2.62"])
    ax_hier.set_yticks([1e-4, 1e-2, 1.0])
    ax_hier.set_xlabel(r"torus aspect ratio $\tau_i$")
    ax_hier.set_ylabel(r"mass ratio")
    plain_axes(ax_hier)

    # Panel (c): Computed magnetized-torus mass ratios vs empirical PDG ratios across leptons and quarks.
    model_ratios = np.concatenate((lepton_values, up_values, down_values))
    pdg_ratios = np.concatenate((pdg_lepton, pdg_up, pdg_down))
    x_positions = np.arange(6, dtype=float)
    bar_colours = (gen1_colour, gen1_colour, gen3_colour, gen3_colour, higgs_colour, higgs_colour)
    for idx in range(6):
        ax_mass.vlines(x_positions[idx], 2e-6, model_ratios[idx], color=bar_colours[idx], linewidth=5.5, alpha=0.32, zorder=2)
        ax_mass.plot(
            [x_positions[idx]], [model_ratios[idx]], linestyle="none", marker="o",
            color=bar_colours[idx], markersize=charts.MARKER_SIZE * 1.15, zorder=4,
        )
        ax_mass.plot(
            [x_positions[idx]], [pdg_ratios[idx]], linestyle="none", marker="D",
            markerfacecolor="none", markeredgecolor=ink_colour, markeredgewidth=1.2,
            markersize=charts.MARKER_SIZE * 1.25, zorder=5,
        )
    ax_mass.set_yscale("log")
    ax_mass.set_ylim(2e-6, 0.35)
    ax_mass.set_xlim(-0.55, 5.55)
    ax_mass.set_xticks(x_positions)
    ax_mass.set_xticklabels([r"$e/\tau$", r"$\mu/\tau$", r"$u/t$", r"$c/t$", r"$d/b$", r"$s/b$"])
    ax_mass.set_yticks([1e-5, 1e-3, 1e-1])
    ax_mass.set_ylabel(r"mass ratio (torus $\bullet$ vs PDG $\diamond$)")
    plain_axes(ax_mass)

    # Panel (d): Computed vs PDG 3 x 3 CKM matrix magnitudes and Jarlskog invariant J_CP.
    log_ckm = np.log10(np.clip(ckm_magnitudes, 1e-3, 1.0))
    cmap = LinearSegmentedColormap.from_list("ckm_blue", ["#f8fafc", "#bae6fd", "#38bdf8", "#0369a1"])
    ax_ckm.imshow(log_ckm, cmap=cmap, vmin=-2.8, vmax=0.0, aspect="auto")
    for row in range(3):
        for col in range(3):
            computed = ckm_magnitudes[row, col]
            reference = pdg_ckm_abs[row, col]
            text_colour = "white" if log_ckm[row, col] > -0.45 else ink_colour
            ax_ckm.text(col, row - 0.14, f"{computed:.4f}", color=text_colour, ha="center", va="center")
            ax_ckm.text(col, row + 0.22, f"({reference:.4f})", color=text_colour, ha="center", va="center", alpha=0.80)
    ax_ckm.set_xticks([0, 1, 2])
    ax_ckm.set_xticklabels([r"$d$", r"$s$", r"$b$"])
    ax_ckm.set_yticks([0, 1, 2])
    ax_ckm.set_yticklabels([r"$u$", r"$c$", r"$t$"])
    ax_ckm.set_xlabel(
        rf"$|V_{{\mathrm{{CKM}}}}|$ (PDG)   $J_{{\mathrm{{CP}}}} = {jarlskog_value * 1e5:.2f}\times 10^{{-5}}$ ({pdg_jarlskog * 1e5:.2f})"
    )
    for spine in ax_ckm.spines.values():
        spine.set_color("0.75")
    return figure


@charts.style()
def levels_figure(flux_counts: np.ndarray, levels: core.Scalar) -> Figure:
    """Draws the lowest squared energy levels (`[n_fluxes, n_levels] Scalar+`) of a chiral fermion
    on the torus in units of the magnetic field, with one curve labelled by each count of flux
    quanta."""
    figure, axis = charts.subplots(380, 250)
    axis.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    places = np.arange(1, levels.shape[-1] + 1)
    for count, row in zip(flux_counts, levels.to_array()):
        axis.plot(places, row, marker="o", markersize=charts.MARKER_SIZE, linewidth=charts.LINE_WIDTH)
        axis.annotate(f"{count:+d}", (places[-1], row[-1]), xytext=(7, 0), textcoords="offset points", va="center")
    axis.set_xticks(places)
    axis.set_yticks((0, 2, 4, 6))
    axis.set_xlabel("level, lowest first")
    axis.set_ylabel("squared energy over field")
    plain_axes(axis)
    figure.tight_layout()
    return figure
