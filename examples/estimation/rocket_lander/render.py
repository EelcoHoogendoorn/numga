"""GPU scene renderer and diagnostic charts for the non-metric Pontryagin rocket lander."""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np

from numga import NumpyContext, concatenate, stack
from numga.render import Camera, contours, drawing, simplices
from numga.topology import Simplicial
from examples.util import charts
from examples.util.animation import capture
from examples.util.panels import overlay, panel
from examples.estimation.rocket_lander import core

# Materialize display geometry on NumPy so per-frame GPU assembly incurs zero eager JAX dispatch overhead.
render_context = NumpyContext(core.ga)
mv = render_context.multivector
origin = mv.w.dual()                                                          # [] Point-
east = mv.x.dual()                                                            # [] State-
north = mv.y.dual()                                                           # [] State-
mass_axis = mv.m.dual()                                                       # [] State-
heat_axis = mv.h.dual()                                                       # [] State-

# Dark twilight sky and crisp aerospace palette shared across the side-by-side landing panels.
sky_colour = "#0d1526"
ground_colour = "#1a2336"
horizon_colour = "#55688a"
pad_colour = "#f0be52"
hull_colour = "#e2e8f0"
hull_edge_colour = "#334155"
tank_back_colour = "#1e293b"
fuel_colour = "#38bdf8"
leg_colour = "#94a3b8"
plume_outer_colour = "#f97316"
plume_inner_colour = "#fef08a"
trail_colours = ("#38bdf8", "#f59e0b")
guide_colour = "#64748b"

# Nozzle thermal ramp from cool gunmetal steel through cherry red to incandescent yellow-white.
heat_stops = np.array([0.0, 0.35, 0.72, 1.0])
heat_palette = np.array([
    [0.36, 0.42, 0.50],
    [0.80, 0.20, 0.14],
    [0.99, 0.52, 0.12],
    [1.00, 0.95, 0.66],
])

# Shared viewport limits framing the entire descent, landing pad, and exhaust plume.
viewport_xlim = (-6.8, 2.2)
viewport_ylim = (-0.9, 12.1)
panel_width_px = 300
panel_height_px = 420

# Full-sky implicit sampling grid and constant cost levels for the local value curvature.
n_funnel_x = 55
n_funnel_y = 75
funnel_levels = (
    (35.0, np.array([0.38, 0.78, 0.98, 0.55]), 1.3),
    (120.0, np.array([0.58, 0.56, 0.98, 0.35]), 1.1),
)

# Rigid-body rocket geometry in the lander's own projective algebra (`y = 0` at landing footpads).
hull_body = (
    origin
    + east * np.array([-0.22, 0.22, 0.22, 0.14, 0.0, -0.14, -0.22])
    + north * np.array([0.28, 0.28, 1.06, 1.36, 1.56, 1.36, 1.06])
)                                                                             # [7] Point-
nozzle_body = (
    origin
    + east * np.array([-0.17, 0.17, 0.11, -0.11])
    + north * np.array([0.08, 0.08, 0.28, 0.28])
)                                                                             # [4] Point-
tank_window_body = (
    origin
    + east * np.array([-0.14, 0.14, 0.14, -0.14])
    + north * np.array([0.36, 0.36, 1.04, 1.04])
)                                                                             # [4] Point-
legs_body = (
    origin
    + east * np.array([-0.20, -0.44, 0.20, 0.44])
    + north * np.array([0.52, 0.0, 0.52, 0.0])
)                                                                             # [4] Point-
footpads_body = (
    origin
    + east * np.array([-0.44, 0.44])
    + north * np.array([0.0, 0.0])
)                                                                             # [2] Point-
nozzle_exit = origin + 0.08 * north                                           # [] Point-


# --- plumbing -------------------------------------------------------------------------
def _polygon_topology(n_corners: int) -> tuple[Simplicial, Simplicial]:
    """Fan triangulation and closed boundary outline of one convex `n_corners`-gon."""
    corners = np.arange(n_corners)
    fan = np.stack([np.zeros(n_corners - 2, dtype=int), corners[1:-1], corners[2:]], axis=-1)
    surface = Simplicial(n_corners, fan)
    return surface, surface.border


hull_surface, hull_outline = _polygon_topology(len(hull_body))
quad_surface, _ = _polygon_topology(4)
triangle_surface, _ = _polygon_topology(3)
legs_topology = Simplicial(4, np.array([[0, 1], [2, 3]]))
pad_topology = Simplicial(2, np.array([[0, 1]]))
funnel_grid = Simplicial.grid((n_funnel_x, n_funnel_y))

# Full-viewport world sample grid (`[n_funnel_x * n_funnel_y]`) so wide Riccati ellipses never clip mid-sky.
_grid_x = np.linspace(viewport_xlim[0], viewport_xlim[1], n_funnel_x)
_grid_y = np.linspace(0.0, viewport_ylim[1], n_funnel_y)
_sky_offsets = (_grid_x[:, None] * east + _grid_y[None, :] * north).reshape(-1)   # [n_funnel_x * n_funnel_y] State-
_sky_points = origin + _sky_offsets                                               # [n_funnel_x * n_funnel_y] Point-

# Static scene polygons and landing pad geometry.
_ground_poly = (
    origin
    + east * np.array([viewport_xlim[0] - 1.0, viewport_xlim[1] + 1.0, viewport_xlim[1] + 1.0, viewport_xlim[0] - 1.0])
    + north * np.array([viewport_ylim[0] - 1.0, viewport_ylim[0] - 1.0, 0.0, 0.0])
)                                                                             # [4] Point-
_sky_poly = (
    origin
    + east * np.array([viewport_xlim[0] - 1.0, viewport_xlim[1] + 1.0, viewport_xlim[1] + 1.0, viewport_xlim[0] - 1.0])
    + north * np.array([0.0, 0.0, viewport_ylim[1] + 1.0, viewport_ylim[1] + 1.0])
)                                                                             # [4] Point-
_horizon_line = (
    origin
    + east * np.array([viewport_xlim[0] - 1.0, viewport_xlim[1] + 1.0])
    + north * np.array([0.0, 0.0])
)                                                                             # [2] Point-
_pad_bar = (
    origin
    + east * np.array([-0.95, 0.95])
    + north * np.array([0.0, 0.0])
)                                                                             # [2] Point-


def _nozzle_rgb(heat_fraction: float) -> np.ndarray:
    """Piecewise-linear thermal RGB colour for a normalized nozzle temperature in `[0, 1]`."""
    clamped = float(np.clip(heat_fraction, 0.0, 1.0))
    return np.array([np.interp(clamped, heat_stops, heat_palette[:, ch]) for ch in range(3)])


def _panel_axes(axes: plt.Axes) -> None:
    """Locks equal-aspect world bounds and hides axes chrome on one scene panel."""
    axes.set(xlim=viewport_xlim, ylim=viewport_ylim, aspect="equal")
    axes.set_facecolor(sky_colour)
    axes.set_axis_off()


def _world_positions(states: core.State) -> core.Point:
    """Projective planar positions (`[n_frames] Point-`) extracted from trajectory states."""
    return origin + (mv.x & states) * east + (mv.y & states) * north


def _sky_guides(
    camera: Camera,
    own_path: core.Point,
    companion_path: core.Point | None,
) -> list:
    """Static sky background and trajectory guide strokes rendered behind the rocket and plume."""
    layers = [
        contours.picture(_sky_poly, quad_surface, np.zeros(4), to_rgb(sky_colour), camera, opacity=1.0),
    ]
    if companion_path is not None:
        layers.append(
            simplices.strokes(
                companion_path, Simplicial.chains([len(companion_path)]), to_rgb(guide_colour), 1.2,
                camera, dashes=(4.5, 3.5), cap=simplices.Cap.BUTT, opacity=0.35,
            )
        )
    layers.append(
        simplices.strokes(
            own_path, Simplicial.chains([len(own_path)]), to_rgb(guide_colour), 1.4, camera, opacity=0.45,
        )
    )
    return layers


def _ground_foreground(camera: Camera) -> list:
    """Ground terrain, horizon line, and gold landing pad composited above the exhaust plume and below the legs."""
    return [
        contours.picture(_ground_poly, quad_surface, np.zeros(4), to_rgb(ground_colour), camera, opacity=1.0),
        simplices.strokes(_horizon_line, pad_topology, to_rgb(horizon_colour), 1.5, camera),
        simplices.strokes(_pad_bar, pad_topology, to_rgb(pad_colour), 4.0, camera, cap=simplices.Cap.BUTT),
        simplices.markers(_pad_bar, to_rgb(pad_colour), 3.0, camera),
    ]


def _rocket_layers(
    camera: Camera,
    state: core.State,
    control: core.Control,
    riccati: core.StateCost | None,
    initial_fuel: float,
    heat_scale: float,
    max_thrust: float,
    thrust_eps: float,
    trail_points: core.Point | None,
    trail_colour: str,
    ground_layers: list,
) -> list:
    """Dynamic GPU layers for one rocket frame: full-sky Riccati value funnel, trail, gimballed plume masked cleanly
    at the landing pad, glowing nozzle, fuselage, live propellant tank level, and landing legs."""
    layers = []
    pos_offset = (mv.x & state) * east + (mv.y & state) * north               # [] State-

    if riccati is not None:
        # Evaluate the spatial slice of `riccati(delta, delta)` implicitly across the full sky grid.
        delta = _sky_offsets - pos_offset                                     # [n_funnel_x * n_funnel_y] State-
        funnel_values = riccati(delta, delta).to_array()
        layers.append(
            contours.picture(
                _sky_points, funnel_grid, funnel_values, np.zeros(3), camera,
                levels=tuple(contours.Level(val, rgba, width) for val, rgba, width in funnel_levels),
                opacity=0.0,
            )
        )

    if trail_points is not None and len(trail_points) >= 2:
        layers.append(
            simplices.strokes(
                trail_points, Simplicial.chains([len(trail_points)]), to_rgb(trail_colour), 2.0, camera, opacity=0.9,
            )
        )

    motor = core.pose_motor(state)                                            # [] Motor+
    t_gimbal, t_axial = mv.x & control, mv.y & control                        # [] Scalar+, Scalar+
    thrust_norm = (t_gimbal ** 2 + t_axial ** 2 + thrust_eps ** 2).square_root()   # [] Scalar+
    thrust_ratio = float(((t_gimbal ** 2 + t_axial ** 2).square_root() / max_thrust).to_array())

    if thrust_ratio > 0.01:
        # Exhaust jet points opposite the body-frame thrust force; perpendicular width comes from the xy commutator.
        f_body = t_gimbal * east + t_axial * north                            # [] State-
        plume_dir = -f_body / thrust_norm                                     # [] State-
        plume_side = -mv.xy.commutator(plume_dir)                             # [] State-
        outer_len = 0.25 + 2.05 * thrust_ratio
        inner_len = 0.14 + 1.15 * thrust_ratio
        outer_half = 0.11 + 0.08 * thrust_ratio
        inner_half = 0.055 + 0.04 * thrust_ratio
        outer_plume = motor >> stack([
            nozzle_exit - outer_half * plume_side,
            nozzle_exit + outer_half * plume_side,
            nozzle_exit + outer_len * plume_dir,
        ])                                                                    # [3] Point-
        inner_plume = motor >> stack([
            nozzle_exit - inner_half * plume_side,
            nozzle_exit + inner_half * plume_side,
            nozzle_exit + inner_len * plume_dir,
        ])                                                                    # [3] Point-
        layers.append(contours.picture(outer_plume, triangle_surface, np.zeros(3), to_rgb(plume_outer_colour), camera, opacity=0.88))
        layers.append(contours.picture(inner_plume, triangle_surface, np.zeros(3), to_rgb(plume_inner_colour), camera, opacity=0.95))

    # Ground and landing pad clip the exhaust jet cleanly at `y = 0` while landing footpads rest on top.
    layers.extend(ground_layers)

    # Glowing engine bell coloured by live nozzle temperature on a shared thermal scale.
    heat_frac = float((mv.h & state).to_array()) / max(heat_scale, 1e-6)
    bell_rgb = _nozzle_rgb(heat_frac)
    posed_nozzle = motor >> nozzle_body                                       # [4] Point-
    layers.append(contours.picture(posed_nozzle, quad_surface, np.zeros(4), bell_rgb, camera, opacity=1.0))

    # Deployable landing legs and footpads.
    posed_legs = motor >> legs_body                                           # [4] Point-
    posed_pads = motor >> footpads_body                                       # [2] Point-
    layers.append(simplices.strokes(posed_legs, legs_topology, to_rgb(leg_colour), 2.2, camera))
    layers.append(simplices.markers(posed_pads, to_rgb(hull_colour), 2.5, camera))

    # Main fuselage body and outline.
    posed_hull = motor >> hull_body                                           # [7] Point-
    layers.append(contours.picture(posed_hull, hull_surface, np.zeros(len(hull_body)), to_rgb(hull_colour), camera, opacity=1.0))
    layers.append(simplices.strokes(posed_hull, hull_outline, to_rgb(hull_edge_colour), 1.3, camera))

    # Recessed propellant tank window filled to the live remaining fuel fraction `m(t) / m(0)`.
    posed_window = motor >> tank_window_body                                  # [4] Point-
    layers.append(contours.picture(posed_window, quad_surface, np.zeros(4), to_rgb(tank_back_colour), camera, opacity=1.0))
    fuel_frac = float(np.clip((mv.m & state).to_array() / max(initial_fuel, 1e-6), 0.0, 1.0))
    if fuel_frac > 0.01:
        tank_top = 0.36 + 0.68 * fuel_frac
        tank_fill_body = (
            origin
            + east * np.array([-0.14, 0.14, 0.14, -0.14])
            + north * np.array([0.36, 0.36, tank_top, tank_top])
        )                                                                     # [4] Point-
        posed_fill = motor >> tank_fill_body                                  # [4] Point-
        layers.append(contours.picture(posed_fill, quad_surface, np.zeros(4), to_rgb(fuel_colour), camera, opacity=1.0))

    return layers


@charts.style()
def draw_setup(initial: core.State, max_thrust: float, thrust_eps: float) -> plt.Figure:
    """Draws the initial release pose of the rocket above the landing pad with its initial velocity vector."""
    state = initial.materialize(render_context)
    initial_fuel = float((mv.m & state).to_array())
    idle = 0.0 * east + 0.0 * north                                           # [] Control-
    figure, axes = charts.subplots(panel_width_px, panel_height_px, layout="constrained")
    _panel_axes(axes)
    camera = panel(axes, mv.x, mv.y, mv.w)
    motor = core.pose_motor(state)                                            # [] Motor+
    center = motor >> (origin + 0.7 * north)                                  # [] Point-
    vel_tip = center + 0.75 * ((mv.u & state) * east + (mv.v & state) * north)
    layers = [
        contours.picture(_sky_poly, quad_surface, np.zeros(4), to_rgb(sky_colour), camera, opacity=1.0),
        simplices.strokes(stack([center, vel_tip]), pad_topology, to_rgb(fuel_colour), 2.0, camera, chevrons=np.ones(1), chevron=8.0),
        *_rocket_layers(
            camera, state, idle, None, initial_fuel, 1.0, max_thrust, thrust_eps,
            None, trail_colours[0], _ground_foreground(camera),
        ),
    ]
    overlay(axes, layers)
    return figure


def landing_frames(
    cases: list[tuple[core.State, core.State, core.Control, core.StateCost]],
    max_thrust: float,
    thrust_eps: float,
    heat_scale: float,
    colours: tuple[str, ...],
) -> Iterator[np.ndarray]:
    """Yields GPU frames for one or more `(states, final_state, controls, riccatis)` landing cases on a shared
    locked camera and thermal scale, ending on the engine-off touchdown pose."""
    materialized = [
        (
            states.materialize(render_context),
            final_state.materialize(render_context),
            controls.materialize(render_context),
            riccatis.materialize(render_context),
        )
        for states, final_state, controls, riccatis in cases
    ]
    n_cases = len(materialized)
    n_steps = len(materialized[0][0])
    initial_fuel = float((mv.m & materialized[0][0][0]).to_array())
    paths = [
        concatenate((_world_positions(states), _world_positions(final_state)[None]))
        for states, final_state, _, _ in materialized
    ]
    zero_control = 0.0 * east + 0.0 * north                                   # [] Control-

    with charts.style():
        gutter = 16 if n_cases > 1 else 0
        figure, panels = charts.subplots(
            panel_width_px * n_cases + gutter, panel_height_px, ncols=n_cases, squeeze=False, layout="constrained",
        )
        for axes in panels[0]:
            _panel_axes(axes)
        figure.canvas.draw()
        figure.set_layout_engine("none")

    cameras = [panel(axes, mv.x, mv.y, mv.w) for axes in panels[0]]
    sky_layers = [
        _sky_guides(cameras[case], paths[case], paths[1 - case] if n_cases == 2 else None)
        for case in range(n_cases)
    ]
    ground_layers = [_ground_foreground(camera) for camera in cameras]
    images = [overlay(axes, [*sky, *gnd]) for axes, sky, gnd in zip(panels[0], sky_layers, ground_layers)]

    for step in range(n_steps + 1):
        for case, (image, camera) in enumerate(zip(images, cameras)):
            states, final_state, controls, riccatis = materialized[case]
            state = states[step] if step < n_steps else final_state
            control = controls[step] if step < n_steps else zero_control
            riccati = riccatis[step] if step < n_steps else None
            trail = paths[case][: step + 1] if step > 0 else None
            frame_layers = [
                *sky_layers[case],
                *_rocket_layers(
                    camera,
                    state,
                    control,
                    riccati,
                    initial_fuel,
                    heat_scale,
                    max_thrust,
                    thrust_eps,
                    trail,
                    colours[case],
                    ground_layers[case],
                ),
            ]
            image.set_data(drawing.composited(frame_layers))
        yield capture(figure)
    plt.close(figure)


@charts.style()
def draw_resources(
    times: np.ndarray,
    states_list: list[core.State],
    controls_list: list[core.Control],
    labels: tuple[str, ...],
    colours: tuple[str, ...],
) -> plt.Figure:
    """Draws axial thrust, remaining propellant mass, and nozzle temperature over time across policies."""
    figure, axes = charts.subplots(760, 250, ncols=3, layout="constrained")

    for states, controls, label, colour in zip(states_list, controls_list, labels, colours):
        states_np = states.materialize(render_context)
        controls_np = controls.materialize(render_context)
        axes[0].plot(times, (mv.y & controls_np).to_array(), color=colour, label=label)
        axes[1].plot(times, (mv.m & states_np).to_array(), color=colour, label=label)
        axes[2].plot(times, (mv.h & states_np).to_array(), color=colour, label=label)

    axes[0].set(xlabel="Time (s)", ylabel="Axial thrust")
    axes[1].set(xlabel="Time (s)", ylabel="Propellant mass")
    axes[2].set(xlabel="Time (s)", ylabel="Nozzle heat")
    for ax in axes:
        ax.set_xlim(times[0], times[-1])
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.25)

    if len(labels) > 1:
        handles, legend_labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, legend_labels, loc="outside upper center", ncol=len(labels), frameon=False)
    return figure


@charts.style()
def draw_costates(
    times: np.ndarray,
    costates_list: list[core.Costate],
    labels: tuple[str, ...],
    colours: tuple[str, ...],
) -> plt.Figure:
    """Draws the non-metric Pontryagin shadow prices of propellant mass and nozzle temperature over the descent."""
    figure, axes = charts.subplots(620, 250, ncols=2, layout="constrained")

    for costates, label, colour in zip(costates_list, labels, colours):
        costates_np = costates.materialize(render_context)
        axes[0].plot(times, costates_np(mass_axis).to_array(), color=colour, label=label)
        axes[1].plot(times, costates_np(heat_axis).to_array(), color=colour, label=label)

    axes[0].axhline(0.0, color="0.45", linewidth=0.9, linestyle="--")
    axes[0].set(xlabel="Time (s)", ylabel="Fuel costate")
    axes[1].set(xlabel="Time (s)", ylabel="Heat costate")
    for ax in axes:
        ax.set_xlim(times[0], times[-1])
        ax.grid(True, alpha=0.25)

    if len(labels) > 1:
        handles, legend_labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, legend_labels, loc="outside upper center", ncol=len(labels), frameon=False)
    return figure
