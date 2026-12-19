"""Band diagrams, GPU-shaded planar cross-sections, flow streaks, and terminal charts depict the p-n junction, the
planar MOSFET, and the front-contact solar cell.

Along the one-dimensional bar, `band_panel` plots the conduction and valence band edges together with both quasi-Fermi
levels while tinting each band by carrier density, accompanied during bias sweeps by the current-voltage trace. Across
the MOSFET cross-section, electric fields and currents cross regions of positive and negative charge.
The adjoining chart shows the gate and drain currents. Across a window of repeating solar-cell periods,
GPU shading shows optical pair generation, emitter and back-surface doping bands, metal contacts, and planar hole flow
streaks alongside either the illuminated current-voltage curve or the delivered power across finger spacings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.util import charts
from examples.util.animation import capture
from examples.util.panels import panel, pinned
from numga import concatenate, stack
from numga.extensor import Extensor
from numga.render import contours, drawing, flow, simplices
from numga.render.camera import Camera
from numga.topology import Simplicial
from numga.wgsl import samples_per_side

# Band-edge, carrier, junction-line, and dark/lit I-V curve colours, with band tints fading to white at intrinsic density.
edge_colour, electron_colour, hole_colour = "#2b2f33", "#2166ac", "#b2182b"
conduction_tint, valence_tint = np.array(to_rgb("#c4d6ec")), np.array(to_rgb("#efcdcd"))
junction_colour = "#c9ced3"
dark_colour, lit_colour = "#2b2f33", "#e08214"
# Alternating dashes keep both quasi-Fermi levels visible where they coincide in equilibrium.
dash = 3.0
electron_dashes, hole_dashes = (0.0, (dash, dash)), (dash, (dash, dash))
edge_width = 1.5 * charts.LINE_WIDTH
band_width_px, band_height_px = 340, 240
curve_width_px = 240
label_room, tick_volts, sweep_room = 0.16, 0.2, 0.08


def band_panel(axis: plt.Axes, places: np.ndarray, window: tuple[float, float],
               intrinsic: float) -> Callable[[np.ndarray, np.ndarray], None]:
    """Configures `axis` over the bar positions (`[V]`) and energy `window` and returns an updater for the four band
    and quasi-Fermi curves (`[4, V]`) and logarithmic carrier-density fills (`[2, V]`)."""
    n_places = len(places)
    left, right = places[0], places[-1]
    axis.set(xlim=(left - label_room * (right - left), right + label_room * (right - left)), ylim=window, xticks=[],
             yticks=[])
    axis.spines[["top", "right", "bottom", "left"]].set_visible(False)
    axis.plot([0.0, 0.0], window, color=junction_colour, linewidth=charts.FRAME_WIDTH, zorder=0)
    for side, place in (("p", left / 2), ("n", right / 2)):
        axis.text(place, window[1], side, ha="center", va="top", color=edge_colour)
    bands = [PolyCollection([], antialiased=False, linewidth=0, zorder=-1) for _ in range(2)]
    for band in bands:
        axis.add_collection(band)
    conduction, = axis.plot([], [], color=edge_colour, linewidth=edge_width)
    valence, = axis.plot([], [], color=edge_colour, linewidth=edge_width)
    electrons, = axis.plot([], [], color=electron_colour, linestyle=electron_dashes)
    holes, = axis.plot([], [], color=hole_colour, linestyle=hole_dashes)
    labels = [axis.text(0, 0, name, color=colour, va="center", ha=align)
              for name, colour, align in ((r"$E_c$", edge_colour, "left"), (r"$E_v$", edge_colour, "left"),
                                          (r"$E_{Fn}$", electron_colour, "left"), (r"$E_{Fp}$", hole_colour, "right"))]

    def update(energies: np.ndarray, densities: np.ndarray) -> None:
        for band, edge, end, density, tint in zip(bands, energies[:2], window[::-1], densities,
                                                  (conduction_tint, valence_tint)):
            shares = np.clip(np.log((density[:-1] + density[1:]) / 2 / intrinsic) / np.log(1 / intrinsic), 0, 1)
            band.set_verts(np.stack([np.stack([places[:-1], edge[:-1]], -1), np.stack([places[1:], edge[1:]], -1),
                                     np.stack([places[1:], np.full(n_places - 1, end)], -1),
                                     np.stack([places[:-1], np.full(n_places - 1, end)], -1)], axis=1))
            band.set_facecolor(1 - shares[:, None] * (1 - tint))
        for line, energy in zip((conduction, valence, electrons, holes), energies):
            line.set_data(places, energy)
        margin = 0.02 * (right - left)
        for label, energy in zip(labels[:3], energies[:3]):
            label.set_position((right + margin, energy[-1]))
        labels[3].set_position((left - margin, energies[3][0]))

    return update


def bands_figure(vertices: Extensor, energies: Extensor, densities: Extensor, intrinsic: float,
                 window: tuple[float, float]) -> plt.Figure:
    """Band and quasi-Fermi `energies` (`[4] Scalar+[V]`) and carrier `densities` (`[2] Scalar+[V]`) form a still band
    diagram over `vertices` (`Point-[V]`)."""
    mv = vertices.context.multivector
    places = np.asarray((mv.x & vertices.batch()).to_array())
    with charts.style():
        figure, axis = charts.subplots(band_width_px, band_height_px)
        figure.subplots_adjust(left=0.0, right=1.0, bottom=0.02, top=0.98)
        band_panel(axis, places, window, intrinsic)(np.asarray(energies.batch().to_array()).reshape(4, -1),
                                                    np.asarray(densities.batch().to_array()).reshape(2, -1))
    return figure


def formation_animation(vertices: Extensor, bands_of: Callable[[Extensor], Extensor],
                      carriers_of: Callable[[Extensor], Extensor], intrinsic: float, window: tuple[float, float],
                      states: Iterable[Extensor]) -> Iterator[np.ndarray]:
    """Yields band-diagram frames over `vertices` (`Point-[V]`) as `states` evolve toward junction equilibrium."""
    mv = vertices.context.multivector
    places = np.asarray((mv.x & vertices.batch()).to_array())
    with charts.style():
        figure, axis = charts.subplots(band_width_px, band_height_px)
        figure.subplots_adjust(left=0.0, right=1.0, bottom=0.02, top=0.98)
        update = band_panel(axis, places, window, intrinsic)
        for state in states:
            update(np.asarray(bands_of(state).batch().to_array()).reshape(4, -1),
                   np.asarray(carriers_of(state).batch().to_array()).reshape(2, -1))
            yield capture(figure)
        plt.close(figure)


def sweep_animation(vertices: Extensor, bands_of: Callable[[Extensor], Extensor],
                  carriers_of: Callable[[Extensor], Extensor], intrinsic: float,
                  terminal_of: Callable[[Extensor], tuple[Extensor, Extensor]], window: tuple[float, float],
                  voltages: tuple[float, float], currents: tuple[float, float], volt: float, colour: str,
                  reference_sweeps: list[list[Extensor]], states: Iterable[Extensor]) -> Iterator[np.ndarray]:
    """Yields side-by-side band-diagram and current-voltage frames across `states`, drawing any `reference_sweeps`
    faintly beneath the active trace."""
    mv = vertices.context.multivector
    places = np.asarray((mv.x & vertices.batch()).to_array())
    with charts.style():
        figure, (band_axis, curve_axis) = charts.subplots(
            band_width_px + curve_width_px, band_height_px, ncols=2,
            gridspec_kw=dict(width_ratios=(band_width_px, curve_width_px)))
        figure.subplots_adjust(left=0.0, right=0.97, bottom=0.1, top=0.92, wspace=0.08)
        update = band_panel(band_axis, places, window, intrinsic)
        room = sweep_room * (voltages[1] - voltages[0])
        curve_axis.set(xlim=(voltages[0] - room, voltages[1] + room), ylim=currents, yticks=[])
        ticks = np.arange(np.ceil(voltages[0] / volt / tick_volts), np.floor(voltages[1] / volt / tick_volts) + 1)
        ticks = ticks[ticks != 0] * tick_volts
        curve_axis.set_xticks(ticks * volt, [f"{tick:.1f}" for tick in ticks])
        curve_axis.spines[["top", "right"]].set_visible(False)
        curve_axis.spines["bottom"].set_position(("data", 0.0))
        curve_axis.spines["left"].set_position(("data", 0.0))
        curve_axis.annotate("V", (1, 0), xycoords=("axes fraction", "data"), xytext=(0, 4),
                            textcoords="offset pixels", ha="right", va="bottom")
        curve_axis.annotate("I", (0, 1), xycoords=("data", "axes fraction"), xytext=(5, 0),
                            textcoords="offset pixels", ha="left", va="top")
        for prior_sweep in reference_sweeps:
            curve = [[float(reading.to_array()) for reading in terminal_of(state)] for state in prior_sweep]
            curve_axis.plot(*np.transpose(curve), color=dark_colour, alpha=0.35)
        trace, = curve_axis.plot([], [], color=colour)
        dot, = curve_axis.plot([], [], "o", color=colour)
        trace_points = []
        for state in states:
            update(np.asarray(bands_of(state).batch().to_array()).reshape(4, -1),
                   np.asarray(carriers_of(state).batch().to_array()).reshape(2, -1))
            voltage, current = terminal_of(state)
            trace_points.append((float(voltage.to_array()), float(current.to_array())))
            trace.set_data(*np.transpose(trace_points))
            dot.set_data([trace_points[-1][0]], [trace_points[-1][1]])
            yield capture(figure)
        plt.close(figure)


# --- MOSFET cross-section -------------------------------------------------------------
silicon_colour, oxide_colour, brass = (np.array(to_rgb(colour)) for colour in ("#47443b", "#375d56", "#80704b"))
positive, negative = np.array(to_rgb("#ff5730")), np.array(to_rgb("#1fa8ff"))
curve_colours = ("#9ecae1", "#4292c6", "#08306b")
dot_colour, drain_tick_volts, drain_room = "#2b2f33", 0.5, 0.04
section_width_px, section_height_px, outputs_width_px = 522, 444, 238
Readings = Callable[[Extensor], tuple[Extensor, Extensor, Extensor, Extensor, Extensor]]


def charge_colours(base: np.ndarray, charge: np.ndarray, scale: float) -> np.ndarray:
    """Neutral material colours give way to orange and blue with increasing positive and negative charge."""
    strength = np.arcsinh(np.abs(charge) / scale)
    saturation = (1 - np.exp(-0.88 * strength))[:, None]
    ink = np.where(charge[:, None] > 0, positive, negative)
    return base + saturation * (ink - base)


def section_axes(axis: plt.Axes, vertices: Extensor) -> tuple[Camera, Extensor, np.ndarray]:
    """The section magnifies depths close to the oxide. The same change of scale applies to field directions."""
    mv = vertices.context.multivector
    points = vertices.batch()
    x, y = (stack((mv.x, mv.y)) & points[:, None]).to_array().T
    height = 4.7 * np.arcsinh(y) + 0.4 * y
    stretch = 4.7 / np.sqrt(1 + y ** 2) + 0.4
    section = points + (height - y) * mv.y.dual()                             # [V] Point-
    axis.set(xlim=(x.min(), x.max()), ylim=(height.min() - 1.65, height.max() + 2.4))
    axis.set_axis_off()
    return panel(axis, mv.x, mv.y, mv.w), section, stretch


def contact_layers(topology: Simplicial, vertices: Extensor, points: Extensor, contacts: list[np.ndarray],
                   plugs: np.ndarray, camera: Camera) -> Callable[[np.ndarray, np.ndarray], list]:
    """Brass extends from the contact edges. Each edge carries its share of the charge at both ends."""
    mv = points.context.multivector
    V, E, F = topology.n_elements
    source, drain, body, gate = contacts
    height = (mv.y & points).to_array()
    top = topology.border
    terminal = np.full(V, -1)
    for index, contact in enumerate(contacts):
        terminal[contact] = index
    ends = terminal[top.elements[1]]
    rim = top.subset((ends[:, 0] == ends[:, 1]) & (ends[:, 0] >= 0)
                     & np.isin(height[top.elements[1]], [height.min(), height.max()]).all(axis=1), 1)
    reach = np.where(height == height.min(), -1.65, 2.4)
    pads = rim.product(Simplicial.chains([2]))
    pad_points = stack((points, points + reach * mv.y.dual()), axis=1).reshape(-1)
    metal = topology.subset(plugs, 2)

    # A vertex on the rim belongs to half of each incident interface edge, measured before magnification.
    border = topology.subset(~plugs, 2).border
    ends = terminal[border.elements[1]]
    skin = border.subset((ends[:, 0] == ends[:, 1]) & (ends[:, 0] >= 0), 1)
    corners = skin.incidence[1, 0] * vertices                                 # [2] Point-[E_skin]
    lengths = (corners[1] - corners[0]).antinorm()                            # Scalar+[E_skin]
    widths = (skin.incidence[1, 0].mean(axis=0).adjugate() * lengths).batch().to_array()
    edges = skin.elements[1]
    normal = np.where(np.isin(np.arange(V), body), -1, 1)
    across = np.where(np.isin(np.arange(V), source), -1, 1)
    vertical = np.ptp(height[edges], axis=1) > 0
    ribbons = []
    for selection, offset in ((vertical, mv.x.dual() * across), (~vertical, mv.y.dual() * normal)):
        strip = skin.subset(selection, 1).product(Simplicial.chains([3]))
        strip_points = stack((points, points + offset * (2.5 * camera.pixel), points + offset * (5 * camera.pixel)),
                             axis=1).reshape(-1)
        ribbons.append((strip_points, strip))

    def layers(potential: np.ndarray, reaction: np.ndarray) -> list:
        bias = np.zeros(V)
        bias[drain] = potential[drain].mean() - potential[source].mean()
        bias[gate] = potential[gate].mean() - potential[body].mean()
        colours = brass + 0.2 * (bias / 100)[:, None]
        density = np.divide(reaction, widths, out=np.zeros(V), where=widths > 0)
        charged = charge_colours(colours, density, 3.0)
        gradient = np.stack((charged, charged, colours), axis=1).reshape(-1, 3)
        return [contours.picture(points, metal, potential, colours, camera),
                contours.picture(pad_points, pads, np.zeros(len(pad_points)), np.repeat(colours, 2, axis=0), camera),
                *(contours.picture(sites, strip, np.zeros(len(sites)), gradient, camera) for sites, strip in ribbons)]

    return layers


def field_streaks(topology: Simplicial, regions: tuple[np.ndarray, ...], points: Extensor, stretch: np.ndarray,
                  camera: Camera, colour: np.ndarray, scale: float, length: float, grain: float,
                  opacity: float) -> Callable[[Extensor], np.ndarray]:
    """Separate copies of the interface vertices let the normal field jump between silicon and oxide."""
    mv = points.context.multivector
    V, E, F = topology.n_elements
    faces = np.concatenate([np.flatnonzero(region) for region in regions])
    triangles = np.concatenate([topology.elements[2][region] + index * V for index, region in enumerate(regions)])
    sites = concatenate([points] * len(regions))
    patch = Simplicial(len(sites), triangles)
    gather = patch.incidence[2, 0].sum(axis=0).adjugate() * topology.reading(faces, 2)
    counts = np.maximum(1, np.bincount(triangles.ravel(), minlength=len(sites)))
    planes = stack((mv.x, mv.y))
    extension = mv.y.dual() * np.tile(stretch - 1, len(regions))

    def streaks(field: Extensor) -> np.ndarray:
        directions = (gather * field).batch() / counts                         # [V_patch] Point-
        components = planes & directions[:, None]                             # [V_patch, 2] Scalar+
        strength = np.linalg.norm(components.to_array(), axis=1)
        projected = directions + extension * components[:, 1]
        size = np.linalg.norm((planes & projected[:, None]).to_array(), axis=1)
        amplitude = strength / (strength + scale)
        field_ink = flow.layer(sites, patch, projected * (amplitude / np.maximum(size, 1e-12)), camera,
                               reference_speed=1, colour=colour, length=length, grain_pixels=grain,
                               speck_pixels=1.2, ink_opacity=opacity)
        # In field-free regions even the stationary seeds disappear.
        fade = np.repeat((strength / (strength + 0.15 * scale))[:, None], 3, axis=1)
        mask = contours.picture(sites, patch, strength, fade, camera)
        weight, = drawing.drawn([mask], drawing.LAID_OVER, samples_per_side())
        field_ink[..., 3] *= weight[..., 0]
        return field_ink

    return streaks


def white_composite(picture: np.ndarray) -> np.ndarray:
    """Premultiplied RGBA `picture` (`[..., 4]`) composites over a white background (`[..., 3]`)."""
    return np.clip(picture[..., :3] + (1 - picture[..., 3:]), 0, 1)


def regions(topology: Simplicial, semiconductor: Extensor, contacts: list[np.ndarray]) -> tuple[np.ndarray, ...]:
    """Silicon, insulating oxide and metal plugs partition the cross-section."""
    silicon = semiconductor.batch().to_array() > 0
    plugs = ~silicon & np.isin(topology.elements[2], np.concatenate(contacts[:2])).all(axis=1)
    return silicon, ~silicon & ~plugs, plugs


@charts.style()
def section_figure(topology: Simplicial, vertices: Extensor, semiconductor: Extensor, dopants: Extensor,
                   contacts: list[np.ndarray], full: np.ndarray) -> Figure:
    """The two donor wells stand out against the acceptor-doped silicon under the metal contacts."""
    V, E, F = topology.n_elements
    mv = vertices.context.multivector
    doping = (mv.t & dopants).batch().to_array()                              # [V]
    figure, axis = charts.subplots(section_width_px, section_height_px)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    camera, points, _ = section_axes(axis, vertices)
    silicon, oxide, plugs = regions(topology, semiconductor, contacts)
    metal = contact_layers(topology, vertices, points, contacts, plugs, camera)
    tint = silicon_colour + 0.28 * np.clip(doping[:, None] / full[0], 0, 1)
    layers = [contours.picture(points, topology.subset(silicon, 2), doping, tint, camera),
              contours.picture(points, topology.subset(oxide, 2), doping, oxide_colour, camera)]
    picture = drawing.composited(layers + metal(np.zeros(V), np.zeros(V)))
    pinned(axis, picture[..., :3] * picture[..., 3:] + oxide_colour * (1 - picture[..., 3:]), camera.extent)
    return figure


def outputs_axes(axis: plt.Axes, largest_drain: float, current_window: tuple[float, float], volt: float) -> None:
    """Configures `axis` for MOSFET drain current against drain voltage labelled in volts."""
    axis.set(xlim=(0, (1 + drain_room) * largest_drain), ylim=current_window, yticks=[])
    ticks = np.arange(drain_tick_volts, largest_drain / volt, drain_tick_volts)
    axis.set_xticks(ticks * volt, [f"{tick:.1f}" for tick in ticks])
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines["bottom"].set_position(("data", 0.0))
    axis.annotate(r"$V_D$", (1, 0), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset pixels",
                  ha="right", va="bottom")
    axis.annotate(r"$I_D$", (0, 1), xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset pixels",
                  ha="left", va="top")


def transistor_panel(topology: Simplicial, vertices: Extensor, semiconductor: Extensor, contacts: list[np.ndarray],
                     readings: Readings, volt: float) -> tuple[Figure, plt.Axes, Callable]:
    """The device and chart share a fixed view through a sweep or a gate transient."""
    figure, (axis, chart) = charts.subplots(section_width_px + outputs_width_px + 40, section_height_px, ncols=2,
                                           gridspec_kw=dict(width_ratios=(section_width_px, outputs_width_px)))
    figure.subplots_adjust(left=0, right=0.97, bottom=0, top=1, wspace=0.13)
    left, _, width, _ = chart.get_position().bounds
    chart.set_position((left, 0.13, width, 0.76))
    camera, points, stretch = section_axes(axis, vertices)
    image = pinned(axis, np.ones(camera.shape + (3,)), camera.extent)
    silicon, oxide, plugs = regions(topology, semiconductor, contacts)
    body, glass = topology.subset(silicon, 2), topology.subset(oxide, 2)
    metal = contact_layers(topology, vertices, points, contacts, plugs, camera)
    gold = np.array(to_rgb("#ffdf92"))
    field = field_streaks(topology, (silicon, oxide), points, stretch, camera, gold, 2.0, 126, 14, 0.45)
    current = field_streaks(topology, (silicon,), points, stretch, camera, np.ones(3), 0.95, 48, 7.5, 0.94)
    time = -points.context.multivector.t.dual()
    levels = contours.Lines(0.25 * volt, 0.125 * volt, np.array([0.85, 0.93, 1, 0.45]), 1.8)

    def update(state: Extensor) -> tuple[Extensor, Extensor]:
        charge, reaction, electric, density, conduction = readings(state)
        potential = (state & time).batch().to_array()
        potential = potential - potential[contacts[2]].mean()
        colours = charge_colours(silicon_colour, charge.batch().to_array(), 2.2)
        layers = [contours.picture(points, body, potential, colours, camera, lines=(levels,)),
                  contours.picture(points, glass, potential, oxide_colour, camera, lines=(levels,)),
                  field(electric), current(density)]
        picture = drawing.composited(layers + metal(potential, reaction.batch().to_array()))
        image.set_data(picture[..., :3] * picture[..., 3:] + oxide_colour * (1 - picture[..., 3:]))
        return reaction, conduction

    return figure, chart, update


def charging_animation(topology: Simplicial, vertices: Extensor, semiconductor: Extensor, contacts: list[np.ndarray],
                       readings: Readings, currents: Callable[[Extensor, Extensor, Extensor], tuple[Extensor, Extensor]],
                       initial: Extensor, n_steps: int, dt: float, volt: float,
                       states: Iterable[Extensor]) -> Iterator[np.ndarray]:
    """Gate and drain currents share a scale as the channel opens at fixed drain voltage."""
    with charts.style():
        figure, axis, update = transistor_panel(topology, vertices, semiconductor, contacts, readings, volt)
        axis.set(xlim=(0, dt * n_steps), ylim=(-2, 8.5), yticks=[0], xlabel="Time (Debye diffusion times)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.axhline(0, color="#a6adb0", linewidth=1)
        axis.set_xticks(np.arange(0, n_steps * dt, 100))
        traces = [axis.plot([], [], color=colour, label=label)[0]
                  for colour, label in (("#b68723", r"$I_G$"), ("#173f59", r"$I_D$"))]
        axis.legend(frameon=False, loc="upper left", ncol=2)
        previous = readings(initial)[1]
        history = []
        for state in states:
            reaction, conduction = update(state)
            history.append([float(value.to_array()) for value in currents(previous, reaction, conduction)])
            previous = reaction
            for line, values in zip(traces, np.array(history).T):
                line.set_data(dt * np.arange(1, len(values) + 1), values)
            yield capture(figure)
        plt.close(figure)


def transistor_animation(topology: Simplicial, vertices: Extensor, semiconductor: Extensor, contacts: list[np.ndarray],
                         readings: Readings, drains: np.ndarray, curves: np.ndarray, largest_drain: float,
                         current_window: tuple[float, float], volt: float,
                         states: Iterable[Extensor]) -> Iterator[np.ndarray]:
    """The current through the cross-section traces a drain characteristic at each gate voltage."""
    with charts.style():
        figure, axis, update = transistor_panel(topology, vertices, semiconductor, contacts, readings, volt)
        outputs_axes(axis, largest_drain, current_window, volt)
        traces = [axis.plot([], [], color=colour)[0] for colour in curve_colours]
        dot, = axis.plot([], [], "o", color=dot_colour)
        currents = []
        for state in states:
            _, current = update(state)
            currents.append(float(current.to_array()))
            n = len(currents)
            for curve, trace in enumerate(traces):
                active = curves[:n] == curve
                trace.set_data(drains[:n][active], np.asarray(currents)[active])
            dot.set_data(drains[n - 1:n], currents[-1:])
            yield capture(figure)
        plt.close(figure)


# --- solar cell -----------------------------------------------------------------------
metal_colour = np.array(to_rgb("#3b4a57"))
light_tint = np.array(to_rgb("#f2c14e"))
top_tint, back_tint, layer_cover = np.array(to_rgb("#d99a9a")), np.array(to_rgb("#7fa7d1")), 0.4
streak_colour, streak_ink, cell_streak_length = np.array(to_rgb("#1d2228")), 0.45, 50.0
finger_stroke, back_stroke, finger_room = 6.0, 3.0, 0.05
window_width_px, window_half_width, spreading_room = 400, 160.0, 1.08
cell_chart_px, period_width_px = 240, 400
cell_tick_volts = 0.2
power_size, spacing_margin, chart_margin = (320, 220), 1.08, 1.12


def period_copies(vertices: Extensor, finger_spacing: float, middle: float, half_width: float) -> list[Extensor]:
    """Integer multiples of `finger_spacing` shift `vertices` (`Point-[V]`) horizontally to tile `[-half_width, half_width]`
    around `middle`."""
    mv = vertices.context.multivector
    first = int(np.floor((middle - half_width) / finger_spacing))
    last = int(np.ceil((middle + half_width) / finger_spacing)) - 1
    return [vertices + (copy * finger_spacing - middle) * mv.x.dual() for copy in range(first, last + 1)]


def window_axes(axis: plt.Axes, vertices: Extensor, left: float, right: float) -> Camera:
    """Frames `axis` from `left` to `right` across the full depth of `vertices` (`Point-[V]`) and returns a planar
    camera weighed by `w`."""
    mv = vertices.context.multivector
    y_coords = (mv.y & vertices.batch()).to_array()
    room = finger_room * (y_coords.max() - y_coords.min())
    axis.set(xlim=(left, right), ylim=(y_coords.min() - room, y_coords.max() + room))
    axis.set_aspect("equal")
    axis.set_axis_off()
    return panel(axis, mv.x, mv.y, mv.w)


def vertex_averages(topology: Simplicial, values: Extensor) -> Extensor:
    """Incident-triangle sums divided by valence average simplex `values` (`...[F]`) onto vertices (`...[V]`)."""
    V, E, F = topology.n_elements
    mv = values.context.multivector
    vertex_incidence = topology.incidence[-1, 0].sum(axis=0).adjugate()       # Scalar+[V <- F]
    counts = vertex_incidence * mv.scalar(np.ones((F, 1))).field()            # Scalar+[V]
    return (vertex_incidence * values) / counts


def scaled_flow(flow_field: Extensor, reference_flow: float) -> Extensor:
    """Square-root scaling of spatial norm relative to `reference_flow` compresses `flow_field` (`Point-[V]`) so both
    base diffusion and emitter sheet flow remain legible."""
    mv = flow_field.context.multivector
    points = flow_field.batch()
    V = len(points)
    planes = stack((mv.x, mv.y))                                              # [2] Plane+
    readings = planes & points[..., None]                                     # [V, 2] Scalar+
    spatial = (readings * planes.dual()).sum(axis=-1)                         # [V] Point-
    sizes = spatial.antinorm().to_array().reshape(-1)                         # [V]
    scales = np.sqrt(reference_flow / np.maximum(sizes, 1e-12 * reference_flow))   # [V]
    return mv.scalar(scales[:, None]).field() * flow_field


def cell_tints(topology: Simplicial, vertices: Extensor, dopants: Extensor, generation: Extensor,
               full_generation: float, camera: Camera) -> list:
    """Renders optical generation shading (`Scalar+[V]`) together with translucent emitter and back-surface doping
    bands (`Point-[V]`)."""
    V, E, F = topology.n_elements
    mv = vertices.context.multivector
    points = vertices.batch()
    shares = np.clip(generation.batch().to_array().reshape(-1) / full_generation, 0, 1)   # [V]
    colours = 1 - shares[:, None] * (1 - light_tint)                          # [V, 3]
    doping = (mv.t & dopants).batch().to_array().reshape(-1)                  # [V]
    layers = contours.Bands(-2.0, 2.0, np.array([np.append(top_tint, layer_cover), np.zeros(4),
                                                 np.append(back_tint, layer_cover)]))
    return [contours.picture(points, topology, np.zeros(V), colours, camera),
            contours.picture(points, topology, doping, np.zeros(3), camera, bands=(layers,), opacity=0.0)]


def cell_metal(topology: Simplicial, vertices: Extensor, contacts: list[np.ndarray], camera: Camera) -> list:
    """Renders the front contact fingers resting on the top surface and the back metal contact along the bottom."""
    mv = vertices.context.multivector
    points = vertices.batch()
    finger, back = contacts
    border = topology.border
    finger_edges, back_edges = (border.subset(np.isin(border.elements[-1], contact).all(axis=-1), -1)
                                for contact in (finger, back))
    finger_points = points + (finger_stroke / 2) * camera.pixel * mv.y.dual()
    return [simplices.strokes(finger_points, finger_edges, metal_colour, finger_stroke, camera, cap=simplices.Cap.BUTT),
            simplices.strokes(points, back_edges, metal_colour, back_stroke, camera)]


def streaks(topology: Simplicial, vertices: Extensor, holes: Extensor, reference_flow: float,
            camera: Camera) -> np.ndarray:
    """Renders premultiplied RGBA flow streaks (`[..., 4]`) from triangle hole flows (`Point-[F]`) over `vertices`
    (`Point-[V]`)."""
    field = scaled_flow(vertex_averages(topology, holes), reference_flow).batch()
    return flow.layer(vertices.batch(), topology, field, camera, reference_flow, streak_colour,
                      length=cell_streak_length) * np.array([1, 1, 1, streak_ink])


def window_picture(topology: Simplicial, vertices: Extensor, dopants: Extensor, contacts: list[np.ndarray],
                   generation: Extensor, full_generation: float, holes: Extensor, reference_flow: float,
                   finger_spacing: float, half_width: float, camera: Camera) -> np.ndarray:
    """Composites tiled solar-cell periods, hole flow streaks (`Point-[F]`), and metal contacts across a window of
    `half_width` around the gap midpoint."""
    tiles = period_copies(vertices, finger_spacing, finger_spacing / 2, half_width)
    tint_layers = [layer for tile in tiles
                   for layer in cell_tints(topology, tile, dopants, generation, full_generation, camera)]
    flow_layers = [streaks(topology, tile, holes, reference_flow, camera) for tile in tiles]
    metal_layers = [layer for tile in tiles for layer in cell_metal(topology, tile, contacts, camera)]
    return white_composite(drawing.composited(tint_layers + flow_layers + metal_layers))


@charts.style()
def cell_figure(topology: Simplicial, vertices: Extensor, dopants: Extensor, contacts: list[np.ndarray],
                generation: Extensor, finger_spacing: float) -> Figure:
    """Tiled periods at `finger_spacing` show the solar-cell geometry, doping bands, and optical `generation` profile
    (`Scalar+[V]`)."""
    mv = vertices.context.multivector
    y_coords = (mv.y & vertices.batch()).to_array()
    height_px = round(window_width_px * (1 + 2 * finger_room) * np.ptp(y_coords) / (2 * window_half_width))
    figure, axis = charts.subplots(window_width_px, height_px)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    camera = window_axes(axis, vertices, -window_half_width, window_half_width)
    full_generation = float(generation.batch().to_array().max())
    tiles = period_copies(vertices, finger_spacing, finger_spacing / 2, window_half_width)
    layers = [layer for tile in tiles
              for layer in cell_tints(topology, tile, dopants, generation, full_generation, camera)
              + cell_metal(topology, tile, contacts, camera)]
    pinned(axis, white_composite(drawing.composited(layers)), (*axis.get_xlim(), *axis.get_ylim()))
    return figure


@charts.style()
def period_figure(topology: Simplicial, vertices: Extensor, dopants: Extensor, contacts: list[np.ndarray],
                  generation: Extensor, holes: Extensor, reference_flow: float, finger_spacing: float) -> Figure:
    """One full solar-cell period centred on a front finger shows optical `generation` (`Scalar+[V]`), doping bands,
    and hole flow streaks (`Point-[F]`)."""
    mv = vertices.context.multivector
    y_coords = (mv.y & vertices.batch()).to_array()
    half = finger_spacing / 2
    height_px = round(period_width_px * (1 + 2 * finger_room) * np.ptp(y_coords) / finger_spacing)
    figure, axis = charts.subplots(period_width_px, height_px)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    camera = window_axes(axis, vertices, -half, half)
    full_generation = float(generation.batch().to_array().max())
    tiles = period_copies(vertices, finger_spacing, 0.0, half)
    picture = drawing.composited(
        [layer for tile in tiles for layer in cell_tints(topology, tile, dopants, generation, full_generation, camera)]
        + [streaks(topology, tile, holes, reference_flow, camera) for tile in tiles]
        + [layer for tile in tiles for layer in cell_metal(topology, tile, contacts, camera)])
    pinned(axis, white_composite(picture), (*axis.get_xlim(), *axis.get_ylim()))
    return figure


def window_layout(vertices: Extensor, half_width: float) -> tuple[plt.Figure, Camera, plt.Axes, plt.Axes]:
    """Two-panel layout pairs a solar-cell cross-section window of `half_width` with a companion chart."""
    mv = vertices.context.multivector
    y_coords = (mv.y & vertices.batch()).to_array()
    width_px = window_width_px + cell_chart_px
    figure, (cell_axis, chart_axis) = charts.subplots(width_px, window_width_px, ncols=2,
                                                      gridspec_kw=dict(width_ratios=(window_width_px, cell_chart_px)))
    figure.subplots_adjust(left=0.0, right=0.97, bottom=0.1, top=0.95, wspace=0.08)
    box = cell_axis.get_position()
    height_px = round(width_px * box.width * (1 + 2 * finger_room) * np.ptp(y_coords) / (2 * half_width) / box.height)
    figure.set_size_inches(width_px / charts.DPI, height_px / charts.DPI)
    return figure, window_axes(cell_axis, vertices, -half_width, half_width), cell_axis, chart_axis


def current_axes(axis: plt.Axes, voltage_window: tuple[float, float], current_window: tuple[float, float],
                 volt: float) -> None:
    """Configures `axis` for delivered solar-cell current against terminal voltage labelled in volts."""
    axis.set(xlim=voltage_window, ylim=current_window, yticks=[])
    ticks = np.arange(cell_tick_volts, voltage_window[1] / volt, cell_tick_volts)
    axis.set_xticks(ticks * volt, [f"{tick:.1f}" for tick in ticks])
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines["bottom"].set_position(("data", 0.0))
    axis.spines["left"].set_position(("data", 0.0))
    axis.annotate("V", (1, 0), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset pixels",
                  ha="right", va="bottom")
    axis.annotate("I", (0, 1), xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset pixels",
                  ha="left", va="top")


def spacing_axes(axis: plt.Axes, finger_spacings: np.ndarray, power_window: tuple[float, float]) -> None:
    """Configures `axis` for delivered power against logarithmic `finger_spacings`."""
    axis.set(xscale="log", xlim=(finger_spacings[0] / spacing_margin, finger_spacings[-1] * spacing_margin),
             ylim=power_window)
    axis.set_xticks([], minor=False)
    axis.set_xticks([], minor=True)
    axis.set_yticks([])
    axis.spines[["top", "right"]].set_visible(False)
    axis.annotate("spacing", (1, 0), xycoords="axes fraction", xytext=(0, 4), textcoords="offset pixels",
                  ha="right", va="bottom")
    axis.annotate("power", (0, 1), xycoords="axes fraction", xytext=(5, 0), textcoords="offset pixels",
                  ha="left", va="top")


def lighting_animation(topology: Simplicial, vertices: Extensor, dopants: Extensor, contacts: list[np.ndarray],
                     generation: Extensor, holes_of: Callable[[Extensor], Extensor],
                     terminal_of: Callable[[Extensor], tuple[Extensor, Extensor]], reference_flow: float,
                     finger_spacing: float, highest_bias: float, full_current: Extensor, volt: float,
                     shares: np.ndarray, states: Iterable[Extensor]) -> Iterator[np.ndarray]:
    """Yields side-by-side solar-cell cross-section and I-V curve frames as illumination `shares` (`[n_frames]`) turn
    on and forward bias rises toward open circuit."""
    full_generation = float(generation.batch().to_array().max())
    largest = float(full_current.to_array())
    with charts.style():
        figure, camera, cell_axis, curve_axis = window_layout(vertices, window_half_width)
        current_axes(curve_axis, (0.0, chart_margin * highest_bias), ((1 - chart_margin) * largest,
                                                                      chart_margin * largest), volt)
        trace, = curve_axis.plot([], [], color=lit_colour)
        dot, = curve_axis.plot([], [], "o", color=dot_colour, clip_on=False)
        image = pinned(cell_axis, np.ones(camera.shape + (3,)), (*cell_axis.get_xlim(), *cell_axis.get_ylim()))
        readings = []
        for share, potentials in zip(shares, states):
            image.set_data(window_picture(topology, vertices, dopants, contacts, share * generation, full_generation,
                                          holes_of(potentials), reference_flow, finger_spacing, window_half_width,
                                          camera))
            readings.append([float(reading.to_array()) for reading in terminal_of(potentials)])
            trace.set_data(*np.transpose(readings))
            dot.set_data([readings[-1][0]], [readings[-1][1]])
            yield capture(figure)
        plt.close(figure)


def finger_sweep_animation(topology: Simplicial, dopants: Extensor, contacts: list[np.ndarray], generation: Extensor,
                         holes_of: Callable[[Extensor, Extensor], Extensor],
                         power_of: Callable[[float, Extensor, Extensor], Extensor], reference_flow: float,
                         finger_spacings: np.ndarray, full_power: Extensor,
                         states: Iterable[tuple[Extensor, Extensor]]) -> Iterator[np.ndarray]:
    """Yields side-by-side solar-cell cross-section and delivered-power frames as `finger_spacings` (`[n_spacings]`)
    widen across `states`, marking the running maximum power with an open ring."""
    full_generation = float(generation.batch().to_array().max())
    iterator = iter(states)
    first = next(iterator)
    half_width = spreading_room * finger_spacings[-1] / 2
    with charts.style():
        figure, camera, cell_axis, power_axis = window_layout(first[0], half_width)
        spacing_axes(power_axis, finger_spacings, (0.0, chart_margin * float(full_power.to_array())))
        trace, = power_axis.plot([], [], color=lit_colour)
        best, = power_axis.plot([], [], "o", color=dot_colour, fillstyle="none")
        dot, = power_axis.plot([], [], "o", color=dot_colour)
        image = pinned(cell_axis, np.ones(camera.shape + (3,)), (*cell_axis.get_xlim(), *cell_axis.get_ylim()))
        powers = []
        for finger_spacing, (vertices, potentials) in zip(finger_spacings, chain([first], iterator)):
            image.set_data(window_picture(topology, vertices, dopants, contacts, generation, full_generation,
                                          holes_of(vertices, potentials), reference_flow, finger_spacing, half_width,
                                          camera))
            powers.append(float(power_of(finger_spacing, vertices, potentials).to_array()))
            trace.set_data(finger_spacings[:len(powers)], powers)
            most = int(np.argmax(powers))
            best.set_data([finger_spacings[most]], [powers[most]])
            dot.set_data([finger_spacing], [powers[-1]])
            yield capture(figure)
        plt.close(figure)


@charts.style()
def power_figure(finger_spacings: np.ndarray, powers: Extensor) -> Figure:
    """Delivered power per unit surface length (`[n_spacings] Scalar+`) against logarithmic `finger_spacings`
    (`[n_spacings]`) highlights the optimal spacing with an open ring."""
    n_spacings = len(finger_spacings)
    figure, axis = charts.subplots(*power_size)
    power_values = powers.to_array().reshape(n_spacings)                      # [n_spacings]
    axis.plot(finger_spacings, power_values, color=lit_colour)
    best = power_values.argmax()
    axis.plot([finger_spacings[best]], [power_values[best]], "o", color=dot_colour, fillstyle="none")
    spacing_axes(axis, finger_spacings, (0.0, chart_margin * power_values.max()))
    figure.tight_layout(pad=0.4)
    return figure
