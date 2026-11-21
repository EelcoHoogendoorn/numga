"""Drawing for low-Reynolds-number swimming in PGA2D: the Purcell swimmer and its surrounding Stokes
flow field beside the reciprocal flapper and their paths in hinge-angle space."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from numga import concatenate, dim, stack
from examples.util import charts
from numga.topology import Topology
from numga.render import Camera, drawing, flow as ink, simplices
from examples.util.panels import overlay, panel
from examples.util.animation import capture
from examples.fluids.stokes_swimmer import core

purcell_colour = "#1d3557"
scallop_colour = "#c84b31"
trail_colour = "#e63946"
flow_colour = "#94a3b8"
cross_colour, label_colour = "#cbd5e1", "0.4"
# The margin around the strokes in hinge-angle space, as a share of their extent, across and up: up, the room for the
# name running down the line.
hinge_margin, hinge_room = 0.12, 0.5
# Half the height of the water each animated panel shows, and how far it reaches past the swimmer's track and the
# origin either way.
water_half_height = core.mv.scalar(1.55, unit=dim.length)
water_margin = core.mv.scalar(2.3, unit=dim.length)
# The swimmer's sizes in points, drawn at each figure's pixels a point: its chain's width, its beads' radius and their
# white rims, its hinges' radius and their coloured rims; the trail's width.
chain_width, bead_radius, bead_rim, hinge_radius, hinge_rim = 2.6, 3.25, 0.6, 2.55, 1.4
summary_trail_width, animation_trail_width = charts.points(charts.LINE_PX), 1.6


def rgb(colour: str) -> np.ndarray:
    """A named colour's red, green and blue."""
    return np.array(to_rgb(colour))


def _cross(ax, across: str, up: str) -> None:
    """A faint cross through the origin with no scales, its lines named at their ends, each along itself,
    the line across named just past its end."""
    ax.axhline(0.0, color=cross_colour, linewidth=charts.FRAME_WIDTH, zorder=0)
    ax.axvline(0.0, color=cross_colour, linewidth=charts.FRAME_WIDTH, zorder=0)
    ax.text(1, 0, f" {across}", transform=ax.get_yaxis_transform(), ha="left", va="center", color=label_colour)
    ax.text(0, 1, f"{up} ", transform=ax.get_xaxis_transform(), ha="right", va="bottom", color=label_colour,
            rotation=90, rotation_mode="anchor")
    ax.set_axis_off()


def _zero_axes(ax, across: str, up: str) -> None:
    """Axes of a quantity through its zero and the parameter's, named at their ends, each along itself, without tick
    marks or numbers, the axis across named just past its end."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_position(("data", 0))
    ax.set(xticks=[], yticks=[])
    ax.text(1, 0, f" {across}", transform=ax.get_yaxis_transform(), ha="left", va="center", color=label_colour)
    ax.text(0, 1, f"{up} ", transform=ax.get_xaxis_transform(), ha="right", va="bottom", color=label_colour,
            rotation=90, rotation_mode="anchor")


def _links(beads: core.Point) -> tuple[core.Point, core.Point]:
    """The three-link body through its nine beads: the chain through the beads and the hinges, and the two
    hinges."""
    # Left arm (beads 0, 1, 2), centre bar (beads 3, 4, 5), right arm (beads 6, 7, 8); each hinge half a bead's
    # spacing beyond the end of the centre bar.
    left_hinge = 1.5 * beads[3:4] - 0.5 * beads[4:5]                             # [1] Point-
    right_hinge = 1.5 * beads[5:6] - 0.5 * beads[4:5]                            # [1] Point-
    chain = concatenate([beads[0:3], left_hinge, beads[3:6], right_hinge, beads[6:9]])   # [11] Point-
    return chain, concatenate([left_hinge, right_hinge])


def _swimmer(beads: core.Point, colour: str, camera: Camera, pixels: float) -> list[np.ndarray]:
    """The three-link body and its nine hydrodynamic beads: the chain, the beads in white rims and the hinges,
    white in coloured rims, at `pixels` a point."""
    chain, hinges = _links(beads)
    return [simplices.strokes(chain, Topology.chains([len(chain)]), rgb(colour), chain_width * pixels, camera),
            simplices.markers(beads, np.ones(3), (bead_radius + bead_rim / 2) * pixels, camera),
            simplices.markers(beads, rgb(colour), (bead_radius - bead_rim / 2) * pixels, camera),
            simplices.markers(hinges, rgb(colour), (hinge_radius + hinge_rim / 2) * pixels, camera),
            simplices.markers(hinges, np.ones(3), (hinge_radius - hinge_rim / 2) * pixels, camera)]


def _trail(track: core.Point, width: float, camera: Camera) -> np.ndarray:
    """The trail of a swimmer's centre through its places, `width` pixels wide."""
    return simplices.strokes(track, Topology.chains([len(track)]), rgb(trail_colour), width, camera)


@charts.style()
def draw_summary(
    angles: np.ndarray,
    positions: core.Point,
    world_sites: core.Point,
    grid: core.Point,
    flow: core.Direction,
) -> plt.Figure:
    """The instantaneous Stokes flow around Purcell's swimmer with the trail of its centre, both swimmers' centres
    along x over the cycles, and the two strokes in hinge-angle space, side by side."""
    # The whole column: the surrounding flow and two trajectory plots.
    figure, (ax_flow, ax_path, ax_hinge) = charts.subplots(800, 260, ncols=3)

    mv = core.mv
    beads = world_sites.batch()                                                 # [..., 2, 9] Point-
    x_readings = (mv.x & positions).to_array()                                  # [..., 2]

    # The flow's panel spans the grid, from its first sample to its last.
    limits = stack((mv.x, mv.y))[:, None] & stack((grid[0, 0], grid[-1, -1]))    # [2, 2] Scalar+, length
    numeric_limits = limits.to_array()
    ax_flow.set(xlim=numeric_limits[0], ylim=numeric_limits[1])
    ax_flow.set_aspect("equal")
    ax_flow.set_axis_off()

    times = np.linspace(0.0, 1.0, len(x_readings))
    ax_path.plot(times, x_readings[:, 0], color=purcell_colour)
    ax_path.plot(times, x_readings[:, 1], color=scallop_colour, linestyle="--")
    _zero_axes(ax_path, "time", "$x$")

    ax_hinge.plot(angles[:, 0, 0], angles[:, 0, 1], color=purcell_colour)
    ax_hinge.plot(angles[:, 1, 0], angles[:, 1, 1], color=scallop_colour, linestyle="--")
    ax_hinge.set_aspect("equal")
    # Room above the loop for the name of the line up.
    ax_hinge.margins(x=hinge_margin, y=hinge_room)
    _cross(ax_hinge, "left hinge", "right hinge")

    figure.tight_layout()
    topology = Topology.grid(*grid.shape)
    points, directions = grid.reshape(-1), flow[0].reshape(-1)
    camera = panel(ax_flow, core.mv.x, core.mv.y, core.mv.w, xlim=limits[0], ylim=limits[1])
    projected_speed = ((camera.across & directions).squared() + (camera.up & directions).squared()).square_root()
    reference_speed = projected_speed.max()
    overlay(ax_flow, [
        ink.layer(points, topology, directions, camera, reference_speed, rgb(flow_colour)),
        _trail(positions[:, 0], summary_trail_width * charts.DPI / 72, camera),
        *_swimmer(beads[0, 0], purcell_colour, camera, charts.DPI / 72)])
    return figure


def animate_swimmers(
    positions: core.Point,
    world_sites: core.Point,
    grid: core.Point,
    flows: Iterable[core.Direction],
    every: int,
) -> Iterator[np.ndarray]:
    """The frames of both swimmers stroking in their instantaneous flows, Purcell's above and the reciprocal flapper
    below, the streaks on fixed seeds at one speed scale."""
    beads = world_sites.batch()[::every]                                        # [..., 2, 9] Point-
    # Each swimmer's centre's places, swimmer by swimmer.
    paths = stack([positions[:, swimmer] for swimmer in range(positions.shape[1])])   # [2, ...] Point-
    topology = Topology.grid(*grid.shape)
    points = grid.reshape(-1)                                                  # [...] Point-
    flows = iter(flows)
    first_flow = next(flows)
    directions = first_flow.reshape(first_flow.shape[0], -1)
    # The stretch of water the Purcell swimmer's track and the origin span along x, the margin either way.
    x_readings = core.mv.x & positions[:, 0]                                   # [...] Scalar+, length
    left_edge = (x_readings.min() - water_margin).clip(core.mv.scalar(-np.inf, unit=dim.length), -water_margin)
    right_edge = (x_readings.max() + water_margin).clip(water_margin, core.mv.scalar(np.inf, unit=dim.length))
    xlim = stack((left_edge, right_edge))                                      # [2] Scalar+, length
    ylim = stack((-water_half_height, water_half_height))                      # [2] Scalar+, length
    # As wide as the stretch of water each panel shows, at the height the two panels share.
    figure_height = 4.6
    figure_width = figure_height / 2 * float(((right_edge - left_edge) / (2 * water_half_height)).to_array())
    dpi = 55
    figure, axes = plt.subplots(2, 1, figsize=(figure_width, figure_height), dpi=dpi)
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98, hspace=0.06)
    for ax in axes:
        ax.set(xlim=xlim.to_array(), ylim=ylim.to_array(), aspect="equal")
        ax.set_axis_off()
    views = [panel(ax, core.mv.x, core.mv.y, core.mv.w, xlim=xlim, ylim=ylim) for ax in axes]
    projected_speed = ((views[0].across & directions).squared() + (views[0].up & directions).squared()).square_root()
    reference_speed = core.mv.scalar(float(np.percentile(projected_speed.to_array(), 95)), unit=projected_speed.unit)
    textures = [overlay(ax, [np.zeros(view.shape + (4,))]) for ax, view in zip(axes, views)]
    for frame, fields in enumerate(chain((first_flow,), flows)):
        directions = fields.reshape(fields.shape[0], -1)
        step_end = frame * every + 1
        for swimmer, (texture, view, field, colour) in enumerate(
                zip(textures, views, directions, (purcell_colour, scallop_colour))):
            texture.set_data(drawing.composited([
                ink.layer(points, topology, field, view, reference_speed, rgb(flow_colour)),
                _trail(paths[swimmer, :step_end], animation_trail_width * dpi / 72, view),
                *_swimmer(beads[frame, swimmer], colour, view, dpi / 72)]))
        yield capture(figure)
    plt.close(figure)
