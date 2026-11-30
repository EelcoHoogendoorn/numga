"""This module draws GPU-rendered bonding and antibonding orbital clouds over the cubical torus coloured by electric phase in `sa`, alongside the molecule's Morse energy curve against proton separation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.hydrogen_molecule import planar
from examples.util import charts
from numga import stack
from numga.chains import MultiChain
from numga.render import Camera, contours, drawing, simplices
from numga.topology import Cubical, Simplicial

mv = planar.mv
smv = planar.smv

# Per-panel pixel size, viewport share framing the molecule tightly, white gap, and proton dot styling.
n_pixels, view_share, panel_gap = 256, 0.62, 8
proton_colour = np.array([1.0, 1.0, 1.0])                                     # [3]
proton_radius = 3.0
# Phase colour wheel swing about mid-grey so opposite phases show complementary hues cleanly.
phase_swing = 0.65
# Chart dimensions and curve colours.
chart_size = (380, 250)
bonding_colour, antibonding_colour = "#1d4ed8", "#c2410c"


# --- plumbing -------------------------------------------------------------------------
def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA render (`[n_pixels, n_pixels, 4]`) to `uint8` RGB."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def bond_camera(positions: planar.SpacePoint) -> Camera:
    """An orthographic camera centres on the molecule midpoint and frames the orbitals tightly."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]    # [2, V] Scalar+
    half_span = view_share * np.minimum(-readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array())
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, np.zeros(2), half_span, n_pixels)


def orbital_frames(
    cubical: Cubical,
    positions: planar.SpacePoint,
    proton_places: planar.SpacePoint,
    states: Iterable[tuple[MultiChain, MultiChain]],
) -> Iterator[np.ndarray]:
    """Each yielded native RGB frame places the bonding orbital on the left beside the antibonding orbital on the right, using brightness for vertex-lifted probability density, hue for local phase in `sa`, and white dots for the two protons."""
    V, _, _ = cubical.n_elements
    display_topology = Simplicial.grid(cubical.shape)
    camera = bond_camera(positions)
    points = positions.batch()
    protons_draw = simplices.markers(proton_places, proton_colour, proton_radius, camera)
    spacer = np.full((n_pixels, panel_gap, 3), 255, dtype=np.uint8)
    # Three unit phase references a third of a turn apart in `sa` map local phase directly onto RGB.
    channels = (mv.sa * (2.0 * np.pi / 3.0 * np.arange(3))).exp() * planar.at_rest  # [3] Electron+
    exposure = None
    for pair in states:
        densities = [np.asarray(planar.vertex_densities(cubical, electron).batch().to_array()) for electron in pair]
        if exposure is None:
            exposure = max(float(max(d.max() for d in densities)), 1e-12)
        panels = []
        for electron, density in zip(pair, densities):
            vertex_state = electron[0].batch()                                # [V] Electron+
            vertex_norm = np.sqrt(
                np.maximum(np.asarray((planar.electron_metric(vertex_state) & vertex_state).select[0].to_array()), 1e-30)
            )                                                                 # [V]
            projections = np.asarray(
                (planar.electron_metric(channels[None, :]) & vertex_state[:, None]).select[0].to_array()
            )                                                                 # [V, 3]
            hues = np.clip(0.5 + phase_swing * (projections / vertex_norm[:, None]), 0.0, 1.0)  # [V, 3]
            # Weight brightness by vertex-lifted density so the covalent bridge glows and the midplane node stays dark.
            strengths = np.clip(density / exposure, 0.0, 1.0) ** 0.55         # [V]
            colours = strengths[:, None] * hues                               # [V, 3]
            cloud_draw = contours.picture(points, display_topology, np.zeros(V), colours, camera)
            panels.append(black_composite(drawing.composited([cloud_draw, protons_draw])))
        yield np.concatenate((panels[0], spacer, panels[1]), axis=1)


@charts.style()
def energies_figure(separations: np.ndarray, energies: planar.Scalar, mass: float) -> Figure:
    """This chart plots molecule energy (`[n_separations, 2] Scalar+`) in its bonding and antibonding levels against proton separation, referenced to the widest separation in units of `mass`."""
    figure, axis = charts.subplots(*chart_size, layout="constrained")
    values = np.asarray(energies.to_array()) / mass                           # [n_separations, 2]
    axis.axhline(0.0, color="#cbd5e1", linewidth=charts.FRAME_WIDTH, zorder=0)
    for column, colour, label in ((0, bonding_colour, "bonding"), (1, antibonding_colour, "antibonding")):
        relative = values[:, column] - values[-1, column]
        axis.plot(separations, relative, color=colour, marker="o",
                  markersize=charts.MARKER_SIZE, linewidth=charts.LINE_WIDTH)
        axis.annotate(label, (separations[1], relative[1]), xytext=(8, 0),
                      textcoords="offset points", color=colour, va="center")
    axis.set_xlabel("separation of the protons, in steps")
    axis.set_ylabel("energy over mass")
    axis.spines[["top", "right"]].set_visible(False)
    return figure
