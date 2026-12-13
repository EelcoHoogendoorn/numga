"""This module draws the energy-versus-separation chart and side-by-side GPU field animation for a
planar vortex-antivortex pair approaching from half a period down to annihilation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.figure import Figure

from examples.standard_model.compactified_mass import planar
from examples.util import charts
from numga import stack
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

mv = planar.mv
smv = planar.smv

# Internal mass colour basis: orange/blue along `s` and green/purple along `a` around mid-grey.
mass_axes = stack((mv.s, mv.a))                                               # [2] MassVector+
mass_inks = 0.45 * np.array([[1.0, 0.0, -1.0], [-0.5, 1.0, -0.5]])            # [2, 3]
# Luminous cool cyan-white linear tint for probability density, kept distinct from the white panel gap.
density_ink = np.array([0.68, 0.90, 1.0])                                     # [3]
panel_pixels = 192
panel_gap = 8
# Chart dimensions in pixels and palette distinguishing bound modes, winding bulk, and zero-winding control.
chart_width, chart_height = 420, 260
reference_colour = "#cbd5e1"
control_colour = "#d97706"
bulk_colour = "#93c5fd"
bound_colour = "#1d4ed8"


# --- plumbing -------------------------------------------------------------------------
def _black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA render to `uint8` RGB bytes."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def _grid_camera(positions: planar.SpacePoint, n_pixels: int) -> Camera:
    """An orthographic camera frames vertex places `positions` (`SpacePoint-[V]`) cleanly at `n_pixels`."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]    # [2, V] SpaceScalar+
    low, high = readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array()
    centre = 0.5 * (low + high)
    half_span = 0.5 * (high - low)
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, centre, half_span, n_pixels)


def _split_spectrum(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separates ascending eigenvalue rows `[n_separations, n_states]` into symmetric positive
    (ascending from zero) and negative (descending from zero) arrays of common depth."""
    positives = [row[row >= 0.0] for row in values]
    negatives = [row[row < 0.0][::-1] for row in values]
    n_side = min(min(len(pos) for pos in positives), min(len(neg) for neg in negatives))
    return (
        np.stack([pos[:n_side] for pos in positives]),
        np.stack([neg[:n_side] for neg in negatives]),
    )


def separation_frames(
    cubical: Cubical,
    positions: planar.SpacePoint,
    mass: float,
    fields: Iterable[tuple[planar.MassVector, planar.Scalar]],
) -> Iterator[np.ndarray]:
    """Yields side-by-side RGB frames showing the vertex mass direction field (left) beside the
    lowest-mode probability density (right) across separations on one global linear scale."""
    V = cubical.n_vertices
    display_topology = Simplicial.grid(cubical.shape)
    camera = _grid_camera(positions, panel_pixels)
    points = positions.batch()                                                # [V] SpacePoint-
    spacer = np.full((camera.shape[0], panel_gap, 3), 255, dtype=np.uint8)
    zeros = np.zeros(V)

    mass_colours, densities = [], []
    for vertex_mass, bound_density in fields:
        parts = np.asarray(mass_axes[:, None].scalar_product(vertex_mass.batch()).to_array())  # [2, V]
        mass_colours.append(np.clip(0.5 + np.einsum("iv,ik->vk", parts / mass, mass_inks), 0, 1))
        densities.append(np.asarray(bound_density.batch().to_array()))

    peak = max(max(float(values.max()) for values in densities), 1e-12)
    for mass_rgb, values in zip(mass_colours, densities):
        density_rgb = np.clip(values / peak, 0, 1)[:, None] * density_ink
        left = _black_composite(drawing.composited([contours.picture(points, display_topology, zeros, mass_rgb, camera)]))
        right = _black_composite(drawing.composited([contours.picture(points, display_topology, zeros, density_rgb, camera)]))
        yield np.concatenate((left, spacer, right), axis=1)


@charts.style()
def levels_figure(
    separations: np.ndarray,
    winding_energies: planar.Scalar,
    control_energies: planar.Scalar,
    mass: float,
) -> Figure:
    """Draws the lowest-`|E|` energy levels against vortex separation for the winding pair over the
    zero-winding magnitude control, highlighting the eight bound states that split from zero."""
    figure, axis = charts.subplots(chart_width, chart_height, layout="constrained")
    order = np.argsort(separations)                                           # [...]
    ordered_separations = separations[order]                                  # [...]
    winding_pos, winding_neg = _split_spectrum(np.asarray(winding_energies.to_array())[order])
    control_pos, control_neg = _split_spectrum(np.asarray(control_energies.to_array())[order])

    for edge in (-mass, 0.0, mass):
        axis.axhline(edge, color=reference_colour, linewidth=charts.FRAME_WIDTH, zorder=0)

    n_bound_half = min(planar.n_copies // 2, winding_pos.shape[1])
    for branch in (control_pos, control_neg):
        axis.plot(
            ordered_separations, branch,
            color=control_colour, linestyle="--", linewidth=charts.LINE_WIDTH, alpha=0.8, zorder=1,
        )
    if winding_pos.shape[1] > n_bound_half:
        for branch in (winding_pos[:, n_bound_half:], winding_neg[:, n_bound_half:]):
            axis.plot(
                ordered_separations, branch,
                color=bulk_colour, linewidth=charts.LINE_WIDTH, alpha=0.9, zorder=2,
            )
    for branch in (winding_pos[:, :n_bound_half], winding_neg[:, :n_bound_half]):
        axis.plot(
            ordered_separations, branch,
            color=bound_colour, linewidth=1.35 * charts.LINE_WIDTH, zorder=3,
        )

    span = float(ordered_separations[-1])
    pad = 0.025 * max(span, 1.0)
    axis.set_xlim(-pad, span + pad)
    axis.set_xticks(np.linspace(0.0, span, 5))
    axis.set_yticks([-mass, 0.0, mass])
    axis.set_xlabel("vortex separation")
    axis.set_ylabel("energy")
    axis.spines[["top", "right"]].set_visible(False)
    return figure
