"""This module draws the staggered leapfrog's diagrams of space and time of a ring with a compact direction.

They are drawn in the house colouring, on black: red, green and blue are the sizes of three real combinations of the
components a place holds, each component brought from the middle of its cell to the place by a shift in the torus's
Fourier basis, the combinations chosen once for a picture (`staggered.component_rotation`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from examples.standard_model.staggered_leapfrog import core
from examples.util import staggered
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

# The gap between panels, in white, and the percentile of a picture's readings that sets its exposure.
panel_gap = 8
exposure_percentile = 99.5
# The four internal blades an even element of `t- s+ a+` has a component on.
internal_blades = stack((core.mv.scalar(), core.mv.ts, core.mv.ta, core.mv.sa))   # [4] Electron+
# The rotation of the thirty-two real components of a place on a ring with a compact direction (`line_components`) the
# colours of a diagram of space and time turn from: its first three rows pick the scalar part of the vertices opposite
# on the two cells of the compact direction, the same on both, and that of the edges around it opposite on the two; the
# choice turns only the components opposite on the two cells into each other. And the grey of the lines that mark the
# edges of a well.
first_line_components = np.eye(32)[[24, 8, 20] + [index for index in range(32) if index not in (24, 8, 20)]]   # [32, 32]
line_mixing = np.outer(np.arange(32) >= 16, np.arange(32) >= 16).astype(float)   # [32, 32]
well_shade = 0.3


# --- plumbing -------------------------------------------------------------------------
def side_by_side(panels: Sequence[np.ndarray]) -> np.ndarray:
    """Panels of one height (`[rows, columns, 3]` each) next to each other with a white gap of `panel_gap`."""
    spacer = np.full((panels[0].shape[0], panel_gap, 3), 255, dtype=np.uint8)
    return np.concatenate([piece for picture in panels for piece in (picture, spacer)][:-1], axis=1)


def components(cells: core.Electron) -> np.ndarray:
    """The coefficients of an electron's values on cells (`[...] Electron+[N]`) on the internal blades `1`, `ts`, `ta`
    and `sa` (`[4, ..., N]`), read by pairing through the positive duality."""
    return np.asarray((core.electron_duality(internal_blades)[:, None] & cells.batch()[None]).select[0].to_array())


def line_components(field: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The real components of `field` on a ring with a compact direction of two cells along its last axis, at places
    `factor` times as fine as the sites along the ring (`[32, shape[0] * factor]`): the four of the edges along the
    ring, of the edges around the compact direction, of the vertices and of the faces, each through `1`, `ts`, `ta` and
    `sa`, first the same on both cells of the compact direction and then opposite on them, each the sum or the
    difference over the two cells over the square root of two. Every component is brought from the middle of its cell
    half a step along the ring where the cell spans it, by a shift in the torus's Fourier basis."""
    kinds = []
    for grade, cells in field.items():
        gridded = components(cells).reshape((4, -1) + cubical.shape)          # [4, n_kinds, *shape]
        kinds.append([staggered.at_sites(gridded[:, kind], 1, 0.5 * spans[0], factor)
                      for kind, spans in enumerate(staggered.cell_kinds(cubical, grade))])   # [n_kinds] of [4, shape[0] * factor, 2]
    vertices, (along, around), faces = kinds
    layers = np.concatenate((along, around, vertices[0], faces[0]))           # [16, shape[0] * factor, 2]
    return np.concatenate((layers[..., 0] + layers[..., 1], layers[..., 0] - layers[..., 1])) / np.sqrt(2)


def spacetime_picture(rings: Sequence[Cubical], runs: Sequence[Sequence[MultiChain]], factor: int,
                      wells: Sequence[core.Scalar]) -> np.ndarray:
    """The diagrams of space and time of `runs` (the fields of one run on each of `rings`, a step of time apart), side
    by side: the ring across, read `factor` times as finely as its sites, and time up. Red, green and blue are the
    sizes of three real combinations of each place's components (`line_components`), one choice for the whole picture
    (`staggered.component_rotation`): green the scalar part of the vertices the same on both cells of the compact
    direction, and red and blue, turned for the most colours at a steady brightness from the scalar parts of the
    vertices and of the edges around the compact direction, combinations of the parts opposite on the two cells, so
    that a wave the same around the compact direction shows green and a wave that turns around it red and blue. Each
    diagram has one exposure. Where a ring holds a well (`wells`, `Scalar+[V]` from nothing to one at its deepest), a
    thin faint line marks its edges, where its depth falls to `exp(-1 / 2)` of the deepest."""
    from examples.standard_model.fine_structure.shell_render import line_pairs

    components = np.stack([np.stack([line_components(field, ring, factor) for field in run]) for ring, run in zip(rings, runs)], axis=1)   # [n_rows, n_panels, 32, width]
    rotation = staggered.component_rotation(line_pairs(components), first_line_components, line_mixing)   # [32, 32]
    sizes = np.abs(np.einsum("cm,rpmw->prwc", rotation[:3], components))     # [n_panels, n_rows, width, 3]
    panels = []
    for colours, ring, well in zip(sizes, rings, wells):
        lit = np.clip(colours / max(float(np.percentile(colours, exposure_percentile)), 1e-12), 0, 1)
        # The well read at the vertices, brought to the finer places along the ring by the torus's Fourier basis.
        depth = staggered.at_sites(np.asarray(well.batch().to_array(), dtype=np.float64).reshape(ring.shape)[:, 0], 0, 0.0, factor)   # [width]
        inside = depth > np.exp(-0.5)
        edges = inside != np.roll(inside, 1)                                  # [width]
        lit[:, edges] = np.maximum(lit[:, edges], well_shade)
        # Time runs up.
        panels.append(np.round(255 * lit[::-1]).astype(np.uint8))
    return side_by_side(panels)
