"""This module draws the three-dimensional electron of `spatial` as the live page draws it: a glowing volume traced
through the periodic box by `numga.render.volumes`, in three colours, each the size of one real combination of a site's
thirty-two real components, the four of each of the eight kinds of cell read through `1`, `ts`, `ta` and `sa`.

The components sit on the cells of the torus, half a step apart along the axes their cells span; each is brought to
the vertices, and `factor` times as finely, by a shift in the torus's Fourier basis (`examples.util.staggered`)
before it is combined, and a colour's size is taken after the combination, so that two neighbours of opposite sign
leave a dark sheet between them. Every tile of an animation has one exposure for all its frames.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.fine_structure import spatial
from examples.standard_model.fine_structure import spatial_scenarios as scenarios
from examples.util import staggered
from numga import stack
from numga.chains import MultiChain
from numga.render import volumes
from numga.topology import Cubical

mv = spatial.mv
# The four internal blades a cell's value has a component on, each read through its reverse.
internal_blades = stack((mv.scalar(), mv.ts, mv.ta, mv.sa))                    # [4] Electron+
# A tile's pixels a side, the gap between tiles, how many times as finely as the vertices the colours are traced, and
# the exposure's percentile over a tile's sites and frames.
tile_pixels, tile_gap, factor, exposure_percentile = 200, 4, 2, 99.3
# The look of the glow, as the page's.
look = volumes.Look(np.eye(3), exposure=1.0, floor=0.12, opacity=0.35, shading=0.5)
# The eye: its place from the middle of the box in steps of the box's sides, facing `y`, and half its view's angle.
eye_share, half_angle, reach_share = np.array([0.0, -0.75, 0.12]), 0.55, 0.65


def real_components(field: MultiChain, cubical: Cubical, refined: int) -> np.ndarray:
    """The thirty-two real components of `field` (`[...] MultiChain`) at the vertices, read `refined` times as finely
    (`[..., 32, *shape * refined]`): for each kind of cell in the order the chains hold them, its four components through
    `1`, `ts`, `ta` and `sa`, each brought from the middles of its cells by a shift in the torus's Fourier basis."""
    kinds = []
    for grade, chain in field.items():
        cells = chain.batch()
        components = np.stack([np.asarray(cells.scalar_product(blade.reverse()).to_array(), dtype=np.float64)
                               for blade in internal_blades], axis=-2)        # [..., 4, N[grade]]
        at_sites = staggered.brought_to_sites(components, cubical, grade, refined)   # [..., 4, n_kinds, *shape * refined]
        kinds.append(np.swapaxes(at_sites, -cubical.n_dim - 2, -cubical.n_dim - 1))   # [..., n_kinds, 4, *shape * refined]
    stacked = np.concatenate(kinds, axis=-cubical.n_dim - 2)                   # [..., 8, 4, *shape * refined]
    return stacked.reshape(stacked.shape[:-cubical.n_dim - 2] + (32,) + stacked.shape[-cubical.n_dim:])


def colours(components: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """The three signed colours (`[..., 3, *shape]`) of the components (`[..., 32, *shape]`), the first three rows of
    `rotation` (`[32, 32]`)."""
    return np.moveaxis(np.tensordot(rotation[:3], components, axes=([1], [-4])), 0, -4)


def view() -> volumes.View:
    """The eye of a tile, as the page places it at the start."""
    periods = np.asarray(scenarios.box_size)
    middle = (np.asarray(scenarios.box_shape) // 2) * scenarios.spacing
    reach = reach_share * periods[0]
    looking = volumes.looking(volumes.mv.vector(middle).dual(), 1.0, np.pi / 2, 0.0, half_angle, reach, (tile_pixels, tile_pixels))
    return looking._replace(eye=volumes.mv.vector(middle + eye_share * periods).dual())


def evolution_frames(cubical: Cubical, runs: list[list[MultiChain]], rotation: np.ndarray, columns: int) -> Iterator[np.ndarray]:
    """One frame for each step of the runs (`[n_tiles][n_frames]` of `MultiChain`), each run in its own tile, `columns`
    tiles across: the glow of the colours the first three rows of `rotation` give, each tile with one exposure for all
    its frames."""
    periods = np.asarray(scenarios.box_size)
    eye = view()
    web = volumes.Web(strength=0.12)
    spacing = volumes.grid_spacing(scenarios.box_shape, periods, eye.reach)
    readings = [np.stack([np.moveaxis(colours(real_components(state, cubical, factor), rotation), 0, -1) for state in run]) for run in runs]   # [n_tiles][n_frames, nx, ny, nz, 3]
    exposures = [max(float(np.percentile(np.abs(run), exposure_percentile)), 1e-12) for run in readings]
    n_frames, n_rows = len(runs[0]), -(-len(runs) // columns)
    for frame in range(n_frames):
        canvas = np.zeros((n_rows * tile_pixels + (n_rows - 1) * tile_gap, columns * tile_pixels + (columns - 1) * tile_gap, 3), np.uint8)
        for tile, (run, exposure) in enumerate(zip(readings, exposures)):
            row, column = divmod(tile, columns)
            top, left = row * (tile_pixels + tile_gap), column * (tile_pixels + tile_gap)
            canvas[top:top + tile_pixels, left:left + tile_pixels] = volumes.torus(run[frame] / exposure, periods, look, eye, web, spacing)
        yield canvas
