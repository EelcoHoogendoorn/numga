"""This module draws how far the density of states of the planar electron in a voltage well moves while the leapfrog steps them, from three starts, and states of one level turning through a loop in the house colours.

A state's density is read on every cell, and its change over a run is the largest distance of a frame's densities from the first frame's, over the size of the first. A loop is drawn for one level at a time, the state picked from the Hamiltonian's eigenvectors beside its nearest counterpart among the exact modes, through one turn of the exact level in a whole number of steps, so that a seamless loop shows an exact mode. The colours are those of `geometric_calculus/discrete/plotting.py`: red, green and blue the magnitudes of the field's `xt`, `yt` and charge-plane `sa` components, each read at the vertices by a half-cell shift in the torus's Fourier basis and four times as finely (`examples.util.staggered.brought_to_sites`), each state with one exposure for all its frames, at its 99.3rd percentile.
"""

from __future__ import annotations

from collections.abc import Iterator

import jax
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.standard_model.fine_structure import planar
from examples.util import charts, staggered
from numga.chains import MultiChain
from numga.topology import Cubical

# One ink for each start: the Hamiltonian's eigenvectors at one instant, with the moving half half a step on, and the exact modes.
start_inks = [to_rgb("#94a3b8"), to_rgb("#0284c7"), to_rgb("#be123c")]
start_labels = ["eigenvectors, halves at one instant", "eigenvectors, moving half half a step on", "exact modes of the step"]
change_size = (620, 380)
# How many times as finely as the vertices a tile reads the field, the gap between tiles and the exposure's percentile.
refinement = 4
tile_gap = 4
# How many frames' phase pairs are read in one batch.
frames_per_batch = 8
exposure_percentile = 99.3


def density_changes(densities: list[MultiChain]) -> np.ndarray:
    """The largest distance of a run's densities (`[n_frames]` of `[n_states]` densities on the cells) from its first frame's, over the size of the first (`[n_states]`)."""
    frames = np.stack([
        np.concatenate([np.asarray(chain.batch().to_array()) for _, chain in frame.items()], axis=-1) for frame in densities
    ])                                                                        # [n_frames, n_states, n_cells]
    return np.linalg.norm(frames - frames[0], axis=2).max(axis=0) / np.linalg.norm(frames[0], axis=1)


@charts.style()
def density_change_figure(energies: planar.Scalar, densities: list[list[MultiChain]]) -> Figure:
    """The chart plots how far each state's density moves over the run (`[3][n_frames]` of `[n_states]` densities, one run for each start) against the state's energy above the mass in units of `omega` (`[n_states] Scalar+`), on a logarithmic scale, one ink for each start."""
    figure, axis = charts.subplots(*change_size, layout="constrained")
    levels = np.asarray(energies.to_array()).ravel()
    for run, ink, label in zip(densities, start_inks, start_labels):
        axis.plot(levels, density_changes(run), "o", color=ink, label=label)
    axis.set_yscale("log")
    axis.set_xlabel("energy above the mass / omega")
    axis.set_ylabel("largest change of the density")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def blade_readings(field: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The signed components of `field` (`[...] MultiChain`, the electron on the cells) through `xt`, `yt` and `sa` at the vertices, read `factor` times as finely (`[..., 3, *shape * factor]`): the scalar parts of the edges along `x` and along `y`, and the `sa` parts of the vertices, each brought from its cells by a shift in the torus's Fourier basis."""
    mv = planar.mv
    # An edge along an axis holds `c` for the component `axis * t * c`, so its scalar part is the component through time.
    edge_scalars = np.asarray(field[1].batch().select[0].to_array())         # [..., E]
    vertex_charge = np.asarray(field[0].batch().scalar_product(mv.sa.reverse()).to_array())   # [..., V]
    edges = staggered.brought_to_sites(edge_scalars, cubical, 1, factor)      # [..., n_kinds, *shape * factor]
    vertices = staggered.brought_to_sites(vertex_charge, cubical, 0, factor)[..., 0, :, :]
    kinds = staggered.cell_kinds(cubical, 1)                                  # [2, 2]
    along_x, along_y = (int(np.flatnonzero((kinds == axis).all(axis=1))[0]) for axis in ([1, 0], [0, 1]))
    return np.stack((edges[..., along_x, :, :], edges[..., along_y, :, :], vertices), axis=-3)


def colour_samples(field: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The magnitudes of the `xt`, `yt` and `sa` components of `field` (`[...] MultiChain`, the electron on the cells) at the vertices, read `factor` times as finely (`[..., 3, *shape * factor]`, `blade_readings`)."""
    return np.abs(blade_readings(field, cubical, factor))


def density_components(field: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The components of `field` (`[...] MultiChain`, the electron on the cells) at the vertices, read `factor` times as
    finely and grouped by the colour they light (`[..., 3, 8, *shape * factor]`): red the four components of the edges
    along `x` and green those of the edges along `y` (each beside four zeros), blue the four of the vertices and the
    four of the faces. Every component is read by pairing with its blade and brought to the vertices by a shift in the
    torus's Fourier basis; a colour's density is the sum of its components' squares (`density_samples`)."""
    mv = planar.mv

    def sites(chain: MultiChain, grade: int) -> np.ndarray:
        cells = chain.batch()
        components = np.stack([np.asarray(cells.scalar_product(blade.reverse()).to_array()) for blade in (mv.scalar(), mv.ts, mv.ta, mv.sa)], axis=-2)   # [..., 4, N[grade]]
        return staggered.brought_to_sites(components, cubical, grade, factor)  # [..., 4, n_kinds, *shape * factor]

    edges = sites(field[1], 1)                                                # [..., 4, 2, *shape * factor]
    vertices, faces = sites(field[0], 0)[..., 0, :, :], sites(field[2], 2)[..., 0, :, :]   # [..., 4, *shape * factor] each
    kinds = staggered.cell_kinds(cubical, 1)                                  # [2, 2]
    along_x, along_y = (int(np.flatnonzero((kinds == axis).all(axis=1))[0]) for axis in ([1, 0], [0, 1]))
    nothing = np.zeros_like(vertices)
    red = np.concatenate((edges[..., along_x, :, :], nothing), axis=-3)
    green = np.concatenate((edges[..., along_y, :, :], nothing), axis=-3)
    blue = np.concatenate((vertices, faces), axis=-3)
    return np.stack((red, green, blue), axis=-4)


def density_samples(field: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The density of `field` (`[...] MultiChain`, the electron on the cells) on each kind of cell at the vertices, read
    `factor` times as finely (`[..., 3, *shape * factor]`): red its density on the edges along `x`, green on the edges
    along `y`, blue on the vertices and faces together, the sums of the squares of `density_components`. No turn in the
    charge plane `sa` changes them: the picture is the same wherever the field's phase or the gauge turns it, and the
    light of a tile, summed, is the field's norm, conserved as the field moves."""
    return (density_components(field, cubical, factor) ** 2).sum(axis=-3)


def phase_pairs(field: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The components of `field` (`[...] MultiChain`, the electron on the cells) at the vertices as complex pairs that
    every turn in the charge plane `sa` turns by the same phase (`[..., 8, *shape * factor]`): `1 + i sa` and
    `ts - i ta` of the edges along `x`, then of the edges along `y`, then of the vertices, then of the faces (from
    `density_components`). The sum of their squared sizes is the field's density, and their split into the first two,
    the next two and the last four is the colours of `density_samples`."""
    red, green, blue = np.moveaxis(density_components(field, cubical, factor), -4, 0)   # [..., 8, *shape * factor] each
    kinds = (red[..., :4, :, :], green[..., :4, :, :], blue[..., :4, :, :], blue[..., 4:, :, :])
    return np.concatenate([
        np.stack((part[..., 0, :, :] + 1j * part[..., 3, :, :], part[..., 1, :, :] - 1j * part[..., 2, :, :]), axis=-3)
        for part in kinds
    ], axis=-3)


def frame_pairs(modes: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The phase pairs (`phase_pairs`) of every state of a flow's lines (`[n_taken, n_lines] MultiChain`) at the
    vertices, read `factor` times as finely (`[n_taken, n_lines, 8, *shape * factor]`), computed once, a batch of
    frames at a time, for every colouring to draw from."""
    n_taken = modes.shape[0]
    batches = [range(start, min(start + frames_per_batch, n_taken)) for start in range(0, n_taken, frames_per_batch)]
    return np.concatenate([phase_pairs(modes.map(lambda chain: chain[list(batch)]), cubical, factor) for batch in batches])


def line_pairs(pairs: np.ndarray) -> np.ndarray:
    """Components of the frames of lines (`[n_frames, n_lines, m, nx, ny]`, phase pairs or real components) as a
    projection's choice reads them (`[m, n_lines, n_frames, nx * ny]`): each frame of each line is measured on its
    own."""
    return np.moveaxis(pairs, (2, 1), (0, 1)).reshape(pairs.shape[2], pairs.shape[1], pairs.shape[0], -1)


def chosen_blades(pairs: np.ndarray) -> np.ndarray:
    """The three of a site's phase pairs (`[8, n_lines, n_frames, n_sites]` complex) whose squared sizes, as red, green and blue,
    score best by `staggered.colour_measure` among every choice of three in order, as the rotation that picks them
    (`[8, 8]`, the chosen pairs first)."""
    from itertools import permutations

    densities = np.abs(pairs) ** 2                                            # [8, n_lines, n_frames, n_sites]
    choices = np.array(list(permutations(range(len(pairs)), 3)))              # [n_choices, 3]
    best = choices[int(np.argmin(colour_measures(densities, choices)))]
    order = list(best) + [index for index in range(len(pairs)) if index not in best]
    return np.eye(len(pairs))[order].astype(complex)


@jax.jit
def colour_measures(densities: jax.Array, choices: jax.Array) -> jax.Array:
    """`staggered.colour_measure` of every choice (`choices`, `[n_choices, 3]`) of three of the `densities` (`[8,
    n_lines, n_frames, n_sites]`) as colours, one choice at a time in a compiled loop (`[n_choices]`)."""
    whole = densities.sum(axis=0)
    return jax.lax.map(lambda choice: staggered.colour_measure(densities[choice], whole), choices)


def panel_blades(pairs: np.ndarray) -> np.ndarray:
    """For each line (`pairs`, `[n_frames, n_lines, 8, nx, ny]`), the three basis pairs it shows (`chosen_blades`), as
    rotations (`[n_lines, 8, 8]`)."""
    return np.stack([chosen_blades(line_pairs(pairs[:, line:line + 1])) for line in range(pairs.shape[1])])


def shared_blades(pairs: np.ndarray) -> np.ndarray:
    """The three basis pairs every line shows (`chosen_blades` over all lines of `pairs` together, `[n_frames, n_lines,
    8, nx, ny]`), repeated for each line (`[n_lines, 8, 8]`)."""
    return np.repeat(chosen_blades(line_pairs(pairs))[None], pairs.shape[1], axis=0)


def panel_rotations(pairs: np.ndarray) -> np.ndarray:
    """For each line (`pairs`, `[n_frames, n_lines, 8, nx, ny]`), one rotation of the phase pairs chosen by
    `staggered.colour_rotation` (`[n_lines, 8, 8]`)."""
    return np.stack([staggered.colour_rotation(line_pairs(pairs[:, line:line + 1])) for line in range(pairs.shape[1])])


def shared_rotation(pairs: np.ndarray) -> np.ndarray:
    """One rotation of the phase pairs for all lines of `pairs` together (`[n_frames, n_lines, 8, nx, ny]`,
    `staggered.colour_rotation`), repeated for each line (`[n_lines, 8, 8]`), so that a colour means the same
    combination of components in every tile."""
    return np.repeat(staggered.colour_rotation(line_pairs(pairs))[None], pairs.shape[1], axis=0)


def real_components(field: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The real components of `field` (`[...] MultiChain`, the electron on the cells) at the vertices, read `factor`
    times as finely (`[..., 16, *shape * factor]`): the four of the edges along `x`, the four of the edges along `y`,
    the four of the vertices and the four of the faces, each read through `1`, `ts`, `ta` and `sa`
    (`density_components`)."""
    red, green, blue = np.moveaxis(density_components(field, cubical, factor), -4, 0)   # [..., 8, *shape * factor] each
    return np.concatenate((red[..., :4, :, :], green[..., :4, :, :], blue), axis=-3)


# The rotation of a site's real components (`real_components`) whose first three rows pick those `colour_samples`
# shows, `xt`, `yt` and `sa`: the scalar parts of the edges along `x` and along `y`, and the `sa` part of the vertices.
shown_components = (0, 4, 11)
first_components = np.eye(16)[list(shown_components) + [index for index in range(16) if index not in shown_components]]   # [16, 16]


def default_components(components: np.ndarray) -> np.ndarray:
    """The rotation that shows `xt`, `yt` and `sa` (`first_components`), for each line of `components` (`[n_frames,
    n_lines, 16, nx, ny]`, `real_components`), as `[n_lines, 16, 16]`."""
    return np.repeat(first_components[None], components.shape[1], axis=0)


def shared_components(components: np.ndarray) -> np.ndarray:
    """One rotation of the real components for all lines of `components` together (`[n_frames, n_lines, 16, nx, ny]`,
    `staggered.component_rotation` turning from `first_components`), repeated for each line (`[n_lines, 16, 16]`)."""
    return np.repeat(staggered.component_rotation(line_pairs(components), first_components)[None], components.shape[1], axis=0)


def panel_components(components: np.ndarray) -> np.ndarray:
    """For each line of `components` (`[n_frames, n_lines, 16, nx, ny]`), one rotation of the real components
    (`staggered.component_rotation` turning from `first_components`), as `[n_lines, 16, 16]`."""
    return np.stack([staggered.component_rotation(line_pairs(components[:, line:line + 1]), first_components) for line in range(components.shape[1])])


def rotated_sizes(components: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """The colours of a flow's lines (`components`, `[n_frames, n_lines, 16, nx, ny]`, `real_components`): each line's
    real components turned by its rotation (`[n_lines, 16, 16]`), red, green and blue the sizes of the first three rows
    (`[n_frames, n_lines, 3, nx, ny]`)."""
    turned = rotations[:, :3] @ components.reshape(components.shape[:3] + (-1,))   # [n_frames, n_lines, 3, nx * ny]
    return np.abs(turned).reshape(components.shape[:2] + (3,) + components.shape[3:])

def site_spin() -> np.ndarray:
    """The spin read at a site, on its phase pairs (`[8, 8]` Hermitian, squaring to one): `sa` times the Hodge star,
    which takes the edges along `x` to the edges along `y`, those along `y` to minus those along `x`, the vertices to the
    faces and the faces to minus the vertices (`planar.hodge_star`), each value kept; `sa` turns every pair by a quarter
    turn, as `i`. The pairs are in the order of `phase_pairs`: edges along `x`, along `y`, vertices, faces."""
    star = np.zeros((8, 8))
    identity = np.eye(2)
    # From the edges along x to minus those along y, from those along y to those along x.
    star[2:4, 0:2], star[0:2, 2:4] = -identity, identity
    # From the vertices to the faces, from the faces to minus the vertices.
    star[6:8, 4:6], star[4:6, 6:8] = identity, -identity
    return 1j * star


def spin_rotations(pairs: np.ndarray) -> np.ndarray:
    """For each line (`pairs`, `[n_frames, n_lines, 8, nx, ny]`), a projection that respects spin (`staggered.
    spin_projection`), completed to a rotation whose first rows are red, green and blue (`[n_lines, 8, 8]`)."""
    rotations = []
    for line in range(pairs.shape[1]):
        rows = staggered.spin_projection(line_pairs(pairs[:, line:line + 1]), site_spin())
        # A colour pairs its row with a site's pairs, so the rotation's first rows are the rows' conjugates; the rest is
        # any orthonormal completion.
        completed, _ = np.linalg.qr(np.concatenate([rows.T, np.eye(8)], axis=1))
        rotations.append(np.concatenate([rows.conj(), completed[:, 3:8].conj().T]))
    return np.stack(rotations)


def projected_colours(pairs: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """The colours of a flow's lines (`pairs`, `[n_frames, n_lines, 8, nx, ny]`): each line's phase pairs turned by its
    rotation (`[n_lines, 8, 8]`), red, green and blue the squared sizes of the first three rows (`[n_frames, n_lines, 3,
    nx, ny]`)."""
    turned = rotations[:, :3] @ pairs.reshape(pairs.shape[:3] + (-1,))       # [n_frames, n_lines, 3, nx * ny]
    return (np.abs(turned) ** 2).reshape(pairs.shape[:2] + (3,) + pairs.shape[3:])


def loop_frames(cubical: Cubical, runs: list[list[MultiChain]]) -> Iterator[np.ndarray]:
    """Yields the frames of one loop of two runs (`[2][n_frames]` of `MultiChain`), side by side: on the left the state picked from the Hamiltonian's eigenvectors, on the right its nearest counterpart among the exact modes, each with one exposure for all its frames, x across and y up."""
    samples = np.stack([np.stack([colour_samples(field, cubical, refinement) for field in run]) for run in runs])   # [2, n_frames, 3, nx, ny]
    exposures = np.percentile(samples, exposure_percentile, axis=(1, 2, 3, 4), keepdims=True)
    levels = np.clip(samples / np.maximum(exposures, 1e-12), 0.0, 1.0)
    pixels = (255 * np.moveaxis(levels, 2, -1)).round().astype(np.uint8)     # [2, n_frames, nx, ny, 3]
    pixels = np.swapaxes(pixels, 2, 3)[:, :, ::-1]                             # [2, n_frames, ny, nx, 3], y up
    n_runs, n_frames, height, width, _ = pixels.shape
    for frame in range(n_frames):
        canvas = np.zeros((height, n_runs * width + (n_runs - 1) * tile_gap, 3), np.uint8)
        for run in range(n_runs):
            canvas[:, run * (width + tile_gap):run * (width + tile_gap) + width] = pixels[run, frame]
        yield canvas
