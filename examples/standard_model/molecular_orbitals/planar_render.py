"""This module draws the planar molecular orbitals: the nuclei's well over the torus, a diagram of the bound levels by their symmetries, and an orbital turning through its phase in the blade colours of `geometric_calculus/discrete/plotting.py`.

Red, green and blue are the magnitudes of the electron's components through `xt`, `yt` and the charge plane `sa`, which sit on the edges along `x`, the edges along `y` and the vertices. Each is brought from its cells to common places `refinement` times as fine as the vertices by a shift in the torus's Fourier basis (`examples.util.staggered.brought_to_sites`) before its magnitude is taken, and a run shares one exposure, the `exposure_percentile`th percentile of the readings of its state turned through its phase, on a black background.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from examples.standard_model.molecular_orbitals import planar_scenarios as scenarios
from examples.util import charts, staggered
from examples.util.panels import image_figure
from numga import stack
from numga.chains import MultiChain
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

smv = scenarios.smv
mv = scenarios.mv

# The positive-definite duality on the electron's internal values, by which a value is read on each internal blade.
electron_duality = (mv.t >> scenarios.Electron).dual_inverse()                # [] Electron- <- Electron+
# Pixels across a picture, the share of the torus's half-width an orbital's picture frames, and the well's.
n_pixels, orbital_share, well_share = 288, 0.78, 1.0
# How many times as finely as the vertices the components are read, and the percentile of the readings that sets an
# exposure.
refinement = 2
exposure_percentile = 99.3
# The well from nothing in white to its deepest in dark blue, with a level curve every eighth of its depth.
well_map = LinearSegmentedColormap.from_list("well", ["#ffffff", "#9fb8d8", "#1d3a5f"])
well_lines = contours.Lines(0.125, 0.0, np.array(to_rgba("#0f172a", 0.5)), 1.0)
# The level diagram: its size, the half-width of a level's line in columns, and the colours of `sigma` and `pi` levels.
levels_size = (300, 280)
level_half_width = 0.3
sigma_colour, pi_colour = "#1d4ed8", "#c2410c"


# --- plumbing -------------------------------------------------------------------------
def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA render (`[rows, columns, 4]`) to `uint8` RGB."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def white_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over white converts an RGBA render (`[rows, columns, 4]`) to `uint8` RGB."""
    composite = picture[..., :3] + (1 - picture[..., 3:])
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def framed(vertices: scenarios.Position, share: float) -> Camera:
    """An orthographic camera centred on the torus's middle vertex that frames `share` of the torus's half-width along each axis, read off the `vertices` (`Position-[V]`)."""
    readings = stack((smv.x, smv.y))[:, None] & vertices.batch()[None, :]    # [2, V] Scalar+
    half_span = share * np.minimum(-readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array())
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, np.zeros(2), half_span, n_pixels)


def sample_places(cubical: Cubical, vertices: scenarios.Position) -> scenarios.Position:
    """The places `refinement` times as fine as the `vertices` of `cubical` along each axis, from its first vertex on and in the order `staggered.brought_to_sites` reads them (`[n_samples] Position-`)."""
    places = vertices.batch()                                                 # [V] Position-
    # The steps to the next vertex along the first axis and along the second, in the vertices' `'ij'` order.
    across, up = places[cubical.shape[1]] - places[0], places[1] - places[0]   # [] Position-, [] Position-
    steps_across, steps_up = np.meshgrid(*(np.arange(n * refinement) / refinement for n in cubical.shape), indexing="ij")
    return places[0] + steps_across.ravel() * across + steps_up.ravel() * up


def blade_readings(electron: MultiChain, cubical: Cubical, factor: int) -> np.ndarray:
    """The signed components of `electron` (`[...] MultiChain`) through `xt`, `yt` and `sa` (`[..., 3, *shape * factor]`), which are its scalar parts on the edges along `x` and along `y` and its `sa` parts on the vertices, brought from their cells to places `factor` times as fine as the vertices of `cubical`."""
    along_edges = np.asarray((electron_duality(mv.scalar()) & electron[1].batch()).select[0].to_array(), dtype=np.float64)   # [..., E]
    at_vertices = np.asarray((electron_duality(mv.sa) & electron[0].batch()).select[0].to_array(), dtype=np.float64)        # [..., V]
    return np.concatenate((
        staggered.brought_to_sites(along_edges, cubical, 1, factor),          # [..., 2, *shape * factor]
        staggered.brought_to_sites(at_vertices, cubical, 0, factor),          # [..., 1, *shape * factor]
    ), axis=-cubical.n_dim - 1)


# --- pictures -------------------------------------------------------------------------
def draw_well(cubical: Cubical, vertices: scenarios.Position, well: MultiChain) -> Figure:
    """The nuclei's potential energy of the electron (`well`, `Scalar+` on the cells of each grade) read at the `vertices` of `cubical` (`Position-[V]`), over the whole torus: white where it is nothing, dark blue where it is deepest, with a level curve every eighth of its depth."""
    depths = np.asarray(well[0].batch().to_array(), dtype=np.float64)        # [V]
    shares = depths / depths.min()                                            # [V]
    picture = contours.picture(
        vertices.batch(), Simplicial.grid(cubical.shape), shares, well_map(shares)[:, :3], framed(vertices, well_share),
        lines=(well_lines,),
    )
    return image_figure(white_composite(drawing.composited([picture])))


@charts.style()
def levels_figure(
    mass: float,
    gerade_energies: scenarios.Scalar,
    gerade_mirror: scenarios.Scalar,
    ungerade_energies: scenarios.Scalar,
    ungerade_mirror: scenarios.Scalar,
) -> Figure:
    """A level diagram of the bound levels: each a line at its energy less the `mass`, the mean of its energies over the symmetry blocks of its parity (`[n_levels, n_blocks] Scalar+`, gerade and ungerade), in the column of its symmetry. A level is `sigma` where the mirror across the bond reads its orbit positive and `pi` where it reads it negative (`[n_levels] Scalar+` for each parity), and the levels of a column are numbered from its lowest, as `1 sigma_g`, `2 sigma_g`. Its colour runs from blue where the reading is `+1` to orange where it is `-1`."""
    figure, axis = charts.subplots(*levels_size, layout="constrained")
    columns = (("sigma", "g"), ("sigma", "u"), ("pi", "g"), ("pi", "u"))
    ends = np.array([to_rgb(sigma_colour), to_rgb(pi_colour)])               # [2, 3]
    for parity, energies, mirror in (("g", gerade_energies, gerade_mirror), ("u", ungerade_energies, ungerade_mirror)):
        values = np.asarray(energies.to_array(), dtype=np.float64).reshape(energies.shape[:2]).mean(axis=-1) - mass   # [n_levels]
        readings = np.asarray(mirror.to_array(), dtype=np.float64).ravel()   # [n_levels]
        for kind, chosen in (("sigma", readings > 0), ("pi", readings < 0)):
            column = columns.index((kind, parity))
            order = np.argsort(values[chosen])
            for number, (value, reading) in enumerate(zip(values[chosen][order], readings[chosen][order]), start=1):
                colour = ends[0] + (ends[1] - ends[0]) * (1 - reading) / 2
                axis.plot([column - level_half_width, column + level_half_width], [value, value], color=colour)
                axis.annotate(str(number), (column + level_half_width, value), xytext=(3, 0), textcoords="offset points", va="center", color=colour)
    axis.set_xticks(range(len(columns)), [rf"$\{kind}_{parity}$" for kind, parity in columns])
    axis.set_xlim(-0.6, len(columns) - 0.4)
    axis.set_ylim(top=0.0)
    axis.yaxis.set_major_locator(MaxNLocator(4))
    axis.set_ylabel("energy less the mass")
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.tick_params(axis="x", length=0)
    return figure


def orbital_frames(
    cubical: Cubical,
    vertices: scenarios.Position,
    calibration: MultiChain,
    states: Iterable[MultiChain],
) -> Iterator[np.ndarray]:
    """Each yielded native RGB frame draws one electron of `states` (`MultiChain`) about the nuclei, red, green and blue the magnitudes of its components through `xt`, `yt` and `sa`, under one exposure set from the turned copies `calibration` (`[n_exposures] MultiChain`), which stand for the whole run of a bound state."""
    exposure = max(float(np.percentile(np.abs(blade_readings(calibration, cubical, refinement)), exposure_percentile)), 1e-12)
    places = sample_places(cubical, vertices)                                 # [n_samples] Position-
    display_topology = Simplicial.grid(tuple(n * refinement for n in cubical.shape))
    camera = framed(vertices, orbital_share)
    for electron in states:
        readings = np.abs(blade_readings(electron, cubical, refinement))     # [3, *shape * refinement]
        colours = np.clip(readings.reshape(3, -1).T / exposure, 0.0, 1.0)    # [n_samples, 3]
        picture = contours.picture(places, display_topology, np.zeros(places.shape[0]), colours, camera)
        yield black_composite(drawing.composited([picture]))
