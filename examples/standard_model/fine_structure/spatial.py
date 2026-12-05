"""This module models the electron of the fine-structure examples in three dimensions: an even element of `t- s+ a+`
on the cells of a periodic cubical torus of space, bound in wells of the electric potential, in a magnetic field
along `z`.

Eight kinds of cell hold the field: the vertices, the edges along `x`, `y` and `z`, the faces in the planes `xy`, `xz`
and `yz`, and the cubes, each with the four components of an even element of `t- s+ a+`. The electron is the one of
`examples.standard_model.fine_structure.planar` taken to one more axis, and the maps that make it are the planar
electron's, which hold for a cubical torus of any dimension: the coboundary carries the field across half links, so
that every cell is held in the frame of its middle (`planar.half_link_coboundary`); the Hamiltonian adds the rest mass,
the same on every cell, with the sign of its grade (`planar.mass_well_hamiltonian`); and the leapfrog updates the two
halves of the temporal parity `t * Electron * t.inverse()` in turn, the potential turning every cell by half a step
of its energy on the time links either side of each half's update (`exact_modes.time_link_stepped`). The potential
dips in Gaussian wells about given places, lowering the electron's energy there, and the field turns about the middle
of the box in the plane `xy`, uniform along `z` and tapered to nothing near the box's sides along `x` and `y`, so
that every strength closes on the torus.

The levels of the step are read off a rollout of a state: the turn of the state against its start, read by the
plain pairing of the components and by the pairing with its quarter turn in `sa`, is a sum of each exact mode's turn
weighted by how much of the state it holds, so the spectrum of that correlation peaks at the levels. A level's exact
modes are then the rollouts filtered at its turn, as `examples.util.exact_modes` filters them.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import numpy as np

from examples.standard_model.fine_structure import planar
from examples.util import exact_modes, staggered
from numga import Algebra
from numga.backend.jax import JaxContext
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# Space, in which the cells' middles and the wells' places lie.
space = Algebra("x+y+z+")
smv = JaxContext(space, np.float32).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-

# The electron's internal algebra and its types, the planar electron's.
mv = planar.mv
Scalar = planar.Scalar                                                        # Scalar+
Electron = planar.Electron                                                    # Even+
electron_metric = planar.electron_metric                                      # [] Electron- <- Electron+


# --- math -----------------------------------------------------------------------------
def cell_middles(cubical: Cubical, spacing: float) -> tuple[SpacePoint, ...]:
    """The middle of every cell of `cubical` (`SpacePoint-[N[k]]` for each grade `k`), its anchor vertex moved half a step
    along each axis the cell spans, measured from the middle vertex of the box in steps of `spacing`."""
    middles = []
    for grade, count in enumerate(cubical.n_elements):
        spans = staggered.cell_kinds(cubical, grade)[np.arange(count) // cubical.n_vertices]   # [N[grade], 3]
        steps = cubical.coordinates[cubical.anchors[grade]] + 0.5 * spans - np.asarray(cubical.shape) // 2
        middles.append(smv.vector(spacing * steps).dual().field())
    return tuple(middles)


def gathered(middles: tuple[SpacePoint, ...], centres: SpacePoint, depths: np.ndarray, width: float) -> MultiChain:
    """Gaussians of width `width` about the wells' `centres` (`[n_wells] SpacePoint-`), each of its well's depth
    (`depths`, `[n_wells]`), summed at the middle of every cell (`Scalar+` on the cells of each grade)."""
    return MultiChain(*(
        planar.ctx.include_from_algebra(
            sum(depth * (-0.5 * ((middle - centres[well]).antinorm() / width).squared()).exp() for well, depth in enumerate(depths))
        )
        for middle in middles
    ))


def well_potential(middles: tuple[SpacePoint, ...], centres: SpacePoint, depths: np.ndarray, width: float) -> MultiChain:
    """The electron's potential energy at the middle of every cell (`Scalar+` on the cells of each grade): a Gaussian
    dip of width `width` about each of the wells' `centres` (`[n_wells] SpacePoint-`), each of its well's depth
    (`depths`, `[n_wells]`), nothing far from them."""
    return gathered(middles, centres, depths, width).map(lambda dips: -dips)


def field_angles(cubical: Cubical, flux: float, taper_edge: float, taper_width: float) -> np.ndarray:
    """The angles in `sa` of the edges (`[E]`) of a magnetic field along `z` that carries `flux` quanta through the
    box's face across `x` and `y`, in the symmetric gauge about the middle: the potential turns about the middle in the
    plane `xy`, read at each edge's own midpoint, the same at every height along `z`, and falls to nothing between
    `taper_edge - taper_width` and `taper_edge` of each side across the field from the middle."""
    shape = np.asarray(cubical.shape)
    tails = cubical.coordinates[cubical.elements[1][:, 0]].astype(float)      # [E, 3]
    along = (cubical.coordinates[cubical.elements[1][:, 1]] - cubical.coordinates[cubical.elements[1][:, 0]]) % shape   # [E, 3]
    midpoints = tails + 0.5 * along - shape / 2                               # [E, 3]
    ramp = np.clip((taper_edge * shape[:2] - np.abs(midpoints[:, :2])) / (taper_width * shape[:2]), 0.0, 1.0)
    window = (np.sin(0.5 * np.pi * ramp) ** 2).prod(axis=-1)                  # [E]
    turning = (-0.5 * midpoints[:, 1] * along[:, 0] + 0.5 * midpoints[:, 0] * along[:, 1]) * window   # [E]
    return 2 * np.pi * flux / shape[:2].prod() * turning


def leapfrog(cubical: Cubical, spacing: float, angles: np.ndarray, mass: float) -> tuple[ChainMap, Callable[[MultiChain, tuple], MultiChain]]:
    """The split of the leapfrog into its resting and moving halves, and its step as a function of the electron
    (`MultiChain`) and of the potential on the cells and the step's size together, for an electron of rest mass `mass`
    in the field whose angle along each edge is `angles` (`[E]`)."""
    covariant = planar.half_link_coboundary(cubical, angles)
    split = ChainMap.parity(cubical.n_elements) * (mv.t * Electron * mv.t.inverse())
    masses = MultiChain(*(mv.scalar(np.full((count, 1), mass)).field() for count in cubical.n_elements))
    rate = -mv.sa * planar.mass_well_hamiltonian(cubical, spacing, masses, covariant)

    def step_of(electron: MultiChain, parameter: tuple) -> MultiChain:
        # One step in the potential on the cells and of the size `parameter` holds, compiled once for every value of
        # both: each cell turned by half a step of its potential energy on either side of each half's update.
        potential, step = parameter
        half_turns = potential.map(lambda energy: ((mv.sa * (-0.5 * step)) * energy).exp())
        return exact_modes.time_link_stepped(rate, half_turns, split, step)(electron)

    return split, step_of


def pairing(left: MultiChain, right: MultiChain) -> Scalar:
    """The plain pairing of two electrons on the cells (`[] Scalar+`), each cell's components paired through
    `electron_metric` and summed over the cells of every grade."""
    return sum((electron_metric(held) & chain).select[0].sites.sum() for (_, held), (_, chain) in zip(left.items(), right.items()))


def correlations(start: MultiChain, step_of: Callable[[MultiChain, tuple], MultiChain], parameter: tuple,
                 n_steps: int) -> tuple[Scalar, Scalar]:
    """The pairings of the state `start` (`MultiChain`), and of its quarter turn `sa * start`, with the state after each
    of `n_steps` steps of `step_of` with `parameter`, from none on (`[n_steps] Scalar+` each): for an exact mode turning
    by `theta` a step, the pair of pairings turns by `theta` a step, so the spectrum of the pairs holds each level's
    turn, weighted by how much of `start` its modes hold. The rollout is one compiled loop."""
    turned = start.map(lambda chain: mv.sa * chain)

    def advance(state: MultiChain, _) -> tuple[MultiChain, tuple[Scalar, Scalar]]:
        return step_of(state, parameter), (pairing(start, state), pairing(turned, state))

    return jax.lax.scan(advance, start, None, length=n_steps)[1]
