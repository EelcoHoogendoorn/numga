"""This module sets out the scene of the planar molecular orbitals: two nuclei along `x` either side of the middle of a periodic cubical torus in the plane, the places of the torus's cells, and the random start of the eigen-solve.

Every cell of the torus has its place at its middle, measured from the torus's middle vertex, and reads the nuclei's potential there. The nuclei sit either side of that vertex along `x`, so that the mirror of the torus in each of its axes carries the pair onto itself. The eigen-solve starts from random even elements of `t- s+ a+` on every cell under a Gaussian envelope at each nucleus, in every component of the field. The timing of the run is set here too: the step of the leapfrog at which a level closes one turn of its phase in the frames of a clip, and the length of a rollout that tells a level from its nearest neighbour.
"""

from __future__ import annotations

import numpy as np

from numga import Algebra
from numga.backend.jax import JaxContext
from numga.chains import MultiChain
from numga.topology import Cubical

# The plane, in which the cells and the nuclei have their places.
space = Algebra("x+y+")
smv = JaxContext(space, np.float32).multivector
Position = space.gatype.antivector()                                          # Antivector-

# Internal time-and-mass algebra `t-s+a+`, in which the eigen-solve's start is drawn.
ga = Algebra("t-s+a+")
ctx = JaxContext(ga, np.float32)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+

# Vertices along the bond and across it, and the length of an edge.
shape, spacing = (48, 40), 1.0
# The electron's mass, the charge of each nucleus, the radius over which each nucleus's Coulomb well is softened, a cell
# and a half, and the separation of the two nuclei along `x`.
electron_mass = 1.0
nuclear_charge = 0.4
nuclear_radius = 1.5
separation = 6.0
# The width of the eigen-solve's start around each nucleus.
seed_width = 3.0
# Shared animation cadence (40 ms / 25 fps, forward-only) and palette.
frame_duration_ms = 40
n_animation_colours = 256


# --- plumbing -------------------------------------------------------------------------
def cell_centres(cubical: Cubical, step: float) -> tuple[Position, ...]:
    """The middle of every cell of `cubical`, grade by grade (`Position-[V]`, `Position-[E]`, `Position-[F]`), measured from the torus's middle vertex, with edges of length `step`."""
    shape = np.asarray(cubical.shape)
    centres = []
    for grade in range(cubical.n_dim + 1):
        anchors = cubical.coordinates[cubical.anchors[grade]]                 # [N[grade], 2]
        # A cell reaches one step from its anchor to its far corner along each axis it spans.
        spans = (cubical.coordinates[cubical.elements[grade][:, -1]] - anchors) % shape   # [N[grade], 2]
        centres.append(smv.vector((anchors + 0.5 * spans - shape // 2) * step).dual().field())
    return tuple(centres)


def two_nuclei(separation: float) -> np.ndarray:
    """The places of two nuclei `separation` apart along `x`, either side of the torus's middle (`[2, 2]`)."""
    return np.array([[-0.5 * separation, 0.0], [0.5 * separation, 0.0]])


def looping_step(energy: Scalar, n_steps: int) -> float:
    """The time step at which a mode of `energy` (`[] Scalar+`), turning by `2 * arcsin(energy * step / 2)` each step, closes one turn of its phase in `n_steps` steps."""
    return float(2.0 * np.sin(np.pi / n_steps) / energy.to_array())


def rollout_length(gap: Scalar, step: float, n_gap_turns: float) -> int:
    """The steps of size `step` over which two phases whose energies lie `gap` apart (`[] Scalar+`) turn `n_gap_turns` times against each other: the length of a rollout that tells a level from the nearest level outside it."""
    return int(np.ceil(n_gap_turns * 2.0 * np.pi / (step * float(gap.to_array()))))


def seed_block(
    centres: tuple[Position, ...],
    nuclei: Position,
    width: float,
    n_seeds: int,
    seed: int,
) -> MultiChain:
    """Random even elements on every cell under a Gaussian envelope of `width` at each of `nuclei` (`[n_seeds] MultiChain`) start the eigen-solve in every component of the field."""
    rng = np.random.default_rng(seed)
    chains = []
    for centre in centres:
        offsets = centre[None] - nuclei                                       # [2] Position-[N[grade]]
        envelope = ctx.include_from_algebra((-0.5 * offsets.dot(offsets) / width ** 2).exp().sum(axis=0))
        noise = rng.normal(size=(n_seeds, len(centre.batch()), *Electron.structural_shape))
        chains.append(envelope * mv(Electron, noise).field())
    return MultiChain(*chains)
