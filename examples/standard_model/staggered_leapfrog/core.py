"""This module steps a field on the cells of a cubical torus of any dimension by a staggered leapfrog.

The field is modelled as an element of the internal algebra `t- s+ a+` on every cell of a periodic `Cubical` torus,
each component on the cell its spatial blade spans: even for the electron, odd or of every grade for the other fields
the same lines step. The derivative is the coboundary, with a rotor in `sa` on every edge for a magnetic potential, less
the same coboundary run back by its adjugate through the duality map `(t >> Field).dual_inverse()`, and a mass that
varies from cell to cell enters through `parity * (t * Field * (mass * s))`. The rate maps each half of the split
`parity * (t * Field * t.inverse())` into the other, so the leapfrog updates one half from the other alone and keeps the
scalar part of `duality(field) & (field + step * rate_moving(field))` constant. An electric potential turns each cell
in place in `sa` by half a step's energy on either side of each half's update, and that step keeps the same form with
the half turns applied to the field inside the pairing, `duality(field) & (half_turns * field + step *
rate_resting(field))`, the resting half stepped first. Along a compact direction the coboundary's differences can be
scaled from place to place, which leaves the derivative skew. Placed on the blades of the cells it sits on, times `t`
on the odd ones, a field is one even element of space joined with the internal algebra, and the derivative is `-t`
times the geometric product of the vector of the axes, each weighed by the difference across an edge along it, with
that element.
"""

from __future__ import annotations

from collections.abc import Iterator

from numga import Algebra, Extensor, NumpyContext, stack
from numga.chains import ChainMap, MultiChain
from numga.gatype import GAType
from numga.topology import Cubical

# Internal time-and-mass algebra `t-s+a+`: charge turns in `sa`, mass acts through `t` and `s`.
ga = Algebra("t-s+a+")
ctx = NumpyContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+
OddField = ga.gatype.odd()                                                    # Odd+
FullField = ga.gatype.full()                                                  # Full+
PhaseRotor = (mv.scalar() + mv.sa).gatype                                     # Rotor+

# Positive-definite duality map: `(electron_duality(e) & e).select[0]` is the density of `e`.
electron_duality = (mv.t >> Electron).dual_inverse()                          # [] Even- <- Even+

# Space joined with the internal algebra: a field placed on the blades of the cells it sits on, times `t` on the odd
# ones, is one even element of it, and a cell holds the part of that element on its own blade.
joined = Algebra("x+y+z+") * ga
jctx = NumpyContext(joined)
jmv = jctx.multivector
Placed = joined.gatype.even()                                                 # Even+
Held = Placed.derive.within(ga)                                               # Even+
joined_axes = stack((jmv.x, jmv.y, jmv.z))                                    # [3] Vector+


# --- math -----------------------------------------------------------------------------
def leapfrog(cubical: Cubical, covariant: ChainMap, Field: GAType, masses: MultiChain, spacing: float
             ) -> tuple[ChainMap, ChainMap, ChainMap]:
    """The split of a field of `Field` on the cells of `cubical` into the halves the leapfrog updates in turn, and the
    two terms of its rate: the derivative from the coboundary `covariant` and the mass `masses`
    (`MultiChain(Scalar+)`) on each cell."""
    duality = (mv.t >> Field).dual_inverse()                                  # [] Field- <- Field+
    # Run back through the duality map, the coboundary lowers the dimension of a cell that it raises.
    codifferential = duality.inverse()(duality(covariant).adjugate())
    parity = ChainMap.parity(cubical.n_elements)
    split = parity * (mv.t * Field * mv.t.inverse())
    dirac = (covariant - codifferential) / spacing
    mass_term = parity * ChainMap.diagonal(masses * (mv.t * Field * mv.s))
    return split, dirac, mass_term


def scaled_coboundary(cubical: Cubical, Field: GAType, compact: MultiChain, shrink: MultiChain) -> ChainMap:
    """The coboundary of `cubical` with its differences across the compact direction scaled by `shrink`
    (`MultiChain(Scalar+)`): those that take a cell that does not span the compact direction to one that does, the
    cells `compact` marks (`MultiChain(Scalar+)`)."""
    coboundary = cubical.coboundary * Field
    spanning = ChainMap.diagonal(compact)
    across = spanning * coboundary * (ChainMap.identity(cubical.n_elements) - spanning)
    return coboundary - across + ChainMap.diagonal(shrink) * across


def field_states(field: MultiChain, split: ChainMap, rate: ChainMap, step: float, n_steps: int, stride: int
                 ) -> Iterator[MultiChain]:
    """Yields `field` every `stride` leapfrog steps under `rate`, the moving half of `split` stepped first."""
    rate_moving = 0.5 * (rate - split * rate)
    rate_resting = 0.5 * (rate + split * rate)
    yield field
    for index in range(1, n_steps + 1):
        field = field + step * rate_moving(field)
        field = field + step * rate_resting(field)
        if index % stride == 0:
            yield field


def time_link_states(electron: MultiChain, split: ChainMap, rate: ChainMap, half_turns: MultiChain, step: float,
                     n_steps: int, stride: int) -> Iterator[MultiChain]:
    """Yields `electron` every `stride` leapfrog steps under `rate` and the `half_turns` of a potential on the edges
    along time (`MultiChain(Rotor+)`), the resting half of `split` stepped first."""
    yield electron
    for index in range(1, n_steps + 1):
        resting = 0.5 * (electron + split(electron))
        moving = 0.5 * (electron - split(electron))
        resting = half_turns * (half_turns * resting + step * rate(moving))
        moving = half_turns * (half_turns * moving + step * rate(resting))
        electron = resting + moving
        if index % stride == 0:
            yield electron


def largest_rate(rate: ChainMap, probe: MultiChain, n_iterations: int) -> Scalar:
    """The largest rate at which an electron turns under `rate` (`[] Scalar+`), read on the electron that `rate`
    applied twice stretches most, found by applying it again and again to `probe`."""
    for _ in range(n_iterations):
        probe = rate(rate(probe))
        probe = probe / (electron_duality(probe) & probe).select[0].square_root()
    return (electron_duality(rate(probe)) & rate(probe)).select[0].square_root()


def squared_frequencies(split: ChainMap, rate: ChainMap, step: float, waves: MultiChain) -> Scalar:
    """The squared frequency of each wave of `waves` read from the turn of one leapfrog step (`[...] Scalar+`): a step
    and a step back add to `2 - (step * frequency)**2` times a wave that turns at one frequency."""
    rate_moving = 0.5 * (rate - split * rate)
    rate_resting = 0.5 * (rate + split * rate)
    stepped = (1 + step * rate_resting) * (1 + step * rate_moving)
    stepped_back = (1 - step * rate_moving) * (1 - step * rate_resting)
    turned = (electron_duality(waves) & (stepped + stepped_back)(waves)).select[0] / (electron_duality(waves) & waves).select[0]
    return (2 - turned) / step ** 2


# --- plumbing -------------------------------------------------------------------------
def half_densities(field: MultiChain, cubical: Cubical, split: ChainMap, duality: Extensor) -> Scalar:
    """The densities of the resting and the moving half of `field` under `duality`, each cell's shared among its
    corners (`[2] Scalar+[V]`)."""
    halves = (0.5 * (field + split(field)), 0.5 * (field - split(field)))
    return stack([
        (cubical.vertex_average.adjugate() * half.map(lambda chain: (duality(chain) & chain).select[0]))[0]
        for half in halves
    ])
