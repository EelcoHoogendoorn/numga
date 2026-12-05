"""This module computes electromagnetic field evolution on a periodic cubical topology using the Yee scheme.

The electromagnetic field is modelled as a staggered `MultiChain` cochain `photon` whose grade-1
entries hold electric circulation on primal edges and whose grade-2 entries hold magnetic flux on
primal faces, half a step apart in time. The coboundary `d` sums electric circulation around each
face to drive Faraday's law, while its adjugate weighted by the diagonal `hodge` map between primal
and dual cells drives the Ampère–Maxwell law on edges. Because `d * d == 0`, the vertex divergence
`(d.adjugate() * photon)[0]` stays zero across every step.
"""

from __future__ import annotations

from collections.abc import Iterator

from numga import Algebra, NumpyContext
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# The plane of space, and time.
ga = Algebra("x+y+t-")
mv = NumpyContext(ga).multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Plane = ga.gatype.vector()                                                    # Vector+
Spatial = Plane.derive.within(Algebra("x+y+"))                                # Vector+
Point = ga.gatype.antivector()                                                # Antivector-
Field = ga.gatype.bivector()                                                  # Bivector+
Patch = ga.gatype.antibivector()                                              # Antibivector-
# The observer's direction in time pairs to one with t because t squares to minus one.
time = -mv.t.dual()                                                           # [] Point-


# --- math -----------------------------------------------------------------------------
def hodge_map(topology: Cubical, face_patches: Patch, edge_steps: Point) -> ChainMap:
    """The diagonal Hodge duality map weights primal edges and faces by their dual-to-primal cell
    measures, relating the electromagnetic cochain to its dual excitation."""
    face_areas = face_patches.antinorm()                                      # Scalar+[F]
    # The region an edge and its dual edge span holds half of each face beside the edge.
    adjacent_areas = 0.5 * topology.incidence[2, 1].sum(axis=0).adjugate() * face_areas   # Scalar+[E]
    edge_weights = adjacent_areas / edge_steps.antinorm().squared()           # Scalar+[E]
    face_weights = 1.0 / face_areas                                           # Scalar+[F]
    return ChainMap.diagonal((None, edge_weights, face_weights))


def cell_rates(topology: Cubical, hodge: ChainMap, vertex_areas: Scalar) -> tuple[ChainMap, ChainMap]:
    """The two halves of the rate of an even field of `x+ y+ t-` held on the cells of `topology`, each cell holding the
    component on the blade it spans with `t` taken out, a scalar: the coboundary less its adjugate through the duality
    map `(t >> Scalar).dual_inverse()`, each cell weighed by the weight `hodge` gives it and each vertex by its area
    `vertex_areas` (`Scalar+[V]`). The first half updates the vertices and faces, held at whole steps, the second the
    edges, held half a step on."""
    duality = (mv.t >> Scalar).dual_inverse()                                 # [] Antiscalar- <- Scalar+
    weights = ChainMap.diagonal((vertex_areas, hodge[1, 1].diagonal(), hodge[2, 2].diagonal()))
    inverse_weights = ChainMap.diagonal((1.0 / vertex_areas, 1.0 / hodge[1, 1].diagonal(), 1.0 / hodge[2, 2].diagonal()))
    coboundary = topology.coboundary * Scalar
    rate = coboundary - inverse_weights * duality.inverse()(duality(weights * coboundary).adjugate())
    split = ChainMap.parity(topology.n_elements) * (mv.t * Scalar * mv.t.inverse())
    return 0.5 * (rate + split * rate), 0.5 * (rate - split * rate)


def photon_states(
    topology: Cubical,
    hodge: ChainMap,
    photon: MultiChain,
    step: float,
    n_steps: int,
    stride: int,
) -> Iterator[MultiChain]:
    """Yields the staggered electromagnetic cochain every `stride` leapfrog steps."""
    d = topology.coboundary
    inverse_edge_hodge = ChainMap.diagonal((None, 1.0 / hodge[1, 1].diagonal(), None))
    codifferential = inverse_edge_hodge * d.adjugate() * hodge
    yield photon
    for index in range(1, n_steps + 1):
        # Faraday's law advances magnetic flux on faces from electric circulation around each face boundary.
        photon = photon - step * (d * photon)
        # Ampère–Maxwell advances electric circulation on edges from the dual curl of magnetic excitation.
        photon = photon + step * codifferential(photon)
        if index % stride == 0:
            yield photon
