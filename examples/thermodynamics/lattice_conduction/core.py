"""This module computes heat conduction through a crystal whose axes are turned against a cubical grid.

On a cubical topology, each corner of a quadrilateral has two incident edges whose reciprocal planes
pair with those edges to one and zero, reading the temperature slope at that corner directly from
vertex temperatures. The crystal's conductivity is modelled as a duality map from temperature slopes
to heat fluxes, and the conduction operator pulls that map back through the corner slopes and
averages over each quadrilateral's four corners on arbitrary quadrilateral geometries with insulated
boundaries.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from numga import Algebra, NumpyContext, stack
from numga.sparse import SparseExtensor, spdiag
from numga.topology import Cubical

ga = Algebra("x+y+")
mv = NumpyContext(ga).multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Antiscalar = ga.gatype.antiscalar()                                           # Antiscalar-
Plane = ga.gatype.vector()                                                    # Vector+
Point = ga.gatype.antivector()                                                # Antivector-
Conductivity = ga.gatype((Point, Plane))

axes = stack((mv.x, mv.y))                                                    # [2] Plane+


# --- math -----------------------------------------------------------------------------
def crystal_conductivity(tilt: float, conductivities: np.ndarray) -> Conductivity:
    """The crystal conductivity map sends a temperature slope to a heat flux by summing each turned
    crystal axis weighted by its conductivity and by the slope read along it."""
    turn = (mv.xy * (-tilt / 2)).exp()                                        # [] Rotor+
    directions = (turn >> axes).dual()                                        # [2] Point-
    return (directions * conductivities * (Plane & directions)).sum(axis=0)


def conduction(
    topology: Cubical, positions: Point, conductivity: Conductivity,
) -> tuple[SparseExtensor, Scalar]:
    """The conduction operator and vertex control areas pull the crystal's conductivity back through
    the reciprocal corner frames of every quadrilateral and average across its four corners."""
    corners = topology.incidence[2, 0]                                        # [4] Scalar+[F <- V]
    corner_points = corners * positions                                       # [4] Point-[F]
    # Each quad corner index encodes its (axis 0, axis 1) bits, so flipping bit 1 or bit 0 steps along that axis.
    other_0, other_1 = np.arange(4) ^ 2, np.arange(4) ^ 1
    first_edges = corner_points[other_0] - corner_points                      # [4] Point-[F]
    second_edges = corner_points[other_1] - corner_points                     # [4] Point-[F]
    signed_areas = first_edges & second_edges                                 # [4] Scalar-[F]
    # Reciprocal planes satisfy first_gradients & first_edges == 1 and second_gradients & second_edges == 1.
    first_gradients = -second_edges / signed_areas                            # [4] Plane+[F]
    second_gradients = first_edges / signed_areas                             # [4] Plane+[F]
    slope = (
        spdiag(first_gradients) * (corners[other_0] - corners)
        + spdiag(second_gradients) * (corners[other_1] - corners)
    ) * Scalar                                                                # [4] (Plane+ <- Scalar+)[F <- V]
    corner_areas = signed_areas.norm()                                        # [4] Scalar+[F]
    dual_areas = (corners.adjugate() * (corner_areas / 4)).sum(axis=0)        # Scalar+[V]
    at_corners = slope.adjugate()(spdiag(corner_areas * conductivity)(slope)) # [4] (Antiscalar- <- Scalar+)[V <- V]
    return at_corners.mean(axis=0), dual_areas


def heated_states(
    conduction_map: SparseExtensor,
    dual_areas: Scalar,
    capacity: float,
    heating: Antiscalar,
    step: float,
    n_steps: int,
) -> Iterator[Scalar]:
    """Yields the temperature across the grid after each step in time from a cold start under steady
    heating."""
    stored = (capacity / step) * dual_areas * Scalar.dual()                   # (Antiscalar- <- Scalar+)[V <- V]
    implicit = conduction_map + stored                                        # (Antiscalar- <- Scalar+)[V <- V]
    temperature = 0 * heating.dual_inverse()                                  # Scalar+[V]
    yield temperature
    for _ in range(n_steps):
        temperature = implicit.solve(stored(temperature) + heating)           # Scalar+[V]
        yield temperature
