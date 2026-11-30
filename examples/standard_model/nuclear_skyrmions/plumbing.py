"""Simplicial topologies on the three-sphere."""

from __future__ import annotations

from functools import cache

import numpy as np

from examples.util import shapes
from numga import Extensor, GAType
from numga.topology import Simplicial


# --- plumbing -------------------------------------------------------------------------
@cache
def spherical_polytope() -> tuple[Simplicial, np.ndarray]:
    """Cached 600-cell simplicial topology and vertex coordinates on the three-sphere."""
    return shapes.polytope((3, 3, 5))


@cache
def cubical_boundary(n_axis: int) -> tuple[Simplicial, np.ndarray]:
    """Cached hypercube boundary simplicial topology and unprojected vertex coordinates."""
    axis = np.linspace(-1, 1, n_axis)
    grid, coordinates = shapes.box([axis] * 4)
    boundary = grid.border
    keep, corners = np.unique(boundary.elements[-1], return_inverse=True)
    topology = Simplicial(len(keep), corners.reshape(boundary.elements[-1].shape))
    return topology, coordinates[keep]


def spherical_universe(mv, plane_type: GAType) -> tuple[Simplicial, Extensor]:
    """The regular 600-cell supplies unit-antinorm sites on the three-sphere and its closed tetrahedral topology."""
    topology, coordinates = spherical_polytope()
    return topology, mv(plane_type, coordinates).dual().field()


def cubical_universe(n_axis: int, focus: float, mv, plane_type: GAType) -> tuple[Simplicial, Extensor]:
    """A stereographically focused hypercube boundary places unit-antinorm sites on the three-sphere near the north pole."""
    topology, coordinates = cubical_boundary(n_axis)
    origin = mv.w.dual()                                             # [] Point-
    vertices = mv(plane_type, coordinates).dual().field()            # Point-[V]
    vertices = vertices / vertices.antinorm()                        # Point-[V]
    height = mv.w & vertices                                         # Scalar+[V]
    focus_squared = focus ** 2
    denominator = 1 + focus_squared + (1 - focus_squared) * height   # Scalar+[V]
    radial = origin * ((1 - focus_squared) + (1 + focus_squared) * height)   # Point-[V]
    transverse = 2 * focus * (vertices - origin * height)            # Point-[V]
    return topology, (radial + transverse) / denominator
