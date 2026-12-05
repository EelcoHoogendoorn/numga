"""Simplicial topologies on the three-sphere."""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import numpy as np

from examples.util import shapes
from numga import Extensor, GAType
from numga.topology import Simplicial


class ReferenceTetTables(NamedTuple):
    """Combinatorial incidence and face-quadrature tables for one reference tetrahedron."""

    pair_from_edge: np.ndarray
    face_corners: np.ndarray
    face_to_corner: np.ndarray
    face_parity: np.ndarray
    face_quadrature: np.ndarray
    face_weights: np.ndarray


@cache
def reference_tet_tables() -> ReferenceTetTables:
    """Pairwise edge-to-corner signs and three-point face-quadrature tables on one reference tetrahedron."""
    reference_tet = Simplicial(4, [[0, 1, 2, 3]])
    ref_tails, ref_heads = reference_tet.corners[3, 1]
    tail_basis, head_basis = np.eye(4)[ref_tails], np.eye(4)[ref_heads]
    pair_from_edge = (
        tail_basis[:, :, None] * head_basis[:, None, :] - head_basis[:, :, None] * tail_basis[:, None, :]
    ).transpose(1, 2, 0)                                             # [4, 4, 6]
    face_corners = reference_tet.corners[3, 2]                       # [3, 4]
    face_to_corner = (face_corners[None, :, :] == np.array([0, 1, 2, 3])[:, None, None]).astype(float)   # [4, 3, 4]
    face_parity = reference_tet.orientation[2][0]                    # [4]
    face_quadrature = np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])   # [3, 3]
    face_weights = np.full(3, 1 / 6)                                 # [3]
    return ReferenceTetTables(
        pair_from_edge=pair_from_edge,
        face_corners=face_corners,
        face_to_corner=face_to_corner,
        face_parity=face_parity,
        face_quadrature=face_quadrature,
        face_weights=face_weights,
    )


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
