"""Combinatorial `Simplicial`, `Cubical`, `Dual`, and `Subdivided` topologies (`numga.topology`)
and placed domain helpers (`examples.util.shapes`): exact boundary nilpotency across dimensions,
`'ij'` `grid` and `torus` symmetry, borders, orientation, manifoldness, duals, Loop subdivision,
cochain Yee electrodynamics on `[E]` and `[F]`, and co-located cubical corner-frame pullbacks via
`incidence[-1, 0]`."""

from __future__ import annotations

from functools import reduce
from operator import add

import numpy as np
import pytest

from examples.util import shapes
from numga import Algebra, NumpyContext, stack
from numga.algebras import VGA3D
from numga.sparse import spdiag
from numga.topology import Cubical, Dual, Simplicial, Subdivided, Topology, orient_coherently, reverse_orientation


def test_boundaries_of_boundaries_vanish_across_dimensions():
    path = Simplicial.chains([4])
    torus = Simplicial.torus((6, 5))
    cube_tets = np.array([[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]])
    solid = Simplicial(8, cube_tets)
    simplex_4 = Simplicial(5, [[0, 1, 2, 3, 4]])

    for topology in (torus, solid, simplex_4):
        assert isinstance(topology, Topology)
        for k in range(topology.n_dim - 1):
            np.testing.assert_allclose((topology.d[k + 1] * topology.d[k]).cells, 0.0, atol=0.0)
    assert path.n_dim == 1 and path.n_elements == (4, 3)


def test_simplicial_and_cubical_grid_and_torus_across_1d_to_4d():
    pytest.importorskip("scipy")
    for shape in ((4,), (3, 4), (3, 3, 4), (3, 3, 3, 3)):
        simp_grid = Simplicial.grid(shape)
        cub_grid = Cubical.grid(shape)
        simp_torus = Simplicial.torus(shape)
        cub_torus = Cubical.torus(shape)

        assert simp_grid.n_dim == cub_grid.n_dim == len(shape)
        assert simp_grid.n_elements[0] == cub_grid.n_elements[0] == int(np.prod(shape))
        assert simp_torus.n_elements[0] == cub_torus.n_elements[0] == int(np.prod(shape))
        assert simp_grid.is_oriented and simp_grid.is_manifold and not simp_grid.is_closed
        assert cub_grid.is_oriented and cub_grid.is_manifold and not cub_grid.is_closed
        assert simp_torus.is_oriented and simp_torus.is_manifold and simp_torus.is_closed
        assert cub_torus.is_oriented and cub_torus.is_manifold and cub_torus.is_closed
        assert simp_grid.euler_characteristic == cub_grid.euler_characteristic == 1
        assert simp_torus.euler_characteristic == cub_torus.euler_characteristic == 0

        # Every simplex of `Simplicial.grid(shape)` has strictly positive Jacobian in `'ij'` coordinates.
        axes = [np.arange(float(n)) for n in shape]
        coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))
        np.testing.assert_array_equal(coords, cub_grid.coordinates.astype(float))
        edges = coords[simp_grid.elements[-1][:, 1:]] - coords[simp_grid.elements[-1][:, :1]]
        assert np.all(np.linalg.det(edges) > 0)


def test_border_closedness_orientation_and_manifoldness():
    pytest.importorskip("scipy")
    tet_faces = orient_coherently(np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]))
    tet = Simplicial(4, tet_faces)
    assert tet.is_closed and tet.is_oriented and tet.is_manifold
    assert tet.n_components == 1 and tet.euler_characteristic == 2
    assert len(tet.border.elements[-1]) == 0

    mobius = Simplicial(8, np.array([
        [0, 2, 3], [0, 3, 1],
        [2, 4, 5], [2, 5, 3],
        [4, 6, 7], [4, 7, 5],
        [6, 1, 0], [6, 0, 7],
    ]))
    assert mobius.is_manifold and not mobius.is_closed and not mobius.is_oriented
    assert mobius.euler_characteristic == 0
    assert mobius.border.is_closed and mobius.border.n_components == 1

    pinched = Simplicial(5, np.array([[0, 1, 2], [0, 3, 4]]))
    assert not pinched.is_manifold and pinched.n_components == 2
    fin = Simplicial(5, np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]]))
    assert not fin.is_manifold
    assert not Simplicial(4, np.array([[0, 1, 2], [0, 1, 3]])).is_oriented
    assert Simplicial(4, np.array([[0, 1, 2], [1, 0, 3]])).is_oriented


def test_the_dual_and_the_subdivision_act_on_fields():
    pytest.importorskip("scipy")
    mv = NumpyContext(VGA3D).multivector
    coarse = Simplicial(4, orient_coherently(np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])))
    dual = coarse.dual
    assert isinstance(dual, Dual) and isinstance(dual, Topology)
    rng = np.random.default_rng(0)
    values = mv.scalar(rng.normal(size=(dual.n_elements[0], 1))).field()      # Scalar+[dual vertices]
    tails, heads = dual.incidence[1, 0] * values
    np.testing.assert_allclose((heads - tails).kernel, (dual.d[0] * values).kernel, atol=1e-12)
    np.testing.assert_allclose((dual.d[1] * (dual.d[0] * values)).kernel, 0.0, atol=1e-12)

    pinned = np.array([True, False, False, False])
    finer = coarse.loop_subdivided(pinned, 2)
    assert isinstance(finer, Subdivided) and isinstance(finer, Simplicial)
    assert len(finer.steps) == 2 and finer.is_closed and finer.is_oriented and finer.is_manifold
    coords = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    points = mv.vector(coords).dual().field()
    composed = finer.subdivision * points
    stepwise = finer.steps[1] * (finer.steps[0] * points)
    np.testing.assert_allclose(composed.kernel, stepwise.kernel, atol=1e-12)
    np.testing.assert_allclose(composed.batch()[0].kernel, points.batch()[0].kernel, atol=1e-12)


def test_cone_and_product_preserve_orientation_and_manifoldness():
    pytest.importorskip("scipy")
    loop = Simplicial.loops([6])
    disk = loop.cone()
    assert disk.n_dim == 2 and disk.is_oriented and disk.is_manifold and not disk.is_closed
    assert disk.euler_characteristic == 1
    np.testing.assert_array_equal(reverse_orientation(reverse_orientation(disk.elements[-1])), disk.elements[-1])

    cylinder = loop.product(Simplicial.chains([3]))
    assert cylinder.n_dim == 2 and cylinder.is_oriented and cylinder.is_manifold and cylinder.euler_characteristic == 0


def test_cubical_incidences_boundaries_duals_and_mixed_products():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)

    torus_3d = Cubical.torus((3, 4, 5))
    box_3d = Cubical.grid((3, 4, 5))
    cylinder_3d = Cubical.grid((3, 4)).product(Cubical.torus((5,)))
    kk_4d = Cubical.grid((3, 2, 2)).product(Cubical.torus((3,)))

    assert torus_3d.n_elements == (60, 180, 180, 60)
    assert box_3d.n_elements == (60, 133, 98, 24)
    assert len(box_3d.interior[0]) == 6 and len(box_3d.exterior[0]) == 54
    assert len(box_3d.exterior[2]) == 52 and len(box_3d.interior[2]) == 46
    assert not cylinder_3d.is_closed and cylinder_3d.is_oriented and cylinder_3d.euler_characteristic == 0
    assert kk_4d.n_dim == 4 and not kk_4d.is_closed and kk_4d.is_oriented and kk_4d.euler_characteristic == 0

    expected_subcounts = {
        (1, 0): 2,
        (2, 0): 4, (2, 1): 4,
        (3, 0): 8, (3, 1): 12, (3, 2): 6,
        (4, 0): 16, (4, 1): 32, (4, 2): 24, (4, 3): 8,
    }
    for cubical in (torus_3d, box_3d, cylinder_3d, kk_4d):
        for k in range(cubical.n_dim - 1):
            np.testing.assert_allclose((cubical.d[k + 1] * cubical.d[k]).cells, 0.0, atol=0.0)
        assert len(cubical.coboundary * cubical.coboundary) == 0
        for n in range(1, cubical.n_dim + 1):
            for m in range(n):
                inc = cubical.incidence[n, m]
                assert inc.shape == (cubical.n_elements[n], cubical.n_elements[m])
                assert inc.cells.shape[0] == expected_subcounts[(n, m)]
                np.testing.assert_allclose(inc.sum(axis=0)(np.ones(cubical.n_elements[m])), expected_subcounts[(n, m)])

        dual = cubical.dual
        assert dual.n_elements == cubical.n_elements[::-1]
        for k in range(dual.n_dim - 1):
            np.testing.assert_allclose((dual.d[k + 1] * dual.d[k]).cells, 0.0, atol=0.0)
        dual_vals = rng.normal(size=dual.n_elements[0])
        tails, heads = dual.incidence[1, 0](dual_vals)
        interior_facets = cubical.interior[-2]
        np.testing.assert_allclose((heads - tails)[interior_facets], dual.d[0](dual_vals)[interior_facets], atol=1e-13)

        # Cyclic 2-face walk `(out, on, back, home)` matches `d[1]` identically.
        edge_vals = rng.normal(size=cubical.n_elements[1])
        out, on, back, home = cubical.incidence[2, 1]
        np.testing.assert_allclose(
            out(edge_vals) + on(edge_vals) - back(edge_vals) - home(edge_vals),
            cubical.d[1](edge_vals),
            atol=1e-13,
        )


def test_cochain_yee_and_colocated_corner_frame_pullback_on_cubical():
    # 1. Cochain Yee on a 3D Cubical.torus conserves `d[2] * magnetic == 0` and Gauss `d[0].adjugate() * electric == 0`.
    ga = Algebra("x+y+z+")
    mv = NumpyContext(ga).multivector
    Scalar = ga.gatype.scalar()
    Plane = ga.gatype.vector()
    Point = ga.gatype.antivector()

    cubical, coords, _, _ = shapes.cubical_torus((4, 4, 4), (4.0, 4.0, 4.0))
    curl = cubical.d[1]
    rng = np.random.default_rng(7)
    # Initialize divergence-free electric (`curl.adjugate() * stream`) and magnetic (`curl * potential`) cochains.
    electric = curl.adjugate() * mv.scalar(rng.normal(size=(cubical.n_elements[2], 1))).field()  # Scalar+[E]
    magnetic = curl * mv.scalar(rng.normal(size=(cubical.n_elements[1], 1))).field()             # Scalar+[F]
    step = 0.2
    for _ in range(10):
        magnetic = magnetic - step * (curl * electric)
        electric = electric + step * (curl.adjugate() * magnetic)
    np.testing.assert_allclose((cubical.d[2] * magnetic).to_array(), 0.0, atol=1e-13)
    np.testing.assert_allclose((cubical.d[0].adjugate() * electric).to_array(), 0.0, atol=1e-13)

    # 2. Co-located corner-frame pullback via `incidence[-1, 0]` reproduces exact anisotropic quadratic energy `(g & K(g)) * V`.
    box_2d, coords_2d = shapes.cubical_box([np.linspace(-1.0, 2.0, 4), np.linspace(0.0, 2.0, 3)])
    ga2 = Algebra("x+y+")
    mv2 = NumpyContext(ga2).multivector
    Plane2, Scalar2 = ga2.gatype.vector(), ga2.gatype.scalar()
    positions = mv2.vector(coords_2d).dual().field()                              # Point-[V]
    inc = box_2d.incidence[2, 0]                                                  # [4] Scalar[F <- V]
    corners = inc * positions                                                     # [4] Point-[F]
    # At each corner `c in 0..3`, its two incident quad edges `(c ^ 2, c ^ 1)` define the local Plane+ corner frame.
    corner_slopes = []
    for c in range(4):
        e0 = corners[c ^ 2] - corners[c]                                          # Point-[F]
        e1 = corners[c ^ 1] - corners[c]                                          # Point-[F]
        area2 = e0 & e1                                                           # Antiscalar-[F]
        g0 = -e1 / area2                                                          # Plane+[F]: g0 & e0 == 1, g0 & e1 == 0
        g1 = e0 / area2                                                           # Plane+[F]: g1 & e0 == 0, g1 & e1 == 1
        slope_c = (spdiag(g0) * (inc[c ^ 2] - inc[c]) + spdiag(g1) * (inc[c ^ 1] - inc[c])) * Scalar2
        corner_slopes.append((slope_c, area2.norm()))
    tilt = (mv2.xy * (-0.35)).exp()
    axes2 = tilt >> stack((mv2.x, mv2.y)).dual()                                  # [2] Point-
    conductivity = (axes2 * np.array([2.5, 0.7]) * (Plane2 & axes2)).sum(axis=0)  # Point- <- Plane+
    conduction = reduce(
        add,
        (slope.adjugate()(spdiag(cell_vol * conductivity)(slope)) for slope, cell_vol in corner_slopes),
    ) / 4
    # On any linear temperature field `T(x) = grad_true & x`, total dissipated power equals `(grad_true & K(grad_true)) * area`.
    grad_true = 1.3 * mv2.x - 0.8 * mv2.y                                         # Plane+
    temperature = grad_true & positions                                           # Scalar+[V]
    power = (temperature & conduction(temperature)).sites.sum()
    expected = (grad_true & conductivity(grad_true)) * (3.0 * 2.0)
    np.testing.assert_allclose(power.to_array(), expected.to_array(), atol=1e-13)
