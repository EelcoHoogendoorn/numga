# Topologies

This document is the reference for numga's topology module, which tracks how vertices connect into oriented simplicial and cubical elements across any dimension.

Both the concept and its implementation are independent of geometric algebra. A `Topology` stores only integer connectivity, with no coordinates or metric, so its `Sparse` incidence and `d[k]` operators run directly on plain NumPy arrays. Graded `ChainMap` operators act on `MultiChain` and `ChainMap` objects ([Fields and field maps](fields.md#graded-cochains)). Placing geometric objects on a `Simplicial` or `Cubical` topology lets that connectivity drive calculus on fields and cochains ([Discrete differential geometric algebra](../articles/ddga.md)) and GPU rendering ([WebGPU shaders and rendering](rendering.md)).

## Constructions and element tables

Stock constructors build standard combinatorics without fixing coordinates, using `'ij'` vertex ordering (last axis varying fastest) across dimensions:

| Constructor | Topology built |
| --- | --- |
| `Simplicial(n_vertices, simplices)` | arbitrary simplicial complex from vertex count and top-simplex indices (`orient_coherently(simplices)` aligns orientable components) |
| `Simplicial.grid(shape)`, `Simplicial.torus(shape)` | triangulated open boxes and periodic tori |
| `Simplicial.rings(n_rings, n_sectors)` | triangulated disc |
| `Simplicial.chains(lengths)`, `Simplicial.loops(lengths)` | open or closed polygonal curves |
| `Cubical(shape, periodic=True)`, `Cubical.torus(shape)`, `Cubical.grid(shape)` | cubical complex (periodic by default; `grid` sets `periodic=False`; boolean tuples mix periodic and open axes) |

```python
import numpy as np

from numga.topology import Cubical, Simplicial

# A 3-by-3 grid of vertices as eight triangles (`Simplicial`) and four quads (`Cubical`).
sheet = Simplicial.grid((3, 3))
quads = Cubical.grid((3, 3))
V, E, F = sheet.n_elements
print((V, E, F), sheet.elements[2][0].tolist(), quads.n_elements)
```

```text
(9, 16, 8) [1, 0, 4] (9, 12, 4)
```

`elements[k]` holds the vertex table of each `k`-element (`k = 0, ..., n_dim`). On a `Simplicial` topology, top simplices (`elements[-1]`) retain the caller's vertex order to fix orientation. Lower simplices are deduplicated in increasing vertex order with induced `+1` and `-1` facet signs. On a `Cubical` topology, each `k`-cube lists its `2 ** k` corners from its origin vertex in `'ij'` axis order. Negative dimension indices count down from `n_dim`, so `[-1, 0]` addresses top elements against vertices in any dimension.

## Incidences, orientation and boundaries

Every `Simplicial` and `Cubical` topology exposes unsigned incidences, local orientation signs, induced facet boundary signs and summed exterior derivatives:

| Property | Scope | Meaning |
| --- | --- | --- |
| `incidence_indices[n, m]` | `0 <= m < n <= n_dim` | integer array listing each `n`-element's `m`-element indices in `elements[m]` |
| `incidence[n, m]` | `0 <= m < n <= n_dim` | unsigned `0`/`1` `Sparse` map gathering the `m`-elements of each `n`-element |
| `oriented[n, m]` | `0 <= m < n <= n_dim` | `Sparse` incidence weighted `+1`/`-1` by match with stored vertex order in `elements[m]` |
| `boundary[k + 1, k]` | adjacent dimensions | `Sparse` facet incidence weighted by induced boundary sign (`-1` tail, `+1` head; `+1` along face winding; `+1` outward 3-cell faces) |
| `d[k]` | `0 <= k < n_dim` | discrete exterior derivative `boundary[k + 1, k].sum(axis=0)` (`d[k + 1] * d[k] == 0`; collected in `topology.coboundary`) |

On a single edge `[u, v]`, both endpoint vertices agree with their stored global vertex orientation, so `oriented[1, 0]` carries `+1` at both `u` and `v`. By contrast, `boundary[1, 0]` assigns the induced boundary signs `-1` at the tail `u` and `+1` at the head `v`, so summing across the two ends gives `d[0]` as head minus tail. These combinatorial vertex-order and boundary signs belong to the topology itself and stay distinct from algebraic intrinsic and extrinsic orientation ([Orientation in numga](orientation.md)).

Calling a numeric `Sparse` map on a NumPy array gathers values along its columns and sums into its rows, while multiplying two `Sparse` maps (`S * T`) composes them. On both `Simplicial` and `Cubical` topologies, every shared ridge cancels around the boundary of a boundary:

```python
labels = np.arange(float(V))
d0, d1 = quads.d
edge_jumps = d0(labels)                                                  # [E_quads]
print(np.allclose((d1 * d0).cells, 0), float(np.abs(d1(edge_jumps)).max()))
```

```text
True 0.0
```

On a `Simplicial` topology above dimension one, facet `i` omits corner `i`. Corner values gathered by `incidence[-1, 0]` therefore align column for column with the opposite-facet vertices gathered by `off[-1, 0]`. `on[n, m]` reads each sub-simplex's vertices sorted in increasing global index order, whereas `off[n, m]` keeps the parent simplex's local vertex order (unsorted):

```python
corners = sheet.incidence[-1, 0](labels)                                 # [3, F]
opposite = sheet.off[-1, 0](labels)                                      # [2, 3, F]
print(corners[:, 0].astype(int).tolist())
print(opposite[:, :, 0].astype(int).tolist())
```

```text
[1, 0, 4]
[[0, 1, 1], [4, 4, 0]]
```

On triangle `0` (`[1, 0, 4]`), vertex `1` stands opposite edge `[0, 4]`, vertex `0` opposite `[1, 4]`, and vertex `4` opposite `[1, 0]` in the triangle's local vertex order.

## Subsets, border and restriction

Elements on the topological border and elements strictly inside are listed by index in `exterior[k]` and `interior[k]`. Passing an index array to `reading(indices, k)` builds a `Sparse` restriction map to that subset, and its `.adjugate()` scatters subset values back onto the full topology:

```python
free = sheet.reading(sheet.interior[0], 0)                               # [V_free <- V]
print(free(labels).astype(int).tolist())
print(free.adjugate()(np.array([99.0])).astype(int).tolist())
```

```text
[4]
[0, 0, 0, 0, 99, 0, 0, 0, 0]
```

On a `Simplicial` topology, two sub-topology helpers build standalone simplicial complexes on the same vertex numbering:

* `simplicial.border`: outward-oriented `(n_dim - 1)`-dimensional `Simplicial` topology of facets incident to a single top simplex.
* `simplicial.subset(selection, k)`: `Simplicial` sub-topology of chosen `k`-simplices (by index array or boolean mask), preserving the parent vertex numbering.

## The combinatorial dual

Every `Simplicial` and `Cubical` topology has a combinatorial dual (`topology.dual`, an instance of `Dual`) that reverses grading by codimension. Each top element becomes a dual vertex, each facet a dual edge, each codimension-two ridge a dual face, and each primal vertex a dual cell.

`Dual.incidence` exposes only `[1, 0]`, selecting each dual edge's tail and head dual vertices (leaving one end empty on border facets). Because dual polytopes above edges can have variable face counts, higher dual degrees work through coboundary operators directly as the adjugates of the complementary primal coboundaries (`dual.d[k] == topology.d[n_dim - 1 - k].adjugate()`):

```python
dual = sheet.dual
print(dual.n_elements)
# `dual.d[0]` takes differences across shared edges; `dual.d[1]` sums edge fluxes out of each vertex's dual cell.
print(float(dual.d[1](np.ones(E)).sum()))
```

```text
(8, 16, 9)
0.0
```

Every edge enters its tail's dual cell with `-1` and its head's dual cell with `+1`, so the net flux summed across all dual cells vanishes identically.

## Products, cones and refinement

Existing topologies combine, extrude and refine through topological operations:

| Operation | Result |
| --- | --- |
| `simplicial.cone()` | `(n_dim + 1)`-dimensional cone to one added apex vertex, adding one `(k + 1)`-simplex per existing `k`-simplex (interior lower simplices included) |
| `simplicial.product(path)` | staircase prism extrusion along a 1D `path` topology in `'ij'` vertex order |
| `cubical.product(other)` | Cartesian product of two `Cubical` topologies concatenating shapes and periodicities |
| `orient_coherently(simplices)` | top-simplex array with connected orientable components aligned across shared facets |
| `simplicial.loop_subdivided(is_pinned, n_steps)` | refined triangulated `Subdivided` surface with coarse-to-fine `Sparse` map `.subdivision` of shape `(V_refined, V_coarse)` |

```python
torus = Simplicial.torus((4, 4))
channel = Cubical.grid((3,)).product(Cubical.torus((4, 4)))
disc = Simplicial.rings(2, 6)
slab = disc.product(Simplicial.chains([2]))
refined = disc.loop_subdivided(np.zeros(disc.n_elements[0], dtype=bool), n_steps=2)

print(torus.is_closed, torus.is_oriented, torus.is_manifold, torus.euler_characteristic)
print(channel.n_dim, channel.is_closed, disc.border.n_elements[-1], np.allclose((slab.d[2] * slab.d[1]).cells, 0))
print(refined.n_elements, refined.subdivision.shape)
```

```text
True True True 0
3 False 6 True
(157, 444, 288) (157, 13)
```

## Fields and cochains on a topology

Numeric `Sparse` maps support multiplication (`*`) and calling (`()`). When a `Sparse` map meets an `Extensor` field ([Fields and field maps](fields.md)), its plain-number weights promote to extrinsic `Scalar+` cells, and the resulting typed `SparseExtensor` supports `*`, `^`, `|`, and `&`. Placing projective points on `sheet` turns `incidence[-1, 0]` and `off[-1, 0]` directly into each triangle's simplex gradients and assembled gradient operator. The three local corners sit on a leading batch axis `[3]`, while the `F` triangles form the field site axis `[F]`:

```python
from numga import NumpyContext
from numga.algebras import PGA2D
from numga.sparse import spdiag

mv = NumpyContext(PGA2D).multivector
Scalar = PGA2D.gatype.scalar()                                           # Scalar+

rows, cols = np.divmod(np.arange(V), 3)
points = mv.point(np.column_stack([rows, cols]).astype(float)).field()   # Point-[V]
triangle_corners = sheet.incidence[-1, 0] * points                       # [3] Point-[F]
tails, heads = sheet.off[-1, 0] * points                                 # [3] Point-[F], [3] Point-[F]

sides = tails & heads                                                    # [3] Antibivector-[F]
gradients = sides / (sides & triangle_corners)                           # [3] Plane+[F]
gradient = (spdiag(gradients * Scalar) * sheet.incidence[-1, 0]).sum(axis=0)  # (Plane+ <- Scalar+)[F <- V]

potential = (2 * mv.x + 3 * mv.y + mv.w) & points                        # Scalar+[V]
print(gradient(potential).batch()[0].formula())
```

```text
out[x] = 2
out[y] = 3
out[w] = 1
```

Pulling a per-simplex material map back through `gradient.adjugate()` (`gradient.adjugate()(material(gradient))`) assembles coupled operators across any dimension and signature, as developed in [Discrete differential geometric algebra](../articles/ddga.md). Where a physical quantity is instead modelled as a cochain integrated over topological elements, `MultiChain` and `ChainMap` (`numga.chains`, [Graded cochains](fields.md#graded-cochains)) group degrees `0, ..., n_dim` on any `Topology` so `topology.coboundary` acts identically across `Simplicial`, `Cubical` and `Dual` topologies.
