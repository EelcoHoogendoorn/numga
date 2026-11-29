"""Combinatorial topologies store integer connectivity alone and belong to no geometric algebra, so
their plain-number `Sparse` and graded `ChainMap` operators act linearly on fields and cochains in
any algebra while preserving their `GAType`.

`Topology` provides the grade-indexed operator surface shared by `Simplicial` and `Cubical`
topologies: `incidence` selects the `m`-elements of each `n`-element, `boundary` weights facets by
their induced `+1` and `-1` orientation, summing over facets gives the discrete exterior derivative
`d` (`d[k + 1] * d[k] == 0`), `coboundary` collects `d` into one shift-`+1` `ChainMap`, `anchor` and
`vertex_average` lift vertex fields across all grades, `coboundary_edges` and `shifted_coboundary`
index anchor-shifting incidences for parallel transport and discrete Noether edge fluxes, `exterior`
and `interior` separate elements on the topological border from elements strictly inside, and
`reading` restricts or scatters values on chosen subsets via `.adjugate()`. Negative dimension
indices count down from `n_dim` so `[-1, 0]` couples top elements to vertices in any dimension.

`Simplicial` builds an oriented simplicial topology from a vertex count and top simplices (edges,
triangles, tetrahedra, or higher-dimensional simplices), keeping the caller's vertex order on top
simplices to fix their orientation while deduplicating lower simplices in sorted vertex order. Above
dimension one, facet `i` stands opposite corner `i` so corner values and opposite-facet simplex
gradients align along the local batch axis. `orient_coherently` aligns connected orientable
components across a two-sheeted orientation cover, `cone` and `product` extend topologies in
dimension, `.grid(shape)` and `.torus(shape)` triangulate open and periodic grids in any dimension
with `'ij'` vertex ordering, and `loop_subdivided` composes coarse-to-fine Loop refinement maps on
triangulated surfaces.

`Cubical` builds an `n`-dimensional cubical topology over `shape` vertices with periodic
(`Cubical.torus(shape)`), open (`Cubical.grid(shape)`), or mixed (`cubical.product(other)`) axes in
the same `'ij'` vertex ordering, exposing the identical `Topology` and `ChainMap` interface without
coordinates or array rolling.

`dual` (`Dual`) reverses grading by codimension so top elements become dual vertices, facets become
dual edges, codimension-two ridges become dual faces, and primal vertices become dual cells, with
`dual.d[k] == primal.d[n_dim - 1 - k].adjugate()`.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, cached_property, reduce
from itertools import combinations, product
from math import prod
from operator import mul

import numpy as np

from numga.chains import ChainMap
from numga.sparse.numeric import Sparse


# --- plumbing -------------------------------------------------------------------------


def generate_simplex_boundary(simplices: np.ndarray) -> np.ndarray:
    """Facet `i` omits corner `i`, giving the facet opposite corner `i` in the simplex's vertex order."""
    n_corners = simplices.shape[-1]
    # Row i keeps every corner except corner i by shifting indices at or above i up by one.
    kept = np.arange(n_corners - 1)                                              # [n_corners - 1]
    table = kept[None, :] + (kept[None, :] >= np.arange(n_corners)[:, None])     # [n_corners, n_corners - 1]
    return simplices[..., table]


def simplex_parity(simplices: np.ndarray) -> np.ndarray:
    """Even vertex-order permutations relative to increasing order carry `+1.0` and odd ones `-1.0`."""
    inversions = np.triu(simplices[..., :, None] > simplices[..., None, :], 1).sum(axis=(-2, -1))   # [...]
    return np.where(inversions % 2 == 0, 1.0, -1.0)


def reverse_orientation(simplices: np.ndarray) -> np.ndarray:
    """Swapping the first two corners reverses orientation on every simplex above dimension zero."""
    order = np.arange(simplices.shape[-1])
    order[:2] = order[:2][::-1]
    return simplices[:, order]


def orient_coherently(simplices: np.ndarray) -> np.ndarray:
    """Reorienting connected components of an orientable manifold gives shared facets opposite
    induced orientations across their two incident top simplices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    topology = Simplicial(int(simplices.max()) + 1, simplices)
    N = topology.n_elements
    n_dim = topology.n_dim
    neighbours, entries = topology.neighbours                                    # [N[-1], n_dim + 1], [N[-1], n_dim + 1]
    signs = topology.orientation[n_dim - 1]                                      # [N[-1], n_dim + 1]
    owners = np.broadcast_to(np.arange(N[-1])[:, None], neighbours.shape)        # [N[-1], n_dim + 1]
    shared = neighbours != owners                                                # [N[-1], n_dim + 1]
    # Build a two-sheeted orientation cover (s and s + N[-1]): neighbours inducing opposite facet
    # orientations connect on the same sheet, whereas matching facet orientations cross sheets.
    across = N[-1] * (signs == signs[neighbours, entries])[shared]
    tails, heads = owners[shared], neighbours[shared] + across
    links = (np.concatenate([tails, tails + N[-1]]), np.concatenate([heads, (heads + N[-1]) % (2 * N[-1])]))
    sheets = coo_matrix((np.ones(len(links[0])), links), shape=(2 * N[-1],) * 2)
    _, components = connected_components(sheets, directed=False)                 # [2 * N[-1]]
    pieces = np.minimum(components[:N[-1]], components[N[-1]:])                  # [N[-1]]
    _, firsts, of_piece = np.unique(pieces, return_index=True, return_inverse=True)
    flips = components[:N[-1]] != components[firsts[of_piece]]                   # [N[-1]]
    return np.where(flips[:, None], reverse_orientation(simplices), simplices)


def lookup_simplices(table: np.ndarray, query: np.ndarray) -> np.ndarray:
    _, rows = np.unique(np.concatenate([table, query.reshape(-1, table.shape[-1])]), axis=0, return_inverse=True)
    return rows.reshape(-1)[len(table):].reshape(query.shape[:-1])


def local_complements(simplex_dim: int, sub_dim: int) -> np.ndarray:
    # Sort each column stably by membership so corners absent from the sub-simplex come first.
    on = (np.arange(simplex_dim + 1)[:, None, None] == local_corners(simplex_dim, sub_dim)[None]).any(axis=1)
    return np.argsort(on, axis=0, kind="stable")[:simplex_dim - sub_dim]


def local_corners(simplex_dim: int, sub_dim: int) -> np.ndarray:
    if sub_dim >= simplex_dim:
        raise ValueError(
            f"sub-simplex dimension m={sub_dim} must be strictly less than simplex dimension n={simplex_dim}"
        )
    if sub_dim == 0:
        return np.arange(simplex_dim + 1)[None, :]
    if sub_dim == simplex_dim - 1:
        return generate_simplex_boundary(np.arange(simplex_dim + 1)).T
    return np.array(list(combinations(range(simplex_dim + 1), sub_dim + 1))).T


class ByDimensions:
    """Negative dimension indices count down from `n_dim`, so `[-1, 0]` couples top elements to
    vertices in any dimension."""

    def __init__(self, n_dim: int, build: Callable) -> None:
        self.n_dim, self.build = n_dim, cache(build)

    def __getitem__(self, dimensions: tuple[int, int]) -> Sparse | np.ndarray:
        return self.build(*(dimension % (self.n_dim + 1) for dimension in dimensions))


# --- shared combinatorial topology ----------------------------------------------------


class Topology:
    """Shared grade-indexed `Sparse` and `ChainMap` operators for oriented `Simplicial`, `Cubical`,
    and `Dual` topologies."""

    n_dim: int
    elements: tuple[np.ndarray, ...]
    n_elements: tuple[int, ...]
    boundary_indices: tuple[np.ndarray, ...]
    orientation: tuple[np.ndarray, ...]

    def _local(self, cell_dim: int, sub_dim: int) -> np.ndarray:
        raise NotImplementedError

    def _local_orientation(self, cell_dim: int, sub_dim: int) -> np.ndarray:
        raise NotImplementedError

    def _signed(self, cell_dim: int, sub_dim: int, signs: np.ndarray) -> Sparse:
        N = self.n_elements
        local = self._local(cell_dim, sub_dim)
        entries = np.eye(local.shape[-1])[:, None, :] * signs[None, :, :]
        return Sparse.from_indices(entries, np.arange(N[cell_dim])[:, None], local, (N[cell_dim], N[sub_dim]))

    @cached_property
    def incidence(self) -> ByDimensions:
        """Unsigned incidence operators read the `m`-elements of each `n`-element
        (`0 <= m < n <= n_dim`), so `incidence[-1, 0] * vertices` gathers all corner values onto
        every top element."""
        N = self.n_elements
        return ByDimensions(self.n_dim, lambda n, m: Sparse.selection(self._local(n, m).T, N[m]))

    @cached_property
    def incidence_indices(self) -> ByDimensions:
        """Row `s` lists the global indices in `elements[m]` of the `m`-elements belonging to
        `n`-element `s`, in the order of `incidence[n, m]`."""
        return ByDimensions(self.n_dim, self._local)

    @cached_property
    def boundary(self) -> ByDimensions:
        """Signed facet operators weight each facet of a `(k + 1)`-element by its induced boundary
        orientation: `-1` at an edge's tail and `+1` at its head, `+1` along a face's winding and
        `-1` against it, and `+1` on outward-oriented 3-element faces."""
        def signed_facets(n: int, m: int) -> Sparse:
            if m != n - 1:
                raise ValueError(f"only adjacent dimensions have a boundary, not {n} and {m}")
            return self._signed(n, m, self.orientation[m])
        return ByDimensions(self.n_dim, signed_facets)

    @cached_property
    def oriented(self) -> ByDimensions:
        """Sub-element incidence operators carry `+1` where the local sub-element agrees in
        orientation with its stored global element, and `-1` where opposite."""
        return ByDimensions(self.n_dim, lambda n, m: self._signed(n, m, self._local_orientation(n, m)))

    @cached_property
    def d(self) -> tuple[Sparse, ...]:
        """The discrete exterior derivative (coboundary) evaluates a `k`-element quantity around the
        oriented boundary of each `(k + 1)`-element: differences from tail to head along edges at
        `d[0]`, circulation around faces at `d[1]`, and net outward flux from 3-elements at `d[2]`.
        Because every shared ridge cancels around the boundary of a boundary,
        `d[k + 1] * d[k] == 0`."""
        return tuple(self.boundary[k + 1, k].sum(axis=0) for k in range(self.n_dim))

    @cached_property
    def coboundary(self) -> ChainMap:
        """The graded coboundary `ChainMap` collects `d` into a single shift-`+1` operator across
        all topological grades satisfying `coboundary * coboundary == 0`."""
        return ChainMap.from_shift(self.d, shift=1)

    @cached_property
    def anchors(self) -> tuple[np.ndarray, ...]:
        """Each element's anchor vertex (`[N[k]]` per grade `k`) fixes canonical vertex-to-element
        lifts and edge-shifted parallel transport."""
        return tuple(elements.min(axis=-1).astype(np.intp) for elements in self.elements)

    @cached_property
    def anchor(self) -> ChainMap:
        """The anchor lift `ChainMap` maps grade-`0` vertex fields onto every topological grade by
        reading each element's anchor vertex; its `.adjugate()` gathers per-grade densities back
        onto vertices in one operator application."""
        n_vertices = self.n_elements[0]
        blocks = {
            (grade, 0): Sparse.selection(anchor_vertices, n_vertices)
            for grade, anchor_vertices in enumerate(self.anchors)
        }
        return ChainMap(blocks, n_grades=self.n_dim + 1)

    @cached_property
    def vertex_average(self) -> ChainMap:
        """The symmetric vertex lift `ChainMap` averages grade-`0` vertex values uniformly onto
        every topological grade; its `.adjugate()` distributes element weights evenly back onto
        their corner vertices."""
        n_vertices = self.n_elements[0]
        index = np.arange(n_vertices, dtype=np.intp)
        blocks = {(0, 0): Sparse(np.ones(n_vertices, dtype=float), index, index, (n_vertices, n_vertices))}
        for grade in range(1, self.n_dim + 1):
            blocks[(grade, 0)] = self.incidence[grade, 0].mean(axis=0)
        return ChainMap(blocks, n_grades=self.n_dim + 1)

    @cached_property
    def coboundary_edges(self) -> tuple[np.ndarray, ...]:
        """For every non-zero entry of `d[k]`, gives the global edge index in `elements[1]` linking
        the `(k + 1)`-element anchor vertex to the `k`-facet anchor vertex when they differ, and
        `-1` where both share the same anchor vertex."""
        n_vertices = self.n_elements[0]
        if self.n_dim == 0 or self.n_elements[1] == 0:
            return tuple(np.full(len(dk.rows), -1, dtype=np.intp) for dk in self.d)
        edges = self.elements[1]                                                     # [E, 2]
        edge_keys = edges[:, 0] * n_vertices + edges[:, 1]                           # [E]
        order = np.argsort(edge_keys, kind="stable")
        sorted_keys = edge_keys[order]
        per_grade = []
        for grade, dk in enumerate(self.d):
            u_vert = self.anchors[grade + 1][dk.rows]
            v_vert = self.anchors[grade][dk.columns]
            shifted = u_vert != v_vert
            queries = np.where(shifted, u_vert * n_vertices + v_vert, sorted_keys[0])
            matched = order[np.searchsorted(sorted_keys, queries)]
            per_grade.append(np.where(shifted, matched, -1).astype(np.intp))
        return tuple(per_grade)

    @cached_property
    def shifted_coboundary(self) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, Sparse], ...]:
        """Per-grade `(rows, columns, edges, gather)` tables for the anchor-shifted entries of
        `d[k]`, where `gather` multiplies by the induced coboundary sign and sums onto global edges
        `[E]`."""
        n_edges = self.n_elements[1]
        tables = []
        for dk, edge_idx in zip(self.d, self.coboundary_edges):
            mask = edge_idx >= 0
            rows = dk.rows[mask]
            cols = dk.columns[mask]
            edges = edge_idx[mask]
            signs = dk.cells[mask]
            gather = Sparse(signs, edges, np.arange(len(rows), dtype=np.intp), (n_edges, len(rows)))
            tables.append((rows, cols, edges, gather))
        return tuple(tables)

    @cached_property
    def exterior(self) -> tuple[np.ndarray, ...]:
        """Border facets are those belonging to a single top element, and lower border elements are
        all elements in their closure."""
        if self.n_dim == 0:
            return (np.zeros(0, dtype=int),)
        N = self.n_elements
        top = self.n_dim - 1
        on_border = [np.flatnonzero(np.bincount(self.boundary_indices[top].ravel(), minlength=N[-2]) == 1)]
        for k in range(top, 0, -1):
            on_border.insert(0, np.unique(self.boundary_indices[k - 1][on_border[0]]))
        return (*on_border, np.zeros(0, dtype=int))

    @cached_property
    def interior(self) -> tuple[np.ndarray, ...]:
        """Interior elements at each dimension are those strictly off the topological border."""
        return tuple(np.setdiff1d(np.arange(count), on_border) for count, on_border in zip(self.n_elements, self.exterior))

    @cached_property
    def is_closed(self) -> bool:
        """A topology is closed when its topological border is empty (such as a loop, sphere, or torus)."""
        return self.n_dim == 0 or len(self.exterior[-2]) == 0

    @cached_property
    def is_oriented(self) -> bool:
        """A topology is coherently oriented when every shared interior facet receives opposite
        boundary orientations from its two incident top elements."""
        N = self.n_elements
        neighbours, entries = self.neighbours
        signs = self.orientation[self.n_dim - 1]
        shared = neighbours != np.arange(N[-1])[:, None]
        return bool(np.all(signs[shared] != signs[neighbours, entries][shared]))

    @cached_property
    def n_components(self) -> int:
        """Connected components are counted across shared facets between top elements, so elements
        meeting only at a vertex or ridge lie in separate components."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        N = self.n_elements
        neighbours = self.neighbours[0]
        owners = np.broadcast_to(np.arange(N[-1])[:, None], neighbours.shape)
        graph = coo_matrix((np.ones(neighbours.size), (owners.ravel(), neighbours.ravel())), shape=(N[-1],) * 2)
        return int(connected_components(graph, directed=False)[0])

    @cached_property
    def euler_characteristic(self) -> int:
        """The alternating sum of active element counts (`V - E + F - ...`, ignoring isolated
        vertices) is a topological invariant equal to `2` on a sphere, `0` on a loop or torus, and
        `1` on a disc or box."""
        counts = np.array([len(np.unique(self.elements[-1])), *self.n_elements[1:]])
        return int(np.sum((-1) ** np.arange(self.n_dim + 1) * counts))

    @cached_property
    def neighbours(self) -> tuple[np.ndarray, np.ndarray]:
        """Across local facet `i` of top element `s`, the two tables give the adjacent top element
        and its local facet slot sharing that facet, pointing back to `(s, i)` on the border."""
        facet_table = self.boundary_indices[self.n_dim - 1]
        width = facet_table.shape[1]
        facets = facet_table.reshape(-1)
        order = np.argsort(facets, kind="stable")
        shared = facets[order][1:] == facets[order][:-1]
        first, second = order[:-1][shared], order[1:][shared]
        across = np.arange(len(facets))
        across[first], across[second] = second, first
        return (across // width).reshape(-1, width), (across % width).reshape(-1, width)

    @cached_property
    def spanning_tree(self) -> tuple[np.ndarray, np.ndarray]:
        """A breadth-first spanning tree rooted at vertex `0` pairs each remaining vertex with the
        edge from its parent, giving a loop-free path for integrating edge differences into vertex
        potentials."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import breadth_first_order
        N = self.n_elements
        edges = self.elements[1]                                                     # [N[1], 2]
        graph = coo_matrix((np.ones(N[1]), (edges[:, 0], edges[:, 1])), shape=(N[0],) * 2)
        order, parents = breadth_first_order(graph.tocsr(), 0, directed=False)
        children = order[1:]
        edge_keys = np.minimum(edges[:, 0], edges[:, 1]) * N[0] + np.maximum(edges[:, 0], edges[:, 1])
        perm = np.argsort(edge_keys, kind="stable")
        low, high = np.minimum(children, parents[children]), np.maximum(children, parents[children])
        return children, perm[np.searchsorted(edge_keys[perm], low * N[0] + high)]

    def reading(self, indices: np.ndarray, dimension: int) -> Sparse:
        """Selecting a field on elements of `dimension` at `indices` pairs with `.adjugate()`, which
        scatters values at those sites back onto the full topology."""
        N = self.n_elements
        return Sparse.selection(indices, N[dimension])

    @cached_property
    def dual(self) -> Dual:
        """The combinatorial dual topology places a dual vertex on each top element, a dual edge
        across each facet, a dual face around each codimension-two ridge, and a dual cell around
        each primal vertex."""
        return Dual(self)


# --- simplicial topology --------------------------------------------------------------


class Simplicial(Topology):
    """Top simplices keep the caller's vertex order to fix their orientation, while lower simplices
    are deduplicated in sorted vertex order with induced `+1` and `-1` facet signs."""

    steps = ()

    def __init__(self, n_vertices: int, simplices: np.ndarray) -> None:
        simplices = np.asarray(simplices)
        self.n_vertices, self.n_dim = n_vertices, simplices.shape[-1] - 1
        elements, boundary_indices, orientation = {self.n_dim: simplices}, {}, {}
        for k in range(self.n_dim, 0, -1):
            facets = generate_simplex_boundary(elements[k])
            # Facet i carries boundary sign (-1)**i times the parity of its vertex order.
            signs = (-1.0) ** np.arange(k + 1) * simplex_parity(facets)
            if k == 1:
                # Order an edge's two boundary vertices as tail (-1) then head (+1).
                elements[0] = np.arange(n_vertices)[:, None]
                boundary_indices[0], orientation[0] = facets[..., ::-1, 0], signs[..., ::-1]
            else:
                ordered = np.sort(facets, axis=-1)
                elements[k - 1] = np.unique(ordered.reshape(-1, k), axis=0)
                boundary_indices[k - 1], orientation[k - 1] = lookup_simplices(elements[k - 1], ordered), signs
        self.elements = tuple(elements[k] for k in range(self.n_dim + 1))
        self.n_elements = tuple(len(element) for element in self.elements)
        self.boundary_indices = tuple(boundary_indices[k] for k in range(self.n_dim))
        self.orientation = tuple(orientation[k] for k in range(self.n_dim))

    @cached_property
    def corners(self) -> ByDimensions:
        """Each column gives the local corner numbers of one `m`-simplex inside an `n`-simplex,
        ordered to match `incidence[n, m]` (`tails, heads = topology.corners[n, 1]`)."""
        return ByDimensions(self.n_dim, local_corners)

    @cached_property
    def complements(self) -> ByDimensions:
        """Each column lists the local corners of an `n`-simplex that lie off the corresponding
        `m`-simplex in `incidence[n, m]`."""
        return ByDimensions(self.n_dim, local_complements)

    @cached_property
    def on(self) -> ByDimensions:
        """The maps in `on[n, m]` read the vertices of each sub-simplex in increasing global index
        order, matching its stored orientation in `elements[m]`."""
        N = self.n_elements

        def stored(n: int, m: int) -> Sparse:
            corners = np.sort(self.elements[n][:, local_corners(n, m)], axis=1)
            return Sparse.selection(corners.transpose(1, 2, 0), N[0])
        return ByDimensions(self.n_dim, stored)

    @cached_property
    def off(self) -> ByDimensions:
        """The maps in `off[n, m]` read the vertices of each `n`-simplex that lie off each of its
        `m`-simplices (at `m == 0`, the vertices of the facet opposite each corner)."""
        N = self.n_elements
        return ByDimensions(self.n_dim, lambda n, m: Sparse.selection(
            self.elements[n][:, local_complements(n, m)].transpose(1, 2, 0), N[0]))

    def _local(self, simplex_dim: int, sub_dim: int) -> np.ndarray:
        if sub_dim >= simplex_dim:
            raise ValueError(
                f"sub-simplex dimension m={sub_dim} must be strictly less than simplex dimension n={simplex_dim}"
            )
        if sub_dim == 0:
            return self.elements[simplex_dim]
        if sub_dim == simplex_dim - 1:
            return self.boundary_indices[sub_dim]
        return lookup_simplices(
            self.elements[sub_dim],
            np.sort(self.elements[simplex_dim][:, self.corners[simplex_dim, sub_dim].T], axis=-1),
        )

    def _local_orientation(self, simplex_dim: int, sub_dim: int) -> np.ndarray:
        return simplex_parity(self.elements[simplex_dim][:, self.corners[simplex_dim, sub_dim].T])

    def subset(self, selection: np.ndarray, dimension: int) -> Simplicial:
        """Selected simplices at `dimension` (by index or boolean mask) form a sub-topology that
        preserves the parent vertex numbering."""
        N = self.n_elements
        return Simplicial(N[0], self.elements[dimension][selection])

    def cone(self) -> Simplicial:
        """Joining every top simplex to a single added apex vertex forms an `(n_dim + 1)`-dimensional
        cone over this topology."""
        N = self.n_elements
        apex = np.full((N[-1], 1), N[0])                                             # [N[-1], 1]
        return Simplicial(N[0] + 1, np.concatenate([apex, self.elements[-1]], axis=-1))

    def product(self, path: Simplicial) -> Simplicial:
        """Extruding along a one-dimensional `path` subdivides each prism by the sorted-vertex
        staircase in `'ij'` vertex order (`v_base * V_path + v_path`) so adjacent prisms share
        triangulated side facets and positive orientations compose."""
        N = self.n_elements
        V_path, _ = path.n_elements
        n_corners = self.n_dim + 1
        simplices = np.sort(self.elements[-1], axis=-1)                              # [N[-1], n_dim + 1]
        # Staircase step j keeps corners 0..j on the tail copy and advances corners j..n_dim to the head copy.
        places, steps = np.arange(n_corners + 1), np.arange(n_corners)[:, None]
        on_head = places > steps                                                     # [n_dim + 1, n_dim + 2]
        corners = places - on_head                                                   # [n_dim + 1, n_dim + 2]
        tails, heads = path.elements[1].T                                            # [E_path], [E_path]
        copies = np.where(on_head, heads[:, None, None], tails[:, None, None])       # [E_path, n_dim + 1, n_dim + 2]
        extruded = simplices[:, None, corners] * V_path + copies[None]               # [N[-1], E_path, n_dim + 1, n_dim + 2]
        # Step j = n_dim appends the path step after the sorted base simplex; each earlier step swaps one adjacent pair.
        signs = simplex_parity(self.elements[-1])[:, None, None] * (-1.0) ** (self.n_dim - np.arange(n_corners))
        wound = np.broadcast_to(signs, extruded.shape[:-1]).reshape(-1) > 0          # [N[-1] * E_path * (n_dim + 1)]
        extruded = extruded.reshape(-1, n_corners + 1)                               # [N[-1] * E_path * (n_dim + 1), n_dim + 2]
        return Simplicial(N[0] * V_path, np.where(wound[:, None], extruded, reverse_orientation(extruded)))

    @cached_property
    def border(self) -> Simplicial:
        """Facets incident to a single top simplex form an outward-oriented `(n_dim - 1)`-dimensional
        simplicial topology over the same vertex set."""
        N = self.n_elements
        top = self.n_dim - 1
        facets, signs = self.boundary_indices[top], self.orientation[top]            # [N[-1], n_dim + 1], [N[-1], n_dim + 1]
        lone = np.bincount(facets.ravel(), minlength=N[-2])[facets] == 1             # [N[-1], n_dim + 1]
        # Stored facet vertices are sorted; flip any border facet whose parent simplex induces -1 on it.
        sides = self.elements[top][facets[lone]]
        return Simplicial(N[0], np.where((signs[lone] > 0)[:, None], sides, reverse_orientation(sides)))

    @cached_property
    def is_manifold(self) -> bool:
        """Every facet bounds at most two top simplices and every vertex has a single
        facet-connected star of top simplices."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        N = self.n_elements
        top = self.n_dim - 1
        simplices, width = self.elements[-1], self.n_dim + 1                         # [N[-1], n_dim + 1]
        thin = np.bincount(self.boundary_indices[top].ravel(), minlength=N[-2]).max(initial=0) <= 2
        # Link matching corners across shared facets; the topology is manifold at vertices iff every
        # vertex's corners lie in at most one connected component.
        neighbours, _ = self.neighbours                                              # [N[-1], n_dim + 1]
        owners = np.broadcast_to(np.arange(N[-1])[:, None], neighbours.shape)        # [N[-1], n_dim + 1]
        shared = neighbours != owners                                                # [N[-1], n_dim + 1]
        on_facet = local_corners(self.n_dim, top).T[np.nonzero(shared)[1]]
        owner, other = owners[shared], neighbours[shared]
        at = simplices[owner[:, None], on_facet]
        matching = (simplices[other][:, None, :] == at[:, :, None]).argmax(axis=-1)
        links = ((owner[:, None] * width + on_facet).ravel(), (other[:, None] * width + matching).ravel())
        graph = coo_matrix((np.ones(len(links[0])), links), shape=(simplices.size,) * 2)
        _, pieces = connected_components(graph, directed=False)                      # [N[-1] * (n_dim + 1)]
        stars = np.unique(np.stack([simplices.ravel(), pieces], axis=-1), axis=0)[:, 0]
        return bool(thin and np.all(np.bincount(stars) <= 1))

    @classmethod
    def rings(cls, n_rings: int, n_sectors: int) -> Simplicial:
        """Vertex `0` at the centre surrounded by `n_rings` concentric rings triangulates a
        topological disc."""
        indices = np.arange(n_rings * n_sectors).reshape(n_rings, n_sectors) + 1
        following = indices[:, (np.arange(n_sectors) + 1) % n_sectors]
        fan = np.stack([np.zeros(n_sectors, dtype=int), indices[0], following[0]], axis=-1)
        inner, outer = indices[:-1], indices[1:]
        inner_next, outer_next = following[:-1], following[1:]
        first = np.stack([inner, outer, outer_next], axis=-1).reshape(-1, 3)
        second = np.stack([inner, outer_next, inner_next], axis=-1).reshape(-1, 3)
        return cls(1 + n_rings * n_sectors, np.concatenate([fan, first, second]))

    @classmethod
    def chains(cls, lengths: list[int]) -> Simplicial:
        """Consecutive runs of vertices form disjoint open polygonal chains."""
        lengths = np.asarray(lengths, dtype=int)
        V = int(lengths.sum())
        # Connect each vertex to the next except across run boundaries.
        starts = np.zeros(V + 1, dtype=bool)
        starts[np.cumsum(lengths) - lengths] = True
        tails = np.flatnonzero(~starts[1:V])
        return cls(V, np.stack([tails, tails + 1], axis=-1))

    @classmethod
    def loops(cls, lengths: list[int]) -> Simplicial:
        """Consecutive runs of vertices form disjoint closed polygonal loops."""
        return cls._loops(tuple(lengths))

    @classmethod
    @cache
    def _loops(cls, lengths: tuple[int, ...]) -> Simplicial:
        lengths = np.asarray(lengths, dtype=int)
        V = int(lengths.sum())
        tails = np.arange(V)                                                         # [V]
        firsts, sizes = np.repeat(np.cumsum(lengths) - lengths, lengths), np.repeat(lengths, lengths)   # [V], [V]
        return cls(V, np.stack([tails, firsts + (tails - firsts + 1) % sizes], axis=-1))

    @classmethod
    def grid(cls, shape: tuple[int, ...]) -> Simplicial:
        """An open `shape` vertex grid in any dimension (`len(shape) >= 1`) subdivides into
        coherently oriented simplices in `'ij'` vertex order (last axis varying fastest)."""
        shape = tuple(int(n) for n in shape)
        if len(shape) < 1:
            raise ValueError("Simplicial.grid requires at least one dimension")
        if any(n < 2 for n in shape):
            raise ValueError(f"every grid axis requires at least 2 vertices, got {shape}")
        return reduce(Simplicial.product, (cls.chains([n]) for n in shape))

    @classmethod
    def torus(cls, shape: tuple[int, ...]) -> Simplicial:
        """A periodic `shape` vertex grid in any dimension (`len(shape) >= 1`) subdivides into a
        closed, coherently oriented simplicial torus in `'ij'` vertex order."""
        shape = tuple(int(n) for n in shape)
        if len(shape) < 1:
            raise ValueError("Simplicial.torus requires at least one dimension")
        min_vertices = 2 if len(shape) == 1 else 3
        if any(n < min_vertices for n in shape):
            raise ValueError(f"Simplicial.torus requires at least {min_vertices} vertices per axis, got {shape}")
        return reduce(Simplicial.product, (cls.loops([n]) for n in shape))

    def loop(self, is_pinned: np.ndarray) -> Sparse:
        """One Loop subdivision step refines coarse vertices followed by coarse edge midpoints,
        holding vertices marked by `is_pinned` fixed and keeping border stencils strictly on the
        border."""
        V, E, F = self.n_elements
        edges, faces, face_edges = self.elements[1], self.elements[2], self.boundary_indices[1]   # [E, 2], [F, 3], [F, 3]
        shape = (V + E, V)
        everyone = np.arange(V)                                                      # [V]
        rim = np.isin(np.arange(E), self.exterior[1])                                # [E]
        on_rim = np.isin(everyone, edges[rim])                                       # [V]
        valence = np.bincount(edges.reshape(-1), minlength=V)                        # [V]
        beta = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / valence) / 4) ** 2) / valence    # [V]
        own = np.where(is_pinned, 1.0, np.where(on_rim, 3 / 4, 1 - valence * beta))  # [V]
        keep = Sparse.from_indices(own, everyone, everyone, shape)
        # Off-diagonal coarse-vertex neighbour weights along each edge.
        along = np.where(is_pinned[edges], 0.0,
                         np.where(on_rim[edges], np.where(rim[:, None], 1 / 8, 0.0), beta[edges]))   # [E, 2]
        neighbours = Sparse.from_indices(along, edges, edges[:, ::-1], shape)
        # Contributions from each triangle's three corners to its three midpoint edge vertices.
        facing_rim = rim[face_edges][:, :, None]                                     # [F, 3, 1]
        shares = np.where(np.eye(3, dtype=bool), np.where(facing_rim, 0.0, 1 / 8), np.where(facing_rim, 1 / 2, 3 / 16))
        split = Sparse.from_indices(shares, V + face_edges[:, :, None], faces[:, None, :], shape)
        return keep + neighbours + split

    @cached_property
    def split_faces(self) -> np.ndarray:
        """Edge-midpoint refinement splits every triangle into four coherently wound sub-triangles
        (the central midpoint triangle followed by the three corner triangles)."""
        V, _, _ = self.n_elements
        middle = V + self.boundary_indices[1]                                        # [F, 3]
        corners = np.stack([self.elements[2], middle[:, [2, 0, 1]], middle[:, [1, 2, 0]]], axis=-1)   # [F, 3, 3]
        return np.concatenate([middle, corners.reshape(-1, 3)])                      # [4 * F, 3]

    def loop_subdivided(self, is_pinned: np.ndarray, n_steps: int) -> Subdivided:
        """Repeated Loop subdivision produces a finer surface topology carrying the composed
        coarse-to-fine vertex refinement operator."""
        topology = Subdivided(self, is_pinned)
        for _ in range(n_steps - 1):
            topology = Subdivided(topology, topology.pinned)
        return topology

    @cached_property
    def facet_opposites(self) -> np.ndarray:
        """Interior facets carry the opposite corner vertex from the `+1`-oriented incident simplex
        first and the `-1`-oriented simplex second."""
        # Sum of 0..n_dim minus the n_dim corners on a facet leaves the single corner opposite that facet.
        corners = local_corners(self.n_dim, self.n_dim - 1)                          # [n_dim, n_dim + 1]
        facing = self.n_dim * (self.n_dim + 1) // 2 - corners.sum(axis=0)            # [n_dim + 1]
        return self._facet_sides(self.elements[-1][:, facing])

    @cached_property
    def vertex_simplices(self) -> np.ndarray:
        """Each vertex maps to its lowest-numbered incident top simplex (or `n_elements[-1]` when
        isolated)."""
        N = self.n_elements
        simplices = self.elements[-1]                                                # [N[-1], n_dim + 1]
        first = np.full(N[0], N[-1])                                                 # [N[0]]
        np.minimum.at(first, simplices.reshape(-1), np.repeat(np.arange(N[-1]), simplices.shape[-1]))
        return first

    def circulation(self, loops: list[np.ndarray]) -> Sparse:
        """Edge values sum around every triangle in its winding order, followed by each closed
        vertex sequence in `loops`."""
        V, E, F = self.n_elements
        n_loops = len(loops)
        lengths = np.array(list(map(len, loops)), dtype=int)                         # [n_loops]
        tails = np.concatenate(loops + [np.zeros(0, dtype=int)])
        # Advance each loop vertex cyclically to the next vertex in its own loop.
        firsts = np.repeat(np.cumsum(lengths) - lengths, lengths)
        heads = tails[firsts + (np.arange(len(tails)) - firsts + 1) % np.repeat(lengths, lengths)]
        edges = self.elements[1]                                                     # [E, 2]
        keys = edges[:, 0] * V + edges[:, 1]                                         # [E]
        low, high = np.minimum(tails, heads), np.maximum(tails, heads)
        rows = np.concatenate([np.repeat(np.arange(F), 3), F + np.repeat(np.arange(n_loops), lengths)])
        columns = np.concatenate([self.boundary_indices[1].reshape(-1), np.searchsorted(keys, low * V + high)])
        signs = np.concatenate([self.orientation[1].reshape(-1), np.where(tails < heads, 1.0, -1.0)])
        return Sparse.from_indices(signs, rows, columns, (F + n_loops, E))

    def _facet_sides(self, per_facet: np.ndarray) -> np.ndarray:
        N = self.n_elements
        top = self.n_dim - 1
        facets, along = self.boundary_indices[top], self.orientation[top] > 0        # [N[-1], n_dim + 1], [N[-1], n_dim + 1]
        first, second = np.empty((2, N[-2]), dtype=per_facet.dtype)
        first[facets[along]], second[facets[~along]] = per_facet[along], per_facet[~along]
        return np.stack([first, second], axis=-1)[self.interior[top]]


# --- cubical topology -----------------------------------------------------------------


class Cubical(Topology):
    """Combinatorial `n`-dimensional cubical topology over `shape` vertices with periodic
    (`Cubical.torus(shape)`), open (`Cubical.grid(shape)`), or mixed (`product`) axes in `'ij'`
    vertex ordering."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        periodic: bool | tuple[bool, ...] = True,
    ) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.n_dim = len(self.shape)
        if self.n_dim < 1:
            raise ValueError("Cubical requires at least one dimension")
        if any(n < 2 for n in self.shape):
            raise ValueError(f"every cubical axis requires at least 2 vertices, got {self.shape}")
        if isinstance(periodic, bool):
            self.periodic = (periodic,) * self.n_dim
        else:
            self.periodic = tuple(bool(flag) for flag in periodic)
            if len(self.periodic) != self.n_dim:
                raise ValueError(f"expected {self.n_dim} periodicity flags, got {len(self.periodic)}")
        self.n_vertices = prod(self.shape)

    @classmethod
    def torus(cls, shape: tuple[int, ...]) -> Cubical:
        """Closed periodic cubical torus wrapping around every axis."""
        return cls(shape, periodic=True)

    @classmethod
    def grid(cls, shape: tuple[int, ...]) -> Cubical:
        """Open cubical grid terminating at `0` and `shape[a] - 1` along every axis."""
        return cls(shape, periodic=False)

    def product(self, other: Cubical) -> Cubical:
        """Cartesian product of two cubical topologies concatenating their shapes and periodicities
        in `'ij'` vertex order."""
        return Cubical(self.shape + other.shape, periodic=self.periodic + other.periodic)

    @cached_property
    def is_manifold(self) -> bool:
        return True

    def _box_shape(self, span: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(self.shape[a] - (a in span and not self.periodic[a]) for a in range(self.n_dim))

    @staticmethod
    def _ravel(coords: np.ndarray, box: tuple[int, ...]) -> np.ndarray:
        strides = np.cumprod((1,) + box[:0:-1], dtype=np.intp)[::-1]
        return (coords * strides).sum(axis=-1)

    def _anchor_coords(self, span: tuple[int, ...]) -> np.ndarray:
        box = self._box_shape(span)
        return np.stack(np.unravel_index(np.arange(prod(box), dtype=np.intp), box), axis=-1)

    def _move(self, coords: np.ndarray, axes: tuple[int, ...], steps: tuple[int, ...]) -> np.ndarray:
        moved = coords.copy()
        for axis, step in zip(axes, steps):
            if step:
                moved[..., axis] = (
                    (moved[..., axis] + step) % self.shape[axis]
                    if self.periodic[axis]
                    else moved[..., axis] + step
                )
        return moved

    @cached_property
    def _spans(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        return tuple(tuple(combinations(range(self.n_dim), k)) for k in range(self.n_dim + 1))

    @cached_property
    def _span_offsets(self) -> tuple[dict[tuple[int, ...], int], ...]:
        tables = []
        for k in range(self.n_dim + 1):
            offsets = {}
            cursor = 0
            for span in self._spans[k]:
                offsets[span] = cursor
                cursor += prod(self._box_shape(span))
            tables.append(offsets)
        return tuple(tables)

    def _cube_indices(self, span: tuple[int, ...], coords: np.ndarray) -> np.ndarray:
        return self._span_offsets[len(span)][span] + self._ravel(coords, self._box_shape(span))

    @cached_property
    def n_elements(self) -> tuple[int, ...]:
        """Counts `(V, E, F, ...)` of `k`-cubes at every grade `0 <= k <= n_dim`."""
        return tuple(
            sum(prod(self._box_shape(span)) for span in self._spans[k])
            for k in range(self.n_dim + 1)
        )

    @cached_property
    def coordinates(self) -> np.ndarray:
        """Each vertex's integer grid coordinates (`[V, n_dim]`), with the last axis varying fastest."""
        return np.stack(np.unravel_index(np.arange(self.n_vertices, dtype=np.intp), self.shape), axis=-1)

    @cached_property
    def elements(self) -> tuple[np.ndarray, ...]:
        """Per-grade vertex tables (`[N[k], 2 ** k]`), with corner `0` at each cube's origin vertex
        and the last axis of its span varying fastest."""
        tables = [np.arange(self.n_vertices, dtype=np.intp)[:, None]]
        for k in range(1, self.n_dim + 1):
            per_span = []
            for span in self._spans[k]:
                coords = self._anchor_coords(span)
                corners = [
                    self._ravel(self._move(coords, span, steps), self.shape)
                    for steps in product((0, 1), repeat=k)
                ]
                per_span.append(np.stack(corners, axis=-1))
            tables.append(np.concatenate(per_span, axis=0))
        return tuple(tables)

    @cached_property
    def anchors(self) -> tuple[np.ndarray, ...]:
        """Each `k`-cube's anchor vertex is its origin corner (`[N[k]]` per grade `k`), keeping
        anchor shifts aligned with directed edges across periodic seams as well as open interiors."""
        per_grade = [np.arange(self.n_vertices, dtype=np.intp)]
        for k in range(1, self.n_dim + 1):
            per_grade.append(np.concatenate([
                self._ravel(self._anchor_coords(span), self.shape)
                for span in self._spans[k]
            ]))
        return tuple(per_grade)

    @cached_property
    def _facet_tables(self) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        all_facets, all_signs, all_edges = [], [], []
        for n in range(1, self.n_dim + 1):
            span_facets, span_signs, span_edges = [], [], []
            for span in self._spans[n]:
                coords = self._anchor_coords(span)
                count = len(coords)
                facets, signs, edges = [], [], []
                for place, axis in enumerate(span):
                    sub_span = span[:place] + span[place + 1:]
                    sign = (-1.0) ** place
                    # Near facet shares the parent cube's origin anchor; far facet shifts along `axis`.
                    facets.append(self._cube_indices(sub_span, coords))
                    signs.append(np.full(count, -sign))
                    edges.append(np.full(count, -1, dtype=np.intp))
                    facets.append(self._cube_indices(sub_span, self._move(coords, (axis,), (1,))))
                    signs.append(np.full(count, sign))
                    edges.append(self._cube_indices((axis,), coords))
                facet_arr = np.stack(facets, axis=-1)                            # [count, 2 * n]
                sign_arr = np.stack(signs, axis=-1)                              # [count, 2 * n]
                edge_arr = np.stack(edges, axis=-1)                              # [count, 2 * n]
                if n == 2:
                    # Order a 2-face's four edges cyclically as (out, on, back, home).
                    cyclic = [2, 1, 3, 0]
                    facet_arr, sign_arr, edge_arr = facet_arr[:, cyclic], sign_arr[:, cyclic], edge_arr[:, cyclic]
                span_facets.append(facet_arr)
                span_signs.append(sign_arr)
                span_edges.append(edge_arr)
            all_facets.append(np.concatenate(span_facets, axis=0))
            all_signs.append(np.concatenate(span_signs, axis=0))
            all_edges.append(np.concatenate(span_edges, axis=0))
        return tuple(all_facets), tuple(all_signs), tuple(all_edges)

    @property
    def boundary_indices(self) -> tuple[np.ndarray, ...]:
        return self._facet_tables[0]

    @property
    def orientation(self) -> tuple[np.ndarray, ...]:
        return self._facet_tables[1]

    @cached_property
    def coboundary_edges(self) -> tuple[np.ndarray, ...]:
        """For every non-zero entry of `d[k]`, gives the global edge index in `elements[1]` linking
        the `(k + 1)`-cube origin anchor to the shifted far-facet anchor, and `-1` on near facets."""
        per_grade = []
        for facets, facet_edges in zip(self.boundary_indices, self._facet_tables[2]):
            # `d[k]` sorts columns in ascending order within each `(k + 1)`-cube row.
            order = np.argsort(facets, axis=-1, kind="stable")
            per_grade.append(np.take_along_axis(facet_edges, order, axis=-1).ravel())
        return tuple(per_grade)

    def _local(self, cube_dim: int, sub_dim: int) -> np.ndarray:
        if sub_dim >= cube_dim:
            raise ValueError(
                f"sub-cube dimension m={sub_dim} must be strictly less than cube dimension n={cube_dim}"
            )
        if sub_dim == 0:
            return self.elements[cube_dim]
        if sub_dim == cube_dim - 1:
            return self.boundary_indices[sub_dim]
        per_span = []
        for span in self._spans[cube_dim]:
            coords = self._anchor_coords(span)
            sub_cubes = []
            for chosen in combinations(range(cube_dim), sub_dim):
                sub_span = tuple(span[p] for p in chosen)
                off_axes = tuple(span[p] for p in range(cube_dim) if p not in chosen)
                for steps in product((0, 1), repeat=cube_dim - sub_dim):
                    sub_cubes.append(self._cube_indices(sub_span, self._move(coords, off_axes, steps)))
            per_span.append(np.stack(sub_cubes, axis=-1))
        return np.concatenate(per_span, axis=0)

    def _local_orientation(self, cube_dim: int, sub_dim: int) -> np.ndarray:
        local = self._local(cube_dim, sub_dim)
        return np.ones(local.shape, dtype=float)


# --- combinatorial dual and surface subdivision ---------------------------------------


class Dual(Topology):
    """Dual grade `k` corresponds to primal codimension `k`, so dual coboundaries are the adjugates
    of the complementary primal coboundaries (`dual.d[k] == primal.d[n_dim - 1 - k].adjugate()`).
    Dual elements above edges can have variable face counts, so `Dual` carries operators without
    vertex tables."""

    def __init__(self, primal: Topology) -> None:
        self.primal, self.n_dim = primal, primal.n_dim
        self.n_elements = primal.n_elements[::-1]

    @cached_property
    def d(self) -> tuple[Sparse, ...]:
        """The dual discrete exterior derivative sums dual `k`-quantities around the boundary of
        each dual `(k + 1)`-element (`dual.d[k] == primal.d[n_dim - 1 - k].adjugate()`), so
        `dual.d[0]` takes differences across dual edges and `dual.d[-1]` accumulates net flux out of
        each primal vertex's dual cell."""
        return tuple(derivative.adjugate() for derivative in self.primal.d[::-1])

    @cached_property
    def coboundary(self) -> ChainMap:
        """The dual graded coboundary `ChainMap` collects `dual.d` into a single shift-`+1`
        operator across all dual grades."""
        return ChainMap.from_shift(self.d, shift=1)

    @cached_property
    def incidence(self) -> ByDimensions:
        """At `[1, 0]`, each dual edge selects its tail and head dual vertices (leaving one end
        empty on border facets); higher dual polytopes have variable face counts and use `d`
        instead."""
        N = self.primal.n_elements

        def ends(n: int, m: int) -> Sparse:
            if (n, m) != (1, 0):
                raise ValueError(f"the dual holds the ends of its edges alone, not its {n}-elements' {m}-elements")
            facets, signs = self.primal.boundary_indices[-1], self.primal.orientation[-1]
            owners = np.broadcast_to(np.arange(N[-1])[:, None], facets.shape)
            # A primal top element is the tail of dual edges where its facet sign is -1 and the head where +1.
            entries = np.stack([signs < 0, signs > 0]).astype(float).reshape(2, -1)
            return Sparse.from_indices(entries, facets.ravel(), owners.ravel(), (self.n_elements[1], self.n_elements[0]))
        return ByDimensions(self.n_dim, ends)


class Subdivided(Simplicial):
    """A Loop-refined surface topology retains the coarse-to-fine operator chain so multi-step
    subdivision maps compose."""

    def __init__(self, coarser: Simplicial, is_pinned: np.ndarray) -> None:
        V, E, _ = coarser.n_elements
        self.coarser = coarser
        self.from_coarser = coarser.loop(is_pinned)                                  # [V + E, V]
        self.pinned = np.concatenate([is_pinned, np.zeros(E, dtype=bool)])           # [V + E]
        super().__init__(V + E, coarser.split_faces)

    @property
    def steps(self) -> tuple[Sparse, ...]:
        """Each entry refines vertex fields across one Loop subdivision level from the coarsest
        topology to `self`."""
        return self.coarser.steps + (self.from_coarser,)

    @cached_property
    def subdivision(self) -> Sparse:
        """Composing `.steps` maps vertex fields on the coarsest topology directly to this refined
        surface."""
        return reduce(mul, reversed(self.steps))
