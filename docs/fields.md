# Fields and field maps

This document introduces fields and coupled maps over sites in numga, in both dense and sparse storage.

Where a batch axis holds independent copies that each act on their own, a field is one object spread across coupled sites such as the beads of a chain, the cameras of a rig or the vertices of a [topology](topology.md). Its sites belong to its type, so a map can couple them:

```python
import numpy as np

from numga import NumpyContext
from numga.algebras import VGA3D

mv = NumpyContext(VGA3D).multivector
Scalar, Vector = VGA3D.gatype.scalar(), VGA3D.gatype.vector()       # Scalar+, Vector+

# Four beads on a string, the sites of one field.
positions = mv.vector([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]).field()  # Vector+[4]
print(positions)
```

```text
Extensor(extrinsic vector[4], shape=())
```

`.field()` reads the trailing batch axis as the sites of the output. The type `extrinsic vector[4]` holds a vector at each of four sites; `shape`, which counts batch axes only, is empty because there is one string. `.batch()` reads the sites back as a batch axis. Neither touches the coefficients: the kernel of `extrinsic vector[4]` has the same `[4, 3]` layout as a batch of four vectors.

## Operations act at every site

An operation on elements acts on a field site by site, and a value without sites applies identically at every site. Batch axes stay independent copies in front of the sites:

```python
turn = (mv.xy * 0.25).exp()                                         # [] Rotor+
turns = (mv.xy * np.array([0.1, 0.2, 0.3])).exp()                   # [3] Rotor+
# One turn of the whole string, three turned strings, and each bead's distance from the origin.
print(turn >> positions)
print(turns >> positions)
print(positions.norm())
```

```text
Extensor(extrinsic vector[4], shape=())
Extensor(extrinsic vector[4], shape=(3,))
Extensor(extrinsic scalar[4], shape=())
```

A batch with the same count is still a batch: a `[4] Scalar+` times `positions` produces `[4] Vector+[4]`, four copies of the string each scaled as a whole. A quantity that varies along the string is itself a field over the four sites (`Scalar+[4]`) and multiplies bead by bead.

Indexing, `len`, `.sum()` and `.mean()` address batch axes. Reductions across sites live on `.sites`: `positions.sites.mean()` computes the centre of the string and `positions.norm().sites.sum()` sums the beads' distances from the origin.

## Field maps couple sites

Any axis of a map can range over sites. A map `Vector+[4] <- Vector+[4]` holds a `Vector+ <- Vector+` block for every pair of an output site and an input site, built from a batch over pairs by `.field(0, 1)`:

```python
# Each bead tied to its neighbours and to its rest position.
weights = np.array([[2, -1, 0, 0], [-1, 3, -1, 0], [0, -1, 3, -1], [0, 0, -1, 2.0]])
stiffness = (mv.scalar(weights[..., None]) * Vector).field(0, 1)    # Vector+[4] <- Vector+[4]
downward = [[0, 0, 0], [0, 0, -1], [0, 0, -1], [0, 0, 0]]
loads = mv.vector(downward).field()                                 # Vector+[4]

forces = stiffness(loads)                                           # Vector+[4]
displacements = stiffness.solve(loads)                              # Vector+[4]
print(displacements)
print(stiffness(stiffness))
```

```text
Extensor(extrinsic vector[4], shape=())
Extensor(extrinsic vector[4] <- extrinsic vector[4], shape=())
```

Binding a field into a field axis sums over the paired input sites so each output site receives every input site's contribution. Composition sums along every path through the shared sites, and `.solve()` solves the coupled system across all sites and blades at once; solving against a map preserves its inputs, so `stiffness.solve(stiffness)` is the identity on `Vector+[4]`.

`stiffness.adjoint()` takes each block's adjoint and exchanges output and input sites so the scalar product summed over sites carries over, and `.adjugate()` does the same with `&` read extrinsic first. A map with sites on only one axis maps into or out of a single field: the adjoint of `Vector+[4] <- Vector+` (which spreads one vector across four sites) is `Vector+ <- Vector+[4]` (which sums them back). Independent maps at each site use a batch axis (`.batch()`), whereas `maps.on_diagonal()` places a field of maps `Vector+[4] <- Vector+` along the site diagonal as `Vector+[4] <- Vector+[4]`.

Values and maps without sites broadcast identically across every site:

| Expression | Meaning |
| --- | --- |
| `stiffness.solve(-mv.z)` | solves for the sag under a uniform load at every bead |
| `stiffness + Vector` | adds `Vector` along the site diagonal (`(stiffness + Vector)(loads) == stiffness(loads) + loads`) |
| `metric.solve(slope)` | solves `Scalar+ <- Bivector+[n]` site by site against `metric` |
| `(turn >> Vector)(stiffness)` | turns every output block |
| `turn >> stiffness(turn << Vector)` | transports the coupled stiffness into the turned frame |

Dense field maps support the full linear-algebra interface across all blocks at once: `lstsq` and `pinv` (leaving singular gauge directions at zero), `inverse`, `det`, `trace`, `cholesky`, `eigh` and `eig` (including against a metric field form, returning modes as a batch of fields), and `svd`. Symmetric forms over fields likewise support `eigh`, `lstsq` and `cholesky`.

In block-matrix notation a field map is a matrix of blocks, one block per pair of sites, with kernel shape `[4, 4, 3, 3]`: binding is the block matrix-vector product, composition is the block matrix product, and `solve` solves the coupled $4 \cdot 3$ linear system (`Scalar+[n] <- Scalar+[n]` being an ordinary $n \times n$ matrix).

## Derivatives with respect to a field

Differentiating with respect to a field keeps its sites inside the derivative's input axis, coupling every site to every other. The second derivative of a scalar function of `Vector+[4]` has type `Scalar+ <- (Vector+[4], Vector+[4])`, and solving it against the gradient gives the coupled Newton step:

```python
from numga.backend.jax import JaxContext, derivative

jax_mv = JaxContext(VGA3D, np.float64).multivector
springs = (jax_mv.scalar(weights[..., None]) * Vector).field(0, 1)  # Vector+[4] <- Vector+[4]
pull = jax_mv.vector(downward).field()                              # Vector+[4]


def energy(beads):
    """Spring energy less the work of the loads, summed over the beads."""
    return (beads.scalar_product(springs(beads)) / 2 - pull.scalar_product(beads)).sites.sum()


rest = jax_mv.vector(np.zeros((4, 3))).field()                      # Vector+[4]
gradient = derivative(energy)(rest)                                 # Scalar+ <- Vector+[4]
curvature = derivative(derivative(energy))(rest)                    # Scalar+ <- (Vector+[4], Vector+[4])
step = -curvature.solve(gradient)                                   # Vector+[4]
print(curvature.gatype.signature)
print((step - springs.solve(pull)).norm().batch().max() < 1e-12)
```

```text
extrinsic scalar <- extrinsic vector[4], extrinsic vector[4]
True
```

Because `energy` is quadratic, a single Newton step recovers `springs.solve(pull)`. Differentiating across a batch axis, by contrast, differentiates independent copies element by element.

## Sparse storage

Across a simplicial or cubical topology, most site pairs do not interact directly: a bead couples to its neighbours and a vertex to its incident edges. `Sparse` stores plain-number couplings (such as incidence signs on a `Simplicial` or `Cubical` `Topology`, [Topologies](topology.md), transposed via `.adjugate()`), while `SparseExtensor` stores typed `Extensor` cells linking each input site (`columns[k]`) to an output site (`rows[k]`), acting on the same fields as a dense field map:

```python
from numga.sparse import Sparse, SparseExtensor, spdiag

# Three springs along the string, each taking the difference of its two beads.
ends = SparseExtensor(mv.scalar([[-1], [1], [-1], [1], [-1], [1]]),
                      np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 2, 2, 3]), (3, 4))
stretches = ends * positions                                        # Vector+[3]
anchors = mv.scalar(np.ones((4, 1))).field()                        # Scalar+[4]
sparse_stiffness = (ends.adjugate() * ends + anchors) * Vector      # (Vector+ <- Vector+)[4 <- 4]
print((sparse_stiffness.solve(loads) - displacements).norm().batch().max() < 1e-12)
```

```text
True
```

`cells` has shape `[..., couplings]`, with any leading axes indexing separate sparse maps that share one sparsity pattern (`S[..., None]`), and `shape` is `(output_sites, input_sites)`. Plain-number `Sparse` maps carry no algebra until they meet a field, a `GAType` or a `SparseExtensor`, where their weights promote to `Scalar` cells of that algebra. Adding a field or a site-free value or map to a square sparse map adds along the diagonal: `(Vector - S)(f) == f - S(f)` and `(ends.adjugate() * ends + anchors) * f == ends.adjugate() * ends * f + anchors * f`.

A sparse map couples sites through whichever product an expression writes: `ends * positions`, `ends ^ positions`, `ends | positions` and `ends & positions` multiply each cell with the element at its column and sum at the rows, while a field on the left (`stretches * ends`) pairs with the rows. Two sparse maps multiply their cells along shared sites, multiplying by a `GAType` or site-free map (`(ends.adjugate() * ends) * Vector`, `vertex_areas * Even.dual()`) produces map cells that apply and compose, and calling a field of maps (`maps(sparse_stiffness)`) composes each site's map with that row's cells.

Transposing the couplings from rows to columns belongs exclusively to `.adjugate()` and `.adjoint()`, while unary algebraic operations act cell by cell at every arity:

| Operation | Site couplings | Action inside each cell |
| --- | --- | --- |
| `adjugate` | transposed (maps, `Sparse`, and extrinsic `Scalar+` cells) | metric-free regressive adjugate (unchanged on scalars) |
| `adjoint` | transposed (maps, `Sparse`, and extrinsic `Scalar+` cells) | metric inner-product adjoint (unchanged on scalars) |
| `reverse` (`~`), `clifford_conjugate`, `involute`, `dual`, `dual_inverse`, grade selection | unchanged | applied cell by cell at every arity |

Because `ends` has extrinsic `Scalar+` cells, `ends.adjugate() * ends` builds the string's graph Laplacian just as `d0.adjugate() * spdiag(edge_weights) * d0` builds a weighted Laplacian from plain-number coboundary differences `d0` and per-edge weights. For general multivector couplings, multiplying by the input space (`M = couplings * Even`) forms a linear map whose `.adjugate()` and `.adjoint()` transpose both site couplings and each cell, while `~`, `clifford_conjugate`, `involute`, `dual` and `dual_inverse` always act cell by cell without swapping rows and columns.

Common sparse constructors and conversions:

| Helper / method | Result |
| --- | --- |
| `spdiag(field)` | places each site's value or map on its own diagonal cell (alias for `SparseExtensor.from_diagonal(field)`) |
| `maps.on_diagonal()` | diagonal sparse or dense map from a field of maps (`maps.on_diagonal().solve(f)`) |
| `sparse.diagonal()` | extracts the diagonal cells back as a field |
| `Sparse.selection(indices, size)` | plain-number sparse gather from an index array |
| `sparse.to_dense()` | materializes the dense `Out[rows] <- In[cols]` extensor |

Sparse `solve`, `lstsq` and `eigh` take map cells and multivector fields and dispatch through SciPy on the NumPy backend, with `eigh` returning modes as a batch of fields (pairing duality maps through `&` into a symmetric pencil).

In block-matrix notation a sparse extensor of map cells is a block-sparse matrix over the algebra's blade subspaces, and its adjugate or adjoint transposes the block graph while acting on every block.

## Graded cochains

An `Extensor` field places multivectors of the algebra at one set of sites, such as vertices or top elements. A topological cochain instead assigns values to oriented elements of a `Topology` ([Topologies](topology.md)) by element dimension: `0`-cochains on vertices, `1`-cochains on edges, `2`-cochains on faces, and so on. `MultiChain` holds those per-grade values in a single object over any `Topology` (`Simplicial`, `Cubical` or `Dual`), and `ChainMap` couples grades through sparse operators such as `topology.coboundary`:

```python
from numga.chains import MultiChain
from numga.topology import Cubical

torus = Cubical.torus((4, 4))
V, E, F = torus.n_elements
d = torus.coboundary

potential = MultiChain.from_grades({0: mv.scalar(np.arange(float(V))[:, None]).field()})
circulation = d * potential                                         # grade-1 cochain on [E]
flux = d * circulation                                              # grade-2 cochain on [F]
print(circulation.grades, flux[2].norm().batch().max() < 1e-12)
```

```text
(1,) True
```

Indexing `chain[k]` reads grade `k` (returning `0` when absent), `.select[k]` restricts to one or more grades, `.adjugate()` transposes `ChainMap` blocks (`d.adjugate()` applies boundary divergences from higher to lower grades), and versors transform every populated grade via `turn >> chain`.
