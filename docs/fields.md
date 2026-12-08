# Fields and field maps

This document is the reference for working with fields, coupled field maps, field derivatives, sparse storage and graded cochains in numga. Unlike a batch axis of independent copies, a field records coupled sites directly in an extensor's `GAType`, so applying a map or composing operators sums automatically across sites while keeping leading batch axes separate. The sections below cover site axes on dense `Extensor`s, linear algebra and JAX differentiation over fields, sparse operators (`Sparse` and `SparseExtensor`), and topological cochains (`MultiChain` and `ChainMap`). For the conceptual model behind arrays of additive extensors, fields and field adjugates, see [Fields and field maps](../articles/fields.md); for combinatorial topologies, see [Topologies](topology.md).

## Site axes on `Extensor`

A field attaches a site count to one or more structural axes of an `Extensor`'s `GAType` (`extrinsic vector[4]`). In memory, site axes sit between leading batch axes and trailing blade axes, `[batch..., site_axes..., output_blades, input_blades...]`, while `.shape` counts batch axes only.

| Method / property | Effect |
| --- | --- |
| `x.field(*axes)` | promotes trailing batch axes onto structural axes `axes` (default `(0,)`, the output); zero-copy view |
| `x.batch()` | moves all site axes back onto trailing batch axes; zero-copy view |
| `x.gatype.fields` | tuple of `(axis, n_sites)` pairs recorded on the type |
| `x.sites.sum()`, `x.sites.mean()` | reduces over the output's site axis, leaving batch axes untouched |
| `maps.on_diagonal()` | embeds a field of unary maps `Out[n] <- In` onto the site diagonal `Out[n] <- In[n]` |

Operations on elements act site by site, site-free values broadcast identically across every site, and leading batch axes stay independent copies in front of the sites:

```python
import numpy as np

from numga import NumpyContext
from numga.algebras import VGA3D

mv = NumpyContext(VGA3D).multivector
Scalar, Vector = VGA3D.gatype.scalar(), VGA3D.gatype.vector()       # Scalar+, Vector+

positions = mv.vector([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]).field()  # Vector+[4]
turn = (mv.xy * 0.25).exp()                                         # [] Rotor+
turns = (mv.xy * np.array([0.1, 0.2, 0.3])).exp()                   # [3] Rotor+
print(positions)
print(turn >> positions)
print(turns >> positions)
print(positions.norm().sites.sum())
```

```text
Extensor(extrinsic vector[4], shape=())
Extensor(extrinsic vector[4], shape=())
Extensor(extrinsic vector[4], shape=(3,))
Extensor(extrinsic scalar, shape=())
```

## Dense field maps and linear algebra

Promoting two trailing batch axes with `.field(0, 1)` builds a coupled map `Out[m] <- In[n]` from a `[..., m, n]` batch of `Out <- In` blocks. Calling a field map sums over paired input sites, composition sums along shared intermediate sites, and a map with sites on only one axis spreads a single value to a field (`Out[n] <- In`) or sums a field back to one value (`Out <- In[n]`):

```python
weights = np.array([[2, -1, 0, 0], [-1, 3, -1, 0], [0, -1, 3, -1], [0, 0, -1, 2.0]])
stiffness = (mv.scalar(weights[..., None]) * Vector).field(0, 1)    # Vector+[4] <- Vector+[4]
downward = [[0, 0, 0], [0, 0, -1], [0, 0, -1], [0, 0, 0]]
loads = mv.vector(downward).field()                                 # Vector+[4]

displacements = stiffness.solve(loads)                              # Vector+[4]
print(displacements)
print(stiffness(stiffness))
```

```text
Extensor(extrinsic vector[4], shape=())
Extensor(extrinsic vector[4] <- extrinsic vector[4], shape=())
```

Broadcasting and diagonal promotion rules on dense field maps:

| Expression | Behaviour |
| --- | --- |
| `stiffness.solve(-mv.z)` | broadcasts a site-free right-hand side across output sites before solving |
| `stiffness + Vector`, `stiffness + maps` | embeds a site-free or output-only unary map along the site diagonal of a square map |
| `metric.solve(slope)` | solves a site-free map or form independently at every site of a field `rhs` |
| `(turn >> Vector)(stiffness)` | composes a site-free map with every output block |
| `turn >> stiffness(turn << Vector)` | transforms input and output blocks at every site |

Linear algebra and transpose dispatch over dense field maps and coupled bilinear forms (`Scalar <- (X[n], X[n])`; see [Geometric linear algebra](../articles/geometric_linear_algebra.md) for the conceptual model):

| Method | Behaviour |
| --- | --- |
| `adjugate()` | exchanges input/output site axes and takes each block's metric-free `&` adjugate (extrinsic first) |
| `adjoint()` | exchanges input/output site axes and takes each block's metric `scalar_product` adjoint |
| `solve(rhs)`, `lstsq(rhs)`, `pinv()` | solves coupled systems across sites and blades, preserving any extra inputs on `rhs` |
| `inverse()`, `det()`, `trace()`, `cholesky()` | acts on the coupled endomorphism or square form (`trace` sums diagonal site blocks) |
| `eigh([metric])`, `eigvalsh([metric])` | Hermitian spectrum over endomorphisms, forms, or duality maps (paired via `&` against `metric`); returns `[..., modes]` |
| `eig([metric])`, `eigvals([metric])`, `svd()`, `svdvals()` | general spectrum and reduced SVD over coupled sites and blades; modes sit on the trailing batch axis |

## Derivatives with respect to a field

On the JAX backend, `derivative` preserves site axes on the differentiated input, so differentiating a scalar function of `Vector+[n]` produces `Scalar+ <- Vector+[n]` and differentiating twice produces the coupled bilinear form `Scalar+ <- (Vector+[n], Vector+[n])`:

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

## Sparse storage (`Sparse` and `SparseExtensor`)

`Sparse` (`numga.sparse`) stores plain-number couplings `(cells, rows, columns, shape)` with no algebra attached, deduplicating repeated `(row, column)` pairs by summing into canonical sorted order. `SparseExtensor` stores typed `Extensor` cells of shape `[..., couplings]` linking input `columns[k]` to output `rows[k]` across `shape = (output_sites, input_sites)`, where any leading axes batch independent maps sharing one sparsity pattern (`S[index]`, `S.sum(axis)`, `S.mean(axis)`).

```python
from numga.sparse import Sparse, SparseExtensor, spdiag

ends = SparseExtensor(mv.scalar([[-1], [1], [-1], [1], [-1], [1]]),
                      np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 2, 2, 3]), (3, 4))
anchors = mv.scalar(np.ones((4, 1))).field()                        # Scalar+[4]
sparse_stiffness = (ends.adjugate() * ends + anchors) * Vector      # (Vector+ <- Vector+)[4 <- 4]
print((sparse_stiffness.solve(loads) - displacements).norm().batch().max() < 1e-12)
```

```text
True
```

Constructors and conversions:

| Constructor / method | Result |
| --- | --- |
| `Sparse(cells, rows, columns, shape)` | algebra-free numeric sparse map; promotes to extrinsic `Scalar+` cells when meeting an algebra |
| `SparseExtensor(cells, rows, columns, shape)` | typed sparse extensor with `cells` of shape `[..., n_couplings]` |
| `Sparse.from_columns(columns, cells, n_inputs)` | builds row-wise couplings from `[n_rows, k]` column indices and `[..., n_rows, k]` cells |
| `Sparse.from_indices(cells, rows, columns, shape)` | broadcasts and flattens `rows` and `columns` against the trailing axes of `cells` |
| `Sparse.selection(indices, n_inputs)` | numeric `0`/`1` gather map; preserves unit-versor and subtype traits when multiplying a field |
| `spdiag(field)` / `SparseExtensor.from_diagonal(field)` | square diagonal `SparseExtensor` holding each site's value or map on `(i, i)` |
| `sparse.diagonal()` | extracts `(i, i)` cells as a field over `shape[0]` sites, zero-filling uncoupled rows |
| `sparse.to_dense()` | materializes the dense `Extensor` field map `Out[rows] <- In[cols]` |

Products, composition and diagonal promotion:

| Expression | Behaviour |
| --- | --- |
| `S * f`, `S ^ f`, `S \| f`, `S & f` | pairs each cell with `f[columns]` and sums into `rows` |
| `f * S`, `f ^ S`, `f \| S`, `f & S` | pairs `f[rows]` with each cell and sums into `columns` |
| `S * T`, `S ^ T`, `S \| T`, `S & T` | chains cell products across shared intermediate sites |
| `S * Type`, `S * value`, `value * S` | multiplies every cell by a `GAType` or site-free `Extensor` without transposing (`Type * S` transposes so `(Type * S)(f) == f * S`) |
| `M(f)`, `M(N)` | evaluates or composes arity-1 map cells across sites (arrays passed to `M(...)` promote to `Scalar+` fields) |
| `F(S)` | composes a field of maps `F` (or site-free map) with `S` row by row (`spdiag(F)(S)`) |
| `S + F`, `S + M` | adds a field or site-free value/map along the site diagonal of a square sparse map |

Transposing vs. cell-wise operations:

| Operation | Site couplings | Action inside each cell |
| --- | --- | --- |
| `adjugate()` | transposed (arity-1 maps, `Sparse`, and extrinsic `Scalar+` cells) | metric-free regressive adjugate (unchanged on scalars) |
| `adjoint()` | transposed (arity-1 maps, `Sparse`, and extrinsic `Scalar+` cells) | metric inner-product adjoint (unchanged on scalars) |
| `reverse()` (`~`), `clifford_conjugate()`, `involute()`, `dual()`, `dual_inverse()`, `select_*`, `restrict_*` | unchanged | applied cell by cell at every arity |

Sparse solvers (NumPy backend via SciPy, supporting leading batch axes):

| Method | Requirement & solver |
| --- | --- |
| `solve(rhs)` | square map cells (`maps_equal_dimensions`); caches SciPy `splu` factors on `operator.factors` |
| `lstsq(rhs)` | arity-1 map cells; SciPy iterative `lsqr` returning minimum-coordinate-norm solution |
| `eigh(metric, n_modes)` | endomorphism or duality-map (`is_correlation`) cells; shift-invert `eigsh` near zero (duality maps paired through `&` into a symmetric pencil) |

## Graded cochains (`MultiChain` and `ChainMap`)

`MultiChain` (`numga.chains`) stores a formal sum of per-grade field `Extensor`s over a `Topology` (`0`-cochains on vertices, `1`-cochains on edges, `2`-cochains on faces, leaving absent grades unallocated as `None`), and `ChainMap` stores block-sparse `(dst_grade, src_grade)` operators over `Sparse` or `SparseExtensor` blocks:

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

| Class / method | Effect |
| --- | --- |
| `MultiChain(*chains)`, `MultiChain.from_grades(mapping, n_grades)` | builds a graded cochain from per-grade fields |
| `MultiChain.zeros(ctx, counts, gatypes, shape=())` | allocates zero-initialized cochains over `counts` sites per grade |
| `chain[k]`, `chain.grades`, `chain.select[...]`, `chain.restrict[...]`, `chain.sites.sum()` | reads grade `k`, projects populated grades, or sums all populated grades over sites |
| `ChainMap.from_shift(blocks, shift)`, `ChainMap.coboundary(topology, transport=None)` | builds shift-`±1` graded operators or parallel-transported coboundaries |
| `ChainMap.diagonal(weights)`, `ChainMap.identity(counts)`, `ChainMap.parity(counts)` | diagonal per-grade weights/maps, identity, or grade-parity `(-1)^k` operator |
| `op(chain)`, `op(other)`, `op.adjugate()`, `op.adjoint()`, `op.to_linear_operator(template)` | applies, composes, transposes `(dst, src)` blocks, or exports a SciPy `LinearOperator` |
