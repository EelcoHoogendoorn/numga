# Fields and field maps

This document is the reference for fields, coupled field maps, sparse operators, field derivatives and graded cochains in numga. Unlike a batch axis of independent copies, a field records coupled sites directly in an extensor's `GAType`, so calling a map or composing operators sums across sites automatically while keeping leading batch axes separate. [Extensor syntax and methods](extensor_syntax.md) covers site-free maps and independent batches, and [Topologies](topology.md) covers combinatorial connectivity. See [Orientation in numga](orientation.md) and [Conventions](conventions.md) for signs and identities, [Internals](internals.md) for storage and dispatch, and [Fields and field maps](../articles/fields.md) for the conceptual model.

## Site axes on `Extensor`

A field attaches a site count to one or more structural axes of an `Extensor`'s `GAType`, where axis `0` is the output and axes `1, 2, ...` are the inputs. In memory, site axes sit between leading batch axes and trailing blade axes, `[batch..., site_axes..., output_blades, input_blades...]`, while `.shape` reports leading batch axes only. Calling `.field(*axes)` promotes the trailing `len(axes)` batch axes onto structural axes `axes` as a zero-copy view, leaving earlier batch axes intact. Calling `.batch()` moves every site axis back onto trailing batch axes without copying.

| Method / property | Effect |
| --- | --- |
| `x.field(*axes)` | promotes trailing batch axes onto structural axes `axes` (default `(0,)`, the output); zero-copy view |
| `x.batch()` | moves all site axes back onto trailing batch axes; zero-copy view |
| `x.gatype.fields` | tuple of `(axis, n_sites)` pairs recorded on the type |
| `x.sites.sum()`, `x.sites.mean()` | reduces over the output's site axis, leaving batch axes untouched |
| `maps.on_diagonal()` | embeds a field of unary maps `Out[n] <- In` onto the site diagonal `Out[n] <- In[n]` |

Operations on field elements act site by site, site-free values broadcast across every site, and leading batch axes remain independent copies ahead of the site axes:

```python
import numpy as np

from numga import NumpyContext
from numga.algebras import VGA3D

mv = NumpyContext(VGA3D).multivector
Vector = VGA3D.gatype.vector()                                      # Vector+

raw = mv.vector([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])       # [4] Vector+
values = raw.field()                                                # Vector+[4]
turn = (mv.xy * 0.25).exp()                                         # [] Rotor+
turns = (mv.xy * np.array([0.1, 0.2, 0.3])).exp()                   # [3] Rotor+

print(raw.shape, raw.gatype.fields)
print(values.shape, values.gatype.fields, values.kernel.shape)
print((turns >> values).shape, (turns >> values).gatype.fields)
print(values.norm().sites.sum().gatype.signature)
```

```text
(4,) ()
() ((0, 4),) (4, 3)
(3,) ((0, 4),)
extrinsic scalar
```

Site assignments distinguish three map structures over `n` sites:

| Structure | Type | Construction |
| --- | --- | --- |
| Distributing one input (or summing a field) | `Out[n] <- In` (or `Out <- In[n]`) | `.field()` on a `[..., n]` batch of unary maps puts sites on axis `0`; `.field(1)` puts them on input axis `1` |
| Site-diagonal map | `Out[n] <- In[n]` | `.on_diagonal()` on `Out[n] <- In` maps each site only to itself |
| Coupled field map | `Out[m] <- In[n]` | `.field(0, 1)` on `[..., m, n]` assigns output axis `0` and input axis `1`, keeping earlier batch axes intact |

```python
scales = mv.scalar(np.array([[1.0], [2.0], [3.0], [4.0]])).field()  # Scalar+[4]
spread = scales * Vector                                            # Vector+[4] <- Vector+
diag_map = spread.on_diagonal()                                     # Vector+[4] <- Vector+[4]
batched_blocks = (mv.scalar(np.ones((2, 4, 4, 1))) * Vector).field(0, 1)  # [2] Vector+[4] <- Vector+[4]

print(spread.gatype.fields, diag_map.gatype.fields)
print(batched_blocks.shape, batched_blocks.gatype.fields, batched_blocks.kernel.shape)
```

```text
((0, 4),) ((0, 4), (1, 4))
(2,) ((0, 4), (1, 4)) (2, 4, 4, 3, 3)
```

## Dense field maps and linear algebra

Calling a coupled field map sums over paired input sites, and composing two field maps sums along their shared intermediate sites:

```python
weights = np.array([[2, -1, 0, 0], [-1, 3, -1, 0], [0, -1, 3, -1], [0, 0, -1, 2.0]])
stiffness = (mv.scalar(weights[..., None]) * Vector).field(0, 1)    # Vector+[4] <- Vector+[4]
downward = [[0, 0, 0], [0, 0, -1], [0, 0, -1], [0, 0, 0]]
loads = mv.vector(downward).field()                                 # Vector+[4]

response = stiffness.solve(loads)                                   # Vector+[4]
composed = stiffness(stiffness)                                     # Vector+[4] <- Vector+[4]
print(response.shape, response.gatype.fields, response.kernel.shape)
print(composed.gatype.signature)
```

```text
() ((0, 4),) (4, 3)
extrinsic vector[4] <- extrinsic vector[4]
```

Broadcasting and diagonal promotion rules on dense field maps:

| Expression | Behaviour |
| --- | --- |
| `stiffness.solve(-mv.z)` | broadcasts a site-free right-hand side across output sites before solving |
| `stiffness + Vector`, `stiffness + maps` | embeds a site-free or output-only unary map along the site diagonal of a square map |
| `metric.solve(slope)` | solves a site-free map or form independently at every site of a field `rhs` |
| `(turn >> Vector)(stiffness)` | composes a site-free map with every output block |
| `turn >> stiffness(turn << Vector)` | transforms input and output blocks at every site |

Linear algebra and transpose operations act over dense coupled field maps and coupled bilinear forms (`Scalar <- (X[n], X[n])`; see [Geometric linear algebra](../articles/geometric_linear_algebra.md) for the conceptual model). Spectral methods place modes on the trailing batch axis `[..., modes]`:

| Method | Accepted operands | Result & behaviour |
| --- | --- | --- |
| `adjugate()`, `adjoint()` | unary field maps | exchanges site axes; takes each block's metric-free `&` adjugate (extrinsic first) or metric `scalar_product` adjoint |
| `solve(rhs)`, `lstsq(rhs)` | map or form systems (or site-free operator with field `rhs`) | solves coupled systems across sites and blades, preserving `rhs` inputs; site-free operators solve per site |
| `pinv()` | unary field maps | Moore–Penrose pseudoinverse across coupled sites and blades |
| `inverse()`, `det()`, `trace()` | coupled endomorphisms | composition inverse, determinant, or sum of diagonal site-block traces |
| `cholesky()` | Hermitian positive-definite endomorphisms or square forms | lower-triangular Cholesky factor in the same field layout |
| `eigh()`, `eigvalsh()` | Hermitian endomorphisms or square forms | ascending eigenvalues `[..., modes] Scalar+`, with modal fields `[..., modes] X[n]` from `eigh` |
| `eigh(metric)`, `eigvalsh(metric)` | matching endomorphisms, square forms, or duality maps (paired via `&`) with positive-definite `metric` | generalized Hermitian eigenvalues and `metric`-orthonormal modal fields (values alone from `eigvalsh`) |
| `eig([metric])`, `eigvals([metric])` | coupled endomorphisms (matching `metric` solved via `metric.solve(operator)`) | general eigenvalues and right modal fields (values alone from `eigvals`) |
| `svd()`, `svdvals()` | unary field maps | reduced SVD `(left_modes, singular_values, right_modes)` across coupled sites and blades (values alone from `svdvals`) |

## Sparse storage (`Sparse` and `SparseExtensor`)

`Sparse` (`numga.sparse`) stores algebra-free plain-number couplings `(cells, rows, columns, shape)`, deduplicating repeated `(row, column)` pairs by summing into canonical sorted order. `SparseExtensor` stores typed `Extensor` cells of shape `[..., couplings]` linking input `columns[k]` to output `rows[k]` across `shape = (output_sites, input_sites)`. Any leading axes batch independent maps sharing one sparsity pattern (`S[index]`, `S.sum(axis)`, `S.mean(axis)`).

The four-site system above builds the same operator sparsely without materializing zero blocks:

```python
from numga.sparse import SparseExtensor

ends = SparseExtensor(mv.scalar([[-1], [1], [-1], [1], [-1], [1]]),
                      np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 2, 2, 3]), (3, 4))
anchors = mv.scalar(np.ones((4, 1))).field()                        # Scalar+[4]
sparse_stiffness = (ends.adjugate() * ends + anchors) * Vector      # (Vector+ <- Vector+)[4 <- 4]

print((sparse_stiffness.solve(loads) - response).norm().batch().max() < 1e-12)
print(sparse_stiffness.to_dense().gatype.fields)
```

```text
True
((0, 4), (1, 4))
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
| `S.diagonal()` | extracts `(i, i)` entries over `shape[0]` sites, zero-filling uncoupled rows (dense array on numeric `Sparse`; field `Extensor` on `SparseExtensor`) |
| `M.to_dense()` | materializes a dense two-field `Extensor` (`Out[rows] <- In[cols]` on unary map cells) |

Operations below are keyed by operand kind: `S`, `T` for numeric `Sparse` or multivector-celled `SparseExtensor`; `M`, `N` for unary map-celled `SparseExtensor`; `array` for a plain NumPy array; `f` for a field; and `F` for a field of maps. Numeric `Sparse` supports `S(array)`, `S * array`, and `S * T` on its own, promoting to extrinsic `Scalar+` cells when meeting an algebra. Typed `SparseExtensor` cells support the full set of geometric products:

| Expression | Behaviour |
| --- | --- |
| `S(array)` | numeric `Sparse`: gathers last axis `[..., shape[1]]` and sums into `[..., shape[0]]` |
| `S * array` | numeric `Sparse`: scales `S.cells` elementwise without contracting sites |
| `S * T` | numeric `Sparse`: composes plain-number maps across shared intermediate sites |
| `S * f`, `S ^ f`, `S \| f`, `S & f` | typed cells: pairs each cell with `f[columns]` and sums into `rows` |
| `f * S`, `f ^ S`, `f \| S`, `f & S` | typed `SparseExtensor`: pairs `f[rows]` with each cell and sums into `columns` (on numeric `Sparse`, `f * S` equals `S * f`) |
| `S * T`, `S ^ T`, `S \| T`, `S & T` | typed cells: chains cell products across shared sites (`M * N` multiplies map outputs rather than composing them) |
| `S * Type`, `S * value`, `value * S` | multiplies every cell by a `GAType` or site-free `Extensor` without transposing (`Type * S` on typed `SparseExtensor` transposes so `(Type * S)(f) == f * S`) |
| `M(f)`, `M(N)` | evaluates unary map cells on a field or composes unary maps across shared sites (arrays promote to `Scalar+` fields) |
| `F(S)` | composes a field of maps `F` row by row (`spdiag(F)(S)`); site-free maps broadcast across rows |
| `S + f`, `M + F` | adds a field, site-free value (`S + value`), or map (`M + map`) along a square sparse diagonal (`S + T`, `M + N` merge equal-shape maps) |

Transposing vs. cell-wise operations:

| Operation | Site couplings | Action inside each cell |
| --- | --- | --- |
| `adjugate()` | transposed (arity-1 maps, `Sparse`, extrinsic `Scalar+` cells) | metric-free regressive adjugate (unchanged on scalars) |
| `adjoint()` | transposed (arity-1 maps, `Sparse`, extrinsic `Scalar+` cells) | metric inner-product adjoint (unchanged on scalars) |
| `reverse()` (`~`), `clifford_conjugate()`, `involute()`, `dual()`, `dual_inverse()`, `select_*`, `restrict_*` | unchanged | applied cell by cell at every arity |

Sparse solvers run on the NumPy backend via SciPy (`numga[linalg]`) and support leading batch axes:

| Method | Requirement & solver |
| --- | --- |
| `solve(rhs)` | square site shape (`shape[0] == shape[1]`) and equal-dimension map cells (`maps_equal_dimensions`); caches SciPy `splu` factors on `operator.factors` |
| `lstsq(rhs)` | arity-1 map cells; SciPy iterative `lsqr` returning the minimum-coefficient-norm field |
| `eigh(metric, n_modes)` | matching endomorphism or duality-map (`is_correlation`) cells; shift-invert `eigsh` returning the `n_modes` smallest-magnitude eigenpairs near zero, pairing duality maps through `&` into a symmetric pencil |

## Derivatives with respect to a field

On the JAX backend (`numga[jax]`), `derivative` preserves site axes on the differentiated input. Differentiating a scalar function of `Vector+[n]` keeps a site-free `Scalar+` output on axis `0` and puts `n` on input axis `1`, giving `Scalar+ <- Vector+[n]` with kernel shape `(n, 1, 3)`. A second differentiation puts `n` on input axes `1` and `2`, giving the coupled bilinear form `Scalar+ <- (Vector+[n], Vector+[n])` with kernel shape `(n, n, 1, 3, 3)`. The example below reuses `weights` and `downward` from [Dense field maps and linear algebra](#dense-field-maps-and-linear-algebra):

```python
from numga.backend.jax import JaxContext, derivative

jax_mv = JaxContext(VGA3D, np.float64).multivector
springs = (jax_mv.scalar(weights[..., None]) * Vector).field(0, 1)  # Vector+[4] <- Vector+[4]
pull = jax_mv.vector(downward).field()                              # Vector+[4]


def energy(field):
    """Quadratic spring energy less the work of the loads, summed over sites."""
    return (field.scalar_product(springs(field)) / 2 - pull.scalar_product(field)).sites.sum()


zero = jax_mv.vector(np.zeros((4, 3))).field()                      # Vector+[4]
gradient = derivative(energy)(zero)                                 # Scalar+ <- Vector+[4]
curvature = derivative(derivative(energy))(zero)                    # Scalar+ <- (Vector+[4], Vector+[4])
step = -curvature.solve(gradient)                                   # Vector+[4]

print(gradient.gatype.fields, gradient.kernel.shape)
print(curvature.gatype.fields, curvature.kernel.shape)
print(curvature.gatype.signature)
print((step - springs.solve(pull)).norm().batch().max() < 1e-12)
```

```text
((1, 4),) (4, 1, 3)
((1, 4), (2, 4)) (4, 4, 1, 3, 3)
extrinsic scalar <- extrinsic vector[4], extrinsic vector[4]
True
```

## Graded cochains

`MultiChain` and `ChainMap` (`numga.chains`) collect fields and block-sparse operators across all cell degrees of a `Topology`. A `MultiChain` stores a tuple of per-degree field `Extensor`s (`0`-cochains on vertices, `1`-cochains on edges, `2`-cochains on faces), leaving absent degrees unallocated as `None`. A `ChainMap` stores block-sparse `(dst_degree, src_degree)` operators over `Sparse` or `SparseExtensor` blocks and acts on `MultiChain` and `ChainMap` operands.

```python
from numga.chains import MultiChain
from numga.topology import Cubical

torus = Cubical.torus((4, 4))
V, E, F = torus.n_elements
d = torus.coboundary

potential = MultiChain.from_grades({0: mv.scalar(np.arange(float(V))[:, None]).field()})
circulation = d * potential                                         # degree-1 cochain on [E]
flux = d * circulation                                              # degree-2 cochain on [F]
print(circulation.grades, flux[2].gatype.signature, flux[2].norm().batch().max() < 1e-12)
```

```text
(1,) extrinsic scalar[16] True
```

In this example, the algebraic value at every cell stays `Scalar+` as the cochain moves from topological degree `0` (vertices) to degree `1` (edges) and degree `2` (faces). Indexing and projection keep topological cell degrees separate from algebraic blade grades. `chain[k]` returns the field `Extensor` at degree `k`, `chain.grade(k)` isolates degree `k` as a single-degree `MultiChain`, and `chain.select[k]` / `chain.restrict[k]` project algebraic blade grades inside every populated field. Calling `chain.sites.sum()` sums across both sites and degrees into one site-free `Extensor`:

| Class / method | Effect |
| --- | --- |
| `MultiChain(*chains)`, `MultiChain.from_grades(mapping, n_grades)` | builds a graded cochain from per-degree fields |
| `MultiChain.zeros(ctx, counts, gatypes, shape=())` | allocates zero-initialized cochains over `counts` sites per degree |
| `chain[k]`, `chain.grade(k)`, `chain.grades` | extracts degree-`k` field, isolates degree `k` as a `MultiChain`, or lists populated degrees |
| `chain.select[...]`, `chain.restrict[...]` | projects algebraic blade grades across every populated field |
| `chain.sites.sum()` | sums across sites and degrees into one site-free `Extensor` |
| `chain.pack()`, `template.unpack(array)` | flattens populated degrees into `[..., total_dof]` and restores per-degree fields |
| `ChainMap.from_shift(blocks, shift)`, `ChainMap.coboundary(topology, transport=None)` | builds degree-shifting graded operators or parallel-transported coboundaries |
| `ChainMap.diagonal(weights)`, `ChainMap.identity(counts)`, `ChainMap.parity(counts)` | diagonal per-degree weights or maps, identity, or degree-parity `(-1)^k` operator |
| `op(chain)`, `op(other)`, `op.adjugate()`, `op.adjoint()`, `op.to_linear_operator(template)` | applies, composes, transposes `(dst, src)` blocks, or exports a SciPy `LinearOperator` |
