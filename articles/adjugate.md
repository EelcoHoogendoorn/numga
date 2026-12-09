# The adjugate

This document examines the adjugate in an oriented geometric algebra with [extensors](multiple_lenses.md), the complementary map obtained by moving a linear map from one side of [the regressive product](regressive_product.md) to the other. It develops the operation on its own terms, setting out its algebraic properties and the main roles it plays in models built on [complementary pairings](complementarity.md).

Alongside that development, this document compares the adjugate with similar but distinct map reversal operations such as the matrix transpose, the metric adjoint and the Hermitian dagger. Examining them side by side clarifies where they agree and where they diverge, and [an operation count](#appendix-usage-in-numga-examples) across [`numga` examples](../examples/README.md) shows the adjugate outnumbering the metric adjoint by more than twenty to one.

## Definition and algebraic properties

A pinhole camera projects a scene point onto an image sensor without an inverse, because every point along a sight ray lands on the same pixel. A cutting plane on the sensor tests whether a projected point lies on it through the metric-free regressive pairing `plane & camera(point)`. Asking which plane in the scene passes through every point that maps onto that sensor plane moves `camera` to the other side of the pairing, yielding `camera.adjugate()(plane)` as a plane through the pinhole in a [multiview reconstruction](../examples/estimation/multiview/multiview_reconstruction.ipynb) example:

```python
plane & camera(point) == camera.adjugate()(plane) & point     # [] Scalar+
```

That pullback uses no inverse of `camera` and no metric on projective space, because points and planes already pair across complementary grades and orientations.

The same relation defines the adjugate `A.adjugate()` of any linear map `A` between subspaces of an oriented geometric algebra. Because the regressive product pairs every subspace nondegenerately with its oppositely oriented complement inside the same algebra ([Complementarity](complementarity.md)), moving `A` across that pairing fixes `A.adjugate()` uniquely. When `A` maps an intrinsic space `V` to an intrinsic space `W`, `A.adjugate()` maps the extrinsic complement of `W` to the extrinsic complement of `V`, shifting grade $k$ to $n - k$ and flipping orientation. Keeping the extrinsic factor first on both sides handles every combination of orientations uniformly without dimension-dependent signs ([The regressive product](regressive_product.md#linear-maps-and-dual-pullbacks)).

From that defining identity, the basic algebraic rules follow directly for linear maps `A` and `B` and scalars `a` and `b`:

```python
A.adjugate().adjugate() == A                                       # [] Antivector- <- Antivector-
(A(B)).adjugate() == B.adjugate()(A.adjugate())                    # [] Vector+ <- Vector+
(a * A + b * B).adjugate() == a * A.adjugate() + b * B.adjugate()  # [] Vector+ <- Vector+
```

The adjugate is linear, reverses the order of composition, and is its own inverse in every dimension. When `A` is invertible, taking the inverse and taking the adjugate commute. Because every complementary subspace sits inside the same oriented algebra, any element produced by `A.adjugate()` remains a full multivector that combines directly through outer products, regressive products, reflections and duality maps.

## Pullbacks, symmetry and congruences

A linear map that drops dimensions has no inverse, yet its adjugate pulls measurements and forces back directly. A model of a rotating body represents a turning rate as an extrinsic bivector and a point's velocity as its commutator with the point. Pulling an extrinsic force back through that motion map's adjugate yields the intrinsic torque or forque acting on the body by virtual work:

```python
motion = point.commutator(Rate)                # [] Antivector- <- Bivector+
torque = motion.adjugate()(force)              # [] Antibivector-
force & motion(rate) == rate & torque          # [] Scalar+
```

The same three lines hold unchanged across Euclidean dimensions and in projective rigid-body mechanics without introducing a cross product or inverting `motion`. For a partial-join map with a fixed point or four-current, the adjugate likewise yields partial contraction directly, linking projective incidence planes with the Lorentz four-force ([The regressive product](regressive_product.md#mechanics-and-electrodynamics)).

For a [duality map](complementarity.md) `D` between a space and its oppositely oriented complement, `D.adjugate()` acts between the same input and output spaces as `D`. Comparing `D` with `D.adjugate()` therefore defines symmetry (`D == D.adjugate()`) and antisymmetry (`D == -D.adjugate()`) uniformly in even and odd dimensions, without a metric. Any duality map splits cleanly into symmetric and antisymmetric parts, separating reciprocal storage or dissipation (such as inertias, polarities and stiffnesses) from symplectic pairings and magnetic-field-reversed couplings.

Composing a duality map on both sides with a linear map and its adjugate transports that duality map between spaces while keeping its symmetry and signature intact, without inverting the transport map. Pulling an image conic back along a pinhole camera gives a sight cone in a [multiview reconstruction](../examples/estimation/multiview/multiview_reconstruction.ipynb) example, while pushing a pose covariance forward along a linearized motion map gives a position covariance in a [Kalman filter](../examples/estimation/kalman/kalman.ipynb) example:

```python
cone = camera.adjugate()(conic(camera))        # [] Vector+ <- Antivector-
position_cov = shift(sigma(shift.adjugate()))  # [] Antivector- <- Vector+
```

The same defining identity extends unchanged to coupled field maps summed over site axes, where the global adjugate swaps site indices while taking each cell's single-site adjugate ([Fields and field maps](fields.md#the-adjugate-across-sites-and-cells)).

## Other map reversals

This section contrasts the adjugate with other map reversals in use across mathematics and physics. Any scalar pairing defines a map reversal by moving a linear map from one side of the pairing to the other, while matrix calculations also use a coordinate transpose that swaps entries directly. Common examples include the metric adjoint, the Hermitian adjoint and the matrix transpose, each resting on a different pairing or coordinate rule.

Each row pairs one map reversal with its geometric-algebra expression, its defining property, its matrix-notation counterpart and its metric requirement:

| Operation | Geometric algebra | Defining property | Matrix notation | Metric required |
| --- | --- | --- | --- | --- |
| Adjugate | `A.adjugate()` | Adjoint across the regressive pairing | None | No |
| Metric adjoint | `A.adjoint()` | Adjoint across `scalar_product` | $\langle A^\dagger w, v \rangle = \langle w, Av \rangle$ | Nondegenerate on input space |
| Hermitian adjoint | `duality.inverse()(duality(A).adjugate())` | Adjoint across positive-definite `duality` | $A^\dagger = \bar{A}^{\mathsf T}$ | Positive-definite `duality` |
| Transpose | None | Swaps raw array entries | $(M^{\mathsf T})_{ij} = M_{ji}$ | No |

Inside geometric algebra, the two primitive map reversals differ in which scalar pairing they use:

```python
A.adjugate()(c) & x == c & A(x)                             # [] Scalar+ (A on intrinsic spaces)
A.adjoint()(b).scalar_product(a) == b.scalar_product(A(a))  # [] Scalar+
```

For a linear map `A` from an intrinsic space `V` to an intrinsic space `W`, `A.adjugate()` maps between the oppositely oriented complements without a metric, whereas `A.adjoint()` maps `W` back to `V` at the same grade and orientation and requires a nondegenerate inner product on `V`. That metric adjoint applies when a calculation stays inside a nondegenerate inner-product space, for example when projecting an emission polarization axis orthogonally onto a ray's local screen in a [Kerr black hole](../examples/relativity/kerr/kerr.ipynb) example, whereas it does not exist on the degenerate projective space of the pinhole camera.

In matrix and linear-algebra notation, the matrix transpose is a rule on a table of numbers tied to a choice of bases, while the coordinate-free dual of a linear map $A: V \to W$ is the abstract dual map $A': W^* \to V^*$, whose elements sit outside $V$ and $W$ with no geometric products against the original vectors.

### Coordinate matrices

In orthonormal Euclidean coordinates on grade-one vectors, every basis vector squares to `+1`, so swapping the rows and columns of a coordinate matrix $M$ produces the same numbers as `A.adjoint()`. When complementary blades are ordered and signed to pair to `+1` with each basis vector, $M^{\mathsf T}$ matches `A.adjugate()` as well.

Outside that narrow setting, both operations separate from $M^{\mathsf T}$. In lexicographic blade order on three-space, swapping rows and columns no longer matches `A.adjugate()`, and in even dimensions a symmetric duality map (`D == D.adjugate()`) need not have a symmetric coordinate matrix. Meanwhile, `A.adjoint()` changes signs whenever basis blades square with mixed signs (as on mixed-grade maps in three-space or vectors in spacetime), and does not exist whenever a basis blade on the input space squares to zero, as in projective space or null thermodynamic spaces, whereas `A.adjugate()` remains defined everywhere.

### Hermitian daggers and skew-adjoint maps

When a model carries a positive-definite duality map whose `.dual()` includes multivector reversion, combining that duality map with `.adjugate()` builds Hermitian energies, adjoints and skew-adjoint operators directly inside real geometric algebra.

Pulling a weighted dual back through `.adjugate()` forms a symmetric quadratic energy in one line, without building a separate conjugate-transpose operator, as in a [spin transformations](../examples/surfaces/spin_transformations/spin_transformations.ipynb) example on triangulated surfaces:

```python
energy = residual.adjugate()(face_areas * residual.dual())          # (Odd- <- Even+)[vertices <- vertices]
```

When an equation requires a map reversed back onto the original state space, wrapping `.adjugate()` in a symmetric positive-definite duality map and its inverse builds it directly, as in the lattice Dirac operator of a [hydrogen molecule](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb) example:

```python
codifferential = electron_duality.inverse()(electron_duality(coboundary).adjugate())  # (Even+ <- Even+)[cells <- cells]
```

Testing whether an operator `A` is self-adjoint or skew-adjoint with respect to `duality` requires no inverse, only comparing `duality(A)` with its adjugate. On real Euclidean grade-one vectors, `scalar_product` is positive-definite without reversion, so `.adjoint()` builds skew-adjoint generators directly, as in a [Kitaev wire](../examples/quantum/kitaev_wire/kitaev_wire.ipynb) example. On mixed-grade spaces such as `Even+`, however, `scalar_product` omits reversion and gives scalars and bivectors opposite squares, so keeping the pairing inside an explicit duality map preserves the conjugation cleanly.

In complex linear algebra and quantum mechanics, these constructions are written through the Hermitian conjugate transpose $A^\dagger = \bar{A}^{\mathsf T}$, with quadratic energies written $A^\dagger M A$.

### Naming

Giving the regressive map reversal the name `adjugate`[^cofactor] and keeping `adjoint` for the metric map reversal minimizes the risk of name overloading and collision. In metric formulations of linear algebra in geometric algebra, the adjoint $\bar{f}$ of a linear function $f$ is defined through the scalar product, mapping grade $k$ back to grade $k$ and failing in degenerate signatures. Exterior algebra and projective geometry express pieces of the metric-free complement pairing through dual collineations and correlations on points and planes, without elevating it into one orientation-aware operator on arbitrary linear maps across all grades and mixed subspaces.

## Conclusion

Moving a linear map across the metric-free regressive pairing gives one operation that stays inside the algebra, handles singular pullbacks and virtual work without an inverse, tests symmetry and antisymmetry uniformly across dimensions, and transports duality maps by congruence.

Keeping the adjugate distinct from the metric inner-product adjoint, the Hermitian conjugate transpose and the coordinate matrix transpose separates map reversals that coincide only on orthonormal Euclidean grade-one vectors. Isolating the metric inside an explicit duality map or inner product while leaving metric-free map reversal to `.adjugate()` preserves exact grades, orientations and signs across algebras including Euclidean, Lorentzian, degenerate projective and mixed-grade settings.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): linear and multilinear maps built from geometric-algebra products.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation across reflections and dimensions.
- [The regressive product](regressive_product.md): the metric-free volume pairing, joins, contractions and dual pullbacks.
- [Complementarity](complementarity.md): complementary pairings and duality maps across geometry, mechanics, estimation and physics.
- [Fields and field maps](fields.md): coupled arrays of extensors where the global adjugate swaps site indices and takes each cell's adjugate.
- [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions, singular values and traces across grades, orientations and coupled fields.
- [Extensors, linear algebra, tensors and forms](frameworks.md): how matrices, tensors, exterior forms and specialized algebras sit inside geometric algebra and extensors.
- [Tensors and extensors](tensors_and_extensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between tensors and single-output extensors.
- [Extensors and common practice](common_practice.md): applied comparisons including surface normals, singular area transport and vibration modes.

## Appendix: usage in `numga` examples

Across 252 [`numga` examples](../examples/README.md), each row counts calls to one map reversal method in notebook code cells and the number of examples in which it appears:

| Operation | Uses | Examples |
| --- | ---: | ---: |
| Adjugate (`A.adjugate()`) | 659 | 123 |
| Metric adjoint (`A.adjoint()`) | 29 | 18 |

Across the notebooks, the metric-free adjugate outnumbers the metric adjoint by roughly 23 to 1 (and roughly 27 to 1 when the accompanying core modules are counted alongside the notebooks, at 1,368 calls against 51). That ratio reflects the [complementarity ansatz](complementarity.md) and mirror-equivariant, dimension-independent modelling rather than an aesthetic preference for the regressive product or the adjugate. Once quantities are placed in complementary grades and orientations so pairings remain independent of dimension, reflection and metric signature, operations such as pullbacks, virtual work, symmetry conditions and congruences run through `.adjugate()` rather than `.adjoint()`.

The 29 calls to `.adjoint()` across 18 notebooks fall into three small pockets: 2 examples compare `.adjoint()` directly against `.adjugate()` (a [Fresnel optics](../examples/electromagnetism/fresnel/fresnel.ipynb) example and an [area transport](../examples/mechanics/area_transport/area_transport.ipynb) example showing `.adjoint()` failing in degenerate projective space), 12 examples perform metric or orthogonal-group operations (such as Coxeter reflection symmetry, Majorana wire generators, orthonormal Kerr polarization screens, circle-metric Gauss-Newton steps and Neo-Hookean stretch stress), and 4 examples use `.adjoint()` to transpose site indices on scalar or rotor field maps without shifting grade. Across the rest of the collection, `.adjugate()` carries nearly every map reversal.

[^cofactor]: In matrix algebra, "adjugate" also names the classical cofactor transpose $\mathrm{adj}(A) = \det(A)A^{-1}$. Inside geometric algebra, that cofactor map arises by extending a linear map to oriented $(n - 1)$-dimensional facets via its outermorphism and taking `.adjugate()`, staying defined even through a zero-volume collapse as in an [area transport](../examples/mechanics/area_transport/area_transport.ipynb) example ([Extensors and common practice](common_practice.md#surface-normals-under-deformation)).
