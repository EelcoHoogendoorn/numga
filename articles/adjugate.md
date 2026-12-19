# The adjugate

This document describes the adjugate of a linear map in an oriented geometric algebra with extensors [[chapter](multiple_lenses.md)]. The adjugate pulls a linear measurement on the map's output back to an equivalent measurement on its input through the regressive product [[chapter](regressive_product.md)], without requiring a metric or an inverse.

Several map reversal operations can give identical numerical results while acting on different geometric objects. This document compares the adjugate with the matrix transpose, the metric adjoint and the Hermitian dagger.

## Definition and algebraic properties

The adjugate exists even when a linear map loses information. A pinhole camera [[notebook](../examples/geometry/projection/projection.ipynb)], for example, projects every point along a sight ray onto one pixel, leaving depth undetermined. A line on the sensor still determines the scene plane swept out through the pinhole.

In projective geometry the camera maps weighted points linearly, and a plane cutting the sensor along that line measures image points. Its reading `plane & camera(point)` vanishes on the line, so moving `camera` across the regressive pairing yields that scene plane.

```python
plane & camera(point) == camera.adjugate()(plane) & point     # [] Scalar+
```

The two readings agree for every weighted point, including points off the plane, preserving the measurement before division by the image weight.

The same identity defines the ***adjugate*** of any linear map between subspaces of an oriented geometric algebra. When `A` maps intrinsic elements to intrinsic elements, for instance, `A.adjugate()` maps their extrinsic complements [[chapter](complementarity.md)] in the opposite direction. For mixed grades, the scalar part of the regressive product defines the pairing. Each basis blade pairs to one with its signed right complement and to zero with every other complementary blade [[chapter](regressive_product.md#linear-maps-and-dual-pullbacks)]. Basis readings therefore fix the pullback uniquely, even when basis vectors square to zero [[lean](../lean/Adjugate.lean)].

Placing the extrinsic factor first [[chapter](orientation.md#orientation-across-products)] on both sides gives a uniform defining identity across dimensions. Relative to measurement-first ordering, signs can vary by dimension, grade and entry. In four dimensions, for instance, a vector and its complementary trivector anticommute while complementary bivectors commute [[lean](../lean/Adjugate.lean)].

A measurement on two successive maps pulls back through the last map first, reversing composition. For maps `A` and `B` on points with scalars `a` and `b`, the defining pairing gives three identities.

```python
A.adjugate().adjugate() == A                                       # [] Antivector- <- Antivector-
(A(B)).adjugate() == B.adjugate()(A.adjugate())                    # [] Vector+ <- Vector+
(a * A + b * B).adjugate() == a * A.adjugate() + b * B.adjugate()  # [] Vector+ <- Vector+
```

Taking the adjugate twice recovers the original map [[lean](../lean/Adjugate.lean)], so knowing every plane's pullback determines the camera map while leaving depth in one image undetermined. The adjugate is linear and commutes with the inverse when `A` is invertible.

## Pullbacks, symmetry and congruences

The power of a force measures velocity linearly at its point of application. On a rotating body, `motion` maps a bivector turning rate to that point's velocity, and its adjugate pulls the force back to a torque [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)].

```python
motion = point.commutator(Bivector)            # [] Antivector- <- Bivector+
torque = motion.adjugate()(force)              # [] Antibivector-
force & motion(rate) == rate & torque          # [] Scalar+
```

Virtual work equates the power of the torque and force for every turning rate. In projective rigid-body mechanics a rate can also include translation, yielding a forque combining force and torque. In electrodynamics, the adjugate of joining a displacement to a four-current pulls the electromagnetic field back to the Lorentz force density [[chapter](regressive_product.md#linear-maps-and-dual-pullbacks)].

A duality map `D` [[chapter](complementarity.md)] sends an element to a measurement on the same space, so `D.adjugate()` shares both spaces. When `D` maps points to planes, for instance, it is symmetric if exchanging two points preserves the scalar reading.

```python
D(first) & second == D(second) & first         # [] Scalar+
```

Symmetry means `D == D.adjugate()` and antisymmetry means `D == -D.adjugate()`. Any duality map splits into symmetric and antisymmetric parts via `(D + D.adjugate()) / 2` and `(D - D.adjugate()) / 2`.

A quadratic measurement on a map's output pulls back through both arguments. An ellipse on a camera sensor [[chapter](complementarity.md#projective-cameras-and-multiview-geometry)], for example, has equation `conic(image) & image == 0`, where `conic` assigns a plane to each image point, and pulling its planes back through `camera` yields the sight cone `cone`.

```python
cone = camera.adjugate()(conic(camera))                      # [] Vector+ <- Antivector-
cone(point) & point == conic(camera(point)) & camera(point)  # [] Scalar+
```

Every point on the sight cone satisfies `cone(point) & point == 0`, whereas the pinhole satisfies a stronger condition because `camera` maps it to zero in homogeneous coordinates. Thus `cone(pinhole) & point` vanishes for every scene point.

This two-sided transformation is a congruence, preserving symmetry for any map because the arguments remain exchangeable. An invertible map also preserves signature, whereas a projection can introduce a null direction, here the pinhole's homogeneous point.

Combining sight cones across views resolves the depth lost in one view [[appendix](#appendix-multiple-camera-views)]. Because a covariance acts on measurements, the same construction transports pose covariance forward to position covariance [[appendix](#appendix-covariance-transport)]. For field maps [[chapter](fields.md#the-adjugate-across-sites-and-cells)], the pairing sums over sites, so the adjugate swaps site indices and takes each cell's adjugate.

## Other map reversals

The adjugate pulls a complementary measurement back without a metric, whereas a metric adjoint uses a metric to convert that measurement into an element of the input space. On one space with inner product `duality`, that conversion gives `duality.inverse()(duality(A).adjugate())`. A matrix transpose instead exchanges rows and columns regardless of what they represent.

The table compares four map reversal operations, using orthonormal coordinates for the Hermitian adjoint.

| Operation | Geometric algebra | Defining property | Matrix notation | Metric required |
| --- | --- | --- | --- | --- |
| Adjugate | `A.adjugate()` | Adjoint across the regressive pairing | None | No |
| Metric adjoint | `A.adjoint()` | Adjoint across `scalar_product` | $\langle A^\dagger w, v \rangle = \langle w, Av \rangle$ | Nondegenerate on input space |
| Hermitian adjoint | `duality.inverse()(duality(A).adjugate())` | Adjoint across a Hermitian pairing | $A^\dagger = \bar{A}^{\mathsf T}$ | Hermitian inner product |
| Matrix transpose | None | Exchanges rows and columns | $(M^{\mathsf T})_{ij} = M_{ji}$ | No |

When `A` maps an intrinsic element `x` of `V` to `W`, the adjugate pulls a complementary measurement `c` on `W` back to `V`. The metric adjoint instead maps an element `b` of `W` back to `V`.

```python
A.adjugate()(c) & x == c & A(x)                             # [] Scalar+
A.adjoint()(b).scalar_product(x) == b.scalar_product(A(x))  # [] Scalar+
```

On a nondegenerate subspace, the metric adjoint of inclusion gives orthogonal projection. In a Kerr black hole calculation [[notebook](../examples/relativity/kerr/kerr.ipynb)], for example, it projects a polarization axis onto a ray's local screen. Uniqueness requires a nondegenerate input pairing, because a degenerate one can admit multiple solutions or none. The regressive pairing still fixes the adjugate in the camera's degenerate algebra.

In linear algebra, *transpose* also names the coordinate-free dual map $A' : W^* \to V^*$ [[chapter](frameworks.md#matrices-and-linear-algebra)], composing a measurement on $W$ with $A$. Representing measurements by complementary multivectors keeps pullbacks inside the algebra for further products. Two image lines through a pixel, for instance, pull back to two pinhole planes whose outer product gives its sight line.

### Coordinate matrices

The geometric meaning of a map reversal can be invisible in coordinates. The pinhole camera acts on points and its adjugate on planes, yet both have four-by-four matrices. That geometric distinction holds in every basis.

Basis choice does determine how their coefficient arrays relate. In three dimensions, `x`, `y` and `z` read the coefficients of `yz`, `zx` and `xy`, so for a bivector map `A` the defining identity isolates one entry.

```python
y & A(yz) == A.adjugate()(y) & yz       # [] Scalar+
```

On the left, `y` reads the `zx` component of `A(yz)`, row two of column one. On the right, `yz` reads the `x` component of `A.adjugate()(y)`, row one of column two. In bases ordered and signed to pair to plus one, the adjugate therefore transposes the matrix across any signature, including degenerate ones.

When complementary bases differ in blade order or sign, the array also needs a permutation and sign changes [[appendix](#appendix-coefficients-in-unpaired-bases)]. A symmetric duality map such as an elastic stiffness can then have an asymmetric array, even though `D == D.adjugate()`.

### Hermitian daggers and skew-adjoint maps

A model can choose a symmetric positive-definite duality map as its inner product, even in a Euclidean plane. Because `1` squares to `+1` and `xy` squares to `-1`, `scalar_product` weights their span by `+1` and `-1`. Multiplication by `xy` sends `1` to `xy` and `xy` to `-1`. Under `scalar_product`, pairing `xy` with the image of `1` and the image of `xy` with `1` both give `-1`, making this quarter turn self-adjoint.

Reversing one factor weights both components by `+1` instead. Those cross-readings then give `+1` and `-1`, so the adjoint flips to multiplication by `-xy` and the quarter turn becomes skew-adjoint.

Pulling back a positive pairing yields a quadratic energy measurement rather than an adjoint returning an element. In a spin transformations example [[notebook](../examples/surfaces/spin_transformations/spin_transformations.ipynb)], each vertex carries an even multivector and each face contributes its area-weighted squared residual.

```python
energy = residual.adjugate()(face_areas * residual.dual())  # (Odd- <- Even+)[V <- V]
```

Applying the inverse duality map instead converts a pulled-back measurement into an element of the original space. A hydrogen molecule calculation uses this construction for the adjoint of a lattice derivative [[appendix](#appendix-adjoint-under-a-chosen-inner-product)]. Testing symmetry needs only the forward duality map, because `A` is self-adjoint when `duality(A)` is symmetric and skew-adjoint when antisymmetric. On Euclidean vectors, `scalar_product` is already positive, as in a Kitaev wire's skew-adjoint generator [[notebook](../examples/quantum/kitaev_wire/kitaev_wire.ipynb)].

In complex linear algebra, identifying `1` and `xy` with real and imaginary units makes reversion complex conjugation. For complex-linear maps in orthonormal bases, the Hermitian adjoint is the conjugate transpose $A^\dagger = \bar{A}^{\mathsf T}$ and a weighted energy has matrix $A^\dagger M A$.

### Naming

The name `adjugate`[^cofactor] separates map reversal across the regressive pairing from the metric adjoint. In metric geometric algebra, the adjoint $\bar{f}$ of a linear map $f$ is defined through the scalar product. In projective geometry a collineation carries points forward and its adjugate pulls planes back.

## Conclusion

A linear map determines how every linear measurement of its output depends on its input. The regressive pairing [[chapter](regressive_product.md)] represents those measurements by complementary elements, fixing the adjugate uniquely even when the map loses information.

Pulling a measurement back requires no metric, whereas a metric adjoint uses a metric to return an element of the measured space. In paired complementary bases the matrix transpose represents the adjugate across any signature, just as it represents the metric adjoint in an orthonormal Euclidean basis, even though the two maps act on different geometric objects.

In models built on complementary regressive pairings, the adjugate is the primary map reversal, outnumbering the metric adjoint by more than twenty to one in a usage count across `numga` examples [[appendix](#appendix-usage-in-numga-examples)].

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): linear and multilinear maps built from geometric-algebra products.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation across reflections and dimensions.
- [The regressive product](regressive_product.md): the metric-free volume pairing, joins, contractions and dual pullbacks.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from irreversible loss.
- [Complementarity](complementarity.md): complementary pairings and duality maps across geometry, mechanics, estimation and physics.
- [Fields and field maps](fields.md): coupled arrays of extensors where the global adjugate swaps site indices and takes each cell's adjugate.
- [Geometric linear algebra](geometric_linear_algebra.md): geometric interpretations of linear solving, spectral decompositions, explicit metrics, traces, map equations and coupled block elimination.
- [Algebraic unification](frameworks.md): how matrices, tensors, exterior forms and specialized algebras sit inside geometric algebra and extensors.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
- [Extensors and common practice](common_practice.md): applied comparisons including surface normals, singular area transport and vibration modes.

## Appendix: multiple camera views

A single projective view leaves depth along its sight line undetermined because every point on that line maps to the same image point. Moving a landmark along one camera's sight line shifts its image in another camera at a different vantage point. Carrying each view's pulled-back quadratic measurement into a shared world frame and summing them removes the null direction and triangulates the landmark.

A multiview reconstruction example [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)] carries out this construction in planar projective geometry. In place of an ellipse on a two-dimensional sensor, each one-dimensional sensor in the plane carries a squared transverse distance measurement from the observed pixel. Pulling that measurement back through `camera.adjugate()` yields a sight cone, and summing the carried cones across three cameras triangulates each landmark in closed form. To align a misplaced camera, the example alternates landmark triangulation with Gauss-Newton pose updates from the same cones.

## Appendix: covariance transport

Whereas a quadratic cost acts on elements and pulls back through a map, a covariance acts on linear measurements and therefore transports forward. Given a linear map from input perturbations to output displacements, pulling an output measurement back through the map's adjugate evaluates its variance under the input covariance.

In a Kalman filter example [[notebook](../examples/estimation/kalman/kalman.ipynb)], `shift` maps a small change of pose to the displacement of a point, and `sigma` is the pose covariance acting on pose measurements. Pulling a position measurement back through `shift.adjugate()`, applying `sigma` and pushing the resulting pose change forward through `shift` gives the point's position covariance.

```python
position_cov = shift(sigma(shift.adjugate()))  # [] Antivector- <- Vector+
```

## Appendix: coefficients in unpaired bases

How the coefficient array of a map reversal relates to the matrix transpose depends on the ordering and signs of the chosen bases. In three dimensions, ordering bivectors as `xy`, `xz`, `yz` against vectors `x`, `y`, `z` makes those vectors read the last component, the negative of the middle component and the first component respectively. The geometric adjugate stays unchanged, yet its coefficient array requires a permutation and sign changes in addition to transposing rows and columns. A symmetric duality map obeying `D == D.adjugate()` can therefore have an asymmetric coefficient array, so symmetrizing that array directly alters the map.

The metric adjoint shows an analogous dependence on basis squares. On orthonormal Euclidean vectors all basis vectors square to plus one, so the metric adjoint exchanges rows and columns. On spacetime vectors, a spatial axis and a temporal axis have opposite squares, so every entry coupling a spatial and a temporal direction flips sign in addition to swapping row and column.

In matrix notation, if $M$ represents a map in paired bases whose complementary blades pair to plus one, its transpose $M^{\mathsf T}$ represents the adjugate across any signature, including a degenerate one.

## Appendix: adjoint under a chosen inner product

Whenever a model equips a state space with its own positive-definite inner product, the adjoint of an operator on that space composes the adjugate with the duality map and its inverse. Applying the forward duality map turns the output into a measurement, taking the adjugate pulls that measurement back to the input space, and applying the inverse duality map converts it back into a state. When input and output spaces differ, the forward map belongs to the output space and the inverse map belongs to the input space.

In a hydrogen molecule example [[notebook](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)], an electron field assigns an even internal multivector to each cell of a periodic cubical lattice. The electron's positive-definite probability pairing `electron_metric` and its inverse `electron_metric_inv` determine the adjoint `codifferential` of the lattice derivative `covariant` on those cells `C`.

```python
codifferential = electron_metric_inv(electron_metric(covariant).adjugate())  # (Even+ <- Even+)[C <- C]
```

## Appendix: usage in `numga` examples

An operation count on 7 December 2026 covered 252 `numga` notebooks [[notebooks](../examples/README.md)]. Each row gives the number of calls to one map reversal method in code cells and the number of notebooks containing at least one such call.

| Operation | Uses | Examples |
| --- | ---: | ---: |
| Adjugate (`A.adjugate()`) | 659 | 123 |
| Metric adjoint (`A.adjoint()`) | 29 | 18 |

The adjugate occurs about 23 times as often as the metric adjoint. Including accompanying example modules gives 1,368 calls against 51, a ratio of about 27 to one.

The difference reflects the choice of complementary representations [[chapter](complementarity.md)] that preserve the measurement under reflection and changes of dimension. Once forces and velocities pair directly to give power, for instance, a motion map already determines the pullback of a force. The metric properties of the body enter separately through its inertia.

Of the 18 notebooks using the metric adjoint, two compare it directly with the adjugate, in examples of Fresnel optics [[notebook](../examples/electromagnetism/fresnel/fresnel.ipynb)] and area transport [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)]. Twelve use the metric adjoint for operations such as orthogonal projection or the construction of skew-adjoint generators, and the remaining four use it to exchange site indices on scalar or rotor field maps without changing grade.

[^cofactor]: In matrix algebra, "adjugate" also names the classical cofactor transpose, which equals $\det(A) A^{-1}$ for invertible $A$. In geometric algebra, extending a linear map to oriented facets by its outermorphism gives the cofactor map [[chapter](common_practice.md#surface-normals-under-deformation)], and taking the adjugate of that extension gives the classical adjugate. This construction still works through a zero-volume collapse, as in an area transport example [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)].
