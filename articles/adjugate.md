# The adjugate

This document examines the adjugate of a linear map in an oriented geometric algebra with extensors [[chapter](multiple_lenses.md)]. Every linear map admits an equally complete dual description that pulls measurements on its output back to equivalent measurements on its input. The regressive product [[chapter](regressive_product.md)] fixes this pullback uniquely without requiring a metric or an inverse.

Moving a linear map across this complementary pairing transports physical and geometric relationships, expresses symmetry and antisymmetry directly, and carries quadratic measurements across maps even when they lose information.

## Definition and algebraic properties

A linear map sends objects forward from its input space to its output space, and it equally determines how linear measurements on its output pull back to its input. That dual description exists even when the forward map loses information. A pinhole camera, for example, projects every point along a sight ray onto one pixel, leaving a scene point's depth undetermined [[notebook](../examples/geometry/projection/projection.ipynb)].

A straight line drawn on the sensor still determines a whole plane in the scene. The rays reaching that line sweep out the plane through the line and the pinhole.

In projective geometry, the camera maps weighted points linearly, and a plane cutting the sensor along that line measures image points. Its reading `plane & camera(point)` vanishes whenever `point` lies in that scene plane, and moving `camera` across the regressive pairing produces the scene plane directly.

```python
plane & camera(point) == camera.adjugate()(plane) & point     # [] Scalar+
```

The two readings agree for every weighted point, including points off the scene plane, so the pullback preserves the measurement before division by the image weight.

The same identity defines the ***adjugate*** of any linear map between subspaces of an oriented geometric algebra. When `A` maps intrinsic elements to intrinsic elements, for instance, `A.adjugate()` maps their extrinsic complements in the opposite direction [[chapter](complementarity.md)]. Placing the extrinsic factor first on both sides keeps the defining identity uniform across dimensions [[appendix](#appendix-factor-order-and-signs)].

Each basis blade pairs to one with its signed right complement and to zero with every other complementary blade [[chapter](regressive_product.md#linear-maps-and-dual-pullbacks)]. Evaluating a pulled-back element on a basis of inputs therefore recovers every one of its coefficients and fixes the pullback uniquely, even when basis vectors square to zero [[lean](../lean/Adjugate.lean)]. When elements combine multiple grades, the scalar part of the regressive product isolates those complementary-grade pairings.

A measurement on two successive maps pulls back through the last map first, reversing composition. For maps `A` and `B` on points with scalars `a` and `b`, the defining pairing gives three identities.

```python
A.adjugate().adjugate() == A                                       # [] Antivector- <- Antivector-
(A(B)).adjugate() == B.adjugate()(A.adjugate())                    # [] Vector+ <- Vector+
(a * A + b * B).adjugate() == a * A.adjugate() + b * B.adjugate()  # [] Vector+ <- Vector+
```

Taking the adjugate twice recovers the original map [[lean](../lean/Adjugate.lean)], so the pullback on planes carries the exact same information as the forward camera map even though one image still leaves a point's depth undetermined. The adjugate is linear, and for an invertible map the adjugate of its inverse equals the inverse of its adjugate.

## Pullbacks, symmetry and congruences

The power delivered by a force measures velocity linearly at its point of application. On a rotating body, `motion` maps a bivector turning rate to that point's velocity, and its adjugate pulls the force back to a torque [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)].

```python
motion = point.commutator(Bivector)            # [] Antivector- <- Bivector+
torque = motion.adjugate()(force)              # [] Antibivector-
force & motion(rate) == rate & torque          # [] Scalar+
```

Virtual work equates the power of the torque and force for every turning rate. In projective rigid-body mechanics a rate can also include translation, so the pulled-back load is a forque combining force and torque. In electrodynamics, the adjugate of the map joining a displacement to a four-current pulls the electromagnetic field back to the Lorentz force density [[chapter](regressive_product.md#linear-maps-and-dual-pullbacks)].

A duality map `D` sends an element to a measurement on the same space, so `D` and `D.adjugate()` map between the same spaces [[chapter](complementarity.md)]. When `D` maps points to planes, for instance, it is symmetric if exchanging two points preserves the scalar reading.

```python
D(first) & second == D(second) & first         # [] Scalar+
```

Because `D(second) & first` equals `D.adjugate()(first) & second`, symmetry means `D == D.adjugate()` and antisymmetry means `D == -D.adjugate()`. Any duality map therefore splits into symmetric and antisymmetric parts via `(D + D.adjugate()) / 2` and `(D - D.adjugate()) / 2`.

A quadratic measurement on a map's output pulls back through both arguments. An ellipse on a camera sensor, for example, has equation `conic(image) & image == 0`, where `conic` assigns a plane to each image point [[chapter](complementarity.md#projective-cameras-and-multiview-geometry)]. Pulling those planes back through `camera` then yields the sight `cone` in the scene.

```python
cone = camera.adjugate()(conic(camera))                      # [] Vector+ <- Antivector-
cone(point) & point == conic(camera(point)) & camera(point)  # [] Scalar+
```

Every point on the sight cone satisfies `cone(point) & point == 0`, whereas the pinhole satisfies a stronger condition because `camera` maps it to zero in homogeneous coordinates. Thus `cone(pinhole) & point` vanishes for every scene point.

This two-sided pullback is a congruence, preserving symmetry for any linear map because the two point arguments remain exchangeable. An invertible map also preserves the quadratic form's signature, whereas a projection can introduce a null direction such as the homogeneous point of the pinhole. Combining sight cones across multiple views removes that null direction and resolves the depth lost in one view [[appendix](#appendix-multiple-camera-views)].

The camera's sight cone is a quadratic measurement on points, so it pulls back from the sensor into the scene. A covariance acts instead on linear measurements and therefore transports forward, placing the map on the outside and its adjugate on the inside. The same congruence pattern then carries a vehicle's pose covariance forward to the position covariance of a point on the vehicle [[appendix](#appendix-covariance-transport)].

For a field map acting across a collection of sites, the regressive pairing sums over sites, so the global adjugate swaps site indices and takes each cell's adjugate [[chapter](fields.md#the-adjugate-across-sites-and-cells)].

The adjugate pulls a measurement back across the regressive pairing without a metric. By contrast, a metric or Hermitian adjoint uses an inner product to return an element of the input space [[appendix](#other-map-reversals)]. Changing that inner product can alter a map's adjoint or turn a self-adjoint operator skew-adjoint while leaving its adjugate unchanged [[appendix](#appendix-hermitian-adjoints-and-chosen-inner-products)]. A matrix transpose instead exchanges rows and columns of a coordinate array, matching the adjugate across any signature whenever complementary bases are paired [[appendix](#coordinate-matrices)].

## Conclusion

A linear map determines how every linear measurement on its output depends on its input. Representing those measurements by complementary elements lets the adjugate extend the metric-free regressive pairing [[chapter](regressive_product.md)] from geometric objects to linear maps. That dual description is fixed uniquely even when the forward map loses information, and taking the adjugate twice recovers the original map.

Because complementary pairings recur throughout geometry and physics [[chapter](complementarity.md)], pulling linear and quadratic measurements back through the adjugate applies broadly across domains without introducing a metric or an inverse.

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

<a id="other-map-reversals"></a>

## Appendix: other map reversals

The adjugate, the metric adjoint, the Hermitian adjoint and the matrix transpose all reverse the direction of a linear map, yet they act on different objects. The adjugate moves a map across the metric-free regressive pairing to pull measurements back. A metric or Hermitian adjoint instead uses an inner product to convert an output element into a measurement, pull that measurement back through the adjugate, and return an element of the input space. A matrix transpose exchanges rows and columns of a coordinate array regardless of what those entries represent.

The table compares four map reversal operations, using orthonormal coordinates for the Hermitian adjoint.

| Operation | Geometric algebra | Defining property | Matrix notation | Metric required |
| --- | --- | --- | --- | --- |
| Adjugate | `A.adjugate()` | Adjoint across the regressive pairing | None | No |
| Metric adjoint | `A.adjoint()` | Adjoint across `scalar_product` | $\langle A^\dagger w, v \rangle = \langle w, Av \rangle$ | Nondegenerate on input space |
| Hermitian adjoint | `duality.inverse()(duality(A).adjugate())` | Adjoint across a Hermitian pairing | $A^\dagger = \bar{A}^{\mathsf T}$ | Hermitian inner product |
| Matrix transpose | None | Exchanges rows and columns | $(M^{\mathsf T})_{ij} = M_{ji}$ | No |

When `A` maps an intrinsic element `x` of `V` to `W`, the adjugate pulls a complementary measurement `c` on `W` back to a measurement on `V`. The metric adjoint instead maps an element `b` of `W` back to `V` across the algebra's metric `scalar_product`.

```python
A.adjugate()(c) & x == c & A(x)                             # [] Scalar+
A.adjoint()(b).scalar_product(x) == b.scalar_product(A(x))  # [] Scalar+
```

On a nondegenerate subspace, the metric adjoint of the inclusion map gives orthogonal projection. In a Kerr black hole calculation, for example, it projects a polarization axis onto a ray's local screen [[notebook](../examples/relativity/kerr/kerr.ipynb)]. For `A.adjoint()` to exist uniquely, the metric on the input space must be nondegenerate, because a degenerate pairing can leave its defining equation with multiple solutions or none. By contrast, the regressive pairing still fixes the adjugate in the camera's degenerate algebra.

In linear algebra, *transpose* also names the coordinate-free dual map $A' : W^* \to V^*$, which composes a measurement on $W$ with $A$ [[chapter](frameworks.md#matrices-and-linear-algebra)]. Representing measurements by complementary multivectors keeps pullbacks inside the algebra for further products. Two image lines through a pixel, for instance, pull back to two planes through the pinhole whose outer product gives the pixel's sight line.

The name `adjugate`[^cofactor] separates map reversal across the regressive pairing from the metric adjoint. In metric geometric algebra, the adjoint $\bar{f}$ of a linear map $f$ is defined through the scalar product. In projective geometry a collineation carries points forward and its adjugate pulls planes back.

In a usage count across `numga` examples built on complementary pairings, the adjugate outnumbers the metric adjoint by more than twenty to one [[appendix](#appendix-usage-in-numga-examples)].

<a id="coordinate-matrices"></a>

## Appendix: coordinate matrices

The geometric meaning of a map reversal can be invisible in coordinates. The pinhole camera acts on points and its adjugate on planes, yet both have four-by-four matrices. That distinction between points and planes holds in every basis.

Basis choice does determine how their coefficient arrays relate. In three dimensions, `x`, `y` and `z` read the coefficients of `yz`, `zx` and `xy`, so for a bivector map `A` the defining identity isolates one entry.

```python
y & A(yz) == A.adjugate()(y) & yz       # [] Scalar+
```

On the left, `y` reads the `zx` component of `A(yz)`, row two of column one. On the right, `yz` reads the `x` component of `A.adjugate()(y)`, row one of column two. Whenever matching complementary basis elements are ordered and signed to pair to plus one, the adjugate transposes the coefficient matrix across any signature, including degenerate ones [[lean](../lean/Cofactor.lean)].

For a map on orthonormal Euclidean vectors, every basis vector squares to plus one, so the metric adjoint also exchanges rows and columns. In that setting, the adjugate and the metric adjoint share the exact same transposed coordinate matrix even though they act on different geometric objects.

When complementary bases differ in blade order or sign, the adjugate's coefficient array also needs a permutation and sign changes [[appendix](#appendix-coefficients-in-unpaired-bases)]. A symmetric duality map `D`, such as an elastic stiffness, can then have an asymmetric coefficient array even though `D == D.adjugate()`.

## Appendix: Hermitian adjoints and chosen inner products

A model can choose a symmetric positive-definite duality map as its inner product, even in a Euclidean plane. On even multivectors in that plane, the algebra's own `scalar_product` is indefinite because `1` squares to `+1` while `xy` squares to `-1`. Multiplication by `xy` acts as a quarter turn, sending `1` to `xy` and `xy` to `-1`. Under `scalar_product`, pairing `xy` against the image of `1` and the image of `xy` against `1` both give `-1`, so this quarter turn is self-adjoint.

Reversing one factor in the product negates `xy`, weighting both `1` and `xy` by `+1` to form a positive-definite inner product. Those same cross-readings then give `+1` and `-1`, so the adjoint flips to multiplication by `-xy` and the quarter turn becomes skew-adjoint.

Pulling back a positive-definite pairing yields a quadratic energy measurement rather than an adjoint returning an element. In a spin transformations example, each vertex carries an even multivector and each face contributes its area-weighted squared residual [[notebook](../examples/surfaces/spin_transformations/spin_transformations.ipynb)]. Here `residual` maps vertex multivectors to faces, `.dual()` supplies the positive-definite face measurement, and `.adjugate()` pulls the area-weighted energy back to the vertices.

```python
energy = residual.adjugate()(face_areas * residual.dual())  # (Odd- <- Even+)[V <- V]
```

Applying the inverse duality map instead converts a pulled-back measurement into an element of the original space. A hydrogen molecule calculation uses this construction to form the adjoint of a lattice derivative [[appendix](#appendix-adjoint-under-a-chosen-inner-product)].

Testing whether an operator `A` is self-adjoint or skew-adjoint needs only the forward duality map, because `A` is self-adjoint when `duality(A)` is symmetric and skew-adjoint when `duality(A)` is antisymmetric. On grade-one Euclidean vectors, `scalar_product` is already positive-definite, so `A.adjoint()` needs no separate duality map, as in a Kitaev wire's skew-adjoint generator [[notebook](../examples/quantum/kitaev_wire/kitaev_wire.ipynb)].

In complex linear algebra, identifying `1` and `xy` with real and imaginary units matches reversion with complex conjugation. For complex-linear maps in orthonormal bases, the Hermitian adjoint is the conjugate transpose $A^\dagger = \bar{A}^{\mathsf T}$ and a weighted energy has matrix $A^\dagger M A$.

## Appendix: factor order and signs

Placing the extrinsic factor first on both sides of the defining pairing keeps the adjugate uniform across dimensions [[chapter](orientation.md#orientation-across-products)]. When a map acts on extrinsic elements, its intrinsic measurement therefore stands second rather than first. Switching between extrinsic-first and measurement-first ordering swaps the two factors, which can introduce signs depending on dimension and grade. In four dimensions, for instance, swapping a vector with its complementary trivector reverses the sign, whereas swapping two complementary bivectors preserves it. On a mixed-grade map, the resulting sign can therefore vary from one component to another [[lean](../lean/Adjugate.lean)].

## Appendix: multiple camera views

A single projective view leaves depth along its sight line undetermined because every point on that line maps to the same image point. Moving a landmark along one camera's sight line shifts its image in another camera at a different vantage point. Carrying the pulled-back quadratic measurements from all views into a shared world frame and summing them removes the null direction and triangulates the landmark.

A multiview reconstruction example carries out this construction in planar projective geometry [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)]. In place of an ellipse on a two-dimensional sensor, each one-dimensional sensor in the plane carries a squared transverse distance measurement from the observed pixel. Pulling that measurement back through `camera.adjugate()` yields a sight cone, and summing those world-frame cones across three cameras triangulates each landmark in closed form. To align a misplaced camera, the example alternates landmark triangulation with Gauss–Newton pose updates from the same cones.

## Appendix: covariance transport

Whereas a quadratic cost acts on elements and pulls back through a map, a covariance acts on linear measurements and therefore transports forward. Given a linear map from input perturbations to output displacements, pulling an output measurement back through the map's adjugate lets the input covariance evaluate its variance directly.

In a Kalman filter example [[notebook](../examples/estimation/kalman/kalman.ipynb)], `shift` maps a small change of pose to the displacement of a point, and `sigma` is the pose covariance acting on pose measurements. Pulling a position measurement back through `shift.adjugate()`, applying `sigma` and pushing the resulting pose change forward through `shift` gives the point's position covariance.

```python
position_cov = shift(sigma(shift.adjugate()))  # [] Antivector- <- Vector+
```

## Appendix: coefficients in unpaired bases

How the coefficient array of a map reversal relates to the matrix transpose depends on the ordering and signs of the chosen bases. In three dimensions, ordering bivectors as `xy`, `xz`, `yz` against vectors `x`, `y`, `z` makes those vectors read the last component, the negative of the middle component and the first component respectively.

The geometric adjugate stays unchanged, yet its coefficient array requires a permutation and sign changes in addition to transposing rows and columns. A symmetric duality map `D` obeying `D == D.adjugate()` can therefore have an asymmetric coefficient array, so symmetrizing that array directly alters the map.

The metric adjoint shows an analogous dependence on basis squares. On orthonormal Euclidean vectors all basis vectors square to plus one, so the metric adjoint exchanges rows and columns. On spacetime vectors, spatial and temporal axes have opposite squares, so every entry coupling space and time flips sign in addition to swapping row and column.

In matrix notation, when $M$ represents a map in bases whose matching complementary blades pair to plus one, $M^{\mathsf T}$ represents the adjugate across any signature, including degenerate ones.

## Appendix: adjoint under a chosen inner product

When a model equips a state space with a positive-definite duality map as its inner product, an operator's adjoint composes the adjugate with that map and its inverse. Applying the forward duality map turns an output state into a measurement, and the adjugate pulls that measurement back to a measurement on the input space. Applying the inverse duality map then converts it back into an input state. When input and output spaces differ, the forward map belongs to the output space and the inverse map belongs to the input space.

In a hydrogen molecule example [[notebook](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)], an electron field assigns an even internal multivector to each cell of a periodic cubical lattice. The electron's positive-definite probability pairing `electron_metric` and its inverse `electron_metric_inv` determine the adjoint `codifferential` of the lattice derivative `covariant` across the lattice cells `C`.

```python
codifferential = electron_metric_inv(electron_metric(covariant).adjugate())  # (Even+ <- Even+)[C <- C]
```

## Appendix: usage in `numga` examples

An operation count on 7 December 2026 covered 252 `numga` notebooks [[notebooks](../examples/README.md)]. Each row gives the number of calls to one map reversal method in code cells and the number of notebooks containing at least one such call.

| Operation | Uses | Notebooks |
| --- | ---: | ---: |
| Adjugate (`A.adjugate()`) | 659 | 123 |
| Metric adjoint (`A.adjoint()`) | 29 | 18 |

The adjugate occurs about 23 times as often as the metric adjoint. Including accompanying example modules gives 1,368 calls against 51, a ratio of about 27 to one.

The difference reflects the choice of complementary representations that preserve measurements under reflection and changes of dimension [[chapter](complementarity.md)]. Once forces and velocities pair directly to give power, for instance, a motion map already determines the pullback of a force. The metric properties of the body enter separately through its inertia.

Of the 18 notebooks using the metric adjoint, two compare it directly with the adjugate, in examples of Fresnel optics [[notebook](../examples/electromagnetism/fresnel/fresnel.ipynb)] and area transport [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)]. Twelve use it for metric operations such as orthogonal projection or building skew-adjoint generators. The remaining four use it to exchange site indices on scalar or rotor field maps without changing grade.

[^cofactor]: In matrix algebra, "adjugate" also names the classical cofactor transpose, which equals $\det(A) A^{-1}$ for invertible $A$. In geometric algebra, extending a linear map to oriented facets by its outermorphism gives the cofactor map [[chapter](common_practice.md#area-elements-and-stress-measures)], and taking the adjugate of that extension gives the classical adjugate [[lean](../lean/Cofactor.lean)]. This construction still works through a zero-volume collapse, as in an area transport example [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)].
