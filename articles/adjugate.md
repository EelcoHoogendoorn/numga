# The adjugate

This document describes the adjugate of a linear map in an oriented geometric algebra with extensors [[chapter](multiple_lenses.md)]. The adjugate takes a linear measurement on the output of the map back to an equivalent measurement on its input. The regressive product [[chapter](regressive_product.md)] determines this correspondence without requiring a metric or an inverse of the map.

Several operations used for map reversal can give identical numerical results while acting on different geometric objects. This document compares the adjugate with the matrix transpose, the metric adjoint and the Hermitian dagger.

## Definition and algebraic properties

The adjugate exists even when a linear map loses information. For example, a pinhole camera [[notebook](../examples/geometry/projection/projection.ipynb)] projects every point along a sight ray onto the same pixel. A single image therefore leaves the depth of a scene point undetermined.

A straight line drawn on the sensor still determines a whole plane in the scene. The rays reaching that line sweep out the plane through the line and the pinhole.

In projective geometry the camera is a linear map on weighted points. A plane cutting the sensor along the drawn line gives a linear measurement on image points. Its value `plane & camera(point)` vanishes precisely when the projected point lies on the line. Moving the map `camera` across the regressive pairing gives the equation of the plane through the pinhole.

```python
plane & camera(point) == camera.adjugate()(plane) & point     # [] Scalar+
```

The two sides agree for every weighted point, including those away from the plane. The equality preserves the value of the measurement before division by the image weight to obtain pixel coordinates.

The same identity defines the ***adjugate*** of any linear map between subspaces of an oriented geometric algebra. When `A` maps intrinsic elements of one space to intrinsic elements of another, for instance, `A.adjugate()` maps their extrinsic complements [[chapter](complementarity.md)] in the opposite direction.

Each basis blade pairs to one with its complement and to zero with every other basis blade of complementary grade [[chapter](regressive_product.md#linear-maps-and-dual-pullbacks)]. The values of a linear measurement on a basis of inputs therefore fix the pulled-back measurement uniquely, even when some basis vectors square to zero [[lean](../lean/Adjugate.lean)].

Placing the extrinsic factor first [[chapter](orientation.md#orientation-across-products)] on both sides keeps the signs independent of dimension for every combination of orientations. In the camera example the planes are extrinsic and the points intrinsic.

A measurement on the output of two successive maps pulls back through the last map first, so taking the adjugate reverses the order of composition. For two maps `A` and `B` on points with scalar weights `a` and `b`, the defining pairing gives three basic identities.

```python
A.adjugate().adjugate() == A                                       # [] Antivector- <- Antivector-
(A(B)).adjugate() == B.adjugate()(A.adjugate())                    # [] Vector+ <- Vector+
(a * A + b * B).adjugate() == a * A.adjugate() + b * B.adjugate()  # [] Vector+ <- Vector+
```

Taking the adjugate twice recovers the original map. For the pinhole camera, knowing how every plane measurement pulls back determines the image of every scene point. Recovering the camera map in this way still leaves the depth of a point in a photograph undetermined.

The adjugate of a weighted sum is the same weighted sum of the adjugates. When `A` is invertible, taking the inverse and taking the adjugate commute.

## Pullbacks, symmetry and congruences

The power delivered by a force is a linear measurement of the velocity of its point of application. On a rotating body the map `motion` takes a turning rate to the velocity of a particular point. A force applied at that point determines a torque about the centre of rotation [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)].

```python
motion = point.commutator(Rate)                # [] Antivector- <- Bivector+
torque = motion.adjugate()(force)              # [] Antibivector-
force & motion(rate) == rate & torque          # [] Scalar+
```

The principle of virtual work requires the torque and the force to give the same power for every turning rate. In projective rigid-body mechanics a rate can include translation as well as rotation, and the same calculation then gives a forque combining force and torque.

The Lorentz force density [[chapter](regressive_product.md#electrodynamics)] arises from another such pullback, where joining a displacement to a fixed four-current gives a weighted patch. The adjugate of that map takes the electromagnetic field acting on patches back to a force density acting on displacements.

A duality map `D` [[chapter](complementarity.md)] takes an element to a linear measurement on the same space, so its adjugate shares the same input and output spaces. Pairing a first element's measurement against a second element yields a scalar, and taking the adjugate exchanges their roles.

For example, if `D` maps points to planes, the plane assigned to one point can be evaluated at a second point. The map is symmetric if exchanging the two points always gives the same value.

```python
D(first) & second == D(second) & first         # [] Scalar+
```

Symmetry means `D == D.adjugate()` and antisymmetry means `D == -D.adjugate()`. Any duality map splits into a symmetric and an antisymmetric part by taking half the sum and half the difference with its adjugate.

A quadratic measurement on the output of a map pulls back by applying the map to both arguments. For example, an ellipse on an image sensor [[chapter](complementarity.md#projective-cameras-and-multiview-geometry)] can describe the uncertainty in a measured position. The rays through its boundary form a cone in the scene.

The ellipse has a quadratic equation `conic(image) & image == 0`, where `conic` assigns a plane to each image point. Pulling that plane back through the camera gives the corresponding plane in the scene.

```python
cone = camera.adjugate()(conic(camera))                      # [] Vector+ <- Antivector-
cone(point) & point == conic(camera(point)) & camera(point)  # [] Scalar+
```

Every point on the cone satisfies `cone(point) & point == 0`, whereas the pinhole satisfies a stronger condition. Because the camera maps the pinhole to zero in homogeneous coordinates, `cone(pinhole) & point` vanishes for every point in the scene.

Such a transformation of a duality map is a congruence. Applying the same map to both arguments preserves symmetry because the arguments can still be exchanged. An invertible change of variables also preserves the signature, whereas a projection can introduce a null direction, here the homogeneous point representing the pinhole.

In multiview reconstruction [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)] several cameras contribute quadratic measurements of the same landmark. A change in depth along the sight line of one camera generally moves the image in another. Adding the contributions can therefore determine a position that no single view could resolve.

A covariance acts on measurements, so the same construction transports it forwards. In a Kalman filter [[notebook](../examples/estimation/kalman/kalman.ipynb)], `shift` maps a small change of pose to the displacement of a point. Pulling a position measurement back to the pose allows the pose covariance `sigma` to give its variance.

```python
position_cov = shift(sigma(shift.adjugate()))           # [] Antivector- <- Vector+
```

For field maps [[chapter](fields.md#the-adjugate-across-sites-and-cells)] the pairing is summed over sites, so the adjugate exchanges the site indices and takes the adjugate of each cell.

## Other map reversals

The adjugate and the metric adjoint both move a linear map across a scalar pairing. The choice of pairing determines which geometric objects the resulting map acts on. A matrix transpose exchanges rows and columns, whatever those rows and columns represent.

The table compares four operations used for map reversal. The matrix column gives the notation specific to each operation, using orthonormal coordinates for the Hermitian adjoint.

| Operation | Geometric algebra | Defining property | Matrix notation | Metric required |
| --- | --- | --- | --- | --- |
| Adjugate | `A.adjugate()` | Adjoint across the regressive pairing | None | No |
| Metric adjoint | `A.adjoint()` | Adjoint across `scalar_product` | $\langle A^\dagger w, v \rangle = \langle w, Av \rangle$ | Nondegenerate on input space |
| Hermitian adjoint | `duality.inverse()(duality(A).adjugate())` | Adjoint across a Hermitian pairing | $A^\dagger = \bar{A}^{\mathsf T}$ | Hermitian inner product |
| Matrix transpose | None | Exchanges rows and columns | $(M^{\mathsf T})_{ij} = M_{ji}$ | No |

When a map `A` sends an intrinsic element `x` of `V` to an intrinsic element of `W`, the two reversals return different kinds of object. Its adjugate pulls a complementary measurement `c` on `W` back to a measurement on `V`. Its metric adjoint instead maps an element `b` of `W` back to an element of `V` itself.

```python
A.adjugate()(c) & x == c & A(x)                             # [] Scalar+
A.adjoint()(b).scalar_product(x) == b.scalar_product(A(x))  # [] Scalar+
```

For a subspace with a nondegenerate metric, the adjoint of its inclusion gives the orthogonal projection onto that subspace. In a Kerr black hole calculation [[notebook](../examples/relativity/kerr/kerr.ipynb)], for example, the metric adjoint projects a polarization axis onto a ray's local screen.

For the metric adjoint to be uniquely determined, the scalar product must distinguish every element of the input space. If a nonzero element pairs to zero with the entire space, adding it to a proposed answer leaves every reading unchanged. The regressive pairing still determines the adjugate, as in the degenerate projective algebra of the camera.

In linear algebra the term *transpose* also has a coordinate-free meaning. The dual map $A' : W^* \to V^*$ [[chapter](frameworks.md#matrices-and-linear-algebra)] takes a linear measurement on $W$ and composes it with $A$. The adjugate implements exactly this pullback when complementary multivectors represent the measurements.

Because those pulled-back measurements remain multivectors inside the algebra, they participate directly in further geometric constructions. Two image lines through a pixel, for instance, pull back to two planes through the pinhole, and their outer product gives that pixel's sight line.

### Coordinate matrices

The geometric meaning of a map reversal can be invisible in its coefficients. In the projective camera model, the camera acts on points and its adjugate acts on planes, yet both are represented by four-by-four matrices. The distinction between points and planes holds independently of any basis choice.

The choice of basis does determine how the coefficients of the two maps are related. In three dimensions, for example, `x`, `y` and `z` read the coefficients of `yz`, `zx` and `xy` respectively. For a map `A` on these bivectors, one application of the defining identity gives a single matrix entry.

```python
y & A(yz) == A.adjugate()(y) & yz       # [] Scalar+
```

On the left, `y` reads the coefficient of `zx` in `A(yz)`, the second entry in the first column. On the right, `yz` reads the coefficient of `x` in `A.adjugate()(y)`, the first entry in the second column. The adjugate thus exchanges rows and columns when the complementary blades are ordered and signed to pair to plus one.

The order of the blades matters. With bivectors ordered as `xy`, `xz`, `yz`, the same `x`, `y` and `z` read the last component, the negative of the middle component and the first component. The adjugate itself stays the same, though its coefficient array requires a permutation and sign changes in addition to the transpose. Even a symmetric duality map can have an asymmetric array of coefficients.

The metric adjoint also exchanges rows and columns on orthonormal Euclidean vectors. On spacetime vectors an entry coupling a spatial and a temporal axis changes sign as well, since the two axes have opposite squares.

In matrix notation, if $M$ represents the map, its transpose $M^{\mathsf T}$ represents the adjugate in the paired bases across any signature, including a degenerate one.

### Hermitian daggers and skew-adjoint maps

A model can specify its own inner product by giving a symmetric positive-definite duality map. The distinction matters even in a Euclidean plane. The scalar `1` squares to `+1` and the bivector `xy` squares to `-1`, so the scalar product on their span gives the components opposite signs.

Multiplication by `xy` takes `1` to `xy` and `xy` to `-1`, so this quarter turn is its own adjoint under the scalar product. Reversing one factor before taking the scalar part gives both components positive weight instead. Under that positive pairing, the adjoint of the quarter turn is multiplication by `-xy`.

A weighted energy uses the same positive pairing. In a spin transformations example [[notebook](../examples/surfaces/spin_transformations/spin_transformations.ipynb)], a change of shape is described by an even multivector at each vertex of a triangulated surface. The residual on each face then contributes its squared norm weighted by the face area.

```python
energy = residual.adjugate()(face_areas * residual.dual())          # Odd-[vertices] <- Even+[vertices]
```

To obtain an adjoint acting on the original space, the inverse duality map converts the pulled-back measurement into an element of that space. In a hydrogen molecule calculation [[notebook](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)], the electron's probability pairing determines the adjoint of the lattice derivative `covariant`.

```python
codifferential = electron_metric_inv(electron_metric(covariant).adjugate())  # Even+[cells] <- Even+[cells]
```

Testing symmetry requires only the forward duality map. The operator `A` is self-adjoint when `duality(A)` is symmetric and skew-adjoint when it is antisymmetric. On Euclidean vectors the scalar product already gives a positive pairing, as in the skew-adjoint generator of a Kitaev wire [[notebook](../examples/quantum/kitaev_wire/kitaev_wire.ipynb)].

In complex linear algebra, identifying `1` and `xy` with the real and imaginary units makes reversion complex conjugation. For complex-linear maps in orthonormal bases the Hermitian adjoint is the conjugate transpose $A^\dagger = \bar{A}^{\mathsf T}$. A weighted quadratic energy then has matrix $A^\dagger M A$.

### Naming

The name `adjugate`[^cofactor] distinguishes map reversal across the regressive pairing from the metric adjoint. In metric formulations of geometric algebra the adjoint $\bar{f}$ of a linear map $f$ is defined through the scalar product. In projective geometry a collineation carries points forwards and its adjugate pulls planes back.

## Conclusion

A linear map determines how every linear measurement of its output depends on its input. The regressive pairing [[chapter](regressive_product.md)] represents these measurements by complementary elements of the same oriented geometric algebra. Since this pairing is nondegenerate, the adjugate is unique even when the map discards information.

Pulling a measurement back requires no metric, whereas the metric adjoint uses a metric to convert that measurement back into an element of the space it measures. In suitable bases the same matrix transpose can represent either operation, even though the two maps act on different geometric objects.

Because most pairings in geometry and physics are regressive rather than metric, the adjugate is the primary map reversal in practice. In a usage count across `numga` examples [[appendix](#appendix-usage-in-numga-examples)], it outnumbers the metric adjoint by more than twenty to one.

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

## Appendix: usage in `numga` examples

An operation count on 7 December 2026 covered 252 `numga` notebooks [[notebooks](../examples/README.md)]. Each row gives the number of calls to one map reversal method in code cells and the number of notebooks containing at least one such call.

| Operation | Uses | Examples |
| --- | ---: | ---: |
| Adjugate (`A.adjugate()`) | 659 | 123 |
| Metric adjoint (`A.adjoint()`) | 29 | 18 |

The adjugate occurs about 23 times as often as the metric adjoint. Including the accompanying example modules gives 1,368 calls against 51, a ratio of about 27 to one.

The difference reflects the choice of complementary representations [[chapter](complementarity.md)] that preserve the measurement under reflection and changes of dimension. Once forces and velocities pair directly to give power, for instance, a motion map already determines the pullback of a force. The metric properties of the body enter separately through its inertia.

Of the 18 notebooks using the metric adjoint, two compare it directly with the adjugate, in examples of Fresnel optics [[notebook](../examples/electromagnetism/fresnel/fresnel.ipynb)] and area transport [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)].

Twelve use the metric adjoint for operations such as orthogonal projection or the construction of skew-adjoint generators. The remaining four use it to exchange site indices on scalar or rotor field maps without changing grade.

[^cofactor]: In matrix algebra, "adjugate" also names the classical cofactor transpose, which equals $\det(A) A^{-1}$ for invertible $A$. In geometric algebra the cofactor map [[chapter](common_practice.md#surface-normals-under-deformation)] results from extending a linear map to oriented facets by its outermorphism and taking the adjugate of that extension. This construction still works through a zero-volume collapse, as in an area transport example [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)].
