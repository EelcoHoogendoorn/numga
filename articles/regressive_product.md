# The regressive product

This document introduces the regressive product, the counterpart of the outer product in Grassmann's exterior algebra. Both products are associative and require no metric. In projective geometry the regressive product is familiar as the join of points into lines and planes.

The same product has a broader role in geometric algebra when elements carry intrinsic or extrinsic orientation. It can express both a geometric construction and a measurement of the result. By associativity the measurement can act on one argument at a time, as it does when a physical field exerts a force.

## The outer and regressive products

Two independent vectors span a plane through the origin, and their outer product represents an oriented area in that plane. In three dimensions a second plane through the origin intersects the first along a line. The regressive product of the two oriented areas gives a vector along that line.

For example, the outer products `x ^ y` and `y ^ z` share the basis direction y. With `x ^ y ^ z` as the unit volume, their regressive product `(x ^ y) & (y ^ z)` gives y with coefficient one.

The calculation uses the basis vectors missing from each factor. An outer product of distinct basis vectors is a basis blade, and its grade counts those vectors. Its right complement is the outer product of the remaining vectors, signed so that the blade wedged with its complement gives the unit volume.

The complement of `x ^ y` is z, and the complement of `y ^ z` is x. Their outer product `z ^ x` is the complement of y, since `y ^ z ^ x` gives the same volume as `x ^ y ^ z`. Undoing the complement therefore recovers y. Reversing the order of the two planes gives the opposite direction.

In any dimension, taking the outer product of the two complements and undoing the complement gives the regressive product. Extending this rule by linearity defines the product on arbitrary sums of blades. In a chain of products the intermediate complement and its inverse cancel, so the regressive product inherits associativity from the outer product.

The outer product adds grades, while the regressive product adds the grades of the complements and counts down from the top. Each plane in the example lacks one basis direction, so the result lies two grades below the top.

If a basis direction is missing from both blades, it occurs twice in the outer product of their complements and the result vanishes. Otherwise undoing the complement retains precisely the directions common to both blades. More generally, the regressive product represents the intersection of two subspaces when together they span the whole space, and vanishes otherwise.

Embedding the planes `x ^ y` and `y ^ z` in four dimensions leaves their intersection along y unchanged. Their regressive product vanishes there, however, because both complements contain the fourth basis direction. Unlike the outer product, the regressive product therefore depends on the ambient dimension even though it requires no metric.

## Complementary grades and the unit volume

Two grades are complementary when they add up to the dimension of the space. The outer product then fills the top grade, where every element is a multiple of the chosen unit volume. The regressive product gives the coefficient of that multiple.

For instance, in three dimensions the coefficient of `x ^ y ^ z` in `(x ^ y) ^ v` is the z component of v. The regressive product `(x ^ y) & v` therefore reads that component directly. Neither the lengths of the basis vectors nor the angles between them enter the calculation.

Each basis blade pairs to one with its right complement and to zero with every other basis blade of that complementary grade. Pairing against all the complements therefore recovers every coefficient of an element. This is why the pairing is nondegenerate even in a space where some basis vectors square to zero.

The fixed unit volume also enters whenever a linear map transforms the underlying space. Doubling the scale along y with the unit volume held fixed doubles both `x ^ y` and `y ^ z`, so their regressive product quadruples while y itself only doubles. For any linear map acting on the basis vectors, keeping that reference volume fixed introduces an extra factor equal to its determinant [[lean](../lean/Orientation.lean)]. A reflection has determinant minus one, which accounts for the sign change in a mirror [[chapter](orientation.md#orientation-across-products)].

## Joins of points and directions

A product that intersects two planes can also join two points. The difference lies in what the vectors represent.

In plane-based projective three-space a vector represents a plane by the four coefficients of its equation, including the constant term. Two independent equations specify the line where the planes meet, so their outer product represents that line.

Three independent equations specify a point. Every linear combination of those equations also vanishes there, so the planes through a point form a three-dimensional space of equations. Their common point has grade three in the four-dimensional algebra.

Two distinct points have a two-dimensional space of equations in common, representing precisely the planes that contain both points. Intersecting the two spaces of equations therefore gives the line joining the points.

Joining two points gives a direction along the line, from the first point to the second. Intersecting two planes gives a sense of rotation around it, from the first plane to the second. These are the intrinsic (−) and extrinsic (+) orientations respectively [[chapter](orientation.md#orientation)].

The prefix `Anti` counts grades down from the top. A point is an antivector, one grade below the top, and the join of two points is an antibivector. Each additional point lowers the grade by one, so four points in projective three-space give a scalar.

```python
edge = a & b                         # [] Antibivector-
winding = a & b & c                  # [] Antitrivector-
volume = a & b & c & d               # [] Scalar-
```

The join of three corners records the winding of the triangle, while four points of unit weight give six times the signed volume of their tetrahedron. Because the product is linear in each argument, scaling any point scales the join by the same factor.

Joining a light source to a point on an object gives a ray. Intersecting the ray with the ground plane gives the shadow of the point [[notebook](../examples/geometry/scenegraph/scenegraph.ipynb)]. A distant source can be modelled by a point of weight zero, representing a direction. The same join `point & direction` then gives a line through the point along that direction.

### A plane evaluated at a point

A plane equation evaluated at points of unit weight gives zero on the plane and opposite signs on its two sides. The choice of positive side gives the plane an extrinsic orientation, while the point carries its weight intrinsically. The plane and point have complementary grades, so their outer product is a multiple of the intrinsic unit volume, the antiscalar. Its coefficient is the value of the equation at the point.

```python
offset = plane & point                    # [] Scalar+
plane ^ point == offset * antiscalar      # [] Antiscalar-
```

Reflecting the plane and point together preserves the value of the equation. The outer product and the intrinsic unit volume transform alike, so their scalar coefficient stays the same. The winding of a triangle [[notebook](../examples/orientation/normals/normals.ipynb)] and a fourth point are both intrinsic, so their signed volume reverses in a mirror.

Because the unit volume is intrinsic, the regressive product of like orientations is intrinsic and that of opposite orientations is extrinsic. At complementary grades these give a handed scalar and an ordinary scalar respectively. Placing the extrinsic factor first keeps the sign convention [[chapter](orientation.md#orientation-across-products)] independent of dimension.

In the Euclidean projective model the ideal plane w supplies the constant term in a plane equation. Its value `w & point` is one at a point of unit weight and zero on a direction. Both w and the unit volume square to zero, yet the pairing works because reading a coefficient of the unit volume requires no inverse.

## Partial pairing and the determinant

When the grades add up to more than the dimension, the regressive product leaves an element of positive grade. Pairing this element with a further argument can complete the measurement. In projective three-space, for example, a line and a point off it determine a plane. Evaluating that plane at a second point gives a scalar.

For a line given by the intersection of two planes u and v, every linear combination of their equations vanishes along the line. The regressive product with a point p off the line selects the combination that also vanishes at p.

```python
axis = u ^ v                             # [] Bivector+
plane = axis & p                         # [] Vector+
plane == (u & p) * v - (v & p) * u       # [] Vector+
plane & p == 0                           # [] Scalar+
```

Each equation is multiplied by the value of the other at p, so the two terms cancel there. The same cancellation follows directly from associativity. The expression `plane & p` equals `axis & (p & p)`, and joining a point to itself gives zero.

At a second point q, the same regrouping relates the value of the plane equation to the pairing of two lines.

```python
plane & q == axis & (p & q)                          # [] Scalar+
plane & q == (u & p) * (v & q) - (v & p) * (u & q)   # [] Scalar+
```

For distinct points p and q the result vanishes precisely when their line meets the axis in projective space. Even for skew lines, where the value is nonzero, the two calculations agree in sign and magnitude.

The expansion gives the two-by-two determinant of the four plane readings. More generally, pairing the outer product of k planes with the join of k points gives the determinant of their pairwise readings. On a simplex this identity lets a pair of gradients select a single edge [[appendix](#edge-measurements)].

## Electrodynamics

The work done on a moving charge can be calculated from the force along its displacement. In spacetime the same calculation pairs the electromagnetic field with a patch swept out by the displacement.

A spacetime model can represent the electromagnetic field [[chapter](representations.md#electric-and-magnetic-fields)] by an extrinsic bivector, an element of grade two. For a stationary wire, a step along the wire sweeps out a patch in the observer's time direction. Pairing a uniform field with one time unit of this patch gives the voltage along the step. An eddy-current brake example [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)] uses this pairing to measure the drive along edges in a conducting disc.

```python
voltage = field & (step & time)                      # [] Scalar+
```

For a stream of charges the patch follows the motion of the stream. Its displacement per unit of laboratory time is the sum of the observer's time direction and the spatial velocity of the charges. Multiplying this sum by the charge density gives the four-current, an intrinsic antivector.

The field pairs with the patch `step & current` to give the work done per unit volume along a spatial step. Pairing the field with the four-current first gives the Lorentz force density, which can then act on any step.

```python
current = density * (time + velocity)                # [] Antivector-
force = -(field & current)                           # [] Vector+
force & step == field & (step & current)             # [] Scalar+
```

The minus sign comes from exchanging the displacement and current in the join. Just as the plane through p reads zero at p, the force density reads zero along the current. In both cases the join of the repeated argument vanishes.

```python
force & current == 0                                 # [] Scalar+
```

For a single stream of nonzero charge density, the contributions from the time direction and the spatial velocity must therefore cancel. The force density paired with the spatial velocity gives the mechanical power per unit volume delivered to the charges.

```python
force & velocity == force & (-time)                         # [] Scalar+
force & velocity == density * (field & (velocity & time))   # [] Scalar+
```

The spatial part of the current drops out of the swept patch because `velocity & velocity` vanishes. Only the electric part of the field acts on the remaining patch. The electrical power supplied to the stream therefore equals the mechanical power delivered to the charges. A magnetic field can deflect the charges without doing work.

## Linear maps and dual pullbacks

Joining a variable displacement with a fixed current defines a linear map from displacements to weighted patches. Naming the space of displacements by its type `Antivector` gives this map as an extensor [[chapter](multiple_lenses.md#1-the-computer-science-lens)].

```python
sweep = Antivector & current                         # [] Antibivector- <- Antivector-
force = sweep.adjugate()(field)                      # [] Vector+
field & sweep(step) == force & step                  # [] Scalar+
```

The adjugate [[chapter](adjugate.md#definition-and-algebraic-properties)] pulls the measurement on patches back to a measurement on displacements. Placing the extrinsic factor first on both sides (`field` and `force` on the left) keeps this defining identity free of dimension-dependent signs for every combination of orientations. The force density is uniquely determined by the relation, since its values on a basis of displacements give all its coefficients.

The same construction with a fixed point takes a measurement on lines back to a plane. For the join `p & q` the fixed point comes first, so the adjugate applied to the axis gives `axis & p` directly.

## Conclusion

The regressive product can express a measurement on a join as a succession of partial measurements. Each intermediate result is itself a geometric element, uniquely determined by the values it gives on the remaining arguments.

A choice of unit volume suffices for this construction in any dimension, even in the absence of a metric. The orientations of the elements determine whether the final scalar stays the same in a mirror or reverses sign. In models built on oriented pairings, the regressive product becomes the primary operation, accounting for nearly half of all uses in an operation count across `numga` examples [[appendix](#appendix-operations-in-numga-examples)].

## Related work

### Projective duality and the join

The join in plane-based projective geometry can be computed in several ways. In the plane-based model, the space of points and the space of plane equations are linked by projective duality, a relation Gunn develops in detail [[reference](#ref-2)]. Concrete join constructions, such as the line through two points and the plane through three, are worked out in the same algebra by Dorst and De Keninck [[reference](#ref-3)].

One familiar way to exchange a blade with its complement in geometric algebra uses the inverse of the unit pseudoscalar. In Euclidean projective geometry this recipe fails because the pseudoscalar squares to zero. The right complement of a basis blade still exists, since it is defined by completing the volume with the outer product. This complement construction sits alongside alternatives such as the shuffle product and Poincaré duality, which Gunn compares directly [[reference](#ref-4)].

### Kinetic energy and power

In projective mechanics the same product gives quantitative measurements. Separating an axis of rotation from a line of momentum allows the two to be paired directly for kinetic energy, as Gunn shows [[reference](#ref-2)]. The same rigid-body calculation extends uniformly across Euclidean, elliptic and hyperbolic geometries in Gunn's Cayley–Klein treatment [[reference](#ref-5)]. The metric enters in relating the motion of the body to its momentum.

At complementary grades, the outer product and the regressive product yield equivalent expressions for kinetic energy and power, as Dorst and De Keninck note while preferring the more familiar outer product [[reference](#ref-9)]. For instance, the rate of rotation and applied torque of a spinning wheel [[notebook](../examples/orientation/spinning_wheel/spinning_wheel.ipynb)] have complementary grades. The coefficient of the unit volume in their outer product gives precisely the power supplied to the wheel.

```python
power = rate & torque                     # [] Scalar+
rate ^ torque == power * antiscalar       # [] Antiscalar-
```

The same power can be calculated one argument at a time. In the wheel model, a push at a point on the rim gives a torque about the hub. The torque is the join of the position relative to the hub and the applied push.

```python
torque = position & push                       # [] Antibivector-
rate & torque == (rate & position) & push      # [] Scalar+
```

At a given rate of rotation, `rate & position` measures the power delivered by any push at that point. A radial push supplies no power because the position and push are parallel, whereas a tangential push can drive the wheel.

The outer product `rate ^ position` vanishes identically because the grades add up to one more than the dimension. The two products give equivalent expressions for power once the torque is known. Only the regressive product can also be grouped with the position first in this calculation.

### Orientation under reflection

A mirror containing a line leaves the order of two points along it unchanged and reverses the sense of a rotation about it. A single reflection rule [[chapter](orientation.md#a-line-in-a-mirror)] applied to the coefficients of both lines must fail one of these tests.

This difference in reflection behaviour originates in projective duality, as Dorst shows [[reference](#ref-1)]. Under the usual reflection on exterior powers, joining two reflected points gives the negative of the reflected join.

One way to account for this sign is to assign the two orientations to separate geometric algebras for a space and its dual, the architecture Dorst develops [[reference](#ref-12)]. The outer product in the space of plane equations meets planes, while the outer product in the space of points joins points. The additional operations for joining extrinsic elements and intersecting intrinsic elements also require inputs of like orientation.

Here each element carries its orientation in the same algebra [[chapter](orientation.md#appendix-representing-orientation)]. The reflection rule [[chapter](orientation.md#an-orientation-aware-reflection)] depends on that orientation, while the classical regressive product acts on the coefficients unchanged. This permits the same product to take inputs of either orientation.

For example, `axis & (p & q)` first joins two intrinsic points into a line. Regrouping as `(axis & p) & q` first contracts an extrinsic line with an intrinsic point to give a plane. The two intermediate constructions are related by associativity alone.

### Contractions in exterior calculus and electrodynamics

Exterior calculus distinguishes the evaluation of a form, its interior contraction with a vector and the exterior product of vectors [[reference](#ref-6)]. A two-form evaluated on a pair of vectors, for instance, gives a scalar. Supplying the first vector alone gives a one-form that can be evaluated on the second. In the oriented algebra these are the two groupings of a single regressive product.

In spacetime algebra the Lorentz force density is commonly expressed through the metric inner product of the electromagnetic field and a vector current [[reference](#ref-10)]. Premetric electrodynamics represents the current by a twisted three-form. Contracting the field with each frame vector and wedging the result with the current gives the components of the force density [[reference](#ref-11)].

With the current represented by an intrinsic antivector, `-(field & current)` gives the entire force density directly. The constitutive law [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)] relating the field to its excitation can then introduce the spacetime metric or the properties of a material independently.

## Companion documents

* [Why orientation](orientation.md): intrinsic and extrinsic orientation under reflections and changes of dimension.
* [Extensors through multiple lenses](multiple_lenses.md): linear and multilinear maps constructed from products.
* [Representations](representations.md): the choice of space, grade and orientation for a physical quantity.
* [Complementarity](complementarity.md): the scope of the pairing between quantities that move with a space and quantities that measure or act on them.
* [The adjugate](adjugate.md): reversal of linear maps across the regressive pairing.
* [Discrete differential geometric algebra](ddga.md): discrete calculus on simplices and operators between fields.
* [Geometry and quantities](thermodynamics.md): the transport of quantities by moving carriers and the forces acting on them.

## Appendix: measurements on a simplex

### Simplex gradients

The regressive product constructs a measurement that selects one corner of a simplex. On a tetrahedron, for example, the plane through the three corners b, c and d reads zero at each of them. Dividing by its value at the remaining corner a makes the plane read one there.

```python
facet = b & c & d                           # [] Antitrivector-
gradient_a = facet / (facet & a)            # [] Vector+
```

The facet and signed volume both have intrinsic orientation, so their quotient is an extrinsic plane. For corners of unit weight, evaluating this simplex gradient [[chapter](ddga.md#the-gradient-of-a-simplex)] on a displacement gives the difference between the readings at its endpoints.

### Edge measurements

The outer product of two corner gradients selects a single edge. On the edge from a to b, the gradient for a reads one at a and zero at b, while the gradient for b gives the opposite readings. The determinant of the four readings [[section](#partial-pairing-and-the-determinant)] is therefore one.

```python
(gradient_a ^ gradient_b) & (a & b) == 1    # [] Scalar+
```

Every other edge omits at least one of the two corners, so one gradient reads zero at both ends and the determinant vanishes. The same construction selects subsimplices of any degree [[chapter](ddga.md#higher-degrees)], as in a Whitney forms example [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)].

Finite element exterior calculus and discrete exterior calculus distinguish the coboundary on a simplicial topology from the metric used to relate complementary degrees [references: [7](#ref-7), [8](#ref-8)]. The edge selection above needs only the corner readings. A metric enters separately in applications such as the pullback of a material [[chapter](ddga.md#the-pullback-of-a-material)].

## Appendix: operations in `numga` examples

A survey of 252 example notebooks [[notebooks](../examples/README.md)] on 12 December 2026 found uses of the regressive product in 224 of them. Across the eight operations surveyed, it accounts for 2,788 of 5,739 occurrences, nearly half. It is the most frequent operation outright in 147 notebooks and ties for first in 12 more. The estimates below count occurrences in code cells and the number of notebooks containing at least one such occurrence, with repeated execution of a line counted once. The estimate for the bare geometric product excludes scalar multiplication, sparse topology operators and rank-one dyads.

| Operation | Uses | Notebooks |
| --- | ---: | ---: |
| Regressive product | 2788 | 224 |
| Versor sandwich | 973 | 178 |
| Bare geometric product | 928 | 144 |
| Outer product | 390 | 115 |
| Commutator and anticommutator | 300 | 101 |
| Inner product | 212 | 77 |
| Scalar product | 116 | 42 |
| Metric dot product | 32 | 15 |

## References

1. <a id="ref-1"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024).
2. <a id="ref-2"></a>[*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; extended preprint of AGACSE 2010).
3. <a id="ref-3"></a>[*A Guided Tour to the Plane-Based Geometric Algebra PGA*](https://bivector.net/PGA4CS.pdf) (Leo Dorst and Steven De Keninck, 2022).
4. <a id="ref-4"></a>[*A Bit Better: Variants of Duality in Geometric Algebras with Degenerate Metrics*](https://arxiv.org/pdf/2206.02459) (Charles Gunn, 2022).
5. <a id="ref-5"></a>[*Geometry, Kinematics, and Rigid Body Mechanics in Cayley–Klein Geometries*](https://depositonce.tu-berlin.de/bitstreams/5a02e6fc-d9c3-4e6f-a5ab-f4a970e81209/download) (Charles Gunn, Doctoral Dissertation, Technische Universität Berlin, 2011; DOI `10.14279/depositonce-3058`).
6. <a id="ref-6"></a>[*Applied Differential Geometry (A compendium)*](https://people.math.ethz.ch/~hiptmair/Courses/CEM/BOS02c.pdf) (Alain Bossavit, 2002).
7. <a id="ref-7"></a>[*Finite element exterior calculus: from Hodge theory to numerical stability*](https://arxiv.org/pdf/0906.4325) (Douglas N. Arnold, Richard S. Falk and Ragnar Winther, *Bulletin of the American Mathematical Society*, 2010).
8. <a id="ref-8"></a>[*Discrete Exterior Calculus*](https://arxiv.org/pdf/math/0508341) (Mathieu Desbrun, Anil N. Hirani, Melvin Leok and Jerrold E. Marsden, 2005).
9. <a id="ref-9"></a>[*May the Forque Be with You: Dynamics in PGA*](https://bivector.net/PGAdyn.pdf) (Leo Dorst and Steven De Keninck, 2022).
10. <a id="ref-10"></a>[*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, 2003).
11. <a id="ref-11"></a>[*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin and Yuri N. Obukhov, 2006).
12. <a id="ref-12"></a>[*Dual Spaces are Real: Orientation Types in Geometric Algebras*](https://staff.fnwi.uva.nl/l.dorst/AGACSE2024/programme/Dorst_duality_new.pdf) (Leo Dorst, AGACSE, 2024).
