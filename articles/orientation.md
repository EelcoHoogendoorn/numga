# Why orientation

A geometric object can carry an orientation within itself or in the surrounding space. This document examines why that distinction matters in geometry and physics, and how to represent both kinds in geometric algebra.

Reflecting the ingredients of a geometric construction before carrying it out should agree with reflecting the completed construction. Reflecting an experiment together with its measuring apparatus should also preserve ordinary scalar readings such as kinetic energy and power.

<a id="what-a-physical-mirror-does"></a>

## A line in a mirror

Two points taken in order specify a direction along a line, whereas no arrangement of points on that line can specify a sense of rotation around it. A plane mirror containing the line fixes every point along it while reversing that rotation.

<p align="center"><a href="../examples/orientation/normals/normals.ipynb"><img src="../plots/pairs_in_mirror.png" alt="Two points on a line lying in a mirror, and two planes crossing in that line, before and after the mirror" width="353" /></a></p>

*The pale sheet is a mirror containing the black line. Each row shows one construction of the line on the left and its reflection on the right [[notebook](../examples/orientation/normals/normals.ipynb)].*

In the top row, the line joins two points lying in the mirror. Because reflection fixes both points, the direction from red to blue stays the same.

In the bottom row, two planes with chosen positive sides intersect along the same line at 45 degrees to the mirror. Their order defines a quarter turn from the positive side of the red plane to the positive side of the blue plane. Reflection exchanges the two planes and reverses that turn.

A mirror perpendicular to the line reverses the direction along it while preserving the order of the two planes and the sense of rotation.

A right-hand rule pairs a direction along the line with a turn around it, supplying the choice of hand that points on the line leave open.

## Orientation

The terms ***intrinsic orientation*** and ***extrinsic orientation*** distinguish an orientation within an element from one in the space around it. Along a line, an intrinsic orientation runs between points on the line itself, whereas an extrinsic orientation is a turn around the line in the surrounding space.

The same distinction applies to a plane. A triangle, for instance, orients its plane intrinsically by the order of its corners, whereas choosing a positive side orients the plane extrinsically.

<p align="center"><a href="../examples/orientation/normals/normals.ipynb"><img src="../plots/normal_orientation.png" alt="A triangle's positive side, and the order of its corners, before and after a vertical mirror" width="603" /></a></p>

*A vertical mirror reflects a horizontal triangle. Teal arrows mark the upper side of the plane, while orange arrows show the corner order and the normal obtained from it by a right-hand rule [[notebook](../examples/orientation/normals/normals.ipynb)].*

In the mirror, the upper side stays uppermost while the order of the corners reverses when viewed from above. Because a surface normal can stand for either orientation, a side normal and a winding normal that agree before reflection point in opposite directions afterwards.

## Observables

A mirror can reverse a motion while preserving its energy. When a wheel turns beside a mirror perpendicular to its plane, for instance, its reflection turns the opposite way while every rim particle keeps its mass and speed. Each particle therefore contributes the same kinetic energy to the total on both sides of the mirror.

<p align="center"><a href="../examples/orientation/mirror_energy/mirror_energy.ipynb"><img src="../plots/mirror_energy.gif" alt="A body of three masses turning, and its mirror image turning the other way with the same kinetic energy" width="600" /></a></p>

*Three masses turn together on a sphere beside their mirror image. Colours identify corresponding masses, marker areas show mass and arrows show velocity [[notebook](../examples/orientation/mirror_energy/mirror_energy.ipynb)].*

For a rotating body, kinetic energy can also be computed from its rate of rotation and momentum. That value must match the sum of particle energies on both sides of the mirror, which tests how those two quantities transform.

Some scalar quantities do reverse in a mirror, such as the signed volume of a tetrahedron formed by four ordered points. Giving kinetic energy the same sign behaviour would assign negative energy to the reflected body.

## From the plane to space

Intrinsic and extrinsic orientation also differ when space gains a dimension. On a spinning wheel modelled on a flat sheet, for example, a point mass at the hub coincides with the centre of rotation [[notebook](../examples/orientation/spinning_wheel/spinning_wheel.ipynb)]. When the sheet is placed in three-dimensional space, the mass stays a single point, whereas extending the same rotation to every parallel sheet turns the centre of rotation into an axis line.

Adding a dimension therefore keeps an intrinsic object's geometric dimension fixed while keeping an extrinsic construction's codimension fixed, meaning the number of independent directions transverse to it [[appendix](#appendix-grade-and-dimension)]. A point in a plane and a line in space both have codimension two.

By the same pattern, a mirror line on the sheet extends to a mirror plane in space, whereas a line drawn between two marks on the sheet remains a line.

## Reflections in geometric algebra

In plane-based projective geometric algebra, vectors represent planes and antivectors represent weighted points. Two planes intersect along their outer product, or meet, while two points determine a line by their regressive product, or join [[chapter](regressive_product.md#joins-of-points-and-directions)]. In projective three-space, joining three ordered points gives a grade-one plane carrying their triangle's winding.

Equivariance requires that reflecting a completed construction agree with rebuilding it from reflected ingredients [[chapter](multiple_lenses.md#2-the-geometric-lens)]. In projective three-space, the point join and plane meet both have grade two and can be scaled to identical coefficients for the same line. Yet in a mirror containing that line [[section](#a-line-in-a-mirror)], fixed endpoints leave the join unchanged while exchanged planes reverse the meet. Grade and coefficients alone therefore cannot determine how an element reflects.

A plane with a positive side and a triangle's winding already require opposite reflection signs at grade one. A mirror lying in the triangle's plane exchanges its sides while fixing every corner and preserving its winding. For a unit mirror `m` with `m * m == 1`, the sandwich `m * a * m` leaves a coincident plane `a` unchanged and therefore reflects the winding [[tutorial](../tutorial/geometric-algebra/16-reflections-and-rotations.md#reflection-in-a-plane)]. Exchanging the two sides requires the opposite sign, `-m * a * m`.

When the mirror stands perpendicular to the horizontal triangle [[section](#orientation)], `m` and `a` anticommute [[tutorial](../tutorial/geometric-algebra/02-the-geometric-product.md)], so `m * a * m` gives `-a` and `-m * a * m` gives `a`. The winding reverses while the upper side stays uppermost.

### The unoriented sandwich

Multiplying two reflected planes `p` and `q` gives `(-m * p * m) * (-m * q * m) == m * p * q * m`, because the signs cancel and `m * m == 1`. The bivector part of that product is the reflected meet `m * (p ^ q) * m`. Each further plane in an outer product contributes another minus sign, so reflecting an extrinsic element `x` negates only its odd grades, using the grade involution `x.involute()` [[lean](../lean/Sandwich.lean)].

Here `reflect` applies this grade-based sandwich to the two lines from the opening picture.

```python
mirror = mv.x                                          # [] Vector+
red, blue = mv.x + mv.y, mv.y - mv.x                   # [] Vector+, [] Vector+
start, finish = mv.point([[0, 0, -0.5], [0, 0, 0.5]])  # [] Antivector-, [] Antivector-

def reflect(x):
    return mirror * x.involute() * mirror.inverse()
```

<p align="center"><a href="../examples/orientation/normals/normals.ipynb"><img src="../plots/line_in_mirror.png" alt="Two points in a mirror and the line through them: the line, its mirror image, and the sandwich product's result" width="603" /></a></p>

*The panels show the directed line in the mirror, its reflection from fixed endpoints, and the reversed arrow produced by `reflect` [[notebook](../examples/orientation/normals/normals.ipynb)].*

The mirror exchanges the red and blue planes, so `reflect` maps their meet `red ^ blue` to `blue ^ red` and reverses the turn. Applied to the point join `start & finish`, the same sandwich reverses the direction along the line even though both endpoints stay fixed. An overall minus sign would correct the join only by undoing the reversal of the meet.

The same ambiguity affects every nonzero multivector in the algebra. The outer product `I` of the ordered extrinsic basis vectors agrees with the intrinsic regressive unit in coefficients only [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)]. For any nonzero element `a`, the product `I & a` therefore has the same coefficients as `a`.

Under reflection, the intrinsic regressive unit stays unchanged while reflecting the basis reverses `I`. If `a` reflects to `b`, reflecting the ingredients of `I & a` therefore gives `-b`. No function of coefficients alone, linear or nonlinear, can return both `b` and `-b` for the same input [[lean](../lean/Orientation.lean)].

### An orientation-aware reflection

A single orientation bit distinguishes a direction along a line from a turn around it [[appendix](#appendix-representing-orientation)]. One bit per value suffices to track reflection through outer products, regressive products and sums [[lean](../lean/Equivariance.lean)].

Each element's type stores that bit alongside its grade, marked `+` for extrinsic and `-` for intrinsic in the code comments. Exchanging two points negates their join's coefficients, yet either order still specifies a direction along the line and keeps its intrinsic type.

Under reflection, `mirror >> x` evaluates to `reflect(x)` for an extrinsic element and `-reflect(x)` for an intrinsic one.

```python
# The direction from the first point to the second stays the same.
mirror >> (start & finish)                             # [] Antibivector-
# Exchanging the planes reverses their meet.
mirror >> (red ^ blue)                                 # [] Bivector+
```

For a grade-one plane carrying a winding, the intrinsic minus sign cancels the grade-one sign to recover `m * a * m`. Applying a second reflection cancels each sign in pairs, so rotations treat both orientations alike and hide the distinction [[tutorial](../tutorial/geometric-algebra/16-reflections-and-rotations.md#rotation-about-a-line)].

### Kinetic energy in a mirror

Three masses turn together about the line where the red and blue planes meet [[section](#a-line-in-a-mirror)]. Normalizing `red ^ blue` sets the angular speed to one radian per unit time, so each particle's speed equals its distance from the axis. Masses of 2, 3 and 4 at distances of 1, 2 and 3 have kinetic energies summing to 1 + 6 + 18 = 25. Reflection exchanges the planes and reverses the turn while every particle keeps its speed and energy.

```python
rate = (red ^ blue).normalized()                           # [] Bivector+
points = mv.point([[1, 0, 0], [0, 2, 0.5], [-3, 0, 1]])    # [3] Antivector-
masses = np.array([2, 3, 4])                               # [3] Scalar+
velocities = points.commutator(rate)                       # [3] Antivector-
momentum = (points & (velocities * masses)).sum()          # [] Antibivector-
```

Like the two lines in the opening picture, the turning rate and momentum both have grade two in projective three-space, with opposite orientations. The turning rate inherits the extrinsic orientation of the meet `red ^ blue`. Each particle's contribution to the momentum joins its intrinsic position with its linear momentum, so the total momentum is intrinsic.

Half the regressive product of the turning rate and momentum gives the kinetic energy [[reference](#ref-7)]. Reflecting each factor according to its orientation keeps the energy at 25 across the mirror, whereas applying `reflect` to both gives −25.

```python
# Original body, 25
(rate & momentum) / 2                                      # [] Scalar+
# Reflected body, 25
((mirror >> rate) & (mirror >> momentum)) / 2              # [] Scalar+
# Uniform sandwich on both factors, -25
(reflect(rate) & reflect(momentum)) / 2                    # [] Scalar+
```

The kinetic energy of the turning masses on the sphere stays the same across the mirror whether their inertia is reflected directly or rebuilt from the reflected positions [[notebook](../examples/orientation/mirror_energy/mirror_energy.ipynb)].

## Orientation across products

The sign of the kinetic energy follows from how `reflect` acts on volume. At complementary grades, `a ^ b` has coefficient `a & b` along the ordered basis unit volume `I` [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)]. Because `reflect` preserves outer products while reversing that volume (`reflect(I) == -I`), applying it to both factors gives `reflect(a) & reflect(b) == -(a & b)`.

The turning rate is extrinsic and the momentum is intrinsic, so reflecting the momentum supplies one extra minus sign that cancels the volume reversal and keeps the energy at 25. Adding a minus sign to both factors instead would cancel the two extra signs and leave −25.

At other grades, the regressive product takes the outer product of both complements and undoes the complement on the result [[chapter](regressive_product.md#the-outer-and-regressive-products)]. Reversing the unit volume negates both complements and the inverse complement, so three sign flips again leave one overall minus sign.

Requiring reflection to commute with products and sums fixes how orientation propagates [[appendix](#appendix-the-rules)] [[lean](../lean/Propagation.lean)]. For two factors of like orientation, the geometric product, outer product and commutator are extrinsic, whereas the regressive product is intrinsic. When the two factors carry opposite orientations, both rules reverse.

Joining two intrinsic points therefore produces an intrinsic line, and joining four ordered points in three-space gives an intrinsic scalar representing signed volume up to scale. Pairing an extrinsic plane with an intrinsic point instead gives an ordinary scalar, unchanged in a mirror.

The other operations follow the same equivariance requirement. Addition combines elements of matching orientation, a versor built from reflections preserves the orientation of the element it moves, and taking the dual exchanges orientations.

Factor order also matters across dimensions, because swapping a hyperplane and a point preserves the sign in the projective plane and reverses it in projective three-space. Placing the extrinsic factor first keeps such pairings consistent across dimensions [[chapter](complementarity.md)].

## Generators and carried objects

Orientation also governs which products close within a class of elements. Extrinsic bivectors close under the commutator, forming the Lie algebra of rigid motions in Euclidean projective geometry.

Extrinsic elements also close under the geometric product, so every power of a turning rate stays even and extrinsic. Its exponential therefore sums terms of matching orientation and, for a constant rate, gives the motion over a time interval. That motion carries every point forward while preserving its intrinsic orientation.

```python
motion = (rate * (-time / 2)).exp()                        # [] Even+
moved = motion >> points                                   # [3] Antivector-
```

Intrinsic elements close under the regressive product, as in angular momentum, whereas under the geometric product their even powers are extrinsic and their odd powers intrinsic. Both `rate + momentum` and `momentum.exp()` would therefore mix incompatible reflection laws, and the commutator of two angular momenta is extrinsic.

In a spinning body [[notebook](../examples/mechanics/tennis_racket/tennis_racket.ipynb)], the turning rate and angular momentum thus share a grade while playing different roles [[chapter](representations.md#space-grade-and-orientation)]. One generates motion and the other is carried along by it.

## Conclusion

An orientation can belong to a geometric object itself or to the surrounding space, and a reflection can reverse one while preserving the other. When space gains a dimension, intrinsic constructions preserve dimension whereas extrinsic constructions preserve codimension.

Because distinct constructions can share identical coefficients yet require opposite signs under reflection, equivariance demands an orientation bit alongside grade. Requiring reflection to commute with products and sums then fixes how orientation propagates. At complementary grades, reflection-invariant regressive pairings therefore combine opposite orientations, and the same rules separate the generators of motion from the objects they carry.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): how multilinear maps arise from partial products and transform with their geometric ingredients.
- [The regressive product](regressive_product.md): joins, contractions and metric-free scalar measurements across orientations.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity.
- [Complementarity](complementarity.md): pairing the two orientations across geometry, mechanics and physics.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
- [Orientation in numga](../docs/orientation.md): the orientation rules for every constructor and operation in `numga`.

## Appendix: the rules

The requirement that reflections preserve geometric constructions determines how orientation passes through a product. The choice of how to write measurements also reflects two design conventions. Under those conventions, a calculation keeps its form and signs across dimensions and signatures, and each operation uses a single symbol wherever possible.

1. An element carries an orientation independently of its grade; a plane, for example, can have a positive side or a winding.
2. Reflection in a unit mirror `m` (`m * m == 1`) sends an extrinsic element `x` to `m * x.involute() * m.inverse()` and an intrinsic element `x` to `-(m * x.involute() * m.inverse())`. The extra sign cancels in pairs, and any versor preserves the carried element's orientation.
3. At complementary grades, the regressive product of opposite orientations gives an ordinary scalar; writing the extrinsic factor first keeps signs consistent across dimensions, as in `force & displacement`.
4. The metric dot product compares like orientations and measures intrinsic directions through their duals, giving spatial steps positive squared length in spatially positive signatures.
5. Products on coefficients keep their usual definitions [[documentation](../docs/conventions.md#products)]. For two factors of like orientation, the geometric product, outer product and commutator are extrinsic, whereas the regressive product is intrinsic. When the two factors carry opposite orientations, both rules reverse. Addition requires matching orientations, and taking the dual exchanges orientations.
6. An intrinsic element has both a norm and an antinorm. A projective point's norm gives its weight, while the antinorm of the difference between two unit-weight points gives their distance.

## Appendix: grade and dimension

Adding a dimension separates constructions that coincide in a drawing, as Dorst notes [[reference](#ref-1)]. Intrinsic objects keep their dimension, whereas extrinsic ones keep their codimension, a principle Dorst and De Keninck develop for projective dynamics [[reference](#ref-7)]. A floor-plan wall drawn as a line thus extends to a plane in space, while a line joining two robot-arm hinges stays a line, as De Keninck illustrates [[reference](#ref-8)].

On the spinning wheel, the pivot and the hub mass share the blade `xy` in the plane until a third spatial direction `z` separates them [[notebook](../examples/orientation/spinning_wheel/spinning_wheel.ipynb)].

```python
pivot = plane_mv.xy                                        # [] Bivector+
axis = space_mv.xy                                         # [] Bivector+
point_2d = plane_mv.point([0, 0])                          # [] Antivector-
point_3d = space_mv.point([0, 0, 0])                       # [] Antivector-
```

In space, `xy` becomes the turning axis while the hub point moves to `xyz`. Keeping `xy` for the intrinsic element would instead give a directed line along the axis.

The plane of the wheel cuts the axis at the hub. Giving this point an extrinsic orientation requires choosing a positive side for that plane, which the sense of rotation alone leaves open.

```python
extrinsic_point = axis ^ space_mv.z                        # [] Trivector+
opposite_point = axis ^ (-space_mv.z)                      # [] Trivector+
```

The two choices give opposite handedness to the same point, while the weight of the mass at the hub stays the same either way.

In a projective algebra of dimension n, physical space has dimension n − 1. A flat of physical dimension d has grade (n − 1) − d, its codimension. Intrinsic extension holds d fixed so grade rises with n, whereas extrinsic extension holds grade fixed so d rises with n. Each column of the table gives the grade and interpretation for hyperplanes a, b and c and points p, q and r in general position. At n = 3, the grade-three meet `a ^ b ^ c` reaches the pseudoscalar and represents an empty intersection.

| Construction | Orientation | Plane (n = 3) | Three-space (n = 4) | Four-space (n = 5) |
| --- | --- | --- | --- | --- |
| Mirror `a` | extrinsic (`+`) | grade 1, line | grade 1, plane | grade 1, hyperplane |
| Meet `a ^ b` | extrinsic (`+`) | grade 2, pivot point | grade 2, axis line | grade 2, plane |
| Meet `a ^ b ^ c` | extrinsic (`+`) | grade 3, pseudoscalar | grade 3, extrinsic point | grade 3, line |
| Point `p` | intrinsic (`-`) | grade 2, point | grade 3, point | grade 4, point |
| Join `p & q` | intrinsic (`-`) | grade 1, line | grade 2, line | grade 3, line |
| Join `p & q & r` | intrinsic (`-`) | grade 0, signed area | grade 1, triangle plane | grade 2, triangle patch |

In a plan view of a tricycle [[notebook](../examples/mechanics/tricycle/tricycle.ipynb)], one line joins the rear wheels' points of contact with the road and also constrains the turning centre to lie on the rear axle. Because each wheel rolls at right angles to its axle, that single line serves both roles in the plane.

Adding a dimension leaves the contact line on the road while extending the turning constraint to a vertical plane through the rear axle, as in De Keninck's spatial construction [[reference](#ref-9)]. Meeting the rear constraint with the steered front one (`rear ^ front`) therefore gives the turning centre in two dimensions and the turning axis in three [[reference](#ref-7)].

## Appendix: point-plane offset

In projective three-space, two pairings measure the offset between a point and a plane. A plane with a positive side can be evaluated at a point of unit weight. Equally, a point carrying a choice of handedness can be paired with the winding of a triangle.

```python
corners = space_mv.point([[0, 0, 0], [1, 0, 0], [0, 1, 0]])  # [3] Antivector-
winding = corners[0] & corners[1] & corners[2]               # [] Antitrivector-
above = space_mv.xy ^ (space_mv.z - 3 * space_mv.w)          # [] Trivector+
above & winding                                              # [] Scalar+
```

A vertical mirror reverses both the point's handedness and the horizontal triangle's winding, so the two reversals cancel and leave the measured offset unchanged [[notebook](../examples/orientation/normals/normals.ipynb)].

## Appendix: curved objects

The distinction between intrinsic and extrinsic orientation extends to curved objects, such as circles in conformal geometry. Three ordered points determine a circle oriented along its arc [[reference](#ref-2)]. Intersecting an oriented plane with an oriented sphere instead gives the same circle oriented around its arc [[notebook](../examples/orientation/conformal_circle/conformal_circle.ipynb)]. Reflecting in the circle's plane preserves the order of the points and reverses the orientation of the intersection.

## Appendix: representing orientation

Two points and two intersecting planes can specify the same line with opposite reflection behaviour in a mirror containing it. That contrast distinguishes intrinsic from extrinsic orientation in Dorst's terminology [[reference](#ref-1)], and several algebraic representations track it in different ways.

### Points and planes in two algebras

In projective three-space, a line can be given by its points or by the planes through it, a duality Gunn develops with paired point-based and plane-based algebras [[reference](#ref-4)]. In Study's terminology, a point-directed line is a *spear* and a plane-oriented line is an *axis* [[reference](#ref-5)]. Each algebra builds its own kind by the outer product, and projective duality links the two.

A single bit per multivector can mark which algebra it belongs to, as Gunn proposes [[reference](#ref-5)]. Dualization flips that bit, and products within either algebra remain closed. Mixed products are then left undefined or convert one factor first.

### Orientation and projective duality

Projective duality exchanges intrinsic and extrinsic orientation in every dimension, as Dorst shows [[reference](#ref-1)], because the dualizing volume reverses under reflection. In projective three-space, intersecting three ordered planes gives a grade-three point whose handedness reverses under reflection. Its point-based dual is a grade-one point at the same location whose weight stays unchanged.

Because the point-based and plane-based algebras can share storage, a single bit can record both algebra membership and reflection behaviour, as Dorst observes [[reference](#ref-1)].

### Orientation in one algebra

Carrying an explicit orientation bit on each element's type inside one plane-based algebra is one way to implement the distinction. Weighted and handed points then share grade-three blades while the type's orientation bit specifies reflection behaviour. Maps record orientation separately on each input and output, as when inertia maps an extrinsic turning rate to an intrinsic angular momentum.

Multiplying two intrinsic elements distinguishes this orientation bit from an algebra label. In two algebras, products within the intrinsic algebra stay intrinsic; in one multiplication table, both extra reflection signs cancel to give an extrinsic geometric product.

### A plane through three points

Three *intrinsic* points determine a plane oriented by corner order. That plane is their outer product in a point-based algebra [[reference](#ref-1)], or their regressive product in a plane-based algebra [[chapter](regressive_product.md#joins-of-points-and-directions)], as in Dorst and De Keninck [[reference](#ref-6)].

For two *extrinsic* points, Dorst's *dual-join* takes the outer product of their duals to give an intrinsic line. Because that line and a third extrinsic point belong to different algebras, the binary operation cannot be repeated; dualizing all three points together instead gives an intrinsic plane [[reference](#ref-1)].

In one algebra, the first two extrinsic points likewise give an intrinsic line. Because the regressive product accepts mixed orientations [[chapter](regressive_product.md#orientation-under-reflection)], it joins that line directly with the third extrinsic point to give an *extrinsic* plane, regardless of grouping.

A mirror in the triangle's plane fixes all three corners. For intrinsic points, each point's weight stays unchanged, so their join stays unchanged and matches the preserved winding of the triangle.

For extrinsic points, the mirror reverses the handedness of each corner, so multilinearity flips the sign of their three-way join to match the plane's exchanged sides. Dualizing all three extrinsic points with a fixed unit volume produces an intrinsic winding instead, because reflection and fixed-volume dualization do not commute.

### Other descriptions of orientation

In matrix notation, an invertible linear transformation acts on a plane equation by its inverse transpose and on a triangle's area normal by its cofactor matrix. The two differ by a factor of the determinant, which is −1 for a reflection.

### Inner and outer orientation

An orientation inside a subspace can be distinguished from an orientation in the quotient space of parallel subspaces. Under the names *interior* and *exterior* orientation, Schouten and van Dantzig use this split to classify ordinary quantities alongside *W-quantities*, whose signs flip under orientation-reversing coordinate changes [[reference](#ref-10)]. They credit Veblen and Whitehead's 1932 monograph *The Foundations of Differential Geometry* for introducing both notions [[reference](#ref-10)].

Ordinary Stokes integrals apply to domains with interior orientation, whereas the exterior-oriented case that arises more frequently in physical applications calls for W-quantities [[reference](#ref-10)]. Introducing a metric leaves polar and axial quantities distinct from one another and scalars distinct from W-scalars. Only an added ambient screw-sense collapses the four directed classes (polar and axial vectors and bivectors) together and separately identifies ordinary scalars with W-scalars [[reference](#ref-10)].

In computational electromagnetism, the same distinction appears under the names *inner* and *outer* orientation, as Bossavit develops it [references: [3](#ref-3), [11](#ref-11), [12](#ref-12)]. Neither orientation requires an ambient handedness beforehand [[reference](#ref-3)]. For a line, an inner orientation chooses a forward direction along it while an outer orientation chooses a sense of turning in a transverse plane [[reference](#ref-11)]. Together, those two orientations determine a handedness for the surrounding space, explaining Ampère's rule directly [[reference](#ref-11)]. For a triangle, a rim winding gives an inner orientation and a crossing direction gives an outer orientation [[reference](#ref-3)]. With a thumb pointing in the crossing direction, the winding determines which hand has its fingers curling along the rim.

Inner and outer orientability are independent on non-orientable ambient manifolds, as Bossavit demonstrates [[reference](#ref-12)]. A closed loop along the centre of a Möbius band is inner-orientable yet admits no consistent crossing direction on the band. Conversely, a Möbius band embedded in a non-orientable three-manifold can admit a consistent crossing direction without an inner orientation [[reference](#ref-12)].

On manifolds and chains, inner and outer orientations each induce boundary orientations of their own kind and separate *straight* chains from *twisted* chains, which are never added or mixed [[reference](#ref-12)]. Ordinary forms then integrate over inner-oriented domains and twisted forms over outer-oriented ones [[reference](#ref-12)]. The same distinction extends to surface multivectors [[reference](#ref-3)], where an ordinary bivector records a triangle's winding and a twisted bivector records its crossing direction.

Although interior and exterior orientation have been in print since the 1930s and adopted in specialist communities, a striking gap remains between formulating the distinction and seeing it diffuse into routine calculation. Putting the distinction to daily use favours representations that track orientation automatically across operations, such as separated straight and twisted chains [[reference](#ref-12)], paired algebras marked by an algebra bit [references: [1](#ref-1), [5](#ref-5)], or a type-level orientation bit inside one algebra as in `numga` [[documentation](../docs/orientation.md)].

## References

1. <a id="ref-1"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024).
2. <a id="ref-2"></a>[*Geometric Algebra for Computer Science: An Object-Oriented Approach to Geometry*](https://geometricalgebra.org/downloads/ga4cs_chapter1.pdf) (Leo Dorst, Daniel Fontijne and Stephen Mann, Morgan Kaufmann, 2007; open Chapter 1).
3. <a id="ref-3"></a>[*Applied Differential Geometry (A compendium)*](https://people.math.ethz.ch/~hiptmair/Courses/CEM/BOS02c.pdf) (Alain Bossavit, 2002).
4. <a id="ref-4"></a>[*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; extended preprint of AGACSE 2010).
5. <a id="ref-5"></a>[*A Bit Better: Variants of Duality in Geometric Algebras with Degenerate Metrics*](https://arxiv.org/pdf/2206.02459) (Charles Gunn, 2022).
6. <a id="ref-6"></a>[*A Guided Tour to the Plane-Based Geometric Algebra PGA*](https://bivector.net/PGA4CS.pdf) (Leo Dorst and Steven De Keninck, 2022).
7. <a id="ref-7"></a>[*May the Forque Be with You: Dynamics in PGA*](https://bivector.net/PGAdyn.pdf) (Leo Dorst and Steven De Keninck, version 2.6, 2023).
8. <a id="ref-8"></a>[*Duality and dimension independence*](https://slides.com/enkimute/game23_dekeninck#/4/7) (Steven De Keninck, SIBGRAPI 2021 slides in *Clean up your mesh!*).
9. <a id="ref-9"></a>[*Tricycle*](https://github.com/enkimute/ganja.js/blob/master/examples/example_chapter11_tricycle.html#L70-L76) (Steven De Keninck, ganja.js, 2020).
10. <a id="ref-10"></a>[*On ordinary quantities and W-quantities. Classification and geometrical applications*](https://www.numdam.org/item/CM_1940__7__447_0.pdf) (J. A. Schouten and D. van Dantzig, *Compositio Mathematica*, Vol. 7, pp. 447–473, 1940).
11. <a id="ref-11"></a>[*On the Geometry of Electromagnetism*](https://faculty.washington.edu/seattle/physics544/2011-lectures/bossavit.pdf) (Alain Bossavit, *Journal of the Japan Society of Applied Electromagnetics and Mechanics*, Vol. 6, 1998).
12. <a id="ref-12"></a>[*Discretization of Electromagnetic Problems: The "Generalized Finite Differences" Approach*](https://people.math.ethz.ch/~hiptmair/Courses/CEM/BOS05c.pdf) (Alain Bossavit, in *Handbook of Numerical Analysis*, Vol. XIII, pp. 105–197, Elsevier, 2005).
