# Why orientation

A geometric object can carry an orientation within itself or in the space around it. This document examines why the distinction matters in geometry and physics, and how to represent both kinds of orientation in geometric algebra.

Reflecting the ingredients of a geometric construction and then carrying it out should give the same result as reflecting the completed construction. Reflecting an experiment together with its measuring apparatus should also preserve ordinary scalar readings such as kinetic energy and power.

<a id="what-a-physical-mirror-does"></a>

## A line in a mirror

Two points taken in order specify a direction along a line. No arrangement of points on that line can by itself specify a sense of rotation around it. A plane mirror containing the line leaves every one of its points in place and reverses the sense of rotation.

<p align="center"><a href="../examples/orientation/normals/normals.ipynb"><img src="../plots/pairs_in_mirror.png" alt="Two points on a line lying in a mirror, and two planes crossing in that line, before and after the mirror" width="353" /></a></p>

*The pale sheet is a mirror containing the black line. Each row shows a construction of the line on the left and its reflection on the right [[notebook](../examples/orientation/normals/normals.ipynb)].*

In the top row the line joins two points, in order from red to blue. Both points lie in the mirror, so the direction from the red point to the blue point stays the same.

In the bottom row two oriented planes intersect along the same line, each at 45 degrees to the mirror. Taking the two planes in order from red to blue defines a quarter turn around the line, from the red plane's positive side to the blue plane's. Reflection maps each plane onto the other, so the turn goes the other way.

A mirror perpendicular to the line would reverse the direction along it and preserve the sense of rotation around it.

A right-hand rule associates a direction along the line with a sense of rotation around it. The choice of hand supplies precisely the information that the points on the line leave open.

## Orientation

The terms ***intrinsic orientation*** and ***extrinsic orientation*** distinguish an orientation within an element from one in the space around it. Along a line, an intrinsic orientation runs between points within the line itself. An extrinsic orientation is a turn in the plane perpendicular to it.

The same distinction applies to a plane. A triangle, for instance, orients its plane intrinsically by the order in which its corners are visited, while a choice of positive side orients it extrinsically.

<p align="center"><a href="../examples/orientation/normals/normals.ipynb"><img src="../plots/normal_orientation.png" alt="A triangle's positive side, and the order of its corners, before and after a vertical mirror" width="603" /></a></p>

*A vertical mirror reflects a horizontal triangle. The teal arrows mark the chosen side of the plane. The orange arrows show the order of the corners and the normal obtained from that order by a right-hand rule [[notebook](../examples/orientation/normals/normals.ipynb)].*

The upper side of the triangle remains uppermost in the mirror. Seen from above, the order of the corners reverses. Because a surface normal can stand for either construction, two normals that agree before reflection can point in opposite directions afterwards.

## Observables

A mirror can reverse the sense of a motion while preserving the energy of that motion. A wheel turning beside a mirror perpendicular to its plane, for instance, reverses in the mirror while every rim particle keeps its mass and speed. Each particle therefore contributes the same kinetic energy to the total on either side of the mirror.

<p align="center"><a href="../examples/orientation/mirror_energy/mirror_energy.ipynb"><img src="../plots/mirror_energy.gif" alt="A body of three masses turning, and its mirror image turning the other way with the same kinetic energy" width="600" /></a></p>

*Three masses turn together on a sphere beside their mirror image. Colours identify corresponding masses, the areas of the markers indicate their masses and the arrows show their velocities [[notebook](../examples/orientation/mirror_energy/mirror_energy.ipynb)].*

The kinetic energy of the body as a whole can also be calculated from its rate of rotation and momentum. Requiring agreement with the sum over the particles on both sides of the mirror gives a physical test of how the rate and momentum transform.

Some scalar quantities do carry a handedness, such as the signed volume of a tetrahedron formed by four ordered points, which reverses under reflection. A calculation that gives kinetic energy the same behaviour would assign a negative energy to the reflected body.

## From the plane to space

Intrinsic and extrinsic orientation also differ in how they extend to a higher dimension. On a spinning wheel [[notebook](../examples/orientation/spinning_wheel/spinning_wheel.ipynb)] modelled in a sheet of paper, for example, a point mass at the hub coincides with the centre of rotation.

When the sheet is placed in a room the mass still occupies a single point. Extending the same rotation to every parallel sheet instead leaves a whole line of fixed points, turning the centre of rotation into an axis in space.

Adding a dimension leaves a point mass zero-dimensional [[appendix](#appendix-grade-and-dimension)]. Extending a rotation preserves the codimension of its fixed set, the number of independent directions transverse to it. A point in a plane and a line in space both have codimension two.

Likewise, a mirror line in the sheet extends to a mirror plane in the room, while a line drawn between two marks on the sheet remains a line. Each construction follows from the same distinction between what belongs to the object and what belongs to its surroundings.

## Reflections in geometric algebra

Reflecting a line must give the same result as rebuilding it from its reflected points or planes. In the line construction [[section](#a-line-in-a-mirror)], the mirror fixes both endpoints and exchanges the red and blue planes. A reflection must therefore preserve the direction along the line and reverse the turn around it. This agreement between reflecting a construction and reflecting its ingredients is an example of equivariance [[chapter](multiple_lenses.md#2-the-geometric-lens)].

In plane-based projective geometric algebra, vectors represent planes and antivectors represent weighted points. Two planes intersect in a line given by their outer product, or meet. Two points determine a line by their regressive product [[chapter](regressive_product.md#joins-of-points-and-directions)], or join. Joining three ordered points in projective three-space gives a plane with the winding of the triangle.

A plane with a chosen side and a plane with a winding both have grade one, yet a reflection can reverse either orientation separately. A mirror lying in the plane of the triangle exchanges the sides and fixes every corner, so the winding stays the same.

For a unit mirror `m`, the sandwich product `m * a * m` [[tutorial](../tutorial/geometric-algebra/16-reflections-and-rotations.md#reflection-in-a-plane)] leaves a coincident plane `a` unchanged because `m * m = 1`. It therefore gives the reflection of the winding. Exchanging the sides requires the opposite sign, `-m * a * m`.

In the picture of the horizontal triangle [[section](#orientation)] the mirror stands perpendicular to the plane. The vectors `m` and `a` anticommute [[tutorial](../tutorial/geometric-algebra/02-the-geometric-product.md)], so `m * a * m` gives `-a` and `-m * a * m` gives `a`. The winding reverses while the upper side stays uppermost.

### The unoriented sandwich

A turn around a line can be specified by two planes `p` and `q` with chosen positive sides. Each plane contributes a minus sign under reflection. Multiplying the reflected planes gives `(-m * p * m) * (-m * q * m) = m * p * q * m` because the signs cancel and `m * m = 1`. The bivector part gives the reflected meet `m * (p ^ q) * m`.

Each further plane in an outer product contributes another minus sign. For extrinsic elements this leaves a minus sign at odd grades only. Negating the odd grades of `x` is the grade involution `x.involute()`.

In projective three-space the meet of two planes and the join of two points both have grade two. When they describe the same line their coefficients agree up to scale. A single sandwich with a sign determined by grade therefore treats both lines alike. The function `reflect` applies this rule to the two constructions in the opening picture.

```python
mirror = mv.x                                          # [] Vector+
red, blue = mv.x + mv.y, mv.y - mv.x                   # [] Vector+, [] Vector+
start, finish = mv.point([[0, 0, -0.5], [0, 0, 0.5]])  # [] Antivector-, [] Antivector-

def reflect(x):
    return mirror * x.involute() * mirror.inverse()
```

The mirror exchanges the red and blue planes, so `reflect` takes `red ^ blue` to `blue ^ red`. The turn around the line reverses as required. Applied to `start & finish`, the same sandwich reverses the direction along the line, even though both endpoints stay in place.

<p align="center"><a href="../examples/orientation/normals/normals.ipynb"><img src="../plots/line_in_mirror.png" alt="Two points in a mirror and the line through them: the line, its mirror image, and the sandwich product's result" width="603" /></a></p>

*The left panel shows the directed line in the mirror. The middle panel shows the reflection obtained from its endpoints. The uniform sandwich on the right reverses the arrow [[notebook](../examples/orientation/normals/normals.ipynb)].*

An overall minus sign would correct the direction of the join, yet it would also undo the reversal of the meet.

Any nonzero multivector admits two constructions with identical coefficients and opposite signs under reflection. The outer product `I` of the ordered extrinsic basis vectors has the same coefficients as the intrinsic unit volume [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)]. For any element `a`, the regressive product `I & a` therefore reproduces the coefficients of `a`.

Reflecting the basis reverses its volume. If `a` reflects to `b`, the reflected ingredients of `I & a` therefore give `-b`. No function of the coefficients alone, linear or nonlinear, can return both `b` and `-b` for the same input [[lean](../lean/Orientation.lean)].

### An orientation-aware reflection

A single orientation bit [[appendix](#appendix-representing-orientation)] distinguishes a direction along a line from a turn around it. One bit per value suffices for expressions built from outer and regressive products, scalar multiples and sums of elements of like orientation [[lean](../lean/Equivariance.lean)].

Each type records orientation alongside grade. In the type comments `+` denotes extrinsic orientation and `-` denotes intrinsic orientation. Exchanging two points, for example, negates their join. Either order still specifies a direction along the line, so the join remains intrinsic.

A reflection `mirror >> x` gives `reflect(x)` for an extrinsic element and `-reflect(x)` for an intrinsic one. The extra minus sign on the join preserves the direction between the points, while the meet still reverses.

```python
# The direction from the first point to the second stays the same.
mirror >> (start & finish)                             # [] Antibivector-
# Exchanging the planes reverses their meet.
mirror >> (red ^ blue)                                 # [] Bivector+
```

For a plane carrying a winding, the intrinsic sign cancels the grade-one sign and gives `m * a * m`. A second reflection [[tutorial](../tutorial/geometric-algebra/16-reflections-and-rotations.md#rotation-about-a-line)] applies both signs again. In a rotation the signs therefore cancel, which makes the difference between the two kinds of orientation easy to miss.

### Kinetic energy in a mirror

Three masses turn together about the line where the red and blue planes meet [[section](#a-line-in-a-mirror)]. Reflection exchanges the two planes, reversing the sense of rotation. Each mass retains its speed, so the kinetic energy remains unchanged.

Normalizing the meet `red ^ blue` sets the angular speed to one radian per unit time. Each mass then moves at a speed numerically equal to its distance from the axis. For masses of 2, 3 and 4 at distances of 1, 2 and 3, the kinetic energies add up to 1 + 6 + 18 = 25.

```python
rate = (red ^ blue).normalized()                           # [] Bivector+
points = mv.point([[1, 0, 0], [0, 2, 0.5], [-3, 0, 1]])    # [3] Antivector-
masses = np.array([2, 3, 4])                               # [3] Scalar+
velocities = points.commutator(rate)                       # [3] Antivector-
momentum = (points & (velocities * masses)).sum()          # [] Antibivector-
```

Like the two lines in the opening picture, the rate and momentum both have grade two in projective three-space. The rate carries the extrinsic orientation of the turn around the line. The body's momentum is a sum of three joins, one for each particle. Each join combines two intrinsic elements, the particle's position and its linear momentum, so the sum is intrinsic as well.

Half the regressive product of the rate and momentum gives the kinetic energy [[reference](#ref-7)]. Reflecting each factor according to its orientation gives 25 on both sides of the mirror. Applying the same sandwich to both assigns the reflected body a kinetic energy of −25.

```python
# Original body, 25
(rate & momentum) / 2                                      # [] Scalar+
# Reflected body, 25
((mirror >> rate) & (mirror >> momentum)) / 2              # [] Scalar+
# Uniform sandwich on both factors, -25
(reflect(rate) & reflect(momentum)) / 2                    # [] Scalar+
```

The energy of the turning masses on the sphere [[notebook](../examples/orientation/mirror_energy/mirror_energy.ipynb)] likewise agrees whether one reflects their inertia or rebuilds it from their reflected positions. The power delivered to a crank [[notebook](../examples/orientation/mechanical_work/mechanical_work.ipynb)] provides a similar test.

## Orientation across products

The sign of the energy follows from the way a reflection acts on volume. At complementary grades the regressive product reads the coefficient of the unit volume [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)] in the outer product. Because the uniform sandwich preserves outer products while reversing the unit volume, applying it to both factors reverses the sign of the reading.

Because the rate and momentum have opposite orientations, the momentum contributes one additional minus sign that cancels the volume reversal. Giving both factors that extra sign would leave the energy negative.

The uniform sandwich also reverses the sign of the regressive product at other grades. One way to construct the product [[chapter](regressive_product.md#the-outer-and-regressive-products)] is to take the outer product of the two complements and undo the complement on the result. Reversing the orientation of the volume negates both complements and the inverse operation, leaving one overall minus sign.

Requiring reflection to commute with each operation determines the orientation of every product from the orientations of its factors [[appendix](#appendix-the-rules)]. The geometric and outer products of two elements of like orientation are extrinsic, whereas their regressive product is intrinsic. When the two factors carry opposite orientations, both rules reverse.

Joining two intrinsic points therefore yields an intrinsic line, and joining four ordered points in three-space yields an intrinsic scalar representing signed volume up to scale. Pairing an extrinsic plane with an intrinsic point gives an ordinary scalar, unchanged in a mirror.

The order of the factors matters across dimensions too. Interchanging a hyperplane and a point preserves the sign in the projective plane and reverses it in projective three-space. Placing the extrinsic factor first gives a consistent pairing across dimensions [[chapter](complementarity.md)].

## Generators and carried objects

Orientation also determines which products can be repeated within a given class of elements. The commutator of two extrinsic bivectors, for instance, is another extrinsic bivector. In Euclidean projective geometry these bivectors form the Lie algebra of rigid motions.

Extrinsic elements also close under the geometric product, so every power of a turning rate stays extrinsic and the terms of its exponential can be added. For a constant rate, that exponential gives the motion over a time interval, carrying every point of the body forward while preserving its intrinsic orientation.

```python
motion = (rate * (-time / 2)).exp()                        # [] Even+
moved = motion >> points                                   # [3] Antivector-
```

Intrinsic elements close under the regressive product, as in angular momentum. Under the geometric product, however, their even powers are extrinsic and their odd powers intrinsic. Both `rate + momentum` and the series for `momentum.exp()` would therefore mix incompatible reflection laws, and the commutator of two angular momenta is extrinsic.

The turning rate and angular momentum [[chapter](representations.md#space-grade-and-orientation)] of a spinning body [[notebook](../examples/mechanics/tennis_racket/tennis_racket.ipynb)] can thus have the same grade while playing different algebraic roles. One generates a motion and the other is carried along by it.

## Conclusion

An orientation can belong to a geometric object itself or to the space around it, and a reflection can reverse one while preserving the other. When the ambient space gains a dimension, an intrinsic construction preserves the dimension of the object while an extrinsic construction preserves its codimension.

For a measurement expressed as a regressive product, reflection invariance requires the two factors to carry opposite orientations.

In geometric algebra that distinction is recorded once, on the elements themselves. Requiring reflection to commute with geometric constructions then determines how orientation passes through every product, separating the generators of motion from the objects they carry.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): how multilinear maps arise from partial products and transform with their geometric ingredients.
- [The regressive product](regressive_product.md): joins, contractions and metric-free scalar measurements across orientations.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity.
- [Complementarity](complementarity.md): pairing the two orientations across geometry, mechanics and physics.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
- [Orientation in numga](../docs/orientation.md): the orientation rules for every constructor and operation in `numga`.

## Appendix: the rules

The requirement that reflections preserve geometric constructions determines how orientation passes through a product. The choice of how to write measurements also reflects two design conventions. A calculation keeps its form and signs across dimensions and signatures, and each operation uses a single symbol wherever possible.

1. An element carries an orientation independently of its grade; a plane, for instance, can have a positive side or a winding.
2. Reflection in a unit mirror `m` sends an extrinsic element `x` to `m * x.involute() * m.inverse()` and an intrinsic element to the negative of that expression. The extra sign cancels in a pair of reflections.
3. At complementary grades the regressive product of opposite orientations gives an ordinary scalar. Placing the extrinsic factor first keeps the order consistent across dimensions, as in `force & displacement`.
4. The metric dot product compares elements of the same orientation. It measures intrinsic directions through their duals, so a spatial step has positive squared length in the spatially positive signatures used here.
5. The products on coefficients [[documentation](../docs/conventions.md#products)] keep their usual definitions. For the geometric product, the outer product and the commutator the orientation signs multiply. The regressive product reverses that sign, and taking the dual exchanges the two orientations.
6. An intrinsic element has both a norm and an antinorm. The norm of a projective point gives its weight. The difference of two points of unit weight has zero weight, and its antinorm gives their distance.

## Appendix: grade and dimension

Adding a dimension can distinguish objects that coincide in a drawing, as Dorst notes [[reference](#ref-1)]. An intrinsically oriented object keeps its dimension while an extrinsically oriented object keeps its codimension, a principle developed for projective dynamics by Dorst and De Keninck [[reference](#ref-7)].

A line in a floor plan, for example, can represent a wall that extends to a plane in space. By contrast, a line between two hinges of a robot arm remains a line in space, an illustration from De Keninck [[reference](#ref-8)].

On a spinning wheel [[notebook](../examples/orientation/spinning_wheel/spinning_wheel.ipynb)], a pivot and a hub mass share the blade `xy` until a third spatial direction `z` separates them.

```python
pivot = plane_mv.xy                                        # [] Bivector+
axis = space_mv.xy                                         # [] Bivector+
point_2d = plane_mv.point([0, 0])                          # [] Antivector-
point_3d = space_mv.point([0, 0, 0])                       # [] Antivector-
```

In space the planes `x` and `y` meet along the axis of the wheel, so `xy` describes the same turn in every sheet parallel to the wheel. The mass at the hub still occupies a single point, now represented by `xyz`. Keeping `xy` for the intrinsic element would give a directed line along the axis.

The plane of the wheel cuts the axis at the hub. An extrinsic orientation of this point requires a choice of positive side for that plane. The sense of rotation alone leaves that choice open.

```python
extrinsic_point = axis ^ space_mv.z                        # [] Trivector+
opposite_point = axis ^ (-space_mv.z)                      # [] Trivector+
```

The two choices give opposite handedness to the same point. The weight of the mass at the hub is the same either way.

In a projective algebra of dimension n the physical space has dimension n − 1. Each column below gives the grade and geometric interpretation of the indicated construction in that space. The letters a, b and c denote hyperplanes and p, q and r denote points, each set in general position.

| Construction | Orientation | Plane (n = 3) | Three-space (n = 4) | Four-space (n = 5) |
| --- | --- | --- | --- | --- |
| Mirror `a` | extrinsic (`+`) | grade 1, line | grade 1, plane | grade 1, hyperplane |
| Meet `a ^ b` | extrinsic (`+`) | grade 2, pivot point | grade 2, axis line | grade 2, plane |
| Meet `a ^ b ^ c` | extrinsic (`+`) | grade 3, pseudoscalar | grade 3, extrinsic point | grade 3, line |
| Point `p` | intrinsic (`-`) | grade 2, point | grade 3, point | grade 4, point |
| Join `p & q` | intrinsic (`-`) | grade 1, line | grade 2, line | grade 3, line |
| Join `p & q & r` | intrinsic (`-`) | grade 0, signed area | grade 1, triangle plane | grade 2, triangle patch |

In a plan view of a tricycle [[notebook](../examples/mechanics/tricycle/tricycle.ipynb)], a single line does two jobs. It joins the rear wheels' points of contact with the road and it constrains the centre of the turn. Since each wheel rolls at right angles to its axle, the turning centre must lie on the axle line.

Adding a dimension separates the line of contact points from the constraint on the turn. The line joining the points stays on the road, while the constraint extends to a vertical plane through the rear axle, as in De Keninck's spatial tricycle construction [[reference](#ref-9)]. The corresponding plane through the steered front axle meets it along the axis of the turn, so the same expression `rear ^ front` gives the turning centre in the plane and the turning axis in space [[reference](#ref-7)].

In three-space there are also two ways of measuring the offset between a point and a plane. A plane with a positive side can be evaluated at a point of unit weight. Equally, a point carrying a choice of handedness can be paired with the winding of a triangle.

```python
corners = space_mv.point([[0, 0, 0], [1, 0, 0], [0, 1, 0]])  # [3] Antivector-
winding = corners[0] & corners[1] & corners[2]               # [] Antitrivector-
above = axis ^ (space_mv.z - 3 * space_mv.w)                 # [] Trivector+
above & winding                                              # [] Scalar+
```

A vertical mirror reverses both the handedness of the point and the winding of the horizontal triangle [[notebook](../examples/orientation/normals/normals.ipynb)], so the two reversals cancel and leave the measured offset unchanged.

The distinction extends to curved objects. In conformal geometry, for instance, three ordered points determine a circle with an orientation along it [[reference](#ref-2)]. The intersection of an oriented plane and sphere can give the same circle [[notebook](../examples/orientation/conformal_circle/conformal_circle.ipynb)] with an orientation around it. Reflection in the plane of the circle preserves the order of the points and reverses the orientation of the intersection.

## Appendix: representing orientation

A line joining two points can coincide with the intersection of two planes. The direction along the line is intrinsic and the turn around it is extrinsic, in Dorst's terminology [[reference](#ref-1)]. A mirror containing the line preserves the direction and reverses the turn, so a representation must retain enough information to tell which of these behaviours a construction requires.

### Points and planes in two algebras

In projective three-space a line can be specified by the points on it or by the planes passing through it, a duality Gunn develops through paired point-based and plane-based algebras [[reference](#ref-4)]. A line directed along its points is a *spear* in Study's terminology, while a line oriented by the planes through it is an *axis* [[reference](#ref-5)].

An outer product can construct either kind of line if points and planes each have their own algebra. In a point-based algebra the outer product of two points gives a spear. In a plane-based algebra the outer product of two planes gives an axis. Projective duality relates the two descriptions.

A single bit on each multivector can record which algebra it belongs to, as Gunn proposes [[reference](#ref-5)]. Dualization flips the bit, and multiplying two elements of the same algebra gives another element of that algebra. A product with one factor from each algebra can be left undefined, or one factor can be converted to the other algebra before multiplication.

### Orientation and projective duality

Projective duality exchanges intrinsic and extrinsic orientation in every dimension, as Dorst shows [[reference](#ref-1)]. The volume used in dualizing reverses under reflection, which accounts for the difference in sign between a direction along a line and a turn around it.

Even a point admits both orientations. Intersecting three ordered planes in projective three-space gives a grade-three point carrying the handedness of the planes. Its projective dual in the point-based algebra is a grade-one point at the same location, carrying a weight. A reflection reverses the handedness and preserves the weight.

The point-based and plane-based algebras can share storage, so a single bit can record both which algebra an element belongs to and how it reflects, as Dorst observes [[reference](#ref-1)].

### Orientation in one algebra

In a single plane-based algebra a weighted point and a point carrying handedness can both use the same grade-three blades. Here the orientation bit belongs to the type and specifies how the element reflects. A map records orientation separately for each input and output, as when a rigid body's inertia maps an extrinsic turning rate to an intrinsic angular momentum.

Multiplying two intrinsically oriented elements shows where the meanings of the bit differ. Each factor contributes an extra minus sign under reflection, so their geometric product is extrinsic. Both inputs and the result share one multiplication table.

### A plane through three points

Three *intrinsic* points determine a plane oriented by the order of its corners. In a point-based algebra their outer product gives the winding of the triangle [[reference](#ref-1)], while in a plane-based algebra their regressive product [[chapter](regressive_product.md#joins-of-points-and-directions)] gives the same winding, as in Dorst and De Keninck [[reference](#ref-6)].

For two *extrinsic* points, Dorst's *dual-join* takes the outer product of their duals, giving an intrinsic line. The line and a third extrinsic point then belong to different algebras, so the binary operation cannot be repeated; dualizing all three points together and taking their outer product gives an intrinsic plane [[reference](#ref-1)].

Here the first two extrinsic points likewise give an intrinsic line. Because the regressive product accepts mixed orientations [[chapter](regressive_product.md#orientation-under-reflection)], that line combines directly with the third extrinsic point to give an *extrinsic* plane, regardless of grouping.

A reflection in the plane of the triangle leaves all three corners in place. For intrinsic points the weights stay unchanged, so their join stays unchanged as well, matching the preserved winding of the triangle.

For extrinsic points the mirror reverses the handedness of each corner. By multilinearity the join of all three must therefore change sign. The mirror exchanges the two sides of the plane, so an extrinsic plane has the required behaviour.

Dualizing the three extrinsic points with a fixed unit volume produces an intrinsic winding instead, because reflection and fixed-volume dualization do not commute.

### Other descriptions of orientation

In matrix notation an invertible linear transformation acts on a plane equation by its inverse transpose and on the area normal of a triangle by its cofactor matrix. The two matrices differ by a factor of the determinant, which is −1 for a reflection.

### Inner and outer orientation

In exterior calculus a winding around the rim gives a triangle an *inner orientation*, while a direction of crossing the triangle gives it an *outer orientation* [[reference](#ref-3)]. These correspond to intrinsic and extrinsic orientation here.

Neither a winding nor a crossing direction requires choosing a handedness beforehand. A winding and a crossing direction together determine a handedness for the surrounding space, as Bossavit notes [[reference](#ref-3)]. With a thumb pointing in the chosen crossing direction, the winding determines which hand has its fingers curling along the rim.

An ordinary two-form is integrated over a triangle with an inner orientation and a twisted two-form over a triangle with an outer orientation. The distinction extends to the multivectors representing the surface itself [[reference](#ref-3)]. An ordinary bivector can record the winding of the triangle, while a twisted bivector can record which way to cross it.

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
