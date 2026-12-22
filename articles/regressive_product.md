# The regressive product

This document examines the regressive product in an oriented geometric algebra, where intrinsic and extrinsic elements share one algebra. It remains the standard metric-free operation of Grassmann's exterior algebra, requiring only a choice of unit volume in any dimension, including degenerate algebras.

Keeping both orientations inside one algebra widens what the regressive product can express. It constructs geometric objects from elements of like orientation and pairs complementary elements of opposite orientation into scalar measurements. Because both roles share one associative product, construction and measurement compose freely without a metric. Geometric joins, scalar evaluations and field contractions therefore all arise from the same operation.

## Partial pairing and the determinant

In plane-based projective three-space, a vector represents an oriented plane by the four coefficients of its equation, and an antivector represents a weighted point [[appendix](#joins-of-points-and-directions)]. Two planes `u` and `v` meet by their outer product along an extrinsic line `axis = u ^ v`, while two distinct points `p` and `q` join by their regressive product into an intrinsic line `p & q`.

The same regressive product evaluates a plane equation at a point [[appendix](#a-plane-evaluated-at-a-point)], and pairs `axis` with `p & q` to return an ordinary scalar for the two lines. Associativity lets `axis` pair with `p` first to form a plane that can then be evaluated at `q`.

```python
axis = u ^ v                                       # [] Bivector+
plane = axis & p                                   # [] Vector+
axis & (p & q) == (axis & p) & q                   # [] Scalar+
plane == (u & p) * v - (v & p) * u                 # [] Vector+
plane & q == (u & p) * (v & q) - (v & p) * (u & q) # [] Scalar+
```

Every linear combination of the equations of `u` and `v` vanishes along `axis`. The combination `(u & p) * v - (v & p) * u` gives `plane = axis & p`, whose equation also vanishes at `p`. When `p` lies off `axis`, incidence with the line and the point determines a plane only up to a scale factor. Requiring `plane & q` to match `axis & (p & q)` for every point `q` fixes that plane uniquely in both scale and sign.

Setting `q` equal to `p` recovers incidence directly, because `plane & p` equals `axis & (p & p)` and joining a point to itself vanishes. In the expanded formula, the two terms `(u & p) * (v & p)` cancel identically.

For distinct points `p` and `q`, the pairing `axis & (p & q)` vanishes precisely when the two lines are coplanar, including when they are parallel. When the lines are skew, the pairing is nonzero and both associative groupings agree in magnitude and sign. If `p` already lies on `axis`, then `axis & p` vanishes identically because every line through `p` is coplanar with `axis`.

Evaluating `plane` at an arbitrary point `q` gives `(u & p) * (v & q) - (v & p) * (u & q)`, the two-by-two determinant of the four plane readings. More generally, pairing the outer product of k hyperplanes with the join of k points gives the determinant of their pairwise readings, with no sign depending on k or the ambient dimension [[lean](../lean/DeterminantPairing.lean)].

On a simplex, each corner gradient reads one at its own corner and zero at the others, so this determinant lets a pair of gradients select a single edge [[appendix](#edge-measurements)].

## Electrodynamics

The same associative regrouping applies directly to electromagnetic forces in spacetime. A spacetime model can represent the electromagnetic `field` by an extrinsic bivector and a spacetime displacement `step` by an intrinsic antivector [[chapter](representations.md#electric-and-magnetic-fields)].

For a stream of charges, the displacement per unit of laboratory time adds the observer's `time` direction to the spatial `velocity` of the charges. Multiplying that sum by the charge `density` gives the four-current, an intrinsic antivector `current`.

Joining `step` with `current` forms an oriented spacetime patch `step & current`. Pairing `field` with that patch measures the work done per unit volume along a spatial step, and minus the energy transfer per unit volume along the time direction. Associativity lets `field` pair with `current` first to give the Lorentz force density, an extrinsic vector `force` that acts on any spacetime displacement `step`.

```python
current = density * (time + velocity)                # [] Antivector-
force = -(field & current)                           # [] Vector+
force & step == field & (step & current)             # [] Scalar+
```

Exchanging `step` and `current` reverses the antisymmetric join `step & current`. Associativity therefore sets `force = -(field & current)` so that `force & step` equals `field & (step & current)`. Readings across all spacetime displacements fix every component of `force` uniquely, whereas spatial steps alone leave its temporal component undetermined.

Just as the projective plane through `p` reads zero at `p`, the Lorentz force density reads zero along `current` because joining `current` with itself vanishes.

```python
force & current == 0                                 # [] Scalar+
```

For a single stream of charges, the vanishing of `force & current` requires the contributions from `time` and `velocity` to cancel, so `force & velocity` equals `force & (-time)`. Pairing `force` with `velocity` equals `field & (velocity & current)` and gives the mechanical power per unit volume delivered to the charges.

Inside `velocity & current`, the spatial part of `current` drops out because `velocity & velocity` vanishes. Only the electric part of `field` acts on the remaining patch `velocity & time`, so a magnetic field deflects charges without doing work [[appendix](#appendix-voltage-and-mechanical-power)].

Viewing the join `step & current` as a linear map on displacements, the identity `force & step == field & (step & current)` also defines a map reversal that sends `field` back to `force`. That metric-free map reversal is the map's adjugate [[appendix](#linear-maps-and-dual-pullbacks)].

## Evaluation and contraction

Two grades are complementary when they sum to the dimension of the space. At complementary grades, the outer product fills the top grade of the algebra as a multiple of the intrinsic unit volume `antiscalar`. In projective three-space, the two lines `axis` and `p & q` each have grade two, so their outer product carries the complete scalar measurement as its coefficient.

```python
axis ^ (p & q) == (axis & (p & q)) * antiscalar     # [] Antiscalar-
```

Once both points are joined into a line, the outer product and the regressive product therefore give the same scalar reading. Grouping the outer product one step earlier breaks that agreement immediately. In this four-dimensional algebra, `axis` has grade two and `p` has grade three, so their grades sum to five and `axis ^ p` vanishes identically.

The regressive product `axis & p` survives that step as a grade-one plane because it counts grades down from the top rather than adding them from zero. That plane retains both the scale and the sign of every reading of `axis` against the remaining point `q`. In spacetime electrodynamics, the outer product `field ^ current` vanishes by the exact same grade count, whereas `-(field & current)` survives as the grade-one Lorentz force density.

## Partial contraction in any dimension

Partial contraction works in any dimension n once a unit volume is chosen. A basis blade is an outer product of distinct basis vectors. Its right complement is the outer product of the remaining basis vectors, signed so that the two wedge to the unit volume.

Taking the outer product of two right complements and applying the inverse complement defines the regressive product on basis blades, and linearity extends it to all elements [[appendix](#the-outer-and-regressive-products)]. In any chain of regressive products, each intermediate complement cancels its inverse, so associativity carries over from the outer product.

The outer product adds grades upward from zero, whereas the regressive product adds complement grades and counts down from n. Because an antivector has grade n − 1, its complement has grade one. Pairing a grade-k element with one antivector therefore lowers its grade from k to k − 1. After k such steps the result reaches a scalar of grade zero, and one more antivector pushes the combined complement grade past n to give zero.

At complementary grades, each basis blade pairs to one with its right complement and to zero with every other basis blade of that grade [[appendix](#complementary-grades-and-the-unit-volume)]. Because joins of basis antivectors span the complementary grade, pairing an intermediate element with basis choices of the remaining arguments recovers every one of its coefficients. Those readings fix each intermediate element uniquely in scale and sign, even in degenerate algebras where some basis vectors square to zero.

Elements carrying intrinsic or extrinsic orientation inside one algebra keep this coefficient rule unchanged [[appendix](#orientation-under-reflection)]. Like orientations produce an intrinsic result and opposite orientations produce an extrinsic one, so orientation propagates associatively alongside the coefficients. Intrinsic joins such as `p & q` or `step & current` therefore compose in one associative chain with mixed-orientation contractions such as `axis & p` or `field & current`. On complementary pairings of opposite orientation, placing the extrinsic factor first keeps the sign consistent across dimensions [[chapter](orientation.md#orientation-across-products)].

Because one operation handles geometric construction, partial contraction and scalar evaluation across every dimension, it carries a large share of the algebra in practice. In an operation count across `numga` examples [[appendix](#appendix-operations-in-numga-examples)], the regressive product accounts for nearly half of all recorded product uses.

## Conclusion

Keeping intrinsic and extrinsic orientations inside one algebra lets Grassmann's regressive product handle both geometric construction and measurement. Elements of like orientation build geometric objects, while complementary elements of opposite orientation pair into scalar measurements.

Because both roles share one associative product, construction and measurement compose freely and continue where the outer product vanishes, fixing each intermediate element uniquely in scale and sign. Requiring only a unit volume and no metric, the same operation works in any dimension, including degenerate algebras, and supplies the metric-free pairing behind dual pullbacks of linear maps.

## Companion documents

- [Why orientation](orientation.md): intrinsic and extrinsic orientation under reflections and changes of dimension.
- [Extensors through multiple lenses](multiple_lenses.md): linear and multilinear maps constructed from products.
- [Representations](representations.md): the choice of space, grade and orientation for a physical quantity.
- [Complementarity](complementarity.md): the scope of the pairing between quantities that move with a space and quantities that measure or act on them.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing.
- [Discrete differential geometric algebra](ddga.md): discrete calculus on simplices and operators between fields.
- [Geometry and quantities](thermodynamics.md): the transport of quantities by moving carriers and the forces acting on them.

<a id="the-outer-and-regressive-products"></a>

## Appendix: the outer and regressive products

Two independent vectors span a plane through the origin, and their outer product represents an oriented area in that plane. In three dimensions, two planes through the origin intersect along a line, and the regressive product of their oriented areas gives a vector along that line. For example, the outer products `x ^ y` and `y ^ z` share the basis direction `y`. With `x ^ y ^ z` chosen as the unit volume, their regressive product `(x ^ y) & (y ^ z)` gives `y` with coefficient one.

An outer product of distinct basis vectors is a basis blade `A` whose grade counts those vectors. Its right complement `c(A)` is the outer product of the remaining basis vectors, signed so that `A ^ c(A) == I` for a chosen unit volume `I`.

Here `x ^ y` has complement `z` and `y ^ z` has complement `x`. Their outer product `z ^ x` is the complement of `y` because `y ^ z ^ x` equals `x ^ y ^ z`. Undoing the complement therefore recovers `y`, whereas reversing the order of the two planes flips the sign to `-y`.

Because `I` serves only as a coefficient reference for defining complements, it stays distinct from the typed intrinsic unit volume `antiscalar` [[appendix](#complementary-grades-and-the-unit-volume)].

In any dimension, taking the outer product of both right complements and applying the inverse complement defines the regressive product on blades, and linearity extends it to arbitrary sums. In any chain of products, each intermediate complement cancels its inverse, so associativity carries over from the outer product [[lean](../lean/Models.lean)].

Unlike definitions that invert the unit pseudoscalar, the right complement requires no inverse and works in degenerate algebras. It sits alongside alternatives such as the shuffle product and Poincaré duality, which Gunn compares directly [[reference](#ref-4)].

## Appendix: intersection and ambient dimension

The outer product adds grades, whereas the regressive product adds the grades of the complements and counts down from the ambient dimension. In three dimensions, each of the planes `x ^ y` and `y ^ z` lacks one basis direction, so their regressive product lies two grades below the top.

If a basis direction is missing from two basis blades, it occurs twice in the outer product of their complements and the result vanishes. Otherwise undoing the complement retains precisely the directions common to both blades. More generally, the regressive product represents the intersection of two subspaces when together they span the whole space, and vanishes otherwise.

Embedding the planes `x ^ y` and `y ^ z` in four dimensions leaves their geometric intersection along `y` unchanged. Their regressive product vanishes there, however, because both complements contain the fourth basis direction. Unlike the outer product, the regressive product therefore depends on the ambient dimension even though it requires no metric.

<a id="complementary-grades-and-the-unit-volume"></a>

## Appendix: complementary grades and the unit volume

Two grades are complementary when they add up to the dimension of the space. At complementary grades, the outer product `a ^ b` is a multiple of the chosen unit volume, and `a & b` gives the scalar coefficient of that multiple. In three dimensions, for instance, the coefficient of `x ^ y ^ z` in `(x ^ y) ^ v` is the `z` component of `v`. The regressive product `(x ^ y) & v` reads that component directly without lengths or angles.

Each basis blade pairs to one with its right complement and to zero with every other basis blade of that complementary grade. Pairing an element against every basis complement therefore recovers all of its coefficients, so complementary grades represent dual arguments directly. Because this readout requires no metric inverse, the pairing remains nondegenerate even in algebras where some basis vectors square to zero.

The outer product `I` of the ordered extrinsic basis vectors agrees with the intrinsic unit volume `antiscalar` in coefficients only. As a result, `I & a` matches `a` in every coefficient, and `a ^ b` carries coefficient `a & b` along `I` at complementary grades. Reflecting the basis reverses `I` while leaving `antiscalar` unchanged [[chapter](orientation.md#the-unoriented-sandwich)]. At complementary grades, pairing opposite orientations produces an ordinary scalar, whereas pairing like orientations produces a handed scalar [[chapter](orientation.md#orientation-across-products)].

## Appendix: linear transformations and the determinant

Holding a reference unit volume fixed introduces a determinant factor whenever a linear transformation acts on the underlying space. For example, doubling the scale along `y` with the reference volume `x ^ y ^ z` fixed doubles both `x ^ y` and `y ^ z`. Their regressive product `(x ^ y) & (y ^ z)` therefore quadruples while `y` itself only doubles.

A linear transformation extends to the algebra by acting on each factor of an outer product. With the reference volume fixed, transforming two elements before taking their regressive product gives the determinant times the transformed regressive product [[lean](../lean/Orientation.lean)]. An orientation bit carries a sign alone, so it absorbs this factor only for transformations with determinant plus or minus one, such as reflections [[chapter](orientation.md#orientation-across-products)].

<a id="joins-of-points-and-directions"></a>

## Appendix: joins of points and directions

A product that intersects two planes also joins two points when vectors represent plane equations. In plane-based projective three-space, a vector represents a plane by the four coefficients of its equation, including the constant term. Two independent equations specify the line where their planes meet, while three independent equations specify a point whose containing planes form a three-dimensional space of equations.

Two distinct points share a two-dimensional space of equations representing the planes containing both points. Intersecting those spaces of equations via the regressive product therefore gives the line joining the points, a projective duality Gunn develops in detail [[reference](#ref-2)]. Concrete join constructions, such as the line through two points and the plane through three, are worked out in the same algebra by Dorst and De Keninck [[reference](#ref-3)].

The prefix `Anti` counts grades down from the ambient dimension n. An antivector has grade n − 1, and the join of two antivectors has grade n − 2. Each additional point lowers the grade by one, so four points in projective three-space yield a scalar.

```python
edge = a & b                         # [] Antibivector-
winding = a & b & c                  # [] Antitrivector-
volume = a & b & c & d               # [] Scalar-
```

Joining three ordered corners gives a grade-one plane recording the triangle's winding, and four unit-weight points give six times the signed volume of their tetrahedron. By linearity, scaling any point scales the join by the same factor.

Joining a light source to an object point gives a ray whose meet with the ground plane locates the shadow [[notebook](../examples/geometry/projection/projection.ipynb)]. A distant source can be modelled by a weight-zero direction, so `point & direction` gives the line through the point along that direction.

<a id="a-plane-evaluated-at-a-point"></a>

## Appendix: a plane evaluated at a point

A plane equation evaluated at points of unit weight gives zero on the plane and opposite signs on its two sides. The choice of positive side gives the plane an extrinsic orientation, whereas the point carries its weight intrinsically. The plane and point have complementary grades, so their outer product is a multiple of the intrinsic unit volume `antiscalar`. The regressive product `plane & point` reads that scalar coefficient and evaluates the plane equation at the point.

```python
offset = plane & point                    # [] Scalar+
plane ^ point == offset * antiscalar      # [] Antiscalar-
```

Reflecting the plane and point together preserves `plane & point`, because `plane ^ point` and the intrinsic unit volume `antiscalar` transform alike. By contrast, a triangle's winding and a fourth point are both intrinsic, so their signed volume carries intrinsic orientation and reverses in a mirror [[notebook](../examples/orientation/normals/normals.ipynb)]. Because the unit volume is intrinsic, the regressive product of like orientations is intrinsic and that of opposite orientations is extrinsic [[chapter](orientation.md#orientation-across-products)].

In the Euclidean projective model, the ideal plane `w` supplies the constant term of a plane equation. Its pairing `w & point` equals one on a unit-weight point and zero on a direction. Even though both `w` and the unit volume square to zero, the pairing succeeds because reading a coefficient of the unit volume requires no inverse.

<a id="orientation-under-reflection"></a>

## Appendix: orientation under reflection

Under the standard reflection on exterior powers, joining two reflected points gives the negative of the reflected join, a sign difference that Dorst traces to projective duality [[reference](#ref-1)]. One way to account for this sign is to place intrinsic and extrinsic elements in separate geometric algebras for a space and its dual, the architecture Dorst develops [[reference](#ref-12)]. In that split architecture, the outer product meets planes in one algebra and joins points in the other, while constructive operations act on inputs of like orientation.

Tracking orientation inside one algebra [[chapter](orientation.md#appendix-representing-orientation)] replaces the separate algebra with an orientation-aware reflection rule and leaves the classical regressive product on coefficients unchanged [[chapter](orientation.md#an-orientation-aware-reflection)]. Because one multiplication table serves both orientations, the regressive product accepts inputs of either orientation and stays associative across mixed steps.

In `axis & (p & q) == (axis & p) & q`, an intrinsic join of two points regroups into a mixed-orientation contraction of an extrinsic line with an intrinsic point. The same mixed-orientation associativity likewise joins three extrinsic points step by step into an extrinsic plane.

<a id="kinetic-energy-and-power"></a>

## Appendix: kinetic energy and power

In projective rigid-body mechanics, pairing a body's velocity state with its momentum gives kinetic energy without a metric, as Gunn shows [[reference](#ref-2)]. The same calculation extends uniformly across Euclidean, elliptic and hyperbolic geometries in Gunn's Cayley–Klein treatment, where the metric enters only when relating motion to momentum [[reference](#ref-5)]. For a full rate of motion, half its pairing with momentum equals the kinetic energy, whereas Gunn's velocity state already includes the factor of one half.

At complementary grades, the outer product and the regressive product yield equivalent expressions for kinetic energy and power. For kinetic energy, Dorst and De Keninck note this equivalence while expressing a slight preference for the more familiar outer product [[reference](#ref-9)]. On a spinning wheel, for instance, the turning `rate` and applied `torque` have complementary grades, so `rate ^ torque` carries the supplied power as its coefficient along `antiscalar` [[notebook](../examples/orientation/spinning_wheel/spinning_wheel.ipynb)].

```python
power = rate & torque                          # [] Scalar+
rate ^ torque == power * antiscalar            # [] Antiscalar-
```

A `push` applied at a rim `position` generates the torque `position & push`, and associativity lets `rate` pair with `position` first.

```python
torque = position & push                       # [] Antibivector-
rate & torque == (rate & position) & push      # [] Scalar+
```

The resulting plane `rate & position` measures the power delivered by any push at that point. A radial push directed through the hub produces a radial line that meets `rate` at the hub, so its pairing with `rate` vanishes. A tangential push instead yields a line skew to `rate` and delivers nonzero power.

In this four-dimensional algebra, `rate` has grade two and `position` has grade three, so `rate ^ position` vanishes identically. Only the regressive product can therefore regroup onto `position` first.

## Appendix: voltage and mechanical power

For a stationary wire in spacetime, a spatial `step` along the wire sweeps out a patch `step & time` in the observer's `time` direction. Pairing a uniform electromagnetic `field` with one time unit of that patch gives the voltage along the step. An eddy-current brake example uses this pairing to measure the electric drive along edges in a conducting disc [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)].

```python
voltage = field & (step & time)                      # [] Scalar+
```

For a single charge stream `current = density * (time + velocity)`, dividing `force & current == 0` by `density` balances the temporal and spatial contributions of `force = -(field & current)`. Pairing `force` with `velocity` equals `field & (velocity & current)` and measures the mechanical power per unit volume delivered to the charges. Expanding `velocity & current` drops the vanishing term `velocity & velocity`.

```python
force & velocity == force & (-time)                         # [] Scalar+
force & velocity == density * (field & (velocity & time))   # [] Scalar+
```

Only the electric part of `field` acts on the remaining patch `velocity & time`. The electrical power supplied to the stream therefore equals the mechanical power delivered to the charges, while a magnetic field deflects charges without doing work.

## Appendix: exterior calculus and premetric electrodynamics

Exterior calculus distinguishes the evaluation of a form, its interior contraction with a vector and the exterior product of vectors [[reference](#ref-6)]. Evaluating a two-form on a pair of vectors gives a scalar, whereas supplying the first vector alone contracts the two-form into a one-form that then acts on the second. In an oriented geometric algebra, these are the two associative groupings of a single regressive product.

In spacetime algebra, the Lorentz force density is commonly written through the Minkowski metric inner product of the electromagnetic field and a vector current [[reference](#ref-10)]. Premetric electrodynamics avoids a metric in the force law by representing the current as a twisted three-form. Contracting the field with each auxiliary frame vector and wedging the result with the current then yields the components of the force density [[reference](#ref-11)].

With the current represented as an intrinsic antivector, `-(field & current)` gives the entire force density directly without a metric or an auxiliary frame. The spacetime metric or the properties of a material then enter independently through the constitutive law relating the field to its excitation [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)].

<a id="linear-maps-and-dual-pullbacks"></a>

## Appendix: linear maps and dual pullbacks

In spacetime electrodynamics, joining a variable displacement `step` with a fixed four-current defines a linear map from displacements to weighted patches. Naming the space of displacements by its type `Antivector` expresses this map directly as an extensor [[chapter](multiple_lenses.md#1-the-computer-science-lens)].

```python
sweep = Antivector & current                         # [] Antibivector- <- Antivector-
force = sweep.adjugate()(field)                      # [] Vector+
field & sweep(step) == force & step                  # [] Scalar+
```

The adjugate pulls the electromagnetic `field` acting on patches back to the Lorentz force density acting on displacements [[chapter](adjugate.md#definition-and-algebraic-properties)]. Each basis blade pairs to one with its right complement and to zero with every other blade of that grade, so complementary grades represent dual arguments directly. Evaluating a pulled-back element on a basis of inputs therefore recovers every one of its coefficients and fixes it uniquely, even when some basis vectors square to zero.

For complementary opposite-orientation pairings, placing the extrinsic factor first on both sides (`field` and `force` on the left here) keeps the defining adjugate identity free of dimension-dependent signs [[chapter](adjugate.md#definition-and-algebraic-properties)].

Applying the same construction in projective three-space to the join `p & Antivector` with a fixed point `p` pulls a measurement on lines back to a plane. Because the fixed point `p` already stands first in `p & q`, the adjugate applied to a line `axis` yields `axis & p` directly without a minus sign.

<a id="simplex-gradients"></a>

## Appendix: simplex gradients

The regressive product constructs a measurement that selects a single corner of a simplex. On a tetrahedron with corners `a`, `b`, `c` and `d` in projective three-space, the join `b & c & d` gives a plane vanishing at `b`, `c` and `d`. Dividing by its value at `a` scales that plane to read one at `a`.

```python
facet = b & c & d                           # [] Antitrivector-
gradient_a = facet / (facet & a)            # [] Vector+
```

Both the facet join `b & c & d` and its signed volume with `a` carry intrinsic orientation, so their quotient is an extrinsic plane. When all four corners have unit weight, pairing this simplex gradient with a displacement gives the difference between its values at the two endpoints [[chapter](ddga.md#the-gradient-of-a-simplex)].

<a id="edge-measurements"></a>

## Appendix: edge measurements

The outer product of two corner simplex gradients selects a single edge of a simplex [[appendix](#simplex-gradients)]. On a tetrahedron with corners `a`, `b`, `c` and `d`, `gradient_a` reads one at `a` and zero at `b`, while `gradient_b` reads zero at `a` and one at `b`. By the determinant identity, their pairing with the edge `a & b` equals one [[section](#partial-pairing-and-the-determinant)].

```python
(gradient_a ^ gradient_b) & (a & b) == 1    # [] Scalar+
```

Every other edge omits at least one of the two corners, so one of the two gradients reads zero at both endpoints and the determinant vanishes. The same outer product of corner gradients selects subsimplices of any degree [[chapter](ddga.md#higher-degrees)] [[lean](../lean/DeterminantPairing.lean)], as in a Whitney forms example [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)].

Finite element exterior calculus and discrete exterior calculus likewise separate the metric-free coboundary on a simplicial topology from the metric relating complementary degrees [references: [7](#ref-7), [8](#ref-8)]. Here selecting edges and higher-degree subsimplices needs only the corner readings, while a metric enters separately in applications such as the pullback of a material [[chapter](ddga.md#the-pullback-of-a-material)].

## Appendix: operations in `numga` examples

A survey of 252 example notebooks on 12 December 2026 found uses of the regressive product in 224 of them [[notebooks](../examples/README.md)]. Across the eight operations surveyed, it accounts for 2,788 of 5,739 occurrences, or nearly half. It is the most frequent operation outright in 147 notebooks and ties for first in 12 more. The table counts occurrences in code cells and the number of notebooks containing at least one occurrence, counting each line once. The estimate for the bare geometric product excludes scalar multiplication, sparse topology operators and rank-one dyads.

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
