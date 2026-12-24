# Extensors and tensors

This document examines where tensors and extensors [[chapter](multiple_lenses.md)] correspond and where that correspondence ends. Tensors and extensors share an isomorphism as vector spaces, yet the product structures native to each algebra differ. A tensor product keeps its factors independent and leaves geometric operations to be supplied separately. Extensors instead place multilinear maps inside geometric algebra, so the same products that act on geometric objects also construct maps between them.

That difference carries directly into the practicalities of working with both systems. In a tensor formulation, the mathematician supplies geometric operations and transformation rules alongside the tensor product. A coordinate-free tensor equation often still leaves the programmer to work out a coordinate representation before it can be evaluated. With extensors, the geometric expression that defines a map also carries its transformation rules and serves as its numerical implementation. A student learns the products of geometric algebra once and uses them both to calculate a single result and to construct the map across all inputs.

## From momentum to inertia

Rigid-body mechanics supplies a familiar example of the passage from a quantity to a map. Given a rate of motion, the positions and masses of the particles in a body determine its momentum. The linear map that gives the momentum for every possible rate of motion is the body's spatial inertia.

In plane-based projective geometric algebra a bivector combines the angular and linear velocity of a rigid body into a single rate of motion. The commutator of a point with that rate gives the point's velocity. The join [[chapter](regressive_product.md#joins-of-points-and-directions)] of the mass-weighted point with its velocity gives its contribution to the body's angular and linear momentum.

The rate is an extrinsic bivector and the momentum an intrinsic antibivector [[chapter](orientation.md#orientation)]. In three-dimensional projective geometry both have six independent components.

Summing the contributions at a particular `rate` gives the momentum of the body. Applying the same expression to `Bivector`, the space of all bivectors, constructs the inertia map itself.

```python
momentum = (masses * points).regressive(points.commutator(rate)).sum(axis=0)      # [] Antibivector-
inertia = (masses * points).regressive(points.commutator(Bivector)).sum(axis=0)   # [] Antibivector- <- Bivector+
```

Two parts bolted together, for instance, share a common rate of motion. Their momenta add for every possible rate, so their inertias can be added before the motion is known.

Adding the inertias requires both to be expressed in a common frame. A motor specifies the placement of each part. Its inverse carries a rate into the part's own frame, and the motor carries the resulting momentum back.

Once the inertia is available as a map, it can also be used in reverse. For a body with noncollinear point masses a linear solve recovers the rate from the momentum.

```python
moved = motor >> inertia(motor << Bivector)                                       # [] Antibivector- <- Bivector+
solution = inertia.solve(momentum)                                                # [] Bivector+
```

In an articulated robot [[notebook](../examples/mechanics/articulated/articulated.ipynb)], moving a joint changes the placement of several links. Each link keeps its own inertia, so the calculation in the common frame can reuse it at every step.

Four implementations of inertia agree on the result [[appendix](#appendix-rigid-body-implementations)]. Comparing them separates the operations that a mathematical language supplies from the conventions and coordinate bookkeeping a programmer must define specifically for rigid bodies.

The next three sections separate the roles of geometric algebra and extensors by varying this calculation one piece at a time. The first removes geometric algebra to show what must be supplied by hand when only tensor products and indexed arrays remain. The second keeps geometric algebra without extensors to see how far values and ordinary functions go before linear solving requires an explicit map. The third keeps geometric algebra and builds maps with ordinary tensor products to test what changes once a map's output enters further geometric operations.

## Products that stay inside the algebra

Geometric algebra already supplies much of the mechanics for a given motion. The commutator of a point with a rate returns a velocity in the same space as the difference of two points, so that velocity enters the join with the mass-weighted point directly.

The tensor product of two vectors retains all pairs of components, and each further factor adds another index. Forming a tensor product of a point and a rate still leaves the contraction that gives the velocity to be specified. A matrix can act directly on a point once the programmer has worked out how to represent the rate as a linear map.

The tensor algebra on a finite-dimensional vector space is the free associative algebra, where products obey no further relations and the degree grows without bound. Geometric algebra is the most general associative algebra on that space in which every vector has a specified scalar square, so its products close inside a finite-dimensional algebra.

The geometric product combines two vectors into a scalar and a bivector. Multiplying by another vector can bring the grade back down, since each repeated direction in an orthogonal basis contributes its metric square. Products of any length stay within the same finite-dimensional algebra. The same multiplication rules also allow a product of reflecting planes to act on points, rates and momenta alike [[appendix](#exterior-structure-in-arrays)].

A mechanical hinge isolates the contribution of geometry even more clearly [[appendix](#a-mechanical-hinge-as-a-second-test)]. In three dimensions a pivot and a unit direction specify the line of a hinge. The line has a direction along it, while the hinge turns around it. The choice of hand relating these two orientations [[chapter](orientation.md#a-line-in-a-mirror)] is represented by a unit scalar of intrinsic orientation, `flip`.

```python
axis = (direction & pivot) * flip                                                 # [] Bivector+
```

Changing the sign of `flip` reverses the motion about the hinge without moving its axis. In the plane the pivot alone locates the hinge and `pivot * flip` gives the turning rate.

In raw arrays the programmer supplies the same relation through a three-dimensional cross product or an oriented volume array. When written with index contractions, that volume array has four indices in space and three in the plane [[appendix](#a-mechanical-hinge-as-a-second-test)]. Geometric algebra supplies the products for either dimension. The entire hinge calculation, including the moment of a force about it, uses values alone.

## Maps in the same algebra

Keeping geometric algebra and removing extensors leaves the momentum calculation intact. An ordinary function can calculate the momentum for any given rate. A wrapper that transforms the input and output can even move the function with the body.

Recovering the rate from the momentum requires more information. A function's calling interface alone tells a solver neither that the function is linear nor which spaces it maps between. In the calculation with values alone [[appendix](#appendix-spatial-inertia-in-the-same-algebra-without-maps)], the programmer chooses six basis rates, evaluates the momentum of each and assembles a matrix. After the solve the six coefficients have to be turned back into a bivector.

In a matrix formulation [[appendix](#appendix-spatial-inertia-in-numpy-with-matrix-products)], a rate and a momentum each fit in a four-by-four matrix. The programmer specifies how to unpack six numbers into a rate and how to extract six numbers from a momentum.

Even moving those two matrices requires knowing which is which. Because a rate acts on points to produce velocities, a rigid motion transforms it by similarity, multiplying by the motion on the left and its inverse on the right. Momentum is built from pairs of transported points and velocities, so it transforms by congruence, taking the transpose on the right instead. A rotation about the origin conceals the difference because its inverse and transpose coincide, whereas a translation exposes it.

An index formulation [[appendix](#appendix-spatial-inertia-in-numpy-with-index-strings)] keeps all sixteen entries of an antisymmetric rate array. Because the ten independent symmetric components contribute nothing to the momentum, the flattened sixteen-by-sixteen system has rank six even when the body's inertia is invertible. Recovering the rate therefore requires either a pseudoinverse or an explicit restriction to six independent components, shifting that bookkeeping onto the programmer.

An inertia constructed as an extensor already specifies its input and output spaces. The linear solver [[chapter](geometric_linear_algebra.md)] can therefore choose bases, solve for the coefficients and return an element of the input space. The reduction to a matrix is written once for linear maps in general.

## Tensor products on top of geometric algebra

Once geometric algebra provides products between grades, a natural alternative to extensors is to keep those products and build maps using ordinary tensor products. In matrix and index formulations of inertia, for example, a body's mass distribution is often summarized by its second moment, a weighted sum of tensor products of each point with itself. The choice of how to represent such a tensor product matters as soon as the result enters a further geometric operation.

The tensor product of two points `p` and `q` retains both points as separate factors. A motor can move both factors together, yet computing the velocity of `p` or applying a plane to just one factor requires naming which factor it acts on.

Each point can instead be described by a linear map that evaluates planes at that point [[chapter](regressive_product.md#a-plane-evaluated-at-a-point)]. Using this description for both points gives a scalar-valued map of two planes. Using it for `q` alone leaves `p` on the output.

```python
pair = (Vector & p) * (Vector & q)                                                # [] Scalar+ <- (Vector+, Vector+)
dyad = p * (Vector & q)                                                           # [] Antivector- <- Vector+
```

The two arguments of `pair` are independent. Each plane measures the signed incidence of its point and the two readings multiply. In `dyad` the reading at `q` scales `p`, leaving a point directly available on the output.

Summing weighted dyads over all point masses, `(masses * points * (Vector & points)).sum(axis=0)`, builds the rigid body's second moment in this same single-output form, leaving a point output ready for the next operation.

Because `dyad` returns a point, that output enters further geometric products directly. Its commutator `dyad.commutator(rate)` applies a rate of motion to `p`, and a linear map `M` acts on `p` alone as `M(dyad)` without naming any factor. On `pair`, applying `M` to `p` alone instead pulls the first plane argument back through the adjugate [[chapter](adjugate.md)], as `pair(M.adjugate(), Vector)`.

Pairing the output of `dyad` with a first plane recovers `pair`. Conversely, the readings of all planes on a point determine the point, so `pair` determines `dyad` as well. The two maps carry exactly the same tensor coefficients [[appendix](#rewriting-between-extensors-and-tensors)].

The same choice arises for any number of factors. Keeping several factors on the output requires specifying which one enters the next operation. If all maps are written as scalar-valued functions, passing a point from one map to another requires a contraction over their arguments.

An extensor can take any number of arguments and returns a single element of the algebra. A point returned by one map can therefore enter a product or another map wherever a point is expected. Keeping one geometric output available for the next operation loses no expressiveness for multilinear maps between chosen finite-dimensional spaces.

For specified finite-dimensional real input and output spaces, duality makes the corresponding spaces of tensors and multilinear maps isomorphic [[appendix](#appendix-single-output-maps-and-finite-dimensional-duality)]. That vector-space isomorphism alone supplies neither the products of geometric algebra nor the distinction between intrinsic and extrinsic orientation under reflection. It also leaves out rotation laws such as those of spinors, which reverse sign under a full turn [[appendix](#appendix-spinors-and-the-limits-of-vector-space-isomorphism)].

On the mechanical hinge, the directed line along the pin and the turning rate around it occupy the same blades yet reflect oppositely in a mirror containing the line [[chapter](orientation.md#a-line-in-a-mirror)]. A tensor formulation can track both behaviours once reflection laws are specified. Distinguishing vectors from linear functions alone still gives both spaces the same law under an orthogonal reflection [[appendix](#appendix-vectors-covectors-and-orientation)].

## The two roles of an index

Indices serve two distinct purposes in these calculations. In the expression for a velocity they specify the contraction between a rate and a point. In an expression with several point arguments they also identify which point enters that contraction.

A numerical library can support either part of this calculation independently. Each row of the table specifies the available values and each column indicates whether the library also represents maps on them.

| | Values only | Values and maps |
| --- | --- | --- |
| Vectors only | vector algebra | arrays with matrix products or index strings |
| All grades | geometric algebra without maps | geometric algebra with maps |

Geometric algebra supplies the products between grades, so `point.commutator(rate)` determines the entire velocity calculation. Extensors let the same product act on the output of a map, with the arguments of that map still available. Removing either ingredient brings part of the index bookkeeping back into the model.

Contracting two axes of a single map can still require an explicit choice when more than one pairing is admissible. Where types and orientations leave only one valid pairing, `trace()` needs no further information. Where more than one pairing among a map's inputs and output is valid, as when lifting a single-electron operator onto a four-electron state, the programmer marks which arguments contract [[appendix](#appendix-explicit-contraction-in-a-trace)].

## Pedagogy

A student learning tensors encounters the same division between the geometric construction and its numerical implementation. An inertia, for instance, can be introduced as a linear map, calculated as an array and identified as a tensor by the way that array transforms. Understanding the map still leaves the student to work out how to represent it in a calculation.

Tensors are commonly introduced as coordinate arrays with transformation rules, as multilinear maps, or as elements of a tensor-product space. As Lim observes, "trying to be three things at once makes the notion difficult to understand" [[reference](#ref-1)]. Working directly in the quotient space of a tensor product quickly makes even an elementary problem cumbersome, as Gowers shows, whereas bilinear maps solve the same problem in a few lines [[reference](#ref-2)]. Meanwhile, the coordinate description remains familiar to anyone implementing array calculations [[appendix](#appendix-tensor-views-and-extensor-lenses)].

Those three definitions correspond to equivariance, multilinearity and separability [[reference](#ref-1)], all three of which appear directly in the rigid-body calculations.

Moving the inertia by `motor >> inertia(motor << Bivector)` gives the same map as building the inertia from the moved points, because the motion preserves the commutator and the join. The equivariance of the inertia thus follows from the expression that computes it.

The linearity of the inertia in its argument follows from the bilinearity of the commutator and the join. Both `(Vector & p) * (Vector & q)` and the individual mass terms of the second moment illustrate separability, since each factor depends on just one argument. Each property can be taught using the same constructions that a student uses to compute [[appendix](#appendix-tensor-views-and-extensor-lenses)].

The learning curve of geometric algebra has to be weighed against that of the systems it replaces. Across physics, students encounter nine distinct mathematical systems, which Hestenes describes in his Oersted Medal lecture as a "Babel of mathematical tongues" [[reference](#ref-3)]. Rigid-body mechanics stands out for its awkward combination of vector algebra and matrices, motivating geometric algebra as a basic system of computation.

Accounting tables that separate built-in operations from model-specific definitions [[appendix](#appendix-rigid-body-implementations)] can also be read as a syllabus. In the matrix calculation a student has to learn which six numbers represent a rate, which six represent a momentum and how each set transforms. Geometric algebra has conventions of its own, including the choice of orientation. Once learned, those conventions apply to every rate and momentum, including the arguments and results of maps.

General multilinear maps on multivectors have long appeared in advanced treatments of differential geometry and gravity [[appendix](#appendix-outermorphisms-and-extensors-in-geometric-algebra)]. They deserve a place alongside the products of geometric algebra from the outset. A student who understands `points.commutator(rate)` has already met the operation that builds the map `points.commutator(Bivector)`. The step from momentum to inertia requires no new definition of a tensor. How far this simplification extends across a full physics curriculum remains an open question.

## Conclusion

Tensors and extensors share an isomorphism as vector spaces, yet that linear correspondence leaves the products and transformation laws of geometry undetermined. Because an oriented geometric algebra supplies those operations directly, building maps inside the same algebra changes how physical laws are formulated, taught and computed. A geometric formulation can then serve directly as its numerical implementation and close the divide between coordinate-free mathematics and executable calculation.

The implementation comparisons isolate the mechanism behind that divide. The tensor product retains every pair of components and leaves the geometric operation on them to be supplied separately. Geometric algebra provides those operations, and extensors make them available on maps of any number of arguments. Array frameworks compute on indexed components, and finite-element languages stay scoped to variational weak forms. On that structural basis, it is no accident that more than a century of tensor calculus has produced no general numerical library acting directly on coordinate-free tensors across geometry and physics.

Placing general maps inside the algebra extends Hestenes's programme for a common mathematical language in physics. The products a student learns to express a physical law also explain how its operators transform and construct the maps needed to compute with it.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): partial application of geometric-algebra products, automatic transformation laws and multilinear maps.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation across dimensions and mirrors.
- [The regressive product](regressive_product.md): the metric-free complementary pairing that keeps dual spaces inside the algebra.
- [The adjugate](adjugate.md): the metric-free dual pullback of a linear map across the regressive pairing.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity.
- [Complementarity](complementarity.md): pairing complementary orientations across geometry, mechanics and physics.
- [Fields and field maps](fields.md): arrays of additive extensors summed over site axes and coupled across discrete topologies.
- [Geometric linear algebra](geometric_linear_algebra.md): geometric interpretations of linear solving, spectral decompositions, explicit metrics, traces, map equations and coupled block elimination.
- [Discrete differential geometric algebra](ddga.md): exterior and geometric calculus on a topology across every grade and arity.
- [Algebraic unification](frameworks.md): containment relationships across linear algebra, tensors, exterior forms and geometric algebra.

<a id="appendix-rigid-body-implementations"></a>

<a id="spatial-inertia-as-a-test"></a>

## Appendix: comparing rigid-body implementations

The comparison covers four implementations of spatial inertia and two of a mechanical hinge. The spatial inertia of a rigid body maps a rate of motion to a momentum. The five inertia tasks are to assemble the inertia from point masses, apply it to a rate, calculate kinetic energy, move the body and recover a rate from a momentum. The masses occupy noncollinear positions in three-dimensional space, so the momentum determines the rate uniquely.

In each implementation, the accounting table separates operations provided by the system from definitions supplied for the model. Matrix multiplication, for example, is available on any two compatible matrices, whereas the choice of which entries represent angular velocity belongs to the model.

## Appendix: spatial inertia in one algebra with maps

In plane-based projective geometric algebra a rigid motion has six independent rates, three for rotation and three for translation. The bivectors span this six-dimensional space, denoted by `Bivector`. The commutator of a point with `Bivector` gives its velocity as a function of the motion.

Joining each mass-weighted point with that velocity map and summing over the points gives the inertia. The calculation occurs in both articulated robot dynamics [[notebook](../examples/mechanics/articulated/articulated.ipynb)] and the vibration modes of a suspended plate [[notebook](../examples/mechanics/modes/modes.ipynb)].

```python
# Passing Bivector, the space of all bivectors, turns the momentum expression into a linear map over rates.
inertia = (masses * points).regressive(points.commutator(Bivector)).sum(axis=0)   # [] Antibivector- <- Bivector+
momentum = inertia(rate)                                                          # [] Antibivector-
energy = (rate & momentum) / 2                                                    # [] Scalar+
moved = motor >> inertia(motor << Bivector)                                       # [] Antibivector- <- Bivector+
solution = inertia.solve(momentum)                                                # [] Bivector+
```

The table records the operations and modelling choices needed for each task.

| Task | Operations of the system | Defined for the model |
| --- | --- | --- |
| Setup | none | the algebra, by its basis `w0 x+ y+ z+` |
| Assemble | scalar multiple, commutator, regressive product, sum, partial application on `Bivector` | none |
| Apply | application of a map | none |
| Energy | regressive product | none |
| Move | sandwich by a motor and by its reverse | none |
| Invert | `solve` on a map | none |

Once the modeller has chosen the algebra and specified the physical law, the solver has all the information it needs. It can reduce the map to a matrix using the bases of its input and output spaces [[chapter](geometric_linear_algebra.md)].

<a id="the-same-algebra-without-maps"></a>

## Appendix: spatial inertia in the same algebra without maps

A geometric algebra without extensors has the same values and products. For a particular rate the calculation of momentum and energy therefore stays the same.

```python
momentum = (masses * points).regressive(points.commutator(rate)).sum(axis=0)            # [] Antibivector-
energy = (rate & momentum) / 2                                                          # [] Scalar+
```

To solve for a rate using a matrix solver, the programmer can tabulate the momenta of six independent basis rates. Pairing each of those momenta with all six rates supplies the columns of the matrix. After the solve, the coefficients determine a linear combination of the basis rates.

```python
basis = stack((mv.yz, mv.zx, mv.xy, mv.xw, mv.yw, mv.zw))                               # [6] Bivector+
momenta = (masses * points).regressive(points.commutator(basis[:, None])).sum(axis=1)   # [6] Antibivector-
table = (basis[:, None] & momenta).to_array()                                           # [6, 6] numbers
coefficients = np.linalg.solve(table, (basis & momentum).to_array())                    # [6] numbers
solution = (coefficients * basis).sum(axis=0)                                           # [] Bivector+
```

| Task | Operations of the system | Defined for the model |
| --- | --- | --- |
| Setup | none | the algebra, a basis of rates |
| Assemble | commutator, regressive product, sum | the table of numbers |
| Apply | commutator, regressive product, sum | none |
| Energy | regressive product | none |
| Move | sandwich of the points | filling the table again |
| Invert | none | array solve, coefficients, reassembly |

The table records how each basis rate pairs with the momentum produced by every other basis rate. The choice of basis belongs to the surrounding code. Moving the points and rebuilding this table gives the inertia of the moved body. A function evaluating momentum can also be moved directly by transforming its input and output, but solving with it still requires a representation of the linear map.

<a id="numpy-with-matrix-products"></a>

## Appendix: spatial inertia in NumPy with matrix products

In a matrix calculation the mass distribution can be represented by its second moments in homogeneous coordinates. Each row of `coordinates` stores one point. The matrix `twist` represents the rate of motion and acts on a point written as a column to give its velocity. A second matrix, `motion`, places the body in space.

```python
second_moment = (masses * coordinates.T) @ coordinates           # [4, 4]  one row (x, y, z, 1) per point
momentum = twist @ second_moment - second_moment @ twist.T       # [4, 4]  antisymmetric
energy = np.trace(twist @ second_moment @ twist.T) / 2
moved = motion @ second_moment @ motion.T                        # [4, 4]
```

Four of the five tasks fit directly into matrix products and traces. The programmer specifies how each matrix represents its physical quantity. A rigid motion, for instance, acts on the second moment and the momentum by congruence and on the twist by similarity. Both transformations multiply on the left by the motion matrix, while on the right congruence uses its transpose and similarity uses its inverse.

The inverse problem requires the linear map from twists to momenta. In three dimensions a twist has three angular and three translational components. The function `hat` arranges them in a matrix, and `vee` extracts the six independent components of a momentum. Evaluating the momentum on the six basis twists then gives a square matrix for the solve.

```python
def hat(components):                                             # [6] -> [4, 4]
    wx, wy, wz, vx, vy, vz = components
    return np.array([[0, -wz, wy, vx], [wz, 0, -wx, vy], [-wy, wx, 0, vz], [0, 0, 0, 0]])

def vee(momentum):                                               # [4, 4] -> [6]
    return np.array([momentum[2, 1], momentum[0, 2], momentum[1, 0], momentum[0, 3], momentum[1, 3], momentum[2, 3]])

table = np.stack([vee(hat(e) @ second_moment - second_moment @ hat(e).T) for e in np.eye(6)], axis=1)   # [6, 6]
solution = hat(np.linalg.solve(table, vee(momentum)))            # [4, 4]
```

| Task | Operations of the system | Defined for the model |
| --- | --- | --- |
| Setup | none | homogeneous rows, the layout of a twist, the layout of a motion |
| Assemble | matrix product, transpose | none |
| Apply | matrix product, transpose | the layout of a momentum |
| Energy | matrix product, trace | none |
| Move | matrix product, transpose, inverse | the rule that fits each matrix |
| Invert | array solve | `hat`, `vee`, the table |

The functions `hat` and `vee` encode different conventions. The last row of a twist is zero, while the momentum is antisymmetric across all four coordinates. The resulting six-by-six matrix agrees with the table in the calculation with geometric values alone [[appendix](#appendix-spatial-inertia-in-the-same-algebra-without-maps)] up to the signs of the translational basis rates.

In matrix notation, with $H = \sum m\, p p^{\mathsf T}$ the matrix of second moments and $W$ the twist, the momentum is $\Gamma = W H - H W^{\mathsf T}$ and the kinetic energy is $\tfrac{1}{2} \operatorname{tr}(W H W^{\mathsf T})$. A rigid motion $g$ moves the three matrices as $g H g^{\mathsf T}$, $g W g^{-1}$ and $g\, \Gamma g^{\mathsf T}$.

<a id="numpy-with-index-strings"></a>

## Appendix: spatial inertia in NumPy with index strings

With index strings the inertia can be represented directly by an array with four indices. The first antisymmetric pair specifies a component of momentum and the second specifies a component of the rate.

Here the rate is represented by a full antisymmetric array whose first three rows match the matrix formulation's twist and whose last row follows by antisymmetry. The metric removes that last row when the rate acts on a point. Each `einsum` specifies the indices to retain and the indices to sum over.

```python
metric = np.diag([1.0, 1.0, 1.0, 0.0])                                                    # [4, 4]
second_moment = np.einsum('n,ni,nj->ij', masses, coordinates, coordinates)                # [4, 4]
inertia = np.einsum('ik,lj->ijkl', metric, second_moment) - np.einsum('il,jk->ijkl', second_moment, metric)
inertia = (inertia - inertia.transpose(0, 1, 3, 2)) / 2                                   # [4, 4, 4, 4]
momentum = np.einsum('ijkl,kl->ij', inertia, rate)                                        # [4, 4]
energy = np.einsum('ij,ij->', rate, momentum) / 4
moved = np.einsum('ia,jb,kc,ld,abcd->ijkl', motion, motion, motion, motion, inertia)      # [4, 4, 4, 4]
solution = (np.linalg.pinv(inertia.reshape(16, 16)) @ momentum.reshape(16)).reshape(4, 4) # [4, 4]
```

| Task | Operations of the system | Defined for the model |
| --- | --- | --- |
| Setup | none | homogeneous rows, the metric array, the layout of a rate |
| Assemble | `einsum`, transpose | antisymmetry, by differences of transposes |
| Apply | `einsum` | none |
| Energy | `einsum` | none |
| Move | `einsum` | none |
| Invert | pseudoinverse of a matrix | flattening to a matrix and back |

The antisymmetry of the output follows from the difference of the two products of the metric and second moment. Antisymmetrizing the input pair as well makes the inertia vanish on every symmetric array. The resulting sixteen-dimensional system has rank six, so a pseudoinverse is used to recover the rate. Each independent pair occurs twice in the energy contraction, accounting for the additional factor of one half.

In tensor index notation, with $G^{ik}$ the metric on planes, $A_{kl}$ the antisymmetric rate and $H^{ij}$ the second moments, the velocity of a point is $v^i = G^{ik} A_{kl}\, p^l$, the momentum is $M^{ij} = (G^{ik} H^{lj} - H^{il} G^{jk})\, A_{kl}$ and the kinetic energy is $\tfrac{1}{4} A_{ij} M^{ij}$.

<a id="a-mechanical-hinge-as-a-second-test"></a>

## Appendix: a mechanical hinge

A mechanical hinge tests the conversion between a line and a rate of turning about that line. In a door hinge, for example, a point on the pin and a unit direction along it specify the line. The three tasks here are to construct a unit rate of turning, find the resulting velocity of a point and measure the moment of an applied force about the hinge.

The join [[chapter](regressive_product.md)] of the direction and pivot gives an intrinsically oriented line. Multiplication by a unit scalar of intrinsic orientation converts it to an extrinsic rate on the same blades. The sign of this scalar specifies which sense of rotation corresponds to the given direction [[chapter](orientation.md)]. The construction of the rate occurs in articulated robot dynamics [[notebook](../examples/mechanics/articulated/articulated.ipynb)].

```python
flip = mv.antipseudoscalar([1.0])                                # [] Scalar-
axis = (direction & pivot) * flip                                # [] Bivector+
velocity = point.commutator(axis)                                # [] Antivector-
forque = point & force                                           # [] Antibivector-
moment = axis & forque                                           # [] Scalar+
```

| Task | Operations of the system | Defined for the model |
| --- | --- | --- |
| Setup | none | the algebra, the sign of the handedness |
| Rate | regressive product, product with the handed unit | none |
| Velocity | commutator | none |
| Moment | regressive product | none |

No map appears in these lines, so the algebra without extensors writes them the same way. In the plane a hinge is specified by its pivot alone, and the rate of turning about it is `pivot * flip`.

In homogeneous coordinates the line and the rate can both be represented by antisymmetric arrays. The line is formed from two points, while the rate acts on points. Converting between the two requires the oriented volume array. Its nonzero entries are the signs of the permutations of its indices.

```python
volume = np.zeros((4, 4, 4, 4))                                                           # [4, 4, 4, 4]
for permutation in itertools.permutations(range(4)):
    volume[permutation] = np.linalg.det(np.eye(4)[list(permutation)])
line = np.einsum('i,j->ij', direction, pivot) - np.einsum('i,j->ij', pivot, direction)    # [4, 4]
rate = np.einsum('klij,ij->kl', volume, line) / 2                                         # [4, 4]
velocity = metric @ rate @ point                                                          # [4]
forque = np.einsum('i,j->ij', force, point) - np.einsum('i,j->ij', point, force)          # [4, 4]
moment = np.einsum('kl,kl->', rate, forque) / 2
```

| Task | Operations of the system | Defined for the model |
| --- | --- | --- |
| Setup | none | homogeneous rows, the metric array, the volume array |
| Rate | `einsum` | antisymmetry, by differences |
| Velocity | matrix product | none |
| Moment | `einsum` | antisymmetry, by differences |

In projective three-space the volume array has four indices. In the projective plane it has three, and the rate of turning about the pivot is `np.einsum('lki,i->kl', volume, pivot)`. In the three-dimensional matrix formulation the chosen volume convention gives the angular velocity `-direction`. The translational part passed to `hat` is the cross product of the pivot position with that angular velocity, so the velocity at the pivot vanishes.

In tensor index notation the rate about a hinge in space is $A_{kl} = \tfrac{1}{2} \varepsilon_{klij} L^{ij}$ with $L^{ij} = d^i p^j - p^i d^j$, and in the plane it is $A_{kl} = \varepsilon_{lki}\, p^i$.

<a id="exterior-structure-in-arrays"></a>

## Appendix: exterior structure in arrays

In the two array calculations the modeller supplies the antisymmetry of the geometric objects. In the matrix calculation `hat` builds a skew rotation block and inserts a translation, while `vee` reads out the independent entries of an antisymmetric momentum. In the index calculation the corresponding information appears in differences of transposes.

Grade two is particularly convenient because an antisymmetric matrix suffices. For higher grades the direct antisymmetrization of a full array involves more terms. Three indices give six signed permutations and four indices give twenty-four.

In geometric algebra the multiplication table for an orthogonal basis incorporates these signs for every grade. Each swap of distinct basis vectors changes the sign, and each repeated vector contributes its metric square. A simple unit Euclidean bivector therefore squares to −1, while any basis blade containing the null direction w of projective geometry squares to zero.

Two basis bivectors sharing one non-null direction multiply to a bivector on the two remaining directions. Reversing the factors reverses the sign, so their commutator gives this same bivector. Two basis bivectors with no shared direction multiply to their outer product of grade four.

The regressive product [[chapter](regressive_product.md#the-outer-and-regressive-products)] uses the permutation signs when completing each blade to the unit volume. The intrinsic line of the hinge therefore already lies on the blades of the turning rate, leaving only the choice of hand.

## Appendix: explicit contraction in a trace

When a single map has several inputs and a non-scalar output, contracting two axes requires specifying which pair contracts whenever more than one pairing is admissible. In a four-site Hubbard ring example [[notebook](../examples/quantum/hubbard_ring/hubbard_ring.ipynb)], eight orthogonal vectors represent spin-up and spin-down orbitals, and a four-electron state is a grade-four element formed by wedging four occupied orbitals.

To lift a single-orbital operator `one_electron` onto the four-electron space, joining `Quadvector` with `Antivector` removes one occupied orbital at a time, and wedging with `one_electron` inserts its image with the fermion exchange sign.

The uncontracted map returns a four-electron state from three inputs: the single-orbital input of `one_electron`, the four-electron state, and the removed-orbital antivector. Two contractions are therefore admissible. Pairing the four-electron output with the four-electron input takes the trace over states, whereas pairing the single-orbital input with the complementary antivector input sums over removed orbitals.

```python
lifted = (one_electron ^ (Quadvector & Antivector)).trace(..., Quadvector, ...)   # [] Quadvector+ <- Quadvector+
```

The two ellipses select the first and third inputs to contract against each other, keeping `Quadvector` in the middle as the state argument of the lifted map. When types and orientations leave only one admissible pairing, `trace()` requires no positional markers.

<a id="appendix-finite-dimensional-equivalence-and-single-output-maps"></a>

<a id="rewriting-between-extensors-and-tensors"></a>

## Appendix: rewriting between extensors and tensors

The vector-space correspondence between extensors and tensors concerns multilinear maps on finite-dimensional real spaces. A tensor on a vector space can be viewed as a scalar-valued multilinear map of vectors and linear functions on vectors. An extensor takes elements of specified multivector spaces and returns an element of one specified multivector space, including a scalar as one case.

A point in plane-based projective geometry determines a linear function on planes. The value at each plane is its regressive pairing with the point. In the expressions that follow, `Vector` stands for the space of planes and `p`, `q` and `r` are points.

Multiplying two such functions with independent arguments retains every product of one coefficient from each point. Multiplying the points themselves by the geometric product would combine many of those coefficients. Each further independent scalar function supplies another factor in the tensor product.

```python
# On scalar-valued readouts, multiplication is associative and unconstrained, matching the tensor product directly.
pair = (Vector & p) * (Vector & q)                                                # [] Scalar+ <- (Vector+, Vector+)
triple = (Vector & p) * (Vector & q) * (Vector & r)                               # [] Scalar+ <- (Vector+, Vector+, Vector+)
# Keeping the first point on the output expresses the same tensor as a linear map.
dyad = p * (Vector & q)                                                           # [] Antivector- <- Vector+
```

For a basis of planes the values of `pair` on all ordered pairs of basis elements give the entire coefficient array. Products of this kind span all bilinear maps to scalars. The same argument applies to any number of inputs and any homogeneous grades, using a complementary basis for each input. Multiplying by output elements and adding the terms gives every multilinear map to the chosen output space [[chapter](multiple_lenses.md#3-the-mathematical-lens)].

Reading out coefficients when grades are mixed requires combining the outer and regressive products [[appendix](#appendix-mixed-grade-coefficient-extraction)]. Expressing maps with several output factors as single-output extensors uses finite-dimensional duality [[appendix](#appendix-single-output-maps-and-finite-dimensional-duality)].

A crystal's elastic stiffness [[notebook](../examples/mechanics/crystal_waves/crystal_waves.ipynb)], for instance, takes a face, a displacement and a wavevector to the traction on that face. In the dilation term `Vector * (Antivector & Vector)` the pairing of the displacement and wavevector gives a scalar that multiplies the face plane.

In the other direction, a multivector of grade k shares its component space with an antisymmetric tensor of order k. The products used to build extensors can be expressed using tensor products, permutations and contractions with the metric or the volume element and its dual [[appendix](#appendix-symmetry-antisymmetry-and-metric-maps)]. A choice of basis then gives a tensor representation of the whole map. Whenever that rewriting collapses higher-grade components to single indices through a volume or Levi-Civita convention, mirror signs and volume scaling still require separate rules [[appendix](#appendix-vectors-covectors-and-orientation)].

In algebraic notation, this reverse rewriting uses $\Lambda^k V \subset V^{\otimes k}$ together with the Clifford quotient $\mathrm{Cl}(V, Q) = T(V) / \langle v \otimes v - Q(v) \rangle$.

## Appendix: mixed-grade coefficient extraction

Homogeneous grades allow every coefficient to be read directly by regressive pairings with complementary basis blades [[appendix](#rewriting-between-extensors-and-tensors)]. When an input combines several grades, a regressive product alone can leave higher grades alongside the desired coefficient.

On a line with basis vector `x`, for instance, the regressive product of `a + b * x` with `1` gives `b`, while the regressive product with `x` returns the whole input `a + b * x`. Over the reals, no combination of sums and regressive products with constant multivectors isolates `a` for every input [[lean](../lean/MixedGrades.lean)]. Subtracting `b * x` works only by introducing a second operation to multiply `x` by the computed scalar `b`.

Combining the outer and regressive products reads each coefficient directly in any dimension [[lean](../lean/Completeness.lean)]. On the line, wedging `a + b * x` with `x` eliminates `b * x` because `x ^ x` vanishes, leaving `a * x`, whose regressive product with `1` gives `a`. More generally, wedging a multivector with the signed right complement of a basis blade sends only that blade to the unit volume. Taking the regressive product with `1` then reads off the coefficient of the volume and discards every lower grade.

<a id="why-extensors-keep-one-output-space"></a>

<a id="the-single-output-and-multi-output-isomorphism"></a>

## Appendix: single-output maps and finite-dimensional duality

The tensor product of two three-dimensional vector spaces has dimension nine. In the geometric algebra of Euclidean three-space the geometric product of two vectors has just four possible components, one scalar and three bivector components. Even the entire geometric algebra has only eight basis blades. An unrestricted tensor product of two vectors therefore cannot be stored linearly as a single multivector in that algebra. In any Euclidean space of two or more dimensions, two perpendicular unit vectors have identical geometric squares yet distinct tensor squares, so the geometric product collapses the symmetric traceless part.

Keeping two output factors side by side solves the storage problem, yet applying a plane or a linear map to just one of the factors requires naming which factor it acts on. Moving every output to a complementary input gives a scalar-valued map that handles any number of tensor factors. Feeding the output of one point transformation into another, however, then requires contracting the two maps over the intermediate point and its dual.

Keeping one point on the output instead permits ordinary substitution. In `p * (Vector & q)` the argument is a plane and the result is a point, available to the next map on points. In `(Vector & p) * (Vector & q)` the two planes are independent arguments. Their order matters even though the two scalar readings commute, because exchanging the planes generally changes which reading is taken at each point.

A finite-dimensional vector is determined by the values of all linear functions on it. Consequently an output can be represented by an extra argument ranging over those linear functions [[lean](../lean/TensorOutputs.lean)]. Applying this construction to all output factors gives a scalar-valued map, and applying it to all but one gives a map into the remaining factor.

Differential geometry uses the same identification when a tensor of type (p, q) is defined as a scalar-valued map of p linear functions on vectors and q vectors. The complementary spaces in an oriented geometric algebra realize those dual arguments through the regressive pairing [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)].

In categorical language, a multilinear operation with one output is a morphism in a multicategory, whereas a polycategory allows several outputs as well. Over finite-dimensional vector spaces, duality lets any map returning a tensor product of output spaces be expressed with a single output.

When linear maps `M` and `N` transform the two points in `pair` and `dyad` independently, each map acts directly on a point kept on the output. When that point is represented by a linear function on planes, the adjugate [[chapter](adjugate.md)] acts on its plane argument [[lean](../lean/TensorOutputs.lean)].

```python
# Linear maps act directly on the output factor and through their adjugate on complementary input factors.
transformed_pair = pair(M.adjugate(), N.adjugate())    # [] Scalar+ <- (Vector+, Vector+)
transformed_dyad = M(dyad(N.adjugate()))               # [] Antivector- <- Vector+
```

In the notation of multilinear algebra, the canonical finite-dimensional duality and currying isomorphisms give

$$
\begin{aligned}
&\operatorname{Hom}(V_1 \otimes \dots \otimes V_q,\, W_1 \otimes \dots \otimes W_p) \\
&\quad\cong \operatorname{Mult}(W_1^*, \dots, W_p^*, V_1, \dots, V_q;\, \mathbb{R}) \\
&\quad\cong \operatorname{Mult}(W_2^*, \dots, W_p^*, V_1, \dots, V_q;\, W_1).
\end{aligned}
$$

In particular, the identification sends $p \otimes q$ to $(\alpha, \beta) \mapsto \alpha(p)\beta(q)$ (written `(Vector & p) * (Vector & q)`) or to $\beta \mapsto p\,\beta(q)$ (written `p * (Vector & q)`).

## Appendix: vectors, covectors and orientation

Tensor calculus separates vectors from covectors, and tracks mirror signs and volume scaling through pseudotensors and tensor densities. In an oriented plane-based algebra, grade and intrinsic or extrinsic orientation are separate distinctions that give four transformation laws. The table lists them in matrix notation for an invertible linear map M with determinant d. Its grade columns stay distinct for dimension n at least three, and opposite corners pair invariantly.

| Orientation | Grade n − 1 | Grade 1 |
| --- | --- | --- |
| Intrinsic | displacement or point (vector), $M$ | oriented facet, $dM^{-\mathsf T}$ |
| Extrinsic | meet of n − 1 planes, $M/d$ | cutting plane (covector), $M^{-\mathsf T}$ |

A volume-preserving shear separates the two columns, while an orthogonal reflection separates the two rows. Parallel to a cutting plane, that shear tilts every crossing displacement while keeping its height across the plane unchanged. The cutting plane stays fixed, whereas carrying its normal forward like a displacement tilts that normal and alters the height readings. An orthogonal reflection across that plane fixes an in-plane triangle's corners and intrinsic winding, yet swaps its two sides and reverses its extrinsic orientation [[chapter](orientation.md#orientation)]. Because displacements and cutting planes share one reflection law under the metric, separating vectors from covectors cannot distinguish those mirror behaviours.

Doubling every length in three dimensions quadruples the triangle's area. To keep its original reading on a doubled displacement, the cutting plane must halve its reading per unit step. Those scalings differ by a factor of eight, matching the volume change d. Dividing an intrinsic facet by a signed volume removes both that volume factor and the mirror sign, leaving a cutting plane at the same grade [[chapter](ddga.md#appendix-simplex-gradients-by-linear-solve-and-projective-quotient)]. One oriented algebra thus supplies all four laws without separate dual spaces or single-index pseudotensor and density rules.

## Appendix: symmetry, antisymmetry and metric maps

In tensor calculus, symmetry and antisymmetry appear as parallel index-exchange rules, the Levi-Civita symbol encodes alternating contractions, and a metric raises or lowers indices. In an oriented geometric algebra, those roles belong to separate mechanisms. Antisymmetry among the factors of a single element is built into the algebra as grade, so swapping two vectors reverses the bivector they span. The alternating permutation signs recorded by the Levi-Civita symbol are supplied directly by the outer and regressive products [[chapter](regressive_product.md#the-outer-and-regressive-products)].

Symmetry across separate inputs belongs instead to the map itself. Exchanging the two rate arguments in a rigid body's inertia pairing gives the same scalar reading, so `inertia` equals its own adjugate (`inertia.adjugate() == inertia`) [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)]. A metric is likewise a symmetric duality map from displacements to linear measurements. Lowering an index applies that metric map explicitly, and raising an index applies its inverse whenever the metric is nondegenerate [[chapter](complementarity.md#metric-independence)].

Riemann curvature shows both mechanisms working together. In tensor notation it carries four indices, antisymmetric within each pair and symmetric under exchanging the two pairs. In geometric algebra, each antisymmetric pair of displacements is already a single oriented area patch rather than two vector indices. Curvature is then a self-adjugate linear map from oriented area patches to complementary bivector measurements. Composing it with the inverse metric induced on bivectors yields a metric-self-adjoint map from bivectors to bivectors [[chapter](adjugate.md#other-map-reversals)].

## Appendix: spinors and the limits of vector-space isomorphism

The vector-space correspondence between tensors and extensors can seem to contradict the familiar rule that spinors are not tensors. Finite-dimensional duality identifies spaces of tensors and multilinear maps as real vector spaces once the underlying spaces are chosen, preserving addition and real scaling. The real plane and the complex numbers match in the same way, yet that linear match carries no multiplication and leaves complex multiplication to be supplied separately.

Tensor powers built from displacements and linear measurements inherit their rotation law from how rotations act on displacements. A full turn fixes every displacement and every linear measurement, so by multilinearity it leaves every tensor built from them unchanged. A spinor instead reverses sign after a full turn, so those tensor powers cannot generate a spinor representation. A tensor formulation must therefore supply a separate spin representation alongside its tensors before multilinear duality can describe maps on spinors.

In geometric algebra, multiplying two unit reflecting planes builds a rotor inside the same algebra. Continuously turning one plane through a half-turn generates a full spatial rotation while negating that rotor. In Euclidean three-space, a displacement or plane `x` rotates two-sidedly as `rotor >> x`, so negating the rotor leaves `x` fixed. An even-grade spinor `psi` instead transforms one-sidedly as `rotor * psi` [[chapter](phase_and_rotation.md)] and reverses sign after the same full turn. Because rotors and spinors share the algebra with vectors and bivectors, extensors on spinors are built directly from the same products.

## Appendix: tensor views and extensor lenses

Expositions of tensors commonly distinguish three approaches: starting from coordinate arrays and transformation rules, from multilinear maps, or from tensor products, as laid out by Lim [[reference](#ref-1)] and sudgylacmoe [[reference](#ref-4)]. Modern algebra and geometry textbooks tend to favour the coordinate-free definitions, and several standard references for the abstract treatments are aimed at specialists, as Lim notes [[reference](#ref-1)]. The three extensor perspectives [[chapter](multiple_lenses.md)] start instead with partial application, geometric transformations and multilinear maps.

The two accounts overlap in their treatment of multilinear maps. The table compares the role of each perspective in the two introductions.

| Perspective | Tensor view [references: [1](#ref-1), [4](#ref-4)] | Extensor lens | Contrast |
| --- | --- | --- | --- |
| Coordinate arrays and indices | computational | hidden by the library | exposed in tensor practice, abstracted away in extensor code |
| Multilinear maps | functional | mathematical | the same finite-dimensional maps |
| Partial application | none | computer science | expression-level map building, beside the functional view |
| Free algebras and quotients | abstract | optional | categorical account exists, omitted in practice |
| Elements, grades and versors | none | geometric | metric products and versors absent from a bare vector space |

In the computational view of tensors, an array of coordinates is the starting point for the calculation. The examples of spatial inertia [[appendix](#appendix-rigid-body-implementations)] show how indices enter both the expression for a physical law and its transformation. The computer science perspective on extensors concerns how a program constructs a map by partial application. The numerical arrays still exist, but their layout is internal to the library.

The last two rows have different implications. An introduction to extensors can postpone the abstract account of duality [[appendix](#appendix-single-output-maps-and-finite-dimensional-duality)] while using the products of geometric algebra directly. Starting from a bare vector space leaves the geometric structure to be supplied. The tensor product alone, for example, provides neither a metric nor a product of reflecting planes acting on the objects being reflected.

## Appendix: outermorphisms and extensors in geometric algebra

A linear map on vectors extends uniquely to an *outermorphism* by preserving the outer product, sending the plane spanned by two vectors to the outer product of their images. The action on vectors thus determines the action on every grade.

The choice of starting point matters even for elementary mechanics. An outermorphism preserves grade and its action on bivectors is fixed by its action on vectors. A physical law such as the relation between the rate of motion and the momentum specifies an action on bivectors directly. In general that action need not come from any transformation of vectors. Other examples, such as a boundary operator that lowers grade or a bilinear map measuring kinetic energy, fall outside the construction altogether.

Even addition distinguishes the two kinds of map. Adding two copies of the identity doubles every bivector. Adding their actions on vectors first and then extending by the outer product multiplies each bivector by four, since both factors have doubled. Extension by outer products is nonlinear in the vector map [[reference](#ref-8)].

Inertia has precisely the additivity that a general linear map provides. Combining two mass distributions adds their actions on every rate of motion. Starting with extensors makes this elementary construction available from the outset and leaves outermorphisms their particular role in transporting blades.

In the geometric algebra literature, developing linear algebra around outermorphisms makes the determinant and its multiplication law immediate from the action on the top grade, as Hestenes shows in *The Design of Linear Algebra and Geometry* [[reference](#ref-5)]. The same framework gives access to invariant subspaces through eigenblades and to inverses through the metric adjoint and duality. Isolating outermorphisms from the more general calculus of *Clifford Algebra to Geometric Calculus* is an explicit design choice there.

The same emphasis on vector maps carries over into introductions to geometric algebra. Extending a transformation of vectors to subspaces by the outer product is the standard route in Dorst, Fontijne and Mann, who also note that applications return to classical linear algebra wherever numerical tools for geometric algebra are missing [[reference](#ref-6)].

Textbook introductions can present geometric algebra as subsuming both exterior and tensor algebra while still confining their linear-transformation chapters to vector maps and outermorphisms, as in Macdonald's *Linear and Geometric Algebra* [[reference](#ref-7)]. Much of that linear algebra is arranged to be taught independently of geometric algebra, and the index contains no entry for tensors, extensors or general multilinear maps.

A more general treatment appears in the literature on differential geometry, where extensors are defined on sums of homogeneous multivector spaces so that they encompass both linear operators and covariant tensors, as in Fernández, Moya and Rodrigues Jr. [[reference](#ref-8)]. That construction proceeds through reciprocal frames and basis expansions as part of a series on covariant differentiation.

## References

1. <a id="ref-1"></a>[*Tensors in computations*](https://arxiv.org/abs/2106.08090) (Lek-Heng Lim, *Acta Numerica*, Vol. 30, pp. 555–764, 2021; `arXiv:2106.08090`).
2. <a id="ref-2"></a>[*How to lose your fear of tensor products*](https://www.dpmms.cam.ac.uk/~wtg10/tensors3.html) (Timothy Gowers, University of Cambridge).
3. <a id="ref-3"></a>[*Oersted Medal Lecture 2002: Reforming the Mathematical Language of Physics*](https://davidhestenes.net/geocalc/pdf/OerstedMedalLecture.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, No. 2, pp. 104–121, 2003).
4. <a id="ref-4"></a>[*Tensors are TOO intuitive*](https://www.youtube.com/watch?v=NOb8dCMP0Ys) (sudgylacmoe, YouTube, 2026).
5. <a id="ref-5"></a>[*The Design of Linear Algebra and Geometry*](https://davidhestenes.net/geocalc/pdf/DLAandG.pdf) (David Hestenes, *Acta Applicandae Mathematicae*, Vol. 23, pp. 65–93, 1991).
6. <a id="ref-6"></a>[*Geometric Algebra for Computer Science: An Object-Oriented Approach to Geometry*](https://geometricalgebra.org/downloads/ga4cs_chapter1.pdf) (Leo Dorst, Daniel Fontijne and Stephen Mann, Morgan Kaufmann, 2007; open Chapter 1).
7. <a id="ref-7"></a>[*Linear and Geometric Algebra*](https://faculty.luther.edu/~macdonal/laga/LAGA%20Intro.pdf) (Alan Macdonald, 2010; open Preface, Table of Contents and Index from the July 2026 printing).
8. <a id="ref-8"></a>[*Extensors*](https://arxiv.org/pdf/math-ph/0212046) (Virginia V. Fernández, Antonio M. Moya and Waldyr A. Rodrigues Jr., *Advances in Applied Clifford Algebras*, Vol. 11(S3), pp. 23–40, 2001; `arXiv:math-ph/0212046`).
