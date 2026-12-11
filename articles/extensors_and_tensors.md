# Extensors and tensors

This document compares [extensors](multiple_lenses.md), the multilinear maps between subspaces of an oriented geometric algebra, with tensors over finite-dimensional real spaces. In finite dimensions a mathematical isomorphism connects the two, yet in practice they diverge sharply across both software and pedagogy.

Numerical tensor code exposes coordinate arrays, index strings and hand-written conventions across geometry and physics, whereas an extensor library keeps models coordinate-free from end to end. In teaching, tensors remain split among competing definitions that separate how they are computed from how they are explained, while extensors reuse geometric algebra directly without introducing a second formalism. Neither divide is accidental; both follow from what each formalism takes as its foundation. Tensor algebra begins from vectors without geometric multiplication, keeping coordinate conventions and index bookkeeping in the working language. Geometric algebra supplies the geometric products directly, and extensors extend that algebra to multilinear maps.

## Products that stay inside the algebra

Tensor algebra starts from a bare vector space with no multiplication on its geometric elements. Square matrices do compose and exponentiate, yet that product belongs to external linear maps on vectors, not to the geometric objects themselves, and the tensor product does not implement rotations or reflections on its own values. Multiplying two vectors through the tensor product leaves the space for a higher rank, and repeating it climbs upward indefinitely without closing back onto lower ranks. Transformations therefore act externally factor by factor on each tensor power, and mixed-rank sums carry no group action inside the algebra.

An oriented geometric algebra builds one closed product from its basis and metric. Multiplying two vectors leaves grade one in geometric algebra too, yet the result stays inside the same finite graded algebra, immediately available to the next product ([Exterior structure in arrays](#exterior-structure-in-arrays)). Shared orthogonal directions collapse back down in grade, so mixed-grade elements such as rotors and motors close under multiplication and transform every object in the algebra, while [intrinsic and extrinsic orientation](orientation.md) and [the regressive product](regressive_product.md) supply metric-free joins and pairings on values alone.

Rigid-body mechanics shows how much work those products do before any map enters. In plane-based projective geometric algebra, a point is modelled as an intrinsic antivector, a rate of rigid motion as a bivector combining angular and linear velocity, and a momentum as an intrinsic antibivector combining angular and linear momentum. The commutator of a point with a concrete `rate` gives its velocity, and the regressive product of a mass-weighted point with that velocity gives its momentum. A mechanical hinge, such as a door hinge or robot joint turning about a fixed axis, is specified by a pivot point and an axis direction. Joining them gives an intrinsic line, and multiplying by the unit scalar of intrinsic orientation `flip` gives the extrinsic rate of unit turning:

```python
momentum = (masses * points).regressive(points.commutator(rate)).sum(axis=0)  # [] Antibivector-
# Multiplying an intrinsic hinge line by the handed unit scalar flips it to an extrinsic turning rate.
axis = (direction & pivot) * flip                                             # [] Bivector+
```

The hinge expression isolates an elementary physical distinction that orientation captures directly. The geometric line occupied by a joint and the choice of which way to turn about it are separate pieces of information, so negating `flip` keeps the pivot line fixed while reversing every point's velocity. The momentum expression names no dimension and runs unchanged in the plane and in space ([articulated robot dynamics](../examples/mechanics/articulated/articulated.ipynb), [normal modes](../examples/mechanics/modes/modes.ipynb)). In the plane, a hinge simplifies to a pivot point alone without an axis direction (`pivot * flip`), while the handedness step stays unchanged.

Dropping geometric algebra exposes what those products were supplying ([worked rigid-body implementations](#appendix-rigid-body-implementations)). In raw arrays, turning a [mechanical hinge](#a-mechanical-hinge-as-a-second-test) into a turning rate forces the author to supply that bridge by hand, either through a three-dimensional cross-product convention or through a dimension-dependent volume array built over permutations. On rigid-body spatial inertia, which maps a body's rate of motion to its momentum, the same missing antisymmetric structure forces separate matrix transformation rules and packing routines, or manual antisymmetrization across redundant components in index strings. Even then, grade two is the mildest test because an antisymmetric matrix can still represent it; higher grades demand rapidly growing permutation sums ([Exterior structure in arrays](#exterior-structure-in-arrays)).

Those algebraic operations are unavoidable across physics. The exterior product appears whenever a field is differentiated, and the geometric product enters directly in fundamental physical laws, including [discrete geometric waves](discrete_geometric_waves.md), electromagnetism, curved spacetimes and quantum mechanics. Omitting those products at the foundation leaves physical models layering separate external machinery (such as differential-forms frameworks, Hodge stars, antisymmetrized curvature arrays and auxiliary spinor algebras) beside the tensor core. An oriented geometric algebra with extensors keeps such constructions, including exterior calculus ([Discrete differential geometric algebra](ddga.md)), constitutive maps, curvature and spinors, inside one finite algebra.

## Maps in the same algebra

A closed graded algebra alone suffices for problems that involve values and no linear operators, such as computing the turning rate, point velocities and joint moment of a [mechanical hinge](#a-mechanical-hinge-as-a-second-test). A values-only algebra stops short as soon as a model needs a linear map itself as a first-class object. On the spatial inertia of a rigid body, evaluating `momentum` for one concrete `rate` is still a single line, and an ordinary function wrapper can still evaluate a moved momentum by sandwiching its input and output with a motor. What an opaque function cannot tell the algebra is that it is linear, which subspaces it maps between, or how to invert it ([The same algebra without maps](#the-same-algebra-without-maps)). Recovering a rate from a momentum then forces choosing a basis of rates by hand, tabulating their momenta into an untyped coordinate array, solving that array in NumPy and reassembling the resulting bivector from its coefficients.

Replacing the lowercase concrete `rate` with `Rate`, the space of all bivectors, turns that exact momentum expression into the inertia map itself, ready to be moved by a motor or inverted directly:

```python
momentum = (masses * points).regressive(points.commutator(rate)).sum(axis=0)  # [] Antibivector-
inertia = (masses * points).regressive(points.commutator(Rate)).sum(axis=0)   # [] Antibivector- <- Bivector+
moved = motor >> inertia(motor << Rate)                                       # [] Antibivector- <- Bivector+
solution = inertia.solve(momentum)                                            # [] Bivector+
```

The modeller supplies the physical law and chooses the algebra, with no custom array layout, conversion routine or transport rule added for inertia. Because the inertia remains a typed map inside the algebra, a motor moves it directly without a separate transport convention, and `solve` returns a bivector rate directly instead of an untyped array of coefficients ([Geometric linear algebra](geometric_linear_algebra.md)).

## Tensor products on top of geometric algebra

Geometric algebra itself supplies the products, orientation and versors in the inertia and hinge expressions, so classical tensors could in principle serve as the map layer on top of geometric algebra. Keeping geometric-algebra operations unambiguous without indices, however, rules out both multi-output tensor products and scalar-only functionals ([why extensors keep one output space](#why-extensors-keep-one-output-space)). Multi-output tensor products require an index whenever a geometric product targets one factor, while scalar-only functionals pass no geometric element directly into the next operation.

Requiring every map to return strictly one output space inside the algebra avoids both obstacles. All other factors enter as typed inputs drawn from specific subspaces, with the regressive product supplying complementary pairings in place of an external dual space, and maps are built by partial application of the algebra's products. Extensors take no credit for inventing geometric algebra; they are the multilinear-map layer that keeps every map's output inside the algebra.

A model that requires every independent outer-product coefficient of two elements `p` and `q` still has a direct construction inside the algebra. Because every subspace has a complementary subspace paired into a scalar by the regressive product, multiplying two independent scalar readouts constructs that exact outer product directly, while leaving the first factor unpaired keeps a point available on the single output for the next geometric operation:

```python
pair = (Plane & p) * (Plane & q)                       # [] Scalar+ <- (Vector+, Vector+)
dyad = p * (Plane & q)                                 # [] Antivector- <- Vector+
```

Both lines recover the exact outer-product coefficients of `p` and `q` ([Rewriting between extensors and tensors](#rewriting-between-extensors-and-tensors)). Supplying `dyad` with a plane measures that plane's signed incidence against `q` and scales `p` by the result, returning a point that further geometric products act on directly. Supplying `pair` with two planes measures both incidences and ends in a scalar. Both carry the same coefficients and differ only in whether one factor remains on the output for the next geometric operation. Keeping strictly one output space loses no finite-dimensional reach, because [finite-dimensional duality](#the-single-output-and-multi-output-isomorphism) moves extra outputs into complementary inputs, just as differential geometry defines mixed tensors functionally as single-output scalar maps.

Seen from the array side, an index plays two distinct roles. It selects which contraction joins two multi-index objects, and it tracks which axis belongs to which argument of a map. Named products of the algebra absorb the first role, while typed argument spaces and single-output maps absorb the second.

Each cell of the table names a system with the row's values and the column's objects.

| | Values only | Values and maps |
| --- | --- | --- |
| Vectors only | vector algebra | arrays with matrix products or index strings |
| All grades | geometric algebra without maps | geometric algebra with maps |

With all grades and no maps, the second role of an index returns as a coordinate table over a hand-picked basis. With maps on vectors only, the first role returns as index strings, or as hand-made layouts when operations are restricted to matrices. Removing indices from user code requires both closed graded products to absorb contractions and single-output maps inside the algebra to absorb axis tracking.

When a map admits only one matching contraction by type and orientation, `.trace()` or `.contract()` binds it without arguments. When several pairings are valid on the same map, positional arguments keep each remaining input's type in place and mark the paired inputs with `...`. In a [Hubbard ring](../examples/quantum/hubbard_ring/hubbard_ring.ipynb) example, a one-electron operator is extended to four electrons by one such contraction:

```python
lifted = (one_electron ^ (State & Complement)).trace(..., State, ...)  # [] 4-vector+ <- 4-vector+
```

## Pedagogy

The same structural choices explain the persistent friction in how tensors are taught. Across physics and mathematics, tensor pedagogy is split among three competing definitions, as coordinate arrays with transformation rules, as multilinear maps, or as elements of a tensor-product space. Lim's survey of tensors in computational mathematics [[1]](#references) notes that the concept tries to capture equivariance, multilinearity and separability simultaneously, observing that "trying to be three things at once makes the notion difficult to understand." The survey calls the oldest transformation-rule definition an awkward historical attempt to define a map through its change-of-basis theorem, and notes that modern textbooks in algebra and geometry largely drop it for the two coordinate-free definitions. Even so, it observes that standard references for those modern treatments are written more for specialists than beginners. On the algebraic side, Gowers [[2]](#references) opens an exposition of tensor products by telling the reader that most people who have just met the definition found it difficult to understand, and then steers learners away from working directly with the quotient construction. In practice, numerical code still computes with the coordinate arrays and transformation rules of the abandoned first definition, as in the NumPy versions of [spatial inertia](#appendix-rigid-body-implementations), leaving a learner calculating with one definition while trying to understand through two others.

In an oriented geometric algebra with extensors, those three properties are observations about one construction, and the expression that defines a map is the expression that computes it. Multilinearity appears directly in `points.commutator(Rate)`, which is linear in `Rate` because the commutator is linear in each argument. Equivariance follows from the construction itself. Moving the inertia by `motor >> inertia(motor << Rate)` gives the same map as assembling the inertia from the moved points, because a motor preserves every product the map is built from ([Extensors through multiple lenses](multiple_lenses.md)). The transformation rule is therefore a consequence of the geometry, where the first tensor definition makes it the definition. Separability appears in `(Plane & p) * (Plane & q)`, a product of two scalar readouts that needs neither a chosen basis nor a quotient construction ([tensor views and extensor lenses](#appendix-tensor-views-and-extensor-lenses)).

A learner pays the upfront cost of an oriented geometric algebra once in place of a fragmented curriculum. Hestenes's Oersted Medal lecture [[3]](#references) lists nine separate systems taught across physics, including vector analysis, matrices, spinors, tensors and differential forms, calling them a "Babel of mathematical tongues" whose barrier falls hardest on students. Geometric algebra has its own learning curve and convention debates, including choices of orientation and inner-product or regressive conventions, yet replacing nine disconnected notations with one is already a large gain. The lecture singles out rigid-body mechanics as a place where vector algebra and matrices are awkwardly combined, and proposes that geometric algebra should supplant matrix algebra as the basic computation system.

Read as a syllabus, the accounting tables in [worked rigid-body implementations](#appendix-rigid-body-implementations) spell out that very case entry by entry. For a student implementing these models in raw arrays, every entry defined for the model, including packing routines such as `hat` and `vee`, separate matrix transport rules, metric arrays and volume arrays, is machinery that has to be learned and interpreted alongside the physics. In geometric algebra with extensors, those entries reduce to the choice of algebra and one sign of handedness.

Where classical tensors break geometric algebra's index-free products, extensors flow directly out of the algebra by partial application without opening a second debate over what the object is. Multilinear maps on multivectors have existed inside geometric algebra for decades, yet they have mostly stayed confined to advanced literature such as gauge theories of gravity instead of standing beside values from the start ([outermorphisms and extensors in geometric algebra](#appendix-outermorphisms-and-extensors-in-geometric-algebra)). Putting extensors on the same footing as values brings them straight into introductory mechanics, right down to the inertia of point masses. Someone who already understands `points.commutator(rate)` reaches `points.commutator(Rate)` in one step, reusing the same geometric products and orientation rules on multilinear operators. Whether that reuse pays off as strongly across a full physics curriculum remains a work in progress in teaching, yet it extends Hestenes's unification program directly from values to maps.

## Conclusion

A finite-dimensional mathematical isomorphism establishes only that the same maps can be encoded in either formalism. Outside that abstract equivalence, the practical divide spans both concrete software and teaching. Across [worked rigid-body implementations](#appendix-rigid-body-implementations), an oriented geometric algebra with extensors asks only for the physical law and the choice of algebra. Removing either the graded algebra or the map layer forces problem-specific machinery back into the model, such as custom layouts, basis tables, index strings or dimension-dependent conventions. In teaching, the same divide separates a literature split across competing definitions of a tensor from a map layer that reuses geometric algebra directly, moving from `points.commutator(rate)` to `points.commutator(Rate)` in one step.

That practical gap is not a historical oversight waiting to be filled. More than a century of tensor calculus has not produced a general numerical library with a coordinate-free interface across geometry and physics, because both divides trace to the same foundation in tensor algebra. Tensor algebra has only one product on geometric values, and its result leaves the space and adds an axis. Because the result lies outside the space, bare vectors lack closed graded products, orientation and versors of their own. Because each product adds an axis, expressions keep index bookkeeping and quotient machinery in view even though [finite-dimensional duality](#the-single-output-and-multi-output-isomorphism) lets single-output maps span every finite-dimensional tensor. Starting from an oriented geometric algebra paired with single-output extensors puts multilinear operators on the same footing as geometric values, carrying one coordinate-free language from introductory mechanics through numerical physics.

## Appendix: rigid-body implementations

This appendix works out two rigid-body tasks, the spatial inertia of a body and a mechanical hinge (such as a door hinge or robot joint), across four formulations of the inertia and two formulations of the hinge. Every operation used in each implementation is sorted into one of two kinds. An operation belongs to the system when the system defines it once for all of its objects, such as the products of a geometric algebra across every pair of grades or the matrix product in NumPy. An item is defined for the model when the author has to write problem-specific definitions, such as a custom representation, array layout, basis table or conversion function.

### Spatial inertia as a test

The spatial inertia of a rigid body maps a rate of motion to a momentum. Five tasks cover its ordinary use. It is assembled from point masses, applied to a rate, paired with the rate into a kinetic energy, moved with the body, and inverted to recover the rate from a momentum.

### One algebra with maps

In plane-based projective geometric algebra, passing `Rate`, the space of all bivectors, as the commutator's argument turns each point's momentum into a linear map over rates, and summing over the points builds the inertia map. For one rigid body, the inertia, momentum, energy, motion and inverse rate match [articulated robot dynamics](../examples/mechanics/articulated/articulated.ipynb) and [normal modes](../examples/mechanics/modes/modes.ipynb) examples:

```python
# Passing Rate, the space of all bivectors, turns the momentum expression into a linear map over rates.
inertia = (masses * points).regressive(points.commutator(Rate)).sum(axis=0)  # [] Antibivector- <- Bivector+
momentum = inertia(rate)                                                     # [] Antibivector-
energy = (rate & momentum) / 2                                               # [] Scalar+
moved = motor >> inertia(motor << Rate)                                      # [] Antibivector- <- Bivector+
solution = inertia.solve(momentum)                                           # [] Bivector+
```

Each row of the table sorts the ingredients of one task into operations of the system and definitions written for the model.

| Task | Operations of the system | Defined for the model |
| --- | --- | --- |
| Setup | none | the algebra, by its basis `w0 x+ y+ z+` |
| Assemble | scalar multiple, commutator, regressive product, sum, partial application on `Rate` | none |
| Apply | application of a map | none |
| Energy | regressive product | none |
| Move | sandwich by a motor and by its reverse | none |
| Invert | `solve` on a map | none |

The modeller supplies the physical law and chooses the algebra, with no custom layouts, conversion routines or transport rules added for inertia. A solve reduces a map to a matrix, and that reduction is written once inside `solve` for maps of every type ([Geometric linear algebra](geometric_linear_algebra.md)).

### The same algebra without maps

A geometric algebra without extensors has the same values and the same products. Evaluating the commutator on a concrete `rate` computes the momentum of that single rate:

```python
momentum = (masses * points).regressive(points.commutator(rate)).sum(axis=0)            # [] Antibivector-
energy = (rate & momentum) / 2                                                          # [] Scalar+
```

No value of the algebra is the inertia itself, so the inertia is tabulated on a basis of rates chosen by hand. A rate is found from a momentum by solving the table as an array and reassembling the result from its coefficients:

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

The table stores the numbers of the inertia and none of its types. The array does not record that rates read its rows and momenta fill its columns, and moving the body means moving the points and filling the table again.

### NumPy with matrix products

NumPy is an array library. On arrays of two indices its operations are the matrix product, the transpose, the trace and the inverse. A rigid body fits into them when each point is modelled as a row of homogeneous coordinates, a rate as a matrix that maps such a row to the velocity of its point, and the body as its matrix of second moments:

```python
second_moment = (masses * coordinates.T) @ coordinates           # [4, 4]  one row (x, y, z, 1) per point
momentum = twist @ second_moment - second_moment @ twist.T       # [4, 4]  antisymmetric
energy = np.trace(twist @ second_moment @ twist.T) / 2
moved = motion @ second_moment @ motion.T                        # [4, 4]
```

These four tasks use matrix operations alone, while the author defines the array conventions. A convention says which matrices are twists, which are motions, and which entries of the antisymmetric momentum matrix are the angular and the linear momentum. A second moment and a momentum move by one rule and a twist by another, and the author applies the rule that fits each matrix.

Finding the rate from a momentum needs the inertia as a map on twists. As an array that map has four indices, outside the reach of the matrix product. The six independent numbers of a twist and of a momentum are therefore laid out by hand, and the map is tabulated on them:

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

The functions `hat` and `vee` are written for three dimensions. The table they fill contains the same numbers as the table of the algebra without maps, in a basis with other signs.

In matrix notation, with $H = \sum m\, p p^{\mathsf T}$ the matrix of second moments and $W$ the twist, the momentum is $\Gamma = W H - H W^{\mathsf T}$ and the kinetic energy is $\tfrac{1}{2} \operatorname{tr}(W H W^{\mathsf T})$. A rigid motion $g$ moves the three matrices as $g H g^{\mathsf T}$, $g W g^{-1}$ and $g\, \Gamma g^{\mathsf T}$.

### NumPy with index strings

NumPy's `einsum` multiplies arrays of any number of indices and sums over the indices that its string names twice, which is a tensor product followed by contractions. The meaning of each index stays with the programmer. Written this way the inertia is modelled as an array of four indices and the rate as an antisymmetric array of two indices, while a metric array maps a rate acting on a point to that point's velocity:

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

The two strings that build the inertia differ only in which index meets which, and that difference is what makes the momentum antisymmetric. The solve runs over the sixteen numbers of an array of two indices, of which six are independent in a rate. Only the sizes of the arrays are particular to three dimensions.

In tensor index notation, with $G^{ik}$ the metric on planes, $A_{kl}$ the antisymmetric rate and $H^{ij}$ the second moments, the velocity of a point is $v^i = G^{ik} A_{kl}\, p^l$, the momentum is $M^{ij} = (G^{ik} H^{lj} - H^{il} G^{jk})\, A_{kl}$ and the kinetic energy is $\tfrac{1}{4} A_{ij} M^{ij}$.

### A mechanical hinge as a second test

The inertia is a mild test for arrays in two ways. Its rate and its momentum are of grade two, which an antisymmetric matrix can represent, and they pair with each other as they are. A mechanical hinge, such as a door hinge or robot joint rotating about a fixed axis, keeps the first property and drops the second. The joint is specified by a pivot point and an axis direction. Its use requires the rate of unit turning about the line through them, the velocity that this turning gives a point, and the moment about the hinge of a force acting at a point.

In the algebra the line through the pivot along the direction is their regressive product, an intrinsic line. The rate of unit turning about that line lies on the same blades with the opposite orientation, separated by the unit scalar of intrinsic orientation ([Why orientation](orientation.md)). For one hinge, the orientation flip and axis rate follow an [articulated robot dynamics](../examples/mechanics/articulated/articulated.ipynb) example:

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

In NumPy the line through two homogeneous rows is an antisymmetric array of two indices, and so is the rate, yet the two are different kinds of array. The line is made of points, and the rate reads points. The array that takes one to the other is the volume array, which is plus or minus one on the permutations of its indices and zero elsewhere, and its sign is the handedness:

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

The volume array has one index more than the space has dimensions. In the plane the volume array has three indices, a hinge is specified by its pivot alone, and the rate is `np.einsum('lki,i->kl', volume, pivot)`, so each dimension requires its own expressions. Kept to matrix products, the rate in space is `hat` of the turning direction and of its cross product with the pivot, and the cross product exists in three dimensions only.

In tensor index notation the rate about a hinge in space is $A_{kl} = \tfrac{1}{2} \varepsilon_{klij} L^{ij}$ with $L^{ij} = d^i p^j - p^i d^j$, and in the plane it is $A_{kl} = \varepsilon_{lki}\, p^i$.

### Exterior structure in arrays

Both NumPy implementations define one missing structure by hand, the algebra of antisymmetric objects. In the matrix version of spatial inertia it is `hat` and `vee`, which record which six entries of an antisymmetric matrix are independent and with what sign. In the index-string version it is the difference of transposes that keeps the rate and the momentum antisymmetric, together with the ten redundant numbers that the solve carries. For a mechanical hinge, the author also supplies the volume array.

NumPy has no function that builds antisymmetric structure, and a hinge's volume array is filled by a loop over permutations. An antisymmetric matrix stores an object of grade two, which is why the array implementations of spatial inertia stay as brief as they are. Keeping an array of three indices antisymmetric by hand takes six signed permutations of its indices, and an array of four indices takes twenty-four.

A geometric algebra contains this structure for every grade, built once from its basis together with the metric. When two orthogonal basis blades multiply, each direction they share contributes its metric square (`+1`, `-1` or `0`), with a sign change for each swap needed to bring matching directions together, while the remaining directions join into the resulting blade. Two bivectors that share both directions multiply to a scalar equal to the product of those two metric squares times that permutation sign. For two copies of a Euclidean plane that scalar is `-1`, and it vanishes whenever either shared direction is null, as with `w` in plane-based projective space where `w * w == 0`. Two bivectors that share one direction multiply to a bivector along the two directions that remain (scaled by the shared direction's metric square and permutation sign), which is their commutator. Two that share no direction multiply to their outer product, of grade four. Those three cases are the grades of the geometric product of two bivectors, and the products between any two grades follow the same rule. The commutator and the regressive product in the inertia are two products of this kind, each with a name. The hinge step that needed a volume array in NumPy becomes multiplication by one scalar in geometric algebra, because the line and the rate lie on the same blades.

## Appendix: finite-dimensional equivalence and single-output maps

A tensor on a finite-dimensional real vector space is a multilinear map whose arguments are vectors and linear functions of vectors. An extensor is a multilinear map between subspaces of a geometric algebra, built from the algebra's products ([Extensors through multiple lenses](multiple_lenses.md)). A geometric algebra has no separate tensor product among its products and no dual space beside it, yet in finite dimensions every tensor can be rewritten as an extensor and every extensor as a tensor.

### Rewriting between extensors and tensors

Every finite-dimensional tensor can be written explicitly as an extensor. In an oriented geometric algebra each subspace has a complementary subspace inside the algebra, and [the regressive product](regressive_product.md) pairs the two into a scalar without a metric. Pairing a fixed element with its complementary argument space (`Plane & p` for a point `p`, or `plane & Point` for a plane) produces a scalar-valued linear readout inside the algebra. On scalar-valued extensors, ordinary multiplication imposes no extra algebraic relations, is associative across any number of factors, and computes the unconstrained outer product of coefficients. Whereas `p * q` on two points evaluates the geometric product, multiplying their scalar readouts constructs the exact tensor product of `p` and `q`, and leaving the first factor unpaired writes the same object as a linear map:

```python
# On scalar-valued readouts, multiplication is associative and unconstrained, matching the tensor product directly.
pair = (Plane & p) * (Plane & q)                       # [] Scalar+ <- (Vector+, Vector+)
triple = (Plane & p) * (Plane & q) * (Plane & r)       # [] Scalar+ <- (Vector+, Vector+, Vector+)
# Leaving the first factor unpaired curries the same tensor as a linear map.
dyad = p * (Plane & q)                                 # [] Antivector- <- Vector+
```

Sums of such products over complementary bases span every scalar multilinear map of any order. Multiplying those scalar maps by output elements then spans every multilinear map returning an element of any subspace, as in an [elastic waves in crystals](../examples/mechanics/crystal_waves/crystal_waves.ipynb) example where one term of a crystal's fourth-order stiffness writes `Plane * (Direction & Plane)`.

In the reverse direction, every finite-dimensional extensor can be written as a tensor. A multivector of grade k is an antisymmetric tensor of order k, and the outer, geometric and regressive products can be written as tensor products followed by antisymmetrization and contractions with a metric and an orientation volume symbol. An expression built from those products is therefore an expression in tensor products, index permutations and contractions.

### Why extensors keep one output space

On two non-scalar elements such as two vectors in three-dimensional Euclidean space, the geometric product collapses their nine component pairs into four components, a scalar and a bivector, whereas an unconstrained tensor product keeps all nine independent pairs. An extensor carries strictly one output space drawn from the algebra's subspaces alongside arbitrarily many input spaces, and no subspace of a three-dimensional geometric algebra has nine independent output components, since the entire algebra has only eight basis blades.

Keeping strictly one output space lets every product of the algebra, such as the geometric, outer, regressive and sandwich products, and every map application act unambiguously on that single output without naming output axes by index. Placing classical tensors on top of a geometric algebra breaks that property in two ways. Forming a standalone binary tensor product that keeps two non-scalar multivectors side by side on the output introduces a second multiplication competing with the geometric product and leaves the closed algebra behind. Moving an entire multi-output tensor uniformly by one motor still has a well-defined action on both factors. Single-factor geometric operations, however, such as wedging a plane into one factor, taking a commutator with a rate, or applying a unary map to one factor, become ambiguous unless an explicit output-axis index names which output is targeted, reintroducing index bookkeeping into ordinary algebraic expressions.

Flattening every map into a scalar-valued functional avoids multiple outputs, yet fails on composition. Two maps written as scalar functionals take all geometric factors as inputs and return only real numbers, so one map cannot feed a geometric element directly into the next by ordinary substitution; chaining two maps still requires pairing and contracting axes by index. Treating the entire geometric algebra as one undifferentiated generating space with an external dual likewise discards the grade and orientation typing of its subspaces.

Forcing a binary tensor-product operator back into a single-output map does not yield one canonical operation either. Moving both factors into complementary input spaces treats both factors identically as ordered, independent inputs in an associative scalar form, `(Plane & p) * (Plane & q)`, which is not itself symmetric under swapping its two plane arguments. Keeping the first factor on the output produces instead the linear map `p * (Plane & q)`. In larger algebras such as spacetime or joined algebras, naming the complementary input space explicitly also selects the exact domain of the map instead of complementing across the entire algebra. Even treatments in geometric algebra that keep the word tensor quietly drop multi-output tensor products and define a tensor as a single-output multilinear map returning one element of the algebra, a restricted special case of extensors.

### The single-output and multi-output isomorphism

Restricting extensors to one output space sacrifices no finite-dimensional expressiveness, because moving extra outputs across the map arrow into dual input spaces is a standard finite-dimensional isomorphism. Combining currying with finite-dimensional reflexivity identifies any multi-output linear map from q inputs to p outputs with a single-output scalar multilinear map whose arguments include those p dual spaces, and equally with a single-output map returning any one chosen output space.

Standard differential geometry and relativity already rely on this exact single-output isomorphism when they define a (p, q)-tensor functionally as a single-output scalar map taking p linear functions of vectors and q vectors to a real number. In an oriented geometric algebra, [the regressive product](regressive_product.md) pairs each subspace with its complementary subspace inside the algebra without a metric, realizing that same single-output representation natively.

The same equivalence appears in category theory as the relationship between a multicategory, whose morphisms take arbitrarily many inputs to one output, and a polycategory or monoidal category, whose morphisms allow multiple outputs as well. Whenever finite-dimensional duals exist, bending an output into a dual input gives a canonical bijection between multi-output and single-output maps. Composition onto the single output remains ordinary substitution, while acting with linear maps `M` and `N` on factors moved into complementary inputs acts through their [adjugates](adjugate.md) without indices:

```python
# Linear maps act directly on the output factor and through their adjugate on complementary input factors.
transformed_pair = pair(M.adjugate(), N.adjugate())    # [] Scalar+ <- (Vector+, Vector+)
transformed_dyad = M(dyad(N.adjugate()))               # [] Antivector- <- Vector+
```

Contracting two axes of the same map cannot be expressed by substitution alone and returns to explicit axis numbers through `trace`, as in the four-electron contraction in [Tensor products on top of geometric algebra](#tensor-products-on-top-of-geometric-algebra).

In the notation of multilinear algebra, the single-output rewriting uses the canonical finite-dimensional duality and currying isomorphisms $\operatorname{Hom}(V_1 \otimes \dots \otimes V_q,\, W_1 \otimes \dots \otimes W_p) \cong \operatorname{Mult}(W_1^*, \dots, W_p^*, V_1, \dots, V_q;\, \mathbb{R}) \cong \operatorname{Mult}(W_2^*, \dots, W_p^*, V_1, \dots, V_q;\, W_1)$, sending $p \otimes q$ to $(\alpha, \beta) \mapsto \alpha(p)\beta(q)$ (written `(Plane & p) * (Plane & q)`) or to $\beta \mapsto p\,\beta(q)$ (written `p * (Plane & q)`). The reverse rewriting uses $\Lambda^k V \subset V^{\otimes k}$ together with the Clifford quotient $\mathrm{Cl}(V, Q) = T(V) / \langle v \otimes v - Q(v) \rangle$.

## Appendix: tensor views and extensor lenses

A survey of tensors in computational mathematics [[1]](#references) and a video survey of tensor pedagogy [[4]](#references) both organize standard introductions to tensors into three competing views. The three views are a computational view based on coordinate arrays and transformation rules, a functional view based on multilinear maps, and an abstract view based on tensor-product spaces and quotients. By contrast, [Extensors through multiple lenses](multiple_lenses.md) introduces extensors through three lenses, a computer science lens based on partial application, a geometric lens based on elements and versors, and a mathematical lens based on multilinear maps.

Each row of the table places one perspective beside how the two three-way breakdowns treat it, without forcing the two breakdowns into a one-to-one match.

| Perspective | Tensor view [[1]](#references), [[4]](#references) | Extensor lens | Contrast |
| --- | --- | --- | --- |
| Coordinate arrays and indices | computational | hidden by the library | exposed in tensor practice, abstracted away in extensor code |
| Multilinear maps | functional | mathematical | the same finite-dimensional maps |
| Partial application | none | computer science | expression-level map building, beside the functional view |
| Free algebras and quotients | abstract | optional | categorical account exists, omitted in practice |
| Elements, grades and versors | none | geometric | absent from a bare vector space |

Two caveats govern how the table reads. First, the computer science lens of extensors, partial application of products, sits beside the functional view of multilinear maps instead of beside raw coordinate arrays. What tensor pedagogy calls the computational view is direct manipulation of coordinate arrays through operations such as index sums and basis-change matrices, as in the NumPy implementations of spatial inertia and a mechanical hinge ([worked rigid-body implementations](#appendix-rigid-body-implementations)). That coordinate viewpoint is pervasive in tensor practice, yet it has no user-facing counterpart for extensors because an extensor library abstracts backing arrays behind the numerical boundary ([Geometric linear algebra](geometric_linear_algebra.md)). Nobody needs to teach extensors by writing coordinate index expressions for an n-dimensional backing array on a blackboard.

Second, the final two rows are not symmetrical. Omitting an abstract algebraic or categorical lens from an extensor introduction is optional and creates no obstacle. An account in terms of multicategories and finite-dimensional duals exists ([The single-output and multi-output isomorphism](#the-single-output-and-multi-output-isomorphism)), and finite-dimensional modelling has no reason to lead with it once the closed graded product is already built in. A native geometric lens on bare-vector-space tensors is absent for a structural reason. Because a bare vector space has no objects of higher grade, no orientation and no reflections or rotations among its elements, geometry enters tensor algebra only afterwards through a metric, antisymmetrization and coordinate transformation laws. In an oriented geometric algebra, maps are built directly from geometric objects and move under the algebra's versors, as the inertia moves in `motor >> inertia(motor << Rate)`.

## Appendix: outermorphisms and extensors in geometric algebra

Linear algebra inside geometric algebra split early into two separate traditions, one built around grade-one vector maps extended by outermorphisms and another built around general multilinear maps on multivectors. In *The Design of Linear Algebra and Geometry* [[5]](#references), Hestenes centered geometric linear algebra on an outermorphism, the unique extension of a linear map on grade-one vectors to the full algebra that preserves the outer product. Restricting attention to maps from a vector space to itself [[5, §2]](#references), Hestenes used the outermorphism to define determinants from top-grade scaling, prove multiplicative determinant laws, express inverses through the metric adjoint and double duality, preserve projective joins and meets, and characterize invariant subspaces through eigenblades [[5, §§2–3]](#references). Hestenes noted that the more general treatment in *Clifford Algebra to Geometric Calculus* may have obscured the utility of outermorphisms and deliberately isolated that narrower construction [[5, §2]](#references).

Introductory textbooks carried that grade-one emphasis forward. For example, Dorst, Fontijne and Mann [[6, §1.2.3, p. 12]](#references) introduce linear transformations as maps defined on vectors and extended automatically to subspaces through the outer product, while noting that applications still revert to classical linear algebra where numerical tools have not been developed for geometric algebra [[6, §1.3.1, p. 16]](#references). Macdonald's *Linear and Geometric Algebra* [[7]](#references) illustrates the resulting split directly. Its preface states that geometric algebra subsumes, unifies and generalizes the exterior and tensor algebras [[7, p. vii]](#references), yet its linear-transformations chapters cover vector maps and their outermorphism extensions, leaving Chapters 1–4 and most of Chapters 8–9 usable without geometric algebra at all [[7, pp. viii–ix]](#references). Extensors, tensors and general multilinear maps do not appear anywhere in the book's index [[7, pp. 207–212]](#references).

General multilinear maps on multivectors developed along a separate track aimed at differential geometry and relativity. Fernández, Moya and Rodrigues Jr. [[8, §2]](#references) defined a general k-extensor as a multilinear map between arbitrary sums of homogeneous multivector subspaces, observing that "the concept of general k-extensor generalizes and unifies both of the well-known concepts of linear operator and covariant k-tensor." Their exposition belongs to a seven-paper series preparing covariant derivative operators on smooth manifolds [[8, §1]](#references), written through multi-index basis expansions over a fixed Euclidean reciprocal frame [[8, §2]](#references) instead of partial application of geometric-algebra products. Between those two branches, textbooks and software stayed with values, versors and grade-one outermorphisms while general multilinear maps remained specialized machinery.

Centering linear algebra on outermorphisms reverses the conceptual order for three reasons. First, defining maps on grade-one vectors and lifting them multiplicatively keeps vectors as the primary domain of linear algebra and treats higher grades as derived side effects, repeating the grade-one anchor of tensor algebra. Second, outermorphisms are grade-preserving [[5, §2, eq. 2.5]](#references) and completely determined by their action on grade-one vectors, which excludes most physical operators. Maps whose higher-grade action does not factor through a vector map, such as spatial inertia (`Antibivector- <- Bivector+`), Riemann curvature, electromagnetic constitutive maps and elastic stiffness, along with grade-changing boundary and derivative operators and bilinear energy maps on rotors or twists, all lie outside outermorphisms. Third, outermorphisms are not closed under addition. As Fernández, Moya and Rodrigues Jr. point out when treating the outermorphism as an extension operator on grade-one maps [[8, §4, n. 3]](#references), extending a vector map by outer products is not linear in the map, so adding two outermorphisms leaves the set of outermorphisms and returns immediately to the larger linear space of extensors. Starting from multilinear maps built by partial application of geometric-algebra products places the general, additive construction first and leaves outermorphisms as one narrow special case for determinants and affine blade transport.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): partial application of geometric-algebra products, automatic transformation laws and multilinear maps.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation across dimensions and mirrors.
- [The regressive product](regressive_product.md): the metric-free complementary pairing that keeps dual spaces inside the algebra.
- [The adjugate](adjugate.md): the metric-free dual pullback of a linear map across the regressive pairing.
- [Discrete differential geometric algebra](ddga.md): exterior and geometric calculus on a topology across every grade and arity.
- [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions and traces.
- [Extensors, linear algebra, tensors and forms](frameworks.md): containment relationships across linear algebra, tensors, exterior forms and geometric algebra.

## References

1. [*Tensors in computations*](https://arxiv.org/abs/2106.08090) (Lek-Heng Lim, *Acta Numerica*, Vol. 30, pp. 555–764, 2021; `arXiv:2106.08090`).
2. [*How to lose your fear of tensor products*](https://www.dpmms.cam.ac.uk/~wtg10/tensors3.html) (Timothy Gowers, University of Cambridge).
3. [*Oersted Medal Lecture 2002: Reforming the Mathematical Language of Physics*](https://davidhestenes.net/geocalc/pdf/OerstedMedalLecture.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, No. 2, pp. 104–121, 2003).
4. [*Tensors are TOO intuitive*](https://www.youtube.com/watch?v=NOb8dCMP0Ys) (sudgylacmoe, YouTube, 2026).
5. [*The Design of Linear Algebra and Geometry*](https://davidhestenes.net/geocalc/pdf/DLAandG.pdf) (David Hestenes, *Acta Applicandae Mathematicae*, Vol. 23, pp. 65–93, 1991).
6. [*Geometric Algebra for Computer Science: An Object-Oriented Approach to Geometry*](https://geometricalgebra.org/downloads/ga4cs_chapter1.pdf) (Leo Dorst, Daniel Fontijne and Stephen Mann, Morgan Kaufmann, 2007; open Chapter 1).
7. [*Linear and Geometric Algebra*](https://faculty.luther.edu/~macdonal/laga/LAGA%20Intro.pdf) (Alan Macdonald, 2010; open Preface, Table of Contents and Index from the July 2026 printing).
8. [*Extensors*](https://arxiv.org/pdf/math-ph/0212046) (Virginia V. Fernández, Antonio M. Moya and Waldyr A. Rodrigues Jr., *Advances in Applied Clifford Algebras*, Vol. 11(S3), pp. 23–40, 2001; `arXiv:math-ph/0212046`).
