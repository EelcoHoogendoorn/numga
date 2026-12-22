# Extensors through multiple lenses

This document sets out three ways to read an extensor and shows that they describe the same objects.

From the perspective of computer science, extensors arise through partial application of the products of geometric algebra. Geometrically, an extensor built from elements of the algebra takes its meaning and its transformation behaviour from its construction. Mathematically, extensors are multilinear maps between multivector spaces, and every such map is a sum of expressions built from the algebra's products.

## 1. The computer science lens

Defining a Python function and constructing an extensor can look very much alike. For example, in plane-based projective geometric algebra [[reference](#ref-2)], a ray from a fixed light source through a point follows the projective join `light & point` [[chapter](regressive_product.md#joins-of-points-and-directions)].

```python
def ray_fn(point: Point) -> Line:
    return light & point                   # [] Antibivector-

ray = light & Point                        # [] Antibivector- <- Antivector-
```

In the function definition `Point` annotates the argument type, whereas in `light & Point` the same type enters the join as the identity map on points. Fixing the light source thus produces a callable of one point by partial application [[tutorial](../tutorial/extensors/02-binding.md)]. Both `ray_fn` and `ray` are first-class Python callables returning the same line for any point, yet that shared calling interface is where the resemblance ends.

Unlike an ordinary Python function, `ray` belongs to the geometric algebra itself, so further geometric products act on it directly before any point is supplied. Meeting `ray` with the ground plane yields a shadow map [[notebook](../examples/geometry/projection/projection.ipynb)] in one outer product. Fixing the ground plane separately gives an intersection map on lines, so `intersection(ray)` constructs the same shadow by composition.

```python
shadow = ray ^ ground                      # [] Antivector- <- Antivector-
intersection = Line ^ ground               # [] Antivector- <- Antibivector-
composed = intersection(ray)               # [] Antivector- <- Antivector-
```

Ordinary Python callables can also be composed, so composition alone does not separate the two. What separates an extensor from an opaque callable is that it remains an element of the algebra across every operation. Beyond entering further geometric products such as `ray ^ ground`, extensors on matching spaces can be added and subtracted directly. Here `shadow - composed` yields the zero map over the whole space without supplying a single point. A linear extensor can likewise be solved or inverted [[chapter](geometric_linear_algebra.md)], or pull measurements back through its adjugate [[chapter](adjugate.md)] even without an inverse.

## 2. The geometric lens

A geometric object or map depends on the scene itself, independent of any coordinate frame. Moving or reflecting the scene carries every geometric construction with it, moving the shadow map along with the light source and ground plane that define it. Rebuilding a map from its transformed ingredients therefore gives the same map as transforming the map directly on its inputs and output.

In geometric algebra, that equivariance is built straight into the algebra. Reflections are planes and rigid motions are products of planes [[reference](#ref-1)], so transformations come from the same geometry as the objects they move. Their sandwich action `transformation >> x`, with inverse `transformation << x`, preserves every product of the algebra.

Versors in geometric algebra already act both as geometric objects and as transformations. Extensors extend that unity to arbitrary geometric maps, so one object transforms what passes through it in one expression and is transformed as an object in another. In a scenegraph example [[notebook](../examples/geometry/scenegraph/scenegraph.ipynb)], a robot arm carries a two-lens camera whose thin lenses bend incoming rays inward at the lens plane, focusing parallel rays at distance `focal`. At the same time, each lens is an object in the scene carried by a rigid motion `motor`. Undoing the motion on an incoming ray, applying the lens and carrying the outgoing ray forward matches building the lens from its moved centre and plane.

```python
lens = Line - (centre & (Line ^ plane)) / focal                          # [] Antibivector- <- Antibivector-
moved = motor >> lens(motor << Line)                                     # [] Antibivector- <- Antibivector-
rebuilt = Line - ((motor >> centre) & (Line ^ (motor >> plane))) / focal # [] Antibivector- <- Antibivector-
```

Because the sandwich action distributes over every product and cancels its inverse on `Line`, `moved` and `rebuilt` are algebraically identical [[lean](../lean/Equivariance.lean)]. The same equality holds when a reflection `mirror` [[chapter](orientation.md)] replaces `motor`. A lens built against a fixed coordinate plane in place of its own plane fails this test, because tilting the camera moves the lens while the coordinate plane stays behind. Fixing an ingredient during partial application still allows it to move with the scene.

Transforming the lens requires no separate transformation rule, because the sandwich action on its incoming and outgoing rays induces the action on the map itself. One sandwich action moves the ray, the lens and the motion itself, since every transformation comes from the same geometry as the scene.

<p align="center"><a href="../examples/geometry/scenegraph/scenegraph.ipynb"><img src="../plots/scenegraph.gif" alt="A robot arm in 3D with a two-lens camera and sample sight ray on the left, and the rendered sensor image on the right" width="598" /></a></p>

*The robot arm on the left carries a two-lens camera whose coloured rays from the gripper pass through both lenses onto the sensor, producing the rendered image on the right [[notebook](../examples/geometry/scenegraph/scenegraph.ipynb)].*

One traditional definition characterizes a tensor as an array obeying a transformation law, such as $T' = R T R^{\mathsf T}$ under a rotation. The rotation used to state that law is itself a linear map on vectors and hence a tensor, yet the definition needs it before any tensor is defined. In geometric algebra the motion is built from the planes of the scene, and its action `motor >> Line` is an extensor just like the lens it moves. The transformation law therefore follows from the geometric construction, where the traditional definition takes it as the starting point [[chapter](extensors_and_tensors.md#pedagogy)].

## 3. The mathematical lens

An extensor is a map between multivector spaces, linear in each argument separately. Its arity counts those arguments, so `Point & Point` joins two independent points, `light & Point` takes one, and `light & point` has arity zero.

Because the products of geometric algebra are bilinear, multiplying two extensors builds a multilinear map in their independent arguments. Adding maps on the same input and output spaces instead binds them to a shared argument. In the expression for `lens`, for instance, `Line` appears twice, yet both terms act on the same incoming ray.

Conversely, every multilinear map between finite-dimensional multivector spaces can be written as a sum of products in the algebra. The shadow map illustrates the construction directly, because four basis points suffice to reconstruct it across the whole space. In projective three-space, the four corners of a tetrahedron form a basis for weighted points, while each opposite face plane vanishes at its three corners. Scaling each face plane to give one at the remaining corner yields the four simplex gradients [[chapter](regressive_product.md#simplex-gradients)].

The same regressive product that joins two points also evaluates a plane equation at a point [[chapter](regressive_product.md#a-plane-evaluated-at-a-point)]. Pairing the four face planes with `Point` therefore yields four scalar readouts giving any point's coefficients in the corner basis. Because the shadow map is linear, weighting the four projected corner shadows by those readouts reconstructs the shadow of every point, keeping their homogeneous weights intact.

```python
readouts = planes & Point                              # [4] Scalar+ <- Antivector-
shadows = shadow(corners)                              # [4] Antivector-
reconstructed = (shadows * readouts).sum(axis=0)       # [] Antivector- <- Antivector-
```

At each corner only its own readout is nonzero, so `reconstructed` and `shadow` agree on the basis and therefore on every point. Replacing those four corner shadows with arbitrary multivectors produces a linear map for any assignment of outputs, so every linear map on points arises in this way.

A bilinear map likewise assigns an output to each ordered pair of corners, sixteen weighted points for a map taking two points to a point. Multiplying two independent copies of the four readouts gives sixteen scalar products, of which exactly one equals one on any given pair of corners while the others vanish.

```python
pairs = readouts[:, None] * readouts[None, :]          # [4, 4] Scalar+ <- (Antivector-, Antivector-)
bilinear = (outputs * pairs).sum(axis=(0, 1))          # [] Antivector- <- (Antivector-, Antivector-)
```

Each further argument multiplies in one more independent readout and sums over one more basis index. The regressive product [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)] supplies those scalar readouts on every grade even when the metric is degenerate, and the same expansion extends to mixtures of grades [[chapter](extensors_and_tensors.md#rewriting-between-extensors-and-tensors)].

Once reconstructed from the four corner shadows, the shadow map is identical to `(light & Point) ^ ground` and supports the same transformations and algebraic operations. The geometric expression additionally identifies the ingredients that construct a new map when the light source moves independently of the ground.

Evaluating a multilinear map on a basis and reconstructing it through complementary readouts are mutually inverse operations, so sums of products in the algebra reach every finite-dimensional multilinear map [[lean](../lean/Completeness.lean)]. The multilinear-map definition and the sum-of-products construction therefore describe the exact same space of extensors.

## Conclusion

Partial application of the products of geometric algebra gives rise to maps that themselves participate in the algebra.

Geometric transformations preserve these products, so the same expression that defines a map also determines how it transforms with its constituent geometry.

The products are linear in each argument, and the resulting maps are therefore multilinear. The converse holds as well. Every multilinear map between finite-dimensional multivector spaces can be constructed from sums and products in the algebra.

## Companion documents

- [Why orientation](orientation.md): intrinsic and extrinsic orientation under reflection and the meaning of the signs in the type comments.
- [The regressive product](regressive_product.md): joining points, evaluating plane equations and pairing complementary grades without a metric.
- [The adjugate](adjugate.md): pulling a measurement back across the regressive pairing without a metric or an inverse.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity.
- [Complementarity](complementarity.md): complementary pairings and duality maps across geometry, mechanics, estimation and physics.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
- [Fields and field maps](fields.md): arrays of additive extensors summed over site axes and coupled across discrete topologies.
- [Geometric linear algebra](geometric_linear_algebra.md): geometric interpretations of linear solving, spectral decompositions, explicit metrics, traces, map equations and coupled block elimination.
- [Discrete differential geometric algebra](ddga.md): simplex gradients and calculus on simplicial topologies across grades and arities.
- [Algebraic unification](frameworks.md): how linear algebra, tensors, exterior forms and specialized algebras sit inside geometric algebra and extensors.
- [Extensors and common practice](common_practice.md): side-by-side comparisons on applied problems across geometry and physics.
- `numga` documentation: [extensor tutorial](../tutorial/extensors/00-introduction.md).

## References

1. <a id="ref-1"></a>[*Geometric Algebra for Computer Science: An Object-Oriented Approach to Geometry*](https://geometricalgebra.org/downloads/ga4cs_chapter1.pdf) (Leo Dorst, Daniel Fontijne and Stephen Mann, Morgan Kaufmann, 2007; open Chapter 1).
2. <a id="ref-2"></a>[*May the Forque Be with You: Dynamics in PGA*](https://bivector.net/PGAdyn.pdf) (Leo Dorst and Steven De Keninck, version 2.6, 2023).
