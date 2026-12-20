# Algebraic unification

Geometric algebra unifies a wide variety of mathematical systems, including complex numbers and quaternions, within a common algebra of multivectors and their products.

This document explores how far that unification extends when the algebra also includes multilinear maps between its subspaces. Much of the mathematics usually taught separately in subjects such as linear algebra, tensor algebra and the calculus of differential forms can then be learnt once as part of the algebra itself.

## Multivectors and their products

Complex numbers and quaternions are often introduced as separate number systems, each with its own multiplication rules. In geometry they play closely related roles: multiplying unit complex numbers composes rotations in a plane, and multiplying unit quaternions composes rotations in three-dimensional space.

Both rules follow from the geometric product of vectors. In a Euclidean plane, perpendicular unit vectors x and y each square to one, and reversing their order changes the sign of their product. The product xy therefore squares to minus one and behaves as the imaginary unit inside that plane.

Adding a third perpendicular unit vector z supplies two more planes with imaginary units yz and zx, all sharing the same real axis. Multiplying units from different planes follows automatically: in `(xy)(yz)`, the adjacent `y` factors multiply to one and leave `xz`, while reversing the order gives `zx`, its negative. Together with the scalars, these three bivectors span the quaternion algebra, composing rotations across planes while reducing to complex multiplication within any single plane.

Changing the metric signature [[chapter](representations.md)] produces further number systems from the same product. Replacing y by a perpendicular time direction t of square minus one makes `xt` square to plus one, giving the split-complex numbers. As Hestenes argued in advocating geometric algebra as a unified language [[reference](#ref-4)], one multiplication rule on vectors generates a range of familiar algebraic systems.

| Mathematical system | Representation by multivectors | Further reading |
| --- | --- | --- |
| Exterior algebra | Multivectors of all grades with the outer product | [[appendix](#forms-and-exterior-algebra)] |
| Complex, split-complex and dual numbers | Even subalgebras of `x+ y+`, `x+ t-` and `x+ w0`, respectively | [[reference](#ref-12)] |
| Quaternions and biquaternions | Even subalgebras of `x+ y+ z+` and `x+ y+ z+ t-`, respectively | quaternions [[reference](#ref-13)] |
| Pauli algebra | Algebra of three-dimensional space, also the even subalgebra of spacetime | [[reference](#ref-19)] |
| Dual quaternions | Even subalgebra of `w0 x+ y+ z+`, with unit motors for rigid motions | [[reference](#ref-14)] |
| Lie algebras of rotations and boosts | Bivectors under the commutator | [[reference](#ref-15)] |

Multivectors also represent the objects of more specialized geometries directly. In three-dimensional projective geometry, for instance, the six Plücker coordinates of a line are simply the coefficients of the join of two points on it, up to scale.

| Specialized geometry | Representation by multivectors | Further reading |
| --- | --- | --- |
| Plücker line geometry | Projective lines given by meets of planes or joins of points | [[chapter](regressive_product.md)] · [[reference](#ref-14)] |
| Cayley–Klein geometries | Projective spaces of different metric signatures | [[reference](#ref-16)] |
| Conformal geometry | Points on the null cone and versors acting on them | [[reference](#ref-17)] |
| Lie sphere geometry | Null directions representing oriented spheres and null two-planes representing contact | [[reference](#ref-18)] |

## Multilinear maps

Unifying number systems and geometric primitives is only the first step, because applied problems routinely treat those very objects as the unknowns of linear and multilinear calculations. When an elastic bar bends [[notebook](../examples/surfaces/arap/arap.ipynb)], for example, one end may turn through a right angle while the other stays clamped. Comparing the bar's triangulated surface before and after bending determines how much each local neighbourhood has rotated.

At any vertex, the incident edges give a local picture of the deformation. If the neighbourhood moves rigidly, one rotation aligns every rest edge with its deformed counterpart; where angles distort slightly, a single best-fitting rotation can still be found for the incident edges collectively [[reference](#ref-5)].

The inner product of a deformed edge with a rotated rest edge measures their alignment. Because rotating an edge multiplies it on the left by a unit quaternion, the rotor, and on the right by its reverse, the scalar alignment score depends quadratically on that unknown rotor.

Replacing the single rotor by two distinct quaternions, one multiplying on the left and the reverse of the second multiplying on the right, turns that alignment score into a symmetric bilinear map, linear in each quaternion separately. Supplying the same quaternion to both arguments recovers the alignment score.

Because every incident edge contributes a symmetric bilinear map on the same four-dimensional even subalgebra, those maps add together before any rotation is chosen. Maximizing the summed quadratic score over unit rotors becomes an eigenvalue problem directly on that four-dimensional space [[chapter](geometric_linear_algebra.md#appendix-proper-rotations-on-a-rotor-subspace)], whose leading unit eigenvector gives the best-fitting rotation [[notebook](../examples/surfaces/arap/arap.ipynb)].

Multilinear maps between subspaces of the algebra are extensors [[chapter](multiple_lenses.md)]. Because the algebra's own products are multilinear, partially applying them produces linear and multilinear maps directly. In finite dimensions, sums of such products construct every multilinear map between chosen subspaces [[chapter](multiple_lenses.md#3-the-mathematical-lens)].

## Forms and measurements

In fitting a rotation to the bent bar, the edges stay fixed while the quaternion varies. Taking the edges themselves as the arguments of a map opens another classical subject, exterior forms, within the exact same machinery. Two displacements along adjacent sides of a parallelogram, for instance, determine an oriented area.

A uniform magnetic field reads the flux through that parallelogram as a linear function of its oriented area. Expressing the area as the regressive join of the two displacements [[chapter](regressive_product.md#electrodynamics)] makes the flux linear in each displacement separately, while exchanging the two displacements reverses their join and flips the sign of the flux.

The same associative regressive product both joins the two sides into an area and evaluates the magnetic field on it. Measuring the area directly therefore agrees with contracting the field onto the first displacement and pairing the resulting linear measurement with the second. In exterior calculus, an alternating bilinear measurement of this kind is a two-form. Its antisymmetry follows from how the oriented area is constructed rather than from a separate axiom attached to the field.

When the magnetic field varies across space, the same small patch gives different readings at different locations. A smoothly varying choice of two-form at each point is a differential two-form, and integrating those local measurements over a surface gives the total flux [[appendix](#differential-forms-and-flux)].

Allowing a map's arguments to come from any multivector subspace thus accommodates a quadratic alignment score on quaternions, an alternating flux measurement on displacements, and symmetric or antisymmetric physical responses [[appendix](#bilinear-forms-and-physical-responses)] inside one framework. The same products that supply the number systems of geometry also supply linear algebra, tensor algebra and exterior calculus on them.

| Mathematical framework | Representation by extensors | Further reading |
| --- | --- | --- |
| Linear algebra | Maps of one argument between chosen multivector spaces | [[appendix](#matrices-and-linear-algebra)] |
| Tensor algebra | Multilinear maps on vectors and their duals, with products and contractions | [[appendix](#tensors-and-tensor-algebra)] |
| Forms | Scalar-valued multilinear maps and fields of such maps | [[appendix](#forms-and-exterior-algebra)] |
| Octonions | A bilinear multiplication involving a fixed trivector and a projection | [[appendix](#octonion-multiplication)] · [[reference](#ref-21)] |
| Discrete exterior calculus | Coboundary maps on cochains | [[chapter](ddga.md)] · [[reference](#ref-26)] |

## Specialized languages

Specialized mathematical languages often grow out of combining several geometric operations for one domain. Returning to the bent bar shows how one such language arises directly from the same projective elements and maps. A gripper bending one end of the bar translates that end through space while turning it, so both its linear force and its torque contribute to the mechanical power delivered to the bar.

Featherstone's spatial vector algebra combines both contributions to power in one pairing [[reference](#ref-31)]. A six-component spatial velocity joins angular and linear velocity, a six-component spatial force joins torque and force, and a zero-power pair of motion and force defines screw reciprocity [[reference](#ref-11)] [[chapter](common_practice.md#motion-and-force-in-robot-control)].

The need for two distinct six-dimensional spaces is already visible on a single projective line. A rotation about a line and a force pushing along that line can share the same six Plücker coordinates up to scale, yet reflecting in a mirror containing the line reverses the rotation while leaving the force unchanged.

Those two orientations of a line [[chapter](orientation.md#a-line-in-a-mirror)] supply the motion and force spaces of spatial vector algebra directly, while the regressive product gives their coordinate-free power pairing. The inertia of a rigid body [[chapter](extensors_and_tensors.md#from-momentum-to-inertia)] is then a linear extensor mapping a motion twist to a momentum forque between those two spaces.

| Specialized language | Representation by extensors | Further reading |
| --- | --- | --- |
| Spatial vector algebra | Inertia as a map from motions to momenta, both spatial cross products as commutators | [[notebook](../examples/mechanics/articulated/articulated.ipynb)] · [[reference](#ref-31)] |
| Spinor representations of Clifford algebras | Pauli and Dirac matrices as left multiplication on spinors | [[notebook](../examples/math/extensor_representations/extensor_representations.ipynb)] · [[reference](#ref-19)] |
| Twistor theory | Bilinear maps for incidence with an event and recovery of a real light ray from a real null twistor | [[notebook](../examples/relativity/twistors/twistors.ipynb)] · [[reference](#ref-20)] |
| Pauli transfer matrix formalism | Qubit channels as linear maps on weighted points in the Bloch ball | [[appendix](#states-and-measurements)] · [[reference](#ref-22)] |
| Dirac–Kähler calculus | A geometric derivative coupling neighbouring grades of a field on triangles or a cubical grid | [[notebook](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb)] · grid [[chapter](discrete_geometric_waves.md#appendix-operators-on-the-grid)] · electron [[chapter](standard_model.md#an-electron)] |
| GENERIC for nonequilibrium dynamics | Maps from energy and entropy gradients to rates of change | [[notebook](../examples/thermodynamics/generic/generic.ipynb)] · [[reference](#ref-27)] |

## Shared foundations

Working inside one algebra transfers competence in two distinct ways. At one level, sharing the algebra means that objects introduced in elementary geometry carry straight into advanced problems. By the time quaternions appear by name, a student of geometric algebra has already multiplied planes. Someone working with extensors may already have solved an eigenvalue problem on quaternions while fitting a bent bar.

At a deeper level, unrelated subjects perform the exact same algebraic calculation. Pulling a quadratic measurement back along a linear map requires only the forward map, never an inverse. In computer vision, pulling a sensor conic back through a pinhole camera builds the sight cone of rays even though the camera projects away depth. In general relativity, the identical pullback through a local coframe builds the spacetime metric from local rulers and clocks [[appendix](#quadratic-measurements)]. Treating the spacetime metric as a pulled-back map also keeps the algebra's fixed reference metric separate from the varying physical metric of spacetime [[appendix](#reference-and-physical-metrics)].

How much of an advanced subject arrives for free depends on which distinctions are built into elementary geometry from the start. A triangle in space [[chapter](orientation.md#orientation)] carries two independent notions of orientation: ordering its corners specifies a winding around its boundary, whereas choosing a positive side of its plane specifies a crossing direction through it. Reflected across a vertical mirror, a horizontal triangle keeps its upward-facing side uppermost while its corner winding reverses.

<p align="center"><a href="../examples/orientation/normals/normals.ipynb"><img src="../plots/normal_orientation.png" alt="A triangle's positive side, and the order of its corners, before and after a vertical mirror" width="603" /></a></p>

*A vertical mirror reflects a horizontal triangle. Teal arrows mark the upward side of the plane, while orange arrows show the corner winding and the right-hand normal derived from it [[notebook](../examples/orientation/normals/normals.ipynb)].*

Those same two orientations govern how differential forms are integrated across surfaces. Magnetic flux through a triangle is the integral of an ordinary two-form and takes its sign from the winding of the corners. Electric current crossing the triangle is the integral of a twisted two-form and takes its sign from the chosen positive side [[appendix](#ordinary-and-twisted-forms)].

Some of the apparent sophistication of advanced mathematics stems from an impoverished conception of elementary mathematics. When a common mathematical language is shaped across domains [[chapter](language.md)], the applications themselves reveal which distinctions belong at the outset. A distinction exposed by integrating electromagnetic fields then belongs right at the beginning, as part of the geometry of a triangle.

## Conclusion

Extending geometric algebra from multivectors to multilinear maps brings both general mathematical frameworks and specialized domain languages inside one shared foundation. Because the same oriented elements, products and pullbacks act across subjects, much of the machinery usually taught separately across advanced courses can be learnt once as elementary geometry.

That unification runs in both directions [[chapter](language.md)], because applications also expose the geometric distinctions that belong in the algebra's foundations from the start.

## Companion documents

- [On mathematical language](language.md): designing and testing a common mathematical language across fields.
- [Extensors through multiple lenses](multiple_lenses.md): how multilinear maps arise from partial products, transform under motions and assemble from dyads.
- [Why orientation](orientation.md): why geometric constructions and positive physical energies require intrinsic and extrinsic orientation.
- [The regressive product](regressive_product.md): how the regressive product pairs orientations, joins points, contracts fields and builds linear maps and their adjugates.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, contrasted with the matrix transpose, metric adjoint and Hermitian adjoint.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
- [Complementarity](complementarity.md): how complementary pairings extend across geometry, mechanics, estimation and physics.
- [Extensors and tensors](extensors_and_tensors.md): how extensors and tensors organize multilinear algebra differently in finite dimensions, worked out on rigid-body inertia and a mechanical hinge.
- [Fields and field maps](fields.md): arrays of additive extensors summed over site axes and coupled across discrete topologies.
- [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions, singular values and traces across grades, orientations and coupled site axes.
- [Discrete differential geometric algebra](ddga.md): calculus and physics on simplicial topologies built from the simplex gradient.
- [Discrete geometric waves](discrete_geometric_waves.md): explicit staggered symplectic leapfrog stepping for first-order wave equations, with edge rotors and compact mass directions.
- [Extensors and common practice](common_practice.md): recurring practical comparisons between conventional applied formulations and their extensor counterparts, grouped by domain.
- [Geometry and quantities](thermodynamics.md): equilibrium and transport thermodynamics in algebras extended with null directions for extensive quantities.
- [Coframe gravity](coframe_gravity.md): general relativity modelled through a linear coframe map and its Cartan connection.

---

## Appendices

### Forms and exterior algebra

A multilinear form is an extensor with scalar output. A constant force, for example, defines a one-form on displacements. Each force specifies a different measurement of work, while the pairing `force & displacement` [[chapter](regressive_product.md#electrodynamics)] is the same for every force and requires no metric.

A two-form on displacements is a linear measurement on oriented areas. For example, a uniform magnetic field `field` measures the flux through the parallelogram spanned by `u` and `v`. Exchanging the displacements reverses their join [[chapter](regressive_product.md#electrodynamics)] and hence the sign of the flux.

```python
patch = u & v                       # [] Antibivector-
reading = field & u                 # [] Vector+
field & patch == reading & v        # [] Scalar+
```

Contracting the two-form with `u` gives a one-form on the remaining displacement `v`. Because the same regressive product constructs the patch, contracts the field and evaluates the measurement, the two calculations agree by associativity.

A k-form is determined by its readings on a basis of oriented k-dimensional elements. Each basis blade has a complement [[chapter](regressive_product.md#appendix-complementary-grades-and-the-unit-volume)], so these readings are the coefficients of a single multivector. The outer product multiplies lower-grade forms into higher-grade ones, such as two one-forms into a two-form.

Scalar-valued forms are one case of an extensor alongside maps that return other multivectors. A magnetic two-form assigns a scalar to an oriented area, whereas the curvature of a metric connection assigns a generator of rotation to an oriented area [[appendix](#tensors-and-tensor-algebra)]. Both are linear extensors acting on the same kind of geometric argument.

### Differential forms and flux

A differential form assigns an exterior form to the tangent space at each point, varying across space [[reference](#ref-8)]. The same oriented patch placed at different locations therefore gives different readings, and integrating those local measurements over a surface gives the total flux. On a triangulated domain, the same geometric pairing evaluates magnetic flux directly across faces [[notebook](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb)].

When a surface deforms, a measurement on the deformed surface can be taken back to the original one. If `areas` maps each patch to its new oriented area, the adjugate [[chapter](adjugate.md)] pulls the flux measurement back across that map.

```python
pulled_back = areas.adjugate()(field)             # [] Bivector+
pulled_back & patch == field & areas(patch)       # [] Scalar+
```

In an area transport example [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)], flattening a cube to zero volume preserves horizontal face areas while collapsing every patch aligned with the flattening direction to zero area. The pulled-back form vanishes on those collapsed patches, without needing an inverse or a metric.

The same flux can also be measured along the boundary. Locally, the magnetic field is the exterior derivative of a one-form, the vector potential, so the magnetic flux through a patch equals the circulation of the potential around its boundary.

On a triangulated surface [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)], the edge circulations form a cochain whose oriented sum around each triangle gives its flux. Taking those sums over all faces is the coboundary [[chapter](ddga.md#the-fundamental-theorem-one-degree-up)] of discrete exterior calculus [[reference](#ref-26)], where shared edges between consistently oriented neighbours cancel from the total flux over a region.

### Ordinary and twisted forms

A line segment in a plane admits two kinds of orientation [[chapter](orientation.md#inner-and-outer-orientation)]. On a conducting sheet, for example, the sign of a voltage along the segment depends on which endpoint comes first, whereas the sign of a current crossing it depends on which side counts as positive.

Reflecting across the line through the endpoints fixes both endpoints and exchanges the two sides, so inferring a positive side from the order of the endpoints requires a choice of handedness for the sheet. In exterior calculus, an ordinary one-form integrated over the segment gives the voltage along it, whereas a twisted one-form gives the current across it, as Bossavit develops through inner and outer orientations [[reference](#ref-9)].

In the oriented algebra, the distinction already arises in how the line is constructed [[chapter](orientation.md#orientation)]. Joining the endpoints gives a direction along the segment, while the sign of a line equation distinguishes its two sides.

Formally, a twisted differential form takes values in the orientation line of the ambient space at each point, as Cattaneo sets out [[reference](#ref-30)]. Once the sheet has a chosen handedness, an ordinary one-form can represent the current locally. Reversing the handedness negates that representative and also reverses the traversal order for a fixed crossing direction, so the two signs cancel in the physical current.

Under the regressive pairing [[chapter](regressive_product.md#appendix-complementary-grades-and-the-unit-volume)], extrinsic elements represent ordinary forms and intrinsic elements represent twisted forms. Each intrinsic factor in an outer product [[chapter](orientation.md#orientation-across-products)] contributes an extra minus sign under reflection, so two such signs cancel and reproduce the familiar rule that the exterior product of two twisted forms is an ordinary form.

In spacetime electrodynamics [[chapter](complementarity.md#electrodynamics-and-crystal-optics)], the field strength is an ordinary two-form and the excitation is a twisted two-form. The field strength already measures fluxes and voltages without a metric, while the constitutive law mapping it to the excitation brings in the spacetime metric in vacuum [[reference](#ref-10)] and the response of the medium in matter [[notebook](../examples/electromagnetism/fresnel/fresnel.ipynb)].

### Bilinear forms and physical responses

Bilinear forms and physical response maps are organized by how they behave when their two arguments are exchanged, a test expressed directly by comparing a map with its adjugate [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)].

Symmetric responses equal their own adjugate. In linear elasticity, for example, Cauchy stress gives a symmetric pairing on cut planes [[notebook](../examples/mechanics/stress/stress.ipynb)]. A stiffness maps strain to stress [[reference](#ref-29)], so pairing that stress with a second strain forms a symmetric bilinear map whose value on a strain paired with itself equals twice the elastic energy density. That symmetric stiffness determines the speeds and polarizations of elastic waves [[notebook](../examples/mechanics/crystal_waves/crystal_waves.ipynb)].

Antisymmetric responses equal the negative of their adjugate. On a space of positions and momenta [[chapter](complementarity.md#state-changes-and-conjugate-potentials)], the symplectic form measures an oriented area spanned by two changes of state, so exchanging the two changes reverses its sign.

Mixed responses decompose into symmetric and antisymmetric parts under the adjugate. In coupled transport [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)], an electric field and a temperature gradient each drive both charge current and heat current. In a carrier model with positive mobilities, the symmetric part gives nonnegative dissipation, while reversing the magnetic field carries the response to its adjugate for these equal-parity transport processes [[reference](#ref-28)].

### Matrices and linear algebra

Any linear map between finite-dimensional multivector spaces can be assembled from linear measurements on its input space paired with elements of its output space. In projective geometry, for instance, a plane measures a point by the regressive product, and multiplying that scalar reading by a fixed direction gives a rank-one map whenever both factors are nonzero.

```python
dyad = direction * (plane & Antivector)               # [] Antivector- <- Antivector-
```

Choosing an independent measurement for each basis element specifies each basis image separately, so sums of such dyads construct every linear map between the two spaces. Taking products of independent measurements across several arguments extends the same construction to multilinear maps [[chapter](multiple_lenses.md#3-the-mathematical-lens)].

The dual map pulls a linear measurement on the output back to a measurement on the input by composition [[reference](#ref-3)]. Represented by complementary elements, that metric-free pullback is the adjugate [[chapter](adjugate.md)], whereas the metric adjoint transfers a map across inner products [[reference](#ref-3)]. In paired orthonormal Euclidean bases, both operations yield the same matrix transpose.

A linear map on vectors extends to every higher grade by acting on each factor of an outer product. That extension, the outermorphism [references: [1](#ref-1), [2](#ref-2)], describes how oriented elements move under the map. On the top grade it gives the determinant, and on the grade immediately below it gives the transport of oriented facets, including area transport through a collapse [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)].

Unlike an outermorphism, a general linear extensor can also change grade. A spacetime metric [[chapter](coframe_gravity.md#rulers-clocks-and-the-coframe)] in four dimensions maps a grade-three displacement to a grade-one measurement. In vibration analysis [[chapter](geometric_linear_algebra.md#normal-modes-of-a-suspended-plate)], stiffness and inertia can be compared in one generalized eigenproblem because both act between the same two spaces.

### Tensors and tensor algebra

A tensor on a finite-dimensional vector space is specified by its multilinear action on vectors and dual vectors. In geometric algebra, those arguments are represented by grade-one elements and their complements [[chapter](regressive_product.md#appendix-linear-maps-and-dual-pullbacks)]. Multiplying scalar readings on independent arguments forms a tensor product, and contracting an argument with one of the complementary kind takes a trace.

An additional output can always be supplied as an input of the complementary kind: because a vector is determined uniquely by the collection of all linear measurements on it, supplying that measurement as an extra argument preserves the complete result. Both directions of this equivalence are worked out in the comparison with tensors [[chapter](extensors_and_tensors.md#appendix-single-output-maps-and-finite-dimensional-duality)].

The same multilinear construction applies directly to higher grades and mixed-grade subspaces [[reference](#ref-4)]. For instance, combining an antisymmetric pair of displacements into one oriented area lets the Riemann curvature of a torsion-free metric connection map each area linearly to an infinitesimal rotation generator [[reference](#ref-6)]. Pair-exchange symmetry then remains a property of that linear map itself.

In the surface deformation fit [[section](#multilinear-maps)], a rotation is represented by a unit rotor inside the four-dimensional even subalgebra of three-dimensional Euclidean space, so the alignment score defines a symmetric bilinear extensor on that mixed-grade subspace.

```python
alignment = edges.dot(Rotor >> rest_edges)            # [...] Scalar+ <- (Rotor+, Rotor+)
```

Summing the weighted alignment scores over the edges incident on each vertex [[reference](#ref-5)] produces one quadratic form per vertex on rotors, whose leading unit eigenvector yields the best-fitting rotation directly [[chapter](geometric_linear_algebra.md#appendix-proper-rotations-on-a-rotor-subspace)].

### Quadratic measurements

A quadratic form assigns a scalar to an element by supplying it to both arguments of a symmetric bilinear map. In three-dimensional projective vision, for example, an ellipse on a camera sensor defines a conic whose homogeneous quadratic equation pulls back through the camera projection to the cone of scene rays passing through that ellipse. Before dividing by image weight, the cone gives the same quadratic reading on a weighted scene point as the conic gives on its image. In a planar multi-view reconstruction example [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], the same pullback lifts a squared transverse pixel cost on the sensor line into a sight cone vanishing along each landmark's sight line.

In general relativity [[chapter](coframe_gravity.md#rulers-clocks-and-the-coframe)], a linear coframe converts coordinate steps into displacements measured by local rulers and clocks. Pulling the local Lorentzian metric back through that coframe gives a spacetime metric whose quadratic reading on any coordinate step equals the squared interval of the corresponding local displacement.

In both calculations, a quadratic measurement pulls back along a linear map acting on both arguments, and moving one occurrence across the regressive pairing produces its adjugate [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)].

```python
cone = camera.adjugate()(conic(camera))             # [] Vector+ <- Antivector-
metric = coframe.adjugate()(coframe.dual_inverse()) # [] Vector+ <- Antivector-
```

The coframe is invertible while a pinhole camera drops a dimension, yet the same pullback works for both because pulling a measurement back requires only the forward map. The dual pushforward also appears in camera self-calibration, where projecting the dual absolute quadric yields the dual image of the absolute conic in each view [[reference](#ref-25)].

### Reference and physical metrics

The geometric product uses a fixed reference metric on the generating vector space, whereas a physical metric can vary from point to point within that same algebra. In the Kerr geometry [[notebook](../examples/relativity/kerr/kerr_metric.ipynb)], for instance, the physical metric at each event maps a displacement to a linear measurement of displacements.

A linear coframe [[chapter](coframe_gravity.md#rulers-clocks-and-the-coframe)] produces the same quadratic pairing by carrying each displacement into the frame of a local observer, while gauge theory gravity [[notebook](../examples/relativity/kerr/kerr.ipynb)] relates the two frames through a position gauge field on a flat Minkowski background [[reference](#ref-7)]. Comparing all three formulations on the exterior Kerr domain [[notebook](../examples/relativity/kerr/kerr_comparison.ipynb)] produces the same light rays and polarization images around a spinning black hole.

Even where all three agree on intervals, they differ in the orientation information they retain. Reversing one local ruler flips the sign of the coframe determinant [[chapter](representations.md#the-coframe-and-the-metric)] while leaving the quadratic metric unchanged, so defining an oriented volume from the metric alone requires an extra choice of orientation.

### States and measurements

A linear extensor can represent a state transition, a measurement on states, or a projector onto a code space. In quantum process tomography [[notebook](../examples/quantum/process_tomography/process_tomography.ipynb)], a qubit state in the Bloch ball is represented by a weighted point, and a plane reads an outcome probability by pairing with that point. A quantum channel then acts as a linear map sending input points to output points, realizing the Pauli transfer matrix formalism directly [[reference](#ref-22)].

In polarization optics [[notebook](../examples/relativity/kerr/kerr.ipynb)], a linear coherency map on the observer's screen represents the polarization state of light in the Jones and Stokes formalisms [[reference](#ref-23)]. Pairing an analyzer direction with its image under that map gives the transmitted intensity directly.

On a multi-qubit register [[notebook](../examples/quantum/two_spins/two_spins.ipynb)], compatible measurements define a joint subspace of states. In a stabilizer code [[notebook](../examples/quantum/stabilizer/stabilizer.ipynb)], commuting operators fix a common coding eigenspace [[reference](#ref-24)], and multiplying their commuting projectors builds the projector onto the code space directly.

### Octonion multiplication

Even a nonassociative multiplication rule can be represented inside an associative geometric algebra as a bilinear extensor. Because octonion multiplication is nonassociative [[reference](#ref-21)], the octonions cannot appear as a subalgebra under the associative geometric product itself.

In an octonion construction [[notebook](../examples/math/octonions/octonions.ipynb)], an octonion is represented by a scalar and a vector in seven dimensions whose basis vectors square to minus one. A fixed trivector encodes the seven oriented triples of imaginary units that define the multiplication table. Multiplying the geometric product of the two inputs by one minus that trivector and keeping the scalar and vector parts yields the octonion product.

Fixing one argument produces a linear map on the eight-dimensional space, though composing two such maps need not match multiplication by the product of the two fixed arguments. The rotations preserving this multiplication table form the exceptional group G₂ [[notebook](../examples/math/g2_rolling/g2_rolling.ipynb)], while allowing distinct rotations on the two inputs and the output exhibits Spin(8) triality [[notebook](../examples/math/triality/triality.ipynb)].

## References

1. <a id="ref-1"></a>[*The Design of Linear Algebra and Geometry*](https://davidhestenes.net/geocalc/pdf/DLAandG.pdf) (David Hestenes, *Acta Applicandae Mathematicae*, 1991).
2. <a id="ref-2"></a>[*Geometric Algebra for Computer Science: An Object-Oriented Approach to Geometry*](https://geometricalgebra.org/downloads/ga4cs_chapter1.pdf) (Leo Dorst, Daniel Fontijne and Stephen Mann, Morgan Kaufmann, 2007; open Chapter 1).
3. <a id="ref-3"></a>[*Linear Algebra Done Right*](https://linear.axler.net/LADR4e.pdf) (Sheldon Axler, 4th ed., 2024).
4. <a id="ref-4"></a>[*A Unified Language for Mathematics and Physics*](https://davidhestenes.net/geocalc/pdf/UnifiedLang.pdf) (David Hestenes, in *Clifford Algebras and Their Applications in Mathematical Physics*, 1986).
5. <a id="ref-5"></a>[*As-Rigid-As-Possible Surface Modeling*](https://igl.ethz.ch/projects/ARAP/arap_web.pdf) (Olga Sorkine and Marc Alexa, *Symposium on Geometry Processing*, 2007).
6. <a id="ref-6"></a>[*Curvature Calculations with Spacetime Algebra*](https://davidhestenes.net/geocalc/pdf/Curv_cal.pdf) (David Hestenes, *International Journal of Theoretical Physics*, 1986).
7. <a id="ref-7"></a>[*Gravity, gauge theories and geometric algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran and Stephen Gull, *Philosophical Transactions of the Royal Society A*, 1998; arXiv, 2004).
8. <a id="ref-8"></a>[*Lecture Notes on General Relativity*](https://arxiv.org/pdf/gr-qc/9712019) (Sean M. Carroll, 1997).
9. <a id="ref-9"></a>[*Discretization of Electromagnetic Problems: The "Generalized Finite Differences" Approach*](https://people.math.ethz.ch/~hiptmair/Courses/CEM/BOS05c.pdf) (Alain Bossavit, *Handbook of Numerical Analysis*, 2005).
10. <a id="ref-10"></a>[*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin and Yuri N. Obukhov, 2006).
11. <a id="ref-11"></a>[*A Mathematical Introduction to Robotic Manipulation*](https://www.cds.caltech.edu/~murray/books/MLS/pdf/mls94-complete.pdf) (Richard M. Murray, Zexiang Li and S. Shankar Sastry, 1994).
12. <a id="ref-12"></a>[*Erlangen Programme at Large 3.1: Hypercomplex Representations of the Heisenberg Group and Mechanics*](https://arxiv.org/pdf/1005.5057) (Vladimir V. Kisil, 2010).
13. <a id="ref-13"></a>[*On Quaternions*](https://www.maths.tcd.ie/pub/HistMath/People/Hamilton/Quatern2/Quatern2.pdf) (William Rowan Hamilton, *Philosophical Magazine*, 1844–1850).
14. <a id="ref-14"></a>[*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles G. Gunn, 2011).
15. <a id="ref-15"></a>[*Lie groups as spin groups*](https://davidhestenes.net/geocalc/pdf/LGasSG.pdf) (Chris Doran, David Hestenes, Frank Sommen and Nadine Van Acker, *Journal of Mathematical Physics*, 1993).
16. <a id="ref-16"></a>[*Trigonometry of spacetimes: a new self-dual approach to a curvature/signature (in)dependent trigonometry*](https://arxiv.org/pdf/math-ph/9910041) (Francisco J. Herranz, Ramón Ortega and Mariano Santander, *Journal of Physics A*, 2000).
17. <a id="ref-17"></a>[*Generalized Homogeneous Coordinates for Computational Geometry*](https://davidhestenes.net/geocalc/pdf/CompGeom-ch2.pdf) (Hongbo Li, David Hestenes and Alyn Rockwood, in *Geometric Computing with Clifford Algebras*, 2001).
18. <a id="ref-18"></a>[*Taut and Dupin Submanifolds*](https://library.slmath.org/books/Book32/files/cecil.pdf) (Thomas E. Cecil, in *Tight and Taut Submanifolds*, MSRI Publications, 1997).
19. <a id="ref-19"></a>[*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, 2003).
20. <a id="ref-20"></a>[*Lectures on twistor theory*](https://arxiv.org/pdf/1712.02196) (Tim Adamo, *PoS Modave2017*, 2018).
21. <a id="ref-21"></a>[*The Octonions*](https://arxiv.org/pdf/math/0105155) (John C. Baez, *Bulletin of the American Mathematical Society*, 2002).
22. <a id="ref-22"></a>[*Introduction to Quantum Gate Set Tomography*](https://arxiv.org/pdf/1509.02921) (Daniel Greenbaum, 2015).
23. <a id="ref-23"></a>[*Polarimetric characterization of light and media*](https://arxiv.org/pdf/2002.04105) (José J. Gil, *European Physical Journal Applied Physics*, 2007, revised 2020).
24. <a id="ref-24"></a>[*Stabilizer Codes and Quantum Error Correction*](https://arxiv.org/pdf/quant-ph/9705052) (Daniel Gottesman, Caltech Ph.D. thesis, 1997).
25. <a id="ref-25"></a>[*Self-Calibration Supported Robust Projective Structure-from-Motion*](https://arxiv.org/pdf/2007.02045) (Rui Gong, Danda Pani Paudel, Ajad Chhatkuli and Luc Van Gool, 2020).
26. <a id="ref-26"></a>[*Discrete Exterior Calculus*](https://arxiv.org/pdf/math/0508341) (Mathieu Desbrun, Anil N. Hirani, Melvin Leok and Jerrold E. Marsden, 2005).
27. <a id="ref-27"></a>[*GENERIC: Review of Successful Applications and a Challenge for the Future*](https://arxiv.org/pdf/1810.08470) (Hans Christian Öttinger, 2018).
28. <a id="ref-28"></a>[*Onsager Relations in Coupled Electric, Thermoelectric and Spin Transport: The Ten-Fold Way*](https://arxiv.org/pdf/1207.1629) (Philippe Jacquod, Robert S. Whitney, Jonathan Meair and Markus Büttiker, *Physical Review B*, 2012).
29. <a id="ref-29"></a>[*The constitutive tensor of linear elasticity: its decompositions, Cauchy relations, null Lagrangians, and wave propagation*](https://arxiv.org/pdf/1208.1041) (Yakov Itin and Friedrich W. Hehl, 2012).
30. <a id="ref-30"></a>[*Notes on Manifolds*](https://user.math.uzh.ch/cattaneo/manifoldsFS15.pdf) (Alberto S. Cattaneo, 2018).
31. <a id="ref-31"></a>[*A Beginner's Guide to 6-D Vectors (Part 1)*](https://bleyer.org/files/A%20Beginner%27s%20Guide%20to%206-D%20Vectors%20-%20Feathersone%20%28IEEE%2C%202010%29.pdf) (Roy Featherstone, *IEEE Robotics & Automation Magazine*, 2010).
