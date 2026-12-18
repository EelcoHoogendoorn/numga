# Algebraic unification

Geometric algebra unifies a wide variety of mathematical systems, including complex numbers and quaternions, within a common algebra of multivectors and their products.

This document explores how far that unification extends when the algebra also includes multilinear maps between its subspaces. Much of the mathematics usually taught separately in subjects such as linear algebra, tensor algebra and the calculus of differential forms can then be learnt once as part of the algebra itself.

## Multivectors and their products

Complex numbers and quaternions are often introduced as separate number systems, each with its own rules of multiplication. In geometry they serve much the same purpose, since multiplying unit complex numbers composes rotations in a plane and multiplying unit quaternions composes rotations in space.

Both rules follow from the geometric product of vectors [[reference](#ref-2)]. In a Euclidean plane, perpendicular unit vectors x and y each square to one and reversing their order in a product changes its sign. The square of xy is therefore minus one, so xy can serve as the imaginary unit.

Adding a third perpendicular unit vector z gives two more planes with imaginary units of their own, yz and zx. Each coordinate plane has a copy of the complex numbers, and all three share the same real axis.

The multiplication of imaginary units from different planes follows just as readily. In (xy)(yz), for example, the adjacent factors y multiply to one, leaving xz. Reversing the order of the bivectors gives zx, the negative of xz.

Together with the scalars, these three bivectors span the quaternion algebra. Quaternion multiplication allows rotations in different planes to be composed, while still reducing to complex multiplication within any one plane.

Even in two dimensions a change of signature [[chapter](representations.md)] gives a different number system. Replacing y by a perpendicular time direction t of square minus one makes xt square to plus one, giving the split-complex numbers.

These examples illustrate the programme of unification advocated by Hestenes [[reference](#ref-4)]. A single rule for multiplying vectors supplies the multiplication tables of a variety of familiar algebras.

| Mathematical system | Representation by multivectors | Further reading |
| --- | --- | --- |
| Exterior algebra | Multivectors of all grades with the outer product | [[appendix](#forms-and-exterior-algebra)] |
| Complex, split-complex and dual numbers | Even subalgebras of `x+ y+`, `x+ t-` and `x+ w0`, respectively | [[reference](#ref-12)] |
| Quaternions and biquaternions | Even subalgebras of `x+ y+ z+` and `x+ y+ z+ t-`, respectively | [[reference](#ref-13)] |
| Pauli algebra | Algebra of three-dimensional space, also the even subalgebra of spacetime | [[reference](#ref-19)] |
| Dual quaternions | Even subalgebra of `w0 x+ y+ z+`, with unit motors for rigid motions | [[reference](#ref-14)] |
| Lie algebras of rotations and boosts | Bivectors under the commutator | [[reference](#ref-15)] |

Multivectors also provide a natural representation for the objects of more specialized geometries. In three-dimensional projective geometry, for instance, the six Plücker coordinates of a line are the coefficients of the join of two points on it, up to scale.

| Specialized geometry | Representation by multivectors | Further reading |
| --- | --- | --- |
| Plücker line geometry | Projective lines given by meets of planes or joins of points | [[chapter](regressive_product.md)] · [[reference](#ref-14)] |
| Cayley–Klein geometries | Projective spaces of different metric signatures | [[reference](#ref-16)] |
| Conformal geometry | Points on the null cone and versors acting on them | [[reference](#ref-17)] |
| Lie sphere geometry | Null directions representing oriented spheres and null two-planes representing contact | [[reference](#ref-18)] |

## Multilinear maps

The quaternions used to compose rotations can themselves be the unknowns of a linear algebra problem. When a bar bends [[notebook](../examples/surfaces/arap/arap.ipynb)], for example, one end may turn through a right angle while the other remains clamped. Comparing the surface of the bar before and after bending gives an estimate of how much each part has turned.

On a triangulated surface the edges meeting at a vertex give a local picture of the deformation. If the neighbourhood moves rigidly, a single rotation aligns all the original edges with their new directions. Where the angles between edges change, a rotation can still be fitted to the edges collectively [[reference](#ref-5)].

The inner product of a rotated edge with its deformed counterpart measures how well the two align. Rotating the edge involves multiplying it on one side by a unit quaternion, the rotor, and on the other by its reverse. The alignment therefore depends quadratically on the rotor.

Multiplying on one side by a first quaternion and on the other by the reverse of a second gives a symmetric bilinear map, linear in each quaternion separately. Supplying the same quaternion to both arguments recovers the alignment score.

Each edge contributes a map on the same four-dimensional space, so the maps can be added before any rotation has been chosen. Maximizing the resulting quadratic form over the unit quaternions is an eigenvalue problem [[chapter](geometric_linear_algebra.md#proper-rotations-on-a-rotor-subspace)]. Its leading eigenvector gives the best-fitting rotation directly [[notebook](../examples/surfaces/arap/arap.ipynb)].

Multilinear maps between subspaces of the algebra are extensors [[chapter](multiple_lenses.md)]. The products of the algebra are themselves multilinear, and remain so when some of their arguments are fixed. In finite dimensions, sums of such products suffice to construct every multilinear map between these spaces [[chapter](multiple_lenses.md#3-the-mathematical-lens)].

## Forms and measurements

In fitting a rotation, the edges are given and the quaternion varies. The edges themselves can just as readily be the arguments of a map. For example, two displacements along adjacent sides of a parallelogram determine an oriented area.

A uniform magnetic field measures the flux through the parallelogram as a linear function of that area. Expressing the area as the join of the two displacements [[chapter](regressive_product.md#electrodynamics)] makes the flux linear in each displacement separately. Exchanging them reverses the orientation of the area and hence the sign of the flux.

In exterior calculus such an alternating bilinear measurement is a two-form. Its alternating character follows from the construction of the area, independently of the field used to measure it.

In a varying magnetic field the same small patch can give different readings at different locations. A smoothly varying choice of two-form at each point is a differential two-form, and integrating these local measurements over the surface gives the total flux.

The freedom to choose the arguments of a map from any subspace of the algebra thus accommodates a quadratic form on quaternions as readily as an alternating form on displacements. The same products that supply the number systems of geometry also supply the means to do linear algebra on them.

| Mathematical framework | Representation by extensors | Further reading |
| --- | --- | --- |
| Linear algebra | Maps of one argument between chosen multivector spaces | [[appendix](#matrices-and-linear-algebra)] |
| Tensor algebra | Multilinear maps on vectors and their duals, with products and contractions | [[appendix](#tensors-and-tensor-algebra)] |
| Forms | Scalar-valued multilinear maps and fields of such maps | [[appendix](#forms-and-exterior-algebra)] |
| Octonions | A bilinear multiplication involving a fixed trivector and a projection | [[appendix](#octonion-multiplication)] · [[reference](#ref-21)] |
| Discrete exterior calculus | Coboundary maps on cochains | [[chapter](ddga.md)] · [[reference](#ref-26)] |

## Specialized languages

Specialized algebraic languages often arise from the need to combine several related calculations. A gripper bending one end of the bar, for example, moves that end through space as it turns it. Both the force and the torque exerted by the gripper contribute to the power supplied to the bar.

Featherstone's spatial vector algebra combines the two contributions to power in a single product [[reference](#ref-31)]. A spatial velocity combines angular and linear velocity, while a spatial force combines torque and force.

The distinction between the two spaces is already visible in the geometry of a line. A rotation about the line and a force along it can have the same six Plücker coordinates up to scale, yet a mirror containing the line reverses the rotation and leaves the force unchanged.

The two orientations of a line [[chapter](orientation.md#a-line-in-a-mirror)] give the motion and force spaces of spatial vector algebra, and the regressive product gives their power pairing. The inertia of a rigid body [[chapter](extensors_and_tensors.md#from-momentum-to-inertia)] is a linear extensor between these spaces, mapping its velocity to its momentum.

| Specialized language | Representation by extensors | Further reading |
| --- | --- | --- |
| Spatial vector algebra | Inertia as a map from motions to momenta, both spatial cross products as commutators | [[notebook](../examples/mechanics/articulated/articulated.ipynb)] · [[reference](#ref-31)] |
| Spinor representations of Clifford algebras | Pauli and Dirac matrices as left multiplication on spinors | [[notebook](../examples/math/extensor_representations/extensor_representations.ipynb)] · [[reference](#ref-19)] |
| Twistor theory | Bilinear maps for incidence with an event and recovery of a light ray from its twistor | [[notebook](../examples/relativity/twistors/twistors.ipynb)] · [[reference](#ref-20)] |
| Pauli transfer matrix formalism | Qubit channels as linear maps on weighted points in the Bloch ball | [[appendix](#states-and-measurements)] · [[reference](#ref-22)] |
| Dirac–Kähler calculus | A geometric derivative coupling neighbouring grades of a field on triangles or a cubical grid | [[notebook](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb)] · grid [[chapter](discrete_geometric_waves.md#appendix-operators-on-the-grid)] · electron [[chapter](standard_model.md#an-electron)] |
| GENERIC for nonequilibrium dynamics | Maps from energy and entropy gradients to rates of change | [[notebook](../examples/thermodynamics/generic/generic.ipynb)] · [[reference](#ref-27)] |

## Shared foundations

By the time quaternions first come up by name, a student of geometric algebra may have had considerable practice multiplying them. Someone who has also learnt to work with extensors may even have solved an eigenvalue problem on quaternions in the course of bending a bar.

The same familiarity can extend across apparently unrelated subjects. In computer vision, for example, pulling the equation of an ellipse on a camera sensor back through the camera gives the cone of rays through that ellipse. In general relativity the same operation gives the spacetime metric by pulling the squared interval back through a local frame [[appendix](#quadratic-measurements)].

How much of the mathematics of a new subject comes for free depends in part on what counts as elementary geometry. A triangle in space [[chapter](orientation.md#orientation)] can be oriented by ordering its corners or by choosing a positive side of its plane. A vertical mirror reverses the winding of a horizontal triangle while leaving its upper side uppermost.

These same choices govern the integration of differential forms. For example, magnetic flux through the triangle is the integral of an ordinary two-form and takes its sign from the order of the corners. Electric current through it is the integral of a twisted two-form and takes its sign from the chosen side [[appendix](#ordinary-and-twisted-forms)].

Some of the apparent sophistication of advanced mathematics stems from an impoverished conception of elementary mathematics. In developing a common mathematical language [[chapter](language.md)], the applications themselves help determine which distinctions belong in its foundations. A distinction brought to light by the study of electromagnetism can then be taught as part of the geometry of a triangle.

## Conclusion

Multivectors and the geometric product unify a range of number systems and specialized geometries, including complex numbers, quaternions and projective lines, within a single algebra. Including multilinear maps between subspaces extends that unification to the operations acting on those objects. The same oriented elements and products then express general frameworks, such as linear algebra, tensor algebra and differential forms, alongside specialized languages including spatial vector algebra and spinor representations.

Because geometric objects and the maps between them share one algebra, techniques learnt in one setting transfer directly across subjects. Solving an eigenvalue problem on quaternions, reading fluxes on oriented triangles and pulling back quadratic measurements in vision or general relativity all use the same constructions. Much of the mathematics usually taught separately across advanced subjects can therefore be learnt once, while those applications in turn clarify which distinctions belong in elementary geometry.

---

## Appendices

### Forms and exterior algebra

A multilinear form is an extensor with scalar output [[reference](#ref-3)]. A constant force, for example, defines a one-form on displacements. Each force specifies a different measurement of work, while the pairing `force & displacement` [[chapter](regressive_product.md#electrodynamics)] is the same for every force and requires no metric.

A two-form on displacements is a linear measurement on oriented areas. For example, a uniform magnetic field `field` measures the flux through the parallelogram spanned by `u` and `v`. Exchanging the displacements reverses their join [[chapter](regressive_product.md#electrodynamics)] and hence the sign of the flux.

```python
patch = u & v                       # [] Antibivector-
reading = field & u                 # [] Vector+
field & patch == reading & v        # [] Scalar+
```

Contracting the two-form with `u` gives a one-form on the remaining displacement `v`. Because the same regressive product constructs the patch, contracts the field and evaluates the measurement, the two calculations agree by associativity.

A k-form is determined by its readings on a basis of oriented k-dimensional elements. Each basis blade has a complement [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)], so these readings are the coefficients of a single multivector. The outer product multiplies lower-grade forms into higher-grade ones, such as two one-forms into a two-form.

Scalar-valued forms are one case of an extensor alongside maps that return other multivectors. A magnetic two-form assigns a scalar to an oriented area. The curvature of a metric connection assigns a generator of rotation to an oriented area [[appendix](#tensors-and-tensor-algebra)]. Both are linear extensors on the same kind of geometric argument.

### Differential forms and flux

A differential form assigns an exterior form to the tangent space at each point, varying smoothly across the space [[reference](#ref-8)]. For a magnetic field [[notebook](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb)], this means that the same oriented patch placed at different locations can give different readings. The flux through a surface is the integral of the local measurements.

When a surface deforms, a measurement on the deformed surface can be taken back to the original one. If `areas` maps each patch to its new oriented area, the adjugate [[chapter](adjugate.md)] pulls the flux measurement back across that map.

```python
pulled_back = areas.adjugate()(field)             # [] Bivector+
pulled_back & patch == field & areas(patch)       # [] Scalar+
```

For example, flattening space onto a horizontal plane [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)] preserves a horizontal patch and collapses a vertical patch to a line. The pulled-back form vanishes on vertical patches because their projected area is zero. The pullback needs neither an inverse nor a metric.

The same flux can also be measured along the boundary. The magnetic field is locally the exterior derivative of a one-form, the vector potential. The magnetic flux through a patch equals the circulation of the potential around its boundary.

On a triangulated surface [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)], the edge circulations form a cochain. Their oriented sum around each triangle gives its flux. Taking these sums over all faces is the coboundary [[chapter](ddga.md#the-derivative-one-degree-up)] of discrete exterior calculus [[reference](#ref-26)]. When neighbouring faces are consistently oriented, their shared edge cancels from the total.

### Ordinary and twisted forms

A line segment in a plane admits two kinds of orientation [[chapter](orientation.md#inner-and-outer-orientation)]. On a conducting sheet, for example, the sign of a voltage along the segment depends on which endpoint comes first. The sign of a current across it depends on which side counts as positive.

A reflection in the line through the endpoints fixes both of them and exchanges the two sides. Inferring a positive side from the order of the endpoints requires a choice of handedness for the sheet.

In exterior calculus integrating an ordinary one-form over the segment gives the voltage along it. Integrating a twisted one-form over the same segment gives the current across it [[reference](#ref-9)].

In the oriented algebra the distinction already arises in the construction of the line [[chapter](orientation.md#orientation)]. The join of the endpoints gives a direction along it, while the sign of a line equation distinguishes its two sides.

A twisted differential form takes values in the orientation line of the ambient space at each point [[reference](#ref-30)]. Once the sheet has a chosen handedness, an ordinary one-form can represent the current. Reversing the handedness negates this one-form. For a fixed crossing direction it also reverses the order in which the segment is traversed, so the two signs cancel in the measured current.

With the regressive pairing [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)], extrinsic elements represent ordinary forms and intrinsic elements represent twisted forms. Each intrinsic factor in an outer product [[chapter](orientation.md#orientation-across-products)] contributes an extra minus sign under reflection. Two such signs cancel, giving the familiar rule that the exterior product of two twisted forms is an ordinary form [[reference](#ref-9)].

In spacetime electrodynamics [[chapter](complementarity.md#electrodynamics-and-crystal-optics)], the field strength is an ordinary two-form and the excitation a twisted two-form. The field strength already measures fluxes and voltages without a metric. The constitutive law mapping it to the excitation brings in the spacetime metric in vacuum [[reference](#ref-10)] and the response of the medium [[notebook](../examples/electromagnetism/fresnel/fresnel.ipynb)] in matter.

### Bilinear forms and physical responses

A material response can be measured by a bilinear form. In linear elasticity [[notebook](../examples/mechanics/stress/stress.ipynb)], for example, a stiffness maps strain to stress [[reference](#ref-29)]. Pairing the resulting stress with a second strain gives a scalar. For a stiffness derived from elastic energy the two strains can be exchanged freely. The same stiffness determines the speeds of elastic waves [[notebook](../examples/mechanics/crystal_waves/crystal_waves.ipynb)].

On a space of positions and momenta [[chapter](complementarity.md#state-changes-and-conjugate-potentials)], the symplectic form measures an oriented area spanned by two changes of state, so exchanging the changes reverses the sign. Both symmetry and antisymmetry can be expressed by comparing a map with its adjugate [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)].

In coupled transport [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)], for example, an electric field and a temperature gradient can each drive both a charge current and a heat current. In a carrier model with positive mobilities the symmetric part of the response gives nonnegative dissipation. Reversing the magnetic field takes the response to its adjugate for these equal-parity transport processes [[reference](#ref-28)].

### Matrices and linear algebra

A linear map can be assembled from measurements on its input space and elements of its output space. In projective geometry, for instance, a plane measures a point. Multiplying the reading by a fixed direction gives a map of rank one when the measurement and the direction are both nonzero.

```python
dyad = direction * (plane & Point)                    # [] Antivector- <- Antivector-
```

Choosing an independent measurement for each basis element allows the image of each to be specified separately. Sums of these maps give every linear map between the two spaces. Products of independent measurements on several arguments extend the construction to multilinear maps [[chapter](multiple_lenses.md#3-the-mathematical-lens)].

The reciprocity of screws [[chapter](common_practice.md#motion-and-force-in-robot-control)] is another example of a linear measurement [[reference](#ref-11)]. A twist combines angular and linear velocity, and a forque combines torque and force. Their regressive product gives the instantaneous power, which vanishes for a reciprocal pair.

The dual map takes a linear measurement on the output back to a measurement on the input by composition [[reference](#ref-3)]. Represented by complementary elements this pullback is the adjugate [[chapter](adjugate.md)], whereas the adjoint transfers a map across inner products [[reference](#ref-3)]. In paired orthonormal Euclidean bases both operations give the same transpose.

A linear map on vectors extends to other grades by acting on each factor of an exterior product. This extension, the outermorphism, describes how oriented elements move under the map [[reference](#ref-1)]. On the top grade of a space mapped to itself it gives the determinant. On the grade immediately below, it gives the transport of oriented facets, including area transport through a collapse [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)].

A general linear extensor can also change grade. A spacetime metric [[chapter](coframe_gravity.md#rulers-clocks-and-the-coframe)] in four dimensions, for example, maps a grade-three displacement to a grade-one measurement. In vibration analysis [[chapter](geometric_linear_algebra.md#normal-modes-of-a-suspended-plate)], stiffness and inertia can be compared because both act between the same two spaces.

### Tensors and tensor algebra

A tensor on a finite-dimensional vector space can be specified by its multilinear action on vectors and dual vectors. In geometric algebra these arguments can be represented by grade-one elements and their complements [[chapter](regressive_product.md#linear-maps-and-dual-pullbacks)]. Multiplying scalar readings on independent arguments gives a tensor product. Contracting an argument with one of the complementary kind takes a trace.

An additional output can be supplied as an input of the complementary kind. A vector is uniquely determined by the collection of all linear measurements on it, so supplying that measurement as an extra argument preserves the full result. This correspondence is developed in both directions alongside the comparison with tensors [[chapter](extensors_and_tensors.md#appendix-finite-dimensional-equivalence-and-single-output-maps)].

The same multilinear construction applies to other grades and to sums of grades [[reference](#ref-4)]. For instance, an antisymmetric pair of arguments can be combined into a single oriented area. The Riemann curvature of a torsion-free metric connection then assigns a generator of infinitesimal rotation to each area [[reference](#ref-6)]. The exchange symmetry between the two pairs of arguments remains a property of the map.

In the surface deformation fit [[section](#multilinear-maps)], the rotor lives in the mixed-grade even subalgebra `Even+` of three-dimensional space, so the alignment score defines a symmetric bilinear extensor on two mixed-grade arguments.

```python
alignment = edges.dot(Rotor >> rest_edges)            # [edges] Scalar+ <- (Even+, Even+)
```

Summing the weighted scores of the incident edges gives one quadratic form per vertex on `Even+` [[reference](#ref-5)], whose leading unit eigenvector gives a best-fitting rotation directly [[chapter](geometric_linear_algebra.md#proper-rotations-on-a-rotor-subspace)].

### Quadratic measurements

A quadratic form assigns a scalar to an element by supplying it to both arguments of a symmetric bilinear map. In camera alignment [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], for example, an ellipse on the sensor describes the uncertainty in a measured image position. Its quadratic equation in homogeneous coordinates defines a conic.

The rays through the ellipse trace out a cone in the scene. Before dividing by image weight, the cone's quadratic equation gives the same reading on a weighted scene point as the ellipse gives on its image.

In general relativity [[chapter](coframe_gravity.md#rulers-clocks-and-the-coframe)], a coframe converts coordinate steps into displacements measured by local rulers and clocks. The spacetime metric gives the same squared interval on a coordinate step as the local Lorentzian metric gives on the corresponding displacement.

In both calculations a quadratic measurement pulls back along a linear map acting on both arguments. Moving one occurrence across the pairing gives its adjugate [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)].

```python
cone = camera.adjugate()(conic(camera))             # [] Vector+ <- Antivector-
metric = coframe.adjugate()(coframe.dual_inverse()) # [] Vector+ <- Antivector-
```

The coframe is invertible, while a camera loses a dimension. The same construction works for both because pulling a measurement back requires only the forward map.

The dual construction also occurs in camera calibration. For example, projecting the dual absolute quadric gives the dual image of the absolute conic in each view [[reference](#ref-25)].

### Reference and physical metrics

The geometric product uses a metric on the generating vector space, whereas a physical metric can vary from point to point within the same algebra. In the Kerr geometry [[notebook](../examples/relativity/kerr/kerr_metric.ipynb)], for instance, the metric at each event maps a displacement to a linear measurement of displacements.

A coframe [[chapter](coframe_gravity.md#rulers-clocks-and-the-coframe)] gives the same pairing by converting each displacement to the frame of a local observer. In gauge theory gravity [[notebook](../examples/relativity/kerr/kerr.ipynb)], a position gauge field relates the two frames [[reference](#ref-7)]. A comparison of the three formulations [[notebook](../examples/relativity/kerr/kerr_comparison.ipynb)] gives the same rays and the same polarization images around a spinning black hole.

The equality of intervals leaves room for a difference in the information retained. Reversing one local ruler changes the sign of the coframe determinant [[chapter](representations.md#the-coframe-and-the-metric)] and preserves the metric. The sign of an oriented volume therefore requires a choice of orientation when only the metric is given.

### States and measurements

A linear map can represent a measurement on a state or a change of state. For instance, a polarization calculation [[notebook](../examples/relativity/kerr/kerr.ipynb)] represents the polarization of light by a coherency map on the observer's screen [[reference](#ref-23)]. Pairing an analyzer direction with its image under the map gives the transmitted intensity.

In quantum process tomography [[notebook](../examples/quantum/process_tomography/process_tomography.ipynb)], a state in the Bloch ball is represented by a point of unit weight. A plane reads the probability of an outcome on that point, and a channel maps the point to another state [[reference](#ref-22)].

On a quantum register [[notebook](../examples/quantum/two_spins/two_spins.ipynb)], several compatible measurements can specify a subspace of states. In a stabilizer code [[notebook](../examples/quantum/stabilizer/stabilizer.ipynb)], commuting operators specify a common eigenspace [[reference](#ref-24)]. Multiplying their commuting projectors gives the projector onto the code space.

### Octonion multiplication

A multiplication rule for a number system can itself be represented by an extensor. Octonion multiplication is nonassociative [[reference](#ref-21)], so the octonions cannot occur as a subalgebra under the geometric product.

In an octonion construction [[notebook](../examples/math/octonions/octonions.ipynb)], an octonion is represented by a scalar and a vector in seven dimensions whose basis vectors square to minus one. A trivector records the seven oriented triples of imaginary units that specify their multiplication table. The geometric product of the inputs is multiplied by one minus this trivector. Its scalar and vector parts together give the octonion product.

Fixing one argument gives a linear map on the eight-dimensional space. Composing two such maps need not give multiplication by the product of the two fixed arguments. The rotations that preserve the multiplication table form the group G₂ [[notebook](../examples/math/g2_rolling/g2_rolling.ipynb)]. Allowing distinct rotations of the two inputs and the output leads to triality [[notebook](../examples/math/triality/triality.ipynb)].

## Companion documents

- [On mathematical language](language.md): designing and testing a common mathematical language across fields.
- [Extensors through multiple lenses](multiple_lenses.md): how multilinear maps arise from partial products, transform under motions and assemble from dyads.
- [Why orientation](orientation.md): why geometric constructions and positive physical energies require intrinsic and extrinsic orientation.
- [The regressive product](regressive_product.md): how the regressive product pairs orientations, joins points, contracts fields and builds linear maps and their adjugates.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, contrasted with the matrix transpose and metric adjoint.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
- [Complementarity](complementarity.md): how complementary pairings extend across geometry, mechanics, estimation and physics.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
- [Fields and field maps](fields.md): arrays of additive extensors summed over site axes and coupled across discrete topologies.
- [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions, singular values and traces across grades, orientations and coupled site axes.
- [Discrete differential geometric algebra](ddga.md): calculus and physics on simplicial topologies built from the simplex gradient.
- [Discrete geometric waves](discrete_geometric_waves.md): explicit staggered symplectic leapfrog stepping for first-order wave equations, edge rotors and compact mass directions.
- [Extensors and common practice](common_practice.md): practical comparisons between conventional coordinate formulations and typed extensor constructions.
- [Geometry and quantities](thermodynamics.md): equilibrium and transport thermodynamics in algebras extended with null directions for extensive quantities.
- [Coframe gravity](coframe_gravity.md): general relativity modelled through a linear coframe map and its Cartan connection.
- `numga` documentation: [extensor syntax](../docs/extensor_syntax.md), [conventions](../docs/conventions.md), [moving maps](../tutorial/extensors/08-moving-maps.md) and [the adjugate](../tutorial/extensors/10-the-adjugate.md).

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
