# Algebraic unification

Geometric algebra unifies a wide variety of mathematical systems, including complex numbers and quaternions, within a common algebra of multivectors and their products.

Extending this algebra with multilinear maps between its subspaces considerably broadens the scope of that unification. This document examines how frameworks such as linear algebra, tensor algebra and differential forms fit within the combined system. Much of the mathematics usually taught separately in these subjects can be learnt once as part of the algebra itself.

## Multivectors and their products

Complex numbers describe rotations in a plane, and quaternions describe rotations in three-dimensional space. In geometric algebra the relation between these number systems follows from adding a single spatial dimension [[2]](#references).

In the Euclidean plane the product xy of two orthogonal unit vectors squares to minus one. Scalars and multiples of xy together form a copy of the complex numbers. Adding a third orthogonal unit vector z gives two more basis bivectors, yz and zx. Each squares to minus one, and multiplying any two distinct basis bivectors gives the third up to sign. Together with the scalars they form the quaternion algebra.

Varying the signature also changes the multiplication. For instance, replacing y by a time direction t gives a bivector xt of positive square. The table gives examples of how a choice of [space and grade](representations.md) accommodates both number systems and geometries.

| Mathematical system | Representation by multivectors |
| --- | --- |
| [Exterior algebra](#forms-and-exterior-algebra) | Multivectors of all grades with the outer product |
| Complex, split-complex and dual numbers [[12]](#references) | Even subalgebras of `x+ y+`, `x+ t-` and `x+ w0`, respectively |
| Quaternions and biquaternions [[13]](#references) | Even subalgebras of `x+ y+ z+` and `x+ y+ z+ t-`, respectively |
| Pauli algebra [[19]](#references) | Algebra of three-dimensional space, also the even subalgebra of spacetime |
| Dual quaternions [[14]](#references) | Even subalgebra of `w0 x+ y+ z+`, with unit motors for rigid motions |
| Plücker coordinates [[14]](#references) | Projective lines given by meets of planes or [joins of points](regressive_product.md) |
| Lie algebras of rotations and boosts [[15]](#references) | Bivectors under the commutator |
| Cayley–Klein geometries [[16]](#references) | Projective spaces of different metric signatures |
| Conformal geometry [[17]](#references) | Points on the null cone and versors acting on them |
| Lie sphere geometry [[18]](#references) | Null directions representing oriented spheres and null two-planes representing contact |
| [Twistors](../examples/relativity/twistors/twistors.ipynb) [[20]](#references) | Spinors of conformal spacetime |

## Multilinear maps

The products of geometric algebra also give maps between its subspaces. For example, the [join of two displacements](regressive_product.md) gives an oriented area and is linear in each displacement.

A uniform magnetic field measures the flux through that area. The flux is linear in the area and alternating in the two displacements. The same measurement can therefore be described as a [two-form](#forms-and-exterior-algebra).

Both the construction of the area and its measurement are examples of [extensors](multiple_lenses.md), multilinear maps between subspaces of the algebra. The arguments themselves can combine several grades. For instance, [fitting a rotation to a deformed surface](#tensors-and-tensor-algebra) involves a quadratic form on the very space that represents the quaternions.

Sums of products of multivectors suffice to construct [every such map](multiple_lenses.md#3-the-mathematical-lens) in finite dimensions. The table gives examples of the resulting range of constructions.

| Framework or construction | Representation by extensors |
| --- | --- |
| [Linear algebra](#matrices-and-linear-algebra) | Maps of one argument between chosen multivector spaces |
| [Tensor algebra](#tensors-and-tensor-algebra) | Multilinear maps on vectors and their duals, with products and contractions |
| [Forms](#forms-and-exterior-algebra) | Scalar-valued multilinear maps and fields of such maps |
| [Projective quadrics](#quadratic-measurements) [[25]](#references) | Symmetric maps from points to planes |
| [Pauli and Dirac matrices](../examples/math/extensor_representations/extensor_representations.ipynb) [[19]](#references) | Left multiplication acting on spinors |
| [Octonion multiplication](#octonion-multiplication) [[21]](#references) | A bilinear product involving a fixed trivector and a projection |
| [Quantum states and channels](#states-and-measurements) [[22]](#references) | Measurements on states and linear maps between state spaces |
| [Discrete exterior calculus](ddga.md) [[26]](#references) | Coboundary maps on cochains |
| Dirac–Kähler operator | One derivative with parts that raise and lower grade, on [triangles](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb) and on a [cubical grid](discrete_geometric_waves.md#appendix-operators-on-the-grid) |
| [Hamiltonian and dissipative dynamics](../examples/thermodynamics/generic/generic.ipynb) [[27]](#references) | Maps from energy and entropy gradients to rates of change |
| [Constitutive laws](#bilinear-forms-and-physical-responses) | Maps from strain to stress or from electromagnetic fields to excitations |

## Conclusion

By the time quaternions first come up by name, a student of geometric algebra may have had considerable practice multiplying them. Composing rotations with rotors in three dimensions involves precisely that multiplication.

The pullback of a quadratic form provides a similar example for extensors. In computer vision it gives the cone of rays through an ellipse on a camera sensor. In general relativity the same operation gives the [spacetime metric from a local frame](#quadratic-measurements).

Once a student has learnt geometric algebra and extensors, a good deal of the mathematics of other subjects comes for free.

Some of the apparent sophistication of advanced mathematics stems from an impoverished conception of elementary mathematics. A [triangle](orientation.md#orientation) in three-dimensional space already admits two orientations, an ordering of its corners and a choice of positive side for its plane. When integrated over the triangle, an [ordinary two-form](#ordinary-and-twisted-forms) takes its sign from the corner order, whereas a twisted two-form takes its sign from the chosen side.

The applications in turn influence the design of the [common mathematical language](language.md). A convention that seems immaterial in one subject can determine how readily the language accommodates another. The wider the range of applications developed together, the more each can contribute to that design.

## Appendices

### Forms and exterior algebra

A multilinear form is an extensor with scalar output [[3, §9B]](#references). A constant force, for example, defines a one-form on displacements. Each force specifies a different measurement of work, while the [pairing](regressive_product.md#electrodynamics) `force & displacement` is the same for every force and requires no metric.

A two-form on displacements is a linear measurement on oriented areas. For example, a uniform magnetic field `field` measures the flux through the parallelogram spanned by `u` and `v`. Exchanging the displacements reverses their [join](regressive_product.md#electrodynamics) and hence the sign of the flux.

```python
patch = u & v                       # [] Antibivector-
reading = field & u                 # [] Vector+
field & patch == reading & v        # [] Scalar+
```

Contracting the two-form with `u` gives a one-form on the remaining displacement `v`. Because the same regressive product constructs the patch, contracts the field and evaluates the measurement, the two calculations agree by associativity.

A k-form is determined by its readings on a basis of oriented k-dimensional elements. Each [basis blade has a complement](regressive_product.md#complementary-grades-and-the-unit-volume), so these readings are the coefficients of a single multivector. The outer product multiplies lower-grade forms into higher-grade ones, such as two one-forms into a two-form.

Scalar-valued forms are one case of an extensor alongside maps that return other multivectors. A magnetic two-form assigns a scalar to an oriented area. The [curvature of a metric connection](#tensors-and-tensor-algebra) assigns a generator of rotation to an oriented area. Both are linear extensors on the same kind of geometric argument.

### Differential forms and flux

A differential form assigns an exterior form to the tangent space at each point, varying smoothly across the space [[8, §1]](#references). For a [magnetic field](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb) this means that the same oriented patch placed at different locations can give different readings. The flux through a surface is the integral of the local measurements.

When a surface deforms, a measurement on the deformed surface can be taken back to the original one. If `areas` maps each patch to its new oriented area, the [adjugate](adjugate.md) pulls the flux measurement back across that map.

```python
pulled_back = areas.adjugate()(field)             # [] Bivector+
pulled_back & patch == field & areas(patch)       # [] Scalar+
```

For example, [flattening space onto a horizontal plane](../examples/mechanics/area_transport/area_transport.ipynb) preserves a horizontal patch and collapses a vertical patch to a line. The pulled-back form vanishes on vertical patches because their projected area is zero. The pullback needs neither an inverse nor a metric.

The same flux can also be measured along the boundary. The magnetic field is locally the exterior derivative of a one-form, the vector potential. The magnetic flux through a patch equals the circulation of the potential around its boundary.

On a [triangulated surface](../examples/surfaces/whitney_forms/whitney_forms.ipynb) the edge circulations form a cochain. Their oriented sum around each triangle gives its flux. Taking these sums over all faces is the [coboundary](ddga.md#the-derivative-one-degree-up) [[26]](#references). When neighbouring faces are consistently oriented, their shared edge cancels from the total.

### Ordinary and twisted forms

A line segment in a plane admits two kinds of [orientation](orientation.md#inner-and-outer-orientation). On a conducting sheet, for example, the sign of a voltage along the segment depends on which endpoint comes first. The sign of a current across it depends on which side counts as positive.

A reflection in the line through the endpoints fixes both of them and exchanges the two sides. Inferring a positive side from the order of the endpoints requires a choice of handedness for the sheet.

In exterior calculus integrating an ordinary one-form over the segment gives the voltage along it. Integrating a twisted one-form over the same segment gives the current across it [[9, §§4, 7]](#references).

In the oriented algebra the distinction already arises in the [construction of the line](orientation.md#orientation). The join of the endpoints gives a direction along it, while the sign of a line equation distinguishes its two sides.

A twisted differential form takes values in the orientation line of the ambient space at each point [[30, §9.7]](#references). Once the sheet has a chosen handedness, an ordinary one-form can represent the current. Reversing the handedness negates this one-form. For a fixed crossing direction it also reverses the order in which the segment is traversed, so the two signs cancel in the measured current.

With the [regressive pairing](regressive_product.md#complementary-grades-and-the-unit-volume), extrinsic elements represent ordinary forms and intrinsic elements represent twisted forms. Each intrinsic factor in an [outer product](orientation.md#orientation-across-products) contributes an extra minus sign under reflection. Two such signs cancel, giving the familiar rule that the exterior product of two twisted forms is an ordinary form [[9, §12.2]](#references).

In [spacetime electrodynamics](complementarity.md#electrodynamics-and-crystal-optics) the field strength is an ordinary two-form and the excitation a twisted two-form. The field strength already measures fluxes and voltages without a metric. The constitutive law mapping it to the excitation brings in the spacetime metric in vacuum [[10, §2]](#references) and the [response of the medium](../examples/electromagnetism/fresnel/fresnel.ipynb) in matter.

### Bilinear forms and physical responses

A material response can be measured by a bilinear form. In [linear elasticity](../examples/mechanics/stress/stress.ipynb), for example, a stiffness maps strain to stress [[29]](#references). Pairing the resulting stress with a second strain gives a scalar. For a stiffness derived from elastic energy the two strains can be exchanged freely. The same stiffness determines the speeds of [elastic waves](../examples/mechanics/crystal_waves/crystal_waves.ipynb).

On a [space of positions and momenta](complementarity.md#state-changes-and-conjugate-potentials), the symplectic form measures an oriented area spanned by two changes of state, so exchanging the changes reverses the sign. Both symmetry and antisymmetry can be expressed by comparing a map with its [adjugate](adjugate.md#pullbacks-symmetry-and-congruences).

In [coupled transport](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb), for example, an electric field and a temperature gradient can each drive both a charge current and a heat current. In a carrier model with positive mobilities the symmetric part of the response gives nonnegative dissipation. Reversing the magnetic field takes the response to its adjugate for these equal-parity transport processes [[28, §I]](#references).

### Matrices and linear algebra

A linear map can be assembled from measurements on its input space and elements of its output space. In projective geometry, for instance, a plane measures a point. Multiplying the reading by a fixed direction gives a map of rank one when the measurement and the direction are both nonzero.

```python
dyad = direction * (plane & Point)                    # [] Antivector- <- Antivector-
```

Choosing an independent measurement for each basis element allows the image of each to be specified separately. Sums of these maps give every linear map between the two spaces. Products of independent measurements on several arguments extend the [construction to multilinear maps](multiple_lenses.md#3-the-mathematical-lens).

The [reciprocity of screws](common_practice.md#motion-and-force-in-robot-control) is another example of a linear measurement [[11, Ch. 2, §5.3]](#references). A twist combines angular and linear velocity, and a forque combines torque and force. Their regressive product gives the instantaneous power, which vanishes for a reciprocal pair.

The dual map takes a linear measurement on the output back to a measurement on the input by composition [[3, §3F]](#references). Represented by complementary elements this pullback is the [adjugate](adjugate.md), whereas the adjoint transfers a map across inner products [[3, §7A]](#references). In paired orthonormal Euclidean bases both operations give the same transpose.

A linear map on vectors extends to other grades by acting on each factor of an exterior product. This extension, the outermorphism, describes how oriented elements move under the map [[1, §2]](#references). On the top grade of a space mapped to itself it gives the determinant. On the grade immediately below, it gives the transport of oriented facets, including [area transport through a collapse](../examples/mechanics/area_transport/area_transport.ipynb).

A general linear extensor can also change grade. A [spacetime metric](coframe_gravity.md#rulers-clocks-and-the-coframe) in four dimensions, for example, maps a grade-three displacement to a grade-one measurement. In [vibration analysis](geometric_linear_algebra.md#normal-modes-of-a-suspended-plate), stiffness and inertia can be compared because both act between the same two spaces.

### Tensors and tensor algebra

A tensor on a finite-dimensional vector space can be specified by its multilinear action on vectors and dual vectors. In geometric algebra these arguments can be represented by grade-one elements and their [complements](regressive_product.md#linear-maps-and-dual-pullbacks). Multiplying scalar readings on independent arguments gives a tensor product. Contracting an argument with one of the complementary kind takes a trace.

An additional output can be supplied as an input of the complementary kind. A vector is uniquely determined by the collection of all linear measurements on it, so supplying that measurement as an extra argument preserves the full result. [Extensors and tensors](extensors_and_tensors.md#appendix-finite-dimensional-equivalence-and-single-output-maps) develops this correspondence in both directions.

The same multilinear construction applies to other grades and to sums of grades [[4]](#references). For instance, an antisymmetric pair of arguments can be combined into a single oriented area. The Riemann curvature of a torsion-free metric connection then assigns a generator of infinitesimal rotation to each area [[6]](#references). The exchange symmetry between the two pairs of arguments remains a property of the map.

A mixed-grade example arises in [surface deformation](../examples/surfaces/arap/arap.ipynb) [[5]](#references). At each vertex a rotation is sought that best aligns the original edges with the deformed ones. The inner product of a deformed edge with its rotated original gives an alignment score.

Since the rotor acts on both sides of the original edge, the score is quadratic in the rotor. The corresponding symmetric bilinear map takes two arguments in the even subalgebra of three-dimensional space.

```python
alignment = edges.dot(Rotor >> rest_edges)            # [edges] Scalar+ <- (Even+, Even+)
```

Summing the weighted scores of the incident edges gives one quadratic form per vertex. Every unit element of this even subalgebra represents a proper rotation, so a unit eigenvector with the largest eigenvalue gives a [best-fitting rotation](geometric_linear_algebra.md#proper-rotations-on-a-rotor-subspace).

### Quadratic measurements

A quadratic form assigns a scalar to an element by supplying it to both arguments of a symmetric bilinear map. In [camera alignment](../examples/estimation/multiview/multiview_reconstruction.ipynb), for example, an ellipse on the sensor describes the uncertainty in a measured image position. Its quadratic equation in homogeneous coordinates defines a conic.

The rays through the ellipse trace out a cone in the scene. Before dividing by image weight, the cone's quadratic equation gives the same reading on a weighted scene point as the ellipse gives on its image.

In [general relativity](coframe_gravity.md#rulers-clocks-and-the-coframe), a coframe converts coordinate steps into displacements measured by local rulers and clocks. The spacetime metric gives the same squared interval on a coordinate step as the local Lorentzian metric gives on the corresponding displacement.

In both calculations a quadratic measurement pulls back along a linear map acting on both arguments. Moving one occurrence across the pairing gives its [adjugate](adjugate.md#pullbacks-symmetry-and-congruences).

```python
cone = camera.adjugate()(conic(camera))             # [] Vector+ <- Antivector-
metric = coframe.adjugate()(coframe.dual_inverse()) # [] Vector+ <- Antivector-
```

The coframe is invertible, while a camera loses a dimension. The same construction works for both because pulling a measurement back requires only the forward map.

### Reference and physical metrics

The geometric product uses a metric on the generating vector space, whereas a physical metric can vary from point to point within the same algebra. In the [Kerr geometry](../examples/relativity/kerr/kerr_metric.ipynb), for instance, the metric at each event maps a displacement to a linear measurement of displacements.

A [coframe](coframe_gravity.md#rulers-clocks-and-the-coframe) gives the same pairing by converting each displacement to the frame of a local observer. In [gauge theory gravity](../examples/relativity/kerr/kerr.ipynb) a position gauge field relates the two frames [[7, §5.3]](#references). A [comparison of the three formulations](../examples/relativity/kerr/kerr_comparison.ipynb) gives the same rays and the same polarization images around a spinning black hole.

The equality of intervals leaves room for a difference in the information retained. Reversing one local ruler changes the sign of the [coframe determinant](representations.md#the-coframe-and-the-metric) and preserves the metric. The sign of an oriented volume therefore requires a choice of orientation when only the metric is given.

### States and measurements

A linear map can represent a measurement on a state or a change of state. For instance, a [polarization calculation](../examples/relativity/kerr/kerr.ipynb) represents the polarization of light by a coherency map on the observer's screen [[23]](#references). Pairing an analyzer direction with its image under the map gives the transmitted intensity.

In [quantum process tomography](../examples/quantum/process_tomography/process_tomography.ipynb), a state in the Bloch ball is represented by a point of unit weight. A plane reads the probability of an outcome on that point, and a channel maps the point to another state [[22]](#references).

On a [quantum register](../examples/quantum/two_spins/two_spins.ipynb) several compatible measurements can specify a subspace of states. In a [stabilizer code](../examples/quantum/stabilizer/stabilizer.ipynb), commuting operators specify a common eigenspace [[24]](#references). Multiplying their commuting projectors gives the projector onto the code space.

### Octonion multiplication

A multiplication rule for a number system can itself be represented by an extensor. Octonion multiplication is nonassociative [[21]](#references), so the octonions cannot occur as a subalgebra under the geometric product.

In an [octonion construction](../examples/math/octonions/octonions.ipynb), an octonion is represented by a scalar and a vector in seven dimensions whose basis vectors square to minus one. A trivector records the seven oriented triples of imaginary units that specify their multiplication table. The geometric product of the inputs is multiplied by one minus this trivector. Its scalar and vector parts together give the octonion product.

Fixing one argument gives a linear map on the eight-dimensional space. Composing two such maps need not give multiplication by the product of the two fixed arguments. The rotations that preserve the multiplication table form the group [G₂](../examples/math/g2_rolling/g2_rolling.ipynb). Allowing distinct rotations of the two inputs and the output leads to [triality](../examples/math/triality/triality.ipynb).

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
- [Geometry and quantities](thermodynamics.md): equilibrium and transport thermodynamics in algebras extended with null directions for extensive quantities.
- [Coframe gravity](coframe_gravity.md): general relativity modelled through a linear coframe map and its Cartan connection.
- [Extensors and common practice](common_practice.md): practical comparisons between conventional coordinate formulations and typed extensor constructions.
- `numga` documentation: [extensor syntax](../docs/extensor_syntax.md), [conventions](../docs/conventions.md), [moving maps](../docs/tutorial/extensors/08-moving-maps.md) and [the adjugate](../docs/tutorial/extensors/10-the-adjugate.md).

## References

1. [*The Design of Linear Algebra and Geometry*](https://davidhestenes.net/geocalc/pdf/DLAandG.pdf) (David Hestenes, *Acta Applicandae Mathematicae*, 1991).
2. [*Geometric Algebra for Computer Science: An Object-Oriented Approach to Geometry*](https://geometricalgebra.org/downloads/ga4cs_chapter1.pdf) (Leo Dorst, Daniel Fontijne and Stephen Mann, Morgan Kaufmann, 2007; open Chapter 1).
3. [*Linear Algebra Done Right*](https://linear.axler.net/LADR4e.pdf) (Sheldon Axler, 4th ed., 2024).
4. [*A Unified Language for Mathematics and Physics*](https://davidhestenes.net/geocalc/pdf/UnifiedLang.pdf) (David Hestenes, in *Clifford Algebras and Their Applications in Mathematical Physics*, 1986).
5. [*As-Rigid-As-Possible Surface Modeling*](https://igl.ethz.ch/projects/ARAP/arap_web.pdf) (Olga Sorkine and Marc Alexa, *Symposium on Geometry Processing*, 2007).
6. [*Curvature Calculations with Spacetime Algebra*](https://davidhestenes.net/geocalc/pdf/Curv_cal.pdf) (David Hestenes, *International Journal of Theoretical Physics*, 1986).
7. [*Gravity, gauge theories and geometric algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran and Stephen Gull, *Philosophical Transactions of the Royal Society A*, 1998; arXiv, 2004).
8. [*Lecture Notes on General Relativity*](https://arxiv.org/pdf/gr-qc/9712019) (Sean M. Carroll, 1997).
9. [*Discretization of Electromagnetic Problems: The "Generalized Finite Differences" Approach*](https://people.math.ethz.ch/~hiptmair/Courses/CEM/BOS05c.pdf) (Alain Bossavit, *Handbook of Numerical Analysis*, 2005).
10. [*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin and Yuri N. Obukhov, 2006).
11. [*A Mathematical Introduction to Robotic Manipulation*](https://www.cds.caltech.edu/~murray/books/MLS/pdf/mls94-complete.pdf) (Richard M. Murray, Zexiang Li and S. Shankar Sastry, 1994).
12. [*Erlangen Programme at Large 3.1: Hypercomplex Representations of the Heisenberg Group and Mechanics*](https://arxiv.org/pdf/1005.5057) (Vladimir V. Kisil, 2010).
13. [*On Quaternions*](https://www.maths.tcd.ie/pub/HistMath/People/Hamilton/Quatern2/Quatern2.pdf) (William Rowan Hamilton, *Philosophical Magazine*, 1844–1850).
14. [*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles G. Gunn, 2011).
15. [*Lie groups as spin groups*](https://davidhestenes.net/geocalc/pdf/LGasSG.pdf) (Chris Doran, David Hestenes, Frank Sommen and Nadine Van Acker, *Journal of Mathematical Physics*, 1993).
16. [*Trigonometry of spacetimes: a new self-dual approach to a curvature/signature (in)dependent trigonometry*](https://arxiv.org/pdf/math-ph/9910041) (Francisco J. Herranz, Ramón Ortega and Mariano Santander, *Journal of Physics A*, 2000).
17. [*Generalized Homogeneous Coordinates for Computational Geometry*](https://davidhestenes.net/geocalc/pdf/CompGeom-ch2.pdf) (Hongbo Li, David Hestenes and Alyn Rockwood, in *Geometric Computing with Clifford Algebras*, 2001).
18. [*Taut and Dupin Submanifolds*](https://library.slmath.org/books/Book32/files/cecil.pdf) (Thomas E. Cecil, in *Tight and Taut Submanifolds*, MSRI Publications, 1997).
19. [*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, 2003).
20. [*Lectures on twistor theory*](https://arxiv.org/pdf/1712.02196) (Tim Adamo, *PoS Modave2017*, 2018).
21. [*The Octonions*](https://arxiv.org/pdf/math/0105155) (John C. Baez, *Bulletin of the American Mathematical Society*, 2002).
22. [*Introduction to Quantum Gate Set Tomography*](https://arxiv.org/pdf/1509.02921) (Daniel Greenbaum, 2015).
23. [*Polarimetric characterization of light and media*](https://arxiv.org/pdf/2002.04105) (José J. Gil, *European Physical Journal Applied Physics*, 2007, revised 2020).
24. [*Stabilizer Codes and Quantum Error Correction*](https://arxiv.org/pdf/quant-ph/9705052) (Daniel Gottesman, Caltech Ph.D. thesis, 1997).
25. [*Self-Calibration Supported Robust Projective Structure-from-Motion*](https://arxiv.org/pdf/2007.02045) (Rui Gong, Danda Pani Paudel, Ajad Chhatkuli and Luc Van Gool, 2020).
26. [*Discrete Exterior Calculus*](https://arxiv.org/pdf/math/0508341) (Mathieu Desbrun, Anil N. Hirani, Melvin Leok and Jerrold E. Marsden, 2005).
27. [*GENERIC: Review of Successful Applications and a Challenge for the Future*](https://arxiv.org/pdf/1810.08470) (Hans Christian Öttinger, 2018).
28. [*Onsager Relations in Coupled Electric, Thermoelectric and Spin Transport: The Ten-Fold Way*](https://arxiv.org/pdf/1207.1629) (Philippe Jacquod, Robert S. Whitney, Jonathan Meair and Markus Büttiker, *Physical Review B*, 2012).
29. [*The constitutive tensor of linear elasticity: its decompositions, Cauchy relations, null Lagrangians, and wave propagation*](https://arxiv.org/pdf/1208.1041) (Yakov Itin and Friedrich W. Hehl, 2012).
30. [*Notes on Manifolds*](https://user.math.uzh.ch/cattaneo/manifoldsFS15.pdf) (Alberto S. Cattaneo, 2018).
