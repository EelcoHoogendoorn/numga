# Extensors, linear algebra, tensors and forms

This document maps how linear algebra, tensors, exterior algebra, differential forms and specialized algebras sit inside geometric algebra and extensors. It sets out which objects and operations those frameworks share, which correspond under restriction of grades or arguments, and where additional algebraic structure enters.

## Containment relationships

Extensors are single-output multilinear maps between subspaces of an oriented geometric algebra ([Extensors through multiple lenses](multiple_lenses.md)). Linear maps are the one-argument case, and every finite-dimensional linear map can be built from the products of the algebra. In finite dimensions, classical tensors are isomorphic to scalar-valued or single-output extensors whose arguments are restricted to grade-one vectors and their complementary antivectors, with extra output axes moved into complementary inputs by duality ([Extensors and tensors](extensors_and_tensors.md)). Allowing every grade and orientation gives those maps higher-grade and mixed-grade elements, including areas, volumes, rotations and spinors, as arguments and outputs while keeping every operation inside the algebra's closed products.

The products themselves build these maps. For a fixed vector `a`, the expression `a ^ Vector` maps vectors to bivectors, while `Vector.dot(Vector)` and `Vector * Vector` are bilinear maps to scalars and even multivectors. Each row below locates one of the smaller frameworks inside geometric algebra and extensors:

| Framework or object | Its place in geometric algebra and extensors |
| --- | --- |
| Linear algebra | One-argument extensors between chosen subspaces |
| Tensors on the generating vector space | Single-output extensors on vectors and complementary antivectors (up to finite-dimensional isomorphism) |
| Tensor algebra | Sums, independent-argument products and contractions of those restricted maps |
| Exterior algebra | Multivectors with their wedge-product structure |
| Exterior forms | Scalar-valued extensors on exterior grades |
| Multivectors | Extensors with no arguments |

Keeping every framework inside the same algebra preserves the constructions of the restricted spaces while making higher grades, orientations and versors directly available to multilinear maps.

## Matrices and linear algebra

Every linear map between finite-dimensional multivector spaces is a linear extensor, and every such map can be built from geometric-algebra products, whether it acts from vectors to vectors, between different grades, or on mixed-grade spaces. A scalar readout multiplied by a fixed output gives a rank-one map. In plane-based projective space, a plane's reading of a point scales a fixed direction ([thin-walled beams](../docs/extensors.md#14-bending-and-twisting-of-thin-walled-beams), [vibration modes](../docs/extensors.md#33-vibration-modes-of-a-suspended-plate)):

```python
dyad = direction * (plane & Point)                                # [] Antivector- <- Antivector-
```

Sums of these dyads build every linear map, because [the regressive product](regressive_product.md) gives a complete set of independent readouts and the output assigned to each readout is arbitrary. Products of independent readouts extend the same construction to every multilinear map, so the sum-of-products construction and the multilinear-map definition describe the same class of extensors ([Extensors through multiple lenses](multiple_lenses.md#3-the-mathematical-lens)).

Abstract linear algebra applies to multivector spaces as it does to any vector space, while geometric algebra builds those maps inside one product algebra instead of introducing separate operations such as cross products, oriented volumes and spinor actions. In geometric-algebra treatments of linear algebra [[1, §2]](#references), [[2, §1.2.3]](#references), extending a linear map on vectors to preserve the wedge product gives its outermorphism, whose action on top-grade volumes defines the determinant and whose action on oriented areas gives cofactor transport. General linear extensors also include maps that change grade or act on mixed subspaces. Where matrix calculations overload one transpose for two distinct operations [[3, §§3F, 7A]](#references), keeping the pairing explicit separates the metric adjoint across an inner product from the metric-free adjugate across the regressive pairing, which pulls measurements back even when a metric is degenerate or a map has no inverse ([The adjugate](adjugate.md)).

Composition, inversion, traces, spectral decompositions and numerical solvers, including Gauss–Newton, Schur complements, conjugate gradients and least squares, act directly on typed extensors without flattening them into untyped arrays in user code. Solving `A.solve(b)` returns an element of the input space of `A`, and `A.solve(B)` returns a map into that space with the inputs of `B`. Keeping domain, codomain and orientation on the map catches incompatible operations directly, separating ordinary eigenproblems on maps from a space to itself from generalized eigenproblems across complementary spaces (such as stiffness against inertia for [vibration modes](common_practice.md#vibration-modes)), while leaving physical metric choices explicit in least squares, preconditioning and singular values ([Geometric linear algebra](geometric_linear_algebra.md), [Extensors and common practice](common_practice.md)).

## Tensors and tensor algebra

A tensor on a finite-dimensional vector space acts multilinearly on vectors and dual functionals, and geometric calculus extends that multilinear-map view to Clifford algebras [[4]](#references). Through the regressive pairing, a plane reads a point as `plane & point` and `plane & Point` gives a metric-free linear readout, while multiplying scalar-valued readouts on independent arguments reproduces every outer-product coefficient of a classical tensor. Keeping strictly one output space inside the algebra preserves finite-dimensional reach by moving extra outputs into complementary inputs, while avoiding index bookkeeping and separating how extensors and tensors behave in software and teaching ([Extensors and tensors](extensors_and_tensors.md)).

Because an extensor's arguments can belong to any subspace of the algebra, a multilinear map can also act directly on mixed-grade elements such as rotors (`Scalar+ + Bivector+`). Sandwiching rest-shape edge directions with the rotor identity map `Rotor` places `Rotor` on both sides of the product and forms a symmetric bilinear map on pairs of rotors ([as rigid as possible](../docs/extensors.md#13-as-rigid-as-possible)):

```python
edge_forms = edges.dot(Rotor >> rest_edges)                       # [edges] Scalar+ <- (Rotor+, Rotor+)
```

In geometry-processing literature, as-rigid-as-possible surface modeling fits a local rotation at each vertex by minimizing weighted edge residuals over its incident edges [[5]](#references). In a [surface deformation](../examples/surfaces/arap/arap.ipynb) example, summing `edge_forms` at each vertex gives that best-fitting proper rotation directly as the form's top eigenvector. A [point-cloud registration](../examples/geometry/registration/registration.ipynb) example aligns rotations and translations together through a linear residual on projective motors, and [Discrete differential geometric algebra](ddga.md#up-the-grade-axis) differentiates fields of rotors on a simplicial topology in the same way.

### Grades and symmetries

An antisymmetric pair of tensor arguments can be represented by a single bivector argument whose grade carries the antisymmetry. [Inertia, vorticity and curvature](common_practice.md#inertia-vorticity-and-curvature) then act directly on planes of rotation and area patches, with an inertia mapping a motion rate to a momentum and Riemann curvature mapping an area patch to a plane of rotation. In spacetime-algebra treatments of general relativity [[6]](#references), torsion-free curvature is a symmetric linear bivector map, while pair symmetry and the algebraic Bianchi identity remain conditions on the map when torsion is present.

Symmetric tensors stay symmetric multi-argument maps rather than forming a new grade. Tensor notation is concise for stating permutation symmetries across many indices, whereas extensor expressions make symmetry direct when it comes from a geometric construction such as summed spring energies. Moving an extensor composes the transformation on each input and output space, and for maps built from [geometric ingredients](multiple_lenses.md#2-the-geometric-lens) that transformation law holds automatically by construction.

### Reference and physical metrics

Tensor algebra starts from a bare vector space and supplies a metric as a separate bilinear form, whereas a geometric algebra builds a metric into its geometric product. That built-in metric does not lock a model to flat space, because a position-dependent physical metric can enter either as a duality map `Vector+ <- Antivector-` evaluated through the regressive product (as in a [metric Kerr formulation](../examples/relativity/kerr/kerr_metric.ipynb) example) or as a position-dependent coframe map over flat Minkowski space, following the gauge-theory formulation of gravity in spacetime algebra [[7, §§1, 5.3]](#references) ([Coframe gravity](coframe_gravity.md), [Kerr gauge formulation](../examples/relativity/kerr/kerr.ipynb), [gallery](https://numga.org/#kerr)):

```python
metric_interval = metric(geometry)(direction) & direction         # [] Scalar+
gauge_interval = -gauge_inverse(geometry)(direction).squared()    # [] Scalar+
```

On the exterior Kerr domain traced in a [side-by-side comparison](../examples/relativity/kerr/kerr_comparison.ipynb) example, both representations evaluate the same squared proper interval and produce identical rays and polarization images.

## Forms and exterior algebra

Exterior algebra sits inside geometric algebra as its wedge-product structure, with every grade and alternating product intact, while the geometric product adds metric contractions in the same space. Across linear algebra, differential geometry and mechanics, the word form labels a linear or multilinear map that returns a scalar, including linear one-forms, alternating $k$-forms, symmetric quadratic forms and antisymmetric symplectic forms. Inside an oriented geometric algebra with [the regressive product](regressive_product.md), those scalar-valued maps require no separate dual space built outside the generating vectors.

An extrinsic element `c` reads an intrinsic element of complementary grade through the regressive product, so `c & X` is a linear one-form on points or directions and an alternating $k$-form on higher-grade patches and volumes, directly inside the algebra. Pulling a form back along any linear map `A` requires no inverse and no metric, because `A.adjugate()(c)` moves the map across the pairing while keeping the pulled-back element inside the same algebra ([The adjugate](adjugate.md)). Bilinear, quadratic and symplectic forms arise one step further by pairing a [duality map](complementarity.md) `D` back across the regressive product, written as `D & X` on intrinsic inputs or `X & D` on extrinsic inputs, yielding symmetric bilinear maps such as a metric, inertia, stiffness or covariance when `D == D.adjugate()` and an antisymmetric symplectic pairing when `D == -D.adjugate()`.

In formulations built from grade-one vectors alone, introducing dual spaces and forms supplies metric-free measurement, orientation-safe integration and pullbacks along singular maps, which is why forms occupy a central and separate place in conventional geometry and physics. Once [intrinsic and extrinsic orientation](orientation.md) and the regressive product belong to the algebra from the start, that entire metric-free dual layer lives natively in the elements and their products. A scalar-valued map is then one ordinary case of an extensor alongside maps that return multivectors of any grade or orientation, such as vectors, bivectors, forces or spinors, so operators with non-scalar outputs require no separate apparatus of vector-valued or Lie-algebra-valued forms.

In differential geometry [[8, §1]](#references), differential forms are fields of alternating tensors whose exterior derivative, pullback and integration require no metric, whereas Hodge duality enters as a separate map once a metric and volume orientation are given. In discrete electromagnetism on cell complexes [[9, §4]](#references), ordinary and twisted chains distinguish inner from outer orientations for quantities such as circulation, flux and charge; [Why orientation](orientation.md) carries the corresponding intrinsic and extrinsic distinction into geometric algebra.

Most physical models combine exterior and metric structure in the same calculation, and premetric electrodynamics [[10, §2]](#references) shows that split clearly. Charge conservation and the homogeneous flux laws require no metric, while the [constitutive relation](common_practice.md#electromagnetic-constitutive-tensors) introduces the spacetime metric in vacuum or a medium's response in matter. Three-dimensional vector calculus packages those pieces into composite operators such as curl and the cross product, whereas geometric algebra keeps exterior products and metric contractions distinct inside one algebra.

## Geometric constructions

Linear and tensor formulations introduce auxiliary constructions such as oriented products, reciprocity pairings and spinor actions through separate definitions. Levi-Civita contractions supply alternating structure beside tensor products, and robotics screw theory defines reciprocal wrenches and twists by a six-coordinate pairing of zero instantaneous power [[11, Ch. 2, §5.3]](#references). Each row below pairs one of those auxiliary definitions with the geometric-algebra product or extensor operation that gives it:

| Construction introduced separately | Construction in geometric algebra and extensors |
| --- | --- |
| Levi-Civita contractions for oriented products | Wedge and regressive products on the relevant grades |
| Cross product with a fixed vector in three dimensions | `a ^ Vector`, followed by the normal identification |
| Determinant | The outermorphism's action on volume elements |
| Cofactor construction for area transport in three dimensions | The outermorphism on oriented areas |
| Reciprocity pairing of twists and wrenches in screw theory | The regressive pairing of a twist with a forque |
| Pauli and Dirac matrices | Multiplication acting as a map on spinors |

The wedge that builds a cross product also builds a plane, the outermorphism that transports an area also transports a volume, and the product that acts on spinors in an [extensor representations](../examples/math/extensor_representations/extensor_representations.ipynb) example also composes rotations across dimensions.

## Specialized algebras and calculi

Many named algebras in physics, geometry and engineering are taught as separate formalisms with their own symbols, rules and libraries. Within geometric algebra and extensors they can be represented by choosing a signature, a grade subspace and an orientation ([Representations](representations.md#space-grade-and-orientation)), first at the multivector level and then as maps when extensor arguments enter; `numga` examples linked in the tables below run those constructions.

### Multivector subalgebras and grade subspaces

Each row below gives the signature, grade subspace and orientation at the multivector level that represent one of these number systems, Lie algebras or geometries from the literature:

| Algebra or system | Representation in multivectors |
| --- | --- |
| Complex, split-complex and dual numbers ($\mathbb{C}$, $\mathbb{R}[\varepsilon]/(\varepsilon^2=0){}$) [[12]](#references) | Even subalgebra (`Scalar+ + Bivector+`) of `x+ y+`, `x+ t-` and `x+ w0` |
| Quaternions [[13]](#references) and biquaternions ($\mathbb{H}$, $\mathbb{H}\otimes\mathbb{C}$) | Even subalgebras of `x+ y+ z+` and `x+ y+ z+ t-` |
| Dual quaternions and screw / motor algebra ($\mathrm{SE}(3)$, $\mathfrak{se}(3)$, $\mathfrak{se}(3)^*$) [[14]](#references) | Motors (`Rotor+`), twists (`Bivector+`) and forques (`Antibivector-`) in `w0 x+ y+ z+` |
| Plücker coordinates and Grassmann–Cayley algebra [[14]](#references) | Meets of planes (`Bivector+`) and joins of points (`Antibivector-`) in projective space |
| Lie algebras $\mathfrak{so}(p,q)$, $\mathfrak{spin}(p,q)$ and duals $\mathfrak{g}^*$ [[15]](#references) | Bivectors (`Bivector+`) under `.commutator()` and `.exp()`, paired with momenta (`Antibivector-`) |
| Cayley–Klein geometries (elliptic, hyperbolic, Euclidean, Galilean, Minkowski) [[16]](#references) | Projective algebras with chosen metric signature (`w+`, `w-`, `w0` beside spatial and temporal axes) |
| Conformal geometry and Möbius transformations [[17]](#references), [[2, §1.1]](#references) | Null-cone points, spheres, circles, planes and $\mathrm{Spin}(4,1)$ versors in `x+ y+ z+ e+ f-` |
| Lie sphere geometry in three dimensions [[18]](#references) | Oriented spheres on the null quadric in $\mathrm{Cl}(4,2)$ and totally null contact two-planes |
| Pauli and spacetime spinor/bivector algebras [[19]](#references) | `x+ y+ z+` and even subalgebra of `x+ y+ z+ t-`, with intrinsic spins (`Antibivector-`) and extrinsic fields (`Bivector+`) |
| Twistors and conformal spacetime spinors ($\mathrm{SU}(2,2) \cong \mathrm{Spin}_0(4,2){}$) [[20]](#references) | Spinors of conformal spacetime $\mathrm{Cl}(4,2)$, with real null twistors tracing light rays ([twistors](../examples/relativity/twistors/twistors.ipynb)) |

### Extensor constructions

Each row below supplies multivector subspaces as inputs and outputs to represent one of these operator or tensor calculi:

| Calculus or formalism | Representation in extensors and `numga` examples |
| --- | --- |
| Pauli and Dirac matrix representations ($\sigma_i$, $\gamma_\mu$, Weyl / Majorana spinors) [[19]](#references) | Left multiplication on minimal left ideals into `Spinor+ <- Spinor+` maps ([extensor representations](../examples/math/extensor_representations/extensor_representations.ipynb), [spinors](../examples/relativity/spinors/spinors.ipynb)) |
| Octonions, split octonions, $\mathfrak{g}_2$ derivations and $\mathrm{Spin}(8)$ triality ($\mathbb{O}$, $\mathbb{O}_s$) [[21]](#references) | Bilinear multiplication on `Scalar+ + Vector+` in $\mathrm{Cl}(0,7)$ via an invariant trivector, with $\mathfrak{g}_2$ as its stabilizer ([octonions](../examples/math/octonions/octonions.ipynb), [octonionic rolling](../examples/math/g2_rolling/g2_rolling.ipynb), [triality](../examples/math/triality/triality.ipynb)) |
| Bloch-ball states, POVM effects and Pauli transfer channels [[22]](#references) | Unit-weight projective points (`Antivector-`), effect planes (`Vector+`) and channels `Antivector- <- Antivector-` ([process tomography](../examples/quantum/process_tomography/process_tomography.ipynb)) |
| Jones and Stokes polarization calculus [[23]](#references) | Screen slices (`Vector+`), screen rotors and polarization coherency `Antivector- <- Vector+` ([Kerr polarization](../examples/relativity/kerr/kerr.ipynb)) |
| Multiparticle quantum registers and stabilizer codes [[24]](#references) | Direct-sum signatures ($\mathrm{Cl}(3n,0)$ or $\mathrm{Cl}(3n,n){}$), commuting blade projectors and multilinear state maps ([two spins](../examples/quantum/two_spins/two_spins.ipynb), [stabilizer code](../examples/quantum/stabilizer/stabilizer.ipynb)) |
| Projective quadrics, conics and absolute metrics [[25]](#references) | Polarities `Vector+ <- Antivector-` and `Antivector- <- Vector+`, pulled back through projections by `.adjugate()` ([multiview reconstruction](../examples/estimation/multiview/multiview_reconstruction.ipynb)) |
| Algebraic relationships of discrete exterior calculus [[26]](#references) | Coboundaries, simplex gradients and material pullbacks by `.adjugate()` ([surface connections](../examples/surfaces/connections/connections.ipynb), [Discrete differential geometric algebra](ddga.md)) |
| Symplectic / Poisson brackets and Onsager–GENERIC thermodynamics [[27]](#references), [[28, §I]](#references) | Duality maps `Vector+ <- Antivector-` and `Antivector- <- Vector+` on null state spaces ([GENERIC](../examples/thermodynamics/generic/generic.ipynb), [Ruppeiner](../examples/thermodynamics/ruppeiner/ruppeiner.ipynb)), and transport responses `Antibivector- <- Bivector+` ([magnetotransport](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb), [Geometry and quantities](thermodynamics.md)) |
| Premetric electrodynamics [[10]](#references) and crystal optics | Constitutive maps `Antibivector- <- Bivector+` from fields to excitations, with intrinsic scalar chiral couplings ([Fresnel wave surfaces](../examples/electromagnetism/fresnel/fresnel.ipynb)) |
| Voigt fourth-order elasticity and compliance [[29]](#references) | Multilinear stiffness and compliance maps relating strain, traction and crystal waves ([elastic stress](../examples/mechanics/stress/stress.ipynb), [crystal waves](../examples/mechanics/crystal_waves/crystal_waves.ipynb)) |

## Conclusion

Geometric algebra and extensors bring multivectors, linear maps, exterior products, differential forms and finite-dimensional tensors into one typed algebra. Operations that require separate definitions and sign rules when introduced one by one, such as alternating contractions, cross products, area cofactors, screw reciprocity and spinor actions, come from the same geometric products and extend to maps of any grade and arity. A model can therefore move from its elements to its constitutive laws, transformations and solvers within one algebraic language.

## Companion documents

* [Extensors through multiple lenses](multiple_lenses.md): how multilinear maps arise from partial products, transform under motions and assemble from dyads.
* [Why orientation](orientation.md): why geometric constructions and positive physical energies require intrinsic and extrinsic orientation.
* [The regressive product](regressive_product.md): how the regressive product pairs orientations, joins points, contracts fields and builds linear maps and their adjugates.
* [Complementarity](complementarity.md): how complementary pairings extend across geometry, mechanics, estimation and physics.
* [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
* [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, contrasted with the matrix transpose and metric adjoint.
* [Fields and field maps](fields.md): arrays of additive extensors summed over site axes and coupled across discrete topologies.
* [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions, singular values and traces across grades, orientations and coupled site axes.
* [Discrete differential geometric algebra](ddga.md): calculus and physics on simplicial topologies built from the simplex gradient.
* [Geometry and quantities](thermodynamics.md): equilibrium and transport thermodynamics in algebras extended with null directions for extensive quantities.
* [Coframe gravity](coframe_gravity.md): general relativity modelled through a linear coframe map and its Cartan connection.
* [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
* [Extensors and common practice](common_practice.md): practical comparisons between conventional coordinate formulations and typed extensor constructions.
* `numga` documentation: [extensor syntax](../docs/extensor_syntax.md), [conventions](../docs/conventions.md), [moving maps](../docs/tutorial/extensors/08-moving-maps.md) and [the adjugate](../docs/tutorial/extensors/10-the-adjugate.md).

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
22. [*Introduction to Quantum Gate Set Tomography*](https://arxiv.org/pdf/1509.02921) (Erik Nielsen, John King Gamble, Kenneth Rudinger, Travis Scholten, Kevin Young and Robin Blume-Kohout, *Quantum*, 2021).
23. [*Polarimetric characterization of Light and media*](https://arxiv.org/pdf/2002.04105) (José J. Gil, *European Physical Journal Plus*, 2020).
24. [*Stabilizer Codes and Quantum Error Correction*](https://arxiv.org/pdf/quant-ph/9705052) (Daniel Gottesman, Caltech Ph.D. thesis, 1997).
25. [*Self-Calibration Supported Robust Projective Structure-from-Motion*](https://arxiv.org/pdf/2007.02045) (Viktor Larsson et al., 2020).
26. [*Discrete Exterior Calculus*](https://arxiv.org/pdf/math/0508341) (Mathieu Desbrun, Anil N. Hirani, Melvin Leok and Jerrold E. Marsden, 2005).
27. [*GENERIC: Review of Successful Applications and a Challenge for the Future*](https://arxiv.org/pdf/1810.08470) (Hans Christian Öttinger, 2018).
28. [*Onsager Relations in Coupled Electric, Thermoelectric and Spin Transport: The Ten-Fold Way*](https://arxiv.org/pdf/1207.1629) (Philippe Jacquod, Robert S. Whitney, Jonathan Meair and Markus Büttiker, *Physical Review B*, 2012).
29. [*The constitutive tensor of linear elasticity: its decompositions, Cauchy relations, null Lagrangians, and wave propagation*](https://arxiv.org/pdf/1208.1041) (Giacomo Caviglia and Angelo Morro, 2012).
