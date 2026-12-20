# Extensors and common practice

This document compares common formulations of applied problems with their counterparts in geometric algebra and extensors [[chapter](multiple_lenses.md)]. The comparisons examine recurring practical differences across applied fields such as graphics, robotics, continuum mechanics, electromagnetism, gravity and particle physics.

Those differences fall into four kinds: economy of expression, fewer auxiliary conventions, generality across settings and geometric insight that can change how a problem is posed. Seventeen independent comparisons are grouped by domain and indexed by benefit [[section](#case-index)].

## Economy of expression

Geometric products often replace calculations that otherwise require substantial component-level expansion, separate transformation tables or manual block assembly. Even where the underlying algorithm and numerical result stay identical, writing the relationship as one algebraic operation removes layers of intermediate bookkeeping.

Rigid-body mechanics illustrates this compression directly. Shifting the reference origin alters a rotating frame's linear velocity and a force's moment in dual ways. Six-dimensional spatial-vector algebra therefore maintains paired six-by-six Plücker transformation matrices and two distinct cross-product operators for motions and forces. In projective geometric algebra, one unit motor transports both twists and forques between frames, and one commutator supplies their infinitesimal rates of change [[appendix](#appendix-spatial-vectors-and-rigid-body-mechanics)].

Electromagnetic frame changes show the same economy across fields and material laws. Standard three-vector electrodynamics splits a Lorentz boost into separate parallel and transverse component formulas and adds velocity cross products to describe moving media. Representing the field as a spacetime bivector lets a single Lorentz rotor transform either the field [[appendix](#appendix-electromagnetic-boosts-and-thomas-precession)] or an entire local linear constitutive law in one line [[appendix](#appendix-electromagnetic-constitutive-laws-and-moving-media)].

## Fewer auxiliary conventions

Coordinate arrays often rely on extra sign rules, scaling factors and index conventions that live outside the array operations and must be tracked by hand. When the geometric construction itself encodes grade, orientation and map direction, many of those auxiliary rules disappear from the code.

Compressed elasticity notation is a familiar example. Packing a symmetric three-dimensional strain into six numbers omits the factor of two on off-diagonal shear pairs in an ordinary column dot product. Codes therefore introduce Voigt or Kelvin shear factors and must match stress and strain arrays to preserve elastic work. An extensor stiffness map takes a face, a displacement and a wavevector directly to the traction on that face, so shear-packing factors never arise in elastic wave calculations [[appendix](#appendix-elasticity-and-compressed-tensor-notation)].

Reflections show the same relief from external sign tables. In three-dimensional Cartesian coordinates, an orthogonal matrix transforms polar vectors directly while multiplying axial vectors by its determinant. Every routine must therefore track which rule applies to each three-component array. Joining two points in an oriented algebra builds an intrinsic line and intersecting two planes builds an extrinsic line, so one reflection operator produces the right sign for both [[appendix](#appendix-reflections-and-sign-rules)].

## Generality

A single geometric expression often remains valid across dimensions, coordinate frames and singular limits where a standard coordinate formula is tied to one special case. Calculations written for one setting then carry over without rederiving separate formulas for each dimension or boundary case.

Representing rotation rates and fluid vorticity as bivector planes removes three-dimensional accidents from mechanics. Storing angular velocity as an axial three-vector relies on three-dimensional space having as many planes as axes, whereas a rotation plane spans two directions in any dimension. One projective inertia expression builds angular and linear momentum in the plane, in three dimensions and in four dimensions without switching between scalars, three-vectors and six-by-six matrices [[appendix](#appendix-inertia-and-vorticity-across-dimensions)].

Generality also reaches degenerate deformations. When a solid flattens to zero volume, inverse-transpose formulas for surface area and flux break down even on horizontal faces whose areas remain finite. Extending a point deformation to oriented patches by its outermorphism [[appendix](#area-elements-and-stress-measures)] and pulling plane conditions back through the adjugate [[appendix](#appendix-surface-normals-under-deformation)] keep both maps well-defined through zero-volume collapse.

## Geometric insight

Coordinate tuples frequently pack distinct geometric objects into identical arrays of numbers, hiding differences in how those objects pair, transform or average. Recognizing the underlying geometric object clarifies why familiar pitfalls arise and sometimes suggests a different calculation altogether.

Skeletal animation exposes the difference between averaging rigid motions and averaging their actions on points. Near a joint twisted by half a turn, the two bone predictions place an equally weighted vertex on opposite sides of the limb axis. Averaging their point maps therefore collapses the vertex straight onto the axis. Normalizing the weighted sum of compatible unit bone motors instead turns that vertex through a quarter turn while preserving its distance from the axis [[appendix](#appendix-blending-rigid-motions)].

Robot contact control shows how distinguishing dual spaces prevents unit-dependent artifacts. When a tool slides along a frictionless wall, the contact force does zero mechanical work against the tool's motion. A Euclidean dot product on six motion coordinates mixes angular and linear rates, so changing the unit of length changes which motions count as orthogonal. Pairing a twist with a forque into power instead keeps the same physical meaning in every choice of units [[appendix](#motion-and-force-in-robot-control)].

## Case index

Each row links to an independent worked comparison grouped by domain in the appendices, naming the principal practical benefit illustrated by that case.

| Domain | Comparison | Principal benefit |
| --- | --- | --- |
| Estimation, graphics and geometry | [Scene reconstruction and camera alignment](#appendix-scene-reconstruction-and-camera-alignment) | Geometric insight (one cone for fusion and curvature) |
| Estimation, graphics and geometry | [Surface normals under deformation](#appendix-surface-normals-under-deformation) | Fewer auxiliary conventions (oriented plane vs. patch) |
| Estimation, graphics and geometry | [Fitting a rotation](#appendix-fitting-a-rotation) | Fewer auxiliary conventions (no reflection branch) |
| Estimation, graphics and geometry | [Blending rigid motions](#appendix-blending-rigid-motions) | Geometric insight (motor vs. point-map averaging) |
| Robotics and rigid-body mechanics | [Motion and force in robot control](#motion-and-force-in-robot-control) | Geometric insight (unit-free power reciprocity) |
| Robotics and rigid-body mechanics | [Spatial vectors and rigid-body mechanics](#appendix-spatial-vectors-and-rigid-body-mechanics) | Economy of expression (one motor and commutator) |
| Robotics and rigid-body mechanics | [Inertia and vorticity across dimensions](#appendix-inertia-and-vorticity-across-dimensions) | Generality across spatial dimensions |
| Continuum mechanics and structures | [Area elements and stress measures](#area-elements-and-stress-measures) | Generality through zero-volume collapse |
| Continuum mechanics and structures | [Stress index conventions](#appendix-stress-index-conventions) | Fewer auxiliary conventions (typed face and traction) |
| Continuum mechanics and structures | [Elasticity and compressed tensor notation](#appendix-elasticity-and-compressed-tensor-notation) | Fewer auxiliary conventions (no shear packing) |
| Continuum mechanics and structures | [Vibration modes](#appendix-vibration-modes) | Geometric insight (symmetric energy pairings) |
| Electromagnetism, gravity and particle physics | [Electromagnetic constitutive laws and moving media](#appendix-electromagnetic-constitutive-laws-and-moving-media) | Economy of expression (boosted constitutive map) |
| Electromagnetism, gravity and particle physics | [Electromagnetic boosts and Thomas precession](#appendix-electromagnetic-boosts-and-thomas-precession) | Geometric insight (tracking full frames under boosts) |
| Electromagnetism, gravity and particle physics | [Spacetime curvature and tidal maps](#appendix-spacetime-curvature-and-tidal-maps) | Economy of expression (area-to-plane curvature map) |
| Electromagnetism, gravity and particle physics | [Electroweak masses from Higgs vacuum stiffness](#appendix-electroweak-masses-from-higgs-vacuum-stiffness) | Economy of expression (stiffness pullback on gauge planes) |
| Sign and rotation conventions | [Reflections and sign rules](#appendix-reflections-and-sign-rules) | Fewer auxiliary conventions (intrinsic vs. extrinsic lines) |
| Sign and rotation conventions | [Quaternion conventions](#appendix-quaternion-conventions) | Fewer auxiliary conventions (basis-fixed rotor actions) |

## Conclusion

Across applied domains, expressing problems in geometric algebra and extensors produces a spectrum of practical benefits. At one end sit cleaner, shorter expressions of established algorithms with fewer auxiliary conventions and unchanged numerical answers. At the other sit geometric distinctions that survive singular limits or change how a problem is formulated and solved.

A companion chapter examines how these algebraic constructions sit alongside linear algebra, tensors and specialized calculi within one broader framework [[chapter](frameworks.md)].

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): how multilinear maps arise from partial products, transform under motions and assemble from dyads.
- [Why orientation](orientation.md): why geometric constructions and positive physical energies require intrinsic and extrinsic orientation.
- [The regressive product](regressive_product.md): how the regressive product pairs orientations, joins points, contracts fields and builds linear maps and their adjugates.
- [The adjugate](adjugate.md): pulling a measurement back through a linear map.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
- [Complementarity](complementarity.md): how complementary pairings extend across geometry, mechanics, estimation and physics.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
- [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions, singular values and traces on maps and coupled fields.
- [Algebraic unification](frameworks.md): how linear algebra, tensors, exterior algebra and specialized calculi sit inside geometric algebra and extensors.
- [The Standard Model](standard_model.md): a fourteen-dimensional wave model of gauge fields, electroweak symmetry breaking and fermions.
- [Coframe gravity](coframe_gravity.md): general relativity formulated through a linear coframe and Cartan connection.

## Estimation, graphics and geometry

### Appendix: scene reconstruction and camera alignment

A camera records the image of a landmark while leaving its depth undetermined, so several cameras viewing the same landmark from different vantage points are needed to reconstruct it. In bundle adjustment, landmark positions and camera poses are estimated together by minimizing weighted image reprojection errors, with each observation's weight entering the quadratic cost once [[reference](#ref-1)].

In a multiview reconstruction example [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], a sensor quadric encodes the uncertainty in a measured pixel position. Pulling that sensor quadric back through the camera map gives a sight cone in the scene [[chapter](frameworks.md#quadratic-measurements)] whose quadratic value vanishes along the sight line. Adding these sight cones across views fuses multi-camera uncertainty directly to triangulate landmarks. Evaluating the same cones on camera pose motions supplies the Gauss–Newton slope and curvature without maintaining separate residual Jacobians and weighting blocks.

<p align="center"><a href="../examples/estimation/multiview/multiview_reconstruction.ipynb"><img src="../plots/multiview_convergence.gif" alt="Three cameras aligning step by step, with their sight cones and the splat ellipsoids they fuse into" width="300" /></a></p>

*Figure: three cameras aligning step by step, each contributing a sight cone per landmark while orange ellipsoids show the fused uncertainty [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)].*

Across `L` landmarks and `C` cameras, each camera sees the landmarks in its own frame, where an infinitesimal pose twist moves local landmark positions by minus their commutator. Pairing the cone's polar plane at `local_centres` with that motion gives the slope. Pairing `cones(motion)` with `motion` applies the measurement weighting once to form the Gauss–Newton curvature. The mask `free_cameras` holds anchored cameras fixed, and the joint Schur-complement solve with moving landmarks is worked out in a companion chapter [[chapter](geometric_linear_algebra.md#shared-landmarks)].

```python
motion = -Bivector.commutator(local_centres)                   # [L, C] Antivector- <- Bivector+
curvature = (cones(motion) & motion).sum(axis=0)               # [C] Scalar+ <- (Bivector+, Bivector+)
slope = (cones(local_centres) & motion).sum(axis=0)            # [C] Scalar+ <- Bivector+
step = curvature.solve(-slope) * free_cameras                  # [C] Bivector+
```

This structure also guards against squaring weights by mistake. Because the cone already carries the observation weighting, doubling a weight doubles its contribution to the cost and scales the polar plane accordingly. Treating that polar plane as a residual in a separate least-squares step would instead square the weighting, quadrupling the contribution when a weight doubles.

In matrix notation, substituting a linearized motion with Jacobian $M$ into a quadratic cost with matrix $Q$ gives the standard Gauss–Newton curvature $M^{\mathsf T}QM$, whereas squaring the polar residual $Qx$ yields $M^{\mathsf T}Q^{\mathsf T}QM$.

### Appendix: surface normals under deformation

A surface normal can either specify the outward side of a plane or record the oriented area of a wound triangle. Reflecting a horizontal triangle across a vertical mirror [[notebook](../examples/orientation/normals/normals.ipynb)] leaves its upward-facing outward side unchanged while reversing the winding of its corners. Applying one transformation rule to both kinds of normal therefore fails for one of them.

In an oriented geometric algebra [[chapter](orientation.md#orientation)], both objects arise directly from how the surface is built, and each transforms naturally in its own direction. Joining corners in order produces an intrinsic area patch that a deformation carries forward by its outermorphism [[appendix](#area-elements-and-stress-measures)]. A plane equation instead specifies an extrinsic side that the deformation's adjugate [[chapter](adjugate.md)] pulls back from output space to input space.

```python
input_plane = deformation.adjugate()(output_plane)             # [] Vector+
```

Both forward area transport and backward plane pullback remain well-defined even when the deformation flattens a volume to zero. Invertibility enters only when transporting a given `input_plane` forward while preserving its readings on transformed tangents, which requires solving the pullback equation for `output_plane`.

In graphics, an invertible linear deformation $F$ transports a plane normal forward by the inverse transpose $F^{-\mathsf T}$ to preserve orthogonality with tangents [[reference](#ref-4)]. In continuum mechanics, a regular orientation-preserving deformation transports oriented area elements with an additional determinant factor [[reference](#ref-5)], and extending that area rule to reflections brings in $\det(F) = -1$.

### Appendix: fitting a rotation

The closest orthogonal matrix between two sets of vectors can have determinant minus one, producing a reflection rather than a proper rotation. SVD-based methods such as the Kabsch–Umeyama algorithm therefore branch on the determinant of the orthogonal factors and flip a column sign whenever a reflection appears [references: [8](#ref-8), [9](#ref-9)].

In as-rigid-as-possible surface deformation [[notebook](../examples/surfaces/arap/arap.ipynb)], fitting a local rotation at each vertex aligns deformed incident edges as closely as possible with their rest directions [[reference](#ref-9)]. Every normalized even element in three-dimensional Euclidean geometric algebra is a proper rotor. Measuring alignment by the weighted inner product `edges.dot(Rotor >> rest_edges)` therefore restricts the search to proper rotations without any determinant check.

```python
alignment = (weights * edges.dot(Rotor >> rest_edges)).sum(axis=0)  # [] Scalar+ <- (Rotor+, Rotor+)
values, rotors = alignment.eigh()                                   # [4] Scalar+, [4] Rotor+
rotation = rotors[values.argmax()].normalized()                     # [] Rotor+
```

Because the rotor acts on both sides of `rest_edges`, the alignment score is quadratic in its four even coefficients. The top eigenvector therefore recovers the unit-quaternion closed-form solution of absolute orientation [[reference](#ref-10)] directly from the sandwich product.

A related rigid registration example [[notebook](../examples/geometry/registration/registration.ipynb)] includes translation by forming the motor mismatch `target * Even - Even * source` in flat projective space [[chapter](geometric_linear_algebra.md#point-cloud-registration)]. Solving the resulting eigenproblem selects the optimal translation alongside each rotation without preliminary centring.

### Appendix: blending rigid motions

In skeletal animation, a vertex near a twisting joint follows two bones with comparable weights. For a half turn about a limb axis at equal weights, the two rigid bone predictions place the vertex on opposite sides of the axis. Averaging those two positions collapses the vertex straight onto the axis, producing the pinching seen in linear blend skinning.

In a skeletal skinning example [[notebook](../examples/surfaces/skinning/skinning.ipynb)], each bone's finite rigid transformation is represented by a unit motor. Because a motor and its negative produce the same rigid motion, compatible antipodal signs must be chosen before taking a weighted sum. The point map induced by a motor, by contrast, is insensitive to that sign.

Given bone motors `root` and `tip` and per-vertex `weights` for the second bone, motor blending normalizes their weighted sum, whereas matrix skinning blends their induced point maps.

```python
motors = (root + weights * (tip - root)).normalized()                                  # [...] Rotor+
motor_skin = motors >> vertices                                                        # [...] Antivector-
maps = (root >> Antivector) + weights * ((tip >> Antivector) - (root >> Antivector))   # [...] Antivector- <- Antivector-
matrix_skin = maps(vertices)                                                           # [...] Antivector-
```

Normalizing the weighted sum of compatible unit motors recovers dual-quaternion linear blending [[reference](#ref-15)]. For a half-turn twist at equal weights, the halfway motor turns the vertex by a quarter turn at the same radius, whereas blending the point maps collapses it onto the axis. Unit motors represent rigid transformations only, so scale and shear require a separate treatment. Likewise, applying rigid transformations per vertex with spatially varying weights does not guarantee global volume preservation.

## Robotics and rigid-body mechanics

<a id="motion-and-force-in-robot-control"></a>

### Appendix: motion and force in robot control

A robot arm can slide a tool along a wall while pressing against it. In frictionless contact, the wall exerts a normal force on the moving tool while delivering zero mechanical power. The tool's motion is tangent to the wall, whereas the contact force is perpendicular to it.

In spatial mechanics, zero-power reciprocity between a motion twist and an applied force wrench defines this condition cleanly [references: [2](#ref-2), [3](#ref-3)]. Motion and force occupy dual spaces paired into power, whereas a Euclidean dot product on six motion coordinates mixes angular and linear rates and depends on the unit of length. The regressive power pairing [[chapter](complementarity.md#claims)] keeps the same physical meaning in every choice of units.

In a robot arm example [[notebook](../examples/mechanics/robot_arm/robot_arm.ipynb)], each joint axis describes the motion per unit joint angle, and the preceding joint motors carry that axis into the world frame. Pairing each carried axis with the tool `forque` yields the static torque about every joint in one line.

```python
joint_torques = (frames >> axes) & forque                      # [...] Scalar+
```

Any force line intersecting a joint axis produces zero torque about it, and summing each joint torque multiplied by its angular speed equals the total power `twist & forque` at the tool.

### Appendix: spatial vectors and rigid-body mechanics

Shifting the reference origin alters the linear velocity assigned to a rotating frame and alters the moment of a force in the dual way. In six-dimensional spatial-vector algebra, motions and forces therefore occupy dual coordinate spaces with paired six-by-six Plücker transformation matrices and two distinct cross-product operators [[reference](#ref-3)].

In projective geometric algebra, one unit motor transports both a twist and a forque between frames through `motor >> value`, and one commutator supplies the infinitesimal rate of change for both. Because the motor preserves the regressive pairing [[chapter](regressive_product.md#kinetic-energy-and-power)], the transformed twist and forque still pair into the same instantaneous power, as in Cayley–Klein rigid-body mechanics [references: [16](#ref-16), [17](#ref-17)] and projective dynamics [[reference](#ref-18)].

The same structure carries into robot odometry [[notebook](../examples/estimation/odometry/odometry.ipynb)], where a pose correction is a twist and the cost differential is a forque. Information maps a twist to a forque while covariance acts in the opposite direction, yet both transport between frames by the same sandwich change of variables [[chapter](multiple_lenses.md#2-the-geometric-lens)]. Each preconditioning step then maps a forque residual directly back to a twist update.

In six-dimensional spatial-vector notation [[reference](#ref-3)], motions and forces transform by $X$ and $X^* = X^{-\mathsf T}$ and evolve under separate cross-product operators $\times$ and $\times^*$.

### Appendix: inertia and vorticity across dimensions

In three spatial dimensions, an angular velocity has three independent components, which allows storing it as a three-component arrow along the rotation axis. That correspondence breaks down in two dimensions, where only one independent rotation exists, and in four dimensions, where six independent rotation planes exist. A plane of rotation spans two directions in every dimension.

Conventional rigid-body dynamics uses a three-by-three inertia tensor for rotation about a fixed point and a six-by-six spatial inertia matrix in three dimensions to include translation [[reference](#ref-2)]. In a spinning top example [[notebook](../examples/mechanics/spinning_top/spinning_top.ipynb)], joining each weighted mass point with its commutator velocity assembles the complete projective inertia map in two lines [[chapter](extensors_and_tensors.md#from-momentum-to-inertia)].

```python
velocities = points.commutator(Bivector)                       # [...] Antivector- <- Bivector+
inertia = (masses * points).regressive(velocities).sum()       # [] Antibivector- <- Bivector+
```

The same expression builds three-dimensional spatial inertia in a rattleback example [[notebook](../examples/mechanics/rattleback/rattleback.ipynb)]. In Euclidean space, it builds rotational inertia across three, four and five dimensions in a tennis racket example [[notebook](../examples/mechanics/tennis_racket/tennis_racket.ipynb)], handling three, six and ten rotation planes identically.

Fluid vorticity exposes the same dimensional split. In a planar vortex calculation [[notebook](../examples/fluids/vortices/vortices.ipynb)], taking the geometric derivative of the velocity field yields the divergence as a scalar and the vorticity as a bivector in the plane of the flow, avoiding the three-dimensional cross-product curl. Its bivector components equal twice the antisymmetric spin rate of the velocity gradient [[reference](#ref-5)].

## Continuum mechanics and structures

<a id="area-elements-and-stress-measures"></a>

### Appendix: area elements and stress measures

The force acting on a material surface patch depends on both its area and its orientation. Stretching a sheet to twice its width doubles the total force on a parallel face under uniform traction. Quoting that force per unit reference area rather than per unit deformed area therefore differs by a factor of two.

In an area transport example [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)], deforming a patch's spanning edges and joining them extends a point deformation directly to oriented area patches through its outermorphism. Taking the adjugate of that area map pulls flux densities back onto the reference patches without requiring an inverse.

```python
areas = deformation.outermorphism(Antibivector)                # [] Antibivector- <- Antibivector-
flux_pullback = areas.adjugate()                               # [] Bivector+ <- Bivector+
```

<p align="center"><a href="../examples/mechanics/area_transport/area_transport.ipynb"><img src="../plots/area_transport.gif" alt="A cube sheared and flattened to zero volume on the left, with bars tracking its three face areas and volume on the right" width="600" /></a></p>

*Figure: a cube sheared and flattened to zero volume (left) while bars track its three face areas and volume (right); horizontal faces retain finite area at collapse [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)].*

Both maps remain well-defined at zero volume, whereas formulas dividing by the deformation inverse fail at collapse even on horizontal faces whose areas remain finite. That algebraic continuation extends area transport through singular maps; physical conversion between Cauchy and Piola–Kirchhoff stresses still requires a regular deformation. For a regular deformation, Cauchy stress maps a current area patch to its force, and composing it with `areas` yields the first Piola–Kirchhoff stress on reference patches. Pulling the resulting force back by the inverse deformation then gives the second Piola–Kirchhoff stress.

In continuum mechanics, a regular orientation-preserving deformation gradient $F$ with determinant $J$ transports oriented area elements by $n\thinspace da = J F^{-\mathsf T} N\thinspace dA$ [[reference](#ref-5)], giving the first and second Piola–Kirchhoff stresses $P = J\sigma F^{-\mathsf T}$ and $S = F^{-1}P$ from Cauchy stress $\sigma$ [[reference](#ref-6)].

### Appendix: stress index conventions

A stress component specifies both a cut face and the direction of the force acting across that face. Under balance of angular momentum, the Cauchy stress is symmetric [[reference](#ref-6)], so swapping its two indices leaves every number unchanged and passes any check run on Cauchy stress alone.

The first Piola–Kirchhoff stress exposes an index swap immediately because its two arguments live in different configurations: the cut face belongs to the reference configuration while the force belongs to the current one [[reference](#ref-6)]. Under a simple shear, the horizontal faces of a block stay horizontal while two vertical faces tilt. Uniform pressure then adds a vertical force component on each tilted vertical face without producing any horizontal force on the horizontal faces. Transposing the map therefore mixes two distinct physical roles and gives the wrong traction.

In an elastic stress example [[notebook](../examples/mechanics/stress/stress.ipynb)], the Cauchy stress declares the extrinsic cut plane as input and the intrinsic traction as output directly in its map type. On oriented patches, composing a patch-typed Cauchy stress with area transport [[appendix](#area-elements-and-stress-measures)] shifts the face argument to the reference configuration while keeping the force in the current one, so composition order records which argument moved.

### Appendix: elasticity and compressed tensor notation

A symmetric three-dimensional strain has six independent components, so elasticity codes routinely pack stress and strain into six-component columns. Because each off-diagonal shear term occurs twice in the full contraction of stress with strain yet only once in an ordinary dot product of six-element arrays, packing introduces scaling conventions.

Voigt notation doubles the shear strains while leaving shear stresses unscaled, whereas Kelvin notation multiplies both shear stresses and shear strains by the square root of two [[reference](#ref-13)]. Both conventions preserve the elastic strain-energy pairing when stress and strain use compatible shear factors, whereas mixing them corrupts the pairing.

In a crystal wave example [[notebook](../examples/mechanics/crystal_waves/crystal_waves.ipynb)], the stiffness extensor takes a cut face, a displacement and a wavevector directly to the traction on that face without packing into six-component arrays. Supplying the unit wave heading as both the face and the wavevector produces the Christoffel operator on displacements in one line. Solving against the displacement metric then yields the squared phase speeds (times density) and polarizations directly.

```python
christoffel = crystal(heading, Antivector, heading)            # [] Vector+ <- Antivector-
elastic = christoffel(Antivector) & Antivector                 # [] Scalar+ <- (Antivector-, Antivector-)
length_squared = Antivector.dot(Antivector)                    # [] Scalar+ <- (Antivector-, Antivector-)
values, polarizations = elastic.eigh(length_squared)           # [3] Scalar+, [3] Antivector-
```

A shear-packing convention enters only when importing material constants already stored in a compressed six-by-six table.

### Appendix: vibration modes

A plate suspended on springs [[notebook](../examples/mechanics/modes/modes.ipynb)] can translate and turn, and in each normal mode its elastic load and inertial load balance at one frequency. Both stiffness and inertia map a motion twist of the plate to a forque.

Twist and forque coordinates can sit in different orders or carry relative signs [[chapter](adjugate.md#coordinate-matrices)], so a physically reciprocal stiffness map can still have an asymmetric raw coefficient array. Blindly averaging that raw array with its transpose to force symmetry then alters the physical stiffness.

Pairing the output forque of each map with a second twist puts both arguments in the same twist space. For the suspended plate, summing spring dyads and mass-point inertias yields symmetric bilinear energy maps directly.

```python
elastic = Bivector & stiffness                                 # [] Scalar+ <- (Bivector+, Bivector+)
kinetic = Bivector & inertia                                   # [] Scalar+ <- (Bivector+, Bivector+)
values, modes = elastic.eigh(kinetic)                          # [3] Scalar+, [3] Bivector+
```

The resulting three mode twists are orthogonal under the inertia pairing, their eigenvalues give the squared angular frequencies, and any rigid motion unrestrained by the springs appears at zero frequency.

In structural dynamics, this generalized eigenvalue problem is written as $Ku = \omega^2 Mu$, with symmetric stiffness $K$ and symmetric positive-definite mass $M$, yielding real eigenvalues and $M$-orthogonal modes [[reference](#ref-7)], while an unconstrained body can retain zero-frequency rigid modes in $K$.

## Electromagnetism, gravity and particle physics

### Appendix: electromagnetic constitutive laws and moving media

A local linear electromagnetic medium maps six field components to six excitation components, yielding a thirty-six-component constitutive relation [[reference](#ref-14)]. Splitting spacetime into electric and magnetic three-vectors partitions that relation into four three-by-three blocks, including two magnetoelectric blocks that couple electric and magnetic quantities. When a simple dielectric moves past an observer, its rest-frame polarization mixes electric and magnetic fields in the laboratory. The conventional Minkowski relations therefore introduce velocity cross products coupling all four three-vector fields [[reference](#ref-11)].

Premetric electrodynamics distinguishes field strength from excitation [[reference](#ref-14)]. In an oriented spacetime algebra [[chapter](orientation.md)], a local linear constitutive law [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)] maps an extrinsic field bivector to an intrinsic excitation antibivector. Changing a crystal's response along its three axes modifies that map directly while keeping Maxwell's equations intact.

To move the medium into the laboratory frame, a single Lorentz boost carries the laboratory field back to the rest frame, evaluates `rest_medium`, and boosts the resulting excitation back to the laboratory.

```python
moving_medium = boost >> rest_medium(boost << Bivector)        # [] Antibivector- <- Bivector+
```

Boosting only the output would leave the input field in the rest frame. The same map transport [[chapter](multiple_lenses.md#2-the-geometric-lens)] works even when input and output spaces have different dimensions. For a moving charge [[notebook](../examples/electromagnetism/moving_charge/moving_charge.ipynb)], it boosts the field gradient from a four-component displacement to a six-component field change.

In matrix notation, transforming a linear map $T$ between frames reads $A_{\mathrm{out}} T A_{\mathrm{in}}^{-1}$, where separate matrices represent the same boost on each space.

### Appendix: electromagnetic boosts and Thomas precession

A charge at rest produces only an electric field, whereas an observer moving past it measures both electric and magnetic fields. Vector electrodynamics transforms the electric and magnetic components parallel and transverse to the velocity through separate sets of formulas [[reference](#ref-19)]. In spacetime algebra, the same observer change transforms the whole field bivector as `boost >> field` [[reference](#ref-20)].

For a charge in uniform motion [[notebook](../examples/electromagnetism/moving_charge/moving_charge.ipynb)], one boost of the rest solution yields the complete field, while an accelerating charge also depends on its acceleration at the retarded time.

<p align="center"><a href="../examples/electromagnetism/moving_charge/moving_charge.ipynb"><img src="../plots/radiating_charge_fast.gif" alt="A charge circling near the speed of light, sending a spiral wave of boosted electromagnetic field outward" width="300" /></a></p>

*Figure: spiral radiation pattern from a charge orbiting near the speed of light, where distant points sample earlier retarded positions along the orbit [[notebook](../examples/electromagnetism/moving_charge/moving_charge.ipynb)].*

Tracking full frames rather than velocities alone becomes decisive when composing non-collinear boosts. The product of two boosts in different directions is generally a boost combined with a spatial rotation, whose angle is not specified by the resultant velocity alone [[reference](#ref-21)]. In a Thomas precession example [[notebook](../examples/relativity/thomas_precession/thomas_precession.ipynb)], multiplying the boost rotors carries the entire frame forward, and dividing out the pure boost to the final velocity leaves the Wigner rotation directly. At low speeds, the accumulated rotation supplies the Thomas correction that halves the naive nonrelativistic spin–orbit term [[reference](#ref-21)].

### Appendix: spacetime curvature and tidal maps

Spacetime curvature measures how a frame turns when carried around an infinitesimal loop. Treating curvature as a linear map from spacetime areas to rotation and boost planes [[reference](#ref-12)] places it inside a six-by-six space of 36 components before any symmetry constraint is imposed. For a torsion-free metric connection, symmetry of the map under the spacetime pairing leaves 21 independent entries, and the algebraic Bianchi identity reduces that count to 20 [[reference](#ref-12)].

In a gravitational wave example [[notebook](../examples/relativity/curvature/curvature.ipynb)], a vacuum plane wave with null `wave` vector and orthogonal transverse slices `first_slice` and `second_slice` assembles directly from two null-plane dyads with opposite weights that cancel the Ricci trace. Rotating by an eighth turn in the transverse plane maps the plus polarization straight into the cross polarization.

```python
first_plane = wave ^ first_slice                                                                       # [] Bivector+
second_plane = wave ^ second_slice                                                                     # [] Bivector+
curvature = first_plane * (first_plane & Antibivector) - second_plane * (second_plane & Antibivector)  # [] Bivector+ <- Antibivector-
tidal = curvature(observer & Antivector) & observer                                                    # [] Vector+ <- Antivector-
```

Joining an observer's four-velocity with a spatial separation builds the spacetime ribbon spanned by that separation. Evaluating `curvature` yields the rotation-boost plane on that ribbon, and pairing once more with `observer` returns the tidal measurement. Converting that vector measurement into a spatial tidal acceleration then requires only one metric dual step, keeping geometric pairings separate from metric conversion.

In tensor notation, the Riemann tensor $R^\alpha{}_{\beta\mu\nu}$ begins with four indices and 256 raw components. Lowering the first index with the metric exposes antisymmetry in both pairs, pair-exchange symmetry cuts the count to 21, and the algebraic Bianchi identity reduces it to 20. Forming the tidal acceleration then contracts twice against the four-velocity and once against the separation.

### Appendix: electroweak masses from Higgs vacuum stiffness

In a real four-dimensional internal space `s+ a+ d+ e+` [[chapter](standard_model.md)], the Higgs field is an internal vector whose vacuum aligns along `vacuum_axis` (`s`). Internal Hodge duality splits the six internal rotation planes into two commuting triples: three self-dual left weak planes and three anti-self-dual right planes, one of which carries hypercharge. The physical electroweak gauge field lives on those four gauged directions out of the six internal planes.

The commutator of a gauge plane with the vacuum vector `vev * vacuum_axis` gives its infinitesimal displacement, and composing with the projection `compliance(ew_metric)` restricts that map to the four gauged planes. Pulling the Euclidean duality map on internal vectors back through `higgs_shift` via its adjugate builds the Higgs vacuum stiffness map [[notebook](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb)]. Pairing that map with a gauge plane then yields the squared length of the vacuum displacement.

```python
higgs_shift = Bivector.commutator(vev * vacuum_axis)(compliance(ew_metric))  # [] Vector+ <- Bivector+
higgs_stiffness = higgs_shift.adjugate()(higgs_shift(Bivector).dual())       # [] Antibivector- <- Bivector+
```

Pairing `higgs_stiffness` against the coupling-weighted gauge metric on the four gauged directions yields the same generalized eigenvalue problem used for structural vibration modes [[appendix](#appendix-vibration-modes)]. One plane (`de`) leaves the vacuum direction `s` fixed and stays massless as the photon. Two degenerate modes form the charged W bosons, and the fourth forms the heavier neutral Z boson. The mass-angle relation between the W and Z masses follows directly from the generalized eigenproblem without introducing a mixing rotation by hand.

<p align="center"><img src="https://media.numga.org/articles/electroweak_higgs_mass_waves-73c9b257.webp" alt="Four-lane live nonlinear gauge-Higgs wave animation showing a light-cone photon pulse beside massive Klein-Gordon wakes for W, Z, and the radial Higgs boson" width="560" /></p>

*Figure: four nonlinear gauge-Higgs wave channels evolved from rest, showing a light-cone photon pulse above oscillating massive wakes for the W, Z and radial Higgs modes [[notebook](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb)].*

In the standard complex doublet formulation, expanding the gauge-kinetic term $|D_\mu \Phi|^2$ in Pauli matrices yields a real symmetric four-by-four gauge-boson mass-squared matrix from the real part of the inner products between the gauged generator actions on the vacuum doublet. Rotating the neutral $(W^3, B)$ block through the weak mixing angle then separates the photon from the $Z$ boson.

## Sign and rotation conventions

### Appendix: reflections and sign rules

A line lying inside a mirror can represent either a direction of travel or an axis of rotation. Because the mirror fixes every point along the line, a direction of travel stays unchanged while a sense of rotation around the line reverses.

In an oriented geometric algebra [[chapter](orientation.md#a-line-in-a-mirror)], joining two points forms an intrinsic line while intersecting two planes forms an extrinsic line. Their orientations determine how `mirror >> line` acts, so one reflection operator produces the right sign for both constructions without an auxiliary determinant rule.

In Cartesian matrix notation, an orthogonal transformation $M$ acts on polar vectors by $M$ and on axial vectors by $\det(M)\thinspace M$ [references: [22](#ref-22), [23](#ref-23)]. Every function taking a three-component coordinate array therefore relies on external documentation or programmer memory to apply the determinant factor on axial quantities and omit it on polar ones.

### Appendix: quaternion conventions

Two quaternion libraries can agree on how a single unit quaternion rotates a vector and still disagree on the order in which successive rotations compose. Applying a quarter turn about one axis followed by a quarter turn about a perpendicular axis exposes a flipped multiplication convention immediately, whereas two turns about the same axis cannot distinguish them.

Quaternion conventions also vary in whether a rotation relates world coordinates to body coordinates or the reverse [[reference](#ref-24)], as well as in whether the scalar component sits first or last in memory. In geometric algebra, the basis planes x∧y, y∧z and z∧x fix the multiplication table internally through the geometric product, and `rotor >> value` versus `rotor << value` separates forward and inverse actions explicitly.

Neither geometric algebra nor Lie-group `Exp`/`Log` conventions eliminate interface choices when exchanging raw numbers between software packages. External boundaries still require agreement on coefficient order, frame sense and which side an incremental pose update acts on. Within the algebra itself, however, the geometric product fixes how planes compose without choosing between competing quaternion multiplication tables.

## References

1. <a id="ref-1"></a>[*Bundle Adjustment — A Modern Synthesis*](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Triggs00.pdf) (Bill Triggs, Philip F. McLauchlan, Richard I. Hartley and Andrew W. Fitzgibbon, *Vision Algorithms: Theory and Practice*, 2000).
2. <a id="ref-2"></a>[*A Mathematical Introduction to Robotic Manipulation*](https://www.cds.caltech.edu/~murray/books/MLS/pdf/mls94-complete.pdf) (Richard M. Murray, Zexiang Li and S. Shankar Sastry, 1994).
3. <a id="ref-3"></a>[*A Beginner's Guide to 6-D Vectors (Part 1)*](https://bleyer.org/files/A%20Beginner%27s%20Guide%20to%206-D%20Vectors%20-%20Feathersone%20%28IEEE%2C%202010%29.pdf) (Roy Featherstone, *IEEE Robotics & Automation Magazine*, 2010).
4. <a id="ref-4"></a>[*Physically Based Rendering: From Theory to Implementation*](https://pbr-book.org/4ed/Geometry_and_Transformations/Applying_Transformations) (Matt Pharr, Wenzel Jakob and Greg Humphreys, 4th ed., 2023).
5. <a id="ref-5"></a>[*Mathematical Foundations of Elasticity*, Chapter 1](https://authors.library.caltech.edu/records/s9jhk-sn323/files/MFE_Chapter_1.pdf?download=1) (Jerrold E. Marsden and Thomas J. R. Hughes, 1983; Dover ed., 1994).
6. <a id="ref-6"></a>[*Mathematical Foundations of Elasticity*, Chapter 2](https://authors.library.caltech.edu/records/s9jhk-sn323/files/MFE_Chapter_2.pdf?download=1) (Jerrold E. Marsden and Thomas J. R. Hughes, 1983; Dover ed., 1994).
7. <a id="ref-7"></a>[*Numerical Methods for Large Eigenvalue Problems*](https://www-users.cse.umn.edu/~saad/eig_book_2ndEd.pdf) (Yousef Saad, revised ed., 2011).
8. <a id="ref-8"></a>[*A Purely Algebraic Justification of the Kabsch–Umeyama Algorithm*](https://nvlpubs.nist.gov/nistpubs/jres/124/jres.124.028.pdf) (Jim Lawrence, Javier Bernal and Christoph Witzgall, *Journal of Research of NIST*, 2019).
9. <a id="ref-9"></a>[*As-Rigid-As-Possible Surface Modeling*](https://igl.ethz.ch/projects/ARAP/arap_web.pdf) (Olga Sorkine and Marc Alexa, *Symposium on Geometry Processing*, 2007).
10. <a id="ref-10"></a>[*Closed-form solution of absolute orientation using unit quaternions*](https://people.csail.mit.edu/bkph/papers/Absolute_Orientation.pdf) (Berthold K. P. Horn, *Journal of the Optical Society of America A*, 1987).
11. <a id="ref-11"></a>[*The Constitutive Relations and the Magnetoelectric Effect for Moving Media*](https://arxiv.org/pdf/1204.0114) (Tomislav Ivezić, 2012).
12. <a id="ref-12"></a>[*Gravity, gauge theories and geometric algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran and Stephen Gull, *Philosophical Transactions of the Royal Society A*, 1998; arXiv, 2004).
13. <a id="ref-13"></a>[*On VOIGT and KELVIN Matrix Notations of Second-Order Tensors*](https://d-nb.info/1263215041/34) (Ralf Schlebusch, *PAMM*, 2019).
14. <a id="ref-14"></a>[*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin and Yuri N. Obukhov, 2006).
15. <a id="ref-15"></a>[*Skinning with Dual Quaternions*](https://users.cs.utah.edu/~ladislav/kavan07skinning/kavan07skinning.pdf) (Ladislav Kavan, Steven Collins, Jiří Žára and Carol O'Sullivan, *Symposium on Interactive 3D Graphics and Games*, 2007).
16. <a id="ref-16"></a>[*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; extended preprint of AGACSE 2010).
17. <a id="ref-17"></a>[*Geometry, Kinematics, and Rigid Body Mechanics in Cayley–Klein Geometries*](https://depositonce.tu-berlin.de/bitstreams/5a02e6fc-d9c3-4e6f-a5ab-f4a970e81209/download) (Charles Gunn, Doctoral Dissertation, Technische Universität Berlin, 2011; DOI `10.14279/depositonce-3058`).
18. <a id="ref-18"></a>[*May the Forque Be with You: Dynamics in PGA*](https://bivector.net/PGAdyn.pdf) (Leo Dorst and Steven De Keninck, 2022).
19. <a id="ref-19"></a>[*The Feynman Lectures on Physics*, Vol. II, Chapter 26: Lorentz Transformations of the Fields](https://www.feynmanlectures.caltech.edu/II_26.html) (Richard P. Feynman, Robert B. Leighton and Matthew Sands, 1964).
20. <a id="ref-20"></a>[*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, 2003).
21. <a id="ref-21"></a>[*Relativistic velocity space, Wigner rotation and Thomas precession*](https://arxiv.org/pdf/gr-qc/0501070) (John A. Rhodes and Mark D. Semon, *American Journal of Physics*, 2004; arXiv, 2005).
22. <a id="ref-22"></a>[*The Feynman Lectures on Physics*, Vol. I, Chapter 52: Symmetry in Physical Laws](https://www.feynmanlectures.caltech.edu/I_52.html) (Richard P. Feynman, Robert B. Leighton and Matthew Sands, 1963).
23. <a id="ref-23"></a>[*Physics of Continuous Matter*, Chapter 2: Space and time](https://cns.gatech.edu/~predrag/courses/PHYS-4421-04/lautrup/7.7/space.pdf) (Benny Lautrup, rev. 7.7, 2004).
24. <a id="ref-24"></a>[*Why and How to Avoid the Flipped Quaternion Multiplication*](https://arxiv.org/pdf/1801.07478) (Hannes Sommer, Igor Gilitschenski, Michael Bloesch, Stephan Weiss, Roland Siegwart and Juan Nieto, *Aerospace*, 2018).
