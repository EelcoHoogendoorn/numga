# Extensors and common practice

This document compares common formulations of applied problems with their counterparts in geometric algebra and extensors [[chapter](multiple_lenses.md)]. The comparisons concern practical choices such as how to weight an observation, transport a force or distinguish a rotation from a reflection.

In some cases a familiar algorithm follows directly from the geometry. In others the choice of representation changes the calculation itself. For instance, averaging two rigid motions and averaging their actions on a point give visibly different results at a twisting joint.

| Subject | Examples |
| --- | --- |
| [Maps and numerical methods](#maps-and-numerical-methods) | [Camera alignment](#scene-reconstruction-and-camera-alignment), [robot control](#motion-and-force-in-robot-control), [surface normals](#surface-normals-under-deformation), [area transport](#area-elements-and-stress-measures), [vibration modes](#vibration-modes), [rotation fitting](#fitting-a-rotation), [moving media](#material-laws-in-moving-frames) |
| [Tensor representations](#tensor-representations) | [Inertia, vorticity and curvature](#inertia-vorticity-and-curvature), [elasticity](#elasticity-and-compressed-tensor-notation), [stress conventions](#stress-index-conventions), [electromagnetic response](#electromagnetic-constitutive-tensors) |
| [Geometric algebra](#applied-geometric-algebra-idioms) | [Skinning](#blending-rigid-motions), [spatial vectors](#spatial-vectors-and-rigid-body-mechanics), [Lorentz boosts](#boosting-fields-and-composing-boosts), [reflections](#reflections-and-sign-rules), [quaternions](#quaternion-conventions) |

## Maps and numerical methods

A numerical method often evaluates a map in one direction and transfers a measurement in the other. The adjugate [[chapter](adjugate.md)] takes a measurement on the output back to the input, even when the forward map loses information.

### Scene reconstruction and camera alignment

A camera records the image of a landmark but leaves its depth undetermined. Several cameras viewing the same landmark from different directions can resolve its depth. In bundle adjustment the landmark positions and camera poses are estimated together by minimizing the weighted errors in the images [[reference](#ref-1)].

In multiview reconstruction [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], an ellipse on the sensor describes the uncertainty in a measured image position. Pulling its quadratic cost back through the camera gives a cone in the scene [[chapter](frameworks.md#quadratic-measurements)]. Each point on the sight line has zero cost.

<p align="center"><a href="../examples/estimation/multiview/multiview_reconstruction.ipynb"><img src="../plots/multiview_convergence.gif" alt="Three cameras aligning step by step, with their sight cones and the splat ellipsoids they fuse into" width="300" /></a></p>

*Each camera contributes a cone for each landmark. The orange ellipsoids show the combined uncertainty as the cameras move into alignment.*

A displacement along the long axis of the ellipse costs less than an equally large displacement along its short axis. Because the cone already includes this weighting, doubling the weight of an observation doubles its contribution to the cost.

At a trial landmark position the cone gives a polar plane that measures the slope of the cost up to a constant factor. Treating its coefficients as a residual in a second least squares problem would square the weight, so doubling the weight would quadruple the contribution.

In a camera update [[chapter](geometric_linear_algebra.md#newtons-method-and-camera-alignment)], each camera sees the landmarks in its own frame. A small change of pose moves these local positions. Pairing the polar plane with the motion gives the slope, while applying the cone to the motion itself gives the Gauss–Newton curvature. The mask `free_cameras` keeps the anchored cameras fixed.

```python
motion = -Twist.commutator(local_centres)                      # [landmarks, cameras] Antivector- <- Bivector+
curvature = (cones(motion) & motion).sum(axis=0)               # [cameras] Scalar+ <- (Bivector+, Bivector+)
slope = (cones(local_centres) & motion).sum(axis=0)            # [cameras] Scalar+ <- Bivector+
step = curvature.lstsq(-slope, rcond=1e-4) * free_cameras      # [cameras] Bivector+
```

The joint update [[chapter](geometric_linear_algebra.md#shared-landmarks)] also allows each landmark to move. Its displacement has three components because the homogeneous weight stays fixed. Eliminating these displacements by a Schur complement requires the observations to constrain all three directions. A single sight line still leaves the depth free.

In matrix notation, substituting a motion with Jacobian $M$ into a quadratic cost with matrix $Q$ gives the curvature $M^{\mathsf T}QM$. Squaring the residual $Qx$ instead gives $M^{\mathsf T}Q^{\mathsf T}QM$.

### Motion and force in robot control

A robot arm can slide a tool along a wall while pressing against it. In frictionless contact the wall exerts a force on the moving tool but supplies no power. The tool velocity is tangent to the wall and the contact force is normal to it.

In spatial mechanics the power pairing between a motion and a force defines this reciprocity [[reference](#ref-2)]. A Euclidean dot product between two lists of six motion coordinates mixes angular and linear rates [[reference](#ref-3)]. Changing the unit of length can then change which motions count as orthogonal. The power pairing [[chapter](complementarity.md#claims)] has the same physical meaning in either unit.

In a robot arm [[notebook](../examples/mechanics/robot_arm/robot_arm.ipynb)], each joint axis describes the motion per unit joint angle. The preceding joints carry that axis into the world frame. Pairing each axis with the load at the tool gives the torque about that joint.

```python
joint_torques = (frames >> axes) & forque                      # [joints] Scalar+
```

A push whose line passes through a joint axis produces zero torque about it. More generally, each joint torque multiplied by its angular rate gives that joint's contribution to the power `twist & forque`. Summing these contributions gives the power of the load at the tool.

### Surface normals under deformation

A surface normal can specify the outward side of a surface or record the winding of a triangle. A reflection in the plane of the triangle [[notebook](../examples/orientation/normals/normals.ipynb)] fixes each corner and reverses the outward side. Applying the same transformation to both normals must therefore give a wrong answer for one of them.

For an invertible linear deformation the inverse transpose carries a plane normal forward while preserving its pairing with displacements [[reference](#ref-4)]. Carrying the oriented area of a triangle forward introduces an additional factor of the determinant, which is minus one for a reflection.

The two orientations [[chapter](orientation.md#orientation)] occur naturally in the construction of the surface. Joining the corners in order gives an intrinsic patch. A plane equation specifies an extrinsic side by the sign it assigns to a point.

A plane condition on the deformed surface also defines a condition on the original points. For a deformation taking points from input to output, the adjugate [[chapter](adjugate.md)] supplies this backward map.

```python
input_plane = deformation.adjugate()(output_plane)             # [] Vector+
```

This pullback remains defined through a collapse. Transporting a given input plane forward while preserving its readings requires solving the equation for `output_plane`. An invertible deformation gives a unique solution, recovering the inverse transpose.

### Area elements and stress measures

The force on a patch of material depends on its area and orientation. Stretching a sheet to twice its width doubles the force on a face parallel to the sheet under the same uniform traction. The same force can be quoted per unit of original area or per unit of deformed area. In this example the two answers differ by a factor of two.

An area transport calculation [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)] carries a patch forward by deforming both its edges and joining the results. This extension of the deformation to areas is its outermorphism. The adjugate of the area map takes a flux measurement back to the original patch.

```python
areas = deformation.outermorphism(Patch)                       # [] Antibivector- <- Antibivector-
flux_pullback = areas.adjugate()                               # [] Bivector+ <- Bivector+
```

<p align="center"><a href="../examples/mechanics/area_transport/area_transport.ipynb"><img src="../plots/area_transport.gif" alt="A cube sheared and flattened to zero volume on the left, with bars tracking its three face areas and volume on the right" width="600" /></a></p>

*As the cube flattens, its volume vanishes while its horizontal faces retain their area. The bars track the three face areas and the volume.*

Both maps remain defined at zero volume, whereas an inverse deformation fails there even for the surviving horizontal faces. The algebraic transport of area extends through the collapse, while the usual physical conversion of stresses assumes a regular deformation.

For a regular deformation the Cauchy stress gives the force on a current patch. Applying `areas` first gives the force on the image of a reference patch, the first Piola–Kirchhoff stress. Taking the resulting force back by the inverse deformation gives the second Piola–Kirchhoff stress.

In continuum mechanics a deformation gradient $F$ with positive determinant $J$ carries area vectors by $n\thinspace da=JF^{-\mathsf T}N\thinspace dA$ [[reference](#ref-5)]. For Cauchy stress $\sigma$ the two conversions give $P=J\sigma F^{-\mathsf T}$ and $S=F^{-1}P$ [[reference](#ref-6)].

### Vibration modes

A plate suspended on springs [[notebook](../examples/mechanics/modes/modes.ipynb)] can translate and turn. In a normal mode the elastic restoring load and the inertial load balance at a single frequency. The stiffness and inertia both map a motion of the plate to a forque.

In structural mechanics the vibration problem is usually written $Ku=\omega^2Mu$, with symmetric stiffness $K$ and symmetric positive-definite mass $M$ [[reference](#ref-7)]. This symmetry expresses physical reciprocity, because exchanging two displacements leaves the work done by the induced load unchanged.

The coefficients of a twist and a forque can occur in different orders and with different signs [[chapter](adjugate.md#coordinate-matrices)]. A symmetric stiffness can then have an asymmetric array of coefficients. Averaging the array with its transpose changes the stiffness.

Pairing the output of each map with a second twist puts both arguments in the same space. For the suspended plate the spring and mass contributions each give a symmetric bilinear map by construction.

```python
elastic = Twist & stiffness                                   # [] Scalar+ <- (Bivector+, Bivector+)
kinetic = Twist & inertia                                     # [] Scalar+ <- (Bivector+, Bivector+)
values, modes = elastic.eigh(kinetic)                         # [3] Scalar+, [3] Bivector+
```

The three modes [[notebook](../examples/mechanics/modes/modes.ipynb)] are orthogonal under the inertia pairing and their eigenvalues are squared angular frequencies. A rigid motion left free by the springs has zero frequency.

### Fitting a rotation

The best orthogonal fit between two sets of vectors can be a reflection. In fitting a rotation by singular value decomposition, the Kabsch–Umeyama algorithm checks the determinants of the factors and corrects the orientation when necessary [[reference](#ref-8)].

For example, surface deformation [[notebook](../examples/surfaces/arap/arap.ipynb)] with a penalty on local distortion involves fitting a rotation at each vertex [[reference](#ref-9)]. The edges incident on a vertex should line up as closely as possible with their original directions after rotation.

In three-dimensional geometric algebra every unit rotor gives a proper rotation. The inner product of a deformed edge with its rotated original measures their alignment. Because the rotor acts on both sides of the original edge, the score is quadratic in its four coefficients.

```python
alignment = (weights * edges.dot(Rotor >> rest_edges)).sum(axis=0)  # [] Scalar+ <- (Even+, Even+)
values, rotors = alignment.eigh()                                   # [4] Scalar+, [4] Even+
rotation = rotors[values.argmax()].normalized()                     # [] Even+
```

The largest eigenvalue gives the best alignment. This is the unit-quaternion solution from photogrammetry [[reference](#ref-10)]. In the surface calculation [[notebook](../examples/surfaces/arap/arap.ipynb)], the sandwich product supplies the entries of the four-by-four eigenproblem and the choice of rotors excludes reflections.

A related point-cloud registration problem [[notebook](../examples/geometry/registration/registration.ipynb)] includes translation. The mismatch `target * Motor - Motor * source` is linear in the motor. In flat projective space the motor eigenproblem [[chapter](geometric_linear_algebra.md#point-cloud-registration)] selects the best translation for each rotation, so the two point clouds need no preliminary centring.

### Material laws in moving frames

In the rest frame of a simple dielectric, an electric field alone produces an electric polarization. Observing it in motion mixes the electric and magnetic parts of the field and of the excitation. The familiar three-vector relations for a moving medium contain cross products with the velocity [[reference](#ref-11)].

A local linear material law [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)] maps a spacetime field bivector to an excitation, and the boost from the rest frame to the laboratory acts on both. The laboratory field first goes back to the rest frame where the material law applies, and the resulting excitation returns to the laboratory.

```python
moving_medium = boost >> rest_medium(boost << Field)          # [] Antibivector- <- Bivector+
```

Boosting only the output would leave the input in the rest frame. The same change of frame [[chapter](multiple_lenses.md#2-the-geometric-lens)] also works when the two spaces have different dimensions. The field gradient of a moving charge [[notebook](../examples/electromagnetism/moving_charge/moving_charge.ipynb)], for example, takes a four-component displacement to a six-component change in the field.

In matrix notation the transformation of a map $T$ is $A_{\mathrm{out}}TA_{\mathrm{in}}^{-1}$. Each matrix represents the same change of frame on its respective space.

## Tensor representations

The number of components in a tensor often hides a choice of representation. Two examples are the use of three numbers for a rotation rate and six for the strain of an elastic body. The consequences show up when the dimension changes or when two quantities are paired.

### Inertia, vorticity and curvature

In three dimensions angular velocity has three components, just enough to store it as an arrow along the rotation axis. The correspondence fails in the plane, with one independent rotation, and in four dimensions, with six. A plane of rotation takes two independent directions in any dimension.

In rigid-body mechanics a three-by-three inertia matrix accounts for rotation about a fixed point. A six-by-six spatial inertia in three dimensions includes translations [[reference](#ref-2)]. In a spinning top [[notebook](../examples/mechanics/spinning_top/spinning_top.ipynb)], a single construction gives the inertia from a collection of mass points.

```python
velocities = points.commutator(Rate)                          # [points] Antivector- <- Bivector+
inertia = points.regressive(velocities * masses).sum()        # [] Antibivector- <- Bivector+
```

Each point contributes the join of its position with its linear momentum. The sum [[chapter](extensors_and_tensors.md#from-momentum-to-inertia)] includes both angular and linear momentum in projective geometry. The tennis racket [[notebook](../examples/mechanics/tennis_racket/tennis_racket.ipynb)] and rattleback [[notebook](../examples/mechanics/rattleback/rattleback.ipynb)] illustrate this calculation in three dimensions. In the plane and in four dimensions the same expression acts on a different number of rotation components.

In fluid mechanics the same distinction arises in taking the curl. For vortices in a plane [[notebook](../examples/fluids/vortices/vortices.ipynb)], the geometric derivative of the velocity gives the divergence as a scalar and the vorticity as a bivector in the plane of the flow. Its components give twice the antisymmetric part of the velocity gradient.

In spacetime two independent directions also specify an area on which to measure curvature. For a gravitational wave [[notebook](../examples/relativity/curvature/curvature.ipynb)], the Riemann curvature maps an oriented area to a generator of rotation or boost [[reference](#ref-12)]. Supplying the observer's velocity twice gives the tidal map from separations to relative accelerations.

In tensor notation the Riemann tensor of a torsion-free metric connection is antisymmetric within each pair of indices. Lowering its first index with the metric makes it symmetric under exchange of the pairs. The corresponding symmetry of the curvature map uses the spacetime pairing.

### Elasticity and compressed tensor notation

A symmetric three-dimensional strain has six independent components. Packing it into a column of six numbers affects the calculation of work. Each off-diagonal term occurs twice in the full contraction of stress with strain and only once in the dot product of the packed columns.

Engineering Voigt notation doubles the shear strains and leaves the shear stresses unchanged, whereas Kelvin notation multiplies both by the square root of two [[reference](#ref-13)]. Either convention recovers the missing factor of two, while mixing the two conventions changes the elastic work.

In a crystal wave [[notebook](../examples/mechanics/crystal_waves/crystal_waves.ipynb)], the stiffness directly gives the traction on a face for a specified displacement and wavevector. For a plane wave the wavefront face coincides with the wavevector plane, so supplying the unit heading twice gives the Christoffel operator on displacements.

```python
christoffel = crystal(heading, Direction, heading)             # [] Vector+ <- Antivector-
elastic = christoffel(Direction) & Direction                  # [] Scalar+ <- (Antivector-, Antivector-)
length_squared = Direction.dot(Direction)                     # [] Scalar+ <- (Antivector-, Antivector-)
values, polarizations = elastic.eigh(length_squared)          # [3] Scalar+, [3] Antivector-
```

The eigenvectors give the three polarizations and the eigenvalues give the density times the squared phase speeds. The calculation goes directly from the material law to an eigenproblem in the three displacement directions. A shear convention enters only if the material data arrive in a packed representation.

### Stress index conventions

A shear stress specifies both a face and the direction in which the force on that face is measured. In ordinary continuum mechanics balance of angular momentum makes the Cauchy stress symmetric [[reference](#ref-6)]. Interchanging the two indices can therefore pass every numerical check made with a symmetric stress.

The first Piola–Kirchhoff stress exposes the mistake. Its face belongs to the reference configuration while the force belongs to the current one. Transposing this map exchanges two physically distinct roles and generally changes the answer.

For example, a simple shear leaves the horizontal faces of a block horizontal and tilts two vertical faces. Under uniform pressure the force on a tilted face gains a vertical component. The horizontal faces experience no corresponding horizontal force.

An elastic stress calculation [[notebook](../examples/mechanics/stress/stress.ipynb)] declares the cut plane as input and the traction as output directly in the map's type. On oriented patches, composing Cauchy stress with area transport [[section](#area-elements-and-stress-measures)] moves the face input to the reference configuration while leaving the force in the current one. The order of composition therefore records which argument moved.

### Electromagnetic constitutive tensors

A local linear electromagnetic response in spacetime has six inputs and six outputs. Splitting both into electric and magnetic components gives four three-by-three blocks, including the two that couple electric and magnetic quantities.

Premetric electrodynamics distinguishes the ordinary field two-form from the twisted excitation two-form [[reference](#ref-14)]. In the oriented algebra [[chapter](orientation.md)], a field bivector and an excitation antibivector have the same number of coefficients and opposite orientations.

For example, a crystal [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)] can respond differently to electric fields along its three axes. Changing those three coefficients changes the material map. The same Maxwell equations apply, and a change of frame [[section](#material-laws-in-moving-frames)] carries the entire map into the laboratory.

## Applied geometric-algebra idioms

Some differences in practice arise before any map is constructed. For example, a rigid motion and the linear map by which it moves points admit different averages. This choice of representation [[chapter](representations.md#space-grade-and-orientation)] can change the shape of an animated limb.

### Blending rigid motions

In skeletal animation a vertex near a joint often follows two bones with comparable weights. For a half turn about a limb axis, the two predicted positions lie on opposite sides of the axis, so their average falls on the axis itself. That collapse is the pinching seen in linear blend skinning.

In skeletal skinning [[notebook](../examples/surfaces/skinning/skinning.ipynb)], a motor represents each bone's rigid motion. A motor and its negative give the same motion, so their signs must be chosen consistently before interpolation. The point map induced by a motor is insensitive to that sign.

With `root` and `tip` the two motors, `weights` gives the influence of the second bone at each vertex. The first blend averages the motors and the second averages their point maps.

```python
motors = (root + weights * (tip - root)).normalized()         # [vertices] Even+
points = motors >> vertices                                  # [vertices] Antivector-
maps = (root >> Point) + weights * ((tip >> Point) - (root >> Point))  # [vertices] Antivector- <- Antivector-
blended = maps(vertices)                                      # [vertices] Antivector-
```

The normalized motor blend gives the dual-quaternion skinning rule [[reference](#ref-15)]. In the half-turn example the halfway motor turns the vertex by a quarter turn, preserving its distance from the axis. Blending the point maps gives the midpoint between its two positions.

Each motor acts rigidly on its vertex. The weights can vary across the surface, so the resulting deformation can still change its volume. Scale and shear in the bone transformations require a separate treatment.

### Spatial vectors and rigid-body mechanics

Changing the origin changes the moment of a force and the linear velocity assigned to a rotating frame. In spatial-vector mechanics the six coordinates of a force and the six coordinates of a motion therefore have different transformation matrices. The two cross products also have distinct matrix representations [[reference](#ref-3)].

In projective geometric algebra, a single motor carries both a twist and a forque between frames, and the commutator gives the infinitesimal action in either case, as in Gunn's Cayley–Klein formulation of rigid-body mechanics [references: [16](#ref-16), [17](#ref-17)]. The regressive product [[chapter](regressive_product.md#kinetic-energy-and-power)] pairs the transformed twist and forque into the same instantaneous power as before, as developed in Dorst and De Keninck's projective dynamics [[reference](#ref-18)].

A similar distinction occurs in robot odometry [[notebook](../examples/estimation/odometry/odometry.ipynb)]. The correction to a pose is a twist and the differential of the cost is a forque. Information maps a correction to a forque, while covariance acts in the reverse direction. Both maps move with the frame by the same change of variables [[chapter](multiple_lenses.md#2-the-geometric-lens)]. In the iterative solve each preconditioning step takes a forque back to a twist, so the residual pairs with a motion.

### Boosting fields and composing boosts

A charge at rest has only an electric field, whereas an observer moving past it also measures a magnetic field. In vector electrodynamics separate formulas transform the components parallel and transverse to the velocity [[reference](#ref-19)]. In spacetime algebra the observer change acts on the whole field bivector as `boost >> field` [[reference](#ref-20)].

For a uniformly moving charge [[notebook](../examples/electromagnetism/moving_charge/moving_charge.ipynb)], a single boost of the rest solution suffices. For an accelerating charge the field also depends on the acceleration at the retarded time.

<p align="center"><a href="../examples/electromagnetism/moving_charge/moving_charge.ipynb"><img src="../plots/radiating_charge_fast.gif" alt="A charge circling near the speed of light, sending a spiral wave of boosted electromagnetic field outward" width="300" /></a></p>

*The spiral pattern comes from a charge circling close to the speed of light. More distant points receive the field from earlier positions on the orbit.*

The distinction between moving a velocity and moving a whole frame becomes apparent with successive boosts in different directions. Their product generally includes a spatial rotation. The resultant velocity alone leaves that rotation undetermined.

In Thomas precession [[notebook](../examples/relativity/thomas_precession/thomas_precession.ipynb)], the product of boost rotors carries the entire frame. Removing the pure boost to the final velocity leaves the Wigner rotation. At low speed the accumulated rotation gives the Thomas correction that halves the naive spin–orbit term [[reference](#ref-21)].

### Reflections and sign rules

A line lying in a mirror can represent a direction of travel or an axis of rotation. The mirror fixes every point along the line, so the direction of travel stays the same while a turn about the line reverses.

In three-dimensional Cartesian coordinates an orthogonal matrix $M$ acts on polar vectors by $M$ and on axial vectors by $\det(M)\thinspace M$ [references: [22](#ref-22), [23](#ref-23)]. The programmer needs to know which rule applies at each use of a three-component array.

In the oriented algebra [[chapter](orientation.md#a-line-in-a-mirror)], the order of two points defines an intrinsic line and the order of two intersecting planes defines an extrinsic line. Their orientations determine the action of `mirror >> line`. The same reflection therefore gives the appropriate sign for either construction.

### Quaternion conventions

Two quaternion libraries can agree on how to apply a single rotation and still disagree on the order of multiplication for successive rotations. A quarter turn about one axis followed by a quarter turn about a perpendicular axis exposes the difference. Two turns about the same axis cannot expose a reversal of order.

Quaternion conventions also differ in where the scalar component is stored and how the rotation relates the world and body frames [[reference](#ref-24)]. In geometric algebra the basis planes x∧y, y∧z and z∧x determine the multiplication table through the geometric product. The expressions `rotor >> value` and `rotor << value` specify the forward and inverse actions.

A change of software still requires agreement on the ordering of coefficients and the meaning of the frames. When updating a pose, the side on which a correction acts also specifies the frame of that correction.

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
