# Complementarity

This document proposes a common geometric origin for dual constructions encountered throughout applied mathematics and physics. Quantities that move with a space and quantities that measure or act on them transform in different ways, yet combine into invariant scalar measurements.

Since the distinction between the two kinds of quantities arises in the geometry itself, the same complementarity should recur wherever a physical theory builds on that geometry. A search for counterexamples across eighteen application domains, from projective geometry to quantum measurement, has yielded none [[section](#one-perspective-across-languages)].

## The ansatz

This ansatz expresses any geometric relation or physical measurement with an ordinary scalar value as a regressive product of two quantities [[chapter](regressive_product.md)]. The factors have complementary grades and opposite orientations [[chapter](orientation.md#orientation)], with the extrinsic factor (`+`) first and the intrinsic factor (`-`) second.

The difference between the two orientations shows up directly on adding a dimension [[chapter](orientation.md#from-the-plane-to-space)]. A rotation of the plane about a point mass fixes only the point occupied by the mass. Extending the same rotation to three dimensions leaves an entire line fixed, the axis of rotation, while the mass stays a single point.

The extrinsic generator of the rotation keeps its grade because a centre in the plane and an axis in space both have codimension two [[chapter](orientation.md#generators-and-carried-objects)]. The intrinsic point instead keeps its geometric dimension, so its grade rises with the ambient dimension. In the projective plane both have grade two, whereas in projective three-space only the point rises to grade three [[chapter](representations.md#testing-a-representation)].

The two quantities in a pairing may be given independently. In a quadratic expression, one is the image of the other under a ***duality map***, a linear extensor from a space to its complement, sending extrinsic elements to intrinsic ones or vice versa [[chapter](multiple_lenses.md)].

```python
scalar = extrinsic & intrinsic                # [] Scalar+
scalar = extrinsic & duality(extrinsic)       # [] Scalar+
scalar = duality(intrinsic) & intrinsic       # [] Scalar+
```

For example, the power supplied to a wheel is `rate & torque`, pairing its extrinsic rate of rotation with the intrinsic torque applied to it. The wheel's inertia maps the same rate to its intrinsic angular momentum, so `rate & inertia(rate)` gives twice its kinetic energy.

A projective quadric is a duality map in the opposite direction, sending an intrinsic point to its extrinsic polar plane [[appendix](#projective-quadrics-and-non-euclidean-distance)]. The point lies on the surface precisely when `quadric(point) & point` vanishes.

## Claims

### Metric independence

The regressive product of complementary grades requires a choice of unit volume and no metric [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)]. Where a measurement does depend on a metric, that metric enters explicitly as a duality map. For example, `metric(step) & step` gives the squared length of a displacement. Evaluating a specified complementary pairing needs no metric, whereas comparing the sizes of different directions or steps requires choosing one [[appendix](#uncertainty-principal-components-and-gradient-descent)].

Using a unit coordinate metric by default weights all coordinates equally, even when they measure quantities in different units. In settings where no single-space inner product is available, such as a metric-free space, a degenerate metric or variables with incompatible physical units, complementary pairing becomes unavoidable [[appendix](#appendix-when-no-inner-product-exists)].

### Dimension independence

In an algebra of dimension n, an extrinsic element of grade k pairs with an intrinsic element of grade n − k. Adding a dimension leaves the extrinsic grade unchanged and raises the intrinsic grade by one, so the two grades remain complementary. Placing the extrinsic factor first gives the same sign convention in even and odd dimensions.

The pairing relies only on complementary grades and opposite orientations, so the same structure extends when new degrees of freedom enter a model. A model can adjoin non-spatial basis directions or pull a local metric back through a varying frame map without introducing a new pairing rule [[appendix](#appendix-extending-to-new-degrees-of-freedom)].

### Reflection invariance

Reflection commutes with the regressive product [[chapter](orientation.md#an-orientation-aware-reflection)], so reflecting both factors has the same effect as reflecting their product. Because that product is an ordinary scalar, a mirror leaves the reading unchanged.

### Compatibility with linear maps

Any linear map `T` crosses the pairing through its adjugate [[chapter](adjugate.md)], even when `T` has no inverse. A measurement on a transformed displacement equals the pulled-back measurement on the original displacement.

```python
measurement & T(displacement) == T.adjugate()(measurement) & displacement    # [] Scalar+
```

The same identity moves quadratic expressions across `T` while preserving the symmetry of their duality maps [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)]. A duality map acting on elements pulls back as `T.adjugate()(duality(T))`, whereas one acting on measurements pushes forward as `T(duality(T.adjugate()))`. Both rules hold across all grades even when `T` is singular. For example, pulling an ellipse on a camera sensor back through the camera yields its sight cone in the scene [[appendix](#projective-cameras-and-multiview-geometry)].

## A spinning wheel

A spinning wheel carries three masses around a hub while a tangential push drives a handle at the rim [[notebook](../examples/orientation/spinning_wheel/spinning_wheel.ipynb)]. In this example, the masses total 3 at unit radius, the angular speed is 3 and the push has magnitude 1.5.

<p align="center"><a href="../examples/orientation/spinning_wheel/spinning_wheel.ipynb"><img src="../plots/spinning_wheel_plane.gif" alt="A wheel of three masses turning under a push at its rim, beside its mirror image turning the other way" width="420" /></a></p>

*The wheel on the left turns beside its image in the dashed mirror. The coloured arrows give the velocities of the masses and the dark arrow gives the push [[notebook](../examples/orientation/spinning_wheel/spinning_wheel.ipynb)].*

A mirror perpendicular to the plane of the wheel reverses the sense of turning, yet the reflected push still helps the reflected wheel turn.

The rate of rotation is an extrinsic bivector of grade two in both the Euclidean plane and three-dimensional Euclidean space. Angular momentum and torque are intrinsic, so their grade shifts from zero in the plane to one in space [[chapter](representations.md#points-motions-and-momenta)]. The spatial metric enters when computing each mass's velocity from its position and rate, while the pairings for kinetic energy and power use the regressive product alone.

```python
inertia = points.regressive(points.commutator(Bivector) * masses).sum()  # [] Antibivector- <- Bivector+
momentum = inertia(rate)                                                 # [] Antibivector-
energy = (rate & momentum) / 2                                           # [] Scalar+: 13.5
torque = handle & push                                                   # [] Antibivector-
power = rate & torque                                                    # [] Scalar+: 4.5
```

In the plane the angular momentum is a single number, 9, and tilting the wheel in space gives a three-component angular momentum of magnitude 9. In both dimensions the kinetic energy is 13.5 and the power is 4.5. Rebuilding the wheel from the reflected positions, rate and push reverses both angular momentum and torque, so kinetic energy and power stay unchanged.

A mirror perpendicular to the wheel's plane contains its axle, so an ordinary arrow drawn along that axle still points the same way in the mirror. If the rate of rotation transformed like that arrow, only the torque would reverse. The supplied power would then flip from 4.5 to −4.5, contradicting the visible motion [[appendix](#rigid-body-mechanics-and-inertia)].

## Wave phase under a deformation

A plane wave advances by one full cycle between successive crests, and the phase change along a displacement counts those cycles. In examples of crystal diffraction [[notebook](../examples/optics/crystal_diffraction/crystal_diffraction.ipynb)] and graphene [[notebook](../examples/quantum/graphene/graphene.ipynb)], an extrinsic wavevector pairs with the intrinsic displacement between two atoms through `wavevector & displacement`. Because that pairing requires no metric, the same expression counts phase cycles across a crystal sheet or between events in spacetime.

<p align="center"><a href="../examples/optics/crystal_diffraction/crystal_diffraction.ipynb"><img src="../plots/crystal_diffraction.png" alt="A square crystal layer, stretched along x, and stretched, sheared and turned, above the scattered intensity and reciprocal lattice peaks of each" width="318" /></a></p>

*The top row shows a square layer of atoms before deformation, after a stretch along x and after a stretch, shear and rotation. Below each layer the circles mark the predicted reciprocal lattice peaks on the scattered intensity [[notebook](../examples/optics/crystal_diffraction/crystal_diffraction.ipynb)].*

Stretching the crystal moves the atoms apart, yet each reciprocal-lattice wavevector must still count the same number of cycles between them. For an invertible deformation, solving through the adjugate carries wavevectors forward to the deformed crystal. Doubling the atomic spacing along x therefore halves the x component of each wavevector.

For two atoms one wavelength apart along x, doubling the wavevector alongside the spacing would place four cycles between them instead of one. In the diffraction pattern, the peaks instead move closer together along x so one cycle still fits [[appendix](#wave-phase-and-crystal-diffraction)].

A singular projection that flattens a volume onto a plane has no inverse, so wavevectors cannot be pushed forward. Its adjugate still pulls any wavevector on the projected plane back to the original space.

```python
phase = wavevector & displacement                                        # [] Scalar+
moved_displacement = deformation(displacement)                           # [] Antivector-
moved_wavevector = deformation.adjugate().solve(wavevector)              # [] Vector+
moved_phase = moved_wavevector & moved_displacement                      # [] Scalar+ (unchanged)
pulled_wavevector = projection.adjugate()(wavevector)                    # [] Vector+ (even if singular)
```

## One perspective across languages

Two separate coincidences hide this structure under proper rotations of three-dimensional Euclidean space. In orthonormal coordinates, the coordinate matrix of an orthogonal rotation equals its inverse transpose, so displacements and wavevectors share the same transformation matrix. Because a proper rotation also has determinant `+1`, the extra reflection sign separating an axial vector from an ordinary vector disappears as well.

Leaving that narrow setting breaks both coincidences. Stretching a crystal separates displacements from wavevectors without any mirror, whereas reflecting a wheel separates intrinsic from extrinsic quantities even when every length stays fixed.

Geometry fixes each factor's grade and orientation before any scalar measurement is formed [[chapter](representations.md#space-grade-and-orientation)], so complementarity makes a testable prediction instead of merely relabelling dot products. On the wheel, the turning plane and the join of the lever arm with the push already carry complementary grades and opposite orientations before power is computed. On the crystal, atomic displacements and wave crests already transform oppositely before phase is counted.

Complementarity presupposes faithful geometric representations, because collapsing distinct grades or orientations breaks the geometric transformation laws before any pairing is formed. Whenever such a collapsed encoding breaks an oriented pairing, independent geometric tests expose that defect directly, and restoring the faithful geometric encoding recovers the complementary pairing [[appendix](#appendix-faithful-representations-and-collapsed-encodings)].

In many applications, a physical law supplies one factor of a complementary pair through a duality map. In mechanics, for example, inertia maps a rate of motion to momentum [[appendix](#rigid-body-mechanics-and-inertia)], while in electrodynamics a constitutive law maps a field to an excitation [[appendix](#electrodynamics-and-crystal-optics)]. Each row of the table lists a field's familiar duality alongside a representative complementary reading, with links to the corresponding domain entries [[appendix](#appendix-domains)].

| Domain | Field duality | Sample complementary reading |
| --- | --- | --- |
| [Surface normals and area](#surface-normals-and-area-transport) | Cutting plane and area element | `flux & areas(patch)` |
| [Projective cameras](#projective-cameras-and-multiview-geometry) | Projective space and dual space | `cones(point) & point` |
| [Projective quadrics](#projective-quadrics-and-non-euclidean-distance) | Point locus and tangent envelope | `quadric(point) & point` |
| [Rigid-body mechanics](#rigid-body-mechanics-and-inertia) | Twists and wrenches | `rate & inertia(rate)` |
| [Articulated mechanics](#articulated-mechanics-and-virtual-work) | Joint velocities and generalized forces | `speeds & joint_inertia(speeds)` |
| [Continuum elasticity](#continuum-stress-strain-and-fault-slip) | Covariant strain and contravariant stress | `face & stress(face)` |
| [Simplicial topologies](#simplicial-topologies-and-finite-elements) | Primal and dual cochains | `gradient & direction` |
| [Fluid vorticity](#fluid-vorticity-and-circulation) | Vorticity 2-form and surface patch | `vorticity & patch` |
| [Wave phase and diffraction](#wave-phase-and-crystal-diffraction) | Reciprocal and direct lattices | `wavevector & displacement` |
| [Electrodynamics](#electrodynamics-and-crystal-optics) | Faraday 2-form and excitation | `field & excitation` |
| [Spin and chiral media](#spin-precession-and-chiral-media) | Magnetic field and spin moment | `field & spin` |
| [Coframe gravity and curvature](#spacetime-curvature-and-coframe-gravity) | Coframe, metric and displacement | `metric(step) & step` |
| [Relativistic matter and gauge fields](#relativistic-matter-and-gauge-fields) | Dirac adjoint and matter field | `(electron & electron_duality(electron)).select[0]` |
| [Symplectic geometry](#state-changes-and-conjugate-potentials) | Conjugate potentials and state variations | `potential & change` |
| [Optimal control](#optimal-control-and-costates) | State trajectories and costates | `value(error, error)` |
| [Information geometry](#uncertainty-principal-components-and-gradient-descent) | Readout differential and covariance | `readout & covariance(readout)` |
| [Thermodynamics](#thermodynamics-and-heat-transport) | Intensive affinities and state variations | `entropy_gradient & mobility(entropy_gradient)` |
| [Quantum measurements](#quantum-states-and-measurements) | POVM effects and density operators | `effect & state` |

In an audit of 252 `numga` example notebooks, complementary pairings appear in 207 of them [[appendix](#appendix-complementarity-across-numga-examples)]. Of those, 173 use metric-free complementary pairings in their core math, while 34 apply the same duality-map machinery to explicit physical inner products.

## Conclusion

Testing the complementarity ansatz across eighteen application domains has yielded no counterexamples. In every domain, scalar measurements pair an extrinsic quantity with a complementary intrinsic quantity through the regressive product, with quadratic readings supplied by linear duality maps.

An insight that belongs to geometry itself should reappear wherever a physical model builds on that geometry. Finding the same regressive pairing intact across unrelated fields of mathematical physics shows how far a single geometric insight extends.

## Companion documents

- [Representations](representations.md): how the construction of a quantity determines its space, grade and orientation, and which distinctions survive extending a physical model.
- [Extensors through multiple lenses](multiple_lenses.md): multilinear maps between multivector spaces, constructed from geometric-algebra products.
- [Why orientation](orientation.md): the mirror test and how intrinsic and extrinsic orientations arise from joins and meets.
- [The regressive product](regressive_product.md): the regressive product from its metric-free volume definition to geometric joins, partial contractions and linear maps.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, pullbacks, symmetry and congruences, contrasted with transposes, metric adjoints and Hermitian daggers.
- [Algebraic unification](frameworks.md): how linear algebra, tensors, exterior forms and specialized algebras sit inside geometric algebra and extensors.
- [Extensors and common practice](common_practice.md): comparisons with conventional matrix and tensor formulations in applied problems.
- [Discrete differential geometric algebra](ddga.md): calculus and material pullbacks on a simplicial topology from the simplex gradient.
- [Geometry and quantities](thermodynamics.md): extensive material quantities joined to spacetime in one algebra, and the coupled transport that follows.
- [Phase and rotation](phase_and_rotation.md): separating electromagnetic gauge phase from rest oscillation, spatial spin and electric–magnetic duality across a fermion generation.
- [The Standard Model](standard_model.md): relativistic matter, internal gauge connections, electroweak symmetry breaking and topological nuclei in one real algebra.
- [Coframe gravity](coframe_gravity.md): general relativity modelled through a linear coframe, its rotation connection and a local symplectic integrator in any spacetime dimension.
- `numga` documentation: [Orientation](../docs/orientation.md), the type constructors and propagation rules for `+` and `-`.

## Appendix: faithful representations and collapsed encodings

Complementarity predicts how a scalar measurement pairs two quantities only when each factor retains the geometric information that defines it. Inside a narrow setting, a compact encoding can collapse distinct grades, drop orientation or discard frame data while still reproducing every calculation performed there. When such a collapsed encoding breaks an oriented pairing, independent tests settle whether the flaw lies in the encoding itself or in complementarity [[chapter](representations.md#testing-a-representation)].

Those tests extend the model without using the scalar pairing at all. On a reflected wheel, following a mark painted on the rim already fixes the reversed sense of rotation before torque or power is calculated. In a mirror containing the axle, an ordinary arrow along the axle still points the same way and contradicts that visible reversal on its own. Confining the same wheel to the plane leaves an axle arrow with no perpendicular direction to point along, while the turning bivector stays intact in two dimensions.

Other compact encodings break under operations such as a shear, a change of observer or an extension to further degrees of freedom, or discard structure permanently even at fixed dimension. Dropping the trace coordinate from a qubit, for example, turns non-unital quantum channels into affine maps that no longer transform linearly [[appendix](#quantum-states-and-measurements)]. Keeping only the spacetime metric discards the handedness of a local coframe even at fixed dimension [[appendix](#spacetime-curvature-and-coframe-gravity)]. In each case, those independent geometric tests identify the dropped structure without invoking complementarity, and restoring that structure recovers the oriented pairing.

## Appendix: when no inner product exists

Everyday Euclidean geometry supplies a positive-definite inner product that identifies a space with its complement, making single-space dot products easy to mistake for a general rule. In settings where no such inner product exists, separating extrinsic measurements from intrinsic objects stops being optional and becomes unavoidable.

Three common obstructions rule out a single-space inner product. A metric-free space carries no canonical inner product, yet incidence between a plane and a point is still settled by whether `plane & point` vanishes. A degenerate metric maps nonzero elements to zero and therefore cannot identify a space with its complement. In projective rigid-body mechanics, for example, a pure translation generator has zero metric square, yet pairing it with momentum still gives twice the kinetic energy [[appendix](#rigid-body-mechanics-and-inertia)].

Incompatible physical units create the same obstruction even when every coordinate is a real number. In a rubber band model, length and entropy share no Euclidean norm [[appendix](#state-changes-and-conjugate-potentials)]. Tension times stretch and temperature times entropy change both carry units of energy instead. A unit coordinate metric silently weights numbers measured in different units equally, whereas a complementary pairing matches each change to its own conjugate potential.

## Appendix: extending to new degrees of freedom

A complementary pairing depends only on complementary grades and opposite orientations. Extending a physical model to additional degrees of freedom therefore needs no new pairing rule or separate formalism. Two mechanisms recur across the domains collected in this document. A model can adjoin new basis directions to the algebra, or it can pull a local metric back through a varying frame map.

Adjoining a basis direction enlarges the space of intrinsic states and the complementary space of extrinsic potentials together. In a rubber band model, adjoining a null basis direction for entropy places length and entropy changes in one intrinsic state, with tension and temperature in its complementary potential [[appendix](#state-changes-and-conjugate-potentials)]. Pairing the two gives the first-order change in energy without introducing an arbitrary metric between length and entropy.

A varying frame map extends the same pairing rule to curved or deformed geometries. In coframe gravity, a coframe maps each coordinate step to the displacement measured by local rulers and clocks [[appendix](#spacetime-curvature-and-coframe-gravity)]. Allowing that coframe to vary across spacetime and pulling the local Lorentzian metric back through its adjugate yields a curved spacetime metric. The squared interval still reads `metric(step) & step` in any spacetime dimension.

## Appendix: domains

This appendix compares complementary pairings across geometry, mechanics, fields and state spaces. Each example relates a physical or geometric calculation to its textbook formulation and to the treatment of duality within the field.

- Geometry
  - [Surface normals and area transport](#surface-normals-and-area-transport)
  - [Projective cameras and multiview geometry](#projective-cameras-and-multiview-geometry)
  - [Projective quadrics and non-Euclidean distance](#projective-quadrics-and-non-euclidean-distance)
- Mechanics
  - [Rigid-body mechanics and inertia](#rigid-body-mechanics-and-inertia)
  - [Articulated mechanics and virtual work](#articulated-mechanics-and-virtual-work)
  - [Continuum stress, strain and fault slip](#continuum-stress-strain-and-fault-slip)
  - [Simplicial topologies and finite elements](#simplicial-topologies-and-finite-elements)
  - [Fluid vorticity and circulation](#fluid-vorticity-and-circulation)
- Fields
  - [Wave phase and crystal diffraction](#wave-phase-and-crystal-diffraction)
  - [Electrodynamics and crystal optics](#electrodynamics-and-crystal-optics)
  - [Spin precession and chiral media](#spin-precession-and-chiral-media)
  - [Spacetime curvature and coframe gravity](#spacetime-curvature-and-coframe-gravity)
  - [Relativistic matter and gauge fields](#relativistic-matter-and-gauge-fields)
- State spaces
  - [State changes and conjugate potentials](#state-changes-and-conjugate-potentials)
  - [Optimal control and costates](#optimal-control-and-costates)
  - [Uncertainty, principal components and gradient descent](#uncertainty-principal-components-and-gradient-descent)
  - [Thermodynamics and heat transport](#thermodynamics-and-heat-transport)
  - [Quantum states and measurements](#quantum-states-and-measurements)

### Geometry

#### Surface normals and area transport

A surface normal can mark the positive side of a plane or record the winding of a triangle lying in it [[notebook](../examples/orientation/normals/normals.ipynb)]. Reflecting in a vertical mirror leaves the upper side of a horizontal plane facing up while reversing the winding of a triangle on the plane [[chapter](representations.md#cutting-planes-and-surface-windings)].

In area transport [[notebook](../examples/mechanics/area_transport/area_transport.ipynb)], a deformation carries the edges of a patch forward and hence the patch itself. To measure the flux through the deformed patch on the original one, the flux density pulls back by the adjugate of that area map.

```python
areas = deformation.outermorphism(Antibivector)  # [] Antibivector- <- Antibivector-
flux_through_patch = flux & areas(patch)         # [] Scalar+
```

For example, flattening space onto the horizontal plane preserves a horizontal patch and collapses a vertical one to a line, so the flux through the vertical patch vanishes. In both cases `areas.adjugate()(flux) & patch` gives the same reading on the original patch even though the collapse has no inverse.

In computer graphics the inverse transpose $F^{-\mathsf T}$ keeps a normal perpendicular to the transformed tangents [[reference](#ref-14)]. Reusing it as an area element fails even under uniform scaling, where doubling every length halves the normal yet multiplies the area by four. When the deformation collapses a dimension, the inverse transpose ceases to exist altogether.

In continuum mechanics, Nanson's formula transports the oriented area by $\det(F)F^{-\mathsf T}$ [[reference](#ref-15)], whose cofactor matrix of signed two-by-two minors remains defined through the collapse. Twisted and untwisted differential forms distinguish the two orientations in any dimension [[reference](#ref-11)]. In geometric algebra, the same mirror that reflects the corners of the triangle also acts on both kinds of normal.

#### Projective cameras and multiview geometry

A pinhole camera sends every point on a sight ray to the same image point [[notebook](../examples/geometry/projection/projection.ipynb)]. A small uncertainty disc around an image point therefore determines a whole cone of possible positions in the scene. In multiview reconstruction, each camera contributes such a cone [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)].

```python
cones = camera.adjugate()(discs(camera))         # [] Vector+ <- Antivector-
scene_cost = cones(Antivector) & Antivector      # [] Scalar+ <- (Antivector-, Antivector-)
```

The polar line of a projected point with respect to the boundary of the disc pulls back to a plane through the pinhole [[appendix](#projective-quadrics-and-non-euclidean-distance)]. Pairing that plane with the scene point gives the same quadratic reading as testing the projected point on the sensor.

In camera calibration a common error measure is the weighted squared distance between an observed pixel and the projected scene point [[reference](#ref-16)]. Computing pixel coordinates divides by the homogeneous image weight, so the pixel error becomes undefined on the plane through the pinhole parallel to the sensor. The homogeneous cone equation still tests incidence there, although its value has a different normalization from squared pixel error.

Projective computer vision writes the back-projection of an image conic $D$ as $P^{\mathsf T}DP$ [[reference](#ref-17)], where the transpose of the rectangular camera matrix $P$ takes image lines to scene planes without an inverse.

An unoriented image point still identifies opposite rays through the pinhole, so deciding whether a scene point lies in front of the camera requires keeping the depth sign separately. Transporting spatial lines also introduces a separate representation such as four-by-four Plücker matrices. In projective geometric algebra, the same map that carries two points forward carries their join by its outermorphism.

#### Projective quadrics and non-Euclidean distance

A quadric such as an ellipsoid can be described by the points on its surface or by its tangent planes [[notebook](../examples/quadrics/quadrics/quadrics.ipynb)]. The quadric maps a point to its polar plane, which is tangent at that point when the point lies on the surface. For a nondegenerate quadric the inverse map takes each plane to its pole.

```python
locus_test = quadric(point) & point              # [] Scalar+: 0 on the surface
tangent_test = plane & envelope(plane)           # [] Scalar+: 0 when tangent
```

The two descriptions transform in opposite directions. A camera maps points in the scene to image points and pulls image lines back to planes through the pinhole. An image line touches the outline of an ellipsoid precisely when the corresponding plane touches the ellipsoid. Testing image lines this way pushes the tangent envelope forward, whereas testing scene points against a conic on the sensor pulls the point locus back.

In Euclidean linear algebra an ellipsoid is written as $\langle x,Ax\rangle=1$ with a self-adjoint operator $A$ [[reference](#ref-18)], using the inner product to identify the linear measurement at $x$ with the vector $Ax$. Treating the coefficients of a quadratic form as those of a self-map then gives the wrong change of coordinates. For example, if the new x coordinate is twice the old one, the coefficient of $x^2$ in a unit circle must fall to a quarter. Transforming the identity operator by similarity instead leaves the matrix equal to the identity, keeping unit radius in both coordinates. The missing factor belongs to the metric implicit in the inner product.

Classical projective geometry makes the distinction explicit through a polarity between point space and its dual [[reference](#ref-19)]. In Cayley–Klein geometry [[notebook](../examples/quadrics/cayley_klein/cayley_klein.ipynb)] a reference quadric supplies the metric, so changing that quadric alters distances while leaving point–plane incidence intact. That polarity alone gives no operation for reflecting a point in a plane, whereas in geometric algebra the same plane tests incidence and generates the reflection.

### Mechanics

#### Rigid-body mechanics and inertia

A rigid body in pure translation carries kinetic energy even when its angular velocity is zero. In projective geometric algebra a single bivector can generate a translation, a rotation or a combination of both, as Gunn develops in Cayley–Klein mechanics [[reference](#ref-5)]. Joining each mass point with its mass-weighted velocity and summing gives the body's intrinsic momentum. Viewing that sum as a linear map of the motion rate gives the inertia of Dorst and De Keninck [[reference](#ref-6)].

```python
inertia = points.regressive(points.commutator(Bivector) * masses).sum()  # [] Antibivector- <- Bivector+
kinetic_energy = (rate & inertia(rate)) / 2                              # [] Scalar+
```

The generator of a pure translation contains the null direction of the projective algebra, so its metric square vanishes. Pairing that generator with the momentum of the translating body still gives twice its kinetic energy.

In projective geometric algebra division by the pseudoscalar is impossible because its square is zero. Complementary grades can still be paired directly by the regressive product; in Lengyel's formulation it arises from the geometric antiproduct just as the outer product arises from the geometric product [[reference](#ref-13)].

On reflecting the body [[notebook](../examples/orientation/mirror_energy/mirror_energy.ipynb)], the reflected momentum must agree with the momentum rebuilt from the reflected masses and velocities. Applying the same grade-involuted reflection sandwich to both the rate and the momentum gives the opposite sign for the momentum and makes the kinetic energy negative.

In classical mechanics, separating out the motion of the centre of mass gives a translational term $\tfrac12 m\|\mathbf v\|^2$ and a rotational term $\tfrac12\boldsymbol{\omega}\cdot I\boldsymbol{\omega}$ [references: [1](#ref-1), [2](#ref-2)]. Under reflection the angular velocity acquires an extra sign because the right-hand rule encodes the turning plane as an arrow along the axle. A planar calculation uses signed scalars for the turning rate and torque.

In three-dimensional vector mechanics the power of a push on the rim is $P=(\mathbf r\times\mathbf F)\cdot\boldsymbol{\omega}$. Reflecting the position, force and angular velocity by the same matrix $M$ reverses the sign of the power because the cross product acquires an extra sign. The axial-vector rule $\boldsymbol{\omega}'=\det(M)M\boldsymbol{\omega}$ gives the angular velocity the same extra sign [[reference](#ref-1)].

Screw theory combines translation and rotation into a twist in $\mathfrak{se}(3)$ and pairs it with a wrench in the dual space to give mechanical power [[notebook](../examples/orientation/mechanical_work/mechanical_work.ipynb)] without a metric [[reference](#ref-3)]. A reflection lies outside the group of proper rigid motions $\mathrm{SE}(3)$ used in this formulation.

A line in projective geometry admits two kinds of orientation [[reference](#ref-4)]. A turn around a line orients it as an axis, while the motion of a mass along the line orients it as a spear, in Study's terminology as adopted by Gunn [[reference](#ref-7)]. A mirror containing the line reverses the turn and preserves the direction of motion, a difference in reflection behaviour that Dorst traces to projective duality [[reference](#ref-12)].

A change of dimension can also distinguish an axis of rotation from a mass point, as Dorst and De Keninck observe [[reference](#ref-6)]. The centre of a planar rotation extends to an axis in space, while a mass at the centre remains a point. The generator of the rotation keeps grade two, whereas the point gains a grade. Because each contribution to the momentum joins a point with its mass-weighted velocity, the momentum also gains one grade and remains complementary to the rate.

#### Articulated mechanics and virtual work

In an articulated robot [[notebook](../examples/mechanics/articulated/articulated.ipynb)], each joint moves the links downstream of it, and each load acts back on the joints that can move the loaded link. Virtual work determines those forces by requiring the same total power at the links and at the joints for every choice of joint speeds.

The map from joint speeds to link motions pulls the loads on the links, or forques, back by its adjugate. Pulling back the link inertias through the same map gives the joint inertia.

```python
joint_forces = joint_rates.adjugate()(forques)                        # Antiscalar-[joints]
joint_inertia = joint_rates.adjugate()(link_inertias(joint_rates))    # (Antiscalar- <- Scalar+)[joints <- joints]
```

A force along a fully extended robot arm, for instance, exerts zero torque about every hinge [[notebook](../examples/mechanics/manipulability/manipulability.ipynb)]. No choice of hinge speeds moves the hand along the applied force to first order, so the force supplies zero power. The joint torques remain uniquely determined even at this singular configuration.

In matrix robotics the pullbacks $\tau=J^{\mathsf T}F$ and $M=J^{\mathsf T}\mathcal I J$ require no inverse [references: [2](#ref-2), [3](#ref-3)]. The inverse problem of choosing joint speeds for a prescribed hand velocity exposes a hidden choice. The unweighted pseudoinverse minimizes the sum of the squares of the numerical joint speeds, so changing the units of one joint can change the commanded motion.

For example, a sliding joint moves the hand along the tangent to the arc swept out by a hinge with a one-metre lever arm. At that instant one metre per second on the slider and one radian per second on the hinge give equal hand velocities. With speeds in those units the minimum assigns half the motion to each joint.

Expressing just the slider speed in centimetres per second multiplies its contribution to the sum of squares by 10,000 for the same physical motion. For a hand speed of one metre per second, a slider speed of $v$ metres per second leaves $1-v$ metres per second to the hinge. Minimizing $10{,}000v^2+(1-v)^2$ gives $v=1/10{,}001$, so the hinge now supplies 99.99% of the motion. The same arbitrary choice of scale enters an unweighted manipulability ellipsoid built from $JJ^{\mathsf T}$.

Geometric mechanics distinguishes the velocity map from its dual, which takes wrenches back to joint forces. The slider contributes force times speed and the hinge contributes torque times angular speed, both in units of power. When several motions produce the same hand velocity, the joint inertia supplies a physical criterion for choosing among them by minimizing kinetic energy.

#### Continuum stress, strain and fault slip

In an elastic solid [[notebook](../examples/mechanics/stress/stress.ipynb)], stress maps the plane of a cut to the traction on it, a force per unit area. Pairing a unit cutting plane with that traction gives the normal stress.

```python
normal_traction = faces & stress(faces)                                     # [faces] Scalar+
values, principal_planes = (Vector & stress(Vector)).eigh(Vector | Vector)  # [3] Scalar+, [3] Vector+
```

Finding the planes of greatest and least normal stress requires a rule for comparing planes, because doubling the coefficients of a plane quadruples the quadratic reading without changing the cut. Dividing by the squared norm of the plane removes that scale dependence and turns the search into a generalized eigenproblem.

The seismic moment of a fault slip acts in the opposite direction [[notebook](../examples/mechanics/earthquake/earthquake.ipynb)]. It maps an intrinsic direction to an extrinsic plane, so the sign of `moment(direction) & direction` tells whether the first longitudinal motion along that direction is a push or a pull.

In Cartesian elasticity and seismology, the principal stress equation $\det(\sigma-\lambda I)=0$ assumes orthonormal axes [[reference](#ref-20)]. Keeping the identity matrix for the squared length of a plane normal in oblique coordinates changes the predicted principal stresses, so even an isotropic pressure can appear to have preferred directions.

Covariant continuum mechanics distinguishes covariant strain acting on displacements from contravariant stress acting on cuts [references: [15](#ref-15), [21](#ref-21)], where $\det(\sigma^{ij}-\lambda g^{ij})=0$ gives equal principal stresses for isotropic pressure in any basis. Integrating traction over a surface also requires distinguishing the chosen side of the cut from the winding of its edges. Exterior calculus captures that distinction through twisted forms for the flux of momentum [[reference](#ref-11)].

#### Simplicial topologies and finite elements

On a triangle the linear interpolation weight of corner `a` is one at `a` and zero at the other two corners, `b` and `c`. Its simplex gradient reads −1 along either edge leaving `a` and zero along the edge from `b` to `c` [[chapter](ddga.md#the-gradient-of-a-simplex)]. These differences determine the slope in the plane of the triangle without specifying any lengths or angles.

```python
gradient_a = (b & c) / (a & b & c)                                   # [] Vector+
conductance = gradient.adjugate()((areas * conductivity)(gradient))  # Antiscalar-[vertices] <- Scalar+[vertices]
```

In a conducting sheet [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)], the assembled gradient takes vertex potentials to slopes on triangles. The conductivity converts those slopes into fluxes and the adjugate gathers their contributions at the vertices. A symmetric material response therefore gives a symmetric conductance.

In finite element notation the element integral is $\int \nabla N_a\cdot(\kappa\nabla N_b)\,\mathrm dA$ [references: [22](#ref-22), [23](#ref-23)]. Because the vector gradient combines the differential of a shape function with the inverse metric, even the elementary change in weight along an edge uses the metric twice.

For example, on a right triangle with unit legs, the weight at the right angle falls from one to zero along either leg. Doubling the length of one leg halves the corresponding component of the gradient vector, only for the dot product with the edge to multiply it by two again. In general coordinates the cancellation reads $(g^{-1}\mathrm dN_a)^{\mathsf T}g\,e=\mathrm dN_a(e)$, so the edge reading is still −1 even though stretching the sheet can change its conductance.

In finite element exterior calculus the exterior derivative is independent of the inner products that define its adjoint [[reference](#ref-24)]. Discrete exterior calculus makes the separation explicit in a calculation. The coboundary records which oriented faces bound a cell, while the Hodge star supplies the metric information [[reference](#ref-25)].

In computational electromagnetism, for example, an edge carries a voltage along it and a dual face carries a current through it [[reference](#ref-26)]. Stretching a cell can change the relation between voltage and current while leaving the signs in the boundary sums intact. In geometric algebra the same simplex gradient that reads an edge displacement also acts directly on a field of rotations [[chapter](ddga.md)].

#### Fluid vorticity and circulation

The circulation around the boundary of a patch measures the vorticity through it. For constant vorticity a single pairing of an extrinsic bivector with an intrinsic oriented patch gives the circulation. For piecewise constant vorticity the contributions add, as each shared edge is traversed twice in opposite directions.

```python
circulation = vorticity & patch                  # [] Scalar+
```

In a planar flow a patch has a single signed area component, whereas in space a tilted patch has three projected areas. The same pairing applies to both, including the individual triangles of a fluid film on a curved surface [[notebook](../examples/fluids/eigen_fluids/eigen_fluids.ipynb)].

In three-dimensional vector calculus, Stokes' theorem writes the surface contribution as $(\nabla\times\mathbf u)\cdot\mathbf n\,\mathrm dA$ [[reference](#ref-27)]. Applying that formula to a planar flow introduces a normal outside the plane, and reversing the chosen normal requires reversing the direction of traversal around the boundary.

The same normal appears in surface advection of a quantity $q$ by a tangent flow $\nabla\psi\times\mathbf n$ with stream function $\psi$, whose integral over a triangle of area $A$ is $A(\nabla\psi\times\mathbf n)\cdot\nabla q$. For example, on a right triangle with unit legs, the linear weights that equal one at each acute corner and zero elsewhere have perpendicular unit gradients. Taking one weight as the stream function and the other as the carried quantity gives an integrated advection of magnitude one half. Doubling one leg at fixed corner values halves its gradient while doubling the area, leaving the integral unchanged.

On any triangle that integral depends only on the two fields' changes along two edges, with edge lengths, angles and the unit normal all cancelling out. In the fluid film model, meeting the stream function's simplex gradient with the patch gives the area-weighted flow directly. Pairing the carried gradient with that flow, `grad_q & (grad_psi ^ patch)`, then gives the integrated advection with the same sign and no metric.

Geometric hydrodynamics expresses circulation as the integral of a momentum one-form around the boundary [[reference](#ref-28)]. Its exterior derivative is the vorticity two-form that pairs directly with the oriented patch. The metric relates velocity to momentum per unit mass and determines the eigenmodes of the surface Laplacian. Once the modes are given, their integrated advection on each triangle requires no further metric.

### Fields

#### Wave phase and crystal diffraction

The phase difference between successive lattice planes is one full cycle for the first diffraction order. A reciprocal lattice wavevector measures this phase difference on the displacement between the planes [[notebook](../examples/optics/crystal_diffraction/crystal_diffraction.ipynb)]. Doubling their spacing must therefore halve the component of the wavevector along the stretch.

```python
phase = wavevector & displacement                        # [] Scalar+
moved_wavevector = stretch.adjugate().solve(wavevector)  # [] Vector+
```

In vector notation, the phase formula $\Delta\phi=\mathbf k\cdot\Delta\mathbf r$ [[reference](#ref-8)] makes the wavevector and displacement look like vectors in the same metric space. A rigid rotation applied to both preserves their dot product, whereas applying a twofold stretch to both along their common direction turns one cycle into four. Solving through the adjugate of the stretch gives the inverse transformation the wavevector requires.

Crystallography separates the two transformation laws through the defining relation $\mathbf a_i\cdot\mathbf b_j=2\pi\delta_{ij}$ [[reference](#ref-9)]. The cross-product formula $\mathbf b_1=2\pi(\mathbf a_2\times\mathbf a_3)/[\mathbf a_1\cdot(\mathbf a_2\times\mathbf a_3)]$ requires three lattice vectors. A sheet of graphene supplies two independent lattice vectors, which suffice to solve the defining relation in the plane [[notebook](../examples/quantum/graphene/graphene.ipynb)].

In geometric treatments of relativity the differential of the phase is a one-form acting on the displacement between events [[reference](#ref-10)]. In flat spacetime, raising the one-form to a four-vector introduces the inverse metric, which the Minkowski inner product immediately cancels.

#### Electrodynamics and crystal optics

A measurement of a field depends on the geometry of the probe. In exterior calculus an oriented collection of elements, a *chain*, represents the probe, as Bossavit emphasizes [[reference](#ref-52)]. For a surface assembled from small oriented faces, for example, the field reading on the whole surface is the sum of the readings on its faces.

A single disc can serve as a probe of both magnetic flux and electric current [[reference](#ref-52)]. A choice of direction around the rim fixes the sign of the magnetic flux, while a choice of crossing direction through the disc fixes the sign of the current.

A reflection in the plane of the disc preserves the winding around the rim and exchanges the two sides. In the flux measurement the disc carries the intrinsic orientation and the magnetic field the extrinsic one. In the current measurement the disc carries the extrinsic orientation and the current density the intrinsic one. Reflecting the field and the probe together preserves the reading in either case.

In spacetime a bond sweeps out a patch in one unit of time. Pairing the electromagnetic field with this patch gives the electric field integrated along the bond [[chapter](representations.md#electric-and-magnetic-fields)]. The field also pairs with the excitation supplied by the constitutive law [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)]. For a linear reciprocal medium, half of that pairing gives the negative of the Lagrangian density.

```python
reading = field & (bond & time_direction)       # [] Scalar+
excitation = medium(field)                      # [] Antibivector-
negative_lagrangian = (field & excitation) / 2  # [] Scalar+
```

In vacuum the constitutive law uses the spacetime metric, whereas in a birefringent crystal the response also depends on the alignment of the field with the crystal axes [[notebook](../examples/electromagnetism/fresnel/fresnel.ipynb)]. Both media use the same pairing of field and excitation.

In textbook electrodynamics the electric contribution to the vacuum energy density is $\tfrac12\varepsilon_0\mathbf E\cdot\mathbf E$ [references: [29](#ref-29), [30](#ref-30)]. The distinction between the two occurrences of the electric field becomes apparent in a linear nondispersive reciprocal dielectric, where the expression is $\tfrac12\mathbf E\cdot\mathbf D$. When the field points between two principal axes of different permittivity, no scalar multiple of the field gives the electric displacement.

Premetric electrodynamics distinguishes the untwisted field strength $F$ from the twisted excitation $H$ even in vacuum, confining metric dependence to the constitutive relation $H=\kappa(F)$ [references: [31](#ref-31), [11](#ref-11)]. Spacetime algebra combines electric and magnetic fields into one bivector on which Lorentz rotors act [[reference](#ref-32)], though without assigning a distinct orientation to the excitation. Giving the field and its excitation complementary orientations retains both the rotor action and the distinction between the two fields under reflection.

#### Spin precession and chiral media

A magnetic field generates the precession of a spin [[chapter](representations.md#spin)], with an extrinsic bivector for the field and an intrinsic patch for the angular momentum. Their pairing gives the Zeeman energy once the signed coupling constant is absorbed into the field.

Spin also influences the direction in which a polarized nucleus emits an electron. In a Wu experiment model [[notebook](../examples/orientation/wu_experiment/wu_experiment.ipynb)], a handed coefficient `asymmetry` sets the preference for emission along or against the nuclear spin.

```python
zeeman_energy = field & spin                        # [] Scalar+
emission_rate = 1 + asymmetry * (spin & direction)  # [] Scalar+
```

The emission direction and the spin are both intrinsic, so `spin & direction` changes sign in a mirror and multiplying by the handed coefficient gives an ordinary scalar rate. Rebuilding the apparatus in mirror image reverses the geometry while leaving the weak interaction unchanged, so the emission preference reverses relative to the optical mirror image.

In vector notation the Zeeman energy $-\boldsymbol{\mu}\cdot\mathbf B$ pairs two axial vectors [[reference](#ref-33)]. The spin–direction correlation looks like the same dot product, yet pairs an axial vector with a polar one. The two expressions therefore have opposite parity, a distinction essential to interpreting weak decay [[reference](#ref-34)] that the dot product alone leaves unmarked.

In four-dimensional spacetime algebra the magnetic field and the spin plane can both be represented by bivectors [[reference](#ref-32)], since a plane and its complementary patch have the same grade. Restricting magnetic resonance to three spatial dimensions separates them, keeping the generator at grade two while moving the spin patch to grade one [[notebook](../examples/quantum/magnetic_resonance/magnetic_resonance.ipynb)].

Treating field and spin as two copies of the same unoriented bivector also fails a shear test [[chapter](representations.md#spin)]. For example, a unit field in the x∧y plane reads 1 on a unit patch in that plane. The volume-preserving shear taking x to x + 0.5z leaves the projected area on x∧y unchanged, so the pulled-back field still reads 1.

Carrying both copies of x∧y forward as identical planes and taking their Euclidean inner product gives 1.25, the squared area of the tilted patch. The extra quarter is the square of the new z∧y component, which contributes nothing to the flux of the original field.

A metric inner product on a single space of unoriented bivectors obscures the difference between these two transport laws. With an orientation on each factor, the same product distinguishes the Zeeman energy from the handed quantity that enters the decay rate. In optical rotation, for instance, the handed coefficient changes sign between two media that are mirror images of one another [[chapter](representations.md#handedness-in-the-medium)].

#### Spacetime curvature and coframe gravity

In coframe gravity [[chapter](coframe_gravity.md)] a coframe maps a coordinate step to the displacement measured by local rulers and clocks. Pulling the local Lorentzian metric back through the coframe gives the curved spacetime metric.

```python
metric = coframe.adjugate()(coframe.dual_inverse())  # [] Vector+ <- Antivector-
interval = metric(step) & step                       # [] Scalar+
```

For two steps `a` and `b`, symmetry means `metric(a) & b == metric(b) & a`. Because the local metric is symmetric and the same coframe acts on both steps, `metric == metric.adjugate()` holds point by point without choosing a second metric on the coordinates. This symmetry holds directly in a Kerr spacetime [[notebook](../examples/relativity/kerr/kerr_coframe.ipynb)] and in a time-dependent gravitational field [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)].

The pullback also discards information. Reflecting one local ruler with the coordinates and clock fixed reverses the sign of the coframe determinant while leaving every interval unchanged [[chapter](representations.md#the-coframe-and-the-metric)]. The metric therefore fixes the magnitude of the local volume element without fixing its sign.

In tensor notation $g_{\mu\nu}v^\mu v^\nu$ already distinguishes a displacement from its dual. The tetrad expression $g_{\mu\nu}=e^a{}_\mu\eta_{ab}e^b{}_\nu$ displays the same pullback with separate indices for the coordinate and local frames [references: [10](#ref-10), [35](#ref-35)]. Because its determinant gives $\det g=-(\det e)^2$ in four-dimensional spacetime, the familiar factor $\sqrt{-\det g}$ recovers only $|\det e|$.

A perturbation of the metric has the same two arguments as the metric itself. For example, in transverse traceless coordinates a weak gravitational wave changes the squared length of a short detector arm by $h_{ij}L^iL^j$ to first order [[reference](#ref-36)].

In the spacetime algebra formulation of gauge theory gravity, the adjoint of a linear map is defined through the flat spacetime inner product [[reference](#ref-37)], which requires a metric on both the source and the target. In the coframe calculation the Lorentzian metric enters only in the local frame, and the metric-free adjugate carries local measurements back to the coordinate steps on which they act.

#### Relativistic matter and gauge fields

An observer measures a nonnegative probability density for an electron even though the spacetime metric is indefinite. In a real electron model [[notebook](../examples/standard_model/compactified_mass/compactified_mass.ipynb)], the duality map reflects the wave in the plane normal to the observer's time direction `t`, compensating for the negative metric square of time.

```python
electron_duality = (t >> Even).dual_inverse()                    # [] Even- <- Even+
probability = (electron & electron_duality(electron)).select[0]  # [] Scalar+
```

Because the electron state spans several grades, selecting the scalar part sums the complementary pairings grade by grade. Reflecting the experiment in a spatial mirror leaves the density unchanged, although a change of observer can change it.

In Dirac notation, inserting the observer's time direction between the Dirac adjoint and the state changes the Lorentz scalar $\bar\psi\psi$ into the probability density $\bar\psi\gamma^0\psi=\psi^\dagger\psi$, which relies on a complex Hermitian adjoint. Spacetime algebra makes the observer dependence explicit by resolving the real current $\psi\gamma_0\tilde\psi$ along the observer's time axis [[reference](#ref-32)].

Extending that spacetime model to electric charge and neutral species introduces internal directions alongside spacetime [[chapter](representations.md#matter-waves-and-internal-directions)] [[chapter](phase_and_rotation.md#an-internal-phase-plane)]. Measurements confined to those internal directions use the same complementary pairing. In a colour model, three intrinsic quark directions `first`, `second` and `third` span an oriented volume [[notebook](../examples/standard_model/colour_charge/eight_gluons.ipynb)]. Colour rotations preserve the extrinsic `baryon_volume`, which pairs with their join to give a colour singlet.

```python
singlet = baryon_volume & (first & second & third)               # [] Scalar+
```

In complex gauge notation the corresponding invariant is the determinant $\varepsilon_{ijk}q^i_1 q^j_2 q^k_3$ on $\mathbb C^3$ [[reference](#ref-38)]. Its real and imaginary parts correspond to two real volume readings, one of which is `singlet`. The same regressive product pairs the electron with its observer-dependent dual and the three-quark join with a colour volume.

### State spaces

#### State changes and conjugate potentials

Stretching a rubber band at fixed entropy changes its temperature, while adding entropy at fixed length changes its tension [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)]. When temperature and tension derive from the same smooth energy function, Maxwell's relation equates the change in temperature per unit stretch with the change in tension per unit entropy.

The two experiments give a direct comparison in units of energy. To first order in each variation, the temperature change times the added entropy equals the tension change times the increase in length. Each product pairs the response in one experiment with the change of state in the other.

More generally, each variation consists of a change of state and a change of its conjugate potentials [[chapter](representations.md#extensive-quantities-and-potentials)], and each potential change can be paired with the other state change. The difference of those two readings gives the canonical symplectic form, while their average gives a symmetric form of split signature on the space of independent variations.[^symmetric-affine]

```python
omega = (potential_b & state_a) - (potential_a & state_b)            # [] Scalar+
symmetric = ((potential_b & state_a) + (potential_a & state_b)) / 2  # [] Scalar+
```

On the equilibrium surface each change of state determines a change of potentials through the material response. Symmetry of that response makes `omega` vanish and reduces `symmetric` to `material(state_a) & state_b`, the Hessian of the energy. The additional condition of convexity makes that Hessian positive semidefinite.

In thermodynamic notation the energy differential is $\mathrm dU=T\,\mathrm dS+f\,\mathrm d\ell$ [[reference](#ref-39)]. Writing this as a dot product of two lists conceals their opposite changes of units. Switching from metres to centimetres multiplies the numerical stretch by a hundred and divides the tension in joules per unit length by a hundred. Transforming both lists alike would multiply the mechanical work by 10,000.

Symplectic geometry expresses reciprocity through the vanishing of the canonical two-form on the graph of an energy differential [[reference](#ref-40)]. Contact geometry includes the energy itself to describe Legendre transformations on the extended space [[notebook](../examples/thermodynamics/contact_geometry/contact_geometry.ipynb)] [[reference](#ref-41)]. On the equilibrium surface the difference of cross-pairings vanishes while their average still measures the curvature of the energy. The regressive pairing supplies both readings even when all extensive directions have zero metric square.

[^symmetric-affine]: The symmetric expression uses the affine structure of the chosen state coordinates, because comparing potentials at nearby states on a curved state manifold requires a connection. The canonical symplectic form requires none.

#### Optimal control and costates

In docking a vessel [[notebook](../examples/estimation/riccati/riccati.ipynb)], a small heading error displaces the bow farther than a point near the centre of rotation. The cost of a pose error can therefore be specified by the displacements of chosen tracking points on the hull.

A small pose error is a twist combining a rotation and a translation. Joining a tracking point with a direction of measurement gives a line whose pairing with the twist reads the displacement along that direction. A weighted sum of the squared readings defines a quadratic penalty and, at the final step, the remaining cost `value`.

The dynamics carry the present error forward one step and the thrusters change the next error through the actuation map. Pulling the remaining cost back through these maps and including the cost of the thrust gives a feedback law.

```python
cost = value(error, error)                                  # [] Scalar+
control_cost = effort_cost + value(actuation, actuation)    # [] Scalar+ <- (Antibivector-, Antibivector-)
feedback = -control_cost.solve(value(dynamics, actuation))  # [] Antibivector- <- Bivector+
```

The derivative of the remaining cost is a costate, which measures the change in cost for each small variation of the pose. Since the dynamics carry variations forward, their adjugate carries costates back. Pulling back both arguments of `value` gives the corresponding quadratic term in the Riccati recursion.

In linear-quadratic control a state penalty takes the form $x^{\mathsf T}Qx$ and a step of the dynamics contributes $A^{\mathsf T}PA$ to the present cost [[reference](#ref-42)]. Setting $Q=I$ makes a metre of translation as costly as a radian of rotation, so keeping the identity after switching to centimetres makes the same translation 10,000 times as costly. Constructing the penalty from displacements on the hull ties that trade-off to the geometry of the vessel and the chosen tracking weights.

Pontryagin's formulation distinguishes variations of state in the tangent space from costates in the cotangent space [[reference](#ref-43)]. The abstract cotangent space alone says little about the shape of the vessel. In the docking problem the terminal costate is a weighted sum of the tracking lines on the hull, an intrinsic forque whose pairing with the twist gives the first-order change in cost.

#### Uncertainty, principal components and gradient descent

The variance of a position measurement depends on the direction in which the position is measured. Covariance takes a linear readout to a displacement, and pairing the readout with that displacement gives the variance. A precision map acts in the opposite direction, taking a displacement to a readout [[notebook](../examples/quadrics/gaussian/gaussian.ipynb)].

```python
variance = readout & covariance(readout)                     # [] Scalar+
error_cost = information(variation) & variation              # [] Scalar+
moved_covariance = shift(pose_covariance(shift.adjugate()))  # [] Antivector- <- Vector+
```

In a Kalman filter that estimates the pose of a vehicle, for instance, a measurement at the front responds to both a translation and a turn [[notebook](../examples/estimation/kalman/kalman.ipynb)]. Pulling a lateral readout back through the motion of that point gives a readout on the pose, so uncertainty in heading contributes to the lateral variance.

Principal component analysis asks which readout has the greatest variance. Doubling a readout quadruples its variance, so the question requires a rule for comparing readouts of equal size. The ordinary eigenproblem for the covariance matrix assigns unit Euclidean norm to the readouts [[reference](#ref-44)].

For example, a cloud with uncorrelated coordinates and standard deviations of two metres along x and one metre along y has its first principal axis along x. Expressing y in centimetres raises its numerical standard deviation to a hundred, so the same unweighted eigenproblem selects y. Yet the covariance still gives the correct variance for every specified physical measurement.

Standardizing each coordinate to unit variance removes the dependence on units, but a shear exposes a further problem. In the original coordinates the correlation matrix is the identity, so its two principal values coincide. Keeping both lengths in metres while describing the same points by x and x + y gives a correlation of $2/\sqrt{5}$, so the principal values differ even after standardization.

Covariance alone supplies no preferred scale for comparing readouts. Preserving the ranking under a shear requires carrying the metric that defines a unit readout through the change of coordinates alongside the covariance.

Gradient descent makes a related choice when turning a differential into a step. Expressing y in centimetres divides the numerical derivative along y by a hundred, so at a fixed learning rate the step is a hundredth as large and measured in centimetres. The physical step along y therefore shrinks by a factor of 10,000, changing the direction of descent whenever both components are nonzero.

Information geometry supplies an explicit comparison of steps through the Fisher metric, applying its inverse to the differential to form the natural gradient [[reference](#ref-45)]. The differential alone already measures the first-order change in cost along any proposed step.

In robotics the covariance propagation rule $FPF^{\mathsf T}$ [[reference](#ref-46)] carries pose uncertainty forward to the measured point. Its transpose first pulls a position readout back to the pose, requiring neither an inverse nor a choice of unit readout. That pullback is the same operation that takes an image line back to a scene plane through a camera [[appendix](#projective-cameras-and-multiview-geometry)].

#### Thermodynamics and heat transport

When two bodies exchange heat, each unit of energy leaving the hotter body carries away less entropy than it adds to the colder body. Multiplying the difference in inverse temperatures by the heat current gives the rate of entropy production [[notebook](../examples/thermodynamics/entropy_production/entropy_production.ipynb)].

The mobility takes an entropy gradient to a rate of change of state. In the description of thermal fluctuations, a metric acts in the opposite direction, taking a state variation to a linear measurement on variations [[notebook](../examples/thermodynamics/ruppeiner/ruppeiner.ipynb)].

```python
entropy_production = entropy_gradient & mobility(entropy_gradient)  # [] Scalar+
fluctuation_cost = metric(variation) & variation                    # [] Scalar+
```

In a magnetotransport example, the antisymmetric part of the response contributes to the current and drops out of the dissipation [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)]. Reversing the field in the ordinary Hall effect replaces the response by `response.adjugate()`, reversing the transverse current while keeping the dissipation unchanged for a given drive.

In matrix-vector irreversible thermodynamics, the governing equations are $\dot S=\mathbf J\cdot\mathbf X$ and $\mathbf J=L\mathbf X$ [references: [39](#ref-39), [47](#ref-47)]. Because a change of units transforming the fluxes by $A$ must transform the conjugate forces by $A^{-\mathsf T}$ to preserve entropy production, the mobility transforms by congruence as $ALA^{\mathsf T}$.

For example, doubling the numerical scale of one flux doubles both the corresponding row and the corresponding column of the mobility, keeping equal cross-coefficients equal. Treating the mobility as an operator on a single space would instead transform it by similarity as $ALA^{-1}$, doubling one cross-coefficient and halving the other. A change of units alone would then appear to violate Onsager reciprocity.

Fluctuation geometry defines the Ruppeiner metric in extensive coordinates as the negative entropy Hessian [[reference](#ref-48)]. Because this metric acts on state variations while mobility acts on thermodynamic forces, both can be symmetric without either being the inverse of the other. Adjoining null directions for the extensive variables places both maps in the same algebra as the magnetic field that acts on the moving carriers.

#### Quantum states and measurements

A qubit preparation determines the probability of each measurement outcome [[chapter](representations.md#states-and-effects)]. In a projective model of the Bloch ball, the preparation is an intrinsic point of unit weight and an outcome is an extrinsic plane [[notebook](../examples/quantum/process_tomography/process_tomography.ipynb)]. Pairing the plane with the point gives the outcome probability. A device acts forward on the preparation and its adjugate acts back on the effect.

```python
probability = effect & device(preparation)  # [] Scalar+
pulled_effect = device.adjugate()(effect)   # [] Vector+
```

For example, a device that resets every input to spin up has no inverse. A subsequent spin-up measurement succeeds with probability one for every input, so its pulled-back effect is the plane that reads the weight of the input point. Even though the device has erased all information about the input spin, the outcome probability determines that plane uniquely.

In three-component Bloch coordinates [[notebook](../examples/quantum/process_tomography/process_tomography_bloch.ipynb)], a non-unital channel acts by $\mathbf r\mapsto M\mathbf r+\mathbf c$ [[reference](#ref-49)]. For a complete reset to spin up, $M=0$ and $c_z=1$. Transposing the linear block alone therefore leaves only the constant half of $(1+r_z)/2$, so the affine shift must supply the other half separately.

Gate-set tomography retains the trace coordinate in a four-by-four Pauli transfer matrix [[reference](#ref-50)]. Its first column carries the reset shift, so transposing the full matrix gives the correct effect in one operation. Operational theories generalize the construction by pairing a cone of states with its dual cone of effects [[reference](#ref-51)]. In projective geometric algebra the same point and plane that describe a preparation and an effect also transform directly under rotations of the Bloch ball.

## Appendix: complementarity across `numga` examples

An audit on 12 December 2026 examined all 252 `numga` example notebooks across 206 example folders and 14 categories [[notebooks](../examples/README.md)]. It compared each notebook's core mathematical pairings against the median textbook treatment of the same problem, sorting every notebook into one of four outcomes.

First, a notebook may replace coordinate inner products or matrix transposes completely or partially, further split by whether a recognized metric-free specialist tradition exists in that field. Second, it may apply the same duality-map and adjugate machinery to an explicit Hilbert, Dirac, Killing or Lorentz inner product. Third, both the notebook and the median textbook may pair metric-free. Fourth, the notebook may use no complementary pairing in its core math.

The first table summarizes those counts across all notebooks, across the 247 notebooks remaining after excluding 5 deliberate conventional-baseline comparison twins, and across the 206 unique example folders.

| Scope | Total | Complete | Partial | Replaces textbook IP | Genuine metric | Both metric-free | Any complementarity | No complementarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All notebooks | 252 | 161 | 7 | 168 (66.7%) | 34 | 5 | 207 (82.1%) | 45 |
| Excluding 5 comparison twins | 247 | 159 | 7 | 166 (67.2%) | 34 | 5 | 205 (83.0%) | 42 |
| Unique example folders | 206 | 135 | 5 | 140 (68.0%) | 24 | 5 | 169 (82.0%) | 37 |

Of the 168 notebooks replacing coordinate inner products or matrix transposes, 141 replace unambiguous inner-product or transpose prescriptions and 27 sit in fields with a recognized metric-free specialist minority. Across the 207 notebooks where complementary pairings appear, 168 (81.2%) depart from median-textbook inner-product or transpose formulas.

Setting aside the 34 notebooks that apply the same machinery to genuine Hilbert, Dirac, Killing or Lorentz inner products leaves 173 non-metric complementary notebooks. Of those 173 notebooks, 168 (97.1%) depart from median textbook practice and only 5 stay metric-free in standard textbooks. At the same time, 166 of the 252 notebooks (65.9%) continue to use genuine metric inner products and norms wherever a physical metric belongs.

The second table breaks the same 252 notebooks down by category, ordered by the share replacing textbook inner-product or transpose prescriptions.

| Category | Notebooks | Replaces textbook IP | Unambiguous | Minority metric-free | Genuine metric | Both metric-free | Any complementarity | No complementarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Estimation | 8 | 8 (100.0%) | 8 | 0 | 0 | 0 | 8 (100.0%) | 0 |
| Quadrics | 12 | 11 (91.7%) | 11 | 0 | 0 | 0 | 11 (91.7%) | 1 |
| Electromagnetism | 20 | 18 (90.0%) | 10 | 8 | 2 | 0 | 20 (100.0%) | 0 |
| Optics | 10 | 9 (90.0%) | 7 | 2 | 1 | 0 | 10 (100.0%) | 0 |
| Mechanics | 29 | 24 (82.8%) | 24 | 0 | 0 | 0 | 24 (82.8%) | 5 |
| Fluids | 18 | 14 (77.8%) | 10 | 4 | 1 | 0 | 15 (83.3%) | 3 |
| Thermodynamics | 19 | 14 (73.7%) | 14 | 0 | 0 | 3 | 17 (89.5%) | 2 |
| Surfaces | 19 | 14 (73.7%) | 12 | 2 | 0 | 0 | 14 (73.7%) | 5 |
| Orientation | 7 | 5 (71.4%) | 3 | 2 | 0 | 0 | 5 (71.4%) | 2 |
| Relativity | 21 | 13 (61.9%) | 8 | 5 | 5 | 0 | 18 (85.7%) | 3 |
| Geometry | 9 | 4 (44.4%) | 4 | 0 | 0 | 1 | 5 (55.6%) | 4 |
| Math | 21 | 9 (42.9%) | 9 | 0 | 2 | 1 | 12 (57.1%) | 9 |
| Standard Model | 40 | 17 (42.5%) | 14 | 3 | 20 | 0 | 37 (92.5%) | 3 |
| Quantum | 19 | 8 (42.1%) | 7 | 1 | 3 | 0 | 11 (57.9%) | 8 |
| **Total** | **252** | **168 (66.7%)** | **141** | **27** | **34** | **5** | **207 (82.1%)** | **45** |

The 27 cases with a recognized metric-free minority tradition beside the median textbook cover premetric electrodynamics (8), finite element exterior calculus and Whitney forms (5), exterior-form fluid mechanics and discrete exterior calculus (5), Cartan coframe gravity (4), symplectic mechanics (4) and generalized probabilistic theories (1). In the Standard Model category, for instance, 20 of the 40 notebooks apply duality maps and adjugates to explicit Hilbert, Dirac or Killing inner products rather than replacing a coordinate inner product. Including them raises complementarity usage in that category to 37 of 40 notebooks (92.5%).

## References

1. <a id="ref-1"></a>[*The Feynman Lectures on Physics*, Vol. I, Chapter 52: Symmetry in Physical Laws](https://www.feynmanlectures.caltech.edu/I_52.html) (Richard P. Feynman, Robert B. Leighton and Matthew Sands, 1963).
2. <a id="ref-2"></a>[*Classical Mechanics*, 3rd ed.](https://www.pearson.com/en-us/subject-catalog/p/classical-mechanics/P200000003753/9780201657029) (Herbert Goldstein, Charles Poole and John Safko, Addison-Wesley, 2002).
3. <a id="ref-3"></a>[*A Mathematical Introduction to Robotic Manipulation*](https://www.cds.caltech.edu/~murray/books/MLS/pdf/mls94-complete.pdf) (Richard M. Murray, Zexiang Li and S. Shankar Sastry, CRC Press, 1994).
4. <a id="ref-4"></a>[*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; extended preprint of AGACSE 2010).
5. <a id="ref-5"></a>[*Geometry, Kinematics, and Rigid Body Mechanics in Cayley–Klein Geometries*](https://depositonce.tu-berlin.de/bitstreams/5a02e6fc-d9c3-4e6f-a5ab-f4a970e81209/download) (Charles Gunn, Doctoral Dissertation, Technische Universität Berlin, 2011; DOI `10.14279/depositonce-3058`).
6. <a id="ref-6"></a>[*May the Forque Be with You: Dynamics in PGA*](https://bivector.net/PGAdyn.pdf) (Leo Dorst and Steven De Keninck, version 2.6, 2023).
7. <a id="ref-7"></a>[*A Bit Better: Variants of Duality in Geometric Algebras with Degenerate Metrics*](https://arxiv.org/pdf/2206.02459) (Charles Gunn, 2022).
8. <a id="ref-8"></a>[*The Feynman Lectures on Physics*, Vol. I, Chapter 34: Relativistic Effects in Radiation](https://www.feynmanlectures.caltech.edu/I_34.html) (Richard P. Feynman, Robert B. Leighton and Matthew Sands, 1963).
9. <a id="ref-9"></a>[*Solid State Physics*](https://www.cengage.com/c/solid-state-physics-1e-ashcroft/9780030839931/) (Neil W. Ashcroft and N. David Mermin, Holt, Rinehart and Winston, 1976).
10. <a id="ref-10"></a>[*Gravitation*](https://press.princeton.edu/books/hardcover/9780691177793/gravitation) (Charles W. Misner, Kip S. Thorne and John Archibald Wheeler, W. H. Freeman, 1973; Princeton University Press, 2017).
11. <a id="ref-11"></a>[*Applied Differential Geometry*](https://doi.org/10.1017/CBO9781139171786) (William L. Burke, Cambridge University Press, 1985).
12. <a id="ref-12"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024).
13. <a id="ref-13"></a>[*Projective Geometric Algebra*](https://projectivegeometricalgebra.org/) (Eric Lengyel).
14. <a id="ref-14"></a>[*Physically Based Rendering: From Theory to Implementation*, 4th ed.](https://pbr-book.org/4ed/Geometry_and_Transformations/Applying_Transformations) (Matt Pharr, Wenzel Jakob and Greg Humphreys, MIT Press, 2023).
15. <a id="ref-15"></a>[*Mathematical Foundations of Elasticity*, Chapter 1: Geometry and Kinematics of Bodies](https://authors.library.caltech.edu/records/s9jhk-sn323/files/MFE_Chapter_1.pdf) (Jerrold E. Marsden and Thomas J. R. Hughes, 1983; Dover ed., 1994).
16. <a id="ref-16"></a>[*Bundle Adjustment — A Modern Synthesis*](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Triggs00.pdf) (Bill Triggs, Philip F. McLauchlan, Richard I. Hartley and Andrew W. Fitzgibbon, in *Vision Algorithms: Theory and Practice*, Springer, 2000).
17. <a id="ref-17"></a>[*Multiple View Geometry in Computer Vision*, 2nd ed.](https://doi.org/10.1017/CBO9780511811685) (Richard Hartley and Andrew Zisserman, Cambridge University Press, 2004).
18. <a id="ref-18"></a>[*Linear Algebra Done Right*, 4th ed.](https://linear.axler.net/LADR4e.pdf) (Sheldon Axler, Springer, 2024).
19. <a id="ref-19"></a>[*Perspectives on Projective Geometry: A Guided Tour Through Real and Complex Geometry*](https://doi.org/10.1007/978-3-642-17286-1) (Jürgen Richter-Gebert, Springer, 2011).
20. <a id="ref-20"></a>[*Quantitative Seismology*, 2nd ed.](https://openlibrary.org/isbn/9780935702965) (Keiiti Aki and Paul G. Richards, University Science Books, 2002).
21. <a id="ref-21"></a>[*Mathematical Foundations of Elasticity*, Chapter 2: Balance Principles](https://authors.library.caltech.edu/records/s9jhk-sn323/files/MFE_Chapter_2.pdf) (Jerrold E. Marsden and Thomas J. R. Hughes, 1983; Dover ed., 1994).
22. <a id="ref-22"></a>[*The Finite Element Method: Linear Static and Dynamic Finite Element Analysis*](https://store.doverpublications.com/products/9780486411811) (Thomas J. R. Hughes, Prentice-Hall, 1987; Dover ed., 2000).
23. <a id="ref-23"></a>[*Introduction to Applied Mathematics*](https://math.mit.edu/~gs/iam/) (Gilbert Strang, Wellesley-Cambridge Press, 1986).
24. <a id="ref-24"></a>[*Finite element exterior calculus: from Hodge theory to numerical stability*](https://arxiv.org/pdf/0906.4325) (Douglas N. Arnold, Richard S. Falk and Ragnar Winther, *Bulletin of the American Mathematical Society*, 2010).
25. <a id="ref-25"></a>[*Discrete Exterior Calculus*](https://arxiv.org/pdf/math/0508341) (Mathieu Desbrun, Anil N. Hirani, Melvin Leok and Jerrold E. Marsden, 2005).
26. <a id="ref-26"></a>[*Computational Electromagnetism: Variational Formulations, Complementarity, Edge Elements*](https://www.sciencedirect.com/book/9780121187101/computational-electromagnetism) (Alain Bossavit, Academic Press, 1998).
27. <a id="ref-27"></a>[*An Introduction to Fluid Dynamics*](https://doi.org/10.1017/CBO9780511800955) (G. K. Batchelor, Cambridge University Press, 1967).
28. <a id="ref-28"></a>[*The Euler–Poincaré Equations and Semidirect Products with Applications to Continuum Theories*](https://arxiv.org/pdf/chao-dyn/9801015) (Darryl D. Holm, Jerrold E. Marsden and Tudor S. Ratiu, *Advances in Mathematics*, 1998).
29. <a id="ref-29"></a>[*Introduction to Electrodynamics*, 4th ed.](https://doi.org/10.1017/9781108333511) (David J. Griffiths, Cambridge University Press, 2017).
30. <a id="ref-30"></a>[*The Feynman Lectures on Physics*, Vol. II, Chapter 27: Field Energy and Field Momentum](https://www.feynmanlectures.caltech.edu/II_27.html) (Richard P. Feynman, Robert B. Leighton and Matthew Sands, 1964).
31. <a id="ref-31"></a>[*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin and Yuri N. Obukhov, 2006).
32. <a id="ref-32"></a>[*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, 2003).
33. <a id="ref-33"></a>[*Introduction to Quantum Mechanics*, 3rd ed.](https://doi.org/10.1017/9781316995433) (David J. Griffiths and Darrell F. Schroeter, Cambridge University Press, 2018).
34. <a id="ref-34"></a>[*The law of parity conservation and other symmetry laws of physics*](https://www.nobelprize.org/uploads/2018/06/yang-lecture.pdf) (Chen Ning Yang, Nobel Lecture, 1957).
35. <a id="ref-35"></a>[*Lorentz Invariance and the Gravitational Field*](https://doi.org/10.1063/1.1703702) (T. W. B. Kibble, *Journal of Mathematical Physics*, Vol. 2, pp. 212–221, 1961), and [*General relativity with spin and torsion: Foundations and prospects*](https://doi.org/10.1103/RevModPhys.48.393) (Friedrich W. Hehl, Paul von der Heyde, G. David Kerlick and James M. Nester, *Reviews of Modern Physics*, Vol. 48, pp. 393–416, 1976).
36. <a id="ref-36"></a>[*The basics of gravitational wave theory*](https://arxiv.org/pdf/gr-qc/0501041) (Éanna É. Flanagan and Scott A. Hughes, *New Journal of Physics*, 2005).
37. <a id="ref-37"></a>[*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), and *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003).
38. <a id="ref-38"></a>[*The Algebra of Grand Unified Theories*](https://arxiv.org/pdf/0904.1556) (John C. Baez and John Huerta, *Bulletin of the American Mathematical Society*, Vol. 47, No. 3, pp. 483–552, 2010; `arXiv:0904.1556v2`).
39. <a id="ref-39"></a>[*Thermodynamics and an Introduction to Thermostatistics*, 2nd ed.](https://www.wiley.com/en-us/Thermodynamics+and+an+Introduction+to+Thermostatistics%2C+2nd+Edition-p-9780471862567) (Herbert B. Callen, John Wiley & Sons, 1985).
40. <a id="ref-40"></a>[*Lectures on Symplectic Geometry*](https://people.math.ethz.ch/~acannas/Papers/lsg.pdf) (Ana Cannas da Silva, Springer, 2001; corrected lecture notes, 2006).
41. <a id="ref-41"></a>[*Mathematical Methods of Classical Mechanics*, 2nd ed.](https://doi.org/10.1007/978-1-4757-2063-1) (V. I. Arnold, Springer, 1989).
42. <a id="ref-42"></a>[*Optimal Control: Linear Quadratic Methods*](https://store.doverpublications.com/products/9780486457666) (Brian D. O. Anderson and John B. Moore, Prentice-Hall, 1990; Dover ed., 2007).
43. <a id="ref-43"></a>[*Calculus of Variations and Optimal Control Theory: A Concise Introduction*](https://doi.org/10.1515/9781400842643) (Daniel Liberzon, Princeton University Press, 2012).
44. <a id="ref-44"></a>[*Principal Component Analysis*, 2nd ed.](https://doi.org/10.1007/b98835) (I. T. Jolliffe, Springer, 2002).
45. <a id="ref-45"></a>[*An elementary introduction to information geometry*](https://arxiv.org/pdf/1808.08271) (Frank Nielsen, *Entropy*, 2020).
46. <a id="ref-46"></a>[*State Estimation for Robotics*](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf) (Timothy D. Barfoot, Cambridge University Press, 2017).
47. <a id="ref-47"></a>[*Reciprocal Relations in Irreversible Processes. I.*](https://users.jyu.fi/~veapaja/Statistical_Physics_B/onsager_reciprocal.relations.PhysRev.37.405.1931.pdf) (Lars Onsager, *Physical Review*, 1931).
48. <a id="ref-48"></a>[*Thermodynamic curvature and phase transitions in Kerr–Newman black holes*](https://arxiv.org/pdf/0802.1326) (George Ruppeiner, *Physical Review D*, 2008).
49. <a id="ref-49"></a>[*Quantum Computation and Quantum Information*](https://doi.org/10.1017/CBO9780511976667) (Michael A. Nielsen and Isaac L. Chuang, Cambridge University Press, 2000).
50. <a id="ref-50"></a>[*Introduction to Quantum Gate Set Tomography*](https://arxiv.org/pdf/1509.02921) (Daniel Greenbaum, 2015).
51. <a id="ref-51"></a>[*Information processing in generalized probabilistic theories*](https://arxiv.org/pdf/quant-ph/0508211) (Jonathan Barrett, *Physical Review A*, 2007).
52. <a id="ref-52"></a>[*Discretization of Electromagnetic Problems: The “Generalized Finite Differences” Approach*](https://people.math.ethz.ch/~hiptmair/Courses/CEM/BOS05c.pdf) (Alain Bossavit, *Handbook of Numerical Analysis*, 2005).
