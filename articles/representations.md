# Representations

A physical model often admits a preferred geometric formulation in which the transformation laws of its quantities, including their behaviour under reflection, follow directly from their construction. This document examines how a quantity's geometric construction guides its ambient space, grade and orientation.

Alternative representations can match every calculation within a narrow setting while obscuring that geometry. They diverge when the setting changes, for instance under a shift in dimension, a reflection, a shear, a change of observer or an extension to further degrees of freedom. Comparing alternatives against the underlying geometry distinguishes recoverable encodings relying on fixed background structure, descriptions that agree only on a restricted set of states, and reductions that discard information permanently.

## Space, grade and orientation

A spinning wheel turns within a plane, and that turning plane remains the same geometric object in any dimension. In three-dimensional Euclidean space, the rotation can also be recorded by an arrow along its axle whose length gives the angular speed. Once the three-dimensional metric and a right-hand convention are fixed, that axle determines the plane and sense of turning completely. Within that fixed setting, the arrow is a recoverable encoding of the rotation.

Leaving that setting exposes what the encoding hides. Confining the wheel to a two-dimensional plane leaves the turning plane inside the space, whereas an axle arrow would have to point out of it.

Even in three dimensions, the same axle can stand for two distinct physical quantities. For a wheel spinning about its axis of symmetry, angular velocity and angular momentum point along the same axle. Moving the rim masses farther from the hub, however, increases the angular momentum while leaving the angular speed unchanged.

In a Euclidean space of dimension n, a bivector specifies the plane and rate of rotation directly. The velocity of each mass follows from the commutator of its position relative to the hub with this bivector. Both that position and the mass's linear momentum are intrinsic directions of grade n − 1, so joining them through the regressive product gives an angular-momentum contribution of grade n − 2 [[appendix](#points-motions-and-momenta)].

Angular momentum therefore has grade zero in the plane, grade one in three dimensions and grade two in four dimensions, whereas the turning rate keeps grade two in every dimension [[chapter](regressive_product.md#joins-of-points-and-directions)]. In each case inertia maps the turning rate to the angular momentum, and pairing the two gives twice the kinetic energy [[chapter](complementarity.md#a-spinning-wheel)].

```python
momentum = inertia(rate)                    # [] Antibivector-
energy = (rate & momentum) / 2              # [] Scalar+
```

In four dimensions the rate and the momentum share grade two, yet they still differ in orientation [[chapter](orientation.md#orientation)]. The rate is extrinsic (`+`) because it generates a turn in the surrounding space. The momentum carries the orientation of the patch swept out by the moving mass and is therefore intrinsic (`-`).

## Cutting planes and surface windings

Even when two quantities have the same grade and identical coefficients in the same space, they can behave oppositely in a mirror. An upward arrow in three dimensions, for instance, can mark the upper side of a horizontal plane or record the winding order of a triangle lying in that plane.

In four-dimensional projective three-space, a cutting plane has grade one, and joining three ordered corners of a triangle also produces an intrinsic element of grade one [[chapter](orientation.md#a-line-in-a-mirror)]. Both can carry the exact same component along `z`. In a vertical mirror, however, the upper side stays up while the winding reverses [[notebook](../examples/orientation/normals/normals.ipynb)].

```python
corners = mv.point([[0, 0, 0], [1, 0, 0], [0, 1, 0]])             # [3] Antivector-
side = mv.z                                                       # [] Vector+: z
winding = corners[0] & corners[1] & corners[2]                    # [] Antitrivector- (Vector-): z
mirrored_side = mv.x >> side                                      # [] Vector+: z
mirrored_winding = mv.x >> winding                                # [] Antitrivector- (Vector-): -z
```

Reflecting the winding must match joining the reflected corners in their original order. Once the geometric interpretation is known, the coefficients themselves discard no information. The error comes from applying one reflection rule to both objects.

Under a general surface deformation, the same two objects split again, because keeping a cutting plane perpendicular to tangents follows a different law from transporting a triangle's oriented area [[appendix](#appendix-surface-normals-under-deformation)].

## Electric and magnetic fields

A planar electromagnetic problem shows why the choice of ambient space matters. A charge confined to a plane can be accelerated by an electric field along either spatial direction, while a magnetic field turns its motion in the plane.

An electric field acts along a spatial direction over time, so measuring its effect pairs the field with the spacetime patch that the direction sweeps out in time [[chapter](complementarity.md#electrodynamics-and-crystal-optics)]. Two spatial directions span only one spatial plane, `x∧y`, which represents the magnetic field. Extending them with a time direction of opposite square, in signature `x+ y+ t-`, supplies the two temporal planes `x∧t` and `y∧t` for the electric field. All three components enter together in eddy-current braking [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)].

Adding a third spatial direction yields three spatial and three temporal planes, all components of a single extrinsic electromagnetic bivector. Representing the electric field as a spatial vector can produce correct calculations within a fixed inertial frame, yet it hides the planes that spatial directions sweep out in time. That fixed-frame agreement gives no geometric justification for splitting the field.

Changing observer makes electric–magnetic mixing physically unavoidable. A charge moving through a purely magnetic field in the laboratory experiences a sideways deflecting force. In its instantaneous rest frame the charge is momentarily stationary, so a purely magnetic field exerts no force and an electric field must supply it instead.

Inside spacetime, a Lorentz boost rotates the spatial and temporal planes of that single bivector directly into one another. Part of the magnetic plane becomes an electric plane without splitting the field into two separate vectors. Three-vector and spatial-algebra encodings instead handle the same field through separate reflection rules, boost equations or an explicit spatial pseudoscalar [[appendix](#appendix-spatial-and-spacetime-descriptions-of-electromagnetism)].

## Matter waves and internal directions

Two representations can also agree on a restricted set of physical states while leaving an extension to further states underdetermined. For an electron at rest, both time evolution and an electromagnetic gauge transformation act as phase rotations. A massive neutrino also oscillates at rest, yet an electromagnetic gauge transformation leaves it unchanged.

Spatial reflections already separate electromagnetic phase from rotations inside spacetime, such as spatial spin and electric–magnetic duality, because an electron keeps the same electric charge in a mirror [[chapter](phase_and_rotation.md#four-generators-of-rotation)]. In an electron model with two internal directions `s` and `a`, the internal plane `s∧a` generates electromagnetic phase rotations [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)]. Every spatial mirror leaves both internal directions fixed and therefore preserves that plane.

The neutrino introduces a sharper obstruction. Assigning a separate numerical charge works for one species at a time. A single charge generator acting on a combined state, however, must rotate the electron while leaving the neutrino untouched. Applying a quarter-turn in `s∧a` twice gives minus the original state, so that generator is invertible and cannot annihilate a nonzero neutrino state.

Extending the model to a full fermion generation [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] builds one charge generator from rotations across several internal planes [[chapter](standard_model.md)]. On the neutrino those contributions cancel while the mass term still drives rest oscillation. Enlarging the algebra in this way leaves the probability readout unchanged, pairing the matter wave with its dual across every species [[chapter](complementarity.md#relativistic-matter-and-gauge-fields)].

The same invertibility obstruction appears in complex spinor notation and in spacetime-algebra Dirac models, where a single fixed quarter-turn cannot separate charged and neutral states [[appendix](#appendix-phase-and-charge-operators)].

## The coframe and the metric

The wheel's axle can always be decoded back into a turning plane once the three-dimensional metric and handedness are fixed. Passing from a coframe to a metric introduces irreversible information loss even when dimension and signature stay fixed.

In coframe gravity, the coframe is a linear map sending coordinate steps to displacements measured by local rulers and clocks [[chapter](coframe_gravity.md#rulers-clocks-and-the-coframe)]. Reflecting its output across a spatial `mirror` plane reverses one local ruler while keeping the coordinate steps and the clock unchanged.

```python
reflected = mirror >> coframe                                     # [] Antivector- <- Antivector-
metric = coframe.adjugate()(coframe.dual_inverse())               # [] Vector+ <- Antivector-
reflected_metric = reflected.adjugate()(reflected.dual_inverse())  # [] Vector+ <- Antivector-
```

Both coframes have the exact same algebraic type and orientation, yet their local frames have opposite handedness, recorded by the sign of the coframe determinant. Forming the metric pulls the local flat metric back through the coframe and its adjugate [[chapter](adjugate.md)]. The reversed ruler's component enters every squared interval twice, so its minus sign cancels. The two metrics therefore agree on every pair of displacements, while the original and reflected coframes have determinants of opposite sign.

In a Lorentzian frame with one time direction, the metric determinant equals minus the square of the coframe determinant. Taking the square root of the metric determinant's absolute value gives the volume of a unit coordinate cell, never its sign.

Unlike the wheel's axle, the metric cannot recover its coframe from a fixed background convention, because picking a sign afterwards only supplies an external choice. The coframe carries displacements and local frame handedness, whereas the metric pairs displacements to give intervals [[chapter](complementarity.md#spacetime-curvature-and-coframe-gravity)].

## Testing a representation

The preceding examples yield two independent tests of a geometric representation: whether it transforms faithfully when the model changes, and whether it preserves enough information to recover the original object.

The transformation test checks whether applying an operation or extension to a completed construction agrees with rebuilding it from the transformed inputs. Under a reflection, for example, reflecting a construction must match rebuilding it from the reflected inputs.

```python
mirror >> f(a, b) == f(mirror >> a, mirror >> b)                  # [] same output type
```

The recoverability test asks whether a representation still determines the original configuration, and whether agreement between two representations holds only on a restricted set of states. Whenever two configurations or operations share the same encoding, every calculation built from that encoding alone must give the same answer for both. Any extension of the model that separates them therefore requires information absent from the encoding.

Applying these two tests yields three distinct outcomes. A compact encoding, such as a three-dimensional axle, can remain recoverable within fixed background structure yet break when that structure changes. A partial model, such as a single phase plane, can agree on a restricted set of states until further species such as a neutrino enter. A lossy reduction, such as passing from a coframe to a spacetime metric, can discard information permanently even at fixed dimension and signature.

Changing dimension tests grade and orientation together. As dimensions are added, extrinsic objects keep fixed codimension, so hyperplanes stay grade one and rotation generators stay grade two. Intrinsic objects instead keep fixed geometric dimension, so their grades rise with the algebra dimension d, giving grade d − 1 for points, d − 2 for lines and d − 3 for triangles [[chapter](orientation.md#from-the-plane-to-space)].

In three-dimensional Euclidean space (d = 3), an angular-momentum patch therefore has grade one. Adding a projective weight direction to the Euclidean plane gives the projective plane (d = 3), where a point and a rotation generator both have grade two. In projective three-space (d = 4), the point rises to grade three while the generator remains grade two.

Orientation also governs which products close within a type [[chapter](orientation.md#generators-and-carried-objects)]. Extrinsic elements close under the geometric product and exponentiation, as when a turning rate exponentiates to a rigid motion, whereas intrinsic elements close under the regressive product.

Even at fixed dimension and handedness, a volume-preserving shear separates a carried angular-momentum patch from a measuring magnetic field [[appendix](#spin)]. Shearing the patch tilts its area while leaving its pairing with the field unchanged, whereas carrying both as extrinsic planes alters their metric inner product.

Reflections expose further orientation choices whenever a physical law involves a spatial pseudoscalar or a handed constant. Mirroring a spatial pseudoscalar reverses spin precession when spin and field share one vector type [[appendix](#appendix-spin-precession-under-reflection)]. Reflecting a light beam back through a medium distinguishes chiral rotary power from a Faraday rotator [[appendix](#handedness-in-the-medium)], while parity-violating beta decay requires a handed asymmetry coefficient [[appendix](#appendix-handed-interaction-coefficients)].

Extending the ambient space also accommodates coupled quantities without forcing a metric between them. Internal planes supply rotations that commute with spacetime, as in the fermion model. Adding a projective weight direction lets linear maps shift a qubit's completely mixed state without a separate affine offset [[appendix](#states-and-effects)]. Adding null directions similarly lets extensive variables with distinct units, such as entropy and volume, pair directly with their conjugate potentials [[appendix](#extensive-quantities-and-potentials)].

## Summary

The table compares the choice of space, grade and orientation for each quantity with a common alternative. A force enters as an intrinsic direction when joined with a position into a torque, and as an extrinsic `Vector+` when paired directly with a velocity.

| Quantity | Algebra and type | Common alternative |
| --- | --- | --- |
| Position, velocity, force direction | Projective or spatial `Antivector-` | Euclidean grade-1 vector |
| Rate of motion | Projective or spatial `Bivector+` | Axial three-vector |
| Momentum, forque | Projective or spatial `Antibivector-` | Axial three-vector, or dualized bivector |
| Electromagnetic field | Spacetime `Bivector+` | Polar and axial three-vectors, or spatial paravector |
| Spin, magnetic moment | Space or spacetime `Antibivector-` | Axial three-vector, or unoriented bivector |
| Cutting plane | Projective `Vector+` | Surface normal three-vector |
| Surface patch, triangle winding | Space `Antibivector-`, projective `Antitrivector-` | Cross-product normal three-vector |
| Rotary power, weak asymmetry | Intrinsic `Antipseudoscalar-` | Ordinary scalar with parity sign table |
| Qubit state | Projective `Antivector-` of unit weight | Density matrix, or Bloch vector plus trace |
| Measurement effect | Projective `Vector+` | Positive operator |
| Extensive state, carrier parcel | Null-extended `Antivector-` | Tuple of extensive coordinates |
| Conjugate potential, drive | Null-extended `Vector+`, `Bivector+` | Intensive tuple, or separate gradient vectors |
| Gravitational coframe, metric | Spacetime `Antivector- <- Antivector-`, `Vector+ <- Antivector-` | Metric components with coordinate indices |
| Relativistic electron, probability readout | Internal-extended `Even+`, `Even- <- Even+` | Complex four-spinor and Hermitian adjoint, or 4D packed spinor |
| Gauge connection, quark colour | Internal-extended `Bivector+ <- Antivector-`, intrinsic quarks | Matrix gauge fields and fundamental/antifundamental indices |

## Conclusion

A quantity's geometric construction guides its ambient space, grade and orientation before any scalar measurement is formed. When those choices match the underlying geometry, the quantity's transformation and reflection laws follow directly from its construction.

A faithful representation explains how a quantity transforms and preserves the distinctions its physical relationships require across changes such as shifts in dimension, reflections, shears and observer boosts. Complementary pairings then hold across those changes [[chapter](complementarity.md)]. Conversely, when a metric-free, reflection-safe pairing breaks down, the failure points to geometric structure that the representation has collapsed or discarded.

## Companion documents

- [Why orientation](orientation.md): intrinsic and extrinsic orientation from the mirror test, product sign rules and generators versus carried objects.
- [The regressive product](regressive_product.md): geometric joins, partial contractions and metric-free pairings across orientations.
- [The adjugate](adjugate.md): metric-free pullbacks of measurements, symmetry, congruences and comparisons with other map reversals.
- [Complementarity](complementarity.md): how quantities with opposite transformation laws combine into invariant scalar measurements across eighteen domains.
- [Geometry and quantities](thermodynamics.md): extensive thermodynamic variables joined to spacetime along null directions.
- [Phase and rotation](phase_and_rotation.md): separating electromagnetic gauge phase from rest oscillation, spatial spin and electric–magnetic duality across a fermion generation.
- [The Standard Model](standard_model.md): relativistic matter, internal gauge connections, electroweak symmetry breaking and topological nuclei in one real algebra.
- [Coframe gravity](coframe_gravity.md): local rulers and clocks in general relativity, frame handedness and the Cartan connection.

<a id="points-motions-and-momenta"></a>

## Appendix: points, motions and momenta

Extending rotation about a fixed origin to general rigid motion exposes why angular momentum cannot be modelled as an extrinsic bivector paired by a metric inner product.

In a projective algebra of dimension d, a rigid motion combines rotation and translation in one extrinsic bivector `rate`. Its commutator with an intrinsic `point` of grade d − 1 gives that point's velocity, also of grade d − 1. Joining `point` with its mass-weighted velocity produces an intrinsic antibivector `momentum` of grade d − 2 carrying both angular and linear momentum.

Pairing `rate & momentum` then gives twice the kinetic energy. Joining `point` with an applied force likewise gives the force's line of action, whose pairing with `rate` gives mechanical power [[notebook](../examples/orientation/mechanical_work/mechanical_work.ipynb)].

Building angular momentum instead as an extrinsic outer product and pairing it with `rate` through the metric inner product drops translational kinetic energy altogether. In Euclidean projective space, the ideal basis vector `w` squares to zero (`w | w == 0`), so translational components contribute nothing to a metric inner product.

Inside the regressive pairing `rate & momentum`, applying one uniform reflection rule to both factors flips the sign of kinetic energy in a mirror [[notebook](../examples/orientation/mirror_energy/mirror_energy.ipynb)]. Tracking intrinsic and extrinsic orientation instead keeps the reflected momentum equal to the momentum rebuilt from the reflected position and rate.

In three-dimensional vector notation, torque $\boldsymbol{\tau}=\mathbf r\times\mathbf F$ and angular velocity $\boldsymbol{\omega}$ both acquire an extra axial-vector sign $\det(M)$ under a reflection $M$ [[reference](#ref-4)].

In projective geometric algebra, a single unoriented line can represent either a rotation about the line or a linear momentum along it [references: [11](#ref-11), [12](#ref-12)]. A mirror containing that line reverses the rotation while preserving the directed line along it, so a uniform reflection rule fails.

Pairing point-based and plane-based algebras distinguishes rotation axes from momentum spears across Cayley–Klein spaces, an approach Gunn develops for projective rigid-body mechanics [references: [13](#ref-13), [14](#ref-14), [10](#ref-10)]. Dorst traces those two reflection laws to projective duality and makes them explicit as intrinsic and extrinsic types [[reference](#ref-1)].

## Appendix: surface normals under deformation

In ordinary three-dimensional graphics, both a surface normal and an oriented area element are represented by three-vectors. Under a linear deformation $F$, however, keeping a normal perpendicular to tangents and transporting oriented area follow different transformation laws.

In computer graphics, the inverse transpose $F^{-\mathsf T}$ keeps a cutting plane's normal perpendicular to transformed tangents [[reference](#ref-2)]. An oriented area element built from two edges transforms instead by the cofactor map, which equals $(\det F)F^{-\mathsf T}$ when $F$ is invertible [[reference](#ref-3)]. Under a reflection, $\det F = -1$ supplies the extra sign that separates a reversed triangle winding from an unchanged cutting plane. When a deformation collapses a dimension, the inverse transpose ceases to exist while the cofactor map still transports oriented area [[chapter](complementarity.md#surface-normals-and-area-transport)].

## Appendix: spatial and spacetime descriptions of electromagnetism

Representing electric and magnetic fields as three-vectors or in a spatial algebra works within a fixed inertial frame, yet requires extra structure for reflections, boosts and lower spatial dimensions.

In three-dimensional vector notation, the electric field is written as a spatial arrow that suppresses its temporal plane. The magnetic field is written as an arrow perpendicular to its turning plane rather than as the plane itself. The two arrows therefore obey different reflection laws [[reference](#ref-4)], and a Lorentz boost mixes them through separate component equations [[reference](#ref-5)].

The algebra of physical space combines the two fields into $F = \mathbf E + ic\mathbf B$, using the three-dimensional spatial pseudoscalar $i$ to convert the magnetic arrow back into a plane [[reference](#ref-6)]. Spacetime algebra represents both parts directly as planes in four-dimensional spacetime [[reference](#ref-7)]. Restricting a problem to two spatial dimensions then drops one spatial axis while keeping time and all three planar field components intact.

## Appendix: phase and charge operators

A single invertible quarter-turn fails to separate an electron from a neutral neutrino because of the operator itself, regardless of the notation used.

In complex quantum mechanics, multiplication by the imaginary unit $i$ squares to $-1$ on every state, so separating charged and neutral species requires a charge matrix $Q$ entering through $iQ$ [[reference](#ref-8)]. In the spacetime-algebra formulation of the Dirac electron, right multiplication by a fixed spatial bivector represents the phase rotation [references: [7](#ref-7), [9](#ref-9)]. Because that quarter-turn is also invertible, separating charged and neutral fermions again requires a separate charge operator whose action vanishes on neutral states.

<a id="spin"></a>

## Appendix: spin under shear

A volume-preserving shear separates a carried angular-momentum patch from a measuring magnetic field even without any reflection.

In magnetic resonance [[notebook](../examples/quantum/magnetic_resonance/magnetic_resonance.ipynb)], a magnetic field is an extrinsic bivector that generates precession, while a spin is an intrinsic patch of grade n − 2 in n-dimensional space lying in the plane of circulation. Pairing them gives the Zeeman energy and their commutator gives the precession rate [[chapter](complementarity.md#spin-precession-and-chiral-media)].

Under the volume-preserving shear sending `x` to `x + 0.5 * z`, a unit spin patch in `x∧y` tilts while keeping its projected area on `x∧y` equal to one. Pulling the `x∧y` field back leaves it unchanged, so the pairing still reads `1` on the sheared patch.

```python
sheared_spin = (mv.x.dual() + 0.5 * mv.z.dual()) & mv.y.dual()    # [] Antibivector-
sheared_rate = (mv.x + 0.5 * mv.z) ^ mv.y                         # [] Bivector+
preserved_energy = mv.xy & sheared_spin                           # [] Scalar+: 1
metric_energy = sheared_rate.dot(sheared_rate)                    # [] Scalar+: 1.25
```

Carrying both factors forward as identical extrinsic planes and taking their metric inner product returns `1.25`, the squared area of the tilted patch instead of its projection onto the field plane.

## Appendix: spin precession under reflection

Modelling both spin and magnetic field as ordinary spatial vectors coupled through the spatial pseudoscalar `x∧y∧z` introduces a sign error under reflection. A mirror reverses the spatial pseudoscalar, so reflecting both vectors by the same vector sandwich makes the reconstructed precession run backwards. Spatial models of magnetic resonance [[notebook](../examples/quantum/magnetic_resonance/magnetic_resonance_space.ipynb)] and two spins [[notebook](../examples/quantum/two_spins/two_spins_space.ipynb)] demonstrate that reversal directly.

In three-dimensional vector notation, Larmor precession $\dot{\mathbf s}=\gamma\,\mathbf s\times\mathbf B$ avoids this flip by assigning axial-vector parity to both factors [[reference](#ref-15)]. In spacetime algebra, a spatial Pauli subalgebra forms the commutator of $I\mathbf B$ with $\mathbf s$ using the spatial pseudoscalar $I = \sigma_1\sigma_2\sigma_3$ [[reference](#ref-7)]. That representation still leaves the rotation generator and angular momentum without distinct orientations.

<a id="handedness-in-the-medium"></a>

## Appendix: handedness in the medium

A chiral crystal such as quartz and a magnetized Faraday rotator can turn a light beam's polarization by the same angle on an outward pass. When a mirror sends the beam back through the medium, however, the two effects behave oppositely [[notebook](../examples/orientation/optical_rotation/optical_rotation.ipynb)].

The beam's travel sweeps out an intrinsic patch in spacetime, so reversing direction negates that patch. Multiplying the swept patch by a chiral medium's rotary power gives a turn that unwinds on the return leg.

In a Faraday rotator, the turn depends on the magnetic flux through the beam's fixed cross-section, so the outward and return turns add. Setting both media to produce the same outward turn isolates the return journey.

```python
sweep = mv.z.dual() & (-mv.t.dual())                              # [] Antibivector-: xy
rotary_power = mv.antipseudoscalar([2])                           # [] Antipseudoscalar- (Scalar-): 2
round_trip_chiral = sweep * rotary_power + (-sweep) * rotary_power  # [] Bivector+: 0

cross_section = mv.xy.dual()                                      # [] Antibivector-: zt
magnetic = mv.xy * 2                                              # [] Bivector+: 2*xy
turn = cross_section.dual_inverse() * (magnetic & cross_section)  # [] Bivector+: 2*xy
round_trip_faraday = turn + turn                                  # [] Bivector+: 4*xy
```

Orientation also fixes the type of the material constant on a single pass. Multiplying the intrinsic swept patch by an ordinary scalar would leave it intrinsic, whereas a rotation generator must be extrinsic. Modelling rotary power as an intrinsic scalar supplies that orientation change. Averaging an intrinsic scalar over a crystal point group containing spatial inversion then forces rotary power to vanish while allowing ordinary conduction [[notebook](../examples/mechanics/symmetry/symmetry.ipynb)].

## Appendix: handed interaction coefficients

Parity-violating interactions and material constitutive laws require distinguishing ordinary scalars from handed coefficients that change sign in a mirror.

In the beta decay of polarized cobalt-60, electrons are emitted preferentially opposite to the nuclear spin. In a Wu experiment model [[notebook](../examples/orientation/wu_experiment/wu_experiment.ipynb)], both nuclear spin and emission direction are intrinsic, so their pairing `spin & direction` changes sign in a mirror. Multiplying by a handed intrinsic `asymmetry` coefficient yields an ordinary scalar decay rate `1 + asymmetry * (spin & direction)`.

In three-dimensional vector notation, that correlation reverses under reflection because it pairs an axial vector with a polar vector [[reference](#ref-16)]. In premetric electrodynamics, distinguishing untwisted field strength from twisted excitation similarly places an orientation requirement on the material response linking them [[reference](#ref-17)].

<a id="states-and-effects"></a>

## Appendix: quantum states and effects

Adding a homogeneous weight direction lets a linear map represent quantum channels that shift the completely mixed state, avoiding separate affine offsets.

When two preparations of a qubit are mixed, outcome probabilities average linearly. Mixing spin up (probability 1) at 60% with the completely mixed state (probability 0.5) at 40%, for example, yields 0.8. In a projective model of the Bloch ball [[notebook](../examples/quantum/process_tomography/process_tomography.ipynb)], each state is an intrinsic point of unit weight and each measurement outcome is an extrinsic plane. Pairing an outcome plane with a state point then gives the measurement probability.

```python
centre = mv.point([0, 0, 0])                                      # [] Antivector-
north = mv.point([0, 0, 1])                                       # [] Antivector-
state = 0.4 * centre + 0.6 * north                                # [] Antivector-
effect = (mv.w + mv.z) / 2                                        # [] Vector+: spin up along z
probability = effect & state                                      # [] Scalar+: 0.8
relax = Antivector + 0.1 * (north * (mv.w & Antivector) - Antivector)  # [] Antivector- <- Antivector-
```

Because `w & state` reads the state's unit weight (its trace), a non-unital relaxation channel such as `relax` moves every state toward the north pole linearly while preserving trace [[chapter](complementarity.md#quantum-states-and-measurements)].

In operator notation, a qubit state is written $\rho = \tfrac12(\mathbb 1 + \mathbf r\cdot\boldsymbol\sigma)$ [[reference](#ref-18)]. Dropping the trace coordinate leaves a three-component Bloch vector on which non-unital channels act as affine maps $\mathbf r \mapsto M\mathbf r + \mathbf c$. Gate-set tomography restores linearity by retaining the trace coordinate in a four-by-four Pauli transfer matrix on $(1, \mathbf r)$ [[reference](#ref-19)]. Generalized probabilistic theories likewise represent mixtures as convex combinations of states paired linearly with effects [[reference](#ref-20)].

<a id="extensive-quantities-and-potentials"></a>

## Appendix: extensive quantities and potentials

Independent thermodynamic quantities with incompatible units can share one geometric algebra without forcing a metric between them.

A change in entropy contributes to energy in proportion to temperature, while a change in volume contributes in proportion to minus pressure. Both products have units of energy even though entropy and volume carry different units.

Assigning extensive quantities such as entropy, volume and mass to null directions `s0`, `v0` and `m0` places state changes in an intrinsic antivector and conjugate potentials in an extrinsic vector [[chapter](thermodynamics.md)]. The regressive product `potentials & change` then pairs each extensive change with its own potential without any metric on those directions [[chapter](complementarity.md#state-changes-and-conjugate-potentials)].

In a paramagnetic salt [[notebook](../examples/thermodynamics/paramagnetic_salt/paramagnetic_salt.ipynb)], magnetic moment is an intrinsic antibivector while entropy is an intrinsic antivector, so both the state and its conjugate potentials span two grades. They still pair through the same regressive product, with a symmetric material response obeying `material == material.adjugate()`. Extending the spatial algebra with null extensive directions keeps deformation and thermal state inside the body's geometry, as in models of a rubber band [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)] and a growing snowflake [[notebook](../examples/thermodynamics/snowflake/snowflake.ipynb)].

Textbook expressions such as $\delta W = \mathbf f\cdot\mathrm d\mathbf x$ and $\dot S = \mathbf J\cdot\mathbf X$ pair component lists through a dot product that conceals their distinct units [[reference](#ref-21)]. Symplectic and contact geometry instead place those variables in an abstract thermodynamic state space [references: [22](#ref-22), [23](#ref-23)].

## References

1. <a id="ref-1"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024).
2. <a id="ref-2"></a>[*Physically Based Rendering: From Theory to Implementation*, 4th ed.](https://pbr-book.org/4ed/Geometry_and_Transformations/Applying_Transformations) (Matt Pharr, Wenzel Jakob and Greg Humphreys, MIT Press, 2023).
3. <a id="ref-3"></a>[*Mathematical Foundations of Elasticity*, Chapter 1: Geometry and Kinematics of Bodies](https://authors.library.caltech.edu/records/s9jhk-sn323/files/MFE_Chapter_1.pdf) (Jerrold E. Marsden and Thomas J. R. Hughes, 1983; Dover ed., 1994).
4. <a id="ref-4"></a>[*The Feynman Lectures on Physics*, Vol. I, Chapter 52: Symmetry in Physical Laws](https://www.feynmanlectures.caltech.edu/I_52.html) (Richard P. Feynman, Robert B. Leighton and Matthew Sands, 1963).
5. <a id="ref-5"></a>[*The Feynman Lectures on Physics*, Vol. II, Chapter 26: Lorentz Transformations of the Fields](https://www.feynmanlectures.caltech.edu/II_26.html) (Richard P. Feynman, Robert B. Leighton and Matthew Sands, 1964).
6. <a id="ref-6"></a>[*Relativity in Introductory Physics*](https://arxiv.org/pdf/physics/0406158) (William E. Baylis, *Canadian Journal of Physics*, 2004).
7. <a id="ref-7"></a>[*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, 2003).
8. <a id="ref-8"></a>[*The Algebra of Grand Unified Theories*](https://arxiv.org/pdf/0904.1556) (John C. Baez and John Huerta, *Bulletin of the American Mathematical Society*, Vol. 47, No. 3, pp. 483–552, 2010; `arXiv:0904.1556v2`).
9. <a id="ref-9"></a>[*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), and *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003).
10. <a id="ref-10"></a>[*A Bit Better: Variants of Duality in Geometric Algebras with Degenerate Metrics*](https://arxiv.org/pdf/2206.02459) (Charles Gunn, 2022).
11. <a id="ref-11"></a>[*May the Forque Be with You: Dynamics in PGA*](https://bivector.net/PGAdyn.pdf) (Leo Dorst and Steven De Keninck, 2022).
12. <a id="ref-12"></a>[*Projective Geometric Algebra*](https://projectivegeometricalgebra.org/) (Eric Lengyel).
13. <a id="ref-13"></a>[*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; extended preprint of AGACSE 2010).
14. <a id="ref-14"></a>[*Geometry, Kinematics, and Rigid Body Mechanics in Cayley–Klein Geometries*](https://depositonce.tu-berlin.de/bitstreams/5a02e6fc-d9c3-4e6f-a5ab-f4a970e81209/download) (Charles Gunn, Doctoral Dissertation, Technische Universität Berlin, 2011; DOI `10.14279/depositonce-3058`).
15. <a id="ref-15"></a>[*Introduction to Quantum Mechanics*, 3rd ed.](https://doi.org/10.1017/9781316995433) (David J. Griffiths and Darrell F. Schroeter, Cambridge University Press, 2018).
16. <a id="ref-16"></a>[*The law of parity conservation and other symmetry laws of physics*](https://www.nobelprize.org/uploads/2018/06/yang-lecture.pdf) (Chen Ning Yang, Nobel Lecture, 1957).
17. <a id="ref-17"></a>[*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin and Yuri N. Obukhov, 2006).
18. <a id="ref-18"></a>[*Quantum Computation and Quantum Information*](https://doi.org/10.1017/CBO9780511976667) (Michael A. Nielsen and Isaac L. Chuang, Cambridge University Press, 2000).
19. <a id="ref-19"></a>[*Introduction to Quantum Gate Set Tomography*](https://arxiv.org/pdf/1509.02921) (Daniel Greenbaum, 2015).
20. <a id="ref-20"></a>[*Information processing in generalized probabilistic theories*](https://arxiv.org/pdf/quant-ph/0508211) (Jonathan Barrett, *Physical Review A*, 2007).
21. <a id="ref-21"></a>[*Thermodynamics and an Introduction to Thermostatistics*, 2nd ed.](https://www.wiley.com/en-us/Thermodynamics+and+an+Introduction+to+Thermostatistics%2C+2nd+Edition-p-9780471862567) (Herbert B. Callen, John Wiley & Sons, 1985).
22. <a id="ref-22"></a>[*Lectures on Symplectic Geometry*](https://people.math.ethz.ch/~acannas/Papers/lsg.pdf) (Ana Cannas da Silva, Springer, 2001; corrected lecture notes, 2006).
23. <a id="ref-23"></a>[*Mathematical Methods of Classical Mechanics*, 2nd ed.](https://doi.org/10.1007/978-1-4757-2063-1) (V. I. Arnold, Springer, 1989).
