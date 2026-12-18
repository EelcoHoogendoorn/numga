# Representations

This document examines how the choice of ambient space, grade and orientation for a physical quantity determines which geometric distinctions a model preserves and which it discards. Distinct representations can agree on every calculation within a narrow setting, yet diverge under a change of dimension, a reflection, a change of observer or an extension to further degrees of freedom.

Some compact representations remain reversible as long as fixed ambient structure is available, whereas others discard information permanently even at fixed dimension and signature.

## Space, grade and orientation

In three dimensions, the rotation of a wheel can be specified either by its axis or by the plane in which it turns. Confining that wheel to two dimensions keeps its turning plane inside the space, whereas an axis arrow would have to point out of the plane.

Even in three dimensions, the same axle can stand for two distinct quantities. For a wheel turning about its axis of symmetry, the arrows representing angular velocity and angular momentum point along the same axle, yet moving the rim masses farther from the hub increases the angular momentum at fixed angular speed.

In any dimension a bivector specifies the plane and rate of the wheel's rotation. The velocity of each mass follows from the commutator of its position relative to the hub with this bivector. Joining that position with the linear momentum of the mass gives its contribution to the angular momentum [[appendix](#points-motions-and-momenta)].

In a space of dimension n, the regressive product [[chapter](regressive_product.md#joins-of-points-and-directions)] of two such directions has grade n − 2. The angular momentum therefore has grade zero in the plane and grade one in three-dimensional space. In either case the inertia maps the rate of rotation to the angular momentum, and pairing the two [[chapter](complementarity.md#a-spinning-wheel)] gives twice the kinetic energy.

```python
momentum = inertia(rate)                    # [] Antibivector-
energy = (rate & momentum) / 2              # [] Scalar+
```

In four dimensions the rate and the momentum both have grade two, yet they still differ in orientation [[chapter](orientation.md#orientation)]. The rate is extrinsic (`+`) because it generates a turn in the surrounding space. The momentum carries the orientation of the patch swept out by the moving mass and is therefore intrinsic (`-`).

The construction of each quantity determines its grade and orientation in the chosen space. A change of dimension can expose a difference in grade, while a reflection can distinguish orientations even when the grades coincide.

## Cutting planes and surface windings

An upward arrow can mark the upper side of a horizontal plane or indicate the winding of a triangle in it. The side distinguishes the space above the plane from the space below, whereas the winding depends on the order of the three corners.

In the projective algebra of three-dimensional space [[chapter](orientation.md#a-line-in-a-mirror)], the plane and the join of the three corners can even have identical coefficients. In a vertical mirror [[notebook](../examples/orientation/normals/normals.ipynb)] the upper side stays up while the winding reverses.

```python
corners = mv.point([[0, 0, 0], [1, 0, 0], [0, 1, 0]])             # [3] Antivector-
side = mv.z                                                       # [] Vector+: z
winding = corners[0] & corners[1] & corners[2]                    # [] Antitrivector- (Vector-): z
mirrored_side = mv.x >> side                                      # [] Vector+: z
mirrored_winding = mv.x >> winding                                # [] Antitrivector- (Vector-): -z
```

Reflecting the winding must give the same result as joining the reflected corners in their original order. Applying a single sign rule to both occurrences of z would either leave the winding at +z or turn the upper side down.

In computer graphics the inverse transpose $F^{-\mathsf T}$ keeps a normal perpendicular to the transformed tangents [[reference](#ref-2)]. An oriented area built from two edges transforms by the cofactor, which for invertible $F$ is $(\det F)F^{-\mathsf T}$ [[reference](#ref-3)]. The determinant supplies the extra sign in a mirror. When the deformation collapses a dimension [[chapter](complementarity.md#surface-normals-and-area-transport)], the cofactor still transports area even though the inverse transpose ceases to exist.

## Electric and magnetic fields

A planar electromagnetic problem illustrates how much depends on the choice of space. An electric field can accelerate a charge along either of two independent directions, while a magnetic field can turn its motion in the plane.

The two spatial directions span just one plane, x∧y, which represents the magnetic field. Including time in the algebra `x+ y+ t-` supplies the two further planes x∧t and y∧t for the electric field. All three enter, for example, in eddy-current braking [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)].

Adding a third spatial direction gives three spatial and three temporal planes, all components of a single electromagnetic bivector. A Lorentz boost mixes the electric and magnetic components as the observer changes. To measure the electric field along a direction, an observer pairs the field with the patch that the direction sweeps out in time [[chapter](complementarity.md#electrodynamics-and-crystal-optics)].

For example, a field with components in x∧t and x∧y lies entirely in the spacetime of the planar problem. A mirror perpendicular to z leaves both components unchanged, whereas a mirror perpendicular to x reverses both.

```python
time = -mv.t.dual()                                               # [] Antivector-
field = mv.xt * 2 + mv.xy                                         # [] Bivector+
electric_reading = field & (mv.x.dual() & time)                   # [] Scalar+: 2
horizontal_mirror = mv.z >> field                                 # [] Bivector+: xy + 2*xt
vertical_mirror = mv.x >> field                                   # [] Bivector+: -xy - 2*xt
```

In three-dimensional vector notation the magnetic field points along an axis perpendicular to the plane of the turn. It therefore has a different reflection law from the electric field [[reference](#ref-4)], and a boost mixes the two through component equations [[reference](#ref-5)].

The algebra of physical space combines the fields as $F=\mathbf E+i c\mathbf B$, using the spatial pseudoscalar to recover the magnetic plane [[reference](#ref-6)]. Spacetime algebra represents both parts directly by planes [[reference](#ref-7)], so restricting the problem to a plane removes one spatial direction and retains time.

## Matter waves and internal directions

For an electron at rest, both time evolution and an electromagnetic gauge transformation can be written as changes of phase. A massive neutrino also oscillates at rest, yet an electromagnetic gauge transformation leaves it unchanged.

Spatial reflection distinguishes electromagnetic phase from two other rotations. For example, a mirror perpendicular to x reverses the generator x∧y of a spatial rotation of the spin [[appendix](#spin)]. The same mirror reverses the spacetime volume x∧y∧z∧t that generates electric–magnetic duality [[chapter](phase_and_rotation.md#electricmagnetic-duality-in-vacuum)].

The electron has the same electric charge on either side of the mirror. In an electron model with two internal directions [[notebook](../examples/standard_model/compactified_mass/compactified_mass.ipynb)], the plane s∧a generates electromagnetic phase rotations. Every spatial mirror preserves that plane because it leaves both internal directions unchanged.

```python
mirrored_spin_generator = mv.x >> mv.xy                           # [] Bivector+: -xy
mirrored_duality = mv.x >> mv.xyzt                                # [] Quadvector+: -xyzt
mirrored_phase_generator = mv.x >> mv.sa                          # [] Bivector+: sa
```

The mirror test separates these generators of rotation [[chapter](phase_and_rotation.md#four-generators-of-rotation)], but the neutrino places a further requirement on the generator of electric charge. Applying the quarter-turn in s∧a twice gives the negative of the original state. The quarter-turn alone therefore cannot annihilate a nonzero neutrino state.

In an extension to a generation of fermions [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)], a single charge generator combines rotations in several internal planes [[chapter](standard_model.md)]. On the neutrino these contributions cancel, while the mass term still generates the oscillation at rest. For either species the probability measurement [[chapter](complementarity.md#relativistic-matter-and-gauge-fields)] pairs the matter wave with its dual across all its grades.

In complex notation the same limitation applies to multiplication by $i$, and a charge matrix $Q$ distinguishes the species through the action of $iQ$ [[reference](#ref-8)]. In the spacetime algebra formulation of the Dirac electron, right multiplication by a fixed spatial bivector represents the phase rotation [references: [7](#ref-7), [9](#ref-9)]. This quarter-turn is also invertible, so the distinction between charged and neutral states again requires a separate charge operator.

## The coframe and the metric

A left-handed frame and a right-handed frame can agree on every length and angle while assigning opposite signs to the same volume.

In coframe gravity [[chapter](coframe_gravity.md#rulers-clocks-and-the-coframe)] the coframe maps coordinate steps to displacements measured by local rulers and clocks. Reflecting the output of this map across a spatial mirror plane `mirror` reverses one local ruler while leaving the clock and the coordinate steps unchanged.

```python
reflected = mirror >> coframe                                     # [] Antivector- <- Antivector-
metric = coframe.adjugate()(coframe.dual_inverse())               # [] Vector+ <- Antivector-
reflected_metric = reflected.adjugate()(reflected.dual_inverse())  # [] Vector+ <- Antivector-
```

The two metrics agree on every pair of displacements, yet `reflected.det()` and `coframe.det()` have opposite signs. In a Lorentzian frame with one time direction, the determinant of the metric is minus the square of the coframe determinant.

The square root of the absolute metric determinant therefore gives the volume of a unit coordinate cell. Recovering the signed volume requires a choice of orientation, which the coframe already carries. The coframe maps displacements between frames, whereas the metric [[chapter](complementarity.md#spacetime-curvature-and-coframe-gravity)] pairs displacements to give intervals.

## Testing a representation

Extending the ambient space brings coupled quantities into one algebra without forcing a metric between them. Including time (`x+ y+ z+ t-`) places electric and magnetic fields [[section](#electric-and-magnetic-fields)] into a single bivector under Lorentz boosts. Adding a projective weight (`w0`) lets linear maps describe both spatial translations and non-unital channels on quantum states [[appendix](#states-and-effects)]. Null directions such as `s0`, `v0` and `m0` accommodate extensive quantities [[appendix](#extensive-quantities-and-potentials)] without imposing a shared unit, and internal planes [[section](#matter-waves-and-internal-directions)] orthogonal to spacetime supply rotations that commute with spacetime transformations.

Within a chosen space, grade follows the geometric construction. On adding a dimension, hyperplanes retain grade one and generators of rotation retain grade two. Points, lines and patches retain their geometric dimensions instead, so their grades n − 1, n − 2 and n − 3 each increase by one [[chapter](orientation.md#from-the-plane-to-space)].

Orientation then governs algebraic closure. Extrinsic elements close under the geometric product and exponentiation, whereas intrinsic elements close under the regressive product [[chapter](orientation.md#generators-and-carried-objects)].

Because proper rotations in three-dimensional Euclidean space hide the difference [[chapter](complementarity.md#one-perspective-across-languages)], a mirror provides a direct test of any representation. Reflecting the result of a geometric construction must agree with rebuilding it from the reflected inputs.

```python
mirror >> f(a, b) == f(mirror >> a, mirror >> b)                  # [] same output type
```

## Conclusion

Whenever two configurations or operations share the same representation, every calculation built from that representation alone must give the same answer for both. Any extension of the model that separates them therefore requires information absent from the original representation.

That obstruction takes several forms. A compact choice can be a recoverable encoding that relies on fixed ambient structure, such as a three-dimensional metric and handedness, and breaks when that background structure changes or is absent. It can identify distinct operations that coincide on a restricted set of states until further states or species are introduced. Or it can discard information permanently even at fixed dimension and signature. Demonstrating that a representation transforms cleanly under the symmetries of a problem therefore does not establish that it preserves everything an extended model might need.

Every algebraic representation specifies an ambient space, a grade and an orientation, and different extensions expose different choices. Changing dimension exposes how grade and orientation behave together, because extrinsic elements keep fixed codimension while intrinsic elements keep fixed geometric dimension. Reflections expose orientation through parity, whereas volume-preserving shears distinguish forward-carried objects from measuring fields even at fixed handedness. Changing observer, restricting to a subspace, introducing further particle species or representing non-unital channels linearly tests whether the ambient space contains enough directions to keep distinct operations apart.

Fixing each quantity directly from its geometric construction determines its representation independently of any eventual scalar measurement. That independence is what allows a representation to survive model extensions and what gives complementary pairings [[chapter](complementarity.md)] their predictive force across dimensions, observers and reflections without ad hoc sign rules. The two requirements also check one another, because a representation that cannot support a metric-free, reflection-safe pairing signals collapsed or discarded geometric structure rather than a failure of oriented geometry.

## Companion documents

- [Why orientation](orientation.md): intrinsic and extrinsic orientation from the mirror test, product sign rules, and generators versus carried objects.
- [The regressive product](regressive_product.md): geometric joins, partial contractions and metric-free pairings across orientations.
- [Complementarity](complementarity.md): how quantities with opposite transformation laws combine into invariant scalar measurements across eighteen domains.
- [Geometry and quantities](thermodynamics.md): extensive thermodynamic variables joined to spacetime along null directions.
- [Phase and rotation](phase_and_rotation.md): separating electromagnetic gauge phase from rest oscillation, spatial spin and electric–magnetic duality across a fermion generation.
- [The Standard Model](standard_model.md): relativistic matter, internal gauge connections, electroweak symmetry breaking and topological nuclei in one real algebra.
- [Coframe gravity](coframe_gravity.md): local rulers and clocks in general relativity, frame handedness and the Cartan connection.

## Appendix: further examples

Further worked examples test representations by reflecting a rigid body, shearing a spin, reversing a light beam, mixing quantum states and coupling thermodynamic variables.

- [Points, motions and momenta](#points-motions-and-momenta)
- [Spin](#spin)
- [Handedness in the medium](#handedness-in-the-medium)
- [States and effects](#states-and-effects)
- [Extensive quantities and potentials](#extensive-quantities-and-potentials)
- [Summary](#summary)

### Points, motions and momenta

A rigid motion combines translation and rotation in a single extrinsic bivector. Its commutator with a point gives the velocity of that point, so the rate of motion determines a velocity at every mass in the body.

In a projective algebra of dimension n, a point and its velocity are both intrinsic antivectors of grade n − 1. Joining the point with its mass-weighted velocity gives an intrinsic antibivector of grade n − 2, the contribution of that mass to the body's momentum.

For example, a unit mass turning at unit angular speed on a circle of radius two has kinetic energy two. Reflecting its momentum should give the same result as rebuilding it from the reflected position and rate of rotation.

```python
point = mv.point([2, 0, 0])                                       # [] Antivector-
rate = mv.xy                                                      # [] Bivector+
momentum = point & point.commutator(rate)                         # [] Antibivector-: 2*zx + 4*wz
energy = (rate & momentum) / 2                                    # [] Scalar+: 2

mirror = mv.x                                                     # [] Vector+
mirrored = mirror >> momentum                                     # [] Antibivector-: 2*zx - 4*wz
rebuilt = (mirror >> point) & (mirror >> point).commutator(mirror >> rate)  # [] Antibivector-: 2*zx - 4*wz
```

The reflected momentum agrees with the rebuilt momentum, so the kinetic energy in the mirror [[notebook](../examples/orientation/mirror_energy/mirror_energy.ipynb)] remains 2. Applying `mirror * x.involute() * mirror.inverse()` to both quantities gives the momentum the wrong sign, so the energy comes out at −2.

A separate problem arises when extending a rotation about a fixed origin to a general rigid motion. Taking the outer product `r ^ v` of two Euclidean vectors gives angular momentum the same grade and orientation as the turning rate. Pairing two such bivectors by the metric inner product loses the translational energy in projective space because `w | w == 0`.

Joining the point with its mass-weighted velocity retains the translation in both the projective plane and projective three-space. The same join gives the momentum on the sphere and in spacetime. Joining the point with an applied force gives the line of action of the force, whose pairing with the motion rate gives mechanical power [[notebook](../examples/orientation/mechanical_work/mechanical_work.ipynb)].

In three-dimensional vector notation, torque $\boldsymbol{\tau}=\mathbf r\times\mathbf F$ and angular velocity $\boldsymbol{\omega}$ both acquire the extra axial-vector sign $\det(M)$ under a reflection $M$ [[reference](#ref-4)].

In projective geometric algebra a single unoriented line can represent a rotation about the line or a motion along it [references: [11](#ref-11), [12](#ref-12)]. A mirror containing that line reverses the rotation and preserves the direction of travel, so a uniform reflection rule fails. Pairing point-based and plane-based algebras distinguishes the rotation axis from the momentum spear across Cayley–Klein spaces, an approach Gunn develops for projective rigid-body mechanics [references: [13](#ref-13), [14](#ref-14), [10](#ref-10)]. Tracing those two reflection behaviours to projective duality separates intrinsic and extrinsic orientation as explicit types, as Dorst shows [[reference](#ref-1)].

### Spin

In magnetic resonance [[notebook](../examples/quantum/magnetic_resonance/magnetic_resonance.ipynb)] a magnetic field turns a spin, so the field acts as a generator of rotation. The spin carries angular momentum and is represented by an intrinsic patch in the plane of circulation. Its grade is n − 2, which gives grade one in three spatial dimensions and grade two in four-dimensional spacetime.

With the signed coupling absorbed into the field, its pairing with the spin gives the Zeeman energy [[chapter](complementarity.md#spin-precession-and-chiral-media)]. The commutator gives the rate of precession, which can be reflected directly or computed from the reflected spin and field.

```python
spin = mv.yz.dual() + mv.xy.dual() * 0.5                          # [] Antibivector-: x + 0.5*z
field = mv.xy * 2                                                 # [] Bivector+: 2*xy
energy = field & spin                                             # [] Scalar+: 1
mirrored_rate = mv.z >> spin.commutator(field)                    # [] Antibivector-: -2*y
rebuilt_rate = (mv.z >> spin).commutator(mv.z >> field)           # [] Antibivector-: -2*y
```

A shear distinguishes the two representations even without a reflection. For example, moving x to x + 0.5z tilts a unit patch in the x∧y plane while preserving its projected area on that plane.

```python
sheared_spin = (mv.x.dual() + 0.5 * mv.z.dual()) & mv.y.dual()    # [] Antibivector-
sheared_rate = (mv.x + 0.5 * mv.z) ^ mv.y                         # [] Bivector+
preserved_energy = mv.xy & sheared_spin                           # [] Scalar+: 1
metric_energy = sheared_rate.dot(sheared_rate)                    # [] Scalar+: 1.25
```

The x∧y field still reads 1 on the tilted patch because its projection onto the original plane has unit area. Carrying both factors forward as identical planes gives a metric inner product of 1.25, the squared area of the tilted patch.

A related sign error arises when a model uses ordinary spatial vectors for both quantities and the spatial pseudoscalar x∧y∧z to couple them. A mirror reverses the pseudoscalar, so reflecting both vectors by the same vector sandwich makes the reconstructed precession run backwards. The effect can be seen in spatial models of magnetic resonance [[notebook](../examples/quantum/magnetic_resonance/magnetic_resonance_space.ipynb)] and two spins [[notebook](../examples/quantum/two_spins/two_spins_space.ipynb)].

The distinction between a generator and the spin it turns also applies to Thomas precession [[notebook](../examples/relativity/thomas_precession/thomas_precession.ipynb)]. In a model of neutrino oscillations [[notebook](../examples/quantum/neutrino_isospin/neutrino_isospin.ipynb)], the same construction represents an isospin in an internal state space.

In three-dimensional vector notation Larmor precession is written as $\dot{\mathbf s}=\gamma\thinspace\mathbf s\times\mathbf B$ [[reference](#ref-15)]. Assigning axial-vector parity to both spin and field gives the correct reflection law, whereas the correlation between spin and emission direction in weak decay is odd under parity [[reference](#ref-16)].

Spacetime algebra represents the spin plane by a bivector alongside the observer's relative basis $\sigma_k=\gamma_k\gamma_0$ [[reference](#ref-7)]. In a spatial Pauli algebra the pseudoscalar $I=\sigma_1\sigma_2\sigma_3$ supplies the quarter-turn in the commutator product of $I\mathbf B$ with $\mathbf s$. Using it in place of the imaginary unit still leaves the rotation generator and the angular momentum indistinguishable by orientation.

### Handedness in the medium

A chiral medium and a magnetic field can both rotate the polarization of a light beam. Sending the beam out and back through the same material [[notebook](../examples/orientation/optical_rotation/optical_rotation.ipynb)] distinguishes the two, even when they give the same rotation on the outward journey.

The direction of travel sweeps out an intrinsic patch in spacetime, so reversing the direction reverses the patch. Multiplying that patch by the rotary power of a chiral medium gives a rotation that unwinds on the return journey.

```python
sweep = mv.z.dual() & (-mv.t.dual())                              # [] Antibivector-: xy
rotary_power = mv.antipseudoscalar([2])                           # [] Antipseudoscalar- (Scalar-): 2
round_trip_chiral = sweep * rotary_power + (-sweep) * rotary_power  # [] Bivector+: 0
```

In the Faraday effect the turn depends on the magnetic flux through the beam's cross-section. The applied field stays fixed as the light returns, so the two turns add.

```python
cross_section = mv.xy.dual()                                      # [] Antibivector-: zt
magnetic = mv.xy * 3                                              # [] Bivector+: 3*xy
turn = cross_section.dual_inverse() * (magnetic & cross_section)  # [] Bivector+: 3*xy
round_trip_faraday = turn + turn                                  # [] Bivector+: 6*xy
```

The orientation of the material coefficient matters even on a single pass. Multiplying the swept patch by an ordinary scalar would leave it intrinsic, whereas a generator of rotation is extrinsic. Modelling rotary power as an intrinsic scalar supplies the required change of orientation.

In a material symmetry example [[notebook](../examples/mechanics/symmetry/symmetry.ipynb)], the rotary power of a crystal can also depend on the direction of travel. Averaging the response over a point group containing spatial inversion cancels the rotary power in every direction while allowing thermal conduction.

In the beta decay of polarized cobalt-60, electrons are emitted preferentially opposite to the nuclear spin. In a Wu experiment model [[notebook](../examples/orientation/wu_experiment/wu_experiment.ipynb)] both the nuclear spin and the emission direction are intrinsic, so `spin & direction` changes sign in a mirror. Multiplying by the handed coefficient `asymmetry` gives an ordinary scalar rate `1 + asymmetry * (spin & direction)`.

In vector notation the correlation between spin and emission direction changes sign under reflection because it pairs an axial vector with a polar one [[reference](#ref-16)]. In premetric electrodynamics the distinction between untwisted field strength and twisted excitation likewise places a requirement on the orientation of the material response [[reference](#ref-17)].

### States and effects

When two preparations of a qubit are mixed, the probability of each outcome is the corresponding weighted average. For example, the probability of measuring spin up is one for a spin prepared up and one half for a completely mixed state. Using the first preparation in 60% of the trials and the second in 40% therefore gives a probability of 0.8.

In a projective model of the Bloch ball [[notebook](../examples/quantum/process_tomography/process_tomography.ipynb)] the north pole represents spin up and the centre represents the completely mixed state. Each state is an intrinsic point of unit weight, while the effect associated with an outcome is an extrinsic plane. Pairing the plane with the point gives the probability of that outcome.

```python
centre = mv.point([0, 0, 0])                                      # [] Antivector-
north = mv.point([0, 0, 1])                                       # [] Antivector-
state = 0.4 * centre + 0.6 * north                                # [] Antivector-
effect = (mv.w + mv.z) / 2                                        # [] Vector+: spin up along z
probability = effect & state                                      # [] Scalar+: 0.8
trace = mv.w & state                                              # [] Scalar+: 1
relax = Point + 0.1 * (north * (mv.w & Point) - Point)            # [] Antivector- <- Antivector- (Point is the identity map)
```

The projective weight gives the trace of the state and lets a quantum channel [[chapter](complementarity.md#quantum-states-and-measurements)] act linearly even when it moves the centre of the ball. For example, `relax` moves every state a tenth of the way towards the north pole while preserving its weight.

In operator notation a qubit state of unit trace takes the form $\rho=\tfrac12(\mathbb 1+\mathbf r\cdot\boldsymbol\sigma)$ [[reference](#ref-18)]. Dropping the trace coordinate leaves a three-component Bloch vector, so a channel that moves the centre requires an affine shift $\mathbf r\mapsto M\mathbf r+\mathbf c$.

Gate-set tomography retains the trace coordinate in a four-by-four Pauli transfer matrix acting on $(1,\mathbf r)$ [[reference](#ref-19)]. Generalized probabilistic theories likewise represent mixtures by convex combinations of states and measurements by linear effects on those states [[reference](#ref-20)].

### Extensive quantities and potentials

In thermodynamics a change in entropy contributes to the energy in proportion to the temperature, while a change in volume contributes in proportion to minus the pressure. The contributions have the same units even though the changes in state have different units.

Extensive quantities such as entropy, volume and mass can occupy additional directions `s0`, `v0` and `m0` whose squares vanish [[chapter](thermodynamics.md)]. The state is an intrinsic antivector and its conjugate potentials [[chapter](complementarity.md#state-changes-and-conjugate-potentials)] form an extrinsic vector, so each potential pairs with the change in its own quantity.

The quantities that move together with a carrier form a parcel, and joining the carrier's velocity with that parcel gives an intrinsic flux. The spatial slopes of the potentials and the electromagnetic field together form an extrinsic bivector, the drive. Pairing the drive with the flux gives the power transferred to the carriers.

```python
work = potentials & change                        # [] Scalar+
drive = -gradient ^ potentials                    # [] Bivector+
flux = velocity & parcel                          # [] Antibivector-
power = drive & flux                              # [] Scalar+
```

In a paramagnetic salt [[notebook](../examples/thermodynamics/paramagnetic_salt/paramagnetic_salt.ipynb)] the magnetic moment is an intrinsic antibivector, whereas the entropy is an intrinsic antivector. The state therefore spans two grades, as do the magnetic field and temperature that act on it. The same regressive product pairs each contribution with its own potential, and the material response remains symmetric (`material == material.adjugate()`) without a metric on the state directions.

In textbook thermodynamics expressions such as $\delta W=\mathbf f\cdot\mathrm d\mathbf x$ and $\dot S=\mathbf J\cdot\mathbf X$ pair two lists of components [[reference](#ref-21)]. The dot product conceals the difference between the units of a quantity and those of its conjugate potential. Symplectic and contact geometry distinguish the two in a separate thermodynamic state space [references: [22](#ref-22), [23](#ref-23)]. Adding the extensive directions to the spatial algebra brings both kinds of quantity into the geometry of the body. For example, a single state can describe the deformation and entropy of a rubber band [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)] or the distribution of ice and heat in a snowflake [[notebook](../examples/thermodynamics/snowflake/snowflake.ipynb)].

### Summary

The table compares the choice of space, grade and orientation for each quantity with a common alternative.

| Quantity | Algebra and type | Common alternative |
| --- | --- | --- |
| Position, velocity, spatial force | Projective or spatial `Antivector-` | Euclidean grade-1 vector |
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
