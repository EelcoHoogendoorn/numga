# Coframe gravity

This document presents a coframe formulation of general relativity in geometric algebra and a local method for evolving the geometry of spacetime. A coframe relates coordinate steps to the readings of local rulers and clocks. Its first derivatives determine how a frame turns along a path. Up to a boundary term the gravitational action is quadratic in the same derivatives.

In nonlinear gravity the kinetic energy depends on the geometry itself. Applying the symplectic midpoint rule to this coupled system requires solving an implicit equation at every time step. In numerical experiments a few rounds of parallel updates between neighbours suffice to solve this equation. The number of rounds needed for a given accuracy changes little as the domain grows.

## Introduction

Two identical clocks at the foot and the top of a tower run at slightly different rates. If the lower clock sends a flash of light up the tower on every tick, the upper clock measures a little more than one tick between successive flashes.

A single map can give both the reading of a local clock for a step in time and the readings of local rulers for a step in space. In the tower this map varies with height, whereas in a passing gravitational wave it varies in time as well.

Given this map around a spinning black hole, the path of a light ray can be followed from the accretion disk to an observer. For two masses orbiting one another the map itself has to evolve, since each mass moves through a geometry that both continually change.

## Rulers, clocks and the coframe

A ***coframe*** is a linear map at each event. Applied to a coordinate displacement `step`, it gives a displacement `local_step` in the local orthonormal frame. An observer can read the elapsed time and the spatial displacement separately in that frame.

In spacetime geometric algebra `x+ y+ z+ t-` the spatial directions square to plus one and the time direction to minus one. The squared interval is therefore the squared distance minus the squared elapsed time, in units where the speed of light is one.

The local Lorentzian duality map [[chapter](complementarity.md)] assigns a measuring plane to each displacement. In this representation the displacement is an intrinsic antivector [[chapter](orientation.md)] and the plane is an extrinsic vector. The regressive product [[chapter](regressive_product.md)] of the plane with the original displacement gives the squared interval.

```python
local_step = coframe(step)                                      # [] Antivector-
interval_squared = local_step.dual_inverse() & local_step        # [] Scalar+
```

The same interval can be calculated entirely in coordinates. The adjugate [[chapter](adjugate.md)] of the coframe takes a local measurement back to the coordinate space in which `step` was given. Applying the coframe on the way out and its adjugate on the way back gives the spacetime metric.

```python
metric = coframe.adjugate()(coframe.dual_inverse())               # [] Vector+ <- Antivector-
interval_squared = metric(step) & step                            # [] Scalar+
```

The metric pairs any two coordinate displacements by applying the same coframe to both and pairing the results locally. Since the local pairing is symmetric, exchanging the two displacements leaves the result unchanged. Rotating all the local rulers also preserves every pairing.

Even a left-handed and a right-handed frame give the same metric. Reversing one ruler while keeping the coordinates and the clock fixed changes the sign of one component of each displacement. That component enters a squared length twice and an oriented volume once, so every interval stays the same while the sign of `coframe.det()` reverses.

Passing from the coframe to the metric is lossless for calculations such as intervals, geodesics and vacuum curvature, where the local frame cancels out. For quantities sensitive to handedness, such as oriented volumes, topological charges, electromagnetic duality and chiral couplings, the metric discards information that cannot be recovered [[chapter](representations.md#the-coframe-and-the-metric)]. Complete knowledge of the metric fixes the volume of a coordinate cell, yet leaves the sign of its oriented volume undetermined. Evolving the Dirac equation across curved spacetime likewise requires the local frame and its rotations directly.

## Neighbour mismatch and the connection

The variation of a coframe can be measured around a small loop. For example, two heights on the tower and two instants of coordinate time define a rectangle in spacetime. Going around its boundary takes one time step forward at the top and the same step backward at the bottom. The coordinate times cancel, yet the forward interval on the upper clock is longer than the backward interval on the lower one.

The exterior derivative measures this mismatch per unit area for each ruler and clock. The construction parallels electromagnetism, where the exterior derivative of a potential gives the electromagnetic field. Here each local measurement pulled back by `coframe.adjugate()` plays the part of a potential.

For each local measuring plane the exterior derivative gives a bivector that measures the mismatch around coordinate rectangles. The inverse coframe `frame` converts local displacements back to coordinate steps. Its adjugate takes a coordinate plane to the local measuring plane, so both the input and the output of `field` refer to coordinates.

```python
frame = coframe.inverse()                                         # [] Antivector- <- Antivector-
field = (gradient ^ coframe.adjugate())(frame.adjugate())         # [] Bivector+ <- Vector+
```

Comparing the four displacements around the rectangle requires expressing them in a common frame. An infinitesimal rotation and boost along each edge can compensate for the mismatch. Requiring the displacements to close to first order in the area for every such rectangle fixes these rotations and boosts uniquely. The map from steps to their generating bivectors is the Levi-Civita connection.

The connection follows algebraically from `field` and `metric`. Even in flat space a set of rulers that turns from place to place needs a connection to compare readings. A direction carried all the way around a small loop then returns unchanged, whereas a residual turn after the circuit measures curvature.

In the Einstein action, integration by parts separates a boundary term and leaves two quadratic contractions of the connection in the interior [[appendix](#appendix-the-gravitational-action)]. As in electromagnetism, an action involving only first derivatives of a potential gives second-order field equations.

## Light around a spinning black hole

The connection determines both the path of a light ray and the transport of its polarization. In a ray tracer for the Kerr geometry [[notebook](../examples/relativity/kerr/kerr_coframe.ipynb)] the inverse coframe takes the ray's local heading to a coordinate tangent. The connection evaluated on that tangent gives a bivector. Expressed in the local frame, it turns the heading and the two transverse directions used to measure polarization together.

A rotating linear polarizer makes the transport visible [[reference](#ref-5)]. A comparison of three formulations [[notebook](../examples/relativity/kerr/kerr_comparison.ipynb)] traces the same rays using metric gravity, coframe gravity and gauge theory gravity. All three give the same lensed image and frequency shifts. As the polarizer turns, the dark bands sweep across the three images together.

<p align="center"><img src="https://media.numga.org/articles/kerr_coframe_polarizer-de310ca3.webp" alt="Polarized accretion disk around a spinning black hole viewed through a rotating linear analyzer, traced directly from the coframe connection" width="320" /></p>

*Light from the far side of the accretion disk reaches the observer above and below the black hole. Each part of the image darkens as the transmission axis of the polarizer turns perpendicular to the polarization of the arriving light.*

The effect of transporting the polarization can be isolated by tracing the rays a second time. The connection still turns the heading along each ray, but the transverse directions keep their original components in the chosen local frame.

<p align="center"><img src="https://media.numga.org/articles/kerr_comparison_weitzenbock-e78b53f6.webp" alt="Two side-by-side views of the spinning black hole accretion disk through a rotating polarizer, comparing coframe connection transport on the left against unrotated local-frame transport on the right, showing visibly shifted dark extinction bands" width="420" /></p>

*With parallel transport on the left and fixed local components on the right, the outlines of the two images agree. The dark bands fall out of step across the inner disk and the lensed ring.*

## Moving masses and causal clocks

Tracing light around a black hole starts from a known coframe. Following a pair of orbiting masses requires advancing the coframe itself in time. Whether a calculation can follow the orbit depends in part on how the coordinates are carried from one moment to the next.

On a spatial slice the rulers measure distances between neighbouring points, while two further quantities relate successive slices. The ***lapse*** gives the proper time elapsed along the normal to the slice per unit of coordinate time. The ***shift*** gives the rate at which the coordinate grid moves along the slice relative to that normal.

The slowing of clocks near a moving mass gives a practical test of the coordinate choice. In coordinates that follow this effect, clocks ahead of the mass slow down as it approaches and clocks behind it recover as it moves away.

One way to set the clock rate locally is to tie it to the spatial volume, keeping their ratio fixed at each grid point. A weak transverse gravitational wave shears space without changing its volume to first order, so this prescription can work well for waves in empty space. In a calculation with moving matter it leaves the initial pattern of slow clocks pinned to the grid.

In harmonic coordinates the coordinate functions themselves obey wave equations [[reference](#ref-8)]. Including that condition in the action gives the lapse and shift their own momenta and evolution equations. Changes in clock rate and coordinate drift can then propagate along the same light cones as changes in the spatial geometry. The region of slow clocks follows the orbit without a separate solve for the clock rate across the whole domain at each step.

There is a separate choice of how to orient the local rulers. In these calculations the spatial coframe is symmetric, with positive stretches along its principal directions. This convention supplies the orientation that the metric leaves undetermined [[section](#rulers-clocks-and-the-coframe)] by aligning the handedness of the local frame with that of the coordinates. With a forward-pointing clock the spacetime volume factor `coframe.det()` is then positive.

## Local symplectic stepping

The spatial coframe, lapse and shift each have a conjugate momentum. A single Hamiltonian [[appendix](#energy-of-a-deformation)] determines how all three pairs evolve. Differentiating with respect to a momentum gives the rate of its field, while differentiating with respect to the field gives the negative rate of its momentum. The complementary pairing [[chapter](complementarity.md)] between field and momentum gives these rates directly, without a further metric conversion.

For an electromagnetic wave in vacuum the energy splits into a part depending on the field coordinates and a part depending on their momenta. An explicit leapfrog [[chapter](discrete_geometric_waves.md#explicit-leapfrog)] can therefore update one from the other in alternation. In gravity even the kinetic energy of a deformation depends on the geometry being deformed. For instance, at a given shear momentum in the local frame, changing the volume of a cell changes its kinetic energy. Both rates generally depend on both members of the pair.

The implicit midpoint rule evaluates all the rates halfway between the initial and final states. Since the final state is unknown, the first estimate of the midpoint is the initial state itself. Each pass evaluates the rates at the current estimate and advances half a step from the original state.

For the spatial coframe and its momentum, for example, the rates `coframe_rate` and `momentum_rate` give the following estimates at each site. The same pass updates the lapse, shift and their momenta.

```python
mid_coframe = coframe + 0.5 * time_step * coframe_rate       # [] Antivector- <- Antivector-
mid_momentum = momentum + 0.5 * time_step * momentum_rate    # [] Vector+ <- Vector+
```

After the last pass, doubling the change from the original state to the estimated midpoint gives the change over the whole step.

```python
next_coframe = 2 * mid_coframe - coframe                     # [] Antivector- <- Antivector-
next_momentum = 2 * mid_momentum - momentum                  # [] Vector+ <- Vector+
```

One pass gives a forward Euler step. A second pass uses the rates at the predicted midpoint and gives the explicit midpoint rule. At convergence the midpoint used to calculate the rates agrees with the midpoint of the resulting step.

For Hamiltonian evolution the implicit midpoint rule is second-order accurate, reversible in time and symplectic [[reference](#ref-10)]. For a single coordinate and its momentum, symplecticity means that the step preserves signed area in their plane. With many pairs, two small variations of the state span a parallelogram in each such plane. The sum of their signed areas, known as the symplectic pairing, is preserved. Stopping the iteration after a finite number of passes generally leaves an error in both this sum and reversibility.

The cost of solving for the midpoint depends on how quickly the estimates converge. Since each pass starts from the same initial state, the difference between successive estimates is half the time step times the difference in the rates that produced them. If a change in the fields produces a bounded multiple of that change in the rates, a sufficiently short step makes each correction smaller than the preceding one.

Each rate depends only on nearby fields, through edge differences on a cubical grid or simplex gradients [[chapter](ddga.md)] across each tetrahedron on a simplicial topology. All sites therefore update their estimates in parallel, while successive passes carry corrections farther across the domain.

A larger domain adds more sites to each pass. Whether it also requires more passes can be tested by stepping forward once and back, then measuring how far the fields move from their initial values. In tests on three grid sizes [[appendix](#convergence-of-the-local-passes)] the return error falls at much the same rate on all three.

On the smallest grid it is also practical to measure the change in the symplectic pairing directly. Six passes reduce the largest error in that pairing to about `2e-7`. A three-sphere tiled by tetrahedra [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] gives a similar pattern of convergence in the reversal test.

## Gravitational waves and coupled matter

A gravitational wave changes the relative lengths of rulers along different directions. To first order, stretching along one direction is balanced by contraction along another. The change in volume where waves overlap gives a way to see the nonlinear response.

In a periodic three-dimensional space [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)] two polarizations of shear travel through one another. The same evolving coframe gives both the shear and the volume of each cell.

<p align="center"><img src="https://media.numga.org/articles/symplectic_gravity_waves_3d-5ebc69f5.webp" alt="Three orthogonal slices through a three-dimensional periodic space showing colliding nonlinear gravitational waves and the curved volume distortion they generate" width="552" /></p>

*Three perpendicular sections through the collision show the tidal shear in the top row and the change in local volume in the bottom row.*

On a three-sphere, six hundred tetrahedra form a closed space without a boundary. A standing quadrupole wave [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] stretches the sphere along one pair of directions and squeezes it along another. At small amplitude the stretch closely follows a calculation from the edge lengths in linearized Regge calculus. At finite amplitude the mean clock rate and the overall scale of the sphere also oscillate.

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_inside-2d60ece3.webp" alt="Interior view of a curved 600-cell three-sphere showing three spring-bound tetrahedral crystals responding to a nonlinear standing gravitational wave inside swaying Hopf guardrail rings" width="400" /></p>

*Three tetrahedral crystals respond to the tidal stretch inside the three-sphere. The springs are soft on the left and stiff on the right. The crystal in the middle is tuned to the frequency of the wave.*

The same closed space can expand or contract as a whole. In Einstein's static universe the gravitational attraction of a uniform dust density balances the repulsion of a positive cosmological constant. A change in their relative strengths sets the sphere in motion.

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_cosmology-1f81634a.webp" alt="Two closed three-spheres side by side against a fixed unit equatorial reference ring, showing a contracting Einstein-dust universe on the left and an expanding universe on the right with live quadrupole gravitational-wave shear" width="608" /></p>

*Increasing the dust density and reducing the cosmological constant gives contraction on the left, while the opposite change gives expansion on the right. A fixed reference ring makes the change of scale visible as the wave continues to travel.*

### Matter in motion

A moving source couples to gravity in both directions. The energy of the matter depends on distances and clock rates, so changing the coframe changes the motion of the matter. Differentiating that same energy [[appendix](#coupling-a-scalar-field)] with respect to the coframe gives the contribution of the matter to the motion of the geometry.

In a simulation of two gravitating baryons [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)] the pion field is a rotor in three internal directions `a+ d+ e+` orthogonal to spacetime. Each baryon is a winding of this field, a Skyrmion, stabilized against collapse by the Skyrme energy [[chapter](standard_model.md#nuclei-and-atoms)].

The matter and the coframe advance together, with four midpoint passes per time step. A surrounding region of empty space carries radiation out to an absorbing layer.

<p align="center"><img src="https://media.numga.org/articles/dynamical_gravity_deuteron_wave-759de988.webp" alt="Side-by-side animation of two self-gravitating three-dimensional Skyrmions orbiting inside a curved coordinate grid and fusing into a toroidal baryon-two state on the left, beside the equatorial gravitational potential well and outgoing spiral quadrupole gravitational waves on the right" width="688" /></p>

*Two windings of the same sign spiral together and form a ring of baryon number two. Colour shows the internal orientation of the pion field. The bent grid lines and background stars [[appendix](#appendix-tracing-light-through-the-optical-metric)] show the effect on light. The equatorial section on the right follows the orbiting gravitational well and the outgoing waves.*

Reversing the winding of one baryon gives an antibaryon. The pair then has zero total winding, so the two fields can unwind on contact.

<p align="center"><img src="https://media.numga.org/articles/dynamical_gravity_annihilation-11e54ea2.webp" alt="Side-by-side animation of a self-gravitating Skyrmion and anti-Skyrmion spiraling together and annihilating into outgoing chiral and gravitational radiation on the left, while the equatorial gravitational potential well relaxes and radiates outward on the right" width="688" /></p>

*The baryon and antibaryon annihilate, leaving an expanding shell of pion radiation and outgoing gravitational waves. The clocks near the centre recover as the matter disperses.*

The number of spatial directions enters the kinetic energy through a single trace coefficient. The same equations can also describe a compact fourth spatial dimension [[appendix](#appendix-a-compact-fourth-spatial-dimension)], in which a wave travelling around a circle appears massive in the three extended directions.

## Conclusion

A coframe relates coordinate steps to local rulers and clocks. Passing to the metric preserves every interval and loses the handedness of the local frame. The variation of the coframe determines the connection that transports directions and polarization. The same connection enters the gravitational action quadratically, so the first derivatives needed for transport also suffice to write the action.

Evolving the clock rate and coordinate drift alongside the spatial rulers allows the geometry to follow moving matter. The resulting Hamiltonian couples the fields and their momenta, yet each estimate of their common midpoint uses only the fields in a local neighbourhood. In the simulations a larger domain requires more updates in parallel, with little change in the number of passes needed for a given accuracy.

## Related work

Local orthonormal frames and their rotation connection belong to Cartan's geometry of moving frames and the tetrad formulation of general relativity. Gauging local Lorentz invariance and Poincaré symmetry gives the frame and connection independent roles, as developed by Kibble and by Hehl, von der Heyde, Kerlick and Nester [[reference](#ref-3)]. Here the coframe determines the Levi-Civita connection.

Curvature calculations in spacetime algebra and a formulation of gauge gravity in geometric calculus were developed by Hestenes [[reference](#ref-2)]. Gauge theory gravity introduces a position gauge field and a rotation gauge field on a flat background, as formulated by Lasenby, Doran and Gull [[reference](#ref-1)]. In the Kerr comparison [[notebook](../examples/relativity/kerr/kerr_comparison.ipynb)] these correspond to the pullback of a local plane by `coframe.adjugate()` and the rotation of the local frame along a step. The coframe formulation draws on the complementary orientations and metric-free pairings of projective geometric algebra developed by Dorst and Gunn [[reference](#ref-6)], using a metric-free adjugate [[chapter](adjugate.md)] for the pullback and introducing the local metric separately.

Einstein's quadratic connection action follows by separating a boundary divergence from the Einstein–Hilbert action. The teleparallel equivalent of general relativity also uses a quadratic expression in first derivatives of a coframe [[reference](#ref-4)]. It attributes the field to torsion of a flat connection. The calculation here retains the Levi-Civita connection explicitly for both the action and the transport of light. Holding the polarization components fixed in the Kerr comparison tests the effect of omitting that transport in one chosen frame.

The separation into spatial geometry, lapse and shift follows Arnowitt, Deser and Misner. The kinetic term uses DeWitt's pairing of gravitational momenta, expressed here in a spatial frame as in canonical tetrad formulations [[reference](#ref-7)]. Harmonic coordinates go back to De Donder, and in generalized harmonic numerical relativity they give the metric equations wave form, as Pretorius demonstrates [[reference](#ref-8)]. Here the harmonic condition enters the action, so the coordinate variables participate in the same canonical midpoint step as the spatial coframe [[reference](#ref-10)].

Regge calculus describes a piecewise flat geometry through edge lengths and measures curvature by angular deficits [[reference](#ref-9)]. The comparison on the three-sphere [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] follows a standing mode common to the two descriptions. The baryon examples draw on Skyrme's model of a baryon and the gravitating Skyrmions of Bizoń and Chmaj [[reference](#ref-11)].

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): geometric constructions of linear and multilinear maps.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation under reflection.
- [The regressive product](regressive_product.md): pairing measurements with displacements.
- [The adjugate](adjugate.md): pulling a measurement back through a linear map.
- [Representations](representations.md#the-coframe-and-the-metric): the orientation of a coframe and its loss in the metric.
- [Complementarity](complementarity.md): duality maps and canonical pairings.
- [Discrete differential geometric algebra](ddga.md): derivatives on simplices and their use in physical models.
- [Discrete geometric waves](discrete_geometric_waves.md): explicit leapfrog evolution and compact directions.
- [Phase and rotation](phase_and_rotation.md): spacetime rotations and internal phase.
- [The Standard Model](standard_model.md): matter and its internal gauge fields.

## Appendix: The gravitational action

The gravitational action can be evaluated from the first derivatives of the coframe. In the Einstein–Hilbert expression the curvature contains both a derivative of the connection and products of the connection with itself. Integration by parts moves the derivative onto the factors that contract the curvature. Their derivatives can in turn be expressed through the connection. The result is a boundary integral and two quadratic terms in the interior [[reference](#ref-4)].

In a coframe calculation [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)], `field` maps a coordinate plane to a bivector. Composing with `metric` gives an argument in the space of displacements. The Levi-Civita connection combines this map with the terms obtained by interchanging the displacement with each of the two arguments of the bivector.

```python
metric_field = field(metric(Antivector))                                      # [] Bivector+ <- Antivector-
connection = 0.5 * (
    metric_field + (Vector ^ (metric_field & Antivector)).trace(..., ..., Antivector)
)                                                                             # [] Bivector+ <- Antivector-
```

The connection assigns a plane of rotation or boost to a displacement. Reading that plane on a second displacement and applying the inverse metric gives the change of the second displacement under transport. The result `connection_step` takes two displacements and returns a displacement.

```python
connection_step = inverse_metric(connection & Antivector)                     # [] Antivector- <- (Antivector-, Antivector-)
connection_trace = connection_step.trace(..., Antivector)                     # [] Scalar+ <- Antivector-
raised_connection = connection_step(Antivector, inverse_metric(Vector))       # [] Antivector- <- (Antivector-, Vector+)
```

One contraction pairs two copies of the trace through the inverse metric. The other pairs the two copies of the connection before taking the traces. With `spacetime_volume` the positive volume factor, the Hamiltonian on a spatial slice [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] uses the following curvature density, computed from the spatial derivatives and the local frame.

```python
curvature = -0.5 * spacetime_volume * (
    (connection_trace(inverse_metric) * connection_trace).trace()
    + connection_step(Antivector, raised_connection).trace(Antivector, ..., Vector).trace()
)                                                                             # [] Scalar+
```

On a cubical grid the calculation evaluates this density once with forward differences and once with backward differences and averages the two results. On a three-sphere the exterior derivative also includes the curl of the reference frame. With the round metric of unit radius this gives scalar curvature six in every tetrahedron.

Factoring the metric through a coframe has a parallel in the factorization of the Klein–Gordon wave operator in the Dirac equation. Both factorizations make the action of rotations on a matter wave explicit. They meet in a Dirac electron [[chapter](phase_and_rotation.md#a-spacetime-phase-plane)] moving through curved spacetime. Its components refer to a local frame, and the connection specifies how to compare those components between frames. The spacetime rotations commute with the internal rotations [[chapter](standard_model.md#the-joined-fourteen-dimensional-algebra)] that represent its gauge interactions.

## Appendix: Tracing light through the optical metric

Light makes the evolving geometry of a binary visible even where the surrounding space is empty. The binary images [[section](#matter-in-motion)] trace rays through one spatial slice at a time. During the tracing of each image the geometry is held fixed and the optical calculation uses the spatial metric and the lapse, omitting coordinate drift.

A wave front is represented locally by a spatial plane `wave_plane`. The inverse optical metric converts this plane to a ray velocity. The pairing of the plane with that velocity gives twice the ray Hamiltonian.

```python
inverse_optical_metric = (lapse ** 2) * inverse_metric              # [] Antivector- <- Vector+
ray_velocity = inverse_optical_metric(wave_plane)                   # [] Antivector-
ray_energy = 0.5 * (wave_plane & ray_velocity)                      # [] Scalar+
```

The spatial block of `inverse_metric` gives the geometry of the rulers, and `lapse` converts the local time to coordinate time. As both vary along the path, the ray bends. Intersections with a coordinate grid and the directions in which rays reach a distant starfield show this bending in each image. The Kerr calculation [[notebook](../examples/relativity/kerr/kerr_coframe.ipynb)] uses the full spacetime connection to follow both the light and its polarization.

## Appendix: Canonical momenta and finite-pass convergence

### Energy of a deformation

The spatial coframe and its conjugate momentum describe how rulers stretch and shear as the geometry evolves. In a canonical formulation [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)] the momentum acts on spatial planes. Composing it with the adjugate of the coframe expresses it in the local frame. Taking the symmetric part retains the changes of shape and volume.

```python
frame_momentum = coframe_momentum(coframe.adjugate())                                        # [] Vector+ <- Vector+
sym_momentum = 0.5 * (frame_momentum + frame_momentum.adjugate()(Vector.dual()).dual_inverse())  # [] Vector+ <- Vector+
```

In harmonic coordinates the momentum of the clock rate contributes equally along every spatial direction. Adding that contribution through the spatial identity map `space_identity` gives the momentum used in the kinetic energy. Here `volume` is the spatial volume factor and `dimension` counts spatial directions.

```python
shifted_momentum = sym_momentum + (lapse * lapse_momentum) * space_identity     # [] Vector+ <- Vector+
kinetic_metric = 0.5 * (lapse / volume) * (
    shifted_momentum(shifted_momentum).trace()
    - shifted_momentum.trace() ** 2 / (dimension - 1)
)                                                                              # [] Scalar+
```

Pure shear has zero trace and contributes positive kinetic energy. For a uniform expansion in three spatial dimensions the momentum has three equal diagonal components. In units of the square of one component, the first term gives `3` and the second subtracts `9 / 2`. The volume change therefore contributes negative kinetic energy. Conservation of their sum alone places no bound on the size of the two contributions.

The clock rate and the shift also enter together through their momenta. The time direction `t` squares to minus one, so the inverse metric gives the two parts opposite signs.

```python
harmonic_momentum = (lapse * lapse_momentum) * t + shift_momentum              # [] Vector+
kinetic_harmonic = -(lapse ** 3 / volume) * (
    harmonic_momentum & inverse_metric(harmonic_momentum)
)                                                                              # [] Scalar+
```

The remaining coordinate terms describe how the shift carries the fields across the grid and how the spatial divergence of `spacetime_volume * inverse_metric` drives the shift momentum. Together with the curvature density they give a Hamiltonian whose derivatives couple the geometry and all three momenta.

### Coupling a scalar field

The two directions of the coupling to matter are particularly simple for a real scalar field. A field of mass `mass` with spacetime slope `slope` has a kinetic term given by the pairing of the slope with itself through the inverse metric. The volume factor converts local densities to densities in the coordinates.

```python
matter_lagrangian = -0.5 * spacetime_volume * (
    (slope & inverse_metric(slope)) + (mass * scalar_field) ** 2
)                                                                              # [] Scalar+
```

For evolution on a slice, the momentum of the scalar field takes the place of its time derivative. For a spatial slope `spatial_slope` the gradient contribution to the Hamiltonian is positive, as is the momentum contribution.

```python
kinetic = 0.5 * (lapse / volume) * matter_momentum.squared()                    # [] Scalar+
gradient_energy = 0.5 * lapse * volume * (spatial_slope & inverse_metric(spatial_slope))  # [] Scalar+
```

The mass term and transport by the shift complete the free scalar Hamiltonian. Differentiating with respect to the matter variables advances the wave. Differentiating with respect to the geometry changes the gravitational momenta, even in a region where the wave is instantaneously at rest.

### Convergence of the local passes

The midpoint iteration starts every pass from the original state and adds half a time step times the rates at the current estimate. The original state therefore cancels when comparing two successive updates. A change of at most `error` in the fields and momenta at each site shifts the rates by at most `L * error` for some local factor `L`. The updated estimates then differ by at most `0.5 * time_step * L * error`.

When `0.5 * time_step * L` stays below one throughout the iteration, the error bound shrinks geometrically. Each rate involves only a bounded neighbourhood, so enlarging the domain leaves this contraction factor unchanged whenever field ranges, spacings and couplings admit a common local bound `L`. Refining the grid spacing, by contrast, can change `L` and the required step size.

Harmonic coordinates remove the need for a separate solve across space to set the lapse and shift. The light cone describes how disturbances propagate in the field equations. The bound on `L` describes how errors propagate from one estimate of the midpoint to the next.

A cubical test [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)] uses two spatial directions so the full derivative of a time step fits on a small grid. The three measurements [[code](../examples/relativity/dynamical_gravity/scenarios.py#L666)] use undamped evolution and a time step of `0.08` times the grid spacing in units where light speed is one.

| Measurement | Procedure | Domain |
| --- | --- | --- |
| Symplectic defect | Largest change in an entry of the canonical two-form pulled back through one step | `4 × 4` |
| Reversal error | Largest change in a state component after a step forward and a step back | `4 × 4`, `16 × 16`, `32 × 32` |
| Energy drift | Absolute change in the Hamiltonian relative to its initial magnitude over 400 steps | `16 × 16` |

<p align="center"><img src="https://media.numga.org/articles/symplectic_gravity_fp_convergence-3c612881.png" alt="Symplectic defect on a four-by-four grid and reversal errors on three grid sizes against midpoint pass count on the left. Relative energy drift over four hundred steps for six pass counts on the right." width="739" /></p>

*On the left the blue circles measure the symplectic defect. The other three curves measure reversal error as the side length increases at fixed spacing. On the right each curve uses a fixed pass count throughout the run. The twelve-pass solution serves as a numerical reference.*

The symplectic defect and the reversal error fall in pairs of passes. The largest improvements occur between one and two passes, three and four, and five and six. At six passes the symplectic defect is about `2e-7` and the reversal error about `1e-9`. By twelve to fourteen passes the errors approach double-precision roundoff. Growing the side length from four to thirty-two makes little difference to the reversal curves.

The energy measurement gives a different stopping criterion. One pass gives an unstable forward Euler step in this test. With two or three passes the energy drifts systematically. At four passes the remaining oscillation in energy is already close to that of the twelve-pass reference. Increasing the number of passes improves the solution of the midpoint equation while leaving the time step fixed.

A second test on the 600-cell [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] follows a modulated quadrupole wave on a three-sphere. Using sixty steps per reference period, the convergence sweep [[code](../examples/relativity/gravitational_waves/coframe_scenarios.py#L314)] records both the single-step reversal error and the largest change in the Hamiltonian over one period.

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_fp_convergence-9a7bdfb2.png" alt="On the three-sphere the reversal error drops in pairs of passes and reaches roundoff by twelve passes. The largest energy change over a period levels off at four passes." width="675" /></p>

*The reversal error on the left falls to about `6e-8` at four passes and `5e-16` at twelve. The energy change on the right settles near `5e-4` from four passes onwards.*

The separation between these two curves matters when choosing a step. Once extra passes cease to improve the energy history, a shorter time step tests the remaining error of the midpoint rule itself.

## Appendix: A compact fourth spatial dimension

A gravitational wave can carry momentum in a direction that a distant observer cannot resolve. One model adds a fourth spatial direction `w` to give `x+ y+ z+ w+ t-` and wraps it around a small circle. The trace coefficient in the kinetic energy changes from `1/2` to `1/3`. The coframe, connection and midpoint equations retain their form.

In the Kaluza–Klein description a step perpendicular to the circle can also change the coordinate `w`. The mixed components of the metric describe this coupling. To an observer in the three extended directions they appear as a vector potential [[reference](#ref-12)].

| Components of `metric` | Physical role in three macroscopic dimensions |
| --- | --- |
| Macroscopic block `(x, y, z)` | Spatial geometry and gravitational waves |
| Mixed components with `w` | Kaluza–Klein vector potential |
| Compact component along `w` | Local circumference of the compact circle |

A wave travelling along `x` and around the circle oscillates faster than a wave with the same momentum along `x` alone. Even at zero momentum along `x` it has a finite frequency. In the three extended directions the contribution from the compact direction plays the role of a rest mass.

A dispersion calculation [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)] measures the frequency from successive zero crossings of the stretch along `y`. The calculation compares its square with the sum of the squared wave numbers along `x` and `w`, each evaluated with the difference operator on the grid [[chapter](discrete_geometric_waves.md#compact-directions)].

Reversing the direction of travel around the circle changes the sign of the coupling to the vector potential and leaves the rest frequency unchanged. A standing wave combines equal contributions from both directions. The momenta around the circle cancel, yet the standing wave retains the same rest frequency.

### The spread of a wave packet

A standing wave around the circle slows the spread of a pulse along `x`. A pulse comparison [[code](../examples/relativity/dynamical_gravity/compact_scenarios.py#L21)] starts two weak pulses from an impulse in a narrow band along `x`, stretching rulers along `y` and shortening them along `z`. The first impulse is uniform around the circle, whereas the second varies as a cosine with one wavelength around it.

The squared rate of change of this shear and the squares of its spatial slopes give a measure of the strength of the wave. Averaging their sum around the circle gives a distribution along `x`. The strengths of the impulses are chosen to give the two pulses the same initial distribution.

<p align="center"><img src="https://media.numga.org/articles/kk_packet_width_fine-78cdf6db.png" alt="Width and fraction of the pulse near the centre, with and without a standing wave around the circle" width="563" /></p>

*Blue and green distinguish the uniform pulse and the standing wave. The dots give the widths predicted from linear dispersion. Red shows a stronger standing wave, with its width measured in coordinates (solid) and along the evolving rulers (dashed). The right panel gives the fraction of each pulse within 1.1 units of the centre.*

After six units of time the root mean square distance from the centre is `6.02` for the uniform pulse and `2.20` for the standing wave. Both widths agree with linear dispersion within one per cent. While the uniform pulse leaves the central band almost completely, about a third of the standing wave remains inside it. At larger amplitude the red standing wave still stays concentrated in the band even as its coordinate and ruler-measured widths begin to separate.

Because a packet spans a range of wave numbers along `x`, adding the same compact contribution to every squared frequency brings neighbouring frequencies closer together. Their relative phases change more slowly, so the packet spreads more slowly.

### A gravitational wave in its own potential well

A gravitational wave can change the circumference that sets its own rest frequency. In a collision of two packets [[code](../examples/relativity/dynamical_gravity/compact_scenarios.py#L90)] each packet carries a standing wave around the circle. The initial clock rate and circumference are estimated from the energy of the two packets. As they meet in the `x, y` plane the same coframe evolution follows the shear of the wave, the local clock rate and the stretch of the circle.

<p align="center"><img src="https://media.numga.org/articles/kk_geon_2d_collision-935f87e1.webp" alt="Two packets meet in the extended plane. Three panels show the compact wave and clock rate, stretch around the circle and mean shear." width="780" /></p>

*On the left the variance of the shear around each circle measures the strength of the compact wave, with brighter regions indicating larger variance and contours following the clock rate. The middle panel shows where the compact direction stretches in orange and contracts in blue, and the right panel shows the part of the shear that remains after averaging around the circle.*

Where the circle expands, a wave with one wavelength around it has a lower rest frequency. Where the local clocks run more slowly, that frequency is lower still as measured by a distant observer. A wave can then oscillate near the centre at a frequency too low to propagate far away.

In a staggered grid with a compact direction [[chapter](discrete_geometric_waves.md#compact-directions)], widening the circle in a prescribed region creates a mass well. When a gravitational wave maintains the well that confines it through its own gravity, the resulting self-bound configuration is a geon [[reference](#ref-12)].

A radial model [[code](../examples/relativity/dynamical_gravity/geon.py#L66)] solves for the shear, clock rate and circumference together. For a given shear at the centre, tuning the oscillation frequency until the wave decays with distance yields an oscillating wave with a stationary envelope.

Far from the wave the changes in the rulers and clocks fall off inversely with distance. The mass can be estimated from the stretching of the spatial rulers or from the slowing of the clocks. In a space with a compact circle both estimates also depend on how much the circle stretches [[reference](#ref-13)].

<p align="center"><img src="https://media.numga.org/articles/kk_geon_radial_family-9f4be7d9.png" alt="Mass along the family of radial profiles and the shear, clock rate and compact stretch at two central amplitudes" width="695" /></p>

*On the left, the two estimates of mass use spatial rulers and clocks respectively. Both include the change in circumference. On the right, solid and dashed lines give the radial profiles for the two marked values of the central shear, `0.35` and `0.72`.*

The estimates from spatial rulers and from clocks [[code](../examples/relativity/dynamical_gravity/compact_scenarios.py#L144)] agree within about two per cent across the family and reach a broad maximum near a central shear of `0.7`.

## References

1. <a id="ref-1"></a>[*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran, and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), [*A new form of the Kerr solution*](https://arxiv.org/pdf/gr-qc/9910099) (Chris Doran, *Physical Review D*, Vol. 61, 067503, 2000; `gr-qc/9910099`), and *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003).
2. <a id="ref-2"></a>[*Curvature Calculations with Spacetime Algebra*](https://davidhestenes.net/geocalc/pdf/Curv_cal.pdf) (David Hestenes, *International Journal of Theoretical Physics*, Vol. 25, pp. 581–588, 1986), and [*Gauge Theory Gravity with Geometric Calculus*](https://davidhestenes.net/geocalc/pdf/GTG.w.GC.FP.pdf) (David Hestenes, *Foundations of Physics*, Vol. 35, pp. 903–970, 2005).
3. <a id="ref-3"></a>[*Lorentz Invariance and the Gravitational Field*](https://doi.org/10.1063/1.1703702) (T. W. B. Kibble, *Journal of Mathematical Physics*, Vol. 2, pp. 212–221, 1961), and [*General relativity with spin and torsion: Foundations and prospects*](https://doi.org/10.1103/RevModPhys.48.393) (Friedrich W. Hehl, Paul von der Heyde, G. David Kerlick, and James M. Nester, *Reviews of Modern Physics*, Vol. 48, pp. 393–416, 1976).
4. <a id="ref-4"></a>*Teleparallel Gravity: An Introduction* (Ruben Aldrovandi and José Geraldo Pereira, Springer, 2013), [*The teleparallel equivalent of general relativity*](https://arxiv.org/pdf/1303.3897) (José W. Maluf, *Annalen der Physik*, Vol. 525, pp. 339–357, 2013; `arXiv:1303.3897`), [*Teleparallel Theories of Gravity: Illuminating a Fully Invariant Approach*](https://arxiv.org/pdf/1810.12932) (Martin Krššák, Robert J. van den Hoogen, José G. Pereira, Christian G. Böhmer, and Alan A. Coley, *Classical and Quantum Gravity*, Vol. 36, 183001, 2019; `arXiv:1810.12932`), and [*Teleparallel Gravity: From Theory to Cosmology*](https://arxiv.org/pdf/2106.13793) (Sebastian Bahamonde, Konstantinos F. Dialektopoulos, Celia Escamilla-Rivera, Gabriel Farrugia, Viktor Gakis, Martin Hendry, Manuel Hohmann, Jackson Levi Said, Jurgen Mifsud, and Eleonora Di Valentino, *Reports on Progress in Physics*, Vol. 86, 026901, 2023; `arXiv:2106.13793`).
5. <a id="ref-5"></a>[*Skylight: a new code for general-relativistic ray-tracing and radiative transfer in arbitrary spacetimes*](https://arxiv.org/pdf/2206.06429) (Joaquín Pelle, Oscar Reula, Federico Carrasco, and Carlos Bederian, *Monthly Notices of the Royal Astronomical Society*, Vol. 515, pp. 1316–1327, 2022; `arXiv:2206.06429`), and [*Polarized Image of Equatorial Emission in the Kerr Geometry*](https://arxiv.org/pdf/2105.09440) (Zachary Gelles, Elizabeth Himwich, Michael D. Johnson, and Daniel C. M. Palumbo, *Physical Review D*, Vol. 104, 044060, 2021; `arXiv:2105.09440`).
6. <a id="ref-6"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024), and [*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; `arXiv:1101.4542`).
7. <a id="ref-7"></a>[*The Dynamics of General Relativity*](https://arxiv.org/pdf/gr-qc/0405109) (Richard Arnowitt, Stanley Deser, and Charles W. Misner, in *Gravitation: An Introduction to Current Research*, L. Witten, ed., Wiley, 1962; `gr-qc/0405109`), *Quantized Gravitational Field* (Julian Schwinger, *Physical Review*, Vol. 130, pp. 1253–1258, 1963), *Quantum Theory of Gravity. I. The Canonical Theory* (Bryce S. DeWitt, *Physical Review*, Vol. 160, pp. 1113–1148, 1967), and *Canonical Vierbein Form of General Relativity* (S. Deser and C. J. Isham, *Physical Review D*, Vol. 14, pp. 2505–2510, 1976).
8. <a id="ref-8"></a>[*Numerical Relativity Using a Generalized Harmonic Decomposition*](https://arxiv.org/pdf/gr-qc/0407110) (Frans Pretorius, *Classical and Quantum Gravity*, Vol. 22, pp. 425–452, 2005; `gr-qc/0407110`).
9. <a id="ref-9"></a>*General relativity without coordinates* (Tullio Regge, *Il Nuovo Cimento*, Vol. 19, pp. 558–571, 1961), and [*Improved and Perfect Actions in Discrete Gravity*](https://arxiv.org/pdf/0907.4323) (Benjamin Bahr and Bianca Dittrich, *Physical Review D*, Vol. 80, 124030, 2009; `arXiv:0907.4323`).
10. <a id="ref-10"></a>[*Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations*](https://doi.org/10.1007/3-540-30666-8) (Ernst Hairer, Christian Lubich, and Gerhard Wanner, 2nd ed., Springer, 2006).
11. <a id="ref-11"></a>[*A Non-Linear Field Theory*](https://doi.org/10.1098/rspa.1961.0018) (T. H. R. Skyrme, *Proceedings of the Royal Society of London A*, Vol. 260, pp. 127–138, 1961), [*A unified field theory of mesons and baryons*](https://doi.org/10.1016/0029-5582(62)90775-7) (T. H. R. Skyrme, *Nuclear Physics*, Vol. 31, pp. 556–569, 1962), and [*Gravitating skyrmions*](https://doi.org/10.1016/0370-2693(92)91069-L) (Piotr Bizoń and Tadeusz Chmaj, *Physics Letters B*, Vol. 297, pp. 55–62, 1992).
12. <a id="ref-12"></a>[*Zum Unitätsproblem der Physik*](https://arxiv.org/pdf/1803.08616) (Theodor Kaluza, *Sitzungsberichte der Preußischen Akademie der Wissenschaften*, pp. 966–972, 1921; English translation in *International Journal of Modern Physics D*, Vol. 27, 1870001, 2018; `arXiv:1803.08616`), *Quantentheorie und fünfdimensionale Relativitätstheorie* (Oskar Klein, *Zeitschrift für Physik*, Vol. 37, pp. 895–906, 1926), *Klein–Gordon Geon* (David J. Kaup, *Physical Review*, Vol. 172, pp. 1331–1342, 1968), and [*Dynamical Boson Stars*](https://arxiv.org/pdf/1202.5809) (Steven L. Liebling and Carlos Palenzuela, *Living Reviews in Relativity*, Vol. 26, 1, 2023; `arXiv:1202.5809`).
13. <a id="ref-13"></a>[*Phases of Kaluza-Klein Black Holes: A Brief Review*](https://arxiv.org/pdf/hep-th/0503020) (Troels Harmark and Niels A. Obers, `hep-th/0503020`, 2005).
