# Coframe gravity

This document presents a coframe formulation of general relativity in geometric algebra and a local iterative algorithm for evolving spacetime geometry. A linear coframe relates coordinate steps to the readings of local rulers and clocks. Its first derivatives determine how a local frame turns along a path, and up to a boundary term the Einstein action is quadratic in those same derivatives.

In nonlinear gravity, the kinetic energy of a deformation depends on the geometry itself, so applying the symplectic midpoint rule produces coupled implicit equations across space within each step. The coupled midpoint step can be solved iteratively through local, parallel updates between neighbours.

## Introduction

Two identical clocks at the foot and the top of a tower run at slightly different rates. If the lower clock sends a flash of light up the tower on every tick, the upper clock measures slightly more than one tick between successive flashes.

A single linear map can give both the reading of a local clock for a step in time and the readings of local rulers for a step in space. In the tower this map varies with height, whereas in a passing gravitational wave it varies in time as well.

Given this map around a spinning black hole, the path and polarization of a light ray can be traced from an accretion disk to a distant observer. For two masses orbiting one another, the map itself must evolve, because each mass moves through a geometry that both continually reshape.

## Rulers, clocks and the coframe

A ***coframe*** is a linear map at each event. Applied to a coordinate displacement `step`, it returns the corresponding displacement `local_step` measured by local orthonormal rulers and clocks. An observer can then read elapsed proper time and spatial distance directly in that local frame.

In spacetime geometric algebra `x+ y+ z+ t-`, the spatial directions square to plus one and the time direction squares to minus one. The squared interval is therefore the squared distance minus the squared elapsed time, in units where the speed of light is one.

The local Lorentzian duality map [[chapter](complementarity.md)] assigns a measuring plane to each displacement. In this representation, a displacement is an intrinsic antivector [[chapter](orientation.md)] and its measuring plane is an extrinsic vector. Their regressive product [[chapter](regressive_product.md)] gives the squared interval.

```python
local_step = coframe(step)                                      # [] Antivector-
interval_squared = local_step.dual_inverse() & local_step       # [] Scalar+
```

The same interval can be evaluated directly in coordinates. The adjugate [[chapter](adjugate.md)] of the coframe pulls a local measuring plane back to the coordinate space in which `step` is given. Applying the coframe on the way out and its adjugate on the way back produces the spacetime metric.

```python
metric = coframe.adjugate()(coframe.dual_inverse())             # [] Vector+ <- Antivector-
interval_squared = metric(step) & step                          # [] Scalar+
```

The metric pairs any two coordinate displacements by mapping both through the coframe and pairing the results locally. Because the local pairing is symmetric, exchanging the two displacements leaves the reading unchanged, and rotating or boosting the local frame preserves every interval.

Even a left-handed frame and a right-handed frame produce the same metric. Reversing one local ruler while holding the coordinates and clock fixed flips the sign of one component of each displacement. Because that component enters every squared length twice and an oriented volume once, every interval stays unchanged while the sign of `coframe.det()` reverses.

Passing from the coframe to the metric is therefore lossless for calculations such as intervals, geodesics and vacuum curvature, where the local frame cancels out. For quantities sensitive to handedness, such as oriented volumes, topological charges, electromagnetic duality and chiral couplings, the metric discards orientation information that cannot be recovered [[chapter](representations.md#the-coframe-and-the-metric)]. Complete knowledge of the metric fixes the unsigned volume of a coordinate cell while leaving its orientation undetermined. Evolving the Dirac equation across curved spacetime requires the local frame and its rotations directly.

## Neighbour mismatch and the connection

The spatial and temporal variation of a coframe can be measured around a small loop. Two heights on the tower and two instants of coordinate time, for example, form a small rectangle in spacetime. Tracing its boundary takes one coordinate time step forward at the top and the same step backward at the bottom. Although the coordinate times cancel, the forward interval on the upper clock is longer than the backward interval on the lower one.

The exterior derivative measures this mismatch per unit area for every ruler and clock. The construction parallels electromagnetism, where the exterior derivative of a potential gives the electromagnetic field. Here each local measuring plane pulled back by `coframe.adjugate()` plays the role of a potential.

For each local measuring plane, the exterior derivative gives a bivector measuring the mismatch around coordinate rectangles. The inverse coframe `frame` converts local displacements back to coordinate steps, and its adjugate maps a coordinate plane to the corresponding local measuring plane. Both the input and the output of `field` therefore refer to coordinates.

```python
frame = coframe.inverse()                                         # [] Antivector- <- Antivector-
field = (gradient ^ coframe.adjugate())(frame.adjugate())         # [] Bivector+ <- Vector+
```

Comparing the four displacements around the rectangle requires expressing them in one common frame. An infinitesimal Lorentz rotation and boost along each edge compensate for the mismatch. Requiring the displacements to close to first order in the area for every rectangle fixes those generators uniquely. The map sending coordinate steps to their generating bivectors is the Levi-Civita connection.

That connection follows algebraically from `field` and `metric`. Even in flat space, a set of rulers turning from place to place has a nonzero coframe mismatch and needs a connection to compare readings across neighbours. Carrying a direction around a small closed loop in flat space returns it unchanged, whereas a residual turn after the circuit measures spacetime curvature.

In the Einstein action of general relativity, integration by parts separates a boundary divergence and leaves two quadratic contractions of the connection in the interior [[appendix](#appendix-the-gravitational-action)]. As in electromagnetism, an action built solely from first derivatives of the coframe yields second-order field equations and supplies the spatial curvature energy needed when evolving geometry from slice to slice.

## Light around a spinning black hole

The Levi-Civita connection determines both the path of a light ray and the parallel transport of its polarization. In a ray tracer for the Kerr geometry [[notebook](../examples/relativity/kerr/kerr_coframe.ipynb)], the inverse coframe maps the ray's local heading to a coordinate tangent. Evaluating the connection on that tangent gives a bivector that turns the heading and the two transverse polarization directions together in the local frame.

A rotating linear polarizer makes this transport visible [[reference](#ref-5)]. A comparison of three formulations [[notebook](../examples/relativity/kerr/kerr_comparison.ipynb)] traces the same rays using metric gravity, coframe gravity and gauge theory gravity. All three yield identical lensed images and frequency shifts, and as the polarizer rotates, the dark extinction bands sweep across all three images in lockstep.

<p align="center"><img src="https://media.numga.org/articles/kerr_coframe_polarizer-de310ca3.webp" alt="Polarized accretion disk around a spinning black hole viewed through a rotating linear analyzer, traced directly from the coframe connection" width="320" /></p>

*Light from the far side of the accretion disk reaches the observer above and below the black hole. Each part of the image darkens as the transmission axis of the polarizer turns perpendicular to the polarization of the arriving light.*

The physical effect of parallel transport can be isolated by tracing the same rays a second time while omitting the polarization rotation. The connection still bends the heading along each ray, whereas the two transverse screen components stay fixed in the chosen local frame.

<p align="center"><img src="https://media.numga.org/articles/kerr_comparison_weitzenbock-e78b53f6.webp" alt="Two side-by-side views of the spinning black hole accretion disk through a rotating polarizer, comparing coframe connection transport on the left against unrotated local-frame transport on the right, showing visibly shifted dark extinction bands" width="420" /></p>

*With parallel transport on the left and fixed local screen components on the right, the outlines of the two images agree. The dark bands fall visibly out of step across the inner disk and the lensed ring.*

## Moving masses and causal clocks

Tracing light around a black hole starts from a known spacetime coframe. Following two orbiting masses requires advancing the coframe itself forward in time. Whether a simulation can track that motion depends directly on how coordinates advance from one slice to the next.

On each spatial slice, the spatial coframe measures distances between neighbouring points, while two additional quantities link successive slices. The ***lapse*** gives the proper time elapsed along the normal to the slice per unit of coordinate time. The ***shift*** gives the rate at which the coordinate grid drifts along the slice relative to that normal.

The slowing of clocks near a moving mass provides a clear test of the coordinate choice. In coordinates suited to moving sources, clocks ahead of the mass slow down as it approaches and clocks behind it speed up again as it passes.

Locking the lapse locally to the spatial volume works for weak transverse gravitational waves in vacuum, because a transverse wave shears space without changing volume to first order. With moving matter, however, that frozen prescription leaves the initial pattern of slow clocks pinned to the grid instead of moving with the source.

In harmonic coordinates, the coordinate functions themselves obey wave equations [[reference](#ref-8)]. Including that harmonic condition directly inside the gravitational action gives the lapse and shift their own conjugate momenta and evolution equations. Changes in clock rate and coordinate drift then propagate along the same light cones as changes in the spatial rulers. The slow-clock well therefore follows a moving mass causally. Because no elliptic solve across the entire domain is needed at each step, every time derivative can be evaluated locally.

Choosing the orientation of the local rulers on each slice is a separate convention from the coordinate gauge. These dynamical calculations keep the spatial coframe symmetric with positive stretches along its principal directions, aligning local handedness with the coordinates and supplying the orientation left undetermined by the metric [[section](#rulers-clocks-and-the-coframe)]. Combined with a forward-pointing clock (`lapse > 0`), those positive principal stretches keep `coframe.det()` positive.

## Local symplectic stepping

The spatial coframe, lapse and shift each pair with a conjugate momentum, and one Hamiltonian [[appendix](#appendix-the-gravitational-hamiltonian)] governs all three pairs. Differentiating that Hamiltonian with respect to a momentum gives the rate of change of its field, while differentiating with respect to a field gives the negative rate of change of its momentum. The complementary regressive pairing [[chapter](complementarity.md)] between each field and its momentum supplies those rates directly without an extra metric conversion.

For an electromagnetic wave in vacuum, the Hamiltonian separates into one term depending only on the fields and another depending only on their momenta. An explicit leapfrog [[chapter](discrete_geometric_waves.md#explicit-leapfrog)] can therefore advance fields and momenta in alternation.

In nonlinear gravity, that separation breaks down because even the kinetic energy of a deformation depends on the geometry being deformed. At a fixed shear momentum in the local frame, for example, changing the volume of a cell changes its kinetic energy. Both field rates and momentum rates therefore depend simultaneously on both fields and momenta. Holding one fixed while stepping the other in an explicit alternating update no longer acts as a shear of phase space, so it fails to preserve phase-space area.

The implicit midpoint rule handles coupled Hamiltonians by evaluating all rates at the common midpoint halfway between the initial state and the final state. Because the final state is unknown at the start of a step, the algorithm computes this common midpoint iteratively using only local neighbourhood evaluations.

At the start of a step, the midpoint estimate `mid_state` (holding the spatial coframe, lapse, shift and all three conjugate momenta) is initialized to the original state. Each pass evaluates the rates of all fields and momenta from the full current `mid_state`, then updates every field and momentum by stepping half a time step from its original value. For the spatial coframe and its conjugate momentum, for example, one local pass reads as follows.

```python
coframe_rate, momentum_rate, *_ = rates(mid_state)               # [V] Antivector- <- Antivector-, [V] Vector+ <- Vector+
mid_coframe = coframe + 0.5 * time_step * coframe_rate           # [V] Antivector- <- Antivector-
mid_momentum = momentum + 0.5 * time_step * momentum_rate        # [V] Vector+ <- Vector+
```

The remaining unpacked rates update the lapse, shift and their conjugate momenta in the same way. Every pass anchors its half-step update to the fixed original state rather than accumulating increments on top of the previous estimate. Once the passes finish, doubling the displacement from the original state to the converged midpoint completes the full time step.

```python
next_coframe = 2 * mid_coframe - coframe                         # [V] Antivector- <- Antivector-
next_momentum = 2 * mid_momentum - momentum                      # [V] Vector+ <- Vector+
```

Because harmonic coordinates remove domain-wide elliptic solves, every rate at a site depends only on fields in its immediate neighbourhood. On a cubical grid those local rates use edge differences, and on a simplicial topology they use simplex gradients [[chapter](ddga.md)] across incident tetrahedra. Every site therefore evaluates its rates and updates its midpoint estimate in parallel during each pass, while successive passes carry coupled corrections across neighbours without assembling or inverting a global matrix.

For any Hamiltonian system, the exact implicit midpoint rule is second-order accurate, reversible in time and symplectic [[reference](#ref-10)]. For a single coordinate and its conjugate momentum, symplecticity means that each step preserves signed area in their phase plane. With many coupled field–momentum pairs across space, two small variations of the state span a small parallelogram in every pair's plane. Symplecticity then means that the sum of those signed areas, known as the symplectic pairing, stays preserved from step to step.

In numerical tests on both cubical grids and a triangulated three-sphere, this local parallel iteration converges rapidly to the midpoint solution [[appendix](#appendix-convergence-of-the-local-passes)].

## Gravitational waves and coupled matter

A gravitational wave alters the relative lengths of rulers along transverse directions. To first order, stretching along one direction balances contraction along another, leaving local volume unchanged. Where two waves overlap, the change in local volume directly exposes the nonlinear response of Einstein's equations.

In a periodic three-dimensional space [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)], two polarizations of tidal shear travel through one another under the local midpoint stepper. The single evolving coframe supplies both the shear and the curved volume distortion at every cell.

<p align="center"><img src="https://media.numga.org/articles/symplectic_gravity_waves_3d-5ebc69f5.webp" alt="Three orthogonal slices through a three-dimensional periodic space showing colliding nonlinear gravitational waves and the curved volume distortion they generate" width="552" /></p>

*Three perpendicular sections through the collision show the tidal shear in the top row and the nonlinear change in local volume in the bottom row.*

The same local coframe evolution runs on curved simplicial topologies without a boundary. On a three-sphere tiled by six hundred tetrahedra, a standing quadrupole wave [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] stretches the sphere along one pair of directions while squeezing it along another. At small amplitude, the stretch closely follows linearized Regge calculus built from edge lengths, whereas at finite amplitude the mean clock rate and overall scale of the three-sphere oscillate as well.

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_inside-2d60ece3.webp" alt="Interior view of a curved 600-cell three-sphere showing three spring-bound tetrahedral crystals responding to a nonlinear standing gravitational wave inside swaying Hopf guardrail rings" width="400" /></p>

*Three tetrahedral crystals respond to the tidal stretch inside the three-sphere. The springs are soft on the left and stiff on the right, while the middle crystal is tuned to the frequency of the wave.*

Changing the balance between uniform dust density and a positive cosmological constant sets the same closed three-sphere into global contraction or expansion while a quadrupole wave continues to propagate across it [[appendix](#appendix-closed-universe-cosmology)]. Extending the spatial coframe with a wrapped fourth spatial direction likewise lets waves carrying momentum around the compact circle behave as massive waves in the three extended directions [[appendix](#appendix-a-compact-fourth-spatial-dimension)].

### Matter in motion

A moving source couples to the evolving geometry in both directions through one shared Hamiltonian. Because matter energy depends on local rulers and clock rates, changing the coframe steers the motion of the matter. Differentiating that same energy with respect to the coframe supplies the gravitational source driving the momenta of the geometry [[appendix](#appendix-coupling-a-scalar-field)].

In a three-dimensional simulation of two gravitating baryons [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)], the pion field is a unit rotor in three internal directions `a+ d+ e+` orthogonal to spacetime. Each baryon is a topological winding of this field, a Skyrmion stabilized against collapse by the Skyrme energy [[chapter](standard_model.md#nuclei-and-atoms)]. Matter and geometry advance together under local midpoint passes.

<p align="center"><img src="https://media.numga.org/articles/dynamical_gravity_deuteron_wave-759de988.webp" alt="Side-by-side animation of two self-gravitating three-dimensional Skyrmions orbiting inside a curved coordinate grid and fusing into a toroidal baryon-two state on the left, beside the equatorial gravitational potential well and outgoing spiral quadrupole gravitational waves on the right" width="688" /></p>

*Two windings of the same sign spiral together and fuse into a ring of baryon number two. Colour shows the internal orientation of the pion field, while bent grid lines and background stars trace light through the optical metric [[appendix](#appendix-tracing-light-through-the-optical-metric)]. The equatorial section on the right follows the orbiting gravitational well and outgoing spiral waves.*

Reversing the winding of one baryon turns it into an antibaryon. Because the pair carries zero net topological winding, the two fields unwind on contact.

<p align="center"><img src="https://media.numga.org/articles/dynamical_gravity_annihilation-11e54ea2.webp" alt="Side-by-side animation of a self-gravitating Skyrmion and anti-Skyrmion spiraling together and annihilating into outgoing chiral and gravitational radiation on the left, while the equatorial gravitational potential well relaxes and radiates outward on the right" width="688" /></p>

*The baryon and antibaryon annihilate into an expanding shell of pion radiation and outgoing gravitational waves. As the matter disperses, the clocks near the centre speed back up to their empty-space rate.*

## Conclusion

Geometric algebra and extensors provide a unified first-order formulation of general relativity and its two-way interaction with matter. A linear coframe relates coordinate steps to local rulers and clocks while preserving the frame orientation that the metric discards. Its first derivatives determine the Levi-Civita connection governing both light polarization transport and the quadratic Einstein action. Differentiating one shared Hamiltonian then couples geometry and matter in both directions.

The full nonlinear Einstein equations admit a practical symplectic integrator built entirely from local, parallel updates. Evaluating coupled rates from neighbouring cells allows one iterative midpoint step to advance nonlinear gravitational waves and interacting matter without domain-wide solves.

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
- [The direction of mass](direction_of_mass.md): fermion binding from spatial variation of a mass direction.
- [The Standard Model](standard_model.md): matter and its internal gauge fields.
- [Matter waves and gauge fields](matter_waves_and_gauge_fields.md): coupled two-way numerical evolution of matter waves and gauge fields.

## Appendix: the gravitational action

The Einstein–Hilbert action of general relativity can be evaluated directly from the first derivatives of the coframe. Curvature contains both a derivative of the connection and products of the connection with itself. Integration by parts moves that derivative onto the factors contracting the curvature, whose own derivatives express algebraically in terms of the connection. Separating the resulting boundary divergence leaves two quadratic contractions of the connection in the interior [[reference](#ref-4)].

In a coframe calculation [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)], `field` maps a coordinate plane to a bivector. Composing it with `metric` supplies a displacement argument, and the Levi-Civita connection combines this map with the cyclic permutations exchanging the displacement with the two arguments of the bivector.

```python
metric_field = field(metric(Antivector))                                      # [] Bivector+ <- Antivector-
connection = 0.5 * (
    metric_field + (Vector ^ (metric_field & Antivector)).trace(..., ..., Antivector)
)                                                                             # [] Bivector+ <- Antivector-
```

Evaluating `connection` on a displacement returns a generating plane of rotation or boost. Pairing that plane with a second displacement and applying `inverse_metric` (the inverse of `metric`) gives `connection_step`, the transport change of the second displacement along the first.

```python
connection_step = inverse_metric(connection & Antivector)                     # [] Antivector- <- (Antivector-, Antivector-)
connection_trace = connection_step.trace(..., Antivector)                     # [] Scalar+ <- Antivector-
raised_connection = connection_step(Antivector, inverse_metric(Vector))       # [] Antivector- <- (Antivector-, Vector+)
```

One quadratic contraction pairs two copies of `connection_trace` through `inverse_metric`, while the other pairs two copies of `connection_step` before tracing. When splitting spacetime into spatial slices for Hamiltonian evolution, temporal derivatives become the canonical momenta while the Lorentzian slice coframe combines the spatial rulers with the lapse along time. Its spatial derivatives then evaluate this same quadratic contraction, including the lapse-gradient terms [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)]. With `spacetime_volume` denoting the positive determinant of the slice coframe, the resulting curvature density reads as follows.

```python
curvature = -0.5 * spacetime_volume * (
    (connection_trace(inverse_metric) * connection_trace).trace()
    + connection_step(Antivector, raised_connection).trace(Antivector, ..., Vector).trace()
)                                                                             # [] Scalar+
```

On a cubical grid, the calculation evaluates this curvature density once with forward differences and once with backward differences and averages the two [[appendix](#appendix-checkerboard-modes-on-a-cubical-grid)]. On a three-sphere, the simplicial exterior derivative includes the background curl of the reference frame, yielding scalar curvature six in every tetrahedron for the unit round sphere.

Factoring the spacetime metric through a coframe parallels factoring the Klein–Gordon wave operator into the first-order Dirac equation. Both factorizations make local Lorentz rotations explicit, and in a curved-spacetime Dirac equation [[chapter](phase_and_rotation.md#a-spacetime-phase-plane)] the local spacetime rotations commute with internal gauge rotations [[chapter](standard_model.md#the-joined-fourteen-dimensional-algebra)].

## Appendix: tracing light through the optical metric

Light bending makes the evolving geometry around a binary visible even in empty space. The binary animations [[section](#matter-in-motion)] trace rays through one spatial slice at a time, holding the geometry fixed during each frame. Each frame builds the optical metric from the spatial metric and lapse while omitting coordinate shift.

A wave front is represented locally by a spatial plane `wave_plane`. The inverse optical metric converts that plane into a ray velocity, and pairing the two gives twice the ray Hamiltonian.

```python
inverse_optical_metric = (lapse ** 2) * inverse_metric              # [] Antivector- <- Vector+
ray_velocity = inverse_optical_metric(wave_plane)                   # [] Antivector-
ray_energy = 0.5 * (wave_plane & ray_velocity)                      # [] Scalar+
```

The spatial block of `inverse_metric` records the geometry of local rulers while `lapse` converts local proper time into coordinate time, bending each ray wherever either varies. Intersections with a coordinate grid and a distant starfield make that bending visible in each frame. By contrast, the Kerr calculation [[notebook](../examples/relativity/kerr/kerr_coframe.ipynb)] uses the full spacetime connection to transport both ray heading and linear polarization.

## Appendix: the gravitational Hamiltonian

The spatial coframe and its conjugate momentum describe how local rulers stretch and shear as spacetime evolves. In the canonical formulation [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)], the conjugate momentum acts on spatial planes. Composing it with `coframe.adjugate()` expresses it in the local orthonormal frame, and taking the symmetric part retains changes of shape and volume.

```python
frame_momentum = coframe_momentum(coframe.adjugate())                                          # [] Vector+ <- Vector+
sym_momentum = 0.5 * (frame_momentum + frame_momentum.adjugate()(Vector.dual()).dual_inverse())  # [] Vector+ <- Vector+
```

In harmonic coordinates, the momentum of the lapse contributes equally along every spatial direction. Adding that contribution through the spatial identity map `space_identity` gives `shifted_momentum`, where `volume` is the spatial volume factor and `dimension` counts spatial directions.

```python
shifted_momentum = sym_momentum + (lapse * lapse_momentum) * space_identity     # [] Vector+ <- Vector+
kinetic_metric = 0.5 * (lapse / volume) * (
    shifted_momentum(shifted_momentum).trace()
    - shifted_momentum.trace() ** 2 / (dimension - 1)
)                                                                               # [] Scalar+
```

Pure traceless shear contributes positive kinetic energy. For a uniform expansion in three spatial dimensions, all three diagonal components are equal, so in units of one squared component the first term gives `3` and the second subtracts `9 / 2`. Volume changes therefore carry negative kinetic energy, so conservation of the total Hamiltonian alone places no separate bound on shear versus volume expansion.

The lapse and shift momenta also enter together through the harmonic gauge kinetic term. Because the time direction `t` squares to minus one, the inverse metric assigns those two parts opposite signs. With the overall minus sign in `kinetic_harmonic`, the lapse-momentum contribution enters positively while the shift-momentum contribution enters negatively.

```python
harmonic_momentum = (lapse * lapse_momentum) * t + shift_momentum               # [] Vector+
kinetic_harmonic = -(lapse ** 3 / volume) * (
    harmonic_momentum & inverse_metric(harmonic_momentum)
)                                                                               # [] Scalar+
```

Advection of the fields by the shift and the spatial divergence of `spacetime_volume * inverse_metric` paired with the shift momentum complete the gravitational Hamiltonian alongside the spatial curvature density. Differentiating this single Hamiltonian couples the spatial coframe, lapse, shift and all three conjugate momenta.

In canonical general relativity, initial data on a spatial slice must also satisfy the Hamiltonian and momentum constraints obtained by varying the gravitational Hamiltonian with respect to the lapse and shift. Under harmonic coordinates, the unconstrained Hamiltonian equations propagate those constraints along the light cones in the continuum, while discrete evolutions monitor the constraint residual directly [[code](../examples/relativity/dynamical_gravity/core.py#L553)].

On a cubical grid with all fields at vertices, matching forward and backward differences across the curvature and harmonic gauge terms gives alternating neighbour values a conservative response [[appendix](#appendix-checkerboard-modes-on-a-cubical-grid)].

## Appendix: checkerboard modes on a cubical grid

On a cubical grid where every field sits at the vertices, the shortest variation alternates in sign from each vertex to its neighbours. At any site in such a checkerboard (or Nyquist) pattern, the two opposite neighbours along an axis have identical values. A centred difference subtracts those two equal values and returns zero, so an energy built from centred differences alone assigns this pattern zero energy.

Evaluating the quadratic curvature density once with forward one-cell differences and once with backward one-cell differences gives a nonzero result on alternating transverse variations while treating both directions symmetrically. At each vertex, the curvature density is quadratic in the first differences of the coframe, so averaging the two evaluations cancels the cross term between their centred mean and their half-difference. The average therefore keeps the curvature energy of the centred difference alongside that of the half-difference. Purely longitudinal alternations of ruler length still give zero curvature density. When longitudinal rulers alternate in length along one axis while transverse rulers and the clock rate stay uniform, for example, the coframe varies solely along that axis. Wedging that direction with the axis itself gives zero, so the spatial exterior difference of the coframe vanishes.

Harmonic coordinates remain sensitive to that longitudinal alternation through the spatial divergence of `spacetime_volume * inverse_metric`. Stretching a ruler along one axis scales the volume by that factor and divides the inverse metric along that axis by its square. Their product therefore varies inversely with the stretch.

In the gravitational Hamiltonian, the harmonic kinetic term is negative and quadratic in the shift momentum, while the flux term pairs it linearly with `div_flux` [[code](../examples/relativity/dynamical_gravity/core.py#L282-L304)]. Here `div_flux` averages the forward and backward spatial divergences `div_fwd` and `div_bwd` of `spacetime_volume * inverse_metric`. At zero shift, completing the square in the shift momentum combines the linear factor `lapse / volume` with the negative quadratic factor `lapse ** 3 / volume`. That yields a positive potential equal to one quarter of `metric(div_flux) & div_flux` divided by `spacetime_volume`. On an alternating pattern, however, `div_fwd` and `div_bwd` are equal and opposite, so their average `div_flux` vanishes just as a centred difference does.

Matching the completed-square harmonic potential to the averaged curvature uses the mean of the squared magnitudes of `div_fwd` and `div_bwd` rather than the square of their mean. By the parallelogram identity, the mean of two squares equals the square of their mean plus one quarter of the square of their difference. Combining that quarter with the quarter from completing the square fixes the coefficient on the squared difference of `div_fwd` and `div_bwd` at one sixteenth (`0.0625`).

```python
div_diff = div_fwd - div_bwd                                            # [V] Antivector-
nyquist = (0.0625 / spacetime_volume) * (metric(div_diff) & div_diff)   # [V] Scalar+
```

Adding `nyquist` directly to the Hamiltonian restores the mean of the forward and backward squared divergences and contributes a positive conservative energy to alternating flux variations without dissipation. In numerical tests of resolved non-collapsing mergers, including three-dimensional baryon binaries, evolutions with this matched Hamiltonian remain stable with gravitational grid filtering set to zero.

Separate dissipative terms serve distinct roles in stronger fields or sharper bursts. Damping applied to the lapse and shift momenta [[code](../examples/relativity/dynamical_gravity/skyrme_gpu.py#L1180-L1182)] suppresses late-time harmonic gauge drift while acting exclusively on the gauge sector. Optional sixth-order filtering [[code](../examples/relativity/dynamical_gravity/core.py#L351)] acts separately to attenuate residual short-wavelength ripples after violent matter bursts.

## Appendix: coupling a scalar field

The two-way coupling between gravity and matter is transparent for a real scalar field. For a `scalar_field` with `mass` and spacetime gradient `slope`, the Lagrangian density combines the pairing of `slope` through `inverse_metric` with the squared mass term. Multiplying by `spacetime_volume` converts local densities into coordinate densities.

```python
matter_lagrangian = -0.5 * spacetime_volume * (
    (slope & inverse_metric(slope)) + (mass * scalar_field) ** 2
)                                                                               # [] Scalar+
```

On a spatial slice, the conjugate matter momentum replaces the time derivative. For a spatial gradient `spatial_slope`, both the momentum kinetic term and the spatial gradient term enter the Hamiltonian positively.

```python
kinetic = 0.5 * (lapse / volume) * matter_momentum.squared()                    # [] Scalar+
gradient_energy = 0.5 * lapse * volume * (spatial_slope & inverse_metric(spatial_slope))  # [] Scalar+
```

Adding the mass energy and shift advection completes the free scalar Hamiltonian. Differentiating with respect to the scalar field and its momentum advances the wave, while differentiating the same energy with respect to the coframe and lapse drives the gravitational momenta. Even where the wave is momentarily at rest with zero momentum, the spatial gradient energy and mass energy still depend on the coframe and lapse and therefore continue to source gravity.

## Appendix: convergence of the local passes

Because each midpoint pass starts from the original state and adds half a time step times the rates at the current estimate, the original state cancels when comparing two consecutive estimates. With a local Lipschitz factor `L`, shifting the fields and momenta at each site by at most `error` changes the rates by at most `L * error`. Consecutive midpoint estimates therefore differ by at most `0.5 * time_step * L * error`.

Whenever `0.5 * time_step * L` stays strictly below one across the iteration, the midpoint error contracts geometrically with each pass. Because harmonic coordinates eliminate domain-wide elliptic solves, each rate reads only a bounded neighbourhood. Enlarging the domain at fixed grid spacing therefore leaves this contraction factor unchanged whenever field amplitudes, spacings and couplings share a common local bound `L`. Refining the grid spacing, by contrast, increases `L` and tightens the required step size. Light cones govern how physical disturbances propagate in the field equations, whereas `L` governs how iteration residuals contract from pass to pass.

On the first pass, starting from the original state gives a forward Euler step. A second pass evaluates rates at that predicted midpoint and gives the explicit midpoint rule. Only at convergence does the midpoint used for the rates coincide with the midpoint of the full step, where exact time reversibility and exact preservation of the symplectic pairing hold. Stopping after a finite number of passes leaves a measurable defect in both.

A cubical test [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)] uses two spatial dimensions so the full Jacobian of one time step fits on a small grid. Three undamped measurements [[code](../examples/relativity/dynamical_gravity/scenarios.py#L679)] run at a time step of `0.08` times the grid spacing in units where the speed of light is one.

| Measurement | Procedure | Domain |
| --- | --- | --- |
| Symplectic defect | Largest entry change in the canonical two-form pulled back through one step | `4 × 4` |
| Reversal error | Largest state component change after one step forward and one step back | `4 × 4`, `16 × 16`, `32 × 32` |
| Energy drift | Absolute change in the Hamiltonian relative to its initial magnitude over 400 steps | `16 × 16` |

<p align="center"><img src="https://media.numga.org/articles/symplectic_gravity_fp_convergence-3c612881.png" alt="Symplectic defect on a four-by-four grid and reversal errors on three grid sizes against midpoint pass count on the left. Relative energy drift over four hundred steps for six pass counts on the right." width="739" /></p>

*On the left, blue circles measure the symplectic defect while the other three curves measure single-step reversal error as side length grows at fixed spacing. On the right, each curve uses a fixed pass count across 400 steps, with the twelve-pass run serving as a numerical reference.*

Both the symplectic defect and the reversal error fall in pairs of passes, with the sharpest drops between one and two, three and four, and five and six passes. At six passes, the symplectic defect reaches about `2e-7` and the reversal error reaches about `1e-9`. By twelve to fourteen passes, both approach double-precision roundoff. Enlarging the grid side length from four to thirty-two at fixed spacing keeps the same convergence rate across all three sizes, with the `16 × 16` and `32 × 32` reversal curves coinciding.

The long-time energy drift sets a practical stopping point. One pass gives an unstable forward Euler step, and two or three passes show systematic energy drift. By four passes, the remaining oscillation in energy closely tracks the twelve-pass reference. Extra passes tighten the midpoint solve without changing the finite time-step error of the midpoint rule itself.

A second convergence sweep on the triangulated 600-cell [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] tracks a modulated quadrupole wave on a curved three-sphere. Using sixty plain midpoint steps per reference period [[code](../examples/relativity/gravitational_waves/coframe_scenarios.py#L314)], the sweep measures both single-step reversal error and the largest Hamiltonian change over one full period. This single-midpoint convergence sweep is distinct from the fourth-order Yoshida composition of midpoint steps used for the long interior crystal film [[code](../examples/relativity/gravitational_waves/coframe_scenarios.py#L364)].

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_fp_convergence-9a7bdfb2.png" alt="On the three-sphere the reversal error drops in pairs of passes and reaches roundoff by twelve passes. The largest energy change over a period levels off at four passes." width="675" /></p>

*On the left, single-step reversal error drops to about `6e-8` at four passes and `5e-16` at twelve passes. On the right, the largest Hamiltonian change over one period levels off near `5e-4` from four passes onward.*

Once additional passes cease to alter the energy curve, reducing the time step tests the remaining discretization error of the midpoint rule itself.

## Appendix: closed-universe cosmology

On the closed 600-cell three-sphere, the same local midpoint coframe evolution follows global expansion and contraction alongside propagating gravitational waves [[code](../examples/relativity/gravitational_waves/coframe_scenarios.py#L257)]. In Einstein's static universe, the gravitational attraction of a uniform dust density balances the repulsion of a positive cosmological constant. Detuning their balance sets the entire three-sphere into motion.

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_cosmology-1f81634a.webp" alt="Two closed three-spheres side by side against a fixed unit equatorial reference ring, showing a contracting Einstein-dust universe on the left and an expanding universe on the right with live quadrupole gravitational-wave shear" width="608" /></p>

*Increasing the dust density while reducing the cosmological constant produces contraction on the left, whereas the opposite detuning produces expansion on the right. A fixed equatorial reference ring makes the changing global scale visible as the quadrupole wave continues to propagate.*

## Appendix: a compact fourth spatial dimension

A gravitational wave can carry momentum along an extra spatial direction wrapped around a circle too small for a distant observer to resolve. Extending the algebra with a fourth spatial direction `w` to `x+ y+ z+ w+ t-` leaves the coframe, connection and local midpoint equations unchanged. Only the kinetic-energy trace coefficient `1 / (dimension - 1)` shifts from `1 / 2` to `1 / 3`.

In the Kaluza–Klein picture, a step perpendicular to the circle can also shift the coordinate `w`. To an observer in the three macroscopic dimensions, those mixed metric components appear as an electromagnetic-like vector potential [[reference](#ref-12)].

| Components of `metric` | Physical role in three macroscopic dimensions |
| --- | --- |
| Macroscopic block `(x, y, z)` | Spatial geometry and gravitational waves |
| Mixed components with `w` | Kaluza–Klein vector potential |
| Compact component along `w` | Local circumference of the compact circle |

A gravitational wave propagating along `x` while oscillating around the compact circle has a higher frequency than a wave with the same momentum along `x` alone. Even at zero macroscopic momentum, it retains a nonzero oscillation frequency set by the compact wavelength, acting like a rest mass in three extended dimensions.

A dispersion test [[notebook](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)] measures this frequency from successive zero crossings of the `y` stretch and compares its square with the sum of squared discrete wavenumbers along `x` and `w` [[chapter](discrete_geometric_waves.md#compact-directions)]. Reversing travel around the circle flips the sign of coupling to the vector potential while leaving the rest frequency unchanged. An equal superposition of opposite senses forms a standing wave whose net compact momentum cancels while its effective rest frequency remains intact.

That compact rest frequency slows how a localized wave packet spreads along `x`. A pulse comparison [[code](../examples/relativity/dynamical_gravity/compact_scenarios.py#L21)] launches two weak pulses from an impulse localized in a narrow band along `x`, stretching rulers along `y` and squeezing them along `z`. The first impulse is uniform around the compact circle, whereas the second varies as a cosine with one full wavelength around it.

Averaging the squared shear rate plus squared spatial slopes around the circle gives a measure of the wave's strength along `x`, normalized so both pulses start with the same initial distribution.

<p align="center"><img src="https://media.numga.org/articles/kk_packet_width_fine-78cdf6db.png" alt="Width and fraction of the pulse near the centre, with and without a standing wave around the circle" width="563" /></p>

*Blue and green distinguish the uniform pulse and the weak standing wave, with dots marking widths predicted by linear dispersion. Red shows a stronger standing wave, plotted in coordinate width (solid) and ruler-measured width (dashed). The right panel tracks the fraction remaining within `1.1` units of the centre.*

After six units of time, the root mean square width reaches `6.02` for the uniform pulse versus `2.20` for the standing wave, both matching linear dispersion within one per cent. While the uniform pulse vacates the central band almost completely, roughly a third of the standing wave remains inside it. Adding the same compact contribution to every squared frequency compresses frequency spacings and lowers group speeds across the packet, slowing the outward spread of the localized pulse. At larger amplitude, the red standing wave remains concentrated in the band even as coordinate and ruler-measured widths begin to separate. That separation marks the onset of nonlinear gravitational backreaction on the compact circle itself [[appendix](#appendix-self-gravitating-compact-waves-and-radial-geons)].

## Appendix: self-gravitating compact waves and radial geons

Slowed linear packet dispersion occurs even on a fixed compact circle. At finite amplitude, a compact gravitational wave also back-reacts on the local clock rate and the compact circumference that set its own rest frequency.

In a two-dimensional collision [[code](../examples/relativity/dynamical_gravity/compact_scenarios.py#L90)], two packets each carrying a standing wave around the compact circle approach in the `x, y` plane, with initial clock rate and compact stretch estimated from their energy. The same local coframe evolution follows the compact shear variance, the local clock rate and the stretching of the compact circle as the packets meet.

<p align="center"><img src="https://media.numga.org/articles/kk_geon_2d_collision-935f87e1.webp" alt="Two packets meet in the extended plane. Three panels show the compact wave and clock rate, stretch around the circle and mean shear." width="780" /></p>

*Left: shear variance around each circle measures compact-wave intensity, overlaid with contours of the local clock rate. Middle: stretching (orange) and contraction (blue) of the compact circle. Right: mean shear averaged around the circle.*

Where the compact circle widens, one wavelength around it has a lower local rest frequency, and where local clocks run more slowly, a distant observer measures an even lower frequency. A wave can therefore oscillate inside a self-generated well at a frequency too low to propagate far away. On a fixed grid, a prescribed widening of the circle creates an external mass well [[chapter](discrete_geometric_waves.md#compact-directions)]. Here the gravitational wave maintains its own confining well through gravity, forming a self-bound geon analogous to the Klein–Gordon geons and boson stars of scalar gravity [[reference](#ref-12)].

Separate from live collision dynamics, a reduced spherically symmetric radial model [[code](../examples/relativity/dynamical_gravity/geon.py#L66)] solves directly for stationary envelopes of the compact shear, spatial scale, clock rate and circle circumference. For each chosen central shear amplitude, tuning the oscillation frequency until the wave decays smoothly to zero at large radius yields a nodeless self-bound radial profile. This reduced calculation establishes stationary envelopes without testing their nonlinear dynamical stability in full time evolution.

Far from the centre, the deviations of the spatial rulers, clocks and compact circumference from their far-field values all decay inversely with radius. Once the compact-circle stretch is included, the total mass can therefore be extracted independently from spatial ruler stretching or from clock slowing [[reference](#ref-13)].

<p align="center"><img src="https://media.numga.org/articles/kk_geon_radial_family-9f4be7d9.png" alt="Mass along the family of radial profiles and the shear, clock rate and compact stretch at two central amplitudes" width="695" /></p>

*Left: mass extracted from spatial rulers and from clocks across central shear amplitudes, both accounting for the compact-circle stretch. Right: radial profiles of shear, clock rate and compact stretch at the two marked central shears `0.35` (solid) and `0.72` (dashed).*

Across the family of stationary envelopes [[code](../examples/relativity/dynamical_gravity/compact_scenarios.py#L144)], the ruler and clock mass estimates agree within about two per cent and reach a broad maximum near a central shear of `0.7`.

## Related work

Local orthonormal frames and their rotation connection belong to Cartan's geometry of moving frames and the tetrad formulation of general relativity. Gauging local Lorentz invariance and Poincaré symmetry gives the frame and connection independent roles, as developed by Kibble and by Hehl, von der Heyde, Kerlick and Nester [[reference](#ref-3)]. Here the coframe determines the Levi-Civita connection algebraically.

Curvature calculations in spacetime algebra and a formulation of gauge gravity in geometric calculus were developed by Hestenes [[reference](#ref-2)]. Gauge theory gravity introduces a position gauge field and a rotation gauge field on a flat background, as formulated by Lasenby, Doran and Gull [[reference](#ref-1)]. In the Kerr comparison [[notebook](../examples/relativity/kerr/kerr_comparison.ipynb)], those fields correspond to the pullback of a local plane by `coframe.adjugate()` and the rotation of the local frame along a step. The coframe formulation here draws on the complementary orientations and metric-free pairings of projective geometric algebra developed by Dorst and Gunn [[reference](#ref-6)]. A metric-free adjugate [[chapter](adjugate.md)] performs the pullback, while the local Lorentzian metric enters separately.

Einstein's quadratic connection action follows by separating a boundary divergence from the Einstein–Hilbert action. The teleparallel equivalent of general relativity likewise uses a quadratic expression in first derivatives of a coframe [[reference](#ref-4)], attributing gravity to the torsion of a flat connection. The formulation here retains the Levi-Civita connection explicitly for both the action and the parallel transport of light. Holding polarization components fixed in the Kerr comparison tests the effect of omitting that transport in one chosen frame.

Separating spacetime into spatial geometry, lapse and shift follows Arnowitt, Deser and Misner, while the gravitational kinetic pairing follows DeWitt. Canonical tetrad formulations by Schwinger and by Deser and Isham express that canonical structure in a spatial frame [[reference](#ref-7)]. Harmonic coordinates go back to De Donder, and in generalized harmonic numerical relativity they cast the metric equations into wave form, as Pretorius demonstrates [[reference](#ref-8)]. Including the harmonic condition inside the action lets the coordinate variables participate directly in the same canonical implicit midpoint step, whose symplectic structure is established by Hairer, Lubich and Wanner [[reference](#ref-10)].

Regge calculus describes a piecewise flat geometry through edge lengths and measures curvature by angular deficits, while improved discrete actions for Regge gravity are developed by Bahr and Dittrich [[reference](#ref-9)]. The three-sphere comparison [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] tracks a standing quadrupole mode common to both descriptions. The binary baryon examples build on Skyrme's soliton model of baryons and the gravitating Skyrmions studied by Bizoń and Chmaj [[reference](#ref-11)].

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
