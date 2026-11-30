# The coframe formulation of general relativity

General relativity describes gravity through the way local rulers stretch and local clocks slow from place to place. Writing that geometry directly in terms of a map from coordinate steps to local rulers and clocks, called a coframe, places gravity on the same first-order footing as electromagnetism in any spacetime dimension.

This document describes the coframe formulation of general relativity and a local symplectic integrator for its full nonlinear equations. Treating local clock rates and spatial coordinate drift as causal wave fields inside one energy allows colliding gravitational waves and self-gravitating three-dimensional matter to evolve forward in time through a small, fixed number of updates between immediate neighbours.

## Introduction

Gravity shows itself in how clocks tick and how light travels. A clock on the ground runs slower than a clock overhead, a ray passing a star bends toward it, and a spinning black hole twists the polarization of light that skims near it. Two masses orbiting one another stir ripples in space that travel outward at the speed of light and carry orbital energy away.

Electromagnetism accounts for electric and magnetic phenomena with a short first-order pattern. A geometric-algebra model of electromagnetism places one potential across spacetime, represents the electromagnetic field as its slope across neighbours, and gives the field an energy quadratic in that field ([Geometry and quantities](thermodynamics.md)):

```python
field = -gradient ^ potential                                       # [] Bivector+
```

General relativity is more commonly written in terms of a metric that measures squared distances and intervals between nearby events. Because curvature in metric gravity depends on second derivatives of the metric, its equations separate from the first-order structure shared by electromagnetism and the other fields of physics.

Gravity returns to that first-order pattern when spacetime is described directly through its local rulers and clocks. A linear map at each event converts coordinate steps into local metres and seconds. Comparing those maps across neighbours defines a first-order gravitational field strength and determines how a local frame turns from place to place, leaving gravitational curvature energy as a quadratic expression in that turning rate identical in every spacetime dimension.

A first-order curvature energy also changes how nonlinear gravity can be stepped forward in time. Giving local clock rates and spatial coordinate drift causal wave dynamics inside that same energy places every geometric mode under one conservative Hamiltonian, stepped forward locally between immediate neighbours whether space is continuous or built from discrete cells.

## Rulers, clocks and the coframe

This document models spacetime in a Lorentzian real geometric algebra (`x+ y+ t-` in two spatial dimensions, `x+ y+ z+ t-` in three, `x+ y+ z+ w+ t-` in four, or any higher spatial dimension alongside one timelike direction `t-`, where the sign after each letter gives the sign of its square). It represents displacements and directions as [intrinsic](orientation.md) antivectors and coordinate planes and slopes as extrinsic vectors, so a plane or slope measures a displacement directly through their metric-free [regressive pairing](regressive_product.md).

Near a heavy mass or inside a passing gravitational wave, a step of one coordinate unit covers a stretched or sheared local ruler length and a slowed local clock tick. The ***coframe*** represents that distortion as a linear map at each place sending each coordinate displacement to the corresponding displacement measured by local rulers and clocks. Taking its [adjugate](complementarity.md#claims) yields `coframe.adjugate()`, which pulls each local ruler or clock plane back to coordinate space.

The algebra's own Lorentzian dual `dual_inverse()` acts as the flat Minkowski [duality map](complementarity.md) on the local frame, assigning plus one along every spatial ruler and minus one along the local clock `t`. Pulling `coframe.dual_inverse()` back through `coframe.adjugate()` defines the curved spacetime `metric` directly from the algebra without introducing a separate flat-metric object. That factored form implies symmetry under the metric-free adjugate (`metric == metric.adjugate()`), gives the local spacetime volume factor as `spacetime_volume = coframe.det()`, and yields `inverse_metric` by inversion in every dimension:

```python
spacetime_volume = coframe.det()                                    # [] Scalar+
metric = coframe.adjugate()(coframe.dual_inverse())                 # [] Vector+ <- Antivector-
inverse_metric = metric.inverse()                                   # [] Antivector- <- Vector+
```

Two observers at the same event can rotate their local spatial rulers relative to one another without changing any physical length or clock rate. In nonlinear time evolution, leaving that local spatial rotation unconstrained allows neighbouring frames to drift out of alignment and tangle unless extra constraints pin them down. Fixing the spatial part of `coframe` to the unique symmetric square root of the spatial metric removes that redundant local rotation at every place while keeping every physical degree of freedom of `metric`.

## Neighbour mismatch and the connection

In flat empty space, identical rulers and clocks sit everywhere and `coframe` stays constant from one place to the next. Where gravity acts, neighbouring rulers stretch differently and neighbouring clocks tick at different rates. Taking the exterior derivative of `coframe.adjugate()` across neighbours and pulling the result back to coordinate space through `coframe.inverse().adjugate()` defines the first-order gravitational `field`, mapping each coordinate plane to a two-plane in direct analogy with `field = -gradient ^ potential` in electromagnetism. Scaling the time component of `coframe` by a local clock rate `lapse` brings the spatial slope of clock speed directly into the temporal component of `field`, placing Newtonian gravitational pull and spatial curvature inside one object.

A light ray or an observer moving from one place to the next sees those neighbouring local frames tilted and boosted relative to each other. Requiring local rulers and clocks to be carried smoothly without slipping determines a unique rotation-and-boost plane per spacetime step, the Levi-Civita `connection`, algebraically from `field` in one line.

Factoring the quadratic `metric` into the linear `coframe` parallels passing from the second-order Klein–Gordon wave equation to the first-order Dirac equation. Taking the algebraic square root of the quadratic wave operator inside a real geometric algebra reveals local spin rotations that a scalar wave hides; factoring `metric` into `coframe` exposes the local orthonormal frame and its rotation-and-boost `connection`, reducing the gravitational action from second derivatives of `metric` to a quadratic expression in first derivatives of `coframe`. In curved spacetime the two factorizations meet directly, because a relativistic Dirac matter field cannot couple to `metric` alone and requires the local frame `coframe` together with `connection`, the same spacetime map that sits beside internal gauge fields in [A map of the Standard Model in geometric algebra](standard_model.md).

Separating out an exact boundary divergence reduces the Einstein curvature action to two quadratic contractions of `connection`, with no second spatial derivatives and no separate clock-rate boundary term. The resulting energy density `curvature_density` takes identical coordinate-free lines in every spacetime dimension:

```python
lowered_field = field(metric(Antivector))                                                   # [] Bivector+ <- Antivector-
connection = 0.5 * (lowered_field + (Vector ^ (lowered_field & Antivector)).trace(1, 2))    # [] Bivector+ <- Antivector-
connection_step = inverse_metric(connection & Antivector)                                   # [] Antivector- <- Antivector-, Antivector-
connection_trace = connection_step.trace(0, 1)                                              # [] Scalar+ <- Antivector-
raised_connection = connection_step(Antivector, inverse_metric(Vector))                     # [] Antivector- <- Antivector-, Vector+
curvature_density = -0.5 * spacetime_volume * (
    (connection_trace(inverse_metric) * connection_trace).trace()
    + connection_step(Antivector, raised_connection).trace(0, 2).trace(1, 2)
)                                                                                           # [] Scalar+
```

Around a spinning black hole, that same algebraic `connection` governs how light bends and how its polarization rotates. In a [Kerr formulation comparison](../examples/relativity/kerr/kerr_comparison.ipynb) example and its standalone [coframe Kerr](../examples/relativity/kerr/kerr_coframe.ipynb) notebook, gauge theory gravity, metric gravity, and coframe gravity all start from the same curved geometry around a rotating hole. In coframe gravity, the local turning plane built from `connection` rotates both a ray's local direction and its transverse polarization screen together by Lorentz rotors, reproducing the identical lensed accretion disk, gravitational redshift, and rotating polarizer image across all three formulations.

<p align="center"><img src="https://media.numga.org/articles/kerr_coframe_polarizer-de310ca3.webp" alt="Polarized accretion disk around a spinning black hole viewed through a rotating linear analyzer, traced directly from the coframe connection" width="320" /></p>

*Figure: polarized accretion-disk light around a spinning black hole viewed through a rotating linear analyzer in coframe gravity ([coframe Kerr](../examples/relativity/kerr/kerr_coframe.ipynb)). Tracing the same scene side by side across gauge theory gravity, metric gravity, and coframe gravity reproduces the identical lensed arches, Doppler shifts, and extinction sweep ([Kerr comparison](../examples/relativity/kerr/kerr_comparison.ipynb)).*

The frame-turning plane `connection` plays an observable physical role in that image. Holding a photon's polarization fixed in the local coframe without turning it by `connection` leaves the ray paths unchanged while omitting the gravitational frame-dragging twist of the polarization plane. Placing the two transports side by side shows the dark extinction bands drifting visibly out of phase across the inner disk and lensed photon ring, where frame dragging rotates linear polarization by tens of degrees.

<p align="center"><img src="https://media.numga.org/articles/kerr_comparison_weitzenbock-e78b53f6.webp" alt="Two side-by-side views of the spinning black hole accretion disk through a rotating polarizer, comparing coframe connection transport on the left against unrotated local-frame transport on the right, showing visibly shifted dark extinction bands" width="420" /></p>

*Figure: polarized disk emission transported by the coframe `connection` on the left against transport that holds polarization unrotated inside the local coframe on the right ([Kerr comparison](../examples/relativity/kerr/kerr_comparison.ipynb)). Leaving out the frame rotation shifts the dark extinction band out of phase across the strongly curved inner orbits.*

## Moving masses and causal clocks

Tracing light around a black hole evaluates a known coframe; evolving colliding waves or orbiting masses advances the coframe itself forward in time. Two physical features of gravity make that evolution harder than electromagnetism.

First, gravity attracts itself. In electromagnetism, every field oscillation carries positive kinetic energy, so conserving total energy keeps every mode bounded. In gravity, shearing space along a gravitational wave carries positive kinetic energy, whereas shrinking spatial volume uniformly carries negative kinetic energy. Energy conservation alone therefore allows tidal stretching and local volume collapse to feed one another indefinitely at constant total energy.

Second, slicing spacetime into successive moments brings two geometric fields beside the spatial rulers: the local clock rate `lapse`, which sets how fast proper time ticks at each place, and the spatial drift `shift`, which sets how coordinate labels slide across space from one moment to the next. Inside a gravitational well, `lapse` drops below one; near a moving or spinning mass, `shift` drags nearby coordinates along with the motion. Holding clock rates uniform everywhere drives neighbouring coordinate observers into folds, whereas solving an instantaneous slicing condition across all of space at every step breaks locality. Tying `lapse` algebraically to spatial volume already stabilizes gravitational waves in empty space, yet pins a time-dilation well in place when a localized mass moves.

Adding a quadratic harmonic gauge term to the gravitational action promotes `lapse` and `shift` to dynamical wave fields with canonical momenta `lapse_momentum` and `shift_momentum`, so every component of spacetime geometry propagates causally at the speed of light on the same light cone: transverse gravitational waves, moving time-dilation wells, and frame-dragging flows all evolve together under one conservative scalar `hamiltonian`. Spatial `dimension` enters that Hamiltonian in a single place through the factor `1 / (dimension - 1)` multiplying the negative volume-change kinetic term, while pairing the combined harmonic momentum `(lapse * lapse_momentum) * t + shift_momentum` through `inverse_metric` yields the opposite kinetic signs of clock rate and spatial drift directly from the Lorentzian signature `t * t == -1`. Evolving dynamical `shift` alongside `lapse` carries a moving mass's time-dilation well and dragged coordinates cleanly across space without stalling bound orbits. The full kinetic and harmonic momentum expressions are written out in [Canonical momenta and finite-pass convergence](#appendix-canonical-momenta-and-finite-pass-convergence).

## Local symplectic stepping

Summing the kinetic, curvature, and drift densities across space gives one scalar `hamiltonian` of the canonical fields `(coframe, coframe_momentum, lapse, lapse_momentum, shift, shift_momentum)`. Pairing complementary intrinsic and extrinsic elements implies that differentiating `hamiltonian` with respect to any field lands directly in the space of its canonical partner, so Hamilton's equations turn gradients into time rates with no extra metric conversion. On discrete cells, averaging forward and backward neighbour differences in `field` keeps the coupling compact and reflection-symmetric.

In electromagnetism, kinetic energy depends only on momenta and potential energy depends only on fields, so an explicit leapfrog step alternates cleanly between the two. In nonlinear gravity, geometry multiplies momentum throughout `hamiltonian`, and `shift` couples coordinates directly to momenta. Preserving the symplectic Hamiltonian structure of this coupled system requires evaluating those rates halfway between the current state and the next state using the implicit midpoint rule:

```python
coframe_rate = momentum_gradient / cell_volume                      # [] Antivector- <- Antivector-
momentum_rate = -coframe_gradient / cell_volume                     # [] Vector+ <- Vector+
midpoint_coframe = coframe + 0.5 * time_step * coframe_rate         # [] Antivector- <- Antivector-
next_coframe = 2 * midpoint_coframe - coframe                       # [] Antivector- <- Antivector-
```

The same symmetric midpoint step advances all six geometric fields together in lockstep. Solved exactly, the implicit midpoint map is second-order accurate, time-reversible, and strictly symplectic even where geometry and momentum multiply throughout `hamiltonian`.

An implicit rule ordinarily suggests a global linear solve across all of space. Because every geometric field here propagates causally at the speed of light, stepping below the light-cone bound means each cell influences only its immediate neighbours during a single time step. Iterating the midpoint update for a small, fixed number of local neighbour passes therefore contracts exponentially at a rate determined only by the step-to-spacing ratio, independent of domain size, and each pass updates every cell in parallel from its immediate neighbours alone. Even pass counts cancel the leading odd-order truncation error in pairs, so four to six local passes reach single-precision symplecticity for GPU runs and twelve to fourteen reach double-precision machine roundoff ([Canonical momenta and finite-pass convergence](#appendix-canonical-momenta-and-finite-pass-convergence)).

Because the coframe equations, the quadratic connection energy, and the local midpoint step rely only on neighbours and local cell volumes rather than Cartesian coordinate stencils, both the formulation and its symplectic integrator apply across cubical grids and curved simplicial topologies alike, including a closed three-sphere tiled by tetrahedra ([coframe gravitational waves on the 600-cell](../examples/relativity/gravitational_waves/coframe_waves.ipynb)).

## Gravitational waves and coupled matter

In three spatial dimensions (`x+ y+ z+ t-`), the vacuum equations evolve nonlinear colliding gravitational waves directly across a periodic space, as in a [dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb) example. Two polarizations of tidal shear travel at the speed of light, cross through one another, and generate nonlinear local volume distortion and clock-rate curvature where they interact, while total energy and Einstein constraints remain well behaved.

<p align="center"><img src="https://media.numga.org/articles/symplectic_gravity_waves_3d-5ebc69f5.webp" alt="Three orthogonal slices through a three-dimensional periodic space showing colliding nonlinear gravitational waves and the curved volume distortion they generate" width="552" /></p>

*Figure: three orthogonal cross-sections of nonlinear colliding gravitational waves in `x+ y+ z+ t-`, showing tidal shear across the top row and the nonlinearly generated local volume contrast across the bottom row ([dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)).*

The same coframe equations and local symplectic midpoint stepper evolve nonlinear gravitational waves across a curved closed three-sphere tiled by the 600-cell, in a [coframe gravitational waves](../examples/relativity/gravitational_waves/coframe_waves.ipynb) example. Combining simplex gradients across the six hundred tetrahedra with the round three-sphere's constant frame curl produces exact uniform curvature across every cell, matches linearized Regge calculus on the standing quadrupole mode, and captures finite-amplitude clock-rate and scale breathing that linearized dynamics omits.

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_inside-2d60ece3.webp" alt="Interior view of a curved 600-cell three-sphere showing three spring-bound tetrahedral crystals responding to a nonlinear standing gravitational wave inside swaying Hopf guardrail rings" width="400" /></p>

*Figure: interior view of a closed three-sphere tiled by the 600-cell, driven by a nonlinear standing gravitational wave stepped with the local symplectic coframe integrator ([coframe gravitational waves](../examples/relativity/gravitational_waves/coframe_waves.ipynb)). Three differently tuned spring-bound tetrahedral crystals (soft on the left, resonant in the middle, stiff on the right) respond to the passing tidal stretch inside the swaying Hopf guardrail rings.*

Because a closed three-sphere has positive spatial curvature everywhere, adding a cosmological constant and uniform dust density directly into the same scalar `hamiltonian` places the 600-cell at Einstein's static closed universe, where inward gravitational attraction balances outward cosmological repulsion. Nudging the cosmological constant slightly below or above that balance triggers Eddington's instability, driving the whole closed sphere to contract or expand dynamically while nonlinear gravitational waves continue to ripple across it.

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_cosmology-1f81634a.webp" alt="Two closed three-spheres side by side against a fixed unit equatorial reference ring, showing a contracting Einstein-dust universe on the left and an expanding universe on the right with live quadrupole gravitational-wave shear" width="608" /></p>

*Figure: contracting (left) and expanding (right) closed universes on the 600-cell three-sphere, initialized on opposite sides of Einstein's static balance between positive curvature, uniform dust, and the cosmological constant while carrying a live quadrupole gravitational wave, drawn against a fixed unit equatorial reference ring ([coframe gravitational waves](../examples/relativity/gravitational_waves/coframe_waves.ipynb)).*

Because the full spacetime geometry evolves from one scalar `hamiltonian`, coupling dynamical matter requires only adding the matter energy density and advancing the enlarged canonical state with the same local midpoint step. For a minimally coupled scalar field `scalar_field` of rest mass `mass`, conjugate momentum `scalar_momentum`, and spatial gradient `scalar_gradient`, `inverse_metric` and `shift` pair with `scalar_gradient` through the regressive product identically in any dimension:

```python
matter_density = (
    0.5 * (lapse / volume) * (scalar_momentum ** 2)
    + 0.5 * spacetime_volume * (scalar_gradient & inverse_metric(scalar_gradient))
    + 0.5 * spacetime_volume * (mass * scalar_field) ** 2
    + scalar_momentum * (scalar_gradient & shift)
)                                                                                      # [] Scalar+
```

Matter with internal symmetries is modelled by extending spacetime `x+ y+ z+ t-` with orthogonal internal directions of positive square, so internal rotations commute with physical space. In the [dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb) example, adjoining an orthogonal three-dimensional pion isospin space `a+ d+ e+` represents each baryon as a topological winding of an even pion rotor stabilized against collapse by its quartic Skyrme energy. Surrounding the binary with a wider outer vacuum wave region and a spherical absorbing boundary layer lets outgoing radiation escape across many light-crossing times.

<p align="center"><img src="https://media.numga.org/articles/dynamical_gravity_deuteron_wave-0d6607e5.webp" alt="Side-by-side animation of two self-gravitating three-dimensional Skyrmions orbiting inside a curved coordinate grid and fusing into a toroidal baryon-two state on the left, beside the equatorial gravitational potential well and outgoing spiral quadrupole gravitational waves on the right" width="688" /></p>

*Figure: two self-gravitating topological Skyrmions in `x+ y+ z+ t-` joined with orthogonal internal pion isospin `a+ d+ e+`, stepped with four local midpoint passes per step ([dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)). On the left, surface hue shows internal pion orientation while the white reference grid and starfield are ray-traced along [curved null geodesics](#appendix-tracing-light-through-the-optical-metric) as the two unit-baryon solitons spiral inward and settle into a toroidal baryon-two state. On the right, the equatorial slice shows the orbiting gravitational potential well and the outgoing spiral quadrupole gravitational waves.*

Reversing the topological winding of one soliton turns the binary into a baryon–antibaryon pair of net baryon number zero. Gravitational and chiral attraction draw the two solitons together until their opposite windings unwind on contact into an expanding shell of pion and gravitational radiation, relaxing the central clock-rate well back toward empty space.

<p align="center"><img src="https://media.numga.org/articles/dynamical_gravity_annihilation-11e54ea2.webp" alt="Side-by-side animation of a self-gravitating Skyrmion and anti-Skyrmion spiraling together and annihilating into outgoing chiral and gravitational radiation on the left, while the equatorial gravitational potential well relaxes and radiates outward on the right" width="688" /></p>

*Figure: baryon–antibaryon inspiral and annihilation under the same coupled Hamiltonian ([dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)), unwinding opposite topological charges into outgoing pion and gravitational waves while the central gravitational well relaxes.*

Because none of these expressions assumes three spatial dimensions, moving to four spatial dimensions (`x+ y+ z+ w+ t-`) changes only the algebra signature and the single scalar `dimension` in the kinetic term. Wrapping the fourth spatial direction into a small periodic circle turns the same vacuum equations into higher-dimensional Kaluza–Klein gravity with an effective vector potential and self-bound vacuum wave packets, described in [A compact fourth spatial dimension](#appendix-a-compact-fourth-spatial-dimension).

## Conclusion

Describing spacetime directly through its local ruler-and-clock `coframe` puts general relativity on the same first-order footing as electromagnetism in any spacetime dimension. Pulling the local Lorentzian dual `coframe.dual_inverse()` back through `coframe.adjugate()` defines a symmetric curved `metric`, comparing neighbouring coframes defines a first-order `field` that incorporates Newtonian clock slowdown automatically and fixes the frame-turning `connection` algebraically, and the gravitational curvature energy reduces to two quadratic contractions over `connection` with no second spatial derivatives. Around a spinning black hole, that connection matches metric gravity and gauge theory gravity on light bending, gravitational redshift, and polarization transport.

Placing a harmonic coordinate condition inside the same gravitational action promotes local clock rates and spatial coordinate drift to causal wave fields under one conservative Hamiltonian. Iterating the implicit symplectic midpoint step across immediate neighbours converges exponentially in a small, fixed number of local passes independent of domain size, evolving colliding vacuum gravitational waves, self-gravitating three-dimensional matter binaries, higher-dimensional vacuum waves, and curved discrete topologies with identical coordinate-free equations.

## Related work

Describing spacetime through local orthonormal frames and their rotation connection builds on Cartan's moving-frame formulation of differential geometry, while writing the Einstein–Hilbert and Palatini actions in terms of first derivatives of a coframe and dropping an exact boundary divergence recovers Einstein's first-order quadratic connection action. In the literature, that same first-order rewriting is widely cast as the teleparallel or Weitzenböck equivalent of general relativity, where the exterior derivative of the coframe is named torsion and interpreted as the field strength of a flat, zero-rotation connection. Although the classical gravitational action agrees up to a boundary term, this document avoids the teleparallel vocabulary because the physical connection used throughout is the standard rotation-and-boost Levi-Civita connection rather than flat unrotated Weitzenböck frame transport, which omits gravitational polarization rotation around a spinning black hole. Flat-background gauge theory gravity represents the same curved geometry through position and rotation gauge fields on Minkowski spacetime and reproduces the same observables alongside metric and coframe gravity.

Canonical gravity in terms of spatial geometry, conjugate momentum, clock rate, and shift builds on the ADM Hamiltonian formulation and the indefinite DeWitt kinetic metric. Harmonic coordinates were introduced by De Donder and developed into a strongly hyperbolic wave formulation of Einstein's equations. Modern numerical relativity widely combines generalized harmonic or conformal BSSN formulations with explicit Runge–Kutta integrators and constraint-damping terms added to the evolution equations. Placing the harmonic gauge term directly inside the gravitational action keeps the evolution canonical and conservative under symplectic midpoint stepping.

The implicit midpoint rule is a standard second-order, time-reversible symplectic integrator for non-separable Hamiltonian systems. Truncating the implicit solve at a finite number of fixed-point iterations leaves a truncation defect that decays geometrically with pass count at fixed step-to-spacing ratio; for hyperbolic wave equations stepped below the light-cone bound, that contraction rate stays independent of domain size, in contrast to elliptic slicing equations whose condition number grows across the domain. Extending vacuum gravity with a compact periodic fourth spatial direction follows Kaluza–Klein theory, while self-bound localized waves connect to gravitational geons, bosonic stars, and the Kaup maximum-mass turning point.

## Companion documents

* [Extensors through multiple lenses](multiple_lenses.md): how linear and multilinear maps arise from geometric products and transform with their arguments.
* [Why orientation](orientation.md): intrinsic and extrinsic orientation from mirror reflections and positive observables.
* [The regressive product](regressive_product.md): the metric-free pairing across orientations used for geometric contractions and ray velocities.
* [Complementarity](complementarity.md): complementary pairings and duality maps across geometry, mechanics, and physics.
* [Discrete differential geometric algebra](ddga.md): calculus and physics on discrete topologies in geometric algebra and extensors.
* [A map of the Standard Model in geometric algebra](standard_model.md): matter fields, gauge connections, and internal directions in one real geometric algebra.
* [Electromagnetic phase](electromagnetic_phase.md): separating electromagnetic gauge phase from spin, rest oscillation, and optical duality across particle species.

## Appendix: Tracing light through the optical metric

A curved spatial slice can be visualized directly through the paths of light rays moving inside it. From the evolving `metric` and `lapse` fields, the optical metric governing light propagation is `lapse ** 2` times `inverse_metric`. When a light ray's spatial wave front is modelled as an extrinsic spatial vector `wave_plane`, the optical metric maps it directly to an intrinsic spatial `ray_velocity`, and their regressive pairing gives the ray Hamiltonian:

```python
optical_metric = (lapse ** 2) * inverse_metric                      # [] Antivector- <- Vector+
ray_velocity = optical_metric(wave_plane)                           # [] Antivector-
ray_energy = 0.5 * (wave_plane & ray_velocity)                      # [] Scalar+
```

Advancing each ray's intrinsic position and extrinsic `wave_plane` symplectically through the spatial slice bends light around every gravitational well. Casting rays through a reference coordinate grid inside the volume and onto a distant starfield turns the gravitational curvature of orbiting masses directly into warped grid lines, sheared background stars, and Einstein rings.

## Appendix: Canonical momenta and finite-pass convergence

In this canonical formulation, the spatial coframe is paired with a conjugate momentum map `coframe_momentum` acting on spatial planes. Projecting its action onto symmetric shear and volume changes, adding the clock-rate coupling from the harmonic gauge term with `space_identity` denoting the spatial identity map, and pairing the combined spacetime harmonic momentum through `inverse_metric` yields both kinetic terms directly in any dimension:

```python
frame_momentum = coframe_momentum(coframe.adjugate())                                # [] Vector+ <- Vector+
# Symmetrize relative to the local Lorentzian dual to retain physical shear and volume momenta.
sym_momentum = 0.5 * (frame_momentum + frame_momentum.adjugate()(Vector.dual()).dual_inverse())  # [] Vector+ <- Vector+
shifted_momentum = sym_momentum + (lapse * lapse_momentum) * space_identity          # [] Vector+ <- Vector+
kinetic_metric = 0.5 * (lapse / volume) * (
    shifted_momentum(shifted_momentum).trace()
    - shifted_momentum.trace() ** 2 / (dimension - 1)
)                                                                                    # [] Scalar+
# Pairing clock-rate and shift momenta through Lorentzian inverse_metric sets their opposite signs.
harmonic_momentum = (lapse * lapse_momentum) * t + shift_momentum                    # [] Vector+
kinetic_harmonic = -(lapse ** 3 / volume) * (
    harmonic_momentum & inverse_metric(harmonic_momentum)
)                                                                                    # [] Scalar+
```

The spatial `dimension` enters the entire gravitational Hamiltonian only through the trace coefficient `1 / (dimension - 1)`, which is one half in three spatial dimensions and one third in four. The minus sign on the trace term displays the indefinite volume mode directly in the algebra: traceless shear raises the kinetic energy, whereas isotropic volume change lowers it. Beside the kinetic and curvature densities, the Hamiltonian contains the Lie advection of `coframe`, `lapse`, and `shift` along `shift`, together with the spatial divergence of `spacetime_volume * inverse_metric` driving `shift_momentum`.

Truncating the implicit midpoint solve at a finite pass count `k` leaves a nonzero symplectic two-form defect and a time-reversibility error. Measuring both directly on nonlinear colliding gravitational waves in `x+ y+ t-` confirms exponential contraction independent of domain size:

<p align="center"><img src="https://media.numga.org/articles/symplectic_gravity_fp_convergence-3c612881.png" alt="Two-panel chart showing exponential decay of the exact single-step symplectic two-form defect and time-reversibility error across 4x4, 16x16, and 32x32 grids versus fixed-point pass count k on the left, and relative Hamiltonian drift over time for k equals 1, 2, 3, 4, 6, and 12 on the right" width="739" /></p>

*Figure: finite-pass convergence on nonlinear colliding gravitational waves in `x+ y+ t-` at step-to-spacing ratio `0.08` with zero damping ([dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)). The left panel plots the exact canonical symplectic two-form defect on a `4 × 4` grid (blue circles) alongside single-step time-reversibility errors on `4 × 4` (green squares), `16 × 16` (orange triangles), and `32 × 32` (purple dash-dot) grids across fixed-point passes `k = 1` to `14`, with horizontal dotted markers at `float32` (`1e-7`) and `float64` (`1e-15`) tolerance. The right panel tracks relative Hamiltonian drift on a `16 × 16` grid over 400 steps for `k = 1` (red), `k = 2` (orange dashed), `k = 3` (purple dash-dot), `k = 4` (green), and `k = 6` overlaid on exact `k = 12` (blue dotted).*

Two practical rules follow from this curve. First, even pass counts cancel the leading odd-order truncation defect in pairs, so stepping from an odd pass to the next even pass (`1` to `2`, `3` to `4`, `5` to `6`) cuts both defects by thirty- to hundredfold at this step size while the intermediate odd pass adds little; an even pass count is always preferable. Second, one pass (`k = 1`, explicit midpoint) is unstable on nonlinear waves and drifts rapidly to blowup, while two or three passes remain finite yet drift secularly in total Hamiltonian. In single-precision (`float32`) GPU runs, four passes lock long-time Hamiltonian evolution onto the bounded oscillation floor of the exact implicit midpoint map, and six passes drive the single-step symplectic defect to single-precision tolerance (`~2e-7`) and time-reversibility error to `~1e-9`. Where double-precision (`float64`) symplecticity is required, twelve to fourteen passes drive both defects to machine roundoff (`~1e-14` to `~1e-16`), still at fixed local cost per cell regardless of domain size.

Running the same finite-pass midpoint sweep on a nonlinear modulated quadrupole wave across the curved simplicial 600-cell reproduces the same even–odd pairwise contraction structure ([coframe gravitational waves](../examples/relativity/gravitational_waves/coframe_waves.ipynb)):

<p align="center"><img src="https://media.numga.org/articles/gravitational_waves_coframe_fp_convergence-9a7bdfb2.png" alt="Two-panel chart showing exponential decay with even-odd plateaus of single-step time-reversibility error on the left and one-period Hamiltonian drift locking onto the symplectic floor at k equals 4 on the right across midpoint pass counts k equals 1 to 12 on the 600-cell" width="675" /></p>

*Figure: finite-pass midpoint convergence on a nonlinear modulated quadrupole wave on the simplicial 600-cell three-sphere across pass counts `k = 1` to `12` at step-to-edge ratio `~0.06` ([coframe gravitational waves](../examples/relativity/gravitational_waves/coframe_waves.ipynb)). Single-step time-reversibility error (left) shows the same even–odd pairwise plateaus as the cubical grid, dropping more than two hundredfold on each even pass (`1` to `2`, `3` to `4`, `5` to `6`), crossing single-precision tolerance (`~5.8e-8`) at `k = 4`, and reaching double-precision roundoff (`~4.5e-16`) at `k = 12`. One-period Hamiltonian drift (right) drops sharply out of its `k = 1` instability by `k = 2` and locks onto the exact second-order shadow-Hamiltonian floor (`~4.9e-4`) at `k = 4`.*

## Appendix: A compact fourth spatial dimension

Running the same vacuum gravitational Hamiltonian in four spatial dimensions plus time (`x+ y+ z+ w+ t-`) with the fourth spatial direction `w+` wrapped into a small periodic circle exercises the dimension-agnostic equations without adding separate matter fields. To an observer in the three macroscopic spatial dimensions `(x, y, z)`, the four-dimensional spatial block of `metric` separates into three sectors:

| Components of `metric` | Physical role in three macroscopic dimensions |
| --- | --- |
| Macroscopic block `(x, y, z)` | Spatial geometry and gravitational waves |
| Mixed components with `w` | Kaluza–Klein vector potential |
| Compact component along `w` | Local circumference of the compact circle |

Waves that oscillate around the compact circle carry momentum along `w`. Viewed from the three macroscopic dimensions, that compact momentum acts as rest mass, slowing the wave below the speed of light so that its frequency obeys the discrete relativistic dispersion relation set by its winding around the circle, verified directly in the [dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb) example with `dimension = 4`.

This compact circle shares the geometric origin of rest mass with the mass direction `s+` in [A map of the Standard Model in geometric algebra](standard_model.md), where rest mass is likewise modelled as momentum along an orthogonal internal direction, yet the vector potential that arises here is distinct from the Standard Model photon. Translation around a single circle `w+` couples the mixed metric components directly to compact momentum, locking that abelian charge strictly to rest mass, while the compact component along `w+` introduces a massless scalar field. In that joined Standard Model algebra, electric charge is instead modelled by an internal rotation plane orthogonal to `s+`, which decouples charge from rest mass across quarks, electrons, and neutrinos. Joining that algebra with dynamical gravity keeps a single electromagnetic potential in either reading, whether the dynamical metric stays on macroscopic spacetime beside an algebraic internal sector or gauge potentials arise from rotational symmetries of a higher-dimensional curved internal space. The single periodic circle `w+` is the minimal vacuum-gravity prototype of that mechanism.

At larger amplitude, a localized compactified wave slows local clocks by pulling `lapse` below one and swells the compact circle by increasing the `w` component of `metric`, which lowers the energy cost of oscillating around the circle. That double attraction binds a packet of pure vacuum gravitational waves into a self-supporting localized mass, a Kaluza–Klein gravitational geon, whose equilibrium family reaches a sharp maximum-mass turning point separating stable lumps from heavier lumps that collapse under their own weight.
