# Coframe gravity

This document presents general relativity through a coframe formulation in geometric algebra and extensors. Sharing the first-order quadratic action of tetrad and teleparallel gravity, it yields the same Einstein field equations and physical observables as metric gravity while placing gravity on the same footing as the other fundamental forces.

Building on that action, it introduces a purely local symplectic integrator for the full nonlinear equations. Although general relativity's coupled Hamiltonian is non-separable and requires an implicit step, keeping every geometric degree of freedom causal allows the implicit midpoint solve to converge in a small, fixed number of updates between immediate neighbours, independent of domain size.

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

The algebra's own Lorentzian dual `dual_inverse()` acts as the flat Minkowski [duality map](complementarity.md) on the local frame, assigning plus one along every spatial ruler and minus one along the local clock `t`. Pulling `coframe.dual_inverse()` back through `coframe.adjugate()` defines the curved spacetime `metric` directly from the algebra without introducing a separate flat-metric object:

```python
metric = coframe.adjugate()(coframe.dual_inverse())                 # [] Vector+ <- Antivector-
```

Because the same `coframe` acts on both displacements and the local Lorentzian dual is symmetric, `metric` is symmetric under the metric-free adjugate (`metric == metric.adjugate()`), and inverting it yields `inverse_metric` in every dimension.

Passing from `coframe` to `metric` loses information about the local frame, because two local frames related by a rotation or a reflection produce the same `metric` ([Representations](representations.md#the-coframe-and-the-metric)). Reversing one spatial ruler with the coordinates and the clock fixed flips that component of every displacement, which enters any interval twice and leaves every interval unchanged, yet enters an oriented volume once and flips the sign of `coframe.det()`. The metric therefore determines only the magnitude of the volume factor, whereas `coframe` retains the local frame's orientation and the sign of `coframe.det()` relative to the coordinate frame. For calculations such as spacetime intervals, unpolarized geodesics, and vacuum curvature, that dropped information cancels out and `metric` suffices on its own. By contrast, quantities sensitive to handedness, such as oriented volumes, topological charges, electromagnetic duality, and chiral couplings, depend on the orientation that `metric` erases, while evolving a relativistic Dirac matter field across curved spacetime requires the local frame and its rotations directly rather than `metric` alone.

## Neighbour mismatch and the connection

In flat empty space, identical rulers and clocks sit everywhere and `coframe` stays constant from one place to the next. Where gravity acts, neighbouring rulers stretch differently and neighbouring clocks tick at different rates. Taking the exterior derivative of `coframe.adjugate()` across neighbours and pulling the result back to coordinate space through `coframe.inverse().adjugate()` defines the first-order gravitational `field`, mapping each coordinate plane to a two-plane in direct analogy with `field = -gradient ^ potential` in electromagnetism:

```python
field = (gradient ^ coframe.adjugate())(coframe.inverse().adjugate())   # [] Bivector+ <- Vector+
```

Scaling the time component of `coframe` by a local clock rate `lapse` brings the spatial slope of clock speed directly into the temporal component of `field`, placing Newtonian gravitational pull and spatial curvature inside one object.

A light ray or an observer moving from one place to the next sees those neighbouring local frames tilted and boosted relative to each other. Requiring local rulers and clocks to be carried smoothly without slipping determines a unique rotation-and-boost plane per spacetime step, the Levi-Civita `connection`, algebraically from `field`.

Factoring the quadratic `metric` into the linear `coframe` parallels passing from the second-order Klein–Gordon wave equation to the first-order Dirac equation. Taking the algebraic square root of the quadratic wave operator inside a real geometric algebra reveals local spin rotations that a scalar wave hides; factoring `metric` into `coframe` exposes the local orthonormal frame and its rotation-and-boost `connection`, reducing the gravitational action from second derivatives of `metric` to a quadratic expression in first derivatives of `coframe`. In curved spacetime the two factorizations meet directly, because a relativistic Dirac matter field cannot couple to `metric` alone and requires the local frame `coframe` together with `connection`, the same spacetime map that sits beside internal gauge fields in [The Standard Model](standard_model.md).

Separating out an exact boundary divergence reduces the Einstein curvature action to two quadratic contractions of `connection`, with no second spatial derivatives and no separate clock-rate boundary term, identically in every spacetime dimension.

Around a spinning black hole, that same algebraic `connection` governs how light bends and how its polarization rotates. In a [Kerr formulation comparison](../examples/relativity/kerr/kerr_comparison.ipynb) example and its standalone [coframe Kerr](../examples/relativity/kerr/kerr_coframe.ipynb) notebook, the flat-background gauge theory gravity of Lasenby, Doran and Gull [[1]](#references), metric gravity, and coframe gravity all start from the same curved geometry around a rotating hole. In coframe gravity, the local turning plane built from `connection` rotates both a ray's local direction and its transverse polarization screen together by Lorentz rotors, reproducing the identical lensed accretion disk, gravitational redshift, and rotating polarizer image across all three formulations [[5]](#references).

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

Alongside coordinate slicing, nonlinear evolution also fixes the local rotational freedom of the spatial rulers so neighbouring frames do not drift into arbitrary relative rotations. Restricting the spatial part of `coframe` to a pure stretch with positive stretches along its principal directions removes those redundant rotations while keeping every physical degree of freedom of `metric`. That convention fixes the local spatial orientation to match the coordinates rather than recovering it from `metric`, and together with a forward-pointing clock keeps `coframe.det()` positive as the local spacetime volume factor.

## Local symplectic stepping

Summing the kinetic, curvature, and drift densities across space gives one scalar `hamiltonian` of the canonical fields `(coframe, coframe_momentum, lapse, lapse_momentum, shift, shift_momentum)`. Pairing complementary intrinsic and extrinsic elements implies that differentiating `hamiltonian` with respect to any field lands directly in the space of its canonical partner, so Hamilton's equations turn gradients into time rates with no extra metric conversion. On discrete cells, averaging forward and backward neighbour differences in `field` keeps the coupling compact and reflection-symmetric.

In electromagnetism, kinetic energy depends only on momenta and potential energy depends only on fields, so an explicit leapfrog step alternates cleanly between the two. In nonlinear gravity, geometry multiplies momentum throughout `hamiltonian`, and `shift` couples coordinates directly to momenta. Preserving the symplectic Hamiltonian structure of this coupled system evaluates those rates halfway between the current state and the next state using the implicit midpoint rule, solved locally by iterating across immediate neighbours for a fixed number of passes `n_passes`:

```python
mid_coframe, mid_momentum = coframe, momentum
for _ in range(n_passes):
    grad_coframe, grad_momentum = derivative(hamiltonian)(mid_coframe, mid_momentum)
    mid_coframe = coframe + 0.5 * time_step * (grad_momentum / cell_volume)     # [] Antivector- <- Antivector-
    mid_momentum = momentum - 0.5 * time_step * (grad_coframe / cell_volume)    # [] Vector+ <- Vector+
next_coframe = 2 * mid_coframe - coframe                                        # [] Antivector- <- Antivector-
next_momentum = 2 * mid_momentum - momentum                                     # [] Vector+ <- Vector+
```

The same symmetric midpoint step advances all six geometric fields together in lockstep. Solved exactly, the implicit midpoint map is second-order accurate, time-reversible, and strictly symplectic even where geometry and momentum multiply throughout `hamiltonian`.

An implicit rule ordinarily suggests a global linear solve across all of space. Because every geometric field here propagates causally at the speed of light, stepping below the light-cone bound means each cell influences only its immediate neighbours during a single time step. Those local neighbour passes therefore contract exponentially at a rate determined only by the step-to-spacing ratio, independent of domain size, and each pass updates every cell in parallel from its immediate neighbours alone. Even pass counts cancel the leading odd-order truncation error in pairs, so four to six local passes reach single-precision symplecticity for GPU runs and twelve to fourteen reach double-precision machine roundoff ([Canonical momenta and finite-pass convergence](#appendix-canonical-momenta-and-finite-pass-convergence)).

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

Because the full spacetime geometry evolves from one scalar `hamiltonian`, coupling dynamical matter requires only adding the matter energy density and advancing the enlarged canonical state with the same local midpoint step. For a scalar field `scalar_field` of rest mass `mass` and spacetime gradient `slope`, pairing `slope` through `inverse_metric` gives the covariant action density directly in any dimension, while reflecting `slope` across the time plane `t` turns that Lorentzian pairing into the positive energy density:

```python
matter_lagrangian = -0.5 * spacetime_volume * (
    (slope & inverse_metric(slope)) + (mass * scalar_field) ** 2
)                                                                           # [] Scalar+
matter_density = 0.5 * spacetime_volume * (
    (-(t >> slope) & inverse_metric(slope)) + (mass * scalar_field) ** 2
)                                                                           # [] Scalar+
```

Matter with internal symmetries is modelled by extending spacetime `x+ y+ z+ t-` with orthogonal internal directions of positive square, so internal rotations commute with physical space. In the [dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb) example, adjoining an orthogonal three-dimensional pion isospin space `a+ d+ e+` represents each baryon as a topological winding of an even pion rotor stabilized against collapse by its quartic Skyrme energy. Surrounding the binary with a wider outer vacuum wave region and a spherical absorbing boundary layer lets outgoing radiation escape across many light-crossing times.

<p align="center"><img src="https://media.numga.org/articles/dynamical_gravity_deuteron_wave-759de988.webp" alt="Side-by-side animation of two self-gravitating three-dimensional Skyrmions orbiting inside a curved coordinate grid and fusing into a toroidal baryon-two state on the left, beside the equatorial gravitational potential well and outgoing spiral quadrupole gravitational waves on the right" width="688" /></p>

*Figure: two self-gravitating topological Skyrmions in `x+ y+ z+ t-` joined with orthogonal internal pion isospin `a+ d+ e+`, stepped with four local midpoint passes per step ([dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)). On the left, surface hue shows internal pion orientation while the white reference grid and starfield are ray-traced along [curved null geodesics](#appendix-tracing-light-through-the-optical-metric) as the two unit-baryon solitons spiral inward and settle into a toroidal baryon-two state. On the right, the equatorial slice shows the orbiting gravitational potential well and the outgoing spiral quadrupole gravitational waves.*

Reversing the topological winding of one soliton turns the binary into a baryon–antibaryon pair of net baryon number zero. Gravitational and chiral attraction draw the two solitons together until their opposite windings unwind on contact into an expanding shell of pion and gravitational radiation, relaxing the central clock-rate well back toward empty space.

<p align="center"><img src="https://media.numga.org/articles/dynamical_gravity_annihilation-11e54ea2.webp" alt="Side-by-side animation of a self-gravitating Skyrmion and anti-Skyrmion spiraling together and annihilating into outgoing chiral and gravitational radiation on the left, while the equatorial gravitational potential well relaxes and radiates outward on the right" width="688" /></p>

*Figure: baryon–antibaryon inspiral and annihilation under the same coupled Hamiltonian ([dynamical gravity](../examples/relativity/dynamical_gravity/dynamical_gravity.ipynb)), unwinding opposite topological charges into outgoing pion and gravitational waves while the central gravitational well relaxes.*

Because none of these expressions assumes three spatial dimensions, moving to four spatial dimensions (`x+ y+ z+ w+ t-`) changes only the algebra signature and the single scalar `dimension` in the kinetic term. Wrapping the fourth spatial direction into a small periodic circle turns the same vacuum equations into higher-dimensional Kaluza–Klein gravity with an effective vector potential and self-bound vacuum wave packets, described in [A compact fourth spatial dimension](#appendix-a-compact-fourth-spatial-dimension).

## Conclusion

Describing spacetime directly through its local ruler-and-clock `coframe` puts general relativity on the same first-order footing as electromagnetism in any spacetime dimension. Pulling the local Lorentzian dual `coframe.dual_inverse()` back through `coframe.adjugate()` defines a symmetric curved `metric`, comparing neighbouring coframes defines a first-order `field` that incorporates Newtonian clock slowdown automatically and fixes the frame-turning `connection` algebraically, and the gravitational curvature energy reduces to two quadratic contractions over `connection` with no second spatial derivatives. Around a spinning black hole, that connection matches metric gravity and gauge theory gravity on light bending, gravitational redshift, and polarization transport.

Placing a harmonic coordinate condition inside the same gravitational action promotes local clock rates and spatial coordinate drift to causal wave fields under one conservative Hamiltonian. Iterating the implicit symplectic midpoint step across immediate neighbours converges exponentially in a small, fixed number of local passes independent of domain size, evolving colliding vacuum gravitational waves, self-gravitating three-dimensional matter binaries, higher-dimensional vacuum waves, and curved discrete topologies with identical coordinate-free equations.

## Related work

Describing curved spacetime through local orthonormal frames and their rotation connection goes back to Cartan's moving-frame (tetrad or vielbein) geometry, Kibble's gauge formulation of local Lorentz invariance, and Poincaré gauge theory [[3]](#references), and dropping a boundary divergence from the Einstein–Hilbert action gives Einstein's first-order quadratic connection action. In geometric algebra, Hestenes developed moving-frame curvature calculations and geometric-calculus formulations of gauge gravity [[2]](#references), while Lasenby, Doran and Gull developed flat-background gauge theory gravity on Minkowski spacetime, including horizon-regular Kerr frames [[1]](#references). Its position gauge field and rotation gauge bivector correspond directly to `coframe.adjugate()` and the local spin connection used here, differing in that gauge theory gravity builds on the metric adjoint of spacetime algebra and the second-order curvature bivector rather than a metric-free adjugate and first-order quadratic action. The same first-order quadratic coframe action is also developed in modern teleparallel gravity by Aldrovandi and Pereira, Maluf, Krššák et al., and Bahamonde et al. [[4]](#references), where the coframe derivative is treated as torsion of a flat Weitzenböck connection and yields the same field equations and canonical coframe Hamiltonians up to a boundary term. Here the same action is written directly in terms of the coframe and its Levi-Civita rotation-and-boost connection, using the intrinsic/extrinsic orientation and metric-free regressive pairings of projective geometric algebra [[6]](#references) and keeping local frame rotation explicit for observables such as polarized Kerr ray tracing [[5]](#references).

Canonical gravity in spatial geometry, conjugate momentum, clock rate, and shift follows the ADM formulation of Arnowitt, Deser and Misner, the DeWitt kinetic metric, and canonical tetrad (vierbein) formulations in the time gauge by Schwinger and by Deser and Isham [[7]](#references). Harmonic coordinates go back to De Donder and underpin Pretorius's generalized harmonic numerical relativity [[8]](#references), where hyperbolic Einstein equations are usually integrated with explicit Runge–Kutta methods and added constraint-damping terms. Putting the harmonic gauge directly inside the first-order coframe action keeps the full nonlinear dynamics canonical and makes fixed-point iteration of the implicit symplectic midpoint rule [[10]](#references) strictly local: because every geometric mode travels on the light cone, a small fixed number of parallel neighbour passes converges at a rate independent of domain size, without a global linear solve.

On discrete topologies, spherical Regge calculus [[9]](#references) formulates gravity through edge lengths and dihedral deficit angles and agrees with linearized coframe waves on the 600-cell three-sphere. Gravitating chiral solitons follow Skyrme's baryon model and Bizoń and Chmaj's Einstein–Skyrme solutions [[11]](#references), while compactifying a fourth spatial direction connects to Kaluza–Klein theory, gravitational geons, and dynamical boson stars [[12]](#references).

## Companion documents

* [Extensors through multiple lenses](multiple_lenses.md): how linear and multilinear maps arise from geometric products and transform with their arguments.
* [Why orientation](orientation.md): intrinsic and extrinsic orientation from mirror reflections and positive observables.
* [The regressive product](regressive_product.md): the metric-free pairing across orientations used for geometric contractions and ray velocities.
* [Complementarity](complementarity.md): complementary pairings and duality maps across geometry, mechanics, and physics.
* [Representations](representations.md): choosing the ambient space, grade, and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
* [Discrete differential geometric algebra](ddga.md): calculus and physics on discrete topologies in geometric algebra and extensors.
* [The Standard Model](standard_model.md): matter fields, gauge connections, and internal directions in one real geometric algebra.
* [Phase and rotation](phase_and_rotation.md): separating electromagnetic gauge phase from spin, rest oscillation, and optical duality across particle species.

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

This compact circle shares the geometric origin of rest mass with the mass direction `s+` in [The Standard Model](standard_model.md), where rest mass is likewise modelled as momentum along an orthogonal internal direction, yet the vector potential that arises here is distinct from the Standard Model photon. Translation around a single circle `w+` couples the mixed metric components directly to compact momentum, locking that abelian charge strictly to rest mass, while the compact component along `w+` introduces a massless scalar field. In that joined Standard Model algebra, electric charge is instead modelled by an internal rotation plane orthogonal to `s+`, which decouples charge from rest mass across quarks, electrons, and neutrinos. Joining that algebra with dynamical gravity keeps a single electromagnetic potential in either reading, whether the dynamical metric stays on macroscopic spacetime beside an algebraic internal sector or gauge potentials arise from rotational symmetries of a higher-dimensional curved internal space. The single periodic circle `w+` is the minimal vacuum-gravity prototype of that mechanism.

At larger amplitude, a localized compactified wave slows local clocks by pulling `lapse` below one and swells the compact circle by increasing the `w` component of `metric`, which lowers the energy cost of oscillating around the circle. That double attraction binds a packet of pure vacuum gravitational waves into a self-supporting localized mass, a Kaluza–Klein gravitational geon, whose equilibrium family reaches a sharp maximum-mass turning point separating stable lumps from heavier lumps that collapse under their own weight.

## References

1. [*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran, and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), [*A new form of the Kerr solution*](https://arxiv.org/pdf/gr-qc/9910099) (Chris Doran, *Physical Review D*, Vol. 61, 067503, 2000; `gr-qc/9910099`), and *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003).
2. [*Curvature Calculations with Spacetime Algebra*](https://davidhestenes.net/geocalc/pdf/Curv_cal.pdf) (David Hestenes, *International Journal of Theoretical Physics*, Vol. 25, pp. 581–588, 1986), and [*Gauge Theory Gravity with Geometric Calculus*](https://davidhestenes.net/geocalc/pdf/GTG.w.GC.FP.pdf) (David Hestenes, *Foundations of Physics*, Vol. 35, pp. 903–970, 2005).
3. *Lorentz Invariance and the Gravitational Field* (T. W. B. Kibble, *Journal of Mathematical Physics*, Vol. 2, pp. 212–221, 1961), and *General relativity with spin and torsion: Foundations and prospects* (Friedrich W. Hehl, Paul von der Heyde, G. David Kerlick, and James M. Nester, *Reviews of Modern Physics*, Vol. 48, pp. 393–416, 1976).
4. *Teleparallel Gravity: An Introduction* (Ruben Aldrovandi and José Geraldo Pereira, Springer, 2013), [*The teleparallel equivalent of general relativity*](https://arxiv.org/pdf/1303.3897) (José W. Maluf, *Annalen der Physik*, Vol. 525, pp. 339–357, 2013; `arXiv:1303.3897`), [*Teleparallel Theories of Gravity: Illuminating a Fully Invariant Approach*](https://arxiv.org/pdf/1810.12932) (Martin Krššák, Robert J. van den Hoogen, José G. Pereira, Christian G. Böhmer, and Alan A. Coley, *Classical and Quantum Gravity*, Vol. 36, 183001, 2019; `arXiv:1810.12932`), and [*Teleparallel Gravity: From Theory to Cosmology*](https://arxiv.org/pdf/2106.13793) (Sebastian Bahamonde, Konstantinos F. Dialektopoulos, Celia Escamilla-Rivera, Gabriel Farrugia, Viktor Gakis, Martin Hendry, Manuel Hohmann, Jackson Levi Said, Jurgen Mifsud, and Eleonora Di Valentino, *Reports on Progress in Physics*, Vol. 86, 026901, 2023; `arXiv:2106.13793`).
5. [*Skylight: a new code for general-relativistic ray-tracing and radiative transfer in arbitrary spacetimes*](https://arxiv.org/pdf/2206.06429) (Joaquín Pelle, Oscar Reula, Federico Carrasco, and Carlos Bederian, *Monthly Notices of the Royal Astronomical Society*, Vol. 515, pp. 1316–1327, 2022; `arXiv:2206.06429`), and [*Polarized Image of Equatorial Emission in the Kerr Geometry*](https://arxiv.org/pdf/2105.09440) (Zachary Gelles, Elizabeth Himwich, Michael D. Johnson, and Daniel C. M. Palumbo, *Physical Review D*, Vol. 104, 044060, 2021; `arXiv:2105.09440`).
6. [*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024), and [*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; `arXiv:1101.4542`).
7. [*The Dynamics of General Relativity*](https://arxiv.org/pdf/gr-qc/0405109) (Richard Arnowitt, Stanley Deser, and Charles W. Misner, in *Gravitation: An Introduction to Current Research*, L. Witten, ed., Wiley, 1962; `gr-qc/0405109`), *Quantized Gravitational Field* (Julian Schwinger, *Physical Review*, Vol. 130, pp. 1253–1258, 1963), *Quantum Theory of Gravity. I. The Canonical Theory* (Bryce S. DeWitt, *Physical Review*, Vol. 160, pp. 1113–1148, 1967), and *Canonical Vierbein Form of General Relativity* (S. Deser and C. J. Isham, *Physical Review D*, Vol. 14, pp. 2505–2510, 1976).
8. [*Numerical Relativity Using a Generalized Harmonic Decomposition*](https://arxiv.org/pdf/gr-qc/0407110) (Frans Pretorius, *Classical and Quantum Gravity*, Vol. 22, pp. 425–452, 2005; `gr-qc/0407110`).
9. *General relativity without coordinates* (Tullio Regge, *Il Nuovo Cimento*, Vol. 19, pp. 558–571, 1961), and [*Improved and Perfect Actions in Discrete Gravity*](https://arxiv.org/pdf/0907.4323) (Benjamin Bahr and Bianca Dittrich, *Physical Review D*, Vol. 80, 124030, 2009; `arXiv:0907.4323`).
10. *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations* (Ernst Hairer, Christian Lubich, and Gerhard Wanner, 2nd ed., Springer, 2006).
11. *A Non-Linear Field Theory* (T. H. R. Skyrme, *Proceedings of the Royal Society of London A*, Vol. 260, pp. 127–138, 1961), *A unified field theory of mesons and baryons* (T. H. R. Skyrme, *Nuclear Physics*, Vol. 31, pp. 556–569, 1962), and *Gravitating skyrmions* (Piotr Bizoń and Tadeusz Chmaj, *Physics Letters B*, Vol. 297, pp. 55–62, 1992).
12. [*Zum Unitätsproblem der Physik*](https://arxiv.org/pdf/1803.08616) (Theodor Kaluza, *Sitzungsberichte der Preußischen Akademie der Wissenschaften*, pp. 966–972, 1921; English translation in *International Journal of Modern Physics D*, Vol. 27, 1870001, 2018; `arXiv:1803.08616`), *Quantentheorie und fünfdimensionale Relativitätstheorie* (Oskar Klein, *Zeitschrift für Physik*, Vol. 37, pp. 895–906, 1926), *Klein–Gordon Geon* (David J. Kaup, *Physical Review*, Vol. 172, pp. 1331–1342, 1968), and [*Dynamical Boson Stars*](https://arxiv.org/pdf/1202.5809) (Steven L. Liebling and Carlos Palenzuela, *Living Reviews in Relativity*, Vol. 26, 1, 2023; `arXiv:1202.5809`).
