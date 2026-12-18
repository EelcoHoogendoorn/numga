# The Standard Model

This document describes how to model and simulate particle interactions in the Standard Model using real geometric algebra and extensors. Joining four spacetime dimensions with ten internal dimensions gives a common description of matter and the fields through which it interacts.

The calculations use classical gauge fields and first-quantized matter waves. Within this scope the same algebra that specifies the symmetries of the particles gives wave equations whose physical predictions can be tested numerically.

## Introduction

A magnetic field bends the path of a free electron and splits the spectral lines of a hydrogen atom. At a known momentum the curvature of the path measures the electron's charge, while the line splitting also depends on spin and orbital motion. Both effects follow from a single coupling of the electron wave to the electromagnetic potential.

The same field bends an up quark the other way and leaves a neutrino on a straight path. To describe all three particles together, electric charge has to act differently on different parts of a matter wave. In a real geometric algebra this can be expressed as a rotation in directions orthogonal to spacetime.

The ten internal directions square to plus one and divide into two sets. Rotations within either set commute with rotations in the other set and with spacetime rotations.

| Sector | Basis directions | Examples of physical quantities |
| --- | --- | --- |
| Spacetime | `x+ y+ z+ t-` | Momentum, spin |
| Mass and weak interactions | `s+ a+ d+ e+` | Higgs field, weak isospin |
| Colour and leptons | `r+ g+ b+ u+ v+ w+` | Quark colour, baryon number minus lepton number |

A connection relates a step through spacetime to a rotation. In geometric algebra this relation can be expressed by an extensor [[chapter](multiple_lenses.md)] mapping the step to a bivector, the generator of the rotation. The curvature of the connection measures the rotation around a small patch.

For example, the electromagnetic potential assigns a number to a step and the electromagnetic field assigns a number to a patch. In each case the regressive product [[chapter](regressive_product.md)] pairs an extrinsic field [[chapter](orientation.md)] with an intrinsic element of spacetime. The two numbers scale the same electric charge generator.

```python
connection_step = (potential & step) * electric_charge       # [] Bivector+
curvature_patch = (field & patch) * electric_charge          # [] Bivector+
```

The connection can also rotate the local spacetime frame. The two parts contribute independently to its curvature because spacetime rotations commute with internal rotations.

```python
connection = lorentz_connection + gauge_connection       # [] Bivector+ <- Antivector-
curvature = spacetime_curvature + gauge_curvature        # [] Bivector+ <- Antibivector-
```

Internal rotations need not commute with each other. A charged weak interaction, for instance, can turn an electron into a neutrino, so the order of a weak rotation and an electromagnetic phase rotation matters.

<p align="center"><img src="https://media.numga.org/articles/particles_14d_bivector_atlas-a357d2b5.png" alt="Fourteen-by-fourteen bivector atlas of the joined spacetime, mass-weak, and colour-lepton algebra showing block structure in the upper triangle and active-generator basis-plane support with the four electric-charge planes in the lower triangle" width="803" /></p>

*The upper triangle of the atlas [[code](../examples/standard_model/spectrometer/scenarios.py#L164)] groups the basis planes by the two directions that span them. The lower triangle shows which planes contribute to each generator. Four planes contribute to electric charge [[section](#the-joined-fourteen-dimensional-algebra)].*

Many calculations need only a few of these directions, as an electron of uniform mass uses only one direction for mass and a second for phase. Different configurations of the mass vector `mass_field` distinguish four of the models.

| Behaviour of the mass vector | Physical model | Example calculation |
| --- | --- | --- |
| Uniform `mass * s` | Relativistic electron | [Free propagation](../examples/standard_model/compactified_mass/compactified_mass.ipynb) |
| Variable length in a quartic potential | Higgs field | [Weak boson masses](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb) |
| Direction winding in `sa` | Planar vortex | [Bound levels](../examples/standard_model/compactified_mass/mass_vortex.ipynb) |
| Unit direction winding over a three-sphere | Nuclear pion field | [Light nuclei](../examples/standard_model/nuclear_skyrmions/nuclear_skyrmions.ipynb) |

## An electron

A relativistic electron in an electromagnetic field can be modelled in the six directions `x+ y+ z+ t- s+ a+` as an even multivector `electron`. Its rest mass multiplies the direction `s`, and the electromagnetic potential couples through the plane `sa` in proportion to its charge.

```python
(spacetime_gradient - charge * potential * sa) * electron + electron * (mass * s) == 0   # [] Odd+
```

The spacetime gradient and the potential transform as vectors under a rotation or a boost. The electron transforms by left multiplication with the same rotor. Since the rotor commutes with both `s` and `sa`, every observer obtains the same equation. In particular, rotating the electron's spin leaves its plane of electromagnetic phase [[chapter](phase_and_rotation.md#an-internal-phase-plane)] unchanged.

An observer with unit time direction `t` can use this equation to advance the wave in time [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)]. Multiplication from the left by `t` separates the time derivative `rate` from the spatial part of the gradient.

```python
relative_gradient = t ^ spacetime_gradient                                                           # [] Bivector+
rate = -(relative_gradient - charge * (t * potential) * sa) * electron - t * electron * (mass * s)   # [] Even+
```

The same observer defines a probability density through a duality map [[chapter](complementarity.md)] on even multivectors.

```python
electron_duality = (t >> Even).dual_inverse()                        # [] Even- <- Even+
density = (electron_duality(electron) & electron).select[0]         # [] Scalar+
```

This pairing is positive definite, and the generator of time evolution is skew-adjoint with respect to it, so total probability stays constant in a closed system. The associated current supplies the source for Maxwell's equations.

The effect of the potential can be isolated even where the magnetic field vanishes. In an Aharonov–Bohm experiment [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)] the two halves of an electron pulse pass on opposite sides of an inaccessible flux tube. They encounter no magnetic field along either path, yet the enclosed flux determines their relative phase when they meet.

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-a7ba5c67.webp" alt="Two panels of an electron pulse splitting around a ring on a periodic cubical grid with the right panel mirrored so both meeting points face each other across the centre gap: a bright red constructive peak on the symmetry axis at zero flux on the left, shifting to a dark destructive null between red lobes at half a flux quantum on the right" width="528" /></p>

*The two meeting points face each other across the centre gap. At zero flux the amplitudes add to give a bright peak on the left. At half a flux quantum they arrive in opposite phase, leaving the centre dark on the right.*

The coupling also works in both directions. For two charges and their field [[notebook](../examples/standard_model/two_way_qed/two_way_qed.ipynb)], two approaching pulses generate electromagnetic fields that deflect each other, and reversing one charge reverses the deflection.

<p align="center"><img src="https://media.numga.org/articles/particles_two_way_qed_moller_scattering-262170c7.webp" alt="Two hexagonal chambers showing live two-way retarded electromagnetic scattering: two like-charge electron pulses deflecting away from each other on the left, and opposite-charge pulses bending toward each other on the right" width="530" /></p>

*The dashed lines show the initial paths. Like charges deflect outwards on the left and opposite charges bend towards each other on the right.*

In a uniform magnetic field, the circular motion of an electron quantizes into discrete Landau levels. In the planar calculation [[notebook](../examples/standard_model/compactified_mass/landau_levels.ipynb)], the lowest level holds sixteen states and the next holds thirty-two, matching the multiplicity ratio of a spin factor `g = 2`. Because the spin splitting in squared energy then equals the orbital level spacing, opposite-spin states from neighbouring levels coincide and leave the lowest level unpaired.

An electric well binds the electron even at zero magnetic field. In a planar well [[notebook](../examples/standard_model/fine_structure/fine_structure.ipynb)] a weak magnetic field splits the level with aligned spin and orbital motion while barely splitting the opposing level.

In a three-dimensional Coulomb well, spin–orbit coupling already splits the `2p` levels at zero magnetic field, and a weak field splits each level further. The slopes against field strength give the bound-state Landé factors, and varying the nuclear charge tests how those factors depend on binding strength.

Increasing the field drives the second shell from the anomalous Zeeman regime to the Paschen–Back regime. A `2p` electron prepared with spin up periodically loses much of its spin projection in the weak field. In the strong field its spin stays nearly aligned as the orbital motion decouples.

In a radiating atom [[code](../examples/standard_model/two_way_qed/scenarios.py#L237)] prepared in a superposition of `1s` and `2p` states, the populations remain constant when the electron radiates without experiencing its own radiation field. Including that feedback transfers population from `2p` to `1s`.

In helium [[code](../examples/standard_model/two_way_qed/scenarios.py#L426)], each electron screens the nuclear charge felt by the other, spreading the orbital further from the nucleus than in the bare nuclear field.

Coupling a single bound electron back to its own dynamical field through the two-way staggered scheme [[chapter](discrete_geometric_waves.md#appendix-two-way-field-coupling)] tests both the static and radiative consequences of the Maxwell–Dirac equations. When a bound electron in a harmonic well feels its own electrostatic field, self-repulsion weakens the binding and swells the `1s` orbital monotonically with coupling strength in both the planar calculation [[notebook](../examples/standard_model/self_field/self_field.ipynb)] and the three-dimensional well [[code](../examples/standard_model/self_field/scenarios.py#L133)]. That electrostatic swelling is a known feature of classical Maxwell–Dirac self-interaction [[reference](#ref-12)]. Unlike a non-relativistic spherical ground state, a stationary Dirac `1s` orbital also carries intrinsic spin circulation that sources a permanent magnetic dipole, whose magnetic-to-electric self-energy ratio grows linearly with `(v / c) ** 2`.

A pure excited `2p` eigenstate has a time-independent charge density and static current, so it radiates nothing and remains balanced on an unstable stationary point. Adding a small ground-state amplitude or passing a weak resonant electromagnetic pulse across the atom creates an oscillating electric dipole whose radiation field acts back on the electron. In the two-state approximation, the squared dipole amplitude scales with `p * (1 - p)` for ground-state population `p`, so radiation reaction drives a logistic flow `dp / dt = gamma * p * (1 - p)`. That mechanism produces stationary endpoints at `p = 0` and `p = 1`, self-amplifying growth from a small seed, peak radiation near half transfer and exponential settling in the late-time tail.

Inside an absorbing rim in three dimensions, both full self-field evolution and transverse-only feedback relax a `1s` and `2p` superposition toward `1s`. Isolating radiation reaction with transverse-only feedback tests how the rate `gamma` scales with coupling and frequency. Sweeping the coupling `alpha` increases the decay rate linearly, and sweeping the transition frequency across five relativistic speeds yields a fitted log-log slope of `2.95` against the cubic Larmor scaling `omega ** 3`.

Those two scaling laws connect a simulation run at strong coupling over a handful of oscillations to the regime of physical atoms. Across those five frequencies, the dimensionless coefficient `gamma / (alpha * |d| ** 2 * omega ** 3)` ranges from `1.36` to `2.51`, compared with the continuum value `4 / 3`. Evaluated at the fine-structure constant and dipole moment of hydrogen, that range predicts `2.1` to `3.9` million optical oscillations per `2p` to `1s` lifetime against the measured `3.94` million cycles. Radiation reaction therefore fixes the decay rate once a dipole oscillates, whereas initiating decay from an unperturbed excited state requires a coherence seed or external trigger absent quantized vacuum fluctuations [[reference](#ref-12)].

<p align="center"><img src="https://media.numga.org/articles/self_field_larmor_scaling-6579f42f.png" alt="Three-panel three-dimensional self-field scaling chart showing transverse-only radiative decay rate divided by coupling and squared dipole against transition frequency with fitted log-log slope 2.95 beside the continuum cubic Larmor curve on the left, linear initial decay rate against coupling alpha in the centre, and permanent 1s spin magnetic-to-electric self-energy ratio linear in squared relativistic speed on the right" width="913" /></p>

*On the left, the transverse-only radiative decay rate normalized by coupling and squared dipole yields a fitted log-log slope of `2.95` across five relativistic speeds beside the continuum `(4 / 3) * omega ** 3` curve [[code](../examples/standard_model/self_field/scenarios.py#L719)]. In the centre, the initial decay rate grows linearly with `alpha`. On the right, the ratio of permanent `1s` spin magnetic self-energy to electric self-energy rises linearly with `(v / c) ** 2`.*

Further three-dimensional tests of this coupled system [[appendix](#appendix-self-interacting-electron-tests)] cover logistic collapse across three orders of magnitude in initial admixture and resonant triggering from pure `2p`. They also examine Breit's bound `g`-factor reduction, helical emission in an external magnetic field, and radiative bonding and spin–spin coupling in a double well.

| Physical effect | Comparison | Calculation |
| --- | --- | --- |
| Free propagation | `energy ** 2 == momentum ** 2 + mass ** 2` for five mass directions | [compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb) |
| Planar Landau levels | Lowest band near rest energy with half the multiplicity of the next, as for `g = 2` | [Landau levels](../examples/standard_model/compactified_mass/landau_levels.ipynb) |
| Spin–orbit splitting | Opposite signs for electric and mass wells, cancellation at equal strengths | [electric and mass wells](../examples/standard_model/compactified_mass/spin_orbit.ipynb) |
| Trembling motion | Oscillation in a superposition of opposite energies, steady motion for one sign | [Zitterbewegung](../examples/standard_model/compactified_mass/zitterbewegung.ipynb) |
| Relativistic fine structure | Sommerfeld `2p` splitting and four Landé factors of bound states against the Breit values | [fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb), [3D Coulomb spectrum](../examples/standard_model/fine_structure/numerical.py#L453) |
| Zeeman to Paschen–Back crossover | Crossing of opposite parities, avoided crossing within `2p`, spin decoupling | [fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb), [field sweep](../examples/standard_model/fine_structure/scenarios.py#L111) |
| Aharonov–Bohm interference | Central null at half a flux quantum, maximum at one quantum | [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) |
| Retarded scattering | Repulsion and attraction relative to free motion, Gauss's law | [two charges and their field](../examples/standard_model/two_way_qed/two_way_qed.ipynb), [colliding pulses](../examples/standard_model/two_way_qed/scenarios.py#L335) |
| Radiation | The `2p` population falls with feedback and stays constant in the one-way control | [radiating atom](../examples/standard_model/two_way_qed/scenarios.py#L237), [population check](../examples/standard_model/two_way_qed/scenarios.py#L626) |
| Helium screening | Larger root mean square orbital radius with screening than in the field of the bare nucleus | [two electrons](../examples/standard_model/two_way_qed/scenarios.py#L426), [radius check](../examples/standard_model/two_way_qed/scenarios.py#L640) |
| Self-field equilibrium | Electrostatic `1s` swelling and permanent spin magnetic ratio scaling with `(v / c) ** 2` | [self-interacting electron](../examples/standard_model/self_field/self_field.ipynb), [3D equilibrium](../examples/standard_model/self_field/scenarios.py#L133) |
| Larmor scaling | Transverse-only rate linear in `alpha` with frequency slope `2.95`, recovering the order of magnitude of the hydrogen lifetime | [3D Larmor sweep](../examples/standard_model/self_field/scenarios.py#L719) |
| Logistic collapse | Softened Coulomb decays across three orders of magnitude in initial admixture collapsing onto one curve | [3D logistic sweep](../examples/standard_model/self_field/scenarios.py#L988) |
| Triggered decay and helicity | Resonant pulse triggering from pure `2p`, Breit `g` reduction and helical `2p` emission | [triggered decay](../examples/standard_model/self_field/scenarios.py#L464), [Zeeman dynamics](../examples/standard_model/self_field/scenarios.py#L580) |
| Double well and two spins | Radiative bonding into `sigma_g`, Fermi-contact to dipole sign flip and live two-electron energy | [3D double well](../examples/standard_model/self_field/scenarios.py#L857) |

In group notation the phase rotations in `sa` form the electromagnetic group $\mathrm{U}(1)$.

## Weak forces and mirror asymmetry

In the electroweak model the mass of an electron depends on the value of the Higgs field. This field is a vector in `s+ a+ d+ e+`, with a quartic potential that favours a particular length. Choosing the vacuum direction along `s` recovers the uniform mass term of the electron. An oscillation in the length of the vector describes a Higgs boson.

The masses of the weak bosons depend on how their rotations displace this vacuum vector. Multiplication by the internal volume `sade` leaves three independent rotation generators unchanged and reverses the other three, forming two commuting triples. The weak interaction couples to one triple and the Higgs hypercharge to one generator of the other.

The commutator of a generator with the vacuum vector gives the infinitesimal displacement. Its squared length measures the energy cost of the rotation, and pulling this measure back through the adjugate [[chapter](adjugate.md)] gives a stiffness on the four gauge generators.

The weak and hypercharge couplings set the weights for this stiffness, giving an eigenvalue problem [[notebook](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb)] with one zero mode. A rotation in `de` leaves `s` fixed, so the photon stays massless. Two modes share one mass for the charged `W` bosons, and the fourth gives the heavier neutral `Z` boson.

<p align="center"><img src="https://media.numga.org/articles/electroweak_higgs_mass_waves-73c9b257.webp" alt="Four-lane live nonlinear gauge-Higgs wave animation showing a light-cone photon pulse beside massive Klein-Gordon wakes for W, Z, and the radial Higgs boson" width="560" /></p>

*The photon pulse at the top travels on the light cone, while the `W`, `Z` and Higgs pulses below leave oscillating wakes whose frequencies across wavelengths match the masses inferred from field energy.*

The different couplings of the two triples also distinguish a fermion from its mirror image. The charged weak generators mix the left-handed electron and neutrino. Reflecting either state in a spatial mirror gives a right-handed state on which these generators vanish.

In a mirror experiment [[notebook](../examples/standard_model/electroweak_higgs/weak_handedness.ipynb)], a wave packet and its mirror image cross the same region of charged weak field. The field converts the left-handed packet almost entirely into the other member of the doublet while its mirror image passes through unchanged. A neutral weak field deflects either packet while preserving its identity.

| Physical effect | Comparison | Calculation |
| --- | --- | --- |
| Gauge boson masses | Massless photon, equal `W` masses, `mass_Z == mass_W / cos(mixing_angle)`, custodial ratio `1` | [electroweak symmetry breaking](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb) |
| Higgs oscillations | Massive radial mode and three angular modes coupled to the weak fields | [the Higgs boson](../examples/standard_model/electroweak_higgs/higgs_boson.ipynb) |
| Charged weak interaction | Over 99.5% conversion of the left-handed packet, zero for its mirror image | [weak handedness](../examples/standard_model/electroweak_higgs/weak_handedness.ipynb) |
| Neutral weak interaction | Drift proportional to the vector coupling, no change of flavour | [neutral currents](../examples/standard_model/electroweak_higgs/neutral_currents.ipynb) |
| Dirac neutrino mass | Right-handed fraction near `(1 - speed) / 2` for negative helicity in units with `c = 1` | [neutrino mass](../examples/standard_model/electroweak_higgs/neutrino_mass.ipynb) |

In group notation the two triples generate $\mathrm{SU}(2)_L$ and $\mathrm{SU}(2)_R$ in $\mathrm{Spin}(4)$. On the Higgs field the electroweak group $\mathrm{SU}(2)_L \times \mathrm{U}(1)_Y$ acts through the left triple and the third right generator. The vacuum preserves $\mathrm{U}(1)_{\mathrm{em}}$.

## Quark colour and the electron beside it

A quark can change colour under the strong interaction, yet three quarks together can form a colourless baryon. Requiring that colour state to remain unchanged identifies the generators of the strong interaction.

Each colour has two real components, giving three pairs of directions `(r, u)`, `(g, v)` and `(b, w)`. The three pairs together define a common phase generator `colour_phase`. Pairing the join of three quarks with a volume element [[notebook](../examples/standard_model/colour_charge/eight_gluons.ipynb)] gives one real component of their colourless amplitude.

An infinitesimal rotation changes that volume element by its commutator with the generator. The map `stabilizer` gives this change for any bivector. Pairing the bivector with its image under `obstruction` gives the squared size of the change.

```python
colour_phase = ru + gv + bw                                                     # [] Bivector+
baryon_volume = rgb - rvw - ugw - uvb                                           # [] Trivector+
stabilizer = Bivector.commutator(baryon_volume)                                 # [] Trivector+ <- Bivector+
obstruction = stabilizer.adjugate()(stabilizer.dual())                          # [] Antibivector- <- Bivector+
```

Of the fifteen independent generators in six dimensions, eight leave `baryon_volume` unchanged and form the eight gluon generators. All eight commute with `colour_phase`, though they need not commute with one another.

This non-commutativity appears directly in a collision of two gluon pulses [[notebook](../examples/standard_model/qcd_dynamics/qcd_dynamics.ipynb)]. One pulse mixes red and green while the other mixes green and blue, so their commutator generates a red–blue wave where they overlap. Evolving the same pulses without the commutator leaves that third component empty.

The same eight generators arise in a fourth-colour model [[notebook](../examples/standard_model/fourth_colour/fourth_colour.ipynb)] where a lepton adds a fourth pair of directions `(l, p)`. Fifteen independent generators preserve the resulting four-particle volume. Eight also preserve the three-quark volume, six mix quarks with leptons and one measures baryon number minus lepton number, `B - L`.

Since `B - L` commutes with every colour rotation, it assigns the same phase rate to all three quark colours. Preserving the four-particle volume requires the four rates to sum to zero. Assigning the lepton a rate of `-1` therefore fixes each quark at `+1/3`, and combining half of `B - L` with weak isospin `+1/2` or `-1/2` yields the quark charges `+2/3` and `-1/3` [[notebook](../examples/standard_model/fourth_colour/charge_thirds.ipynb)].

Summing the cubes of `B - L` over left-handed states minus right-handed states vanishes only with the right-handed neutrino included, shifting to `-1` if it is omitted. Its omission leaves the hypercharge sums unchanged because the right-handed neutrino has zero hypercharge.

| Colour interaction | Result | Calculation |
| --- | --- | --- |
| Three-quark volume | Squared changes `0`, `4`, `12` with multiplicities `8`, `6`, `1` | [eight gluons](../examples/standard_model/colour_charge/eight_gluons.ipynb) |
| Colour charges | Opposite quark and antiquark triangles, six gluon transitions | [colour charges](../examples/standard_model/colour_charge/colour_charges.ipynb) |
| One-gluon exchange | Singlet and antitriplet attraction (`4/3`, `2/3`), octet and sextet repulsion (`1/6`, `1/3`) | [colour binding](../examples/standard_model/colour_charge/colour_binding.ipynb) |
| Gluon collision | Red–blue component only with the commutator | [live colour dynamics](../examples/standard_model/qcd_dynamics/qcd_dynamics.ipynb) |
| Quarks and gluons | Colour transfer, Gauss's law and gauge invariance of the singlet density | [quark–gluon scattering](../examples/standard_model/qcd_dynamics/quark_gluon_scattering.ipynb), [three quarks](../examples/standard_model/qcd_dynamics/three_quarks.ipynb) |
| Lepton as fourth colour | Eight gluon generators, six mixing generators and one `B - L` generator | [fourth colour](../examples/standard_model/fourth_colour/fourth_colour.ipynb) |
| Charge balances | Neutral hydrogen, cancelling hypercharge sums and cubic `B - L` balance | [charge thirds](../examples/standard_model/fourth_colour/charge_thirds.ipynb) |

In group notation the rotations in six dimensions give $\mathrm{Spin}(6) \simeq \mathrm{SU}(4)$. Its four-dimensional complex spinor representation of one chirality describes the three colours and a lepton. The subgroup preserving the three-quark volume is $\mathrm{SU}(3)_C$, with quadratic Casimirs $C_F = 4/3$ and $C_A = 3$.

## Nuclei and atoms

The classical gluon calculation describes colour exchange but supplies no mechanism for confinement at the scale of a nucleus. A model of nuclear binding can start from the energy of the pion field.

In the Skyrme model the pion field takes values on a three-sphere. The unit direction of a four-component mass vector takes values on precisely this sphere. With a common direction far from the nucleus, the field can wrap the sphere a whole number of times. The signed number of coverings gives the baryon number `B`.

A quark moving in this background obeys the same wave equation as the electron, with a mass vector whose direction varies from place to place.

```python
(spacetime_gradient - charge * potential * sa) * quark + quark * (mass * mass_direction) == 0   # [] Odd+
```

The mass term applies a pion rotation in opposite senses to the even and odd spacetime grades of the quark wave. Comparing two mass fields of constant length [[code](../examples/standard_model/compactified_mass/scenarios.py#L114)] isolates the effect of winding. At every radius both vectors make the same angle with `s`, while only one turns across each spherical shell.

With zero electric potential, increasing the radius [[code](../examples/standard_model/compactified_mass/scenarios.py#L458)] brings the two quark levels nearest zero to exchange signs in the wound field. In the unwound field those levels stay wide apart.

Reflecting the wound field [[code](../examples/standard_model/compactified_mass/mirror_baryon_scenarios.py#L326)] flips the baryon number from `+1` to `-1` while leaving the pair of ordinary energies identical across all 21 sampled radii. Reading the phase rotation relative to handedness distinguishes the two windings through a single chiral energy [[code](../examples/standard_model/compactified_mass/core.py#L159)] for each pair. As the radius increases, that chiral energy rises through zero for the baryon and falls through zero for its mirror image [[chapter](direction_of_mass.md#bound-quark-states)].

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_electron_to_baryon-778f6821.webp" alt="Side-by-side live animation showing a relativistic orbiting electron on the left, coloured by its wave components, beside a valence quark bound inside a toroidal Skyrmion baryon on the right, coloured by the local mass direction" width="604" /></p>

*An electric potential binds an electron of uniform mass on the left, while a mass direction winding twice around the three-sphere binds a quark in a toroidal nucleus on the right, using the compactified-mass model [[notebook](../examples/standard_model/compactified_mass/compactified_mass.ipynb)] and its three-dimensional scene [[code](../examples/standard_model/compactified_mass/scenarios.py#L505)]. Colour shows the electron wave components on the left and the pion orientation on the right.*

The shape of a nucleus can itself be calculated by minimizing the pion field energy at fixed winding. For example, two nucleons [[notebook](../examples/standard_model/nuclear_skyrmions/two_nucleons.ipynb)] with aligned internal orientations repel, whereas turning one through half a turn in isospin space makes them attract and merge into a torus of equal winding.

<p align="center"><img src="https://media.numga.org/articles/nuclear_binding_polyhedra-679ea030.png" alt="Two-by-three gallery of relaxed topological nuclei coloured by pion orientation showing B equals 1 sphere, B equals 2 torus, and B equals 3 tetrahedron on the top row, and B equals 4 cube, B equals 7 hollow dodecahedron, and B equals 12 fullerene cage on the bottom row" width="776" /></p>

*The relaxed nuclei [[notebook](../examples/standard_model/nuclear_skyrmions/nuclear_binding.ipynb)] have baryon numbers `1`, `2` and `3` in the top row and `4`, `7` and `12` below, coloured by pion orientation, with energy per nucleon falling from the single nucleon to the cube at `B = 4`.*

<p align="center"><img src="https://media.numga.org/articles/skyrmion_universe_li7-bb122266.webp" alt="Side-by-side periodic animation of a hollow lithium-7 dodecahedron Skyrmion nucleus vibrating through one period of its lowest bound normal mode: hard pion-coloured baryon isosurface with open pentagonal windows on the left beside signed blue-gold Derrick virial pressure on the right" width="644" /></p>

*The hollow lithium-7 configuration on the left oscillates through one period of its lowest bound vibrational mode [[notebook](../examples/standard_model/nuclear_skyrmions/struck_nucleus.ipynb)]. The pressure on the right shows inward tension in blue surrounding outward pressure in gold.*

Adding the third component of isospin to `B / 2` gives the electric charge of the nucleus, and the distribution of that charge matters even at fixed total charge. In a model hydrogen atom [[notebook](../examples/standard_model/atoms/atoms.ipynb)], increasing the proton radius raises the `2s` level relative to the three `2p` levels, which stay degenerate.

The planar hydrogen molecular ion [[notebook](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)] illustrates how an electron shared by two protons binds them. In the symmetric orbital the two contributions add between the protons, whereas in the antisymmetric orbital they cancel along the bisecting line.

In a neutral three-dimensional hydrogen molecule [[code](../examples/standard_model/hydrogen_molecule/scenarios.py#L324)], both electrons occupy the same spatial orbital. Across five proton separations, only the symmetric orbital produces a bound energy minimum below two isolated hydrogen atoms, while the antisymmetric orbital stays repulsive.

<p align="center"><img src="https://media.numga.org/articles/hydrogen_molecule_bonding_vs_antibonding-f56405bd.webp" alt="Side-by-side live three-dimensional simulation of two faintly visible grey topological Skyrmion protons coupled two-way to a volumetric electron cloud coloured by its wave components: on the left a symmetric bonding bridge pulls the two protons inward into a covalent well, while on the right an antisymmetric antibonding cloud opens a dark central nodal plane and pushes the protons apart" width="362" /></p>

*Both pairs of protons start with the same inward speed in the hydrogen-molecule model [[notebook](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)] and its three-dimensional scene [[code](../examples/standard_model/hydrogen_molecule/scenarios.py#L547)]. On the left the protons draw together as electron density builds up between them, whereas on the right a nodal plane in the electron wave pushes them apart.*

| System | Comparison | Calculation |
| --- | --- | --- |
| Planar mass vortex | Zero, one and two groups of eight states near zero for winding magnitudes `0`, `1`, `2` | [mass vortex](../examples/standard_model/compactified_mass/mass_vortex.ipynb) |
| Quark spectrum | A pair of levels meet near zero for `B = 1` and stay apart for `B = 0` | [compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb), [radius sweep](../examples/standard_model/compactified_mass/scenarios.py#L458) |
| Mirror baryons | Equal ordinary energies and opposite chiral energies for `B = +1` and `B = -1` | [mirror comparison](../examples/standard_model/compactified_mass/mirror_baryon_scenarios.py#L326) |
| Nuclear binding | Faddeev bound, lower energy per nucleon up to `B = 4`, higher Coulomb energy in helium-3 than tritium | [light nuclei](../examples/standard_model/nuclear_skyrmions/nuclear_skyrmions.ipynb), [nuclear binding](../examples/standard_model/nuclear_skyrmions/nuclear_binding.ipynb), [mirror nuclei](../examples/standard_model/nuclear_skyrmions/binding_scenarios.py#L687) |
| Two nucleons and nuclear recoil | Repulsion or fusion according to relative orientation, winding conserved in recoil | [two nucleons](../examples/standard_model/nuclear_skyrmions/two_nucleons.ipynb), [a struck nucleus](../examples/standard_model/nuclear_skyrmions/struck_nucleus.ipynb) |
| Charged nuclei | Proton, neutron and helium-4 charges `1`, `0`, `2` and Gauss's law | [charged nuclei](../examples/standard_model/nuclear_skyrmions/charged_nuclei.ipynb) |
| Finite nuclear size | `1s < 2p < 2s < mass`, increasing `2s–2p` splitting | [atoms](../examples/standard_model/atoms/atoms.ipynb) |
| Radiating helium | Zero total charge, radiation from a `1s + 2p` superposition | [a radiating atom](../examples/standard_model/atoms/radiating_atom.ipynb) |
| Hydrogen molecule | Symmetric bonding minimum below two atoms, repulsive antibonding curve, attraction versus repulsion of moving protons | [planar ion](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb), [3D binding](../examples/standard_model/hydrogen_molecule/scenarios.py#L491), [binding criterion](../examples/standard_model/hydrogen_molecule/scenarios.py#L381) |
| Diatomic orbitals | Bonding and antibonding `1s` levels, spin–orbit splitting of `2p`, avoided crossing | [molecular orbitals](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb), [3D spectrum](../examples/standard_model/molecular_orbitals/scenarios.py#L623) |

## The joined fourteen-dimensional algebra

A wave in the joined algebra can carry a whole generation of fermions [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] through spacetime. The electron and neutrino supply two states of each handedness while the up and down quarks add three colours each, giving sixteen matter states and sixteen antiparticles.

For an isolated electron the electric charge entered as a number multiplying a phase plane, whereas for the whole generation a single bivector acts on every state. It combines the third components of left and right weak isospin with half the difference between baryon and lepton number.

```python
weak_isospin_left = 0.25 * (sa + de)                                                  # [] Bivector+
weak_isospin_right = -0.25 * (sa - de)                                                # [] Bivector+
baryon_minus_lepton = -(1 / 3) * (ru + gv + bw)                                       # [] Bivector+
electric_charge = weak_isospin_left + weak_isospin_right + 0.5 * baryon_minus_lepton  # [] Bivector+
```

The two contributions in `sa` cancel, leaving `electric_charge = 0.5 * de - (ru + gv + bw) / 6`. One electromagnetic angle thus determines rotations in four mutually orthogonal planes. All four commute with the Higgs direction `s`, so multiplication by `s` pairs left and right states of equal charge.

The plane `sa` still serves to measure phase on each state [[chapter](phase_and_rotation.md#electric-charge-across-a-generation)] by multiplication from the right. On the electron the weak and colour terms each contribute `-1/2` in these units, giving `electric_charge * electron == -electron * sa`. On the neutrino the contributions are `+1/2` and `-1/2`, giving `electric_charge * neutrino == 0`.

In a magnetic spectrometer [[notebook](../examples/standard_model/spectrometer/spectrometer.ipynb)] four wave packets enter the same magnetic field with equal momentum. The entry and exit points of each packet give the signed curvature of its path. Dividing by the magnitude of the electron's curvature gives a measurement of charge in elementary units. The up quark, neutrino, down quark and electron follow paths with relative curvatures close to `+2/3`, `0`, `-1/3` and `-1` respectively.

<p align="center"><img src="https://media.numga.org/articles/spectrometer_spectrometer-bb31e140.webp" alt="Three-panel live animation of the fourteen-dimensional magnetic spectrometer showing four-charge Lorentz fanning on the left, chiral weak-barrier conversion bending down quarks upward in the centre, and red-to-green gluon colour rotation leaving electrons unaffected on the right" width="796" /></p>

*The four particle tracks [[code](../examples/standard_model/spectrometer/scenarios.py#L174)] separate on the left. In the middle a weak field converts a left-handed down quark into an up quark, reversing its bend. On the right a gluon field turns a red quark green without changing its path.*

The difference between the two barriers follows from the commutators. All eight gluon generators commute with electric charge, so a change of colour preserves the curvature of a track. The charged weak generators connect states whose charges differ by one unit. The right-handed down quark is unaffected by the weak barrier and keeps bending in its original direction.

A dynamical weak field can carry the compensating charge. In a three-dimensional calculation [[notebook](../examples/standard_model/toy_universe/electron_to_neutrino.ipynb)] an electron wave partly converts into a neutrino wave. The combined charge of matter and field stays constant during the conversion.

| Property | Comparison | Calculation |
| --- | --- | --- |
| Electric charge | Four charge values across sixteen matter states, opposite signs for their antiparticles | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Internal symmetries [[appendix](#appendix-relation-to-grand-unified-group-theory)] | Twelve common generators, `Z_6` rotor identity, mixing ratio `3/8` for isotropic coupling | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Handedness | Spacetime and internal chirality paired on all 32 states | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Magnetic spectrometer | Relative path curvatures, reversal after weak conversion, unchanged bend after colour rotation | [magnetic spectrometer](../examples/standard_model/spectrometer/spectrometer.ipynb) |
| Dynamical weak and colour fields | Charge conservation in electron conversion, colour transfer beside a bound electron | [electron to neutrino](../examples/standard_model/toy_universe/electron_to_neutrino.ipynb), [atom with quark](../examples/standard_model/toy_universe/atom_with_quark.ipynb) |

Because spacetime rotations commute with all ten internal directions, the spacetime half `lorentz_connection` sits beside `gauge_connection` inside the same `connection` map without mixing with internal gauge fields. In coframe gravity [[chapter](coframe_gravity.md#neighbour-mismatch-and-the-connection)], the exterior derivative of the coframe determines `lorentz_connection` algebraically, and up to a boundary term the gravitational action is quadratic in this connection.

## Conclusion

The Standard Model can be framed in a single real geometric algebra with extensors and tested directly in simulation against known physical relations. Because spacetime spin, electromagnetic phase, weak isospin and quark colour each have an explicit real bivector generator in the same algebra, no complex imaginary unit enters. Their commutation relations, charge assignments and mirror transformations follow directly from the geometric product.

Writing both the symmetry generators and the wave equations in one algebra also lets charges and masses be checked dynamically as well as algebraically. Electric charges read from the phase generator match path curvatures in a magnetic field. Weak boson masses read from the Higgs vacuum stiffness match the masses inferred from the dispersion of propagating waves. Within the scope of classical gauge fields and first-quantized matter, one real formulation carries the algebra straight into runnable simulations.

## Related work

Expressing the Dirac equation in real spacetime algebra with right multiplication by a fixed timelike vector for mass and a fixed spatial plane for phase was developed by Hestenes [[reference](#ref-1)]. That eight-component equation represents a single electron, with left spacetime rotations commuting with the right phase action. Moving mass and phase into internal directions [[chapter](phase_and_rotation.md#a-spacetime-phase-plane)] allows a common generator for charged and neutral particles, while the full even multivector of the six-dimensional electron model carries four equivalent copies.

Describing relativistic fermions by inhomogeneous differential forms goes back to Ivanenko, Landau and Kähler, and the corresponding lattice and simplicial equations are studied by Becher, Joos, Rabin and Catterall [[reference](#ref-2)]. The geometric derivative of discrete differential geometric algebra [[chapter](ddga.md)] likewise acts across cell grades.

Unitary Lie algebras can be realized as bivectors preserving a symplectic two-form inside real Clifford algebras, as shown by Doran, Hestenes, Sommen and Van Acker [[reference](#ref-3)]. Clifford and division algebra descriptions of particle symmetries include work by Chisholm and Farwell, Trayling and Baylis, Furey and Lasenby [[reference](#ref-4)].

The relation between the internal rotations and grand unified group theory [[appendix](#appendix-relation-to-grand-unified-group-theory)] connects directly to the five-bit construction of Baez and Huerta [[reference](#ref-8)]. Including both spacetime and internal rotations inside a fourteen-dimensional spin group is studied by Nesti and Percacci [[reference](#ref-9)]. Other approaches to gravity through local rotations include those of Lasenby, Doran and Gull and of MacDowell and Mansouri [[reference](#ref-9)].

Modelling baryons as topological solitons of a pion field goes back to Skyrme, and multi-Skyrmions were constructed from instanton holonomies by Atiyah and Manton [[reference](#ref-5)]. Their polyhedral shapes are described through rational maps by Houghton, Manton and Sutcliffe [[reference](#ref-5)]. The contribution of bound valence quarks to baryon stability is studied by Kahana, Ripka and Soni [[reference](#ref-6)].

The distinction between intrinsic and extrinsic orientation and their regressive pairing follows Dorst and Gunn [[reference](#ref-7)].

Treating rest mass as momentum in an internal direction relates the electron equation to Kaluza–Klein theory. A compact circle admits a tower of harmonics, while on a two-cell loop [[chapter](discrete_geometric_waves.md#compact-directions)] only the alternating mode acquires a mass. Related constructions include gauge–Higgs unification and the two-sheet geometry of Connes and collaborators [[reference](#ref-10)].

A calculation of mass from localization on separated walls [[notebook](../examples/standard_model/domain_wall/mass_from_distance.ipynb)] follows work by Kaplan and by Arkani-Hamed and Schmaltz [[reference](#ref-11)]. A model of three generations from magnetic flux through an internal torus [[notebook](../examples/standard_model/three_generations/three_generations.ipynb)] follows Cremades, Ibáñez and Marchesano [[reference](#ref-11)].

Classical Maxwell–Dirac self-interaction, including electrostatic swelling and semiclassical radiation reaction without quantized vacuum fluctuations, is examined by Lv and collaborators and by Li and collaborators [[reference](#ref-12)].

## Companion documents

- [Why orientation](orientation.md): intrinsic and extrinsic orientation in geometric algebra.
- [The regressive product](regressive_product.md): the metric-free pairing of complementary grades.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity.
- [Complementarity](complementarity.md): regressive pairings, duality maps and adjugates across geometry and physics.
- [Discrete differential geometric algebra](ddga.md): the geometric derivative on discrete topologies.
- [Discrete geometric waves](discrete_geometric_waves.md): explicit staggered leapfrog stepping for first-order wave equations, edge rotors and compact mass directions.
- [Geometry and quantities](thermodynamics.md): extending spacetime with additional physical directions for coupled transport.
- [Phase and rotation](phase_and_rotation.md): separating electromagnetic phase from rest oscillation, spatial spin and electric–magnetic duality.
- [The direction of mass](direction_of_mass.md): fermion binding from spatial variation of the internal mass direction at constant rest mass.
- [Coframe gravity](coframe_gravity.md): the gravitational action and a local symplectic integrator.

Two interactive WebGPU simulations run in the browser:

- [Three-sphere nuclear Skyrmions](../examples/standard_model/nuclear_skyrmions/skyrmion_universe_webgpu.html): live response of a topological nucleus to a local impulse.
- [Fourteen-dimensional toy universe](../examples/standard_model/toy_universe/toy_universe_webgpu.html): matter waves coupled to weak and colour fields.

## Appendix: relation to grand unified group theory

A generation of fermions admits a particularly economical description in terms of five bits. In the exterior algebra $\Lambda(\mathbb C^5)$, each of five basis vectors is either present in a blade or absent, a construction developed by Baez and Huerta [[reference](#ref-8)]. Two bits describe weak states and three describe colour, giving 32 possibilities for the sixteen matter states and their antiparticles.

The same labels [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] can be read from rotations in the ten internal directions. Joining these rotations to spacetime also allows a comparison with the fourteen-dimensional construction of Nesti and Percacci [[reference](#ref-9)].

### Five commuting rotations

In the real algebra of the ten internal directions, four commuting elements of square one select the states of a generation. Multiplying arbitrary elements by the following projector on the right gives a left ideal of 64 real dimensions.

```python
projector = (1 - sade) * (1 - rugv) * (1 - rubw) * (1 - deru) / 16   # [] Even+
```

Right multiplication by `sa` pairs these dimensions into 32 phase planes. On a basis state each of five commuting generators acts from the left as either plus or minus this right multiplication. The two signs give the values one and zero of the corresponding bit. The last column gives the change in electric charge when the bit goes from zero to one.

| Bit in the exterior algebra | Internal directions | Generator | Change in charge |
| --- | --- | --- | --- |
| `u` (weak up) | `(d, e)` | `de` | `+1` |
| `d` (weak down) | `(s, -a)` | `-sa` | `0` |
| `r` (red) | `(r, u)` | `ru` | `-1/3` |
| `g` (green) | `(g, v)` | `gv` | `-1/3` |
| `b` (blue) | `(b, w)` | `bw` | `-1/3` |

On the vacuum `4 * drgb * projector` all five signs are negative. Writing each sign as `2 * bit - 1` gives the charge assignments of Baez and Huerta [[reference](#ref-8)]. For example, with `colours = bit_r + bit_g + bit_b` the electric charge is `bit_u - colours / 3`. The third components of left and right isospin are `(bit_u - bit_d) / 2` and `(bit_u + bit_d - 1) / 2` respectively.

Changing just the weak down bit interchanges the left and right states of a particle while preserving its electric charge. In the real algebra multiplication by the Higgs direction `s` anticommutes with `-sa` and commutes with the four other generators.

### Matter and handedness

The five bits give two ways of dividing the states in half [[reference](#ref-8)]. The colour volume `rgbuvw` distinguishes matter from antimatter, while the full internal volume `sadergbuvw` distinguishes the two handednesses. In each case the sign is read relative to right multiplication by `sa`.

Charge conjugation acts by right multiplication by `sdrgb`. This commutes with every left action but reverses the sense of the reference phase, so the eigenvalues of the diagonal charge generators reverse together.

These distinctions have consequences for proposed interactions that mix quarks and leptons. For example, the Pati–Salam generator `0.5 * (gb - vw)` maps a left-handed red up quark to a neutrino up to a sign. The $\mathrm{SU}(5)$ generator `0.5 * (dg + ev)` maps the same initial state to an antiquark. Both preserve internal chirality, but only the first preserves the distinction between matter and antimatter.

### The common generators

The 45 independent generators of $\mathrm{Spin}(10)$ can be tested for two symmetries. Of these, 25 preserve the sum `-sa + de + ru + gv + bw`, and removing that common phase leaves the 24 generators of $\mathrm{SU}(5)$. Independently, 21 preserve the volume `sade` and hence the division into four weak and six colour directions, forming the Pati–Salam algebra $\mathfrak{so}(4) \oplus \mathfrak{so}(6)$.

Intersecting those two subspaces leaves a twelve-dimensional algebra that coincides with the Standard Model algebra $\mathfrak{u}(1)_Y \oplus \mathfrak{su}(2)_L \oplus \mathfrak{su}(3)_C$ [[reference](#ref-8)]. Projecting each basis onto the other [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] verifies that the two spaces span the exact same twelve generators.

The common group also has a discrete identification. A product of three rotors [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] combines a hypercharge rotation with a weak and a colour rotation. Each differs from the identity, yet their product is the identity, representing a generator of the $\mathbb Z_6$ kernel in the quotient $G_{\mathrm{SM}}/\mathbb Z_6$ [[reference](#ref-8)].

<p align="center"><img src="https://media.numga.org/articles/particles_14d_sectors_and_slices-ac538549.png" alt="Two-panel architectural map showing the forty-five-bivector Spin(10) intersection of SU(5) and Pati-Salam into the twelve-plane Standard Model on the left, and the active slice ladder from four to fourteen dimensions alongside three joined spacetime-by-internal crossings on the right" width="803" /></p>

*On the left, twelve generators are common to both algebras, twelve belong only to the first, nine only to the second and twelve to neither. The right panel [[code](../examples/standard_model/spectrometer/scenarios.py#L164)] shows which directions enter the individual calculations and how the internal and spacetime sectors interact.*

### Weak mixing angle

A common normalization of all internal rotations gives a specific value for the weak mixing angle. In the convention `hypercharge = 2 * weak_isospin_right + baryon_minus_lepton`, electric charge is left isospin plus half the hypercharge. The regressive pairing [[chapter](regressive_product.md)] of each bivector with its dual measures the relative weights of these terms.

```python
internal_vacuum = InternalBivector.dual()                                       # [] Antibivector- <- Bivector+
weak_weight = weak_isospin_left & internal_vacuum(weak_isospin_left)            # [] Scalar+
hypercharge_weight = (hypercharge / 2) & internal_vacuum(hypercharge / 2)       # [] Scalar+
charge_weight = electric_charge & internal_vacuum(electric_charge)              # [] Scalar+
```

The weak and hypercharge terms are orthogonal, so their weights `1/8` and `5/24` add to the electric charge weight `1/3`. The weak share `weak_weight / charge_weight` gives $\sin^2\theta_W = 3/8$ at this common normalization. Distinct couplings for the three interactions amount to weighting the corresponding bivectors differently.

### Spacetime handedness

Lorentz transformations and internal $\mathrm{Spin}(10)$ rotations can be combined inside a single fourteen-dimensional spin group, as Nesti and Percacci investigate [[reference](#ref-9)]. In the signature used here the spacetime volume `xyzt` and the internal volume `sadergbuvw` each square to minus one. Their product therefore squares to plus one.

Selecting the positive eigenspace of the product ties the two handednesses together. Wherever the internal volume acts as right multiplication by `sa`, the spacetime volume acts as right multiplication by `-sa`, and conversely. The single-generation calculation [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] checks this relation on every matter and antimatter state. A spatial reflection reverses the spacetime volume, relating the internal distinction between left and right to a physical mirror experiment.

## Appendix: self-interacting electron tests

### Logistic collapse across initial amplitudes

Sweeping four initial `1s` admixtures `p_0` across three orders of magnitude (`1e-4` to `1e-1`) under transverse-only feedback tests the logistic relation `dp / dt = gamma * p * (1 - p)` directly in a logistic sweep [[code](../examples/standard_model/self_field/scenarios.py#L988)]. In a harmonic well the four trajectories collapse under time translation, yet equal level spacing lets the oscillating self-field pump roughly `32%` of the population upward into the next shell and flatten the curve near `p = 0.65`.

Replacing the harmonic well with an anharmonic softened Coulomb well detunes that upward channel and keeps higher-shell leakage near `10%`. After time translation, all four trajectories collapse onto one another (`RMS = 0.018`, climbing toward `p = 0.90`), and their half-transfer slope (`0.0035`) matches the independent radiated-power rate `4 * (-dE / dt) / omega_0` (`0.0034`). The half-transfer times still shift linearly with initial log-odds, though at a faster small-seed rate (`0.0090`) than the mid-transfer radiative slope, suggesting that finite-amplitude mixing or field dressing reduces the active dipole overlap once transfer is underway.

<p align="center"><img src="https://media.numga.org/articles/self_field_logistic_universality-c1da5c7e.png" alt="Three-panel logistic universality chart in an anharmonic softened Coulomb well showing ground-state population growth from four initial admixtures spanning three orders of magnitude (1e-4 to 1e-1) on the left, tight time-shifted collapse among the four trajectories overlaid with the zero-fit logistic curve using the independent radiated-power rate in the centre, and half-transfer time against initial log-odds on the right" width="913" /></p>

*On the left, four transverse-only decays in the anharmonic softened Coulomb well start from initial `1s` admixtures spanning three orders of magnitude (`p_0 = 1e-4` to `1e-1`). In the centre, shifting each curve by its half-transfer time collapses all four trajectories onto one another (`RMS = 0.018`), overlaid with the zero-fit logistic curve set by the independent radiated-power rate `gamma_rad = 0.0034`. On the right, half-transfer times shift linearly with initial log-odds at a faster small-seed rate (`gamma_shift = 0.0090`) than the mid-transfer radiative slope.*

### Resonant triggering and external magnetic field

Because a pure `2p` eigenstate does not decay on its own, a weak multi-cycle transverse pulse can trigger the transition in a triggered-decay calculation [[code](../examples/standard_model/self_field/scenarios.py#L464)]. Under transverse-only feedback, a pulse tuned to the `2p - 1s` frequency seeds a `1s` admixture roughly `50` times larger than an off-resonant pulse, launching a self-sustained avalanche that continues after the incident pulse leaves the grid. The mid-transfer fall tracks the logistic shape before departing in the late-time tail, and the final ground-state population forms a broader plateau across frequencies once moderate seeds reach saturation.

Adding a uniform external magnetic field splits the `1s` spin doublet linearly in a Zeeman dynamics calculation [[code](../examples/standard_model/self_field/scenarios.py#L580)]. The measured bound `g`-factor falls monotonically with `(v / c) ** 2` in agreement with Breit's relativistic reduction, extrapolating toward `g = 1.85` at zero speed on the `20 x 20 x 20` lattice because of finite grid spacing. Under the same field, a circularly polarized `2p` transition radiates helical waves whose axial electric field traces a shrinking circle, whereas a linear `2p_x` transition oscillates along one axis.

### Double-well bonding and two-electron spins

Placing the three-dimensional electron in a symmetric double harmonic well probes both single-electron radiative bonding and magnetic spin–spin coupling in a double-well calculation [[code](../examples/standard_model/self_field/scenarios.py#L857)]. For a single electron prepared in one well as an equal superposition of the bonding orbital `sigma_g` and the antibonding orbital `sigma_u*`, uncoupled evolution tunnels indefinitely between the two wells. Under transverse-only self-field coupling inside an absorbing rim, the oscillating dipole radiates its excess energy away, lowering the antibonding occupancy from `0.50` to `0.24` and shifting the tunneling frequency reactively as the electron relaxes toward `sigma_g`.

A separate static sweep measures the magnetostatic cross-energy between two translated spin-polarized `1s` orbitals across separations `R = 2, 4, 6, 8` cells by summing the negative overlap of their magnetic fields over the grid. At overlapping cores (`R = 2`), parallel spins have negative cross-energy (attraction) and antiparallel spins have positive cross-energy (repulsion), matching the ferromagnetic Fermi-contact sign. Once the cores separate (`R = 4, 6, 8`), the sign reverses to side-by-side dipole–dipole repulsion for parallel spins and attraction for antiparallel spins, falling off as `1 / R ** 3`.

A live dynamical run then evolves two independent Dirac electrons sharing one three-dimensional electromagnetic field sourced by their combined charge and edge current under full self-field coupling. Discrete two-electron Gauss's law holds to floating-point round-off, and at the end of the run the parallel spin configuration carries `39%` more magnetic field energy than the antiparallel configuration.

## References

1. <a id="ref-1"></a>[*Real Spinor Fields*](https://davidhestenes.net/geocalc/pdf/RealSpinorFields.pdf) (David Hestenes, *Journal of Mathematical Physics*, Vol. 8, pp. 798–808, 1967), [*Observables, Operators, and Complex Numbers in the Dirac Theory*](https://davidhestenes.net/geocalc/pdf/Observ-opers.pdf) (David Hestenes, *Journal of Mathematical Physics*, Vol. 16, pp. 556–572, 1975), and [*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, pp. 691–714, 2003).
2. <a id="ref-2"></a>*Der innere Differentialkalkül* (Erich Kähler, *Rendiconti di Matematica e delle sue Applicazioni*, Ser. 5, Vol. 21, pp. 425–523, 1962), [*The Dirac–Kähler equation and fermions on the lattice*](https://doi.org/10.1007/BF01614426) (P. Becher and H. Joos, *Zeitschrift für Physik C*, Vol. 15, pp. 343–365, 1982), [*Homology theory of lattice fermion doubling*](https://doi.org/10.1016/0550-3213(82)90434-5) (Jeffrey M. Rabin, *Nuclear Physics B*, Vol. 201, pp. 315–332, 1982), and [*Kähler-Dirac fermions on Euclidean dynamical triangulations*](https://arxiv.org/pdf/1810.10626) (Simon Catterall, Jack Laiho, and Judah Unmuth-Yockey, *Physical Review D*, Vol. 98, 114503, 2018; `arXiv:1810.10626`).
3. <a id="ref-3"></a>[*Lie groups as spin groups*](https://davidhestenes.net/geocalc/pdf/LGasSG.pdf) (Chris Doran, David Hestenes, Franciscus Sommen, and Nadine Van Acker, *Journal of Mathematical Physics*, Vol. 34, pp. 3642–3669, 1993).
4. <a id="ref-4"></a>*Unified spin gauge theory of electroweak and gravitational interactions* (J. S. R. Chisholm and R. S. Farwell, *Journal of Physics A*, Vol. 22, pp. 1059–1071, 1989), [*A geometric basis for the standard-model gauge group*](https://arxiv.org/pdf/hep-th/0103137) (Greg Trayling and William E. Baylis, *Journal of Physics A*, Vol. 34, pp. 3309–3324, 2001; `hep-th/0103137`), [*SU(3)_C x SU(2)_L x U(1)_Y (x U(1)_X) as a symmetry of division algebraic ladder operators*](https://arxiv.org/pdf/1806.00612) (Cohl Furey, *European Physical Journal C*, Vol. 78, 375, 2018; `arXiv:1806.00612`), [*Three generations, two unbroken gauge symmetries, and one eight-dimensional algebra*](https://arxiv.org/pdf/1910.08395) (Cohl Furey, *Physics Letters B*, Vol. 785, pp. 84–89, 2018; `arXiv:1910.08395`), and [*Some recent results for SU(3) and Octonions within the Geometric Algebra approach to the fundamental forces of nature*](https://arxiv.org/pdf/2202.06733) (Anthony Lasenby, *Mathematical Methods in the Applied Sciences*, Vol. 47, pp. 1471–1491, 2024; `arXiv:2202.06733`).
5. <a id="ref-5"></a>[*A Non-Linear Field Theory*](https://doi.org/10.1098/rspa.1961.0018) (T. H. R. Skyrme, *Proceedings of the Royal Society of London A*, Vol. 260, pp. 127–138, 1961), [*A unified field theory of mesons and baryons*](https://doi.org/10.1016/0029-5582(62)90775-7) (T. H. R. Skyrme, *Nuclear Physics*, Vol. 31, pp. 556–569, 1962), *Skyrmions from instantons* (M. F. Atiyah and N. S. Manton, *Physics Letters B*, Vol. 222, pp. 438–442, 1989), and [*Rational Maps, Monopoles and Skyrmions*](https://arxiv.org/pdf/hep-th/9705151) (Conor J. Houghton, Nicholas S. Manton, and Paul M. Sutcliffe, *Nuclear Physics B*, Vol. 510, pp. 507–537, 1998; `hep-th/9705151`).
6. <a id="ref-6"></a>[*Soliton with valence quarks in the chiral invariant σ-model*](https://doi.org/10.1016/0375-9474(84)90574-8) (Sidney Kahana, Georges Ripka, and Vikram Soni, *Nuclear Physics A*, Vol. 415, pp. 351–364, 1984).
7. <a id="ref-7"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024), and [*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; `arXiv:1101.4542`).
8. <a id="ref-8"></a>[*The Algebra of Grand Unified Theories*](https://arxiv.org/pdf/0904.1556) (John C. Baez and John Huerta, *Bulletin of the American Mathematical Society*, Vol. 47, No. 3, pp. 483–552, 2010; `arXiv:0904.1556v2`).
9. <a id="ref-9"></a>[*Chirality in unified theories of gravity*](https://arxiv.org/pdf/0909.4537) (Francesco Nesti and Roberto Percacci, *Physical Review D*, Vol. 81, 025010, 2010; `arXiv:0909.4537`), [*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran, and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003), and *Unified Geometric Theory of Gravity and Supergravity* (S. W. MacDowell and F. Mansouri, *Physical Review Letters*, Vol. 38, pp. 739–742, 1977).
10. <a id="ref-10"></a>[*Zum Unitätsproblem der Physik*](https://arxiv.org/pdf/1803.08616) (Theodor Kaluza, *Sitzungsberichte der Preußischen Akademie der Wissenschaften*, pp. 966–972, 1921; English translation in *International Journal of Modern Physics D*, Vol. 27, 1870001, 2018; `arXiv:1803.08616`), *Quantentheorie und fünfdimensionale Relativitätstheorie* (Oskar Klein, *Zeitschrift für Physik*, Vol. 37, pp. 895–906, 1926), *A new six-dimensional approach to the Weinberg–Salam model* (N. S. Manton, *Nuclear Physics B*, Vol. 158, pp. 141–153, 1979), *Search for a realistic Kaluza–Klein theory* (Edward Witten, *Nuclear Physics B*, Vol. 186, pp. 412–428, 1981), and [*Gravity and the Standard Model with Neutrino Mixing*](https://arxiv.org/pdf/hep-th/0610241) (Ali H. Chamseddine, Alain Connes, and Matilde Marcolli, *Advances in Theoretical and Mathematical Physics*, Vol. 11, pp. 991–1089, 2007; `hep-th/0610241`).
11. <a id="ref-11"></a>[*A Method for Simulating Chiral Fermions on the Lattice*](https://arxiv.org/pdf/hep-lat/9206013) (David B. Kaplan, *Physics Letters B*, Vol. 288, pp. 342–347, 1992; `hep-lat/9206013`), [*Hierarchies without Symmetries from Extra Dimensions*](https://arxiv.org/pdf/hep-ph/9903417) (Nima Arkani-Hamed and Martin Schmaltz, *Physical Review D*, Vol. 61, 033005, 2000; `hep-ph/9903417`), and [*Computing Yukawa Couplings from Magnetized Extra Dimensions*](https://arxiv.org/pdf/hep-th/0404229) (D. Cremades, L. E. Ibáñez, and F. Marchesano, *Journal of High Energy Physics*, 05 (2004) 079; `hep-th/0404229`).
12. <a id="ref-12"></a>*Self-interactions as predicted by the Dirac-Maxwell equations* (Q. Z. Lv, S. Norris, Q. Su, and R. Grobe, *Physical Review A*, Vol. 90, 034101, 2014), and [*Mixed quantum-classical electrodynamics: Understanding spontaneous decay and zero-point energy*](https://arxiv.org/pdf/1801.07154) (Tao E. Li, Abraham Nitzan, Maxim Sukharev, Todd Martinez, Hsing-Ta Chen, and Joseph E. Subotnik, *Physical Review A*, Vol. 97, 032105, 2018; `arXiv:1801.07154`).
