# The Standard Model

The particle symmetries and interactions of the Standard Model admit a formulation in real geometric algebra using four spacetime dimensions and ten internal dimensions. Extensors allow the physical laws expressed in this algebra to serve directly as their numerical implementation.

Simulations in this framework span the electromagnetic, weak and strong sectors, reproducing a selection of landmark experimental results and comparing numerical predictions with empirical measurements.

## Introduction

A magnetic field bends the path of a free electron and splits the spectral lines of a hydrogen atom. At a known momentum, the curvature of the path measures the electron's charge, while the line splitting also depends on spin and orbital motion. Both effects follow from one coupling of the electron wave to the electromagnetic potential.

The same field bends an up quark the other way and leaves a neutrino on a straight path. To describe all three particles together, electric charge has to act differently on different parts of a matter wave. In a real geometric algebra, those interactions are written as rotations in internal directions orthogonal to spacetime, using classical gauge fields and first-quantized matter waves alongside effective models of nuclei.

The ten internal directions square to plus one and divide into two blocks. Rotations within either block commute with rotations in the other block and with spacetime rotations. The table lists the three blocks, their basis signatures and physical roles.

| Sector | Basis directions | Examples of physical quantities |
| --- | --- | --- |
| Spacetime | `x+ y+ z+ t-` | Momentum, spin |
| Mass and weak interactions | `s+ a+ d+ e+` | Higgs field, weak isospin |
| Colour and leptons | `r+ g+ b+ u+ v+ w+` | Quark colour, baryon number minus lepton number |

A connection relates a step through spacetime to a rotation. In geometric algebra, that relation is an extensor [[chapter](multiple_lenses.md)] mapping the step to a bivector, the generator of the rotation, and its curvature measures the rotation around a small patch. Because the same typed extensor defines the algebraic law and executes directly on a discrete topology, the written physics serves as its own simulation.

For example, the electromagnetic potential assigns a number to a step and the electromagnetic field assigns a number to a patch. In each case, the regressive product [[chapter](regressive_product.md)] pairs an extrinsic field [[chapter](orientation.md)] with an intrinsic element of spacetime, and those two numbers scale the electric charge generator.

```python
connection_step = (potential & step) * electric_charge       # [] Bivector+
curvature_patch = (field & patch) * electric_charge          # [] Bivector+
```

The connection can also rotate the local spacetime frame. Because spacetime rotations commute with internal rotations, the two parts contribute independently to the curvature.

```python
connection = lorentz_connection + gauge_connection           # [] Bivector+ <- Antivector-
curvature = spacetime_curvature + gauge_curvature            # [] Bivector+ <- Antibivector-
```

Internal rotations need not commute with one another. A charged weak interaction, for instance, can turn an electron into a neutrino, so the order of a weak rotation and an electromagnetic phase rotation matters.

<p align="center"><img src="https://media.numga.org/articles/particles_14d_bivector_atlas-a357d2b5.png" alt="Fourteen-by-fourteen bivector atlas of the joined spacetime, mass-weak, and colour-lepton algebra showing block structure in the upper triangle and active-generator basis-plane support with the four electric-charge planes in the lower triangle" width="803" /></p>

*The upper triangle of the atlas [[code](../examples/standard_model/spectrometer/scenarios.py#L164)] groups the basis planes by the two directions that span them. The lower triangle shows which planes contribute to each generator. Four planes contribute to electric charge [[section](#the-joined-fourteen-dimensional-algebra)].*

Many calculations require only a few of these directions, as an electron of uniform mass uses only one direction for mass and a second for phase. Different configurations of the mass vector distinguish four models in the table.

| Behaviour of the mass vector | Physical model | Example calculation |
| --- | --- | --- |
| Uniform `mass * s` | Relativistic electron | [Free propagation](../examples/standard_model/compactified_mass/compactified_mass.ipynb) |
| Variable length in a quartic potential | Higgs field | [Weak boson masses](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb) |
| Direction winding in `sa` | Planar vortex | [Bound levels](../examples/standard_model/compactified_mass/mass_vortex.ipynb) |
| Unit direction winding over a three-sphere | Nuclear pion field | [Light nuclei](../examples/standard_model/nuclear_skyrmions/nuclear_skyrmions.ipynb) |

## An electron

A relativistic electron in an electromagnetic field can be modelled in the six directions `x+ y+ z+ t- s+ a+` as an even multivector `electron`. Its rest mass multiplies the internal direction `s` from the right, and the electromagnetic potential couples from the left through the internal plane `sa` in proportion to its charge.

```python
(spacetime_gradient - charge * potential * sa) * electron + electron * (mass * s) == 0   # [] Odd+
```

The spacetime gradient and the potential transform as vectors under a rotation or a boost, while the electron transforms by left multiplication with the same Lorentz rotor. Because that rotor commutes with both `s` and `sa`, every observer obtains the same equation. Rotating the electron's spin therefore leaves its plane of electromagnetic phase [[chapter](phase_and_rotation.md#an-internal-phase-plane)] unchanged.

An observer with unit time direction `t` separates the time derivative `rate` from the spatial part of the gradient by multiplying the wave equation on the left by `t` [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)].

```python
relative_gradient = t ^ spacetime_gradient                                                          # [] Bivector+
rate = -(relative_gradient - charge * (t * potential) * sa) * electron - t * electron * (mass * s)  # [] Even+
```

The same observer defines a probability density through a duality map [[chapter](complementarity.md)] on even multivectors.

```python
electron_duality = (t >> Even).dual_inverse()                        # [] Even- <- Even+
density = (electron_duality(electron) & electron).select[0]          # [] Scalar+
```

This pairing is positive definite, and the generator of time evolution is skew-adjoint with respect to it, so total probability stays constant in a closed system. The associated current supplies the source for Maxwell's equations.

The effect of the potential appears directly even where the magnetic field vanishes. In an Aharonov–Bohm calculation [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)], the two halves of an electron pulse pass on opposite sides of an inaccessible flux tube. They encounter no magnetic field along either path, yet the enclosed flux determines their relative phase when they recombine.

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-a7ba5c67.webp" alt="Two panels of an electron pulse splitting around a ring on a periodic cubical grid with the right panel mirrored so both meeting points face each other across the centre gap: a bright red constructive peak on the symmetry axis at zero flux on the left, shifting to a dark destructive null between red lobes at half a flux quantum on the right" width="528" /></p>

*The two meeting points face each other across the centre gap. At zero flux the amplitudes add to give a bright peak on the left. At half a flux quantum they arrive in opposite phase, leaving the centre dark on the right.*

In a uniform magnetic field, the circular motion of a free electron quantizes into discrete Landau levels. In a planar calculation [[notebook](../examples/standard_model/compactified_mass/landau_levels.ipynb)], the lowest level holds sixteen states and the next holds thirty-two, matching the multiplicity ratio of a spin factor `g = 2`. Because the spin splitting in squared energy then equals the orbital level spacing, opposite-spin states from neighbouring levels coincide and leave the lowest level unpaired.

An electric well binds the electron at zero magnetic field. In a planar well [[notebook](../examples/standard_model/fine_structure/fine_structure.ipynb)], a weak magnetic field splits the level with aligned spin and orbital motion while barely splitting the opposing level. In a three-dimensional Coulomb well [[code](../examples/standard_model/fine_structure/numerical.py#L453)], spin–orbit coupling already splits the `2p` levels at zero magnetic field, and a weak field splits each level further. The slopes against field strength give the bound-state Landé factors, and varying the nuclear charge tests how those factors depend on binding strength.

Increasing the field drives the second shell from the anomalous Zeeman regime to the Paschen–Back regime [[code](../examples/standard_model/fine_structure/scenarios.py#L111)]. A `2p` electron prepared with spin up periodically loses much of its spin projection in the weak field. In the strong field its spin stays nearly aligned as orbital and spin motion decouple.

The electromagnetic coupling also acts in both directions between charges and their field. When two electrons are released at rest inside one shared electromagnetic field on a periodic torus [[notebook](../examples/standard_model/two_way_qed/two_way_qed.ipynb)], like charges move apart and opposite charges draw together. In a hexagonal-chamber scattering run [[code](../examples/standard_model/two_way_qed/scenarios.py#L335)], two approaching electron pulses each generate a retarded field that deflects the other, and reversing one charge reverses the deflection.

<p align="center"><img src="https://media.numga.org/articles/particles_two_way_qed_moller_scattering-262170c7.webp" alt="Two hexagonal chambers showing live two-way retarded electromagnetic scattering: two like-charge electron pulses deflecting away from each other on the left, and opposite-charge pulses bending toward each other on the right" width="530" /></p>

*The dashed lines show the initial paths. Like charges deflect outwards on the left and opposite charges bend towards each other on the right.*

In a planar radiating atom [[code](../examples/standard_model/two_way_qed/scenarios.py#L237)] prepared in a superposition of `1s` and `2p` states, letting the electron source a radiating field without feeling that field back keeps its `2p` population constant. Turning two-way feedback on transfers population from `2p` to `1s`. Separately, in a two-electron helium calculation [[code](../examples/standard_model/two_way_qed/scenarios.py#L426)], electrostatic repulsion between the two electrons screens the nuclear charge felt by each, spreading the orbital beyond the unscreened radius.

Coupling a single bound electron back to its own dynamical field in three dimensions produces both static and radiative effects. Electrostatic repulsion swells the `1s` orbital, while spin circulation generates a permanent magnetic dipole. Radiative feedback drives logistic decay, and stimulated emission separates what initiates decay from what sustains it.

Across a transverse-only frequency sweep [[code](../examples/standard_model/self_field/scenarios.py#L719)], the normalized decay rate follows an approximate cubic frequency scaling (log-log slope `2.95`). Even for this nonlinear self-interaction, extrapolating that scaling to hydrogen places the `2p` lifetime in the right range, at `2.1` to `3.9` million optical cycles [[chapter](matter_waves_and_gauge_fields.md#radiation-reaction-logistic-flow-and-larmor-scaling)]. The beam-foil measurement is `1.600 ± 0.004` nanoseconds, or `3.95 ± 0.01` million cycles at the Lyman-alpha wavelength [[reference](#ref-12)]. A companion chapter [[chapter](matter_waves_and_gauge_fields.md)] develops the coupled numerical method and these self-interaction studies in detail.

In the tables that follow, each row marks whether the calculation is compared against a quantitative empirical measurement (`Measured value`), an observed experimental effect (`Observed effect`), or an internal algebraic, analytic or dynamical benchmark (`Model check`).

| Physical effect | Kind | Comparison | Calculation |
| --- | --- | --- | --- |
| Free propagation | Model check | `energy ** 2 == momentum ** 2 + mass ** 2` for five mass directions | [compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb) |
| Planar Landau levels | Model check | Lowest band near rest energy with half the multiplicity of the next (`g = 2` Dirac spectrum) | [Landau levels](../examples/standard_model/compactified_mass/landau_levels.ipynb) |
| Spin–orbit splitting | Model check | Opposite signs for electric and mass wells, cancellation at equal strengths | [electric and mass wells](../examples/standard_model/compactified_mass/spin_orbit.ipynb) |
| Trembling motion | Model check | Oscillation in a superposition of opposite energies, steady motion for one sign | [Zitterbewegung](../examples/standard_model/compactified_mass/zitterbewegung.ipynb) |
| Relativistic fine structure | Model check | Sommerfeld `2p` splitting and four bound Landé factors against Breit analytic benchmarks | [fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb), [3D Coulomb spectrum](../examples/standard_model/fine_structure/numerical.py#L453) |
| Zeeman to Paschen–Back crossover | Observed effect | Crossing of opposite parities, avoided crossing within `2p`, spin decoupling | [fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb), [field sweep](../examples/standard_model/fine_structure/scenarios.py#L111) |
| Aharonov–Bohm interference | Observed effect | Central null at half a flux quantum, maximum at one quantum | [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) |
| Two-way electromagnetic coupling | Model check | Repulsion and attraction relative to free motion, Gauss's law | [two charges and their field](../examples/standard_model/two_way_qed/two_way_qed.ipynb), [colliding pulses](../examples/standard_model/two_way_qed/scenarios.py#L335) |
| Radiation feedback | Model check | `2p` population falls with two-way feedback and stays constant in one-way control | [radiating atom](../examples/standard_model/two_way_qed/scenarios.py#L237), [population check](../examples/standard_model/two_way_qed/scenarios.py#L626) |
| Helium screening | Model check | Larger root mean square orbital radius with screening than unscreened | [two electrons](../examples/standard_model/two_way_qed/scenarios.py#L426), [radius check](../examples/standard_model/two_way_qed/scenarios.py#L640) |
| Hydrogen `2p` lifetime | Measured value | Transverse-only scaling extrapolation puts this nonlinear decay in the right range (`2.1` to `3.9` million cycles against the measured `3.95 ± 0.01` million, `1.600 ± 0.004 ns`) | [radiative decay scaling](matter_waves_and_gauge_fields.md#radiation-reaction-logistic-flow-and-larmor-scaling), [Larmor scaling](../examples/standard_model/self_field/scenarios.py#L719) |

In group notation, the phase rotations in `sa` form the electromagnetic group $\mathrm{U}(1)$.

## Weak forces and mirror asymmetry

In the electroweak model, the mass of an electron depends on the value of the Higgs field. That field is a vector in `s+ a+ d+ e+` with a quartic potential favouring a nonzero length. Choosing the vacuum direction along `s` recovers the uniform mass term of the electron, while an oscillation in the length of the vector describes a Higgs boson.

The masses of the weak bosons follow from how their rotations displace this vacuum vector. Multiplication by the internal volume `sade` leaves three independent rotation generators unchanged and reverses the other three, forming two commuting triples. The weak interaction couples to one triple and Higgs hypercharge couples to one generator of the other.

The commutator of a generator with the vacuum vector gives the infinitesimal displacement. Its squared length measures the energy cost of the rotation, and pulling that measure back through the adjugate [[chapter](adjugate.md)] gives a stiffness on the four gauge generators.

The weak and hypercharge couplings weight this stiffness, yielding an eigenvalue problem [[notebook](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb)] with one zero mode. A rotation in `de` leaves `s` fixed, so the photon stays massless. Two modes share one mass for the charged `W` bosons, and the fourth gives the heavier neutral `Z` boson.

<p align="center"><img src="https://media.numga.org/articles/electroweak_higgs_mass_waves-73c9b257.webp" alt="Four-lane live nonlinear gauge-Higgs wave animation showing a light-cone photon pulse beside massive Klein-Gordon wakes for W, Z, and the radial Higgs boson" width="560" /></p>

*The photon pulse at the top travels on the light cone, while the `W`, `Z` and Higgs pulses below leave oscillating wakes whose frequencies across wavelengths match the masses inferred from field energy.*

The different couplings of the two triples also distinguish a fermion from its mirror image. The charged weak generators mix the left-handed electron and neutrino. Reflecting either state in a spatial mirror gives a right-handed state on which those generators vanish.

In a mirror experiment [[notebook](../examples/standard_model/electroweak_higgs/weak_handedness.ipynb)], a wave packet and its mirror image cross the same region of charged weak field. The field converts the left-handed packet almost entirely into the other member of the doublet while its mirror image passes through unchanged. A neutral weak field [[notebook](../examples/standard_model/electroweak_higgs/neutral_currents.ipynb)] deflects either packet while preserving its identity.

| Physical effect | Kind | Comparison | Calculation |
| --- | --- | --- | --- |
| Gauge boson masses | Model check | Massless photon, equal `W` masses, tree-level `mass_Z == mass_W / cos(mixing_angle)`, custodial ratio `1` | [electroweak symmetry breaking](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb) |
| Higgs oscillations | Model check | Massive radial mode and three angular modes coupled to the weak fields | [the Higgs boson](../examples/standard_model/electroweak_higgs/higgs_boson.ipynb) |
| Charged weak interaction | Model check | Over 99.5% conversion of prepared left-handed packet, zero for its mirror image | [weak handedness](../examples/standard_model/electroweak_higgs/weak_handedness.ipynb) |
| Neutral weak interaction | Model check | Drift proportional to the vector coupling, no change of flavour | [neutral currents](../examples/standard_model/electroweak_higgs/neutral_currents.ipynb) |
| Dirac neutrino mass | Model check | Right-handed fraction near `(1 - speed) / 2` for negative helicity (`c = 1`) | [neutrino mass](../examples/standard_model/electroweak_higgs/neutrino_mass.ipynb) |

In group notation, the two triples generate $\mathrm{SU}(2)_L$ and $\mathrm{SU}(2)_R$ in $\mathrm{Spin}(4)$. On the Higgs field, the electroweak group $\mathrm{SU}(2)_L \times \mathrm{U}(1)_Y$ acts through the left triple and the third right generator, and the vacuum preserves $\mathrm{U}(1)_{\mathrm{em}}$.

## Quark colour and the electron beside it

A quark can change colour under the strong interaction, yet three quarks together can form a colourless baryon. Requiring that colour state to remain unchanged identifies the generators of the strong interaction.

Each colour has two real components, giving three pairs of directions `(r, u)`, `(g, v)` and `(b, w)` that together define a common phase generator `colour_phase`. Pairing the join of three quarks with a volume element [[notebook](../examples/standard_model/colour_charge/eight_gluons.ipynb)] gives one real component of their colourless amplitude.

An infinitesimal rotation changes that volume element by its commutator with the generator. The map `stabilizer` gives this change for any bivector, and pairing the bivector with its image under `obstruction` gives the squared size of the change.

```python
colour_phase = ru + gv + bw                                                     # [] Bivector+
baryon_volume = rgb - rvw - ugw - uvb                                           # [] Trivector+
stabilizer = Bivector.commutator(baryon_volume)                                 # [] Trivector+ <- Bivector+
obstruction = stabilizer.adjugate()(stabilizer.dual())                          # [] Antibivector- <- Bivector+
```

Of the fifteen independent generators in six dimensions, eight leave `baryon_volume` unchanged and form the eight gluon generators. All eight commute with `colour_phase`, though they do not commute with one another.

That non-commutativity appears directly in a collision of two gluon pulses [[notebook](../examples/standard_model/qcd_dynamics/qcd_dynamics.ipynb)]. One pulse mixes red and green while the other mixes green and blue, so their commutator generates a red–blue wave where they overlap. Evolving the same pulses without the commutator leaves that third component empty.

The same eight generators arise in a fourth-colour model [[notebook](../examples/standard_model/fourth_colour/fourth_colour.ipynb)] where a lepton adds a fourth pair of directions `(l, p)`. Fifteen independent generators preserve the resulting four-particle volume. Eight also preserve the three-quark volume, six mix quarks with leptons and one measures baryon number minus lepton number, `B - L`.

Because `B - L` commutes with every colour rotation, it assigns the same phase rate to all three quark colours. Preserving the four-particle volume requires the four rates to sum to zero. Assigning the lepton a rate of `-1` therefore fixes each quark at `+1/3`, and combining half of `B - L` with weak isospin `+1/2` or `-1/2` yields the quark charges `+2/3` and `-1/3` [[notebook](../examples/standard_model/fourth_colour/charge_thirds.ipynb)].

Summing the cubes of `B - L` over left-handed states minus right-handed states vanishes only with the right-handed neutrino included, shifting to `-1` if it is omitted. Its omission leaves the hypercharge sums unchanged because the right-handed neutrino has zero hypercharge.

| Colour interaction | Kind | Comparison | Calculation |
| --- | --- | --- | --- |
| Three-quark volume | Model check | Squared changes `0`, `4`, `12` with multiplicities `8`, `6`, `1` | [eight gluons](../examples/standard_model/colour_charge/eight_gluons.ipynb) |
| Colour charges | Model check | Opposite quark and antiquark triangles, six gluon transitions | [colour charges](../examples/standard_model/colour_charge/colour_charges.ipynb) |
| One-gluon exchange | Model check | Singlet and antitriplet attraction (`4/3`, `2/3`), octet and sextet repulsion (`1/6`, `1/3`) | [colour binding](../examples/standard_model/colour_charge/colour_binding.ipynb) |
| Gluon collision | Model check | Red–blue component generated only with the commutator | [live colour dynamics](../examples/standard_model/qcd_dynamics/qcd_dynamics.ipynb) |
| Quarks and gluons | Model check | Colour transfer, colour Gauss's law and gauge invariance of singlet density | [quark–gluon scattering](../examples/standard_model/qcd_dynamics/quark_gluon_scattering.ipynb), [three quarks](../examples/standard_model/qcd_dynamics/three_quarks.ipynb) |
| Lepton as fourth colour | Model check | Eight gluon generators, six mixing generators and one `B - L` generator | [fourth colour](../examples/standard_model/fourth_colour/fourth_colour.ipynb) |
| Charge balances | Model check | Algebraic quark charges `+2/3` and `-1/3`, neutral hydrogen, cancelling hypercharge and cubic `B - L` sums | [charge thirds](../examples/standard_model/fourth_colour/charge_thirds.ipynb) |

In group notation, the rotations in six dimensions give $\mathrm{Spin}(6) \simeq \mathrm{SU}(4)$. Its four-dimensional complex spinor representation of one chirality describes the three colours and a lepton, and the subgroup preserving the three-quark volume is $\mathrm{SU}(3)_C$ with quadratic Casimirs $C_F = 4/3$ and $C_A = 3$.

## Nuclei and atoms

Classical gluon dynamics describes colour exchange without supplying confinement at nuclear scales. An effective model of nuclear binding can start from the energy of the pion field.

In the Skyrme model, the pion field takes values on a three-sphere, which is also the space of unit directions of a four-component mass vector. With a common direction far from the nucleus, the field can wrap the three-sphere an integer number of times, and the signed number of coverings gives the baryon number `B`.

A quark moving in this background obeys the same wave equation as the electron, with a mass vector whose direction varies from place to place.

```python
(spacetime_gradient - charge * potential * sa) * quark + quark * (mass * mass_direction) == 0   # [] Odd+
```

The mass term applies a pion rotation in opposite senses to the even and odd spacetime grades of the quark wave. Comparing two mass fields of constant length [[code](../examples/standard_model/compactified_mass/scenarios.py#L114)] isolates the effect of winding, since at every radius both vectors make the same angle with `s` while only one turns across each spherical shell.

At zero electric potential, increasing the radius [[code](../examples/standard_model/compactified_mass/scenarios.py#L458)] brings the two quark levels nearest zero to exchange signs in the wound field. In the unwound field, those levels stay wide apart.

Reflecting the wound field [[code](../examples/standard_model/compactified_mass/mirror_baryon_scenarios.py#L326)] flips the baryon number from `+1` to `-1` while leaving the pair of ordinary energies identical across all 21 sampled radii. Reading the phase rotation relative to handedness distinguishes the two windings through a single chiral energy [[code](../examples/standard_model/compactified_mass/core.py#L159)] for each pair. As the radius increases, that chiral energy rises through zero for the baryon and falls through zero for its mirror image [[chapter](direction_of_mass.md#bound-quark-states)].

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_electron_to_baryon-778f6821.webp" alt="Side-by-side live animation showing a relativistic orbiting electron on the left, coloured by its wave components, beside a valence quark bound inside a toroidal Skyrmion baryon on the right, coloured by the local mass direction" width="604" /></p>

*An electric potential binds an electron of uniform mass on the left, while a mass direction winding twice around the three-sphere binds a quark in a toroidal nucleus on the right, using the compactified-mass model [[notebook](../examples/standard_model/compactified_mass/compactified_mass.ipynb)] and its three-dimensional scene [[code](../examples/standard_model/compactified_mass/scenarios.py#L505)]. Colour shows the electron wave components on the left and the pion orientation on the right.*

In a planar dynamical release from rest [[notebook](../examples/standard_model/nuclear_skyrmions/two_nucleons.ipynb)], two nucleons with aligned internal orientations move apart, whereas turning one through half a turn in isospin space makes them draw together and merge into a single knot of winding two. In three dimensions, minimizing the pion field energy at fixed winding determines polyhedral nuclear shapes directly, from the single-nucleon sphere and `B = 2` torus up to hollow cages.

<p align="center"><img src="https://media.numga.org/articles/nuclear_binding_polyhedra-679ea030.png" alt="Two-by-three gallery of relaxed topological nuclei coloured by pion orientation showing B equals 1 sphere, B equals 2 torus, and B equals 3 tetrahedron on the top row, and B equals 4 cube, B equals 7 hollow dodecahedron, and B equals 12 fullerene cage on the bottom row" width="776" /></p>

*The relaxed nuclei [[notebook](../examples/standard_model/nuclear_skyrmions/nuclear_binding.ipynb)] and full six-nucleus gallery [[code](../examples/standard_model/nuclear_skyrmions/binding_scenarios.py#L1275)] have baryon numbers `1`, `2` and `3` in the top row and `4`, `7` and `12` below, coloured by pion orientation, with energy per nucleon falling from the single nucleon to the cube at `B = 4`.*

<p align="center"><img src="https://media.numga.org/articles/skyrmion_universe_li7-bb122266.webp" alt="Side-by-side periodic animation of a hollow lithium-7 dodecahedron Skyrmion nucleus vibrating through one period of its lowest bound normal mode: hard pion-coloured baryon isosurface with open pentagonal windows on the left beside signed blue-gold Derrick virial pressure on the right" width="644" /></p>

*The hollow lithium-7 configuration on the left oscillates through one period of its lowest bound vibrational mode [[code](../examples/standard_model/nuclear_skyrmions/universe_scenarios.py#L490)]. The pressure on the right shows inward tension in blue surrounding outward pressure in gold.*

Adding the third component of isospin to `B / 2` gives the electric charge of a nucleus, and the distribution of that charge matters even at fixed total charge. In a model hydrogen atom [[notebook](../examples/standard_model/atoms/atoms.ipynb)], increasing the proton radius raises the `2s` level relative to the three `2p` levels, which stay degenerate.

The planar hydrogen molecular ion [[notebook](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)] shows how an electron shared by two protons binds them. In the symmetric orbital the two contributions add between the protons, whereas in the antisymmetric orbital they cancel along the bisecting line. In a neutral three-dimensional hydrogen molecule [[code](../examples/standard_model/hydrogen_molecule/scenarios.py#L324)], both electrons occupy the same spatial orbital. Across five proton separations, only the symmetric orbital produces a bound energy minimum below two isolated hydrogen atoms, while the antisymmetric orbital stays repulsive.

<p align="center"><img src="https://media.numga.org/articles/hydrogen_molecule_bonding_vs_antibonding-f56405bd.webp" alt="Side-by-side live three-dimensional simulation of two faintly visible grey topological Skyrmion protons coupled two-way to a volumetric electron cloud coloured by its wave components: on the left a symmetric bonding bridge pulls the two protons inward into a covalent well, while on the right an antisymmetric antibonding cloud opens a dark central nodal plane and pushes the protons apart" width="362" /></p>

*Both pairs of protons start with the same inward speed in the hydrogen-molecule model [[notebook](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)] and its three-dimensional scene [[code](../examples/standard_model/hydrogen_molecule/scenarios.py#L547)]. On the left the protons draw together as electron density builds up between them, whereas on the right a nodal plane in the electron wave pushes them apart.*

| System | Kind | Comparison | Calculation |
| --- | --- | --- | --- |
| Planar mass vortex | Model check | Zero, one and two groups of eight states near zero for winding magnitudes `0`, `1`, `2` | [mass vortex](../examples/standard_model/compactified_mass/mass_vortex.ipynb) |
| Quark spectrum | Model check | A pair of levels meet near zero for `B = 1` and stay apart for `B = 0` | [radius sweep](../examples/standard_model/compactified_mass/scenarios.py#L458) |
| Mirror baryons | Model check | Equal ordinary energies and opposite chiral energies for `B = +1` and `B = -1` | [mirror comparison](../examples/standard_model/compactified_mass/mirror_baryon_scenarios.py#L326) |
| Skyrmion energy bound | Model check | Relaxed baryon energies obey the topological Faddeev lower bound | [light nuclei](../examples/standard_model/nuclear_skyrmions/nuclear_skyrmions.ipynb) |
| Nuclear binding trends | Observed effect | Falling energy per nucleon up to `B = 4`, higher Coulomb energy in helium-3 than tritium | [light nuclei](../examples/standard_model/nuclear_skyrmions/nuclear_skyrmions.ipynb), [nuclear binding](../examples/standard_model/nuclear_skyrmions/nuclear_binding.ipynb), [mirror nuclei](../examples/standard_model/nuclear_skyrmions/binding_scenarios.py#L687) |
| Two nucleons and recoil | Model check | Planar repulsion or merging into a winding-two knot by relative orientation, 3D winding conserved in recoil | [two nucleons](../examples/standard_model/nuclear_skyrmions/two_nucleons.ipynb), [a struck nucleus](../examples/standard_model/nuclear_skyrmions/struck_nucleus.ipynb) |
| Charged nuclei | Model check | Proton, neutron and helium-4 charges `1`, `0`, `2` and Gauss's law | [charged nuclei](../examples/standard_model/nuclear_skyrmions/charged_nuclei.ipynb) |
| Finite nuclear size | Observed effect | `1s < 2p < 2s < mass`, increasing `2s–2p` splitting with proton radius | [atoms](../examples/standard_model/atoms/atoms.ipynb) |
| Radiating helium | Model check | Zero total charge, radiation from a `1s + 2p` superposition | [a radiating atom](../examples/standard_model/atoms/radiating_atom.ipynb) |
| Hydrogen molecule | Observed effect | Symmetric bonding minimum below two atoms, antibonding curve above threshold, attraction vs. repulsion of moving protons | [planar ion](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb), [3D binding](../examples/standard_model/hydrogen_molecule/scenarios.py#L491), [binding criterion](../examples/standard_model/hydrogen_molecule/scenarios.py#L381) |
| Diatomic orbitals | Model check | Bonding and antibonding `1s` levels, spin–orbit splitting of `2p`, two `sigma_g` levels staying apart across separations | [molecular orbitals](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb), [3D spectrum](../examples/standard_model/molecular_orbitals/scenarios.py#L623) |

## The joined fourteen-dimensional algebra

A wave in the joined algebra can carry a whole generation of fermions [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] through spacetime. The electron and neutrino supply two states of each handedness while the up and down quarks add three colours each, giving sixteen matter states and sixteen antiparticles [[appendix](#appendix-five-bit-representation-of-one-generation)].

For an isolated electron, electric charge entered as a numerical factor multiplying a phase plane, whereas across a full generation a single bivector acts on every state. It combines the third components of left and right weak isospin with half the difference between baryon and lepton number.

```python
weak_isospin_left = 0.25 * (sa + de)                                                  # [] Bivector+
weak_isospin_right = -0.25 * (sa - de)                                                # [] Bivector+
baryon_minus_lepton = -(1 / 3) * (ru + gv + bw)                                       # [] Bivector+
electric_charge = weak_isospin_left + weak_isospin_right + 0.5 * baryon_minus_lepton  # [] Bivector+
```

The two weak contributions in `sa` cancel, leaving `electric_charge = 0.5 * de - (ru + gv + bw) / 6`. One electromagnetic angle thus generates commuting rotations in four orthogonal planes. All four commute with the Higgs direction `s`, so multiplication by `s` pairs left- and right-handed states of equal charge.

In the six-dimensional electron model, charge acted from the left in `sa` while mass multiplied from the right by `s`. Across the fourteen-dimensional generation, `sa` moves to the right to measure universal wave phase on every state [[chapter](phase_and_rotation.md#electric-charge-across-a-generation)], while both `electric_charge` and the mass direction `s` act from the left. On the electron, the weak and colour terms each contribute `-1/2`, giving `electric_charge * electron == -electron * sa`. On the neutrino, the contributions are `+1/2` and `-1/2`, cancelling to `electric_charge * neutrino == 0`.

In a magnetic spectrometer [[notebook](../examples/standard_model/spectrometer/spectrometer.ipynb)], four wave packets enter the same magnetic field with equal momentum. Entry and exit points give the signed curvature of each path, and dividing by the magnitude of the electron's curvature measures electric charge in elementary units. The up quark, neutrino, down quark and electron follow paths with relative curvatures close to `+2/3`, `0`, `-1/3` and `-1` respectively.

<p align="center"><img src="https://media.numga.org/articles/spectrometer_spectrometer-bb31e140.webp" alt="Three-panel live animation of the fourteen-dimensional magnetic spectrometer showing four-charge Lorentz fanning on the left, chiral weak-barrier conversion bending down quarks upward in the centre, and red-to-green gluon colour rotation leaving electrons unaffected on the right" width="796" /></p>

*The four particle tracks [[code](../examples/standard_model/spectrometer/scenarios.py#L174)] separate on the left. In the middle a weak field converts a left-handed down quark into an up quark, reversing its bend. On the right a gluon field turns a red quark green without changing its path.*

The difference between the two barriers follows directly from the commutators. All eight gluon generators commute with `electric_charge`, so rotating colour leaves track curvature unchanged. The charged weak generators connect states whose charges differ by one unit, reversing the bend of a left-handed down quark while leaving a right-handed down quark on its original curve.

A dynamical weak field can carry the compensating charge. In a three-dimensional calculation on a simplicial three-sphere [[notebook](../examples/standard_model/toy_universe/electron_to_neutrino.ipynb)], an electron wave partly converts into an escaping neutrino wave while combined lepton and `W` charge stays constant.

| Property | Kind | Comparison | Calculation |
| --- | --- | --- | --- |
| Electric charge | Model check | Four charge eigenvalues (`+2/3`, `-1/3`, `-1`, `0`) across sixteen matter states, opposite signs for antiparticles | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Internal symmetries | Model check | Twelve common generators [[appendix](#appendix-the-twelve-common-generators)], `Z_6` rotor identity, mixing ratio `3/8` [[appendix](#appendix-conditional-weak-mixing-angle)] | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Handedness | Model check | Spacetime and internal chirality locked on all 32 states [[appendix](#appendix-locking-spacetime-and-internal-handedness)] | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Magnetic spectrometer | Model check | Simulated relative path curvatures (`+2/3`, `0`, `-1/3`, `-1`) testing algebraic charges, reversal after weak conversion, unchanged bend after colour rotation | [magnetic spectrometer](../examples/standard_model/spectrometer/spectrometer.ipynb) |
| Dynamical weak and colour fields | Model check | Charge conservation in electron conversion, colour transfer beside a bound electron | [electron to neutrino](../examples/standard_model/toy_universe/electron_to_neutrino.ipynb), [atom with quark](../examples/standard_model/toy_universe/atom_with_quark.ipynb) |

Because spacetime rotations commute with all ten internal directions, the spacetime half `lorentz_connection` sits beside `gauge_connection` inside the same `connection` map without mixing with internal gauge fields. In coframe gravity [[chapter](coframe_gravity.md#neighbour-mismatch-and-the-connection)], the exterior derivative of the coframe determines `lorentz_connection` algebraically, and up to a boundary term the gravitational action is quadratic in this connection.

## Conclusion

One real geometric algebra with extensors expresses both the particle symmetries of the Standard Model and the wave equations governing their dynamics. Spacetime spin, electromagnetic phase, weak isospin and quark colour each have an explicit real bivector generator in the same algebra, so no complex imaginary unit enters. Their commutators, charges and mirror transformations then follow directly from the geometric product.

Writing the symmetries and dynamical equations in one algebra also lets algebraic assignments be tested directly through simulated motion and propagation. Electric charges read from the phase generator match simulated path curvatures in a magnetic field, and weak boson masses read from the Higgs vacuum stiffness match the dispersion of propagating waves.

Alongside those internal dynamical checks, the simulations reproduce observed experimental effects such as Aharonov–Bohm interference, Paschen–Back decoupling and covalent molecular bonding. Scaling across frequencies in the self-interacting electron study also extrapolates toward the measured hydrogen `2p` radiative lifetime, approaching it at the upper end of the sampled range. Within the scope of classical gauge fields and first-quantized matter, one real formulation carries the theory directly into runnable simulations.

## Companion documents

- [Phase and rotation](phase_and_rotation.md): separating electromagnetic phase from rest oscillation, spatial spin and electric–magnetic duality.
- [The direction of mass](direction_of_mass.md): fermion binding from spatial variation of the internal mass direction at constant rest mass.
- [Matter waves and gauge fields](matter_waves_and_gauge_fields.md): coupled two-way numerical evolution of matter waves and gauge fields, electromagnetic self-interaction and stimulated emission.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation in geometric algebra.
- [The regressive product](regressive_product.md): the metric-free pairing of complementary grades.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity.
- [Complementarity](complementarity.md): regressive pairings, duality maps and adjugates across geometry and physics.
- [Discrete differential geometric algebra](ddga.md): the geometric derivative on discrete topologies.
- [Discrete geometric waves](discrete_geometric_waves.md): explicit staggered leapfrog stepping for first-order wave equations, with edge rotors and compact mass directions.
- [Geometry and quantities](thermodynamics.md): extending spacetime with additional physical directions for coupled transport.
- [Coframe gravity](coframe_gravity.md): the gravitational action and a local symplectic integrator.

Two interactive WebGPU simulations run in the browser:

- [Three-sphere nuclear Skyrmions](../examples/standard_model/nuclear_skyrmions/skyrmion_universe_webgpu.html): live response of a topological nucleus to a local impulse.
- [Fourteen-dimensional toy universe](../examples/standard_model/toy_universe/toy_universe_webgpu.html): matter waves coupled to weak and colour fields.

<a id="appendix-relation-to-grand-unified-group-theory"></a>

## Appendix: five-bit representation of one generation

A generation of fermions admits a compact description in terms of five binary labels, developed in the exterior algebra $\Lambda(\mathbb C^5)$ by Baez and Huerta [[reference](#ref-8)]. Two bits describe weak states and three describe colour, giving 32 combinations for sixteen matter states and sixteen antiparticles. The same labels can be read directly from five commuting rotations in the ten internal directions [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)].

In the real algebra of the ten internal directions, four commuting grade-four blades of square one build an idempotent `projector` whose left ideal has real dimension 64.

```python
projector = (1 - sade) * (1 - rugv) * (1 - rubw) * (1 - deru) / 16   # [] Even+
```

Right multiplication by `sa` pairs those 64 real components into 32 phase planes. On each basis state, each of five commuting generators acts from the left as either plus or minus right multiplication by `sa`, giving bit values `1` and `0`. The table lists each bit, its internal directions, its generator and its contribution to electric charge when the bit switches from zero to one.

| Bit in the exterior algebra | Internal directions | Generator | Change in charge |
| --- | --- | --- | --- |
| `u` (weak up) | `(d, e)` | `de` | `+1` |
| `d` (weak down) | `(s, -a)` | `-sa` | `0` |
| `r` (red) | `(r, u)` | `ru` | `-1/3` |
| `g` (green) | `(g, v)` | `gv` | `-1/3` |
| `b` (blue) | `(b, w)` | `bw` | `-1/3` |

On the vacuum `4 * drgb * projector`, all five signs are negative. Writing each sign as `2 * bit - 1` reproduces the charge assignments of Baez and Huerta [[reference](#ref-8)]. With `colours = bit_r + bit_g + bit_b`, electric charge is `bit_u - colours / 3`, while left and right weak isospin are `(bit_u - bit_d) / 2` and `(bit_u + bit_d - 1) / 2`. Flipping only the weak down bit exchanges left- and right-handed states at fixed charge. That flip matches left multiplication by the Higgs direction `s`, which anticommutes with `-sa` and commutes with the four other generators.

Two internal volumes divide the 32 states in half [[reference](#ref-8)]. The colour volume `rgbuvw` distinguishes matter from antimatter, while the full internal volume `sadergbuvw` distinguishes handedness, each read relative to right multiplication by `sa`. Charge conjugation acts by right multiplication by `sdrgb`, commuting with every left action while reversing `sa` and flipping all diagonal charge eigenvalues together.

That matter–antimatter split separates proposed quark–lepton mixing generators. The Pati–Salam generator `0.5 * (gb - vw)` maps a left-handed red up quark to a neutrino up to a sign, whereas the $\mathrm{SU}(5)$ generator `0.5 * (dg + ev)` maps the same quark to an antiquark. Both preserve internal chirality, yet only the first preserves matter versus antimatter.

## Appendix: the twelve common generators

The 45 independent bivector generators of $\mathrm{Spin}(10)$ can be tested for two symmetry conditions inside the ten internal directions [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)]. Of those 45 generators, 25 preserve the sum `-sa + de + ru + gv + bw`, and removing that common phase leaves the 24 generators of $\mathrm{SU}(5)$. Independently, 21 generators preserve the weak volume `sade` and hence the split between four weak and six colour directions, forming the Pati–Salam algebra $\mathfrak{so}(4) \oplus \mathfrak{so}(6)$.

Intersecting those two subspaces leaves a twelve-dimensional algebra coinciding with the Standard Model algebra $\mathfrak{u}(1)_Y \oplus \mathfrak{su}(2)_L \oplus \mathfrak{su}(3)_C$ [[reference](#ref-8)]. Projecting each basis onto the other verifies that both spaces span the exact same twelve generators. Inside this common group, a product of three non-identity rotors (one hypercharge, one weak and one colour) equals the identity, generating the discrete $\mathbb Z_6$ kernel in the quotient $G_{\mathrm{SM}}/\mathbb Z_6$ [[reference](#ref-8)].

<p align="center"><img src="https://media.numga.org/articles/particles_14d_sectors_and_slices-ac538549.png" alt="Two-panel architectural map showing the forty-five-bivector Spin(10) intersection of SU(5) and Pati-Salam into the twelve-plane Standard Model on the left, and the active slice ladder from four to fourteen dimensions alongside three joined spacetime-by-internal crossings on the right" width="803" /></p>

*On the left, twelve generators are common to both algebras, twelve belong only to the first, nine only to the second and twelve to neither. The right panel [[code](../examples/standard_model/spectrometer/scenarios.py#L164)] shows which directions enter the individual calculations and how the internal and spacetime sectors interact.*

## Appendix: conditional weak mixing angle

A common normalization across all internal bivector rotations fixes a specific tree-level value for the weak mixing angle. In the convention `hypercharge = 2 * weak_isospin_right + baryon_minus_lepton`, electric charge equals left weak isospin plus half the hypercharge. Pairing each bivector with its dual through the regressive product [[chapter](regressive_product.md)] measures the relative weights of those terms.

```python
internal_vacuum = Bivector.dual()                                               # [] Antibivector- <- Bivector+
weak_weight = weak_isospin_left & internal_vacuum(weak_isospin_left)            # [] Scalar+
hypercharge_weight = (hypercharge / 2) & internal_vacuum(hypercharge / 2)       # [] Scalar+
charge_weight = electric_charge & internal_vacuum(electric_charge)              # [] Scalar+
```

Because the weak and hypercharge terms are orthogonal, their weights `1/8` and `5/24` sum to the electric charge weight `1/3`. The weak share `weak_weight / charge_weight` therefore gives $\sin^2\theta_W = 3/8$ under this common normalization [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)]. Allowing distinct couplings for the three gauge interactions amounts to weighting the corresponding bivectors independently.

## Appendix: locking spacetime and internal handedness

Lorentz transformations and internal $\mathrm{Spin}(10)$ rotations can be combined inside one fourteen-dimensional spin group, as Nesti and Percacci examine [[reference](#ref-9)]. In the signature `x+ y+ z+ t-` joined with ten positive internal directions, the spacetime volume `xyzt` and the internal volume `sadergbuvw` each square to minus one, so their product squares to plus one.

Selecting the positive eigenspace of that product ties spacetime and internal handedness together. Wherever the internal volume acts as right multiplication by `sa`, the spacetime volume acts as right multiplication by `-sa`, and conversely. The single-generation calculation [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] checks this relation on all 32 matter and antimatter states. Because a spatial reflection reverses the spacetime volume, this lock connects the internal distinction between left- and right-handed states directly to physical mirror asymmetry.

## Related work

Expressing the Dirac equation in real spacetime algebra with right multiplication by a fixed timelike vector for mass and a fixed spatial plane for phase was developed by Hestenes [[reference](#ref-1)]. That eight-component equation represents a single electron, with left spacetime rotations commuting with the right phase action. Moving mass and phase into internal directions [[chapter](phase_and_rotation.md#a-spacetime-phase-plane)] allows a common generator for charged and neutral particles, while the full even multivector of the six-dimensional electron model carries four equivalent copies.

Describing relativistic fermions by inhomogeneous differential forms goes back to Ivanenko, Landau and Kähler, and the corresponding lattice and simplicial equations are studied by Becher, Joos, Rabin and Catterall [[reference](#ref-2)]. The geometric derivative of discrete differential geometric algebra [[chapter](ddga.md)] likewise acts across cell grades.

Unitary Lie algebras can be realized as bivectors preserving a symplectic two-form inside real Clifford algebras, as shown by Doran, Hestenes, Sommen and Van Acker [[reference](#ref-3)]. Clifford and division algebra descriptions of particle symmetries include work by Chisholm and Farwell, Trayling and Baylis, Furey and Lasenby [[reference](#ref-4)].

The relation between the internal rotations and grand unified group theory [[appendix](#appendix-five-bit-representation-of-one-generation)] connects directly to the five-bit construction of Baez and Huerta [[reference](#ref-8)]. Including both spacetime and internal rotations inside a fourteen-dimensional spin group is studied by Nesti and Percacci [[reference](#ref-9)]. Other approaches to gravity through local rotations include those of Lasenby, Doran and Gull and of MacDowell and Mansouri [[reference](#ref-9)].

Modelling baryons as topological solitons of a pion field goes back to Skyrme, and multi-Skyrmions were constructed from instanton holonomies by Atiyah and Manton [[reference](#ref-5)]. Their polyhedral shapes are described through rational maps by Houghton, Manton and Sutcliffe [[reference](#ref-5)]. The contribution of bound valence quarks to baryon stability is studied by Kahana, Ripka and Soni [[reference](#ref-6)].

The distinction between intrinsic and extrinsic orientation and their regressive pairing follows Dorst and Gunn [[reference](#ref-7)].

Treating rest mass as momentum in an internal direction relates the electron equation to Kaluza–Klein theory. A compact circle admits a tower of harmonics, while on a two-cell loop [[chapter](discrete_geometric_waves.md#compact-directions)] only the alternating mode acquires a mass. Related constructions include gauge–Higgs unification and the two-sheet geometry of Connes and collaborators [[reference](#ref-10)].

A calculation of mass from localization on separated walls [[notebook](../examples/standard_model/domain_wall/mass_from_distance.ipynb)] follows work by Kaplan and by Arkani-Hamed and Schmaltz [[reference](#ref-11)]. A model of three generations from magnetic flux through an internal torus [[notebook](../examples/standard_model/three_generations/three_generations.ipynb)] follows Cremades, Ibáñez and Marchesano [[reference](#ref-11)].

## References

1. <a id="ref-1"></a>[*Real Spinor Fields*](https://davidhestenes.net/geocalc/pdf/RealSpinorFields.pdf) (David Hestenes, *Journal of Mathematical Physics*, Vol. 8, pp. 798–808, 1967), [*Observables, Operators, and Complex Numbers in the Dirac Theory*](https://davidhestenes.net/geocalc/pdf/Observ-opers.pdf) (David Hestenes, *Journal of Mathematical Physics*, Vol. 16, pp. 556–572, 1975), and [*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, pp. 691–714, 2003).
2. <a id="ref-2"></a>*Der innere Differentialkalkül* (Erich Kähler, *Rendiconti di Matematica e delle sue Applicazioni*, Ser. 5, Vol. 21, pp. 425–523, 1962), [*The Dirac–Kähler equation and fermions on the lattice*](https://doi.org/10.1007/BF01614426) (P. Becher and H. Joos, *Zeitschrift für Physik C*, Vol. 15, pp. 343–365, 1982), [*Homology theory of lattice fermion doubling*](https://doi.org/10.1016/0550-3213(82)90434-5) (Jeffrey M. Rabin, *Nuclear Physics B*, Vol. 201, pp. 315–332, 1982), and [*Kähler-Dirac fermions on Euclidean dynamical triangulations*](https://arxiv.org/pdf/1810.10626) (Simon Catterall, Jack Laiho, and Judah Unmuth-Yockey, *Physical Review D*, Vol. 98, 114503, 2018; `arXiv:1810.10626`).
3. <a id="ref-3"></a>[*Lie groups as spin groups*](https://davidhestenes.net/geocalc/pdf/LGasSG.pdf) (Chris Doran, David Hestenes, Franciscus Sommen, and Nadine Van Acker, *Journal of Mathematical Physics*, Vol. 34, pp. 3642–3669, 1993).
4. <a id="ref-4"></a>*Unified spin gauge theory of electroweak and gravitational interactions* (J. S. R. Chisholm and R. S. Farwell, *Journal of Physics A*, Vol. 22, pp. 1059–1071, 1989), [*A geometric basis for the standard-model gauge group*](https://arxiv.org/pdf/hep-th/0103137) (Greg Trayling and William E. Baylis, *Journal of Physics A*, Vol. 34, pp. 3309–3324, 2001; `hep-th/0103137`), [*SU(3)_C x SU(2)_L x U(1)_Y (x U(1)_X) as a symmetry of division algebraic ladder operators*](https://arxiv.org/pdf/1806.00612) (Cohl Furey, *European Physical Journal C*, Vol. 78, 375, 2018; `arXiv:1806.00612`), [*Three generations, two unbroken gauge symmetries, and one eight-dimensional algebra*](https://arxiv.org/pdf/1910.08395) (Cohl Furey, *Physics Letters B*, Vol. 785, pp. 84–89, 2018; `arXiv:1910.08395`), and [*Some recent results for SU(3) and Octonions within the Geometric Algebra approach to the fundamental forces of nature*](https://arxiv.org/pdf/2202.06733) (Anthony Lasenby, *Mathematical Methods in the Applied Sciences*, Vol. 47, pp. 1471–1491, 2024; `arXiv:2202.06733`).
5. <a id="ref-5"></a>[*A Non-Linear Field Theory*](https://doi.org/10.1098/rspa.1961.0018) (T. H. R. Skyrme, *Proceedings of the Royal Society of London A*, Vol. 260, pp. 127–138, 1961), [*A unified field theory of mesons and baryons*](https://doi.org/10.1016/0029-5582(62)90775-7) (T. H. R. Skyrme, *Nuclear Physics*, Vol. 31, pp. 556–569, 1962), *Skyrmions from instantons* (M. F. Atiyah and N. S. Manton, *Physics Letters B*, Vol. 222, pp. 438–442, 1989), and [*Rational Maps, Monopoles and Skyrmions*](https://arxiv.org/pdf/hep-th/9705151) (Conor J. Houghton, Nicholas S. Manton, and Paul M. Sutcliffe, *Nuclear Physics B*, Vol. 510, pp. 507–537, 1998; `hep-th/9705151`).
6. <a id="ref-6"></a>[*Soliton with valence quarks in the chiral invariant σ-model*](https://doi.org/10.1016/0375-9474(84)90306-3) (Sidney Kahana, Georges Ripka, and Vikram Soni, *Nuclear Physics A*, Vol. 415, pp. 351–364, 1984).
7. <a id="ref-7"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024), and [*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; `arXiv:1101.4542`).
8. <a id="ref-8"></a>[*The Algebra of Grand Unified Theories*](https://arxiv.org/pdf/0904.1556) (John C. Baez and John Huerta, *Bulletin of the American Mathematical Society*, Vol. 47, No. 3, pp. 483–552, 2010; `arXiv:0904.1556v2`).
9. <a id="ref-9"></a>[*Chirality in unified theories of gravity*](https://arxiv.org/pdf/0909.4537) (Francesco Nesti and Roberto Percacci, *Physical Review D*, Vol. 81, 025010, 2010; `arXiv:0909.4537`), [*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran, and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003), and *Unified Geometric Theory of Gravity and Supergravity* (S. W. MacDowell and F. Mansouri, *Physical Review Letters*, Vol. 38, pp. 739–742, 1977).
10. <a id="ref-10"></a>[*Zum Unitätsproblem der Physik*](https://arxiv.org/pdf/1803.08616) (Theodor Kaluza, *Sitzungsberichte der Preußischen Akademie der Wissenschaften*, pp. 966–972, 1921; English translation in *International Journal of Modern Physics D*, Vol. 27, 1870001, 2018; `arXiv:1803.08616`), *Quantentheorie und fünfdimensionale Relativitätstheorie* (Oskar Klein, *Zeitschrift für Physik*, Vol. 37, pp. 895–906, 1926), *A new six-dimensional approach to the Weinberg–Salam model* (N. S. Manton, *Nuclear Physics B*, Vol. 158, pp. 141–153, 1979), *Search for a realistic Kaluza–Klein theory* (Edward Witten, *Nuclear Physics B*, Vol. 186, pp. 412–428, 1981), and [*Gravity and the Standard Model with Neutrino Mixing*](https://arxiv.org/pdf/hep-th/0610241) (Ali H. Chamseddine, Alain Connes, and Matilde Marcolli, *Advances in Theoretical and Mathematical Physics*, Vol. 11, pp. 991–1089, 2007; `hep-th/0610241`).
11. <a id="ref-11"></a>[*A Method for Simulating Chiral Fermions on the Lattice*](https://arxiv.org/pdf/hep-lat/9206013) (David B. Kaplan, *Physics Letters B*, Vol. 288, pp. 342–347, 1992; `hep-lat/9206013`), [*Hierarchies without Symmetries from Extra Dimensions*](https://arxiv.org/pdf/hep-ph/9903417) (Nima Arkani-Hamed and Martin Schmaltz, *Physical Review D*, Vol. 61, 033005, 2000; `hep-ph/9903417`), and [*Computing Yukawa Couplings from Magnetized Extra Dimensions*](https://arxiv.org/pdf/hep-th/0404229) (D. Cremades, L. E. Ibáñez, and F. Marchesano, *Journal of High Energy Physics*, 05 (2004) 079; `hep-th/0404229`).
12. <a id="ref-12"></a>[*Mean Lives of the 2p and 3p Levels in Atomic Hydrogen*](https://doi.org/10.1103/PhysRev.148.1) (William S. Bickel and Allan S. Goodman, *Physical Review*, Vol. 148, No. 1, pp. 1–4, 1966; beam-foil measurement `1.600 ± 0.004 ns` for the hydrogen `2p` level), paired with the H I Lyman-alpha vacuum wavelength (`121.567 nm`) from the [*NIST Atomic Spectra Database*](https://doi.org/10.18434/T4W30F) (A. Kramida, Yu. Ralchenko, J. Reader, and NIST ASD Team, National Institute of Standards and Technology, Gaithersburg, MD; giving `3.95 ± 0.01` million optical cycles per measured lifetime, beside the NIST tabulated theoretical value `3.94` million cycles).
