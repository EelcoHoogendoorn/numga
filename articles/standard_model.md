# The Standard Model

This document walks through a wave-based model of the Standard Model in real geometric algebra and extensors, combining four-dimensional spacetime with ten orthogonal internal directions of positive square. Motion, spin, rest mass, electric charge, weak handedness, nuclear binding and quark colour then share one algebraic structure, with force carriers and matter interactions arising where spacetime meets the internal sector.

The entire treatment is formulated in terms of classical gauge fields and first-quantized wavefunctions. Within that scope, each slice of the algebra yields compact real wave equations that run directly as simulations and pass quantitative physical checks from an isolated electron through electroweak symmetry breaking, colour dynamics, topological nuclei, atoms and the joined fourteen-dimensional fermion sector.

## Introduction

Extending an algebra with extra basis directions repeatedly brings separate physical descriptions into one object. Extending three-dimensional space `x+ y+ z+` with a temporal direction `t-` models electric and magnetic fields as one spacetime bivector `field = -(gradient ^ potential)`. Extending space with a degenerate projective direction models rotations and translations as one rigid motion, and extending spacetime with degenerate directions for thermodynamic variables models coupled transport in the mixed planes between space and state ([Complementarity](complementarity.md), [Geometry and quantities](thermodynamics.md)).

Extending spacetime `x+ y+ z+ t-` with ten orthogonal internal directions of positive square is a step of the same kind. That fourteen-dimensional real algebra splits into three mutually commuting sectors:

| Sector | Basis directions | Physical role |
| --- | --- | --- |
| Spacetime | `x+ y+ z+ t-` | Space, time, rotations, Lorentz boosts, gravitational connection |
| Mass, weak and nuclear | `s+ a+ d+ e+` | Rest mass, Higgs vector, weak carriers, topological nuclei |
| Colour and lepton | `r+ g+ b+ u+ v+ w+` | Three quark colours with phase partners, eight gluon planes, baryon-minus-lepton charge |

Just as in thermodynamics, neither half on its own holds the dynamics that arises when the two are joined. Spacetime alone describes kinematics, Lorentz curvature and vacuum electromagnetic waves once their single abelian charge plane is factored out. The ten-dimensional internal sector alone describes static charge tables, weak doublets and colour multiplets with no propagation in space, no physical mirror reflection and no dynamical forces. Joining the two sectors creates the mixed objects in which particle dynamics takes place:

| Sector combination | Algebraic objects | Physical role |
| --- | --- | --- |
| Spacetime alone | Lorentz bivectors and spacetime curvature | Rotations, boosts, spin precession, gravity |
| Spacetime joined with internal | `potential * electric_charge`, `spacetime_gradient` with `mass_field`, total parity `xyzt * sadergbuvw` | Photons, weak and gluon carriers, rest mass, Lorentz forces, radiation reaction, mirror-asymmetric weak forces, topological nuclei |
| Internal alone | Rotation planes in `s+ a+ d+ e+` and `r+ g+ b+ u+ v+ w+` | Charge quantization, weak-isospin and colour multiplets, generation charge balances |

This model represents every force carrier as a metric-free `connection` mapping an [intrinsic](orientation.md) spacetime step into an extrinsic rotation plane, and its field strength as a `curvature` mapping an intrinsic spacetime two-patch into an extrinsic holonomy plane. The rotation planes of spacetime and those of the internal directions enter both maps as two terms:

```python
connection = lorentz_connection + gauge_connection                              # [] Bivector+ <- Antivector-
curvature = spacetime_curvature + gauge_curvature                               # [] Bivector+ <- Antibivector-
```

Fields are paired with charges, currents and steps through the [regressive product](regressive_product.md) of an extrinsic element with an intrinsic one ([Complementarity](complementarity.md)). In this representation, gluons map spacetime steps into the eight colour planes, weak carriers map them into the self-dual planes of `s+ a+ d+ e+`, Lorentz gravity maps them into the six spacetime rotation planes, and the photon maps spacetime steps onto a single internal electric-charge plane that reduces to `sa` for an isolated electron. That internal charge plane stays distinct from spacetime electric–magnetic duality (`xyzt`), spatial spin and rest oscillation, and remains unchanged under a spatial mirror ([Phase and rotation](phase_and_rotation.md)).

<p align="center"><img src="https://media.numga.org/articles/particles_14d_bivector_atlas-a357d2b5.png" alt="Fourteen-by-fourteen bivector atlas of the joined spacetime, mass-weak, and colour-lepton algebra showing block structure in the upper triangle and active-generator basis-plane support with the four electric-charge planes in the lower triangle" width="803" /></p>

*Fourteen-dimensional bivector atlas across spacetime (`x y z t`), mass and weak (`s a d e`), and colour and lepton (`r g b u v w`) directions, showing sector block architecture in the upper triangle and the basis-plane support of active generators in the lower triangle ([magnetic spectrometer](../examples/standard_model/spectrometer/spectrometer.ipynb)).*

One real vector `mass_field` in `s+ a+ d+ e+` models four regimes according to how it varies across space:

| Behaviour of `mass_field` in `s+ a+ d+ e+` | Physical model | Representative notebooks |
| --- | --- | --- |
| Uniform `mass * s` | Relativistic electron | [compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb), [fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb), [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) |
| Varying length in a quartic well | Higgs boson and weak carriers | [electroweak symmetry breaking](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb), [the Higgs boson](../examples/standard_model/electroweak_higgs/higgs_boson.ipynb), [weak handedness](../examples/standard_model/electroweak_higgs/weak_handedness.ipynb) |
| Winding in the `(s, a)` plane | Planar mass vortex | [mass vortex](../examples/standard_model/compactified_mass/mass_vortex.ipynb) |
| Unit winding over `(s, a, d, e)` | Nuclei, bound quarks and atoms | [light nuclei](../examples/standard_model/nuclear_skyrmions/nuclear_skyrmions.ipynb), [atoms](../examples/standard_model/atoms/atoms.ipynb), [covalent hydrogen molecule](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb) |

## An electron

The simplest active slice joins spacetime `x+ y+ z+ t-` with the two internal directions `s+ a+` from the mass sector. An even-grade multivector field `electron` models a massive, charged, spinning electron coupled to a spacetime electromagnetic `potential` through one first-order real relation:

```python
(spacetime_gradient - charge * potential * sa) * electron + electron * (mass * s) == 0   # [] Odd+
```

Here `spacetime_gradient` is the spacetime geometric derivative, `charge` is the electric charge, `mass` is the rest mass, `s` is the internal mass direction and `sa` is the internal electric phase plane. No spacetime basis vector or plane (`x`, `y`, `z`, `t`, `xy` or `xyzt`) appears anywhere in the equation. Under any spatial rotation or Lorentz boost `rotor` acting from the left, `spacetime_gradient` and `potential` transform as `rotor >> spacetime_gradient` and `rotor >> potential` while `electron` transforms as `rotor * electron`. Because every product built from `s` and `a` commutes with every product built from `x`, `y`, `z` and `t`, Lorentz invariance is manifest on sight, and spatial spin rotations in `xy`, `yz` and `zx` commute identically with left-acting electric phase rotors `(angle * sa).exp()`.

Multiplying the wave equation on the left by an observer's timelike unit vector `t` (`t * t == -1`) splits `t * spacetime_gradient` directly into a scalar time derivative `rate` and a relative spatial bivector `relative_gradient = t ^ spacetime_gradient`, while `t * potential` splits the potential into its observer-frame scalar and relative spatial parts:

```python
relative_gradient = t ^ spacetime_gradient                                                            # [] Bivector+
rate = -(relative_gradient - charge * (t * potential) * sa) * electron - t * electron * (mass * s)    # [] Even+
electron_duality = (t >> Even).dual_inverse()                                                         # [] Even- <- Even+
probability = (electron_duality(electron) & electron).select[0]                                       # [] Scalar+
```

The right-hand side is skew-adjoint under the positive-definite pairing given by `electron_duality`, conserving `probability` at every step, and pulling that pairing back against a spacetime vector through `.adjugate()` yields the conserved intrinsic four-current directly. An even multivector of this six-dimensional slice has thirty-two real components that decompose under commuting right-acting symmetries into four identical eight-component electron sectors; the equation evolves all four copies identically under every rotation and boost, and every physical observable agrees across them.

Changing the local phase convention in `sa` together with `potential` leaves the electromagnetic field unchanged while two paths enclosing magnetic flux still acquire a measurable relative phase. In an [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) example, an electron pulse splits around an excluded tube of magnetic flux where the field vanishes along every accessible path, yet the accumulated phase rotation in `sa` cancels the amplitude on the symmetry axis at half a flux quantum ([Phase and rotation](phase_and_rotation.md#an-internal-phase-plane)).

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-3a3414f9.webp" alt="Two panels of an electron pulse splitting around a ring and recombining on the far side: bright violet-blue vertex and horizontal-edge peak on the symmetry axis without flux on the left, shifting to a vertex null and green transverse-edge peak on the axis with half a quantum of flux on the right" width="528" /></p>

*An electron pulse splits around an excluded flux tube and recombines on the right (vertices blue, horizontal edges red, vertical edges green): constructive reinforcement on the symmetry axis at zero flux (left) versus cancellation of the blue vertex channel and a transverse green peak on the axis at half a flux quantum (right, [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)).*

Coupling the electron and electromagnetic field both ways feeds the conserved Noether four-current directly back into Maxwell's equations while conserving discrete Gauss's law and total energy. Two mutually coupled pulses bend apart for like charges and inward for opposite charges, each steered solely by the retarded electromagnetic waves radiated by the other ([two charges and their field](../examples/standard_model/two_way_qed/two_way_qed.ipynb)).

<p align="center"><img src="https://media.numga.org/articles/particles_two_way_qed_moller_scattering-262170c7.webp" alt="Two hexagonal chambers showing live two-way retarded electromagnetic scattering: two like-charge electron pulses deflecting away from each other on the left, and opposite-charge pulses bending toward each other on the right" width="530" /></p>

*Live two-way retarded scattering: like-charge pulses emit electromagnetic wakes and deflect away from their initial dashed tracks (left), whereas opposite charges pull inward toward one another (right, [two charges and their field](../examples/standard_model/two_way_qed/two_way_qed.ipynb)).*

Across free propagation, applied magnetic and Coulomb fields, and two-way electromagnetic coupling, this single equation passes the relativistic electron and electrodynamics checks collected below:

| Physical test | Signature verified | Example notebook |
| --- | --- | --- |
| Free relativistic dispersion | `energy ** 2 == momentum ** 2 + mass ** 2`, isotropic over `s, a, d, e` | [compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb) |
| Relativistic Landau levels | Lowest level at rest mass with half degeneracy (`g = 2`) | [Landau levels](../examples/standard_model/compactified_mass/landau_levels.ipynb) |
| Spin–orbit well inversion | Positive in potential well, zero at equal shares, negative in mass well | [spin and orbit](../examples/standard_model/compactified_mass/spin_orbit.ipynb) |
| Trembling motion | Opposite-energy superposition trembling at rest beside gliding packet | [Zitterbewegung](../examples/standard_model/compactified_mass/zitterbewegung.ipynb) |
| Relativistic fine structure | Sommerfeld `2p` splitting, Breit–Landé `g` factors, equal-well cancellation | [fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb) |
| Zeeman to Paschen–Back crossover | Allowed parity crossings, avoided crossing, strong-field spin decoupling | [fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb) |
| Aharonov–Bohm interference | Exact axis null at half a flux quantum, full visibility at one turn | [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) |
| Two-way retarded scattering | Like-charge repulsion, opposite-charge attraction, discrete Gauss's law | [two charges and their field](../examples/standard_model/two_way_qed/two_way_qed.ipynb) |
| Radiative decay and screening | Closed-box energy conservation, `2p` to `1s` decay, helium orbital screening | [two charges and their field](../examples/standard_model/two_way_qed/two_way_qed.ipynb) |

In group-theoretic terms, phase rotations $\exp(\alpha\,sa)$ in the internal electric phase plane form the abelian gauge group $\mathrm{U}(1)$ of electromagnetism.

## Weak forces and mirror asymmetry

Allowing the length of the four-component `mass_field` in `s+ a+ d+ e+` to vary inside a quartic potential `(quartic_coupling / 4) * (mass_field.squared() - vacuum_scale ** 2) ** 2` models the Higgs field, and coupling internal rotations in `s+ a+ d+ e+` to spacetime derivatives introduces weak interactions and mirror asymmetry inside the same sector.

The six rotation planes of `s+ a+ d+ e+` split under left multiplication by the internal volume element `internal_volume = sade` (`internal_volume ** 2 == +1`) into two commuting triples: three self-dual planes (`internal_volume * plane == +plane`) and three anti-self-dual planes (`internal_volume * plane == -plane`). Coupling the three self-dual planes with strength `weak_coupling` and the third anti-self-dual plane with strength `hypercharge_coupling` forms the covariant derivative `covariant_derivative(mass_field) = spacetime_gradient(mass_field) + (weak_coupling * weak_potential + hypercharge_coupling * hypercharge_potential).commutator(mass_field)`.

Around the broken vacuum `vacuum_scale * s`, separate weak and hypercharge couplings weigh the gauge planes unequally, and pulling `covariant_derivative(mass_field)` back through its adjugate turns the gauge-boson mass spectrum into one eigenproblem against those weights ([electroweak symmetry breaking](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb)). The electromagnetic plane `de` commutes with `s` so the photon stays massless, while the remaining three directions give massive charged `W` bosons (`mass_W = weak_coupling * vacuum_scale / 2`) and a neutral `Z` boson obeying `mass_Z == mass_W / cos(mixing_angle)` with custodial ratio `1` across all mixing angles.

<p align="center"><img src="https://media.numga.org/articles/electroweak_higgs_mass_waves-73c9b257.webp" alt="Four-lane live nonlinear gauge-Higgs wave animation showing a light-cone photon pulse beside massive Klein-Gordon wakes for W, Z, and the radial Higgs boson" width="560" /></p>

*Live nonlinear gauge–Higgs wave propagation across four lanes from top to bottom: a massless photon pulse travelling cleanly on the light cone, followed by massive dispersive wakes for the charged `W`, neutral `Z` and radial Higgs boson ([electroweak symmetry breaking](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb)).*

Inside the even-grade fermion field `psi`, opposite spacetime parities lock internal weak handedness directly to the spatial mirror `x >>`. Electron, Higgs field and [topological nuclei](#nuclei-and-atoms) all share one wave relation, `covariant_spacetime_gradient * psi + psi * (yukawa * mass_field) == 0`, differing only in how `mass_field` varies across space. The electroweak sector passes the symmetry-breaking and parity tests below:

| Physical test | Signature verified | Example notebook |
| --- | --- | --- |
| Gauge-boson mass spectrum | Massless photon, `mass_Z == mass_W / cos(mixing_angle)`, custodial ratio `1` | [electroweak symmetry breaking](../examples/standard_model/electroweak_higgs/electroweak_higgs.ipynb) |
| Higgs radial and angular modes | Massive radial Higgs ripple; directional turns become massive `W` and `Z` | [the Higgs boson](../examples/standard_model/electroweak_higgs/higgs_boson.ipynb) |
| Charged weak mirror asymmetry | Complete left-handed flavour flip, zero conversion on spatial mirror | [weak handedness](../examples/standard_model/electroweak_higgs/weak_handedness.ipynb) |
| Neutral-current couplings | Species-dependent `Z` drifts, near-zero vector force on electron | [neutral currents](../examples/standard_model/electroweak_higgs/neutral_currents.ipynb) |
| Dirac neutrino mass | Subluminal propagation with sterile right-handed mixing | [neutrino mass](../examples/standard_model/electroweak_higgs/neutrino_mass.ipynb) |

In group-theoretic terms, the self-dual and anti-self-dual triples span $\mathfrak{su}(2)_L$ and $\mathfrak{su}(2)_R$ inside $\mathrm{Spin}(4) = \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R$, and coupling $\mathfrak{su}(2)_L$ together with the third right-handed generator realizes the electroweak gauge group $\mathrm{SU}(2)_L \times \mathrm{U}(1)_Y$ spontaneously broken to electromagnetic $\mathrm{U}(1)_{\mathrm{em}}$ along $d \wedge e$.

## Quark colour and the electron beside it

Strong colour charges are modelled in the orthogonal six-dimensional sector `r+ g+ b+ u+ v+ w+`, pairing three quark colour directions `(r, g, b)` with three phase directions `(u, v, w)`. Because every direction in `r+ g+ b+ u+ v+ w+` commutes with spacetime `x+ y+ z+ t-` and with the mass sector `s+ a+ d+ e+`, colour rotations leave spacetime motion, rest mass and weak couplings unchanged. This representation assigns intrinsic orientation to quark states and three-quark joins, and complementary extrinsic orientation to antiquark readouts, rotation planes and invariant volume forms ([Complementarity](complementarity.md)). Fixing one extrinsic three-quark volume,

```python
colour_phase = ru + gv + bw                                                     # [] Bivector+
baryon_volume = rgb - rvw - ugw - uvb                                           # [] Trivector+
stabilizer = Bivector.commutator(baryon_volume)                                 # [] Trivector+ <- Bivector+
obstruction = stabilizer.adjugate()(stabilizer.dual())                          # [] Antibivector- <- Bivector+
```

sorts the fifteen rotation planes of `r+ g+ b+ u+ v+ w+` into eight gluon planes that leave `baryon_volume` fixed, six quark–lepton mixing planes at eigenvalue `4`, and one baryon-minus-lepton plane `colour_phase` at eigenvalue `12`. Every gluon plane commutes automatically with `colour_phase` and exponentiates into real rotors preserving meson pairings, two-quark symplectic pairings and three-quark baryon neutrality, while reflecting the phase directions with `uvw` exchanges quarks and antiquarks.

Placing the lepton beside the three quark colours as a fourth colour, as Pati and Salam proposed, explains why quark electric charges come in thirds. Adjoining a lepton direction `l` and its phase partner `p` leaves fifteen rotation planes that preserve four distinct fermions, and the three-quark volume splits them into the eight gluon planes, six quark–lepton planes and one traceless diagonal plane measuring baryon number minus lepton number. Because that plane sums to zero across the four colours, it assigns `+1/3` to each quark colour against `-1` on the lepton, fixing the electric charges of one generation, electrical neutrality of hydrogen, cancellation of every gauge anomaly across quarks and leptons (requiring a right-handed neutrino), and the tree-level mixing ratio `3/8`.

Evolving all eight gluon planes and three-colour quark fields together couples field strength, colour charges and colour currents through one map from intrinsic colour charges to extrinsic gluon planes. Bare classical colour fields remain scale-invariant and do not dynamically confine quarks into protons; letting the unit direction of `mass_field` in `s+ a+ d+ e+` wind across space models the low-energy nuclear phase as a topological mass background that binds chiral quark modes. The colour and fourth-colour sector passes the algebraic and dynamical checks below:

| Physical test | Signature verified | Example notebook |
| --- | --- | --- |
| Gluon stabilizer spectrum | `8` gluon planes, `6` quark–lepton planes, `1` baryon-minus-lepton plane | [eight gluons](../examples/standard_model/colour_charge/eight_gluons.ipynb) |
| Quark and gluon charge triangles | Opposite quark and antiquark triangles matching `6` ladder gluons | [colour charges](../examples/standard_model/colour_charge/colour_charges.ipynb) |
| One-gluon exchange forces | Singlet attraction `4/3`, diquark `2/3`, octet repulsion `1/6`, sextet `1/3` | [colour binding](../examples/standard_model/colour_charge/colour_binding.ipynb) |
| Non-abelian gluon collision | `rg` and `gb` pulses ignite third-colour `rb` wave; abelian passes through | [live colour dynamics](../examples/standard_model/qcd_dynamics/qcd_dynamics.ipynb) |
| Quark–gluon scattering and gauge | Local plaquette covariance, Gauss's law, gauge-invariant singlet density | [quark–gluon scattering](../examples/standard_model/qcd_dynamics/quark_gluon_scattering.ipynb), [three quarks](../examples/standard_model/qcd_dynamics/three_quarks.ipynb) |
| Fourth-colour lepton split | Traceless `B - L` assigns `+1/3` to three quarks and `-1` to lepton | [fourth colour](../examples/standard_model/fourth_colour/fourth_colour.ipynb) |
| Generation anomaly cancellation | Linear and cubic charge sums vanish; fails without right-handed neutrino | [charge thirds](../examples/standard_model/fourth_colour/charge_thirds.ipynb) |

In group-theoretic terms, the six-dimensional colour sector carries $\mathrm{Spin}(6) = \mathrm{SU}(4)$ across its fifteen planes, breaking under the baryon stabilizer into $\mathfrak{su}(3)_C$ (eight gluons, quadratic Casimirs $C_F = 4/3$ and $C_A = 3$), $\mathfrak{u}(1)_{B-L}$ (`colour_phase`) and six leptoquarks ($C_F = 15/8$, $C_A = 4$), while combining $\mathrm{Spin}(4)$ and $\mathrm{Spin}(6)$ inside the ten-dimensional internal space embeds directly into $\mathrm{Spin}(10)$. Generation consistency balances read $\operatorname{Tr}(B - L) = \operatorname{Tr}(Q) = \operatorname{Tr}(Y) = \operatorname{Tr}(\mathrm{SU}(3)^2 Y) = \operatorname{Tr}(\mathrm{SU}(2)_L^2 Y) = \operatorname{Tr}(Y^3) = \operatorname{Tr}((B - L)^3) = 0$.

## Nuclei and atoms

Holding `mass_field` in `s+ a+ d+ e+` at fixed length while allowing its unit direction `mass_direction` to wind across space models confined nuclei, bound chiral quarks, electrically neutral atoms and covalent molecules inside the same algebra. In three dimensions, `pion_rotor = s * mass_direction` winds over the unit three-sphere of `s+ a+ d+ e+`, so the signed internal volume swept by `mass_direction` paired against `sade` counts integer baryon number directly, and coupling that field to electromagnetism assigns each nucleus its electric charge `isospin_3 + baryon_number / 2`.

Placing a winding `mass_direction` directly into the fermion equation,

```python
(spacetime_gradient - charge * potential * sa) * quark + quark * (mass * mass_direction) == 0   # [] Odd+
```

couples quarks chirally through the mass term itself because `mass_direction = s * pion_rotor = pion_rotor.reverse() * s` acts with opposite pion orientations on even and odd spacetime grades. A topological baryon pulls a chiral valence quark level across zero energy while topologically trivial deformations of `mass_field` stay gapped, exerting an outward quark pressure against core collapse ([compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb)).

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_electron_to_baryon-3340146e.webp" alt="Side-by-side live animation showing a relativistic orbiting electron on the left beside a valence quark bound inside a toroidal Skyrmion baryon on the right, each drawn as the surface of its density coloured by the local mass direction" width="604" /></p>

*One real wave operator stepping two regimes side by side: an electron bound in a scalar well with uniform mass direction `s` (left, grey shell) beside a chiral valence quark bound inside a winding toroidal baryon coloured by pion orientation in `s+ a+ d+ e+` (right, [compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb)).*

Minimizing the chiral field energy across integer baryon windings yields hollow symmetric polyhedra progressing from a spherical nucleon (`B = 1`), toroidal deuteron (`B = 2`), tetrahedral helium-3 (`B = 3`) and cubic helium-4 (`B = 4`) up to a twelve-windowed dodecahedron (lithium-7, `B = 7`) and a fullerene cage (carbon-12, `B = 12`), with binding energy per nucleon rising toward helium-4 ([nuclear binding](../examples/standard_model/nuclear_skyrmions/nuclear_binding.ipynb)). Two nucleons repel when aligned in isospin and fuse into a toroidal deuteron when one is turned by half a turn, and the same three-sphere dynamics runs live in a browser with interactive pokes and recoil ([light nuclei](../examples/standard_model/nuclear_skyrmions/nuclear_skyrmions.ipynb), [a struck nucleus](../examples/standard_model/nuclear_skyrmions/struck_nucleus.ipynb)).

<p align="center"><img src="https://media.numga.org/articles/nuclear_binding_polyhedra-679ea030.png" alt="Two-by-three gallery of relaxed topological nuclei coloured by pion orientation showing B equals 1 sphere, B equals 2 torus, and B equals 3 tetrahedron on the top row, and B equals 4 cube, B equals 7 hollow dodecahedron, and B equals 12 fullerene cage on the bottom row" width="776" /></p>

*Relaxed topological nuclei coloured by pion orientation in `a+ d+ e+`: nucleon sphere (`B = 1`), deuteron torus (`B = 2`), helium-3 tetrahedron (`B = 3`), helium-4 cube (`B = 4`), lithium-7 hollow dodecahedron (`B = 7`), and carbon-12 fullerene cage (`B = 12`, [nuclear binding](../examples/standard_model/nuclear_skyrmions/nuclear_binding.ipynb)).*

<p align="center"><img src="https://media.numga.org/articles/skyrmion_universe_li7-bb122266.webp" alt="Side-by-side periodic animation of a hollow lithium-7 dodecahedron Skyrmion nucleus vibrating through one period of its lowest bound normal mode: hard pion-coloured baryon isosurface with open pentagonal windows on the left beside signed blue-gold Derrick virial pressure on the right" width="644" /></p>

*Hollow lithium-7 dodecahedron (`B = 7`) oscillating through one period of its lowest bound vibrational mode: hard pion-coloured baryon isosurface showing the open pentagonal windows (left) beside signed Derrick virial pressure, with sapphire-blue confining pion tension surrounding the golden outward quartic core (right, [a struck nucleus](../examples/standard_model/nuclear_skyrmions/struck_nucleus.ipynb)).*

Binding real electrons to topological protons or a cubic helium-4 nucleus builds electrically neutral atoms and covalent molecules inside the same coupled system. Around a finite-size proton, the `2s` orbital rises monotonically above the degenerate `2p` triplet in proportion to squared nuclear radius ([atoms](../examples/standard_model/atoms/atoms.ipynb)). Between two live topological protons, a symmetric bonding electron cloud bridges the gap and pulls the protons into a bound covalent Morse well, whereas an antisymmetric antibonding cloud opens a nodal cleft between them and drives the two protons apart ([covalent hydrogen molecule](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)).

<p align="center"><img src="https://media.numga.org/articles/hydrogen_molecule_bonding_vs_antibonding-92d91662.webp" alt="Side-by-side live three-dimensional simulation of two faintly visible grey topological Skyrmion protons coupled two-way to a volumetric electron cloud coloured in RGB by its bivector phase: on the left a symmetric bonding bridge pulls the two protons inward into a covalent well, while on the right an antisymmetric antibonding cloud opens a dark central nodal plane and pushes the protons apart" width="362" /></p>

*Two live three-dimensional topological protons (faint grey nuclei) coupled two-way to a volumetric electron cloud mapped to RGB by its bivector phase. On the left, a symmetric bonding bridge pulls the protons inward into a covalent well; on the right, an antisymmetric antibonding cloud opens a dark central nodal plane and drives them apart ([covalent hydrogen molecule](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb)).*

The nuclear, chiral-quark, atomic and molecular models pass the quantitative checks collected below:

| Physical test | Signature verified | Example notebook |
| --- | --- | --- |
| Planar mass vortex | Bound gap states counting integer vortex winding, none without winding | [mass vortex](../examples/standard_model/compactified_mass/mass_vortex.ipynb) |
| Valence-quark spectral flow | Chiral quark level crosses zero energy; trivial mass bump stays gapped | [compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb) |
| Polyhedral light nuclei | Faddeev bound, hollow polyhedra (`B = 1` to `12`), helium-3 above tritium | [light nuclei](../examples/standard_model/nuclear_skyrmions/nuclear_skyrmions.ipynb), [nuclear binding](../examples/standard_model/nuclear_skyrmions/nuclear_binding.ipynb) |
| Two-nucleon channels and recoil | Aligned repulsion, half-turn deuteron fusion, winding-conserving recoil | [two nucleons](../examples/standard_model/nuclear_skyrmions/two_nucleons.ipynb), [a struck nucleus](../examples/standard_model/nuclear_skyrmions/struck_nucleus.ipynb) |
| Charged nuclear radiation | Isospin `a >>` proton–neutron exchange, `Q == I_3 + B / 2`, Gauss's law | [charged nuclei](../examples/standard_model/nuclear_skyrmions/charged_nuclei.ipynb) |
| Finite-nuclear-size atomic shells | `1s < 2p < 2s < mass`, positive `2s–2p` shift rising with nuclear radius | [atoms](../examples/standard_model/atoms/atoms.ipynb) |
| Neutral radiating helium atom | Zero net charge without jellium, live `1s + 2p` dipole emission | [a radiating atom](../examples/standard_model/atoms/radiating_atom.ipynb) |
| Covalent hydrogen molecule | Bound Morse well vs. repulsive bare protons and nodal antibonding state | [covalent hydrogen molecule](../examples/standard_model/hydrogen_molecule/hydrogen_molecule.ipynb) |
| Relativistic diatomic orbitals | `1s` and `2p` bonding and antibonding shells, `2p` spin–orbit split, avoided crossing | [molecular orbitals](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb) |

## The joined fourteen-dimensional algebra

Instantiating all fourteen directions `x+ y+ z+ t- s+ a+ d+ e+ r+ g+ b+ u+ v+ w+` together places one complete fermion generation and all three subatomic interactions inside a single real wave equation. Inside the ten-dimensional internal space, four commuting involutions define the minimal idempotent `projector = (1 - sade) * (1 - rugv) * (1 - rubw) * (1 - deru) / 16` with right-acting phase plane `sa`. Combining weak isospin with baryon-minus-lepton charge yields one universal electric-charge bivector:

```python
weak_isospin_left = 0.25 * (sa + de)                                            # [] Bivector+
weak_isospin_right = -0.25 * (sa - de)                                          # [] Bivector+
baryon_minus_lepton = -(1 / 3) * (ru + gv + bw)                                 # [] Bivector+
electric_charge = weak_isospin_left + weak_isospin_right + 0.5 * baryon_minus_lepton  # [] Bivector+
```

The `sa` terms cancel, leaving `electric_charge = 0.5 * de - (1 / 6) * (ru + gv + bw)`, which commutes with spacetime `x, y, z, t`, with the Higgs direction `s` and with all eight gluon planes while assigning charges `+2/3` (up quarks), `-1/3` (down quarks), `0` (neutrinos) and `-1` (electrons) across all sixteen matter states ([one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb)). The single Higgs vector `s` maps every left-handed fermion directly onto its right-handed partner (`s * left == right`), the left-handed weak ladder `0.25 * (sd - ae)` vanishes identically on all eight right-handed states, and all eight gluon planes vanish identically on all four leptons.

Coupled through this single electromagnetic generator `electric_charge` and active Higgs mass coupling, up quarks, neutrinos, down quarks and electrons fan onto magnetic arcs matching `+2/3`, `0`, `-1/3` and `-1` while massless neutrinos pull ahead along the midline ([magnetic spectrometer](../examples/standard_model/spectrometer/spectrometer.ipynb)). Across a weak barrier, left-handed down quarks convert into up quarks and reverse their magnetic bend mid-flight while right-handed states cross untouched; across a gluon barrier, quarks rotate colour on an unchanged arc while electrons pass unaffected.

<p align="center"><img src="https://media.numga.org/articles/spectrometer_spectrometer-bb31e140.webp" alt="Three-panel live animation of the fourteen-dimensional magnetic spectrometer showing four-charge Lorentz fanning on the left, chiral weak-barrier conversion bending down quarks upward in the centre, and red-to-green gluon colour rotation leaving electrons unaffected on the right" width="796" /></p>

*Fourteen-dimensional magnetic spectrometer across three barriers: four-species Lorentz fanning (left), chiral weak-barrier conversion reversing a down quark's bend while leaving right-handed states untouched (centre), and red-to-green gluon rotation on an unchanged arc beside an unaffected electron (right, [magnetic spectrometer](../examples/standard_model/spectrometer/spectrometer.ipynb)).*

Because each interaction keeps its own blades in this joined algebra, the geometric product records directly which operations commute and which do not. Spatial rotations commute with every internal plane, the eight gluon planes commute with `electric_charge`, and the charged weak planes fail to commute with `electric_charge` because a charged weak interaction changes electric charge by one unit. The same separation distinguishes electromagnetic gauge phase from rest oscillation, spatial spin and spacetime electric–magnetic duality ([Phase and rotation](phase_and_rotation.md)). The full fourteen-dimensional sector passes the algebraic and dynamical checks below:

| Physical test | Signature verified | Example notebook |
| --- | --- | --- |
| One-generation charge spectrum | Exact `+2/3`, `-1/3`, `0`, `-1` across all 32 states; neutral `s` left–right map | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Subgroup intersection and mixing | `45 = 12 + 12 + 9 + 12`, `Z_6` rotor kernel identity, mixing ratio `3/8` | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Fourteen-dimensional chirality lock | `xyzt * sadergbuvw` locks spacetime handedness to internal weak parity | [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb) |
| Magnetic spectrometer barriers | Four-charge arcs, chiral weak reversal, colour-blind electron, symplectic drift | [magnetic spectrometer](../examples/standard_model/spectrometer/spectrometer.ipynb) |
| Live three-dimensional interactions | Charge-conserving `W` electron-to-neutrino conversion; gluon-mixed quarks beside electron | [electron to neutrino](../examples/standard_model/toy_universe/electron_to_neutrino.ipynb), [atom with quark](../examples/standard_model/toy_universe/atom_with_quark.ipynb) |

Because the spacetime planes of `x+ y+ z+ t-` commute with all ten internal directions, the spacetime half `lorentz_connection` sits right beside `gauge_connection` inside the same map `connection = lorentz_connection + gauge_connection` without mixing with the internal gauge fields. Modelling the gravitational potential as the spacetime `coframe`, a linear map sending coordinate displacements to local ruler-and-clock displacements, fixes `lorentz_connection` algebraically from the exterior derivative of `coframe.adjugate()`, following the same first-order pattern as `gradient ^ potential` in electromagnetism. On the joined space, the internal sector carries the Maxwell and Yang–Mills energies quadratic in `gauge_curvature`, while dropping a boundary divergence from the spacetime curvature pairing reduces the gravitational action to a first-order quadratic expression in `lorentz_connection`, developed with a local symplectic integrator in [Coframe gravity](coframe_gravity.md).

That factorization mirrors the construction of the Dirac equation itself. Just as taking the algebraic square root of the second-order Klein–Gordon wave operator inside a real geometric algebra yields a first-order matter equation and exposes local spin rotations, factoring the quadratic spacetime metric into the linear `coframe` exposes local orthonormal frames and reduces the gravitational curvature action to a first-order quadratic expression in `lorentz_connection`. In curved spacetime the two square roots meet directly, because coupling a first-order Dirac field to gravity requires both the local orthonormal axes of `coframe` and the spacetime rotation map `lorentz_connection`, tying the relativistic matter equations of this map directly to [Coframe gravity](coframe_gravity.md).

## Conclusion

Joining four-dimensional spacetime `x+ y+ z+ t-` with ten orthogonal internal directions (`s+ a+ d+ e+` for mass, weak forces and nuclei, and `r+ g+ b+ u+ v+ w+` for colour and leptons) places the relativistic electron, electroweak symmetry breaking, non-abelian colour dynamics, topological nuclei and atoms, and a full generation of fermions inside one real geometric algebra. As in [Geometry and quantities](thermodynamics.md), the active dynamics lives where the two sectors cross, uniting force carriers, rest mass, weak mirror asymmetry, radiative back-reaction and topological nuclei in one set of products and pairings.

Across the entire map, keeping every equation real encounters no friction and invites no complex imaginary unit. Extending [Phase and rotation](phase_and_rotation.md) to the full Standard Model, there are no tacked-on scalar imaginary units and no unexplained generators of rotation anywhere in the formulation. Time oscillation at rest, spatial spin, electric–magnetic duality, electric charge, weak isospin and quark colour are each represented by their own geometric element inside one algebra, so their commutation relations and mirror transformations follow directly from the geometric product.

In the linked notebooks, [discrete differential geometric algebra](ddga.md) writes these models directly as runnable simulations tested against observed physical phenomena across eighty-five physical unit tests in sixteen examples. Companion examples extend the same real algebra to multiple chiral generations and mass hierarchies through [mass walls](../examples/standard_model/domain_wall/mass_from_distance.ipynb) and [internal torus flux](../examples/standard_model/three_generations/three_generations.ipynb), while dynamical spacetime gravity in the spacetime half of `connection` is developed in [Coframe gravity](coframe_gravity.md), leaving dynamical colour confinement and radiative loop corrections outside this tree-level scope.

## Related work

Several established formalisms touch individual parts of this map.

Hestenes formulated a real Dirac equation inside four-dimensional spacetime algebra $\mathrm{Cl}(3, 1)$ using right multiplication by a fixed timelike vector $\gamma_0$ for mass and by a fixed spatial plane $\gamma_{12}$ for phase [[1]](#references). That eight-component equation represents a single charged electron cleanly, with left spacetime rotations commuting with the right phase action; moving mass and electric charge into internal directions removes the fixed spacetime reference blades and allows one charge generator to act across both charged and neutral species beside the weak and colour planes ([Phase and rotation](phase_and_rotation.md#a-spacetime-phase-plane)), at the cost of carrying four identical copies together.

In differential geometry and lattice field theory, Ivanenko, Landau and Kähler represented relativistic fermions as inhomogeneous differential forms satisfying $(d - \delta + m)\omega = 0$, and Becher, Joos, Rabin and Catterall studied the corresponding lattice and simplicial equations [[2]](#references). On discrete topologies, the geometric derivative of [discrete differential geometric algebra](ddga.md) acts directly across all cell grades in the same way.

Doran, Hestenes, Sommen and Van Acker realized unitary algebras $\mathfrak{su}(n)$ as bivectors of $\mathrm{Cl}(2n)$ preserving a symplectic two-form [[3]](#references), while Chisholm, Farwell, Trayling, Baylis, Furey and Lasenby investigated Clifford, spacetime-algebra and division-algebra encodings of $\mathrm{SU}(3)$, $\mathrm{Spin}(10)$, Pati–Salam $\mathrm{SU}(4)$, weak hypercharge and $G_2$ [[4]](#references). Baez and Huerta gave a self-contained representation-theoretic account of the Standard Model gauge group $G_{\mathrm{SM}} / \mathbb{Z}_6$, hypercharge quantization, Georgi–Glashow $\mathrm{SU}(5)$, Pati–Salam and $\mathrm{Spin}(10)$ inside the exterior algebra $\Lambda(\mathbb{C}^5)$ [[8]](#references). On the fourteen-dimensional spacetime-plus-internal side, Nesti and Percacci examined embedding Lorentz gravity beside $\mathrm{Spin}(10)$ inside one fourteen-dimensional spin group $\mathrm{Spin}(3, 11)$ (or $\mathrm{Spin}(13, 1)$) with chirality lock [[9]](#references), alongside Lasenby, Doran and Gull's flat-spacetime gauge theory gravity and MacDowell–Mansouri gravity [[9]](#references). The [group-theory appendix](#appendix-relation-to-grand-unified-group-theory) maps both 2010 constructions onto the joined fourteen-dimensional algebra.

Skyrme modelled baryons as topological solitons of a three-sphere pion field, Atiyah and Manton constructed multi-Skyrmions from instanton holonomies, Houghton, Manton and Sutcliffe classified polyhedral multi-Skyrmions via rational maps [[5]](#references), and Kahana, Ripka and Soni identified the zero-crossing valence quark mode that stabilizes the baryon [[6]](#references). Realizing the pion field as the unit direction `mass_direction` of the internal mass vector places the relativistic electron and the chiral quark soliton inside one equation. Intrinsic and extrinsic orientation and metric-free regressive pairings follow Dorst and Gunn's projective geometric algebra formulation [[7]](#references).

Treating rest mass as momentum along an internal direction `s+`, placing gauge potentials in mixed spacetime-by-internal components and treating `mass_field` as an internal vector bear comparison with Kaluza–Klein unification, gauge–Higgs constructions and Connes's two-sheet noncommutative geometry [[10]](#references). In Kaluza–Klein theory on a smooth compact manifold, an extra dimension produces an infinite tower of harmonic mass modes and, as Witten showed, a pure Dirac operator on a smooth Riemannian compact manifold yields mirror-symmetric four-dimensional fermions. Here, two internal sites carry one mass state directly, closer in structure to Connes's two-sheet construction, and the real fourteen-dimensional volume element `xyzt * sadergbuvw` squares to `+1` inside $\mathrm{Cl}(13, 1)$, locking spacetime handedness directly to internal weak handedness. The companion examples on chiral domain-wall localization, exponential mass hierarchies and multiple fermion generations from magnetic flux through an internal torus follow Kaplan, Arkani-Hamed and Schmaltz, and Cremades, Ibáñez and Marchesano [[11]](#references).

## Companion documents

- [Why orientation](orientation.md): intrinsic and extrinsic orientation in geometric algebra.
- [The regressive product](regressive_product.md): metric-free regressive pairings across complementary grades.
- [Complementarity](complementarity.md): duality maps and adjugate pullbacks across geometry, mechanics and fields.
- [Discrete differential geometric algebra](ddga.md): discrete topologies, coboundaries and simplex gradients.
- [Geometry and quantities](thermodynamics.md): extending spacetime with additional physical directions and mixed-sector couplings.
- [Phase and rotation](phase_and_rotation.md): how electromagnetic gauge phase separates from rest oscillation, spatial spin and electric–magnetic duality across a fermion generation.
- [Coframe gravity](coframe_gravity.md): the coframe formulation of general relativity and a local symplectic integrator for its full nonlinear equations in any spacetime dimension.
- [Three-sphere nuclear Skyrmions (live WebGPU)](../examples/standard_model/nuclear_skyrmions/skyrmion_universe_webgpu.html): interactive browser simulation of relaxed polyhedral light nuclei with live recoil.
- [Fourteen-dimensional toy universe (live WebGPU)](../examples/standard_model/toy_universe/toy_universe_webgpu.html): interactive browser simulation placing an electron, a quark cloud and weak and colour fields in one real algebra.

## Appendix: relation to grand unified group theory

Two 2010 papers frame the algebraic structure of this map from complementary angles. Baez and Huerta organize one fermion generation and its internal symmetries through the thirty-two-dimensional exterior algebra $\Lambda(\mathbb{C}^5)$ built on five basis vectors $(u, d, r, g, b)$ (two weak bits and three colour bits), setting spacetime and Lorentz symmetry aside to study compact internal gauge representations on their own [[8, §§1, 3]](#references). Nesti and Percacci join four-dimensional Lorentz symmetry $\mathrm{Spin}(3, 1)$ directly with internal $\mathrm{Spin}(10)$ inside a single fourteen-dimensional spin group, locking spacetime chirality to internal weak chirality and placing gravity in the spacetime sector [[9]](#references). Comparing those two constructions with the real algebra `x+ y+ z+ t- s+ a+ d+ e+ r+ g+ b+ u+ v+ w+` shows both why the internal representation theory is directly isomorphic to Baez and Huerta and what is gained by joining it to spacetime in real geometric algebra.

Inside $\mathrm{Cl}(10, 0)$, the minimal left ideal formed by multiplying `projector = (1 - sade) * (1 - rugv) * (1 - rubw) * (1 - deru) / 16` from the left has sixty-four real dimensions, which under the commuting right-acting phase plane `sa` form thirty-two phase-paired states corresponding one-to-one with the thirty-two complex basis states of $\Lambda(\mathbb{C}^5)$ (sixteen matter fermions and sixteen antifermions). Five mutually commuting real rotation planes encode the five bits directly:

| Five-bit label | Internal real pair | Plane bivector | Role in generation code |
| --- | --- | --- | --- |
| `u` (weak up) | `(d, e)` | `+de` | Carries `+1` unit of electric charge |
| `d` (weak down) | `(s, -a)` | `-sa` | Electrically neutral; toggled by the Higgs vector `s` |
| `r` (red) | `(r, u)` | `+ru` | Red quark colour bit |
| `g` (green) | `(g, v)` | `+gv` | Green quark colour bit |
| `b` (blue) | `(b, w)` | `+bw` | Blue quark colour bit |

On the Fock vacuum `4 * drgb * projector`, all five planes act as `-1` times right multiplication by `sa`. Writing each plane as `2 * bit - 1` maps every internal bivector onto Baez and Huerta's five-bit formulas: `weak_isospin_left = (bit_u - bit_d) / 2`, `weak_isospin_right = (bit_u + bit_d - 1) / 2`, `baryon_minus_lepton = 1 - (2 / 3) * (bit_r + bit_g + bit_b)`, `hypercharge = (bit_u + bit_d) - (2 / 3) * (bit_r + bit_g + bit_b)` and `electric_charge = bit_u - (1 / 3) * (bit_r + bit_g + bit_b)` [[8, Table 4]](#references). Because `electric_charge` does not depend on the neutral `d`-bit and every left-to-right Dirac pair differs in the `d`-bit alone, left multiplication by the single real Higgs vector `s` maps every left-handed fermion directly onto its right-handed partner while commuting identically with `electric_charge` and all eight gluons.

Two commuting parity elements divide those thirty-two states in orthogonal ways, matching the two $\mathbb{Z}_2$ gradings of [[8, §4]](#references). The six-dimensional colour volume `rgbuvw` separates the sixteen matter states from the sixteen antimatter states, and right multiplication by the five-vector `sdrgb` performs exact charge conjugation between them by reversing every gauge charge and parity. The ten-dimensional internal volume `sadergbuvw` separates the sixteen left-handed states from the sixteen right-handed states. That split shows geometrically why Pati–Salam leptoquarks (`0.5 * (gb - vw)`) map an up quark cleanly into a neutrino inside matter, whereas $\mathrm{SU}(5)$ leptoquarks (`0.5 * (dg + ev)`) stay inside the left-handed half while converting a red up quark directly into an antiquark (`4 * db * projector`), breaking baryon conservation.

Three central theorems of [[8]](#references) reduce to direct bivector and rotor checks inside the same internal sector ([one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb)). Inside the forty-five rotation planes of `s+ a+ d+ e+ r+ g+ b+ u+ v+ w+`, stabilizing the sum of the five phase planes `five_phase = -sa + de + ru + gv + bw` and removing `five_phase` itself leaves the twenty-four planes of $\mathfrak{su}(5)$, while stabilizing the four-plus-six split `sade` leaves the twenty-one planes of Pati–Salam $\mathfrak{so}(4) \oplus \mathfrak{so}(6)$; their intersection has dimension twelve and coincides identically with $\mathfrak{u}(1)_Y \oplus \mathfrak{su}(2)_L \oplus \mathfrak{su}(3)_C$ [[8, Theorems 8–9]](#references). Exponentiating the three commuting Standard Model generators gives `(pi * hypercharge).exp() * (-2 * pi * weak_isospin_left).exp() * ((pi / 3) * (ru + gv - 2 * bw)).exp() == +1`, demonstrating the faithful quotient $G_{\mathrm{SM}} / \mathbb{Z}_6$ and hypercharge quantization directly as a rotor identity [[8, §3.1, Table 3]](#references).

<p align="center"><img src="https://media.numga.org/articles/particles_14d_sectors_and_slices-ac538549.png" alt="Two-panel architectural map showing the forty-five-bivector Spin(10) intersection of SU(5) and Pati-Salam into the twelve-plane Standard Model on the left, and the active slice ladder from four to fourteen dimensions alongside three joined spacetime-by-internal crossings on the right" width="803" /></p>

*Internal `Spin(10)` subgroup intersection `45 = 12 + 12 + 9 + 12` computed directly from the real bivectors (left), beside the active slice ladder across all fourteen directions and the three spacetime-by-internal crossings (right, [one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb)).*

Pairing the real bivectors through the isotropic internal vacuum map `internal_vacuum = Bivector.dual()` fixes the tree-level electroweak mixing ratio directly:

```python
internal_vacuum = Bivector.dual()                                               # [] Antibivector- <- Bivector+
weak_weight = weak_isospin_left & internal_vacuum(weak_isospin_left)            # [] Scalar+
hypercharge_weight = (hypercharge / 2) & internal_vacuum(hypercharge / 2)       # [] Scalar+
charge_weight = electric_charge & internal_vacuum(electric_charge)              # [] Scalar+
```

These three pairings evaluate to `weak_weight == 1 / 8`, `hypercharge_weight == 5 / 24` and `charge_weight == 1 / 3`, so their ratio cancels any overall coupling constant and yields `weak_weight / charge_weight == 3 / 8` identically. Below the unification scale, distinct strong, weak and hypercharge couplings correspond to replacing `internal_vacuum` with an anisotropic block-diagonal constitutive map across the three unbroken sectors, in direct parallel with an anisotropic medium in spacetime electromagnetism.

Comparing $\mathrm{Cl}(10, 0)$ with [Geometry and quantities](thermodynamics.md) shows the limit of studying the internal algebra on its own. Just as the exterior algebra of entropy and volume encodes equilibrium constraints without heat flow or thermoelectric forces, $\Lambda(\mathbb{C}^5)$ and $\mathrm{Spin}(10)$ alone encode static particle labels and subgroup inclusions without motion, waves, Lorentz bending or physical handedness. Joining $\mathrm{Cl}(10, 0)$ to spacetime `x+ y+ z+ t-` along the lines of [[9]](#references) provides the dynamics: total fourteen-dimensional parity `xyzt * sadergbuvw` locks internal weak parity directly to spacetime mirror reflection, `spacetime_gradient` and `mass * s` meet across the two sectors to generate rest mass, and every force carrier propagates as a spacetime potential carrying its internal rotation plane.

## References

1. [*Real Spinor Fields*](https://doi.org/10.1063/1.1705279) (David Hestenes, *Journal of Mathematical Physics*, Vol. 8, p. 798, 1967), [*Observables, Operators, and Complex Numbers in the Dirac Theory*](https://doi.org/10.1063/1.522554) (David Hestenes, *Journal of Mathematical Physics*, Vol. 16, p. 556, 1975), and [*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, pp. 691–714, 2003).
2. *Der innere Differentialkalkül* (Erich Kähler, *Rendiconti di Matematica e delle sue Applicazioni*, Ser. 5, Vol. 21, pp. 425–523, 1962), [*The Dirac-Kähler equation and fermions on the lattice*](https://doi.org/10.1007/BF01614426) (Peter Becher and Hans Joos, *Zeitschrift für Physik C*, Vol. 15, pp. 343–365, 1982), [*Homology theory of lattice fermion doubling*](https://doi.org/10.1016/0550-3213(82)90434-5) (Jeffrey M. Rabin, *Nuclear Physics B*, Vol. 201, pp. 315–332, 1982), and [*Kähler-Dirac fermions on Euclidean dynamical triangulations*](https://arxiv.org/pdf/1810.10626) (Simon Catterall, Jack Laiho, and Judah Unmuth-Yockey, *Physical Review D*, Vol. 98, 114503, 2018; `arXiv:1810.10626`).
3. [*Lie groups as spin groups*](https://doi.org/10.1063/1.530050) (Chris Doran, David Hestenes, Franciscus Sommen, and Nadine Van Acker, *Journal of Mathematical Physics*, Vol. 34, pp. 3642–3669, 1993).
4. [*Unified spin gauge theory of electroweak and gravitational interactions*](https://doi.org/10.1088/0305-4470/22/8/020) (J. S. R. Chisholm and R. S. Farwell, *Journal of Physics A*, Vol. 22, p. 1059, 1989), [*A geometric basis for the standard-model gauge group*](https://arxiv.org/pdf/hep-th/0103137) (Greg Trayling and William E. Baylis, *Journal of Physics A*, Vol. 34, pp. 3309–3324, 2001; `hep-th/0103137`), [*SU(3)_C x SU(2)_L x U(1)_Y (x U(1)_X) as a symmetry of division algebraic ladder operators*](https://arxiv.org/pdf/1806.00612) (Cohl Furey, *European Physical Journal C*, 2018; `arXiv:1806.00612`), [*Three generations, two unbroken gauge symmetries, and one eight-dimensional algebra*](https://arxiv.org/pdf/1910.08395) (Cohl Furey, *Physics Letters B*, Vol. 785, pp. 84–89, 2018; `arXiv:1910.08395`), and [*Some recent results for SU(3) and Octonions within the Geometric Algebra approach to the fundamental forces of nature*](https://arxiv.org/pdf/2202.06733) (Anthony Lasenby, *Mathematical Methods in the Applied Sciences*, 2022; `arXiv:2202.06733`).
5. [*A Non-Linear Field Theory*](https://doi.org/10.1098/rspa.1961.0018) (T. H. R. Skyrme, *Proceedings of the Royal Society of London A*, Vol. 260, pp. 127–138, 1961), [*A unified field theory of mesons and baryons*](https://doi.org/10.1016/0029-5582(62)90775-7) (T. H. R. Skyrme, *Nuclear Physics*, Vol. 31, pp. 556–569, 1962), [*Skyrmions from instantons*](https://doi.org/10.1016/0370-2693(89)90340-7) (M. F. Atiyah and N. S. Manton, *Physics Letters B*, Vol. 222, pp. 438–442, 1989), and [*Rational Maps, Monopoles and Skyrmions*](https://arxiv.org/pdf/hep-th/9705151) (Conor J. Houghton, Nicholas S. Manton, and Paul M. Sutcliffe, *Nuclear Physics B*, Vol. 510, pp. 507–537, 1998; `hep-th/9705151`).
6. [*Soliton with valence quarks in the chiral invariant σ-model*](https://doi.org/10.1016/0375-9474(84)90584-0) (Sidney Kahana, Georges Ripka, and Vikram Soni, *Nuclear Physics A*, Vol. 415, pp. 351–364, 1984).
7. [*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024), and [*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; `arXiv:1101.4542`).
8. [*The Algebra of Grand Unified Theories*](https://arxiv.org/pdf/0904.1556) (John C. Baez and John Huerta, *Bulletin of the American Mathematical Society*, Vol. 47, No. 3, pp. 483–552, 2010; `arXiv:0904.1556v2`).
9. [*Chirality in unified theories of gravity*](https://arxiv.org/pdf/0909.4537) (Francesco Nesti and Roberto Percacci, *Physical Review D*, Vol. 81, 025010, 2010; `arXiv:0909.4537`), [*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran, and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003), and [*Unified Geometric Theory of Gravity and Supergravity*](https://doi.org/10.1103/PhysRevLett.38.739) (S. W. MacDowell and F. Mansouri, *Physical Review Letters*, Vol. 38, pp. 739–742, 1977).
10. *Zum Unitätsproblem der Physik* (Theodor Kaluza, *Sitzungsberichte der Preußischen Akademie der Wissenschaften*, pp. 966–972, 1921), [*Quantentheorie und fünfdimensionale Relativitätstheorie*](https://doi.org/10.1007/BF01397481) (Oskar Klein, *Zeitschrift für Physik*, Vol. 37, pp. 895–906, 1926), [*A new six-dimensional approach to the Weinberg-Salam model*](https://doi.org/10.1016/0550-3213(79)90192-5) (N. S. Manton, *Nuclear Physics B*, Vol. 158, pp. 141–153, 1979), [*Search for a realistic Kaluza-Klein theory*](https://doi.org/10.1016/0550-3213(81)90021-3) (Edward Witten, *Nuclear Physics B*, Vol. 186, pp. 412–428, 1981), and [*Gravity and the Standard Model with Neutrino Mixing*](https://arxiv.org/pdf/hep-th/0610241) (Ali H. Chamseddine, Alain Connes, and Matilde Marcolli, *Advances in Theoretical and Mathematical Physics*, Vol. 11, p. 991, 2007; `hep-th/0610241`).
11. [*A Method for Simulating Chiral Fermions on the Lattice*](https://arxiv.org/pdf/hep-lat/9206013) (David B. Kaplan, *Physics Letters B*, Vol. 288, pp. 342–347, 1992; `hep-lat/9206013`), [*Hierarchies without Symmetries from Extra Dimensions*](https://arxiv.org/pdf/hep-ph/9903417) (Nima Arkani-Hamed and Martin Schmaltz, *Physical Review D*, Vol. 61, 033005, 2000; `hep-ph/9903417`), and [*Computing Yukawa Couplings from Magnetized Extra Dimensions*](https://arxiv.org/pdf/hep-th/0404229) (D. Cremades, L. E. Ibáñez, and F. Marchesano, *Journal of High Energy Physics*, 05 (2004) 079; `hep-th/0404229`).
