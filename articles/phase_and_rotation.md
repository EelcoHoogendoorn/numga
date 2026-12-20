# Phase and rotation

This document examines how electric charge generates rotations in internal space whose action depends on the particle species. Writing each rotation explicitly by its oriented plane and side of multiplication separates electromagnetic phase from spatial spin, electric–magnetic duality and rest oscillation, distinctions that a bare imaginary unit hides.

For one particle species, electric charge can enter the wave equation as a number multiplying a fixed plane of rotation. When a weak interaction converts one species into another, no single invertible quarter-turn can rotate an electron while annihilating a neutrino. Joining spacetime with the internal directions of the Standard Model supplies one generator whose commuting rotations reinforce or cancel across a generation. The resulting charges match the curved and straight tracks that particles trace in a simulated magnetic field.

## Four generators of rotation

Periodic behaviour in light and matter involves several distinct rotations built from quarter-turns that square to minus one. Writing them with a bare imaginary unit hides which directions participate in each turn and on which side the generator acts. Testing how each rotation behaves in a spatial mirror and on a neutral massive particle separates them before any dynamics is solved.

A change of electromagnetic gauge turns the phase of an electron wave and leaves a neutrino wave unchanged. Because a spatial reflection preserves the electric charge of either particle, each wave undergoes the same phase rotation as its mirror image. An electric–magnetic duality rotation behaves oppositely, because it shifts the two circular polarizations of light in opposite senses and a mirror interchanges those polarizations.

In spacetime `x+ y+ z+ t-`, a mirror perpendicular to `x` [[chapter](orientation.md)] reverses `x` while leaving `y`, `z`, the time direction `t` and all internal directions unchanged. The table lists four generators in a model with two internal directions `s` and `a`, where a product such as `sa` denotes the oriented plane spanned by those two directions. The first three entries are normalized quarter-turns squaring to minus one, whereas the fourth scales the quarter-turn `sa` by `charge` and vanishes when `charge` is zero.

| Rotation | Generator | Under the mirror `x >>` |
| --- | --- | --- |
| Oscillation at rest | `t * psi * s` on a wave `psi` | Unchanged |
| Spatial spin rotation | `xy`, `yz`, `zx` | `xy` and `zx` reversed, `yz` unchanged |
| Electric–magnetic duality | `xyzt` | Reversed |
| Electromagnetic phase of one species | `charge * sa` | Unchanged |

Spatial reflections distinguish electromagnetic phase from both spatial spin and electric–magnetic duality. Oscillation at rest and electromagnetic phase both survive every spatial mirror, yet a neutral massive particle separates them. A massive neutrino oscillates at rest while an electromagnetic gauge transformation leaves its phase untouched.

### Rest oscillation and spatial spin

A free massive wave [[notebook](../examples/standard_model/compactified_mass/compactified_mass.ipynb)] requires only one internal direction `s` to oscillate at rest. In this model the mass enters by right multiplication `psi * (mass * s)`, while at zero spatial momentum the spacetime gradient reduces to a time derivative along `t`. Isolating the time rate therefore multiplies `psi` by `t` on the left and by `s` on the right. Because `t * t == -1` and `s * s == +1`, applying that mixed left-and-right operation twice reverses the sign of `psi`.

```python
rest_turn = t * psi * s                                     # [] Even+
```

The scalar component of `psi`, for example, turns into the component in the plane `ts` and back again with opposite sign, since `t * ts * s == -1`. Those paired components oscillate into one another [[notebook](../examples/standard_model/compactified_mass/zitterbewegung.ipynb)] at an angular frequency equal to the mass in units where the speed of light and Planck's reduced constant are one.

Spatial spin rotates in ordinary space rather than in internal directions. A spatial rotor [[notebook](../examples/relativity/dirac/dirac.ipynb)] turns a spin plane by the same sandwich product `rotor >> spin` that turns any spatial plane. For instance, `(-0.5 * angle * xy).exp()` turns `x` towards `y` and carries `zx` towards `zy` while leaving `xy` fixed. Because `xy` and `yz` anticommute, rotations in different spatial planes depend on their order, and a spatial mirror reverses the two planes that contain the mirror normal.

### Electric–magnetic duality in vacuum

An electromagnetic wave in vacuum admits a rotation that exchanges electric and magnetic components. In spacetime [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)], electric planes contain the observer's time direction `t` and magnetic planes are purely spatial. Right multiplication by the spacetime pseudoscalar `xyzt` exchanges complementary planes, giving `xt * xyzt == yz` and `yz * xyzt == -xt`.

```python
field = -(spacetime_gradient ^ potential)                   # [] Bivector+
duality_turn = (angle * xyzt).exp()                         # [] Even+
rotated_field = field * duality_turn                        # [] Bivector+
```

Away from sources, the electromagnetic field satisfies `spacetime_gradient * field == 0`. For a constant duality angle, the spacetime derivative acts only on `field` in the product `field * duality_turn`, so the rotated field satisfies the same vacuum equation.

In a linearly polarized plane wave, the two circular polarizations have equal amplitude. Shifting their phases by opposite angles rotates the plane of linear polarization, a change that a polarizer detects directly. By contrast, an electromagnetic gauge transformation adds a gradient to `potential` and leaves `field` unchanged, so the polarizer gives the same reading.

## A spacetime phase plane

For a single electron, electromagnetic phase can be placed directly in spacetime. The Hestenes–Dirac equation uses one spatial plane as both the reference plane for spin and the generator of phase.

In this equation an electron is modelled as an even multivector of spacetime `x+ y+ z+ t-` [[notebook](../examples/relativity/dirac/dirac.ipynb)]. For a state of nonzero proper density, its eight real components encode a density, a duality angle and a six-parameter Lorentz rotor carrying a reference frame into the electron's own frame. Three parameters specify the boost to the rest frame and two angles fix the spin axis within it, leaving one angle for a rotation of the frame around that axis.

Changing this final angle turns the two reference directions `y` and `x` into one another while preserving their plane `yx`. In the Hestenes–Dirac equation, both the reference plane `yx` and the time direction `t` multiply the electron from the right.

```python
spacetime_gradient * electron * yx + charge * potential * electron + mass * electron * t == 0   # [] Odd+
```

Placing `yx` and `t` on the right separates them from observers' coordinate changes. A Lorentz transformation rotates `spacetime_gradient` and `potential` as vectors and multiplies `electron` from the left by the same Lorentz rotor. Because left multiplication commutes with both right multiplications, the equation is Lorentz covariant.

An electromagnetic phase rotation multiplies `electron` from the right by `(angle * yx).exp()`. Inside the spin bivector `electron * yx * electron.reverse()`, that right-acting rotor commutes with `yx` and cancels against its reverse. The electron can therefore accumulate phase along a path without turning its spin.

Even when `charge` is set to zero, the same right-acting plane `yx` remains in the derivative term and governs oscillation at rest. The numerical factor `charge` sets how strongly the wave couples to `potential`.

In complex matrix notation, the four complex entries of a Dirac spinor carry the same eight real degrees of freedom. Under this correspondence, multiplication by $i$ acts as right multiplication by `yx`, and the generator of electromagnetic phase is $qi$ for a particle of charge $q$.

## An internal phase plane

Adding a second internal direction `a` beside the mass direction `s`, both of positive square and orthogonal to spacetime, gives an internal plane `sa` for electromagnetic phase. In the six-dimensional algebra `x+ y+ z+ t- s+ a+`, the electron equation [[chapter](standard_model.md#an-electron)] contains no fixed spacetime vector or plane.

```python
(spacetime_gradient - charge * potential * sa) * electron + electron * (mass * s) == 0          # [] Odd+
```

Because `sa` commutes with every spacetime vector, the phase rotor `(angle * sa).exp()` can act from the left alongside spatial rotations and boosts. It also commutes with the mass term, because `s` multiplies `electron` from the right.

When mass points along the fixed direction `s`, the 32 real components of an even multivector in six dimensions describe four uncoupled copies of the Dirac electron. Solutions of the Hestenes–Dirac equation embed into one such copy, where left multiplication by `sa` agrees with right multiplication by `yx`, `sa * electron == electron * yx`. For a single electron, the two descriptions share the same Lorentz covariance, spin invariance and interference predictions.

The choice of plane matters on a discrete grid, where components of different grades sit on vertices, edges and faces. Depending on the blade, multiplying a field either stays on one cell or shifts components onto neighbouring cells.

A staggered lattice [[chapter](discrete_geometric_waves.md#rotors-on-the-edges)] holds each component of `electron` on the cell its blade spans. Its symplectic alternating time step admits two kinds of term. One takes a difference between neighbouring cells, as the gradient does, and the other acts on a cell in place. Right multiplication by `yx` or by `t` does neither. It shifts a component half a step along `x` and `y`, or half a step in time, so the terms of the Hestenes–Dirac equation land on different cells and the staggered step has no place for them. Multiplication by `s` and `sa` shifts nothing, so the equation above steps as it stands and its gauge turn stays local to each cell. The same holds where `s` and `a` are compact directions of the lattice in their own right, since their plane stays orthogonal to spacetime and commutes with every spacetime vector.

<p align="center"><img src="https://media.numga.org/articles/molecular_orbitals_2p_gallery-f69f1f5d.webp" alt="Two-by-two animation of four bound relativistic Born-Oppenheimer molecular orbitals evolving under internal phase rotation: 1s sigma_g bonding orbital top left, 2p sigma_g top right, circulating 2p pi_u ring bottom left, and 2p pi_g* cloverleaf bottom right" width="322" /></p>

*Three components of the electron wave give the colours of four relativistic Born–Oppenheimer states around two fixed nuclei. The upper pair shows the bonding ground state and an axial excitation, and the lower pair shows a circulating ring and a four-lobed orbital. The colours cycle as the phase turns in `sa` while the probability density of each state stays fixed.*

In a bound-electron simulation [[notebook](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb)], each energy eigenstate evolves by a uniform rotation in the internal plane `sa` at a rate fixed by its energy. The local phase turns steadily at every cell while the observable probability density remains stationary.

A phase difference becomes directly measurable when two paths of a wave recombine.

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-a7ba5c67.webp" alt="Two panels of an electron pulse splitting around a ring on a periodic cubical topology with the right panel mirrored so both meeting points face each other across the centre gap: a bright red constructive peak on the symmetry axis at zero flux on the left, shifting to a dark destructive null between red lobes at half a flux quantum on the right" width="528" /></p>

*At zero flux the two arms of a split electron pulse reinforce one another on the symmetry axis (left). Half a flux quantum introduces a relative phase of half a turn, cancelling the wave on the axis and leaving a dark line between two red lobes (right). The right panel is mirrored so the two meeting points face each other.*

In this Aharonov–Bohm simulation [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)], an electron pulse splits around a ring enclosing a central magnetic flux tube. Each edge of the grid transports the wave by a rotor in `sa`. Changing the local phase reference at a vertex rotates the edge rotors meeting there in opposite senses, so gauge changes cancel around every closed loop.

Every face accessible to the electron encloses zero magnetic flux, yet following one arm out and the other arm back encircles the flux tube. The ordered product of edge rotors around that loop sets the relative phase where the two pulses meet. The simulation measures arrival density on the symmetry axis across nine values of the flux. That density drops to half its zero-flux value at a quarter of a flux quantum and returns to full strength at one full quantum.

The Hestenes–Dirac equation and the internal-plane equation predict the same interference curve, and in either description the electron's relative phase shifts while its spin stays fixed. Single-electron interference leaves open how one electromagnetic potential acts on both a charged particle and a neutral one.

## Electric charge across a generation

A charged weak interaction can convert part of an electron wave into a neutrino wave in mid-flight. In a simulation of a bound electron struck by a weak pulse [[notebook](../examples/standard_model/toy_universe/electron_to_neutrino.ipynb)], a massless neutrino wave escapes the atom. As the electron cloud loses charge, the weak field gains it, so total charge stays constant.

Inside a field containing both species, the generator of electromagnetic phase must rotate the electron component and annihilate the neutrino component. Multiplication by `sa` fails this requirement for the same algebraic reason as right multiplication by `yx` or multiplication by the imaginary unit. Applying any invertible quarter-turn twice negates the original state, so a nonzero state annihilated on the first step would have to vanish after the second step as well.

Setting the numerical factor `charge` to zero works for an isolated neutrino, whereas in a combined field it would switch off the electromagnetic coupling for the electron too.

In complex matrix notation, the generator $iQ$ separates the two species through a diagonal charge matrix $Q$. On an electron–neutrino pair its entries are $-1$ and $0$ in units of the elementary charge.

In a real geometric algebra of fourteen dimensions [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)], one bivector acts on a whole generation of fermions by combining rotations in four commuting internal planes. Four internal directions `s`, `a`, `d` and `e` carry mass and weak interactions, while three pairs `(r, u)`, `(g, v)` and `(b, w)` carry quark colour and its relation to leptons.

This fourteen-dimensional generation uses a different representation from the six-dimensional electron model [[appendix](#appendix-fourteen-dimensional-basis-and-charge-eigenvalues)]. Whereas the six-dimensional equation placed electromagnetic phase on the left in `sa` and mass on the right in `s`, the generation model moves the universal wave-phase reference `sa` to the right. The charge generator then acts from the left, and left multiplication by `s` connects left- and right-handed states.

Electric charge combines the third components of left and right weak isospin with half the difference between baryon and lepton number, `B - L`. The weak terms separate up-type from down-type partners within each handed doublet, while `B - L` separates quarks from leptons across the three colour planes. Because the left and right weak generators both contain `sa` with opposite signs [[chapter](standard_model.md#the-joined-fourteen-dimensional-algebra)], the `sa` terms cancel in their sum and leave `0.5 * de`. Half of `B - L` turns all three colour planes at the same rate `-1/6`.

```python
electric_charge = 0.5 * de - (1 / 6) * (ru + gv + bw)       # [] Bivector+
```

Separating which plane acts on the left from which plane acts on the right distinguishes electric charge from wave phase across every species. All four planes in `electric_charge` commute with one another and with spacetime. On every fermion state `psi`, right multiplication by `sa` supplies the universal wave-phase reference. On a state of definite charge, left multiplication by `electric_charge` then acts in proportion to that charge, giving `electric_charge * psi == charge * psi * sa`.

A second, distinct cancellation produces the neutral neutrino. An internal projector selects the neutrino basis state so that left multiplication by each of `de`, `ru`, `gv` and `bw` gives the same quarter-turn as right multiplication by `sa` [[appendix](#appendix-fourteen-dimensional-basis-and-charge-eigenvalues)]. That equality holds on the neutrino state rather than across the whole algebra. The weak term therefore contributes `+1/2` while the three colour terms of `-1/6` sum to `-1/2`. Those two halves cancel, giving `electric_charge * neutrino == 0`, so the electromagnetic rotor leaves the neutrino unchanged.

Other particles in the generation differ by internal blades that anticommute with specific planes of `electric_charge` and reverse their signs [[appendix](#appendix-fourteen-dimensional-basis-and-charge-eigenvalues)]. Passing from a neutrino to an electron reverses the weak plane `de` while preserving all three colour planes, so the two contributions of `-1/2` reinforce to give `electric_charge * electron == -electron * sa`. Passing from a lepton to a quark reverses two of the three colour planes, changing the sum of the three colour contributions from `-1/2` to `+1/6`.

The weight `1/6` reflects treating the lepton as a fourth colour alongside red, green and blue [[chapter](standard_model.md#quark-colour-and-the-electron-beside-it)]. Because the generator of `B - L` commutes with every colour rotation, it assigns the same phase rate to all three quark colours. Preserving the four-particle volume requires the four rates to sum to zero, so a rate of `-1` on the lepton fixes each quark colour at `+1/3`, half of which enters `electric_charge` [[notebook](../examples/standard_model/fourth_colour/charge_thirds.ipynb)].

The table lists the weak and colour contributions for each species in units of the elementary charge. The same charges hold for both handednesses and all three quark colours, and applying `electric_charge` twice multiplies each state by minus the square of its charge.

| Particle | Weak contribution | Half of `B - L` | Charge | Factor after two applications |
| --- | ---: | ---: | ---: | ---: |
| Neutrino | +1/2 | −1/2 | 0 | 0 |
| Electron | −1/2 | −1/2 | −1 | −1 |
| Up quark | +1/2 | +1/6 | +2/3 | −4/9 |
| Down quark | −1/2 | +1/6 | −1/3 | −1/9 |

## Charge in a magnetic field

A simulated magnetic spectrometer [[notebook](../examples/standard_model/spectrometer/spectrometer.ipynb)] compares the algebraic charges of `electric_charge` directly with particle trajectories. Four wave packets enter a uniform magnetic field with equal momentum, each carrying a travelling wave phase along its path generated by `sa` acting from the right. The neutrino packet carries this wave phase just as the electron packet does.

<p align="center"><img src="https://media.numga.org/articles/spectrometer_spectrometer-bb31e140.webp" alt="Three-panel animation of a fourteen-dimensional magnetic spectrometer showing four-species Lorentz deflection on the left, left-handed down-to-up quark conversion across a violet weak barrier in the middle, and red-to-green quark rotation across a teal gluon barrier beside an unaffected cyan electron on the right" width="796" /></p>

*Left: in a uniform magnetic field, the cyan electron bends about three times as sharply as the amber down quark, the silver neutrino travels straight, and the red up quark bends in the opposite direction. Middle: a violet weak barrier converts a left-handed down quark into an up quark while a right-handed down quark crosses unchanged. Right: a teal gluon barrier turns a red up quark green along the dashed zero-gluon path while an electron crosses untouched.*

The magnetic field enters the discrete wave equation on the left through `electric_charge`. Along each edge of the grid, a regressive product [[chapter](regressive_product.md)] of `potential` with the spacetime `step` multiplies `electric_charge` to form the transport generator. Around each face, pairing `field` with the `patch` gives the enclosed curvature in the same way.

```python
connection_step = (potential & step) * electric_charge      # [] Bivector+
curvature_patch = (field & patch) * electric_charge         # [] Bivector+
```

Because the four planes in `electric_charge` commute, electromagnetic transport along an edge factors into four independent rotations whose product acts on the entire matter wave without a separate table of species charges. On the neutrino packet, those four rotations cancel along every edge. The magnetic field therefore induces zero electromagnetic phase even as the packet's travelling wave phase advances along its path.

Fitting circular arcs to the entry and exit points of the four packets yields signed curvatures in the left panel. Divided by the magnitude of the electron's curvature, the measured ratios give approximately `+2/3` for the up quark, `-1/3` for the down quark and `0` for the neutrino.

The middle and right panels test how changing species or colour inside the magnet alters those tracks. In the middle panel, a massless run keeps left- and right-handed states separate as two down-quark packets cross a localized violet weak barrier. The left-handed down quark converts into a left-handed up quark, reversing its weak contribution from `-1/2` to `+1/2` while keeping its colour contribution `+1/6`. Its charge therefore changes from `-1/3` to `+2/3`, so it enters the violet band bending downwards and leaves bending upwards. The right-handed down quark serves as a control, crossing the same weak barrier unchanged and continuing downwards.

In the right panel, a localized teal gluon barrier rotates a red up quark into a green up quark. Because all eight gluon generators commute with `electric_charge`, rotating colour leaves electric charge and track curvature unchanged, so the converted quark follows the dashed curve recorded with the gluon barrier switched off. A cyan electron packet crosses the same gluon band as a second control and continues undisturbed.

## Conclusion

Wave phase and electromagnetic charge are distinct physical operations. Mirror reflections and neutral massive particles separate electromagnetic phase from spatial spin, electric–magnetic duality and rest oscillation once each rotation is written with its own oriented plane and side of action. For a single electron, spacetime and internal phase planes yield equivalent interference while behaving differently on a staggered lattice.

Across a generation of particles, no single invertible quarter-turn can rotate an electron and annihilate a neutrino. Separating a universal right-acting wave phase from a left-acting generator built from commuting internal planes accounts for all four charges. Inside a magnetic field, weak species conversion changes that charge and reverses a track's bend, whereas gluon colour rotation commutes with the charge generator and leaves the track curvature unchanged.

## Companion documents

- [The Standard Model](standard_model.md): the fourteen-dimensional algebra across electrons, nuclei, atoms, weak symmetry breaking, quark colour and the full bivector atlas.
- [The direction of mass](direction_of_mass.md): fermion binding from spatial variation of the internal mass direction at constant rest mass.
- [Discrete geometric waves](discrete_geometric_waves.md): the staggered grid and the transport of waves by rotors on its edges.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation under spatial reflection.
- [Representations](representations.md#matter-waves-and-internal-directions): choosing internal directions and representations for matter waves.
- [Coframe gravity](coframe_gravity.md): spacetime rotations accompanying internal rotations in a gravitational field.
- [Fourteen-dimensional toy universe](../examples/standard_model/toy_universe/toy_universe_webgpu.html): an interactive browser simulation of an atom with weak and colour fields.

## Appendix: fourteen-dimensional basis and charge eigenvalues

In the fourteen-dimensional algebra `x+ y+ z+ t- s+ a+ d+ e+ r+ g+ b+ u+ v+ w+`, the ten internal directions span a Euclidean subalgebra whose even and odd elements carry one generation of fermions [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)]. Four commuting grade-four blades square to `+1` and build an idempotent `ideal_projector` whose left ideal in the internal subalgebra has real dimension 64. Under right multiplication by `sa`, those 64 real components form 32 phase-bearing states, sixteen fermions and sixteen antiparticles.

```python
ideal_projector = (1 - sade) * (1 - rugv) * (1 - rubw) * (1 - deru) * (1 / 16)         # [] Even+
weak_isospin_left = 0.25 * (sa + de)                                                   # [] Bivector+
weak_isospin_right = 0.25 * (de - sa)                                                  # [] Bivector+
baryon_minus_lepton = -(1 / 3) * (ru + gv + bw)                                        # [] Bivector+
electric_charge = weak_isospin_left + weak_isospin_right + 0.5 * baryon_minus_lepton   # [] Bivector+
```

For each factor `(1 - B)` in `ideal_projector`, its blade satisfies `B * ideal_projector == -ideal_projector`. From `sade * ideal_projector == -ideal_projector`, multiplying on the left by `sa` gives `de * ideal_projector == sa * ideal_projector`. Repeating that step with `deru`, `rugv` and `rubw` shows that all five planes `sa`, `de`, `ru`, `gv` and `bw` act identically on `ideal_projector` from the left. Because `sa` commutes with `ideal_projector`, every one of those five planes matches right multiplication by `sa`. Summing `weak_isospin_left` and `weak_isospin_right` cancels their opposing `sa` terms and leaves `0.5 * de`. On `neutrino = 4 * ideal_projector`, the weak term `+1/2` then cancels the three colour terms of `-1/6`.

Any fermion basis state in the generation has the form `blade * ideal_projector`, where `blade` is a product of distinct internal basis vectors. A plane commutes with `blade` when `blade` contains both or neither of its basis vectors, and anticommutes when it contains exactly one, flipping that plane's sign in the eigenvalue of `electric_charge`. Left-handed states use even products: `1` for the neutrino, `sd` for the electron, `gb`, `rb` and `rg` for the three up-quark colours, and `sdgb`, `sdrb` and `sdrg` for the down quarks. Multiplying any of these on the left by `s` gives its right-handed partner (`s`, `d`, `sgb`, `dgb`, and the matching colours).

For example, `sd` flips `de` while preserving `ru`, `gv` and `bw`, giving charge `-1/2 - 1/2 == -1` on the left-handed electron. Likewise, `gb` flips `gv` and `bw` while preserving `de` and `ru`, giving charge `+1/2 + 1/6 == +2/3` on the red up quark. Multiplying on the left by `s` flips `sa` while commuting with `de`, `ru`, `gv` and `bw`, so it moves the weak contribution from `weak_isospin_left` to `weak_isospin_right` without changing `electric_charge`.

The six-dimensional single-electron equation in the main text is not a subalgebra restriction of this fourteen-dimensional generation model. In six dimensions, `sa` acts on the left for phase and `s` acts on the right for mass. In fourteen dimensions, `sa` acts on the right as the universal phase reference, left multiplication by `s` links left- and right-handed states, and left multiplication by `sa` equals `2 * (weak_isospin_left - weak_isospin_right)`. Both formulations agree on the electromagnetic transport of any definite-charge state, rotating it in its phase plane at a rate proportional to its electric charge.

## Related work

The geometric interpretation of the Dirac electron in spacetime, including the use of one reference plane for spin and phase, follows Hestenes [[reference](#ref-1)]. Distinguishing the right action of this plane from the left action of Lorentz rotors carries the phase structure into gauge theory gravity, as Lasenby, Doran and Gull show [[reference](#ref-4)]. A real representation of a Clifford algebra [[notebook](../examples/math/extensor_representations/extensor_representations.ipynb)] can express multiplication by an algebra element as a linear map on a smaller space of states.

Premetric electrodynamics separates charge and flux conservation from the constitutive relation in vacuum, as presented by Hehl, Itin and Obukhov [[reference](#ref-2)]. The treatment of orientation [[chapter](orientation.md)] under spatial reflections draws on projective geometric algebra. Intrinsic and extrinsic orientations and their behaviour under projective duality are developed by Dorst [[reference](#ref-5)], while plane-based homogeneous geometry and its complementary pairings follow Gunn [[reference](#ref-6)].

The representation of unitary Lie algebras by bivectors in real Clifford algebras follows Doran, Hestenes, Sommen and Van Acker [[reference](#ref-3)]. The relation of the charge assignments to the Pati–Salam and Spin(10) representations is set out by Baez and Huerta [[reference](#ref-7)]. Joining Lorentz spacetime and internal Spin(10) in a fourteen-dimensional spin group is examined by Nesti and Percacci [[reference](#ref-8)].

## References

1. <a id="ref-1"></a>[*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, pp. 691–714, 2003).
2. <a id="ref-2"></a>[*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin, and Yuri N. Obukhov, `physics/0610221`, 2006).
3. <a id="ref-3"></a>[*Lie groups as spin groups*](https://davidhestenes.net/geocalc/pdf/LGasSG.pdf) (Chris Doran, David Hestenes, Frank Sommen, and Nadine Van Acker, *Journal of Mathematical Physics*, Vol. 34, pp. 3642–3669, 1993).
4. <a id="ref-4"></a>[*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran, and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), and *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003).
5. <a id="ref-5"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024).
6. <a id="ref-6"></a>[*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; `arXiv:1101.4542`).
7. <a id="ref-7"></a>[*The Algebra of Grand Unified Theories*](https://arxiv.org/pdf/0904.1556) (John C. Baez and John Huerta, *Bulletin of the American Mathematical Society*, Vol. 47, No. 3, pp. 483–552, 2010; `arXiv:0904.1556v2`).
8. <a id="ref-8"></a>[*Chirality in unified theories of gravity*](https://arxiv.org/pdf/0909.4537) (Francesco Nesti and Roberto Percacci, *Physical Review D*, Vol. 81, 025010, 2010; `arXiv:0909.4537`).
