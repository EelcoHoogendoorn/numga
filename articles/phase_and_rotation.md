# Phase and rotation

This document examines what it means for electric charge to generate a phase rotation in matter. For a single particle species the charge can enter the wave equation as a number multiplying a fixed generator of rotation. When a weak interaction converts one species into another, the response to the same electromagnetic field can change in mid-flight.

In an algebra that joins spacetime with the internal directions of the Standard Model, one generator describes both sides of the conversion. The electric charges that follow from its action on matter can be compared with the curvatures of the paths that particles trace in a simulated magnetic field.

## Four generators of rotation

A change of electromagnetic gauge turns the phase of an electron wave and leaves a neutrino wave unchanged. A spatial reflection preserves the electric charge of either particle, so each wave undergoes the same change of phase as its mirror image.

An electric–magnetic duality rotation shifts the phases of the two circular polarizations of light in opposite senses. A spatial mirror interchanges the polarizations and so reverses the sense of the rotation.

Four rotations in the physics of light and matter can each be expressed in terms of a quarter-turn that squares to minus one. Their behaviour in a mirror depends on the directions involved in the turn.

In spacetime `x+ y+ z+ t-` a mirror perpendicular to x [[chapter](orientation.md)] reverses `x` while leaving `y`, `z`, the time direction `t` and all internal directions unchanged. The table gives the effect of this mirror on the four generators in a model with two internal directions `s` and `a`. A product such as `sa` denotes the oriented plane that the two directions span.

| Rotation | Generator | Under the mirror `x >>` |
| --- | --- | --- |
| Oscillation at rest | `t * psi * s` on a wave `psi` | Unchanged |
| Spatial spin rotation | `xy`, `yz`, `zx` | `xy` and `zx` reversed, `yz` unchanged |
| Electric–magnetic duality | `xyzt` | Reversed |
| Electromagnetic phase of one species | `charge * sa` | Unchanged |

The oscillation at rest and the electromagnetic phase rotation both survive every spatial reflection. A massive neutrino distinguishes the two, since it oscillates at rest while an electromagnetic gauge transformation leaves its phase unchanged.

## Rest oscillation and spatial spin

A free massive wave [[notebook](../examples/standard_model/compactified_mass/compactified_mass.ipynb)] needs only one internal direction `s` to oscillate at rest in this model. At rest the spacetime gradient reduces to a time derivative along `t`, so isolating the time rate multiplies `psi` by `t` on the left and `s` on the right. With `t * t == -1` and `s * s == +1` this operation gives a quarter-turn.

```python
rest_turn = t * psi * s                      # [] Even+
```

The scalar component, for instance, turns into the component in the plane `ts` and back again with opposite sign, since `t * ts * s == -1`. The two components oscillate into one another [[notebook](../examples/standard_model/compactified_mass/zitterbewegung.ipynb)] at an angular frequency equal to the mass in units where the speed of light and Planck's reduced constant are one.

A spatial rotation [[notebook](../examples/relativity/dirac/dirac.ipynb)] acts on the spin plane by the same sandwich product `rotor >> spin` as on any other spatial plane. For example, the rotor `(-0.5 * angle * xy).exp()` turns `x` towards `y` and carries the plane `zx` towards `zy` while preserving `xy` itself. Since `xy` and `yz` anticommute, successive rotations in these two planes generally depend on their order.

## Electric–magnetic duality in vacuum

An electromagnetic wave admits a rotation that exchanges its electric and magnetic fields. In a spacetime description [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)] the electric planes contain the observer's time direction and the magnetic planes are spatial. Multiplication by the spacetime pseudoscalar `xyzt` exchanges complementary planes, as in `xt * xyzt == yz` and `yz * xyzt == -xt`.

A duality rotation through a constant angle acts on the field derived from the electromagnetic potential.

```python
field = -(spacetime_gradient ^ potential)           # [] Bivector+
duality_turn = (angle * xyzt).exp()                 # [] Even+
rotated_field = field * duality_turn                # [] Bivector+
```

In vacuum away from sources, `spacetime_gradient * field == 0`. The derivative acts only on `field` in the product `field * duality_turn`, so the rotated field satisfies the same equation.

In a linearly polarized plane wave the two circular polarizations have equal amplitude. Shifting their phases by opposite angles turns the direction of linear polarization, a change that a polarizer can detect. Changing the electromagnetic gauge adds a gradient to the potential and leaves the field itself unchanged, so the polarizer gives the same reading.

## A spacetime phase plane

The Hestenes–Dirac equation gives electromagnetic phase a geometric interpretation in spacetime. The plane of the phase rotation serves as the reference plane for the electron's spin.

In this equation an electron is modelled as an even multivector of spacetime `x+ y+ z+ t-`. For a state of nonzero proper density its eight real components describe a density, a duality angle and a moving frame [[notebook](../examples/relativity/dirac/dirac.ipynb)]. Three parameters specify the boost to the rest frame and two angles specify the spin axis within it. One angle remains for a rotation of the frame about the spin axis.

Changing this last angle turns the two reference directions `y` and `x` into one another while preserving their plane. In the wave equation both the reference plane `yx` and the time direction `t` multiply the electron from the right.

```python
spacetime_gradient * electron * yx + charge * potential * electron + mass * electron * t == 0   # [] Odd+
```

A Lorentz transformation rotates the gradient and the potential as vectors and multiplies the electron from the left by the same rotor. Left multiplication commutes with both right multiplications, so the equation is Lorentz covariant.

A phase rotation multiplies the electron from the right by `(angle * yx).exp()`. In the spin bivector `electron * yx * electron.reverse()` the phase rotor commutes with `yx` and cancels against its reverse. The electron can therefore accumulate a phase along a path without turning its spin.

The same `yx` enters the oscillation at rest even with `charge` set to zero. The coefficient `charge` determines how strongly the wave couples to the electromagnetic potential.

In complex matrix notation the four complex components of a Dirac spinor carry the same eight real degrees of freedom. Under this correspondence multiplication by $i$ acts as right multiplication by `yx`, and the generator of electromagnetic phase is $q i$ for a particle of charge $q$.

## An internal phase plane

The mass direction `s` already allows a wave to oscillate at rest. A second internal direction `a`, also of positive square, gives a plane `sa` in which the electromagnetic phase can turn. With both directions orthogonal to spacetime the electron equation [[chapter](standard_model.md#an-electron)] in `x+ y+ z+ t- s+ a+` contains no fixed spacetime vector or plane.

```python
(spacetime_gradient - charge * potential * sa) * electron + electron * (mass * s) == 0   # [] Odd+
```

The phase rotor `(angle * sa).exp()` commutes with every spacetime vector, so it can act from the left alongside rotations and boosts. It also commutes with the mass term because `s` multiplies the electron from the right.

For a constant mass the 32 real components of an even multivector in six dimensions describe four uncoupled copies of the Dirac electron. On one such copy the action of `sa` from the left agrees with the action of `yx` from the right, `sa * electron == electron * yx`. On a grid the choice of plane determines which components have to be stored together.

A staggered lattice [[chapter](discrete_geometric_waves.md#rotors-on-the-edges)] holds each component of `electron` on the cell its blade spans. Its symplectic alternating time step admits two kinds of term. One takes a difference between neighbouring cells, as the gradient does, and the other acts on a cell in place. Right multiplication by `yx` or by `t` does neither. It shifts a component half a step along `x` and `y`, or half a step in time, so the terms of the Hestenes–Dirac equation land on different cells and the staggered step has no place for them. Multiplication by `s` and `sa` shifts nothing, so the equation above steps as it stands and its gauge turn stays local to each cell. The same holds where `s` and `a` are compact directions of the lattice in their own right, since their plane stays orthogonal to spacetime and commutes with every spacetime vector.

In a simulation of an electron bound to two fixed nuclei [[notebook](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb)], each orbital evolves by a rotation in `sa` whose rate is set by the bound state's energy.

<p align="center"><img src="https://media.numga.org/articles/molecular_orbitals_2p_gallery-f69f1f5d.webp" alt="Two-by-two animation of four bound relativistic Born-Oppenheimer molecular orbitals evolving under internal phase rotation: 1s sigma_g bonding orbital top left, 2p sigma_g top right, circulating 2p pi_u ring bottom left, and 2p pi_g* cloverleaf bottom right" width="322" /></p>

*Three components of the electron wave give the colours of four relativistic Born–Oppenheimer states. The upper pair shows the bonding ground state and an axial excitation. The lower pair shows a circulating ring and a four-lobed orbital. The colours change as the phase turns while the probability density of each state stays fixed.*

A phase difference becomes measurable when two waves meet. In an Aharonov–Bohm calculation [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)] an electron pulse splits around a ring enclosing magnetic flux. Each edge of the grid transports the wave by a rotor in `sa`. A change of gauge alters the phase reference at each end of an edge, so those changes cancel around a closed path.

Every face accessible to the electron encloses zero flux, yet the path out along one arm and back along the other encircles the flux tube. The product of the edge rotors around this loop determines the relative phase when the two waves meet.

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-a7ba5c67.webp" alt="Two panels of an electron pulse splitting around a ring on a periodic cubical topology with the right panel mirrored so both meeting points face each other across the centre gap: a bright red constructive peak on the symmetry axis at zero flux on the left, shifting to a dark destructive null between red lobes at half a flux quantum on the right" width="528" /></p>

*At zero flux the two arms reinforce one another on the symmetry axis (left). Half a flux quantum gives them a relative phase of half a turn, so they cancel on the axis and leave a dark line between two red lobes (right). The right panel is mirrored to bring the two meeting points together.*

The simulation measures the density on the axis at a common arrival time for nine values of the flux. At a quarter of a flux quantum the density falls to half the value at zero flux and at one full quantum it recovers that value.

The Dirac and Hestenes–Dirac equations predict the same interference. In either description the relative phase of the electron wave can change while its spin stays fixed. Interference between two paths of an electron leaves open how the same potential acts on a neutrino.

## Electric charge across a generation

A charged weak interaction can turn part of an electron wave into a neutrino wave. In a simulation of a bound electron [[notebook](../examples/standard_model/toy_universe/electron_to_neutrino.ipynb)], a pulse of the weak field reaches the atom and a neutrino wave escapes. As the electron cloud loses charge the weak field gains it, so their combined charge stays constant.

The generator of electromagnetic phase must turn the electron component of the wave and vanish on the neutrino component. Multiplication by `sa` fails this test for the same reason as multiplication by `yx` or by the imaginary unit. Applying any of these quarter-turns twice gives the negative of the original wave. If the first turn gave zero on a neutrino, so would the second.

Setting `charge` to zero works for a neutrino on its own. In a field containing both particles a single numerical factor would switch off the coupling for the electron as well.

In complex matrix notation the generator $iQ$ makes the distinction through a charge matrix $Q$. On an electron–neutrino pair its diagonal entries are $-1$ and $0$ in units of the elementary charge.

One bivector can act on a whole generation of fermions [[notebook](../examples/standard_model/spectrometer/one_generation.ipynb)] by combining rotations in several internal planes. In a fourteen-dimensional algebra four internal directions `s`, `a`, `d` and `e` describe mass and weak interactions. Three more pairs `(r, u)`, `(g, v)` and `(b, w)` describe quark colour and its relation to leptons.

In this model electric charge combines the third components of left and right weak isospin with half the difference between baryon and lepton number, `B - L`. In the sum of the two weak generators [[chapter](standard_model.md#the-joined-fourteen-dimensional-algebra)] the contributions in `sa` cancel, leaving `0.5 * de`. The contribution from `B - L` turns all three colour planes at the same rate.

```python
electric_charge = 0.5 * de - (1 / 6) * (ru + gv + bw)   # [] Bivector+
```

All four planes commute with one another and with spacetime. The plane `sa` still serves to measure phase on each state `psi` by multiplication from the right. On a state of definite charge, the action of `electric_charge` from the left is proportional to this reference turn, `electric_charge * psi == charge * psi * sa`.

On a neutrino each of `de`, `ru`, `gv` and `bw` acting from the left gives the same turn as `sa` acting from the right. The weak contribution is therefore `+1/2` and the three contributions of `-1/6` together give `-1/2`. They cancel, so `electric_charge * neutrino == 0` and the electromagnetic rotor leaves the neutrino unchanged.

The left-handed electron and neutrino in this representation are related by `electron = sd * neutrino`. Because `sd` anticommutes with `de` while commuting with the three colour planes, the weak contribution reverses sign and the colour contribution stays the same. Both terms then give `-1/2` on the electron and add to `electric_charge * electron == -electron * sa`.

The weight `1/6` in the generator reflects the treatment of a lepton as a fourth colour [[chapter](standard_model.md#quark-colour-and-the-electron-beside-it)]. The generator of `B - L` commutes with every colour rotation, so it assigns equal phase rates to the three quark colours. Preserving the four-particle volume requires the four rates to sum to zero. A rate of `-1` for the lepton fixes each quark rate at `+1/3`, of which half enters the electric charge [[notebook](../examples/standard_model/fourth_colour/charge_thirds.ipynb)].

The same thirds appear directly in the blades. Multiplying the left-handed neutrino by `gb`, for instance, gives a red up quark. Because `gb` reverses the contributions of `gv` and `bw` while preserving `ru`, the three colour contributions add to `+1/6`.

The table gives the two contributions for each particle in units of the elementary charge. The values apply to either handedness and to every quark colour. Applying the generator twice multiplies each state by minus the square of its charge.

| Particle | Weak contribution | Half of `B - L` | Charge | Factor after two applications |
| --- | ---: | ---: | ---: | ---: |
| Neutrino | +1/2 | −1/2 | 0 | 0 |
| Electron | −1/2 | −1/2 | −1 | −1 |
| Up quark | +1/2 | +1/6 | +2/3 | −4/9 |
| Down quark | −1/2 | +1/6 | −1/3 | −1/9 |

## Charge in a magnetic field

A magnetic spectrometer [[notebook](../examples/standard_model/spectrometer/spectrometer.ipynb)] gives a second way of reading the four charges. In this simulation four wave packets enter the chamber with equal momentum. Each packet has a phase that varies along its direction of travel, given by a rotor in `sa` multiplying the particle state from the right. The neutrino has this phase just as the electron does.

The magnetic field enters the wave equation through rotations acting from the left. The potential determines the rotation along an edge and the field determines the rotation around a face. In each case a regressive product [[chapter](regressive_product.md)] with a spacetime step or patch gives a number multiplying `electric_charge`.

```python
connection_step = (potential & step) * electric_charge       # [] Bivector+
curvature_patch = (field & patch) * electric_charge          # [] Bivector+
```

Since the four planes in `electric_charge` commute, the electromagnetic transport along each edge factors into four rotations whose product acts on the entire matter wave. On the neutrino those four rotations cancel along every edge, even as the phase of the travelling wave varies from one end of the edge to the other.

The entry and exit points of each packet give the signed curvature of its path. Dividing by the magnitude of the electron's curvature gives approximately `+2/3` for the up quark, `-1/3` for the down quark and zero for the neutrino.

<p align="center"><img src="https://media.numga.org/articles/spectrometer_spectrometer-bb31e140.webp" alt="Three-panel animation of a fourteen-dimensional magnetic spectrometer showing four-species Lorentz deflection on the left, left-handed down-to-up quark conversion across a violet weak barrier in the middle, and red-to-green quark rotation across a teal gluon barrier beside an unaffected cyan electron on the right" width="796" /></p>

*On the left the cyan electron bends about three times as sharply as the amber down quark. The silver neutrino travels straight and the red up quark bends the other way. The middle and right panels show changes of state inside the magnet.*

In the middle panel a weak field converts a left-handed down quark into an up quark, so the packet enters the violet band bending downwards and leaves bending upwards. A right-handed down quark crosses the same band and continues bending downwards.

In the right panel a gluon field turns a red up quark green. The packet stays on the dashed curve recorded in a second run with the gluon field switched off.

All eight gluon generators commute with `electric_charge`, so a colour rotation preserves the electromagnetic response. The weak conversion reverses the sign of the weak contribution and leaves the colour contribution unchanged, just as for the electron and neutrino. Here the charge changes from `-1/3` to `+2/3` while the magnetic field stays the same.

## Conclusion

Spatial reflections separate electric–magnetic duality and spatial spin from electric charge, while a neutral massive wave separates rest oscillation from gauge phase. An electron can acquire electromagnetic phase without turning its spin. Giving that phase a plane orthogonal to spacetime removes fixed spacetime blades from the wave equation and keeps the phase turn local on a staggered lattice.

A neutrino has a wave phase of its own yet acquires no electromagnetic phase, a distinction no single quarter-turn can make. Across a generation, electric charge combines internal rotations that reinforce one another on the electron and cancel on the neutrino. The same generator accounts for the change in curvature of a particle's path when it changes species in a magnetic field.

## Related work

The geometric interpretation of the Dirac electron in spacetime, including the use of one reference plane for spin and phase, follows Hestenes [[reference](#ref-1)]. Distinguishing the right action of this plane from the left action of Lorentz rotors carries the phase structure into gauge theory gravity, as Lasenby, Doran and Gull show [[reference](#ref-4)]. A real representation of a Clifford algebra [[notebook](../examples/math/extensor_representations/extensor_representations.ipynb)] can express multiplication by an algebra element as a linear map on a smaller space of states.

Premetric electrodynamics separates charge and flux conservation from the constitutive relation in vacuum, as presented by Hehl, Itin and Obukhov [[reference](#ref-2)]. The treatment of orientation [[chapter](orientation.md)] under spatial reflections draws on projective geometric algebra: intrinsic and extrinsic orientations and their behaviour under projective duality are developed by Dorst [[reference](#ref-5)], while plane-based homogeneous geometry and its complementary pairings are developed by Gunn [[reference](#ref-6)].

The representation of unitary Lie algebras by bivectors in real Clifford algebras follows Doran, Hestenes, Sommen and Van Acker [[reference](#ref-3)]. The relation of the charge assignments to the Pati–Salam and Spin(10) representations is developed by Baez and Huerta [[reference](#ref-7)]. Joining Lorentz spacetime and internal Spin(10) in a fourteen-dimensional spin group is examined by Nesti and Percacci [[reference](#ref-8)].

## Companion documents

- [The Standard Model](standard_model.md): the fourteen-dimensional algebra across electrons, nuclei, atoms, weak symmetry breaking, quark colour and the full bivector atlas.
- [Discrete geometric waves](discrete_geometric_waves.md): the staggered grid and the transport of waves by rotors on its edges.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation under spatial reflection.
- [Representations](representations.md#matter-waves-and-internal-directions): choosing internal directions and representations for matter waves.
- [Coframe gravity](coframe_gravity.md): spacetime rotations accompanying internal rotations in a gravitational field.
- [Fourteen-dimensional toy universe](../examples/standard_model/toy_universe/toy_universe_webgpu.html): an interactive browser simulation of an atom with weak and colour fields.

## References

1. <a id="ref-1"></a>[*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, pp. 691–714, 2003).
2. <a id="ref-2"></a>[*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin, and Yuri N. Obukhov, `physics/0610221`, 2006).
3. <a id="ref-3"></a>[*Lie groups as spin groups*](https://davidhestenes.net/geocalc/pdf/LGasSG.pdf) (Chris Doran, David Hestenes, Frank Sommen, and Nadine Van Acker, *Journal of Mathematical Physics*, Vol. 34, pp. 3642–3669, 1993).
4. <a id="ref-4"></a>[*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran, and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), and *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003).
5. <a id="ref-5"></a>[*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024).
6. <a id="ref-6"></a>[*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; `arXiv:1101.4542`).
7. <a id="ref-7"></a>[*The Algebra of Grand Unified Theories*](https://arxiv.org/pdf/0904.1556) (John C. Baez and John Huerta, *Bulletin of the American Mathematical Society*, Vol. 47, No. 3, pp. 483–552, 2010; `arXiv:0904.1556v2`).
8. <a id="ref-8"></a>[*Chirality in unified theories of gravity*](https://arxiv.org/pdf/0909.4537) (Francesco Nesti and Roberto Percacci, *Physical Review D*, Vol. 81, 025010, 2010; `arXiv:0909.4537`).
