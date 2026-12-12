# Phase and rotation

This document examines what it means for electric charge to generate a phase rotation in matter. For a single particle species, electric charge can enter the wave equation as a fixed number multiplying a phase turn. When an interaction converts one kind of particle into another, the response to the same electromagnetic field changes, and a single fixed turn can no longer represent electric charge on both sides of the conversion.

A joined geometric algebra of the Standard Model describes both sides of that conversion with one charge generator, and separates its action from the other continuous rotations of light and matter.

## Four generators of rotation

Electrodynamics and relativistic wave mechanics involve four continuous rotations that single-species treatments represent with generators squaring to minus one: the time oscillation of a massive wave at rest, spatial spin rotation, electric–magnetic duality in vacuum, and electromagnetic gauge phase. Reusing one quarter-turn generator across several of them obscures how differently they transform in space and across particle species.

Two physical tests separate them directly. An electromagnetic gauge transformation shifts the phase of an electron while leaving a neutrino unchanged, and a spatial reflection preserves electric charge, so both particles keep the same gauge response as their mirror images. In light, an electric–magnetic duality rotation shifts the two circular polarizations in opposite senses, and a spatial reflection exchanges those helicities and reverses the sense of the rotation.

This document models spacetime in `x+ y+ z+ t-` joined with internal directions of positive square, where products of orthogonal unit vectors such as `xy` and `sa` represent oriented planes. The spatial mirror perpendicular to `x`, written `x >>`, reverses `x` while leaving `y`, `z`, the time axis `t` and every internal axis unchanged ([Why orientation](orientation.md)). Each row of the table below lists one of the four rotations beside its generator and its behaviour under that mirror:

| Operation | Real generator | Under the mirror `x >>` | Action |
| --- | --- | --- | --- |
| Time evolution at rest | `t` and mass axis `s` (`t * psi * s`) | unchanged | oscillates a massive wave at rest |
| Spatial spin rotation | spatial planes `xy`, `yz`, `zx` | `xy` and `zx` reverse, `yz` unchanged | turns spin planes by sandwich action |
| Electric–magnetic duality | spacetime four-volume `xyzt` | reverses | exchanges electric and magnetic planes |
| Electromagnetic gauge phase | `charge * sa`, or `electric_charge` across a generation | unchanged | shifts phase in proportion to charge |

Spatial reflection immediately separates electric–magnetic duality from electric charge, because `xyzt` reverses in a mirror while the charge generator stays unchanged. Time evolution at rest and electric charge both survive the mirror, yet a neutral massive wave still oscillates at rest when its charge is zero, so the wave equation distinguishes those two as well.

## Rest oscillation and spatial spin

In spacetime `x+ y+ z+ t-`, an observer's unit time vector satisfies `t * t == -1`. A model for a free massive wave `psi` adjoins an orthogonal internal unit vector `s` with `s * s == +1`, and at rest the wave equation reduces to `t * rate + psi * (mass * s) == 0`, where `rate` is the time derivative measured by that observer. Multiplying on the left by `t` isolates the time derivative directly, as in a [Zitterbewegung](../examples/standard_model/compactified_mass/zitterbewegung.ipynb) example:

```python
rate = mass * t * psi * s                           # [] Even+
```

Acting once on the scalar component gives `t * 1 * s == ts`, and acting a second time returns `t * ts * s == -1` because `t` squares to minus one while `s` squares to plus one and anticommutes with `t`. In units with Planck's reduced constant equal to one, the two real components `1` and `ts` therefore belong to the same wave at rest and oscillate into one another at angular frequency `mass`. That oscillation requires only the single mass axis `s`, even when electric charge is zero.

Spatial spin rotations follow a different law. Exponentiating `-0.5 * angle * xy` produces a spatial rotor that turns the `x` and `y` directions into one another, turning an intrinsic spin plane by the sandwich action `rotor >> spin`, as in a [Dirac spinors in spacetime](../examples/relativity/dirac/dirac.ipynb) example. Because generators that share an axis obey `xy.commutator(yz) == -zx`, successive spin rotations depend on their order, and the spatial reflection `x >>` reverses `xy` and `zx` while leaving `yz` fixed.

## Electric–magnetic duality in vacuum

In spacetime `x+ y+ z+ t-`, an electromagnetic field can be modelled as an extrinsic bivector whose electric planes contain the observer's time direction, such as `xt`, and whose magnetic planes are purely spatial, such as `yz`, in a [constitutive media](../examples/electromagnetism/constitutive/constitutive.ipynb) example. Right multiplication by the spacetime four-volume `xyzt`, which squares to minus one, exchanges each complementary pair because `xt * xyzt == yz` and `yz * xyzt == -xt`:

```python
field = -(spacetime_gradient ^ potential)           # [] Bivector+
duality_rotor = (angle * xyzt).exp()                # [] Even+
rotated_field = field * duality_rotor               # [] Bivector+
```

In vacuum the field satisfies `spacetime_gradient * field == 0`, so for a constant angle the rotated field obeys `spacetime_gradient * (field * duality_rotor) == (spacetime_gradient * field) * duality_rotor == 0` as well. Because a linearly polarized plane wave is an equal sum of opposite circular polarizations and duality shifts the two helicities by opposite angles, their sum stays linearly polarized with its polarization direction turned around the direction of propagation. Under the spatial mirror `x >>`, the four-volume reverses sign, exchanging the two helicities and reversing the sense of the duality rotation.

An electromagnetic gauge transformation shifts `potential` by a spacetime gradient and leaves `field` unchanged, whereas a duality rotation changes `field` itself. A polarizer registers the turned polarization of the beam directly, and its reading does not depend on the choice of gauge.

## A spacetime phase plane

Within four-dimensional spacetime algebra `x+ y+ z+ t-` alone, the Hestenes–Dirac equation represents a single electron as an even spacetime multivector `electron` with eight real components [[1, §VII]](#references), [[4, §3.3]](#references). Right multiplication by a fixed spatial plane `yx`, which satisfies `yx * yx == -1`, supplies a quarter-turn for wave phase and rest oscillation, while right multiplication by the fixed time vector `t` carries the mass term, as an [extensor representations](../examples/math/extensor_representations/extensor_representations.ipynb) example maps out:

```python
spacetime_gradient * electron * yx + charge * potential * electron + mass * electron * t == 0   # [] Odd+
```

This single-electron equation is Lorentz-covariant, because Lorentz rotors act on `spacetime_gradient`, `potential` and `electron` from the left while `yx` and `t` act from the right, so associativity keeps the two actions commuting. The measured spin plane `electron * yx * electron.reverse()` stays invariant under a right phase rotation `electron * (angle * yx).exp()`, since a rotor generated by `yx` commutes with `yx` and cancels against its reverse, whereas a left spatial rotor turns that plane as `rotor >> spin`. Because two fixed spacetime blades, `yx` and `t`, sit explicitly inside the governing equation, Lorentz invariance rests on keeping spacetime motions on the left and reference blades on the right, and the same plane `yx` simultaneously sets the reference spin plane, drives rest oscillation at zero charge, and generates electromagnetic phase.

The neutral-state test exposes a limit shared by every invertible quarter-turn. For a single species of fixed electric charge, the infinitesimal gauge action `charge * electron * yx` gives the electron its full phase response once `charge` is supplied as a scalar parameter. Extending that same right action to a field holding both an electron and a neutrino gives `(psi * yx) * yx == -psi` on every nonzero state, so right multiplication by `yx` cannot vanish on the neutrino. Inside four-dimensional spacetime algebra alone, no orthogonal internal space exists to hold a charge operator that commutes with spacetime motions while vanishing on neutral states.

In complex matrix notation, a single-species field carries the scalar gauge action $q i \psi$, where multiplication by $i$ is likewise invertible and cannot vanish on a neutral state; a multi-species doublet resolves that obstruction by introducing a separate diagonal charge matrix $Q$ acting on a species index beside $i$.

## An internal phase plane

Adjoining a second orthogonal internal unit vector `a` (`a * a == +1`) beside the mass axis `s` in `x+ y+ z+ t- s+ a+` supplies an internal plane `sa` satisfying `sa * sa == -1`. Placing electric phase on `sa` and rest mass on `s` moves both generators off the spacetime axes, as in a [compactified mass](../examples/standard_model/compactified_mass/compactified_mass.ipynb) example:

```python
(spacetime_gradient - charge * potential * sa) * electron + electron * (mass * s) == 0   # [] Odd+
```

No spacetime basis vector or plane appears anywhere in this equation. Every Lorentz rotor acts from the left and commutes with `s` and `sa` directly, making Lorentz invariance manifest, while electromagnetic phase transport `(angle * sa).exp() * electron` also acts from the left alongside spacetime motions and commutes with right multiplication by `mass * s`. Changing the local phase convention together with `potential` leaves the electromagnetic field and every interference pattern unchanged, yet two electron paths between the same endpoints still accumulate a measurable relative phase.

On a single species, the internal plane `sa` is still an invertible quarter-turn, so `charge` still enters as a scalar factor multiplying it. Moving phase into an internal sector orthogonal to spacetime prepares the next step, where `sa` serves as the single-electron slice of a multi-species charge generator that vanishes on neutral states.

Solving that real electron equation around two stationary positive nuclei in a [molecular orbitals](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb) example yields bound relativistic Born–Oppenheimer states inside the mass gap, with each bound orbital evolving in real time under one internal phase rotor `(-sa * (energy * time)).exp()`.

<p align="center"><img src="https://media.numga.org/articles/molecular_orbitals_2p_gallery-f69f1f5d.webp" alt="Two-by-two animation of four bound relativistic Born-Oppenheimer molecular orbitals evolving under internal phase rotation: 1s sigma_g bonding orbital top left, 2p sigma_g top right, circulating 2p pi_u ring bottom left, and 2p pi_g* cloverleaf bottom right" width="322" /></p>

*Four bound relativistic Born–Oppenheimer states of the real electron equation around two positive nuclei, coloured by three components of the electron wave: the bonding ground shell (top left), an axial excited shell (top right), a circulating ring orbital (bottom left), and a four-lobe cloverleaf orbital (bottom right).*

An [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) example measures that internal phase directly on a periodic cubical topology. An electron pulse splits around an excluded tube of magnetic flux while each edge along an arm transports `electron` by a left rotor in `sa`. Every face accessible to the electron encloses zero flux, yet the closed loop formed by the two arms encircles the tube, so the product of edge rotors around that loop sets the relative phase where the two halves recombine.

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-a7ba5c67.webp" alt="Two panels of an electron pulse splitting around a ring on a periodic cubical topology with the right panel mirrored so both meeting points face each other across the centre gap: a bright red constructive peak on the symmetry axis at zero flux on the left, shifting to a dark destructive null between red lobes at half a flux quantum on the right" width="528" /></p>

*An electron pulse splits around an excluded flux tube and meets itself across the ring (right panel mirrored so both meeting points face each other across the centre gap). At zero flux the two arms reinforce into a bright red peak on the symmetry axis (left), whereas half a flux quantum turns one arm by half a turn relative to the other so the symmetric channels cancel into a dark null between red lobes on the axis (right).*

A staggered lattice holds each component of `electron` on the cell its blade spans. Its symplectic alternating time step admits two kinds of term. One takes a difference between neighbouring cells, as the gradient does, and the other acts on a cell in place. Right multiplication by `yx` or by `t` does neither. It shifts a component half a step along `x` and `y`, or half a step in time, so the terms of the Hestenes–Dirac equation land on different cells and the staggered step has no place for them. Multiplication by `s` and `sa` shifts nothing, so the equation above steps as it stands and its gauge turn stays local to each cell. The same holds where `s` and `a` are compact directions of the lattice in their own right, since they stay orthogonal to spacetime and commute with it.

## Electric charge across a generation

When a charged weak interaction converts a left-handed electron into a neutrino, a single matter field must hold both a charged component and a neutral one while a dynamical charged weak field carries away the compensating charge, as in an [electron converting into a neutrino](../examples/standard_model/toy_universe/electron_to_neutrino.ipynb) example. Electric charge can then no longer be represented as a scalar multiplying an invertible quarter-turn.

In the fourteen-dimensional algebra `x+ y+ z+ t- s+ a+ d+ e+ r+ g+ b+ u+ v+ w+` of [The Standard Model](standard_model.md#the-joined-fourteen-dimensional-algebra), a left ideal with right-acting phase plane `sa` represents all sixteen matter states of one fermion generation ([one generation of fermions](../examples/standard_model/spectrometer/one_generation.ipynb)). One internal bivector models electric charge across those states by combining four mutually orthogonal, commuting planes, the weak neutral plane `de` and the three colour-phase planes `ru`, `gv` and `bw`, turned in fixed proportions by one electromagnetic gauge angle:

```python
electric_charge = 0.5 * de - (1 / 6) * (ru + gv + bw)   # [] Bivector+
```

Because all four planes lie in orthogonal internal directions, `electric_charge` commutes with every spacetime vector and stays fixed under the spatial mirror `x >>`. On each fermion state `psi` in the generation ideal, left multiplication by the weak term `0.5 * de` and by the colour-phase sum `-(1 / 6) * (ru + gv + bw)` each reduce to multiples of right multiplication by `sa`. On a neutrino those two contributions act as `+1/2` and `-1/2` and cancel identically, giving `electric_charge * neutrino == 0` so the electromagnetic rotor `(angle * electric_charge).exp()` leaves the neutrino unchanged. On an electron both terms act as `-1/2` and add to `electric_charge * electron == -electron * sa`, while on up and down quarks the colour sum acts as `+1/6` to yield `+2/3` and `-1/3` in units of the elementary charge. Applying `electric_charge` twice therefore multiplies each state by minus the square of its electric charge rather than minus one, returning `-1` on an electron, `-4/9` on an up quark, `-1/9` on a down quark, and zero on a neutrino.

In this joined algebra, the electromagnetic connection maps an intrinsic spacetime step `step` to `(potential & step) * electric_charge`, and its curvature maps an intrinsic spacetime two-patch `patch` to `(field & patch) * electric_charge`. The spacetime factor `field` still obeys Maxwell's vacuum equation and undergoes optical duality under `xyzt`, while `electric_charge` governs how each matter species responds to the same potential. A [magnetic spectrometer](../examples/standard_model/spectrometer/spectrometer.ipynb) example tests all four charges together by transporting wave packets through one applied magnetic field and across weak and colour barriers.

<p align="center"><img src="https://media.numga.org/articles/spectrometer_spectrometer-bb31e140.webp" alt="Three-panel animation of a fourteen-dimensional magnetic spectrometer showing four-species Lorentz deflection on the left, left-handed down-to-up quark conversion across a violet weak barrier in the middle, and red-to-green quark rotation across a teal gluon barrier beside an unaffected cyan electron on the right" width="796" /></p>

*In the left panel the cyan electron bends while the silver neutrino travels straight. In the middle panel a weak barrier converts a down quark into an up quark and reverses its magnetic bend, while on the right a red up quark turns green across a gluon barrier and keeps the same arc.*

Because gluon planes commute with `electric_charge`, a colour rotation preserves a quark's electric charge and leaves its magnetic trajectory unchanged. Because charged weak planes fail to commute with `electric_charge`, a weak interaction connects states of different electric charge and bends the converted track the opposite way. Comparing the two barriers directly shows which internal rotations preserve electric charge and which alter it. Likewise, the spacetime rotation planes of `x+ y+ z+ t-` that model the gravitational connection commute with every internal direction and stay separate from `electric_charge` ([Coframe gravity](coframe_gravity.md)).

## Conclusion

Time oscillation at rest, spatial spin and electric–magnetic duality each act through an invertible quarter-turn generator squaring to minus one, whereas electromagnetic gauge phase scales with electric charge and vanishes on neutral states, and physical transformations keep all four distinct. A spatial mirror reverses the spacetime four-volume `xyzt` and the two spatial spin planes containing its normal while leaving electric charge unchanged, and a neutral massive particle separates rest oscillation from gauge phase while ruling out any invertible quarter-turn, whether a scalar imaginary unit, a fixed spacetime plane `yx` or a single internal plane `sa`, as the electric charge operator across species.

Moving mass and gauge phase into orthogonal internal directions removes fixed spacetime basis blades from the electron equation so Lorentz invariance is manifest and gauge transport acts on the left beside spacetime rotors. Across a fermion generation, the single internal bivector `electric_charge = 0.5 * de - (1 / 6) * (ru + gv + bw)` survives spatial reflection, commutes with spacetime and quark colour, vanishes identically on the neutrino and assigns the electron and quarks their observed charges. The spacetime factor `field` of the electromagnetic curvature `(field & patch) * electric_charge` obeys Maxwell's equation in vacuum and undergoes electric–magnetic duality under `xyzt`, while `electric_charge` governs how each matter species responds to the same potential.

## Related work

In spacetime algebra, Hestenes formulates the real Dirac equation using right multiplication by a fixed timelike vector for mass and a fixed spatial plane for phase, identifying that phase plane with the reference plane from which the electron's spin is constructed [[1, §VII]](#references). Lasenby, Doran and Gull distinguish that right-hand phase action from left-hand spacetime rotations and introduce electric charge as a scalar coupling constant on a single species [[4, §3.3]](#references). In complex matrix quantum field theory, one scalar imaginary unit $i$ serves rest evolution, spin generators and gauge phase while an external diagonal charge matrix $Q$ acting on a separate multiplet space supplies the zero eigenvalue on neutrinos and the fractional charges on quarks.

Premetric electrodynamics separates charge and flux conservation from the vacuum constitutive relation apart from any spacetime metric [[2, §2]](#references), while the orientation-aware treatment of spatial reflections and complementary pairings follows projective geometric algebra [[5]](#references), [[6]](#references).

Realizing unitary Lie algebras as bivectors inside real Clifford algebras follows [[3, §§2–3]](#references). The charge assignments of one fermion generation together with their relation to Pati–Salam and Spin(10) representations are set out in [[7, §§1, 3–4]](#references), while joining Lorentz spacetime with internal Spin(10) inside one fourteen-dimensional spin group is examined in [[8]](#references). The full fourteen-dimensional internal construction, including weak symmetry breaking, colour dynamics and topological nuclei, is developed in [The Standard Model](standard_model.md#the-joined-fourteen-dimensional-algebra).

## Companion documents

- [The Standard Model](standard_model.md): the fourteen-dimensional algebra across electrons, nuclei, atoms, weak symmetry breaking, quark colour and the full bivector atlas.
- [Coframe gravity](coframe_gravity.md): modelling gravity through a spacetime coframe and its algebraically determined rotation connection, with a local symplectic integrator for its nonlinear dynamics.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation and how spatial reflections act on elements of every grade.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, including internal planes and species separation.
- [Fourteen-dimensional Standard Model toy universe](../examples/standard_model/toy_universe/toy_universe_webgpu.html): an interactive browser simulation placing an electron, a proton and weak and colour fields in one model.

## References

1. [*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, pp. 691–714, 2003).
2. [*Recent developments in premetric classical electrodynamics*](https://arxiv.org/pdf/physics/0610221) (Friedrich W. Hehl, Yakov Itin, and Yuri N. Obukhov, `physics/0610221`, 2006).
3. [*Lie groups as spin groups*](https://davidhestenes.net/geocalc/pdf/LGasSG.pdf) (Chris Doran, David Hestenes, Frank Sommen, and Nadine Van Acker, *Journal of Mathematical Physics*, Vol. 34, pp. 3642–3669, 1993).
4. [*Gravity, Gauge Theories and Geometric Algebra*](https://arxiv.org/pdf/gr-qc/0405033) (Anthony Lasenby, Chris Doran, and Stephen Gull, *Philosophical Transactions of the Royal Society of London A*, Vol. 356, pp. 487–582, 1998; `gr-qc/0405033`), and *Geometric Algebra for Physicists* (Chris Doran and Anthony Lasenby, Cambridge University Press, 2003).
5. [*Projective Duality Encodes Complementary Orientations in Geometric Algebras*](https://pure.uva.nl/ws/files/189200508/Projective_duality_encodes_complementary_orientations_in_geometric_algebras.pdf) (Leo Dorst, *Mathematical Methods in the Applied Sciences*, 2024).
6. [*On the Homogeneous Model of Euclidean Geometry*](https://arxiv.org/pdf/1101.4542) (Charles Gunn, in *Guide to Geometric Algebra in Practice*, Leo Dorst and Joan Lasenby, eds., Springer, 2011; `arXiv:1101.4542`).
7. [*The Algebra of Grand Unified Theories*](https://arxiv.org/pdf/0904.1556) (John C. Baez and John Huerta, *Bulletin of the American Mathematical Society*, Vol. 47, No. 3, pp. 483–552, 2010; `arXiv:0904.1556v2`).
8. [*Chirality in unified theories of gravity*](https://arxiv.org/pdf/0909.4537) (Francesco Nesti and Roberto Percacci, *Physical Review D*, Vol. 81, 025010, 2010; `arXiv:0909.4537`).
