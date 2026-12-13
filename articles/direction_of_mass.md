# The direction of mass

This document explores a model in which the rest mass of a fermion is the length of a vector in an internal space. For a free particle the relation between energy and momentum is independent of the direction of that vector. A change of direction across space can bind the particle even when its rest mass is the same everywhere.

## Rest mass and the energy gap

The energy of a free relativistic particle satisfies `energy ** 2 == momentum ** 2 + mass ** 2` in units where the speed of light and the reduced Planck constant are both one. The two branches of the spectrum leave a gap between the negative and positive rest energies.

Lowering the rest mass in a region of space narrows the gap there. A wave with enough energy to propagate inside this [mass well](discrete_geometric_waves.md#compact-directions) can still fall within the gap outside it. The wave then decays into the surrounding space. A local widening of a [compact circle](coframe_gravity.md#appendix-a-compact-fourth-spatial-dimension), for instance, lowers the rest frequency of a wave travelling around it.

In real geometric algebra the wave function `psi` of a fermion can be modelled as an even multivector. Its spacetime derivative is odd, so multiplication by a vector `mass_field` gives a mass term of the required parity.

```python
spacetime_gradient * psi + psi * mass_field == 0   # [] Odd+
```

The mass vector lies in a Euclidean space orthogonal to spacetime. The [electron model](phase_and_rotation.md#an-internal-phase-plane), for example, uses two internal directions `s` and `a`, with a uniform mass field `mass * s`.

For a uniform field the spacetime derivative commutes with right multiplication by the mass vector. Applying the derivative twice therefore gives `psi * mass_field * mass_field`, where the two vectors multiply to give the squared rest mass.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_relation-1ad9164f.png" alt="Five sets of energy measurements coincide on one relativistic dispersion curve" width="335" /></p>

*Blue points show [calculated energies](../examples/standard_model/compactified_mass/compactified_mass.ipynb) with the internal space extended to four dimensions, pointing the mass vector along `s`, `a`, `d`, `e` and their diagonal in turn. At each momentum all five energies coincide on the positive branch shown in grey.*

## Neighbouring mass vectors

For a spatially varying mass field the order of differentiation and multiplication matters. On a [staggered grid](discrete_geometric_waves.md#values-on-spatial-cells), for example, a spatial difference carries values from vertices to edges. The mass term acts in place with opposite signs on vertices and edges.

With no applied potential the Hamiltonian adds the mass term to a kinetic term built from the spatial derivative. Applying the Hamiltonian twice to a stationary state multiplies the state by its squared energy. Two of the four terms in this square involve both operations.

In one order the mass term acts at the vertex before the spatial difference, and in the other it acts at the edge afterwards. The opposite signs leave a contribution proportional to the difference between the two mass vectors. A change of direction alone gives such a difference.

At constant length the square of the mass term contributes `mass ** 2` to the squared energy. Since the contribution from squaring the kinetic term is nonnegative, only the two mixed terms can bring a level inside the gap.

## Winding and folding

A vector turning in a plane can make a full turn or go halfway round and back, turning through the same angle at each step in both cases.

In three [mass fields on a periodic square](../examples/standard_model/compactified_mass/winding_vs_folding.ipynb), colour shows the direction in the `sa` plane and fades to grey at four cores where the mass vanishes.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_winding_vs_folded_masses-3da32b55.png" alt="The same four cores with the mass direction fixed, folded and winding" width="540" /></p>

*On the right, a circuit around any core takes the mass vector once around the colour wheel. In the middle, replacing the `a` component by its absolute value folds the colour wheel in half so a circuit goes halfway round and back. On the left, the vector points along `s` everywhere it has a direction.*

All three fields agree on the rest mass at every point, and the folded and winding fields also agree on the size of every difference between neighbouring mass vectors.

The creases run along rows of vertices where the component along `a` vanishes. Each pair of cells compared by the spatial derivative lies on one side of a crease or touches it. Folding therefore leaves both vectors in place or reflects them together, preserving the distance between their tips.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_winding_vs_folded_levels-f1e8f516.png" alt="Energy levels approach zero in the folded field and reach the middle of the gap in the winding field" width="335" /></p>

*Energy levels nearest zero for the fixed, folded and winding fields, with outer grey lines marking the uniform-mass gap edges at `±0.5`.*

With the direction fixed, the nearest levels lie near `±0.3`, and in the folded field they move in to about `±0.2`. With a full turn, sixteen states cluster within `0.005` of zero, with their [probability density](https://media.numga.org/articles/compactified_mass_winding_vs_folded_bound-e158a7a4.png) concentrated at the four cores.

The spectrum distinguishes a full turn from two half turns in opposite senses. How close the levels come to zero also depends on the [distance between cores](#appendix-separating-a-vortex-and-an-antivortex) of opposite winding.

## A winding at constant mass

All three fields still have wells at the cores. To keep the mass at full strength inside a loop with one winding, the vector needs room to turn out of the plane.

On a closed loop a vector confined to the plane of `s` and `a` makes an integer number of turns. As the loop shrinks, that integer stays fixed as long as the direction varies continuously. A loop reduced to a point has zero turns, so a continuous field with winding must vanish somewhere inside the loop.

With a third internal direction the circle of possible directions in the plane becomes the equator of a sphere. As the spatial loop shrinks, the circle traced by the tip of a unit vector can shrink to a point at a pole. [Filling the cores](#appendix-filling-the-cores) this way leaves bound states in the gap even when the mass has its full value everywhere.

In four internal dimensions the tip of a unit mass vector lies on a three-sphere. A mass field in three spatial dimensions can cover this sphere once while keeping its full length everywhere.

In two [mass fields for a quark](../examples/standard_model/compactified_mass/scenarios.py#L114), the vector points along `-s` at the centre and turns halfway round to approach `s` far away. Both fields follow the same radial angle on every ray.

Halfway through the turn the first field points along `e` on every ray. The second field points in a different internal direction on each ray. For example, the positive spatial axes `x`, `y` and `z` give `a`, `d` and `e` respectively.

Along any one ray a [fixed internal rotation](#appendix-local-internal-axes) takes the first profile into the second. A wave travelling between rays encounters a difference. On the halfway shell two nearby points have identical mass vectors in the first field and slightly different ones in the second.

Across the entire shell those small changes cover an ordinary sphere of directions in `a`, `d` and `e`. Successive shells from the centre outwards sweep out the three-sphere once.

In the [Skyrme model of nuclei](standard_model.md#nuclei-and-atoms) the number of times the field covers the three-sphere, counted with orientation, gives the baryon number `B`. The unit mass vector also gives the [pion field](#appendix-the-pion-field) that couples to a quark.

## Bound quark states

A spatial reflection reverses the `x` axis and flips the component along `a` everywhere, changing the baryon number from `+1` to `-1`. Because the same reflection acts on every mass vector, the distance between any two tips stays unchanged however far apart the points lie.

A [comparison of quark energies](../examples/standard_model/compactified_mass/mirror_baryon_scenarios.py#L326) evaluates the levels nearest zero for all three fields across 21 radii `R` at constant rest mass `M`.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_mirror_chiral_flow-c410ef0d.png" alt="The winding and its mirror have coincident pairs of energies on the left. Read with handedness on the right, the red curve rises through zero and the blue curve falls." width="675" /></p>

*Ordinary `sa` energies on the left and chiral energies on the right for `B = 0` (grey), `B = +1` (red) and `B = -1` (blue) across 21 radii.*

On the left, the grey curves for the unwound field (`B = 0`) stay close to the gap edges. With one winding, a pair of [bound levels](https://media.numga.org/articles/compactified_mass_mirror_baryon_modes-94f50dfa.webp) reaches the middle of the gap as the radius increases. The blue circles for the mirror image fall directly on the red curves, so both fields bind the quark equally well without an [electric potential well](#appendix-two-ways-of-binding-a-fermion).

The two mirror images are distinguished by the handedness of the bound states. The ordinary energy measures the rate at which a stationary state turns in the internal plane `sa`, which a spatial reflection leaves unchanged. A [second rotation](#appendix-the-handedness-of-a-bound-state) involving the spacetime volume element reverses under reflection. Handedness records whether those two rotations turn the state in the same sense or in opposite senses.

The right panel measures the same states relative to this chiral phase, reversing the sign where the two rotations oppose each other. Because the two partners in a pair have opposite energies and opposite handedness, multiplying energy by handedness gives the same value for both and their curves coincide. As the radius increases, the red curve rises through zero and its blue mirror image falls through zero, crossing near `M * R` of 1.86 for this profile.

## Conclusion

The length of the mass vector determines the free particle spectrum. As a wave propagates it samples both how far the mass vector turns from point to point and which way it turns.

A change of direction alone can bind a fermion where a measurement of the local rest mass would reveal no well. Even where two mirror images have identical energy levels, the handedness of the bound states can distinguish them.

## Appendix: separating a vortex and an antivortex

A mass vector that turns once around one core and once in the opposite sense around another makes no net turn on a circuit enclosing both. As the two cores approach one another, the vortex and antivortex can therefore cancel.

Three mass fields on a periodic square share the same [pair of cores](../examples/standard_model/compactified_mass/mass_vortex.ipynb) half a period apart. The rest mass follows the same profile in all three, falling to zero at each core.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_vortex_masses-5d43228a.png" alt="Three fields with the same two cores and zero, one and two turns of the mass direction" width="403" /></p>

*Colour gives the direction in the `sa` plane, fading to grey at the two cores: fixed on the left, one turn in opposite senses around each core in the middle, and two turns on the right.*

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_vortex_levels-19c0ab0b.png" alt="Energy levels near zero for zero, one and two turns around a core" width="295" /></p>

*Stationary-state energies near zero, with outer grey lines marking the uniform-mass gap edges. With the direction fixed, the two mass dips leave the middle of the gap empty.*

With one turn eight states appear near zero, and with two turns there are sixteen; several marks coincide because each level in this representation carries eight real states.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_vortex_bound-5a3c2fdb.png" alt="Probability density of the near-zero states concentrated at the two cores for both nonzero windings" width="403" /></p>

*Brighter regions show where the near-zero states concentrate, forming two distinct peaks for one turn that [merge as the cores approach](https://media.numga.org/articles/compactified_mass_vortex_separation_modes-b9b44300.webp).*

The [energies at each separation](../examples/standard_model/compactified_mass/vortex_separation.ipynb) are calculated twice, once with a single turn around each core and once with the same mass profile pointing along `s` throughout.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_vortex_separation_levels-aeb3052b.png" alt="The dark blue levels split away from zero as the separation decreases and meet the dashed orange levels at coincidence" width="415" /></p>

*Widely separated cores sit on the right. As the separation decreases, the eight near-zero states split into two dark blue groups of opposite energy and move toward the gap edges, meeting the dashed orange fixed-direction curves at coincidence even though the central mass well is deeper than before.*

## Appendix: filling the cores

A mass vector winding in the `sa` plane can keep its full length at a vortex core by turning toward a third direction `d`. As a loop around the core shrinks to a point, the circle of directions on the sphere can contract toward either pole, `d` or `-d`.

In a [comparison of two fillings](../examples/standard_model/compactified_mass/core_filling.ipynb), a periodic square contains two vortices and two antivortices. Filling all four cores towards `d` confines the directions to one hemisphere. Filling the vortices towards `d` and the antivortices towards `-d` covers the whole sphere twice, since the change of pole compensates for the reversal of winding.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_core_filling_levels-428835dc.png" alt="Both fields retain bound levels when the cores are full. On the way to a uniform field only the configuration covering the sphere twice develops a second dip towards zero energy." width="635" /></p>

*Blue curves on the left show the levels nearest zero for the single-hemisphere filling, and red curves on the right show the double covering of the sphere. The cores fill from `0` to `1`, with dotted lines marking the minimum local rest energy; at `1` the mass equals `M` everywhere yet both fields retain bound states inside the gap.*

From 1 to 2 both fields are deformed towards a uniform mass pointing along `d`. On the left every direction can turn towards the pole while the mass stays constant. The bound levels approach the edges of the gap and the [probability density](https://media.numga.org/articles/compactified_mass_core_filling_modes-ce5ff59a.webp) spreads out. The lower panels measure the concentration of the density. A uniform distribution gives one, and a distribution confined uniformly to half the square would give two.

On the right a continuous field of directions covering the sphere twice cannot unwind this way. As the mass vectors are pulled towards `d`, the two pointing along `-d` pass through zero at 1.5. A pair of levels returns close to zero energy and the density concentrates around the two cores.

Both fields can bind a fermion at constant mass. The distinction between them lies in whether they can also unwind at constant mass.

## Appendix: the handedness of a bound state

A stationary quark state turns in the `sa` plane at a rate given by its energy, and a spatial reflection leaves that plane unchanged. Distinguishing two mirror images therefore compares this turn with a rotation whose sense reverses under reflection.

The spacetime volume element `xyzt` changes sign under a spatial reflection and squares to `-1`. Multiplying the wave function on the left by `xyzt` alone would reverse the relative sign of the derivative and mass terms, since `xyzt` anticommutes with every spacetime vector.

The internal volume element `sade` likewise anticommutes with every mass vector. Multiplying by `sade` on the right restores the relative sign. Since `sade` squares to `1`, the [combined operation](../examples/standard_model/compactified_mass/core.py#L52) on a quark wave function `psi` still squares to `-1`.

```python
ordinary = sa * psi                 # [] Even+
chiral = xyzt * psi * sade          # [] Even+
```

The two rotations commute. On the part of the wave function where the quarter turns agree the handedness is `+1`, and where they oppose one another it is `-1`. Reading the rate of rotation with respect to the chiral phase therefore gives the ordinary energy times the handedness on each part.

On a staggered grid the components compared by these rotations occupy different cells. The [calculation of the chiral energies](../examples/standard_model/compactified_mass/core.py#L159) brings them to common vertices after solving for the stationary states. On the smallest configurations the radius falls below the grid spacing and the two readings can differ appreciably in magnitude.

## Appendix: two ways of binding a fermion

An electric potential well and a change of mass direction can each bind a fermion of constant rest mass. In a [simulation of both systems](../examples/standard_model/compactified_mass/scenarios.py#L505) the wave function in each case is a superposition of two bound levels. The two levels turn at different rates, so their relative phase changes with time and the probability density moves.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_electron_to_baryon-778f6821.webp" alt="Moving surfaces of equal probability density for an electron in a potential well and a quark in a doubly wound mass field" width="604" /></p>

*Both surfaces mark a fixed probability density. On the left, colour shows wave-function components of an electron with uniform mass along `s` in an electric potential well; on the right, colour shows the local mass direction in a toroidal field of winding number two, binding a quark without an applied electric potential.*

## Appendix: local internal axes

A uniform rotation of the mass field can be absorbed into the choice of internal axes. Where the field has unit direction `mass_direction`, a rotor `frame` carries the reference vector `s` into that direction. Multiplying the wave function `psi` by the same rotor on the right puts the mass term along `s`.

```python
mass_direction = frame >> s                                # [] Vector+
(psi * mass_direction) * frame == (psi * frame) * s         # [] Odd+
```

A single choice of axes leaves spatial differences unchanged in form. When the axes vary from cell to cell, a value arriving from a vertex has to be expressed in the axes of the receiving edge.

Multiplying `psi * vertex_frame` on the right by `vertex_frame.reverse() * edge_frame` gives `psi * edge_frame` in those axes. Aligning the mass at each location puts the relative rotation into the [transport between locations](discrete_geometric_waves.md#rotors-on-the-edges). This change of internal axes acts on the right, whereas the electromagnetic phase in the [electron equation](phase_and_rotation.md#an-internal-phase-plane) acts on the left.

## Appendix: the pion field

In a chiral model of a quark, the pion field acts on two parts of the wave function with opposite senses of rotation. The mass term contains both actions.

The product of the reference direction `s` and the unit vector `mass_direction` gives the pion rotor. Reversing the product gives its inverse, so the mass direction can be written in two ways.

```python
pion_rotor = s * mass_direction                          # [] Even+
mass_direction == s * pion_rotor                         # [] Vector+
mass_direction == pion_rotor.reverse() * s               # [] Vector+
```

Each basis blade in the even wave function `quark` has an even number of factors in total. A blade with an odd number of spacetime factors therefore has an odd number of internal factors as well.

Factoring out `s` on the right puts the part of odd spacetime grade in the form `odd * s`. This is always possible since `s * s == 1`. Writing the part of even spacetime grade as `even` gives the two actions directly.

```python
quark = even + odd * s                                                          # [] Even+
quark * mass_direction == even * pion_rotor.reverse() * s + odd * pion_rotor    # [] Odd+
```

The term that acquires a factor `s` takes the reverse rotation, while the term that loses it takes the forward rotation.

## Companion documents

- [Discrete geometric waves](discrete_geometric_waves.md): explicit staggered leapfrog stepping for first-order wave equations, edge rotors and compact mass directions.
- [Phase and rotation](phase_and_rotation.md): separating electromagnetic phase from rest oscillation, spatial spin and electric–magnetic duality.
- [The Standard Model](standard_model.md): electromagnetism, weak forces, colour charge and chiral nuclei in one fourteen-dimensional real algebra.
- [Coframe gravity](coframe_gravity.md): general relativity via a linear coframe and Cartan connection, including a dynamical compact spatial circle.
