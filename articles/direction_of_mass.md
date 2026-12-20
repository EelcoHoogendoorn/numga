# The direction of mass

This document examines a model in which the rest mass of a fermion is the length of a vector in an internal space. For a free particle, the relation between energy and momentum depends only on that length and ignores the vector's direction. Varying that direction across space can bind the particle even when its rest mass stays constant everywhere. Such binding also occurs in direction fields that can unwind continuously at fixed length.

## Rest mass and the energy gap

The energy of a free relativistic particle satisfies `energy ** 2 == momentum ** 2 + mass ** 2` in units where the speed of light and the reduced Planck constant are both one. The negative and positive branches of this dispersion relation leave a gap between the negative and positive rest energies.

Lowering the rest mass inside a region of space narrows the gap there. A wave with enough energy to propagate inside this mass well [[chapter](discrete_geometric_waves.md#compact-directions)] can still fall inside the gap outside it, so the wave decays into the surrounding space. A local widening of a compact circle [[chapter](coframe_gravity.md#appendix-a-compact-fourth-spatial-dimension)], for example, lowers the rest frequency of a wave travelling around it and traps states in the wider region.

In real geometric algebra, the wave function `psi` of a fermion can be modelled as an even multivector. Its spacetime derivative is odd, so right multiplication by an internal vector `mass_field` supplies a mass term of the matching odd parity.

```python
spacetime_gradient * psi + psi * mass_field == 0   # [] Odd+
```

The mass vector lies in a Euclidean internal space orthogonal to spacetime. In the six-dimensional electron model [[chapter](phase_and_rotation.md#an-internal-phase-plane)], for instance, two internal directions `s` and `a` carry a uniform mass field `mass * s`.

For a uniform field, the spacetime derivative commutes with right multiplication by the mass vector. Applying the derivative twice therefore gives `psi * mass_field * mass_field`, where the vector squares to the squared rest mass and its direction drops out of the dispersion relation.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_relation-1ad9164f.png" alt="Five sets of energy measurements coincide on one relativistic dispersion curve" width="335" /></p>

*Blue points show calculated energies [[notebook](../examples/standard_model/compactified_mass/compactified_mass.ipynb)] with the internal space extended to four dimensions, pointing the mass vector along `s`, `a`, `d`, `e` and their diagonal in turn. At each momentum all five energies coincide on the positive branch shown in grey.*

## Neighbouring mass vectors

When the mass field varies across space, the order of differentiation and mass multiplication matters. On a staggered grid [[chapter](discrete_geometric_waves.md#values-on-spatial-cells)], for example, a spatial difference carries values between neighbouring cells of opposite parity, such as from vertices to edges. The mass term acts in place on each cell with opposite signs on even and odd cells.

With no applied potential, the Hamiltonian adds the mass term to a kinetic term built from the spatial derivative. Applying the Hamiltonian twice to a stationary state multiplies the state by its squared energy, producing four terms. Two of those terms apply the kinetic operator and the mass term in opposite orders.

In one order the mass term acts at the vertex before the spatial difference, and in the other it acts at the edge afterwards. Because cell parity gives those two mass actions opposite signs, the two mixed terms subtract and leave a contribution proportional to the difference between neighbouring mass vectors. Even at constant length, a change of direction produces a nonzero difference.

At constant rest mass, squaring the mass term adds `mass ** 2` to the squared energy everywhere. Since squaring the kinetic term gives a nonnegative contribution, only the mixed terms from neighbouring mass differences can bring an energy level inside the gap. Aligning the mass vector onto one fixed direction at every cell does not remove that effect, because the change of local internal axes shifts the relative rotation between neighbours into the transport across edges [[appendix](#appendix-local-internal-axes)].

## Winding and folding

Knowing that differences between neighbouring mass vectors can lower the energy does not yet tell whether their lengths alone decide the spectrum. A vector turning in a plane can make a full turn around a core, or it can go halfway round and retrace its path, turning through the same angle at every step in both cases.

Three mass fields on a periodic square [[notebook](../examples/standard_model/compactified_mass/winding_vs_folding.ipynb)] test this directly. Colour shows the direction of the vector in the `sa` plane and fades to grey at four cores where the rest mass vanishes.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_winding_vs_folded_masses-3da32b55.png" alt="The same four cores with the mass direction fixed, folded and winding" width="540" /></p>

*On the right, a circuit around any core takes the mass vector once around the colour wheel. In the middle, replacing the `a` component by its absolute value folds the colour wheel in half so a circuit goes halfway round and back. On the left, the vector points along `s` everywhere it has a direction.*

All three fields agree on the rest mass at every point. Moreover, the folded and winding fields agree on the length of every difference between neighbouring mass vectors across the grid.

The creases of the fold run along rows of vertices where the `a` component vanishes. Every pair of neighbouring cells compared by the spatial derivative lies on one side of a crease or touches it, so folding either leaves both vectors alone or reflects them together. The distance between their tips therefore stays unchanged across every link.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_winding_vs_folded_levels-f1e8f516.png" alt="Energy levels approach zero in the folded field and reach the middle of the gap in the winding field" width="335" /></p>

*Energy levels nearest zero for the fixed, folded and winding fields, with outer grey lines marking the uniform-mass gap edges at `±0.5`.*

With the direction fixed, the nearest levels sit near `±0.3`, and in the folded field they move inward to about `±0.2`. With a full turn around each core, sixteen states in this staggered representation cluster within `0.005` of zero, with their probability density concentrated at the four cores.

The spectrum therefore distinguishes a full turn from two half turns in opposite senses even when every pointwise mass and every neighbouring difference length matches. How closely those bound levels approach zero also depends on the distance between cores of opposite winding [[appendix](#appendix-separating-a-vortex-and-an-antivortex)].

## Binding at constant mass

All three planar fields still dip to zero mass at their cores. Keeping the rest mass at full strength inside a loop with one winding requires room for the mass vector to turn out of the plane.

On a closed loop, a vector confined to the `sa` plane makes an integer number of turns. As the loop shrinks continuously, that integer cannot jump while the direction remains defined everywhere. Because a loop shrunk to a point has zero turns, any continuous field confined to that plane with nonzero winding must vanish somewhere inside the loop.

Adding a third internal direction `d` turns the circle of planar directions into the equator of an ordinary sphere. As a spatial loop shrinks toward a vortex core, the circle of mass directions can contract toward either pole, `d` or `-d`, keeping the rest mass equal to `M` everywhere.

A two-stage calculation on a periodic square with two vortices and two antivortices compares two ways of filling those four cores [[notebook](../examples/standard_model/compactified_mass/core_filling.ipynb)]. Filling all four cores toward `d` confines every direction to one hemisphere of the sphere. Filling the two vortices toward `d` and the two antivortices toward `-d` covers the entire sphere twice, because switching poles compensates for reversing the planar winding.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_core_filling_levels-428835dc.png" alt="Both fields retain bound levels when the cores are full. On the way to a uniform field only the configuration covering the sphere twice develops a second dip towards zero energy." width="635" /></p>

*Blue curves on the left show the levels nearest zero for the single-hemisphere filling, and red curves on the right show the double covering of the sphere. From `0` to `1` the cores fill while dotted lines mark the minimum local rest energy; at `1` the mass equals `M` everywhere yet both fields retain bound states inside the gap. From `1` to `2` both fields are deformed toward a uniform mass along `d`, with lower panels measuring how strongly the bound probability density concentrates.*

At the end of the filling stage (`1`), both fields have constant rest mass `M` on every cell and both still hold bound levels inside the gap. The two fillings separate during the second stage (`1` to `2`), when each field is deformed toward a uniform mass pointing along `d`.

On the left, every direction in the single-hemisphere field rotates continuously toward the pole while the rest mass stays constant at `M`. Its bound levels drift out to the uniform bulk gap edge and the probability density spreads evenly across the square. In the lower panels, a uniform distribution gives a concentration value of one.

On the right, a continuous field covering the sphere twice cannot unwind onto a single direction while keeping its length fixed. Pulling its vectors toward `d` forces the two cores pointing along `-d` back through zero mass at `1.5`. During that deformation, a pair of bound levels dips close to zero near `1.35` before separating again, while the mean density concentration rises to a second peak near `1.55` around those two cores.

Both configurations therefore bind a fermion at constant rest mass without a mass well. What separates the two fillings is whether the direction field can unwind continuously at constant mass within those three internal directions.

Extending the internal space to four dimensions (`s`, `a`, `d`, `e`) places the tip of a unit mass vector on a three-sphere. A mass field in three spatial dimensions can then cover that three-sphere once while maintaining full rest mass everywhere.

Two three-dimensional quark mass fields [[code](../examples/standard_model/compactified_mass/scenarios.py#L114)] compare an unwound and a singly wound profile. Both fields point along `-s` at the centre, turn smoothly with radius, and approach `s` far away, following the same radial angle along every ray.

Halfway through the turn, the unwound field points along `e` on every ray. The wound field points in a different internal direction on each ray, mapping the positive spatial axes `x`, `y` and `z` to `a`, `d` and `e` respectively. Along any single ray, a fixed internal rotation carries the first field into the second [[appendix](#appendix-local-internal-axes)], yet a wave moving between rays encounters a change of direction across every spherical shell.

Across the halfway shell, those directions cover an ordinary sphere in `a`, `d` and `e`. Moving outward from the centre sweeps through successive shells to cover the entire three-sphere once. In the Skyrme model of nuclei [[chapter](standard_model.md#nuclei-and-atoms)], this unit mass vector represents the pion field, and the oriented number of times it covers the three-sphere defines the baryon number `B`.

In this real algebra, a single right multiplication by `mass_direction` already carries that pion coupling. Because the wave function `quark` is even overall, its parts of even and odd spacetime grade carry even and odd internal grades respectively. Right multiplication by `mass_direction` acts on those two spacetime parities with opposite pion rotations, rotating one forward and the other in reverse [[appendix](#appendix-the-pion-field)].

## Bound quark states

Three constant-mass backgrounds in four internal directions compare how winding and spatial reflection act on a first-quantized quark wave with no electric potential, independently of a fourteen-dimensional fermion generation. All three share the same radial turn from `-s` at the centre to `s` far away: an unwound field (`B = 0`) turning through `e` on every ray, a singly wound field (`B = +1`) covering the three-sphere once across spherical shells, and its mirror image (`B = -1`). Reflecting the spatial coordinate `x` reverses the `a` component of the wound profile at every point while leaving the internal basis directions fixed, producing the `B = -1` winding.

Because that reflection flips one component uniformly across space, it preserves the distance between any two mass vector tips regardless of how far apart their points lie. A spectrum sweep [[code](../examples/standard_model/compactified_mass/mirror_baryon_scenarios.py#L326)] evaluates the quark energy levels nearest zero for all three constant-mass fields across 21 profile radii `R` at fixed rest mass `M`.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_mirror_chiral_flow-c410ef0d.png" alt="The winding and its mirror have coincident pairs of energies on the left. Read with handedness on the right, the red curve rises through zero and the blue curve falls." width="675" /></p>

*Ordinary `sa` energies on the left and chiral energies on the right for `B = 0` (grey), `B = +1` (red) and `B = -1` (blue) across 21 radii at constant rest mass `M`.*

On the left, the grey curves for the unwound field (`B = 0`) remain near the gap edges across all 21 radii. For the singly wound field (`B = +1`), a pair of bound quark levels enters the gap, reaches zero near `M * R` of `1.86`, and separates again at larger radii. The blue circles for the mirror winding (`B = -1`) lie directly on top of the red curves, so ordinary energy levels alone do not distinguish the two mirror windings. Both bind the quark at constant rest mass without an electric potential well [[appendix](#appendix-two-ways-of-binding-a-fermion)].

The bound states themselves still retain the mirror distinction through their handedness. In this equation, ordinary energy measures the rate at which a stationary state turns under left multiplication by the internal plane `sa`, which a spatial reflection leaves fixed because it acts only on spacetime. A second commuting rotation combining the spacetime volume element `xyzt` on the left with the internal volume element `sade` on the right reverses its sense under spatial reflection [[appendix](#appendix-the-handedness-of-a-bound-state)].

Handedness records whether those two phase rotations turn a state in the same sense (`+1`) or in opposite senses (`-1`). This readout of the stationary state stays distinct from the pion mass coupling itself. On a definite-handedness state, measuring the phase rate relative to this chiral rotation multiplies ordinary energy by `+1` or `-1`.

In each mirror-wound configuration, the two partner states near zero carry opposite ordinary energies and opposite handedness, so reading them relative to the chiral phase gives one shared curve for the pair once the profile is resolved on the grid. On the right panel, the red curve for `B = +1` rises through zero and the blue curve for `B = -1` falls through zero as the radius grows, crossing near `M * R` of `1.86` for this radial profile.

## Conclusion

The length of a mass vector fixes the free dispersion relation, yet its direction across space carries physical information that free propagation never reveals. Because spatial variation enters the squared Hamiltonian through differences between neighbouring mass vectors, a varying direction alone can bind a fermion even when the rest mass stays constant everywhere.

Constant-mass binding does not require a topological obstruction to unwinding, since a direction field can bind states at full rest mass even when it can unwind continuously at fixed length. Bound states can also preserve geometric distinctions invisible in their ordinary energy levels, separating a winding from its mirror image through handedness.

Expressing mass as an internal vector makes both mechanisms direct in the algebra. One right multiplication supplies opposite pion rotations to the even and odd spacetime grades. Comparing left `sa` phase with the volume-element chiral rotation then reads the handedness directly from the same stationary states.

## Companion documents

- [Phase and rotation](phase_and_rotation.md): separating electromagnetic phase from rest oscillation, spatial spin and electric–magnetic duality.
- [The Standard Model](standard_model.md): electromagnetism, weak forces, colour charge and chiral nuclei in one fourteen-dimensional real algebra.
- [Matter waves and gauge fields](matter_waves_and_gauge_fields.md): coupled two-way numerical evolution of matter waves and gauge fields, electromagnetic self-interaction and stimulated emission.
- [Discrete geometric waves](discrete_geometric_waves.md): explicit staggered leapfrog stepping for first-order wave equations, with edge rotors and compact mass directions.
- [Coframe gravity](coframe_gravity.md): general relativity via a linear coframe and Cartan connection, including a dynamical compact spatial circle.

## Appendix: separating a vortex and an antivortex

A mass vector that turns once around one core and once in the opposite sense around another makes no net turn on a circuit enclosing both. As the two cores approach one another, the vortex and antivortex can therefore cancel.

Three mass fields on a periodic square share the same pair of cores half a period apart [[notebook](../examples/standard_model/compactified_mass/mass_vortex.ipynb)]. The rest mass follows the same profile in all three fields, falling to zero at each core.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_vortex_masses-5d43228a.png" alt="Three fields with the same two cores and zero, one and two turns of the mass direction" width="403" /></p>

*Colour gives the direction in the `sa` plane, fading to grey at the two cores: fixed on the left, one turn in opposite senses around each core in the middle, and two turns on the right.*

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_vortex_levels-19c0ab0b.png" alt="Energy levels near zero for zero, one and two turns around a core" width="295" /></p>

*Stationary-state energies near zero, with outer grey lines marking the uniform-mass gap edges. With the direction fixed, the two mass dips leave the middle of the gap empty.*

With one turn around each core, eight states appear near zero in this representation, and with two turns there are sixteen. Several marks coincide because each level carries eight real states.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_vortex_bound-5a3c2fdb.png" alt="Probability density of the near-zero states concentrated at the two cores for both nonzero windings" width="403" /></p>

*Brighter regions show where the near-zero states concentrate at the fixed half-period separation: empty with no winding on the left, two tight peaks at the cores for one turn in the middle, and two broader peaks at the same cores for two turns on the right.*

To track how the pair cancels, the energies at each separation [[notebook](../examples/standard_model/compactified_mass/vortex_separation.ipynb)] are calculated twice, once with a single turn around each core and once with the same mass profile pointing along `s` throughout.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_vortex_separation_levels-aeb3052b.png" alt="The dark blue levels split away from zero as the separation decreases and meet the dashed orange levels at coincidence" width="415" /></p>

*Widely separated cores sit on the right. As the separation decreases, the eight near-zero states split into two dark blue groups of opposite energy and move toward the gap edges, meeting the dashed orange fixed-direction curves at coincidence even though the central mass well is wider than before.*

## Appendix: the handedness of a bound state

A stationary quark state turns in the `sa` plane under left multiplication at a rate given by its energy, and a spatial reflection leaves that plane unchanged. Distinguishing two mirror windings therefore compares this turn with a commuting rotation whose sense reverses under spatial reflection.

The spacetime volume element `xyzt` changes sign under a spatial reflection and squares to `-1`. Multiplying the wave function on the left by `xyzt` alone would reverse the relative sign of the spacetime derivative and mass terms, because `xyzt` anticommutes with every spacetime vector.

The internal volume element `sade` likewise anticommutes with every internal mass vector, so multiplying by `sade` on the right restores the relative sign. Because `sade` squares to `+1`, the combined operation [[code](../examples/standard_model/compactified_mass/core.py#L52)] on a quark wave function `psi` still squares to `-1`.

```python
ordinary = sa * psi                 # [] Even+
chiral = xyzt * psi * sade          # [] Even+
```

The two quarter-turns commute, so on the part of the wave function where they agree the handedness is `+1`, and where they oppose one another it is `-1`. Reading the rate of rotation with respect to `chiral` therefore gives the ordinary energy times the handedness on each part.

On a staggered grid, the components compared by these rotations occupy different cell grades. Computing the chiral energies [[code](../examples/standard_model/compactified_mass/core.py#L159)] colocates those components onto common vertices after solving for the stationary states and forms their handedness overlap matrix. On well-resolved profiles that numerical readout tracks the exact sign rule closely, whereas on the smallest configurations the profile radius falls below the grid spacing and the ordinary and chiral magnitudes can differ appreciably.

## Appendix: two ways of binding a fermion

An electric potential well and a spatially varying mass direction can each bind a fermion of constant rest mass. In a three-dimensional simulation of both systems [[code](../examples/standard_model/compactified_mass/scenarios.py#L505)], each wave function is prepared as a superposition of two bound levels. Because the two levels turn at different rates, their relative phase advances in time and the probability density moves.

<p align="center"><img src="https://media.numga.org/articles/compactified_mass_electron_to_baryon-778f6821.webp" alt="Moving surfaces of equal probability density for an electron in a potential well and a quark in a doubly wound mass field" width="604" /></p>

*Both surfaces mark a fixed probability density. On the left, colour shows wave-function components of an electron with uniform mass along `s` in an electric potential well with an axial magnetic potential; on the right, colour shows the local mass direction in a toroidal field of winding number two, binding a quark without an applied electric potential.*

## Appendix: local internal axes

A uniform rotation of the mass field can be absorbed into a choice of internal axes. Where the field has unit direction `mass_direction`, a rotor `frame` carries the reference vector `s` into that direction by conjugation. Multiplying the wave function `psi` by `frame` on the right then moves the mass term back along `s`.

```python
mass_direction = frame >> s                                # [] Vector+
(psi * mass_direction) * frame == (psi * frame) * s         # [] Odd+
```

A single global choice of axes leaves spatial differences unchanged in form. When the axes vary from cell to cell, a value transported from a vertex to a neighbouring edge must be expressed in the axes of the receiving edge.

Multiplying `psi * vertex_frame` on the right by `vertex_frame.reverse() * edge_frame` yields `psi * edge_frame` in the edge's axes. Aligning the mass vector onto `s` at every cell therefore moves the relative rotation between neighbours into the transport across edges [[chapter](discrete_geometric_waves.md#rotors-on-the-edges)]. This local change of internal axes acts on the right, remaining distinct from the electromagnetic connection acting on the left [[chapter](phase_and_rotation.md#an-internal-phase-plane)].

## Appendix: the pion field

In a chiral quark model, the pion field rotates the two spacetime parities of a quark wave function in opposite senses. Right multiplication by the unit mass direction `mass_direction` already contains both rotations, independently of local axis alignment [[appendix](#appendix-local-internal-axes)].

The geometric product of the reference vector `s` and the unit vector `mass_direction` defines the even pion rotor `pion_rotor`. Reversing that product gives its inverse, so `mass_direction` can be factored in two equivalent ways.

```python
pion_rotor = s * mass_direction                          # [] Even+
mass_direction == s * pion_rotor                         # [] Vector+
mass_direction == pion_rotor.reverse() * s               # [] Vector+
```

Every basis blade in the even wave function `quark` has an even total number of basis factors. A blade with an odd number of spacetime factors therefore carries an odd number of internal factors as well.

Because `s * s == 1`, factoring `s` out on the right writes the spacetime-odd part as `odd * s`, while the spacetime-even part `even` has even internal grade. Multiplying `quark` on the right by `mass_direction` then separates both actions directly.

```python
quark = even + odd * s                                                          # [] Even+
quark * mass_direction == even * pion_rotor.reverse() * s + odd * pion_rotor    # [] Odd+
```

The term that gains a factor of `s` receives the reversed pion rotation, whereas the term that loses `s` receives the forward pion rotation.

## Related work

Formulating the Dirac equation in real spacetime algebra with right multiplication by a fixed vector for mass and a fixed plane for phase was developed by Hestenes [[reference](#ref-1)]. Extending the internal space orthogonal to spacetime allows the mass vector to vary in direction while keeping the wave function real.

Representing lattice fermions across all cell grades of a complex parallels the Dirac–Kähler lattice equations studied by Becher and Joos, Rabin, and Catterall, Laiho and Unmuth-Yockey [[reference](#ref-2)].

Modelling baryons as topological windings of a three-sphere pion field was introduced by Skyrme [[reference](#ref-3)]. Binding valence quarks to a hedgehog chiral soliton background in the chiral sigma model was studied by Kahana, Ripka and Soni [[reference](#ref-4)].

Fermion modes localized where a mass term changes sign along an extra dimension appear in domain-wall lattice fermion constructions, as introduced by Kaplan [[reference](#ref-5)].

## References

1. <a id="ref-1"></a>[*Real Spinor Fields*](https://davidhestenes.net/geocalc/pdf/RealSpinorFields.pdf) (David Hestenes, *Journal of Mathematical Physics*, Vol. 8, pp. 798–808, 1967), [*Observables, Operators, and Complex Numbers in the Dirac Theory*](https://davidhestenes.net/geocalc/pdf/Observ-opers.pdf) (David Hestenes, *Journal of Mathematical Physics*, Vol. 16, pp. 556–572, 1975), and [*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, Vol. 71, pp. 691–714, 2003).
2. <a id="ref-2"></a>[*The Dirac–Kähler equation and fermions on the lattice*](https://doi.org/10.1007/BF01614426) (P. Becher and H. Joos, *Zeitschrift für Physik C*, Vol. 15, pp. 343–365, 1982), [*Homology theory of lattice fermion doubling*](https://doi.org/10.1016/0550-3213(82)90434-5) (Jeffrey M. Rabin, *Nuclear Physics B*, Vol. 201, pp. 315–332, 1982), and [*Kähler-Dirac fermions on Euclidean dynamical triangulations*](https://arxiv.org/pdf/1810.10626) (Simon Catterall, Jack Laiho, and Judah Unmuth-Yockey, *Physical Review D*, Vol. 98, 114503, 2018; `arXiv:1810.10626`).
3. <a id="ref-3"></a>[*A Non-Linear Field Theory*](https://doi.org/10.1098/rspa.1961.0018) (T. H. R. Skyrme, *Proceedings of the Royal Society of London A*, Vol. 260, pp. 127–138, 1961) and [*A unified field theory of mesons and baryons*](https://doi.org/10.1016/0029-5582(62)90775-7) (T. H. R. Skyrme, *Nuclear Physics*, Vol. 31, pp. 556–569, 1962).
4. <a id="ref-4"></a>[*Soliton with valence quarks in the chiral invariant σ-model*](https://doi.org/10.1016/0375-9474(84)90306-3) (Sidney Kahana, Georges Ripka, and Vikram Soni, *Nuclear Physics A*, Vol. 415, pp. 351–364, 1984).
5. <a id="ref-5"></a>[*A Method for Simulating Chiral Fermions on the Lattice*](https://arxiv.org/pdf/hep-lat/9206013) (David B. Kaplan, *Physics Letters B*, Vol. 288, pp. 342–347, 1992; `hep-lat/9206013`).
