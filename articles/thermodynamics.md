# Geometry and quantities

Geometric algebra can describe space, time and motion, and exterior algebra can describe the state spaces of thermodynamics. This document explores what happens when those two descriptions are joined into one algebra.

That algebra represents how a material's variables couple to one another, both in equilibrium and in transport. Maxwell's relations in equilibrium and Onsager's reciprocal relations in transport take the same form, and in transport by mobile carriers the construction carries spatial mobility symmetry into Onsager's relations.

## Introduction

Extending an algebra with an extra basis direction can unify what were separate descriptions. Extending the algebra of space with a time direction gives spacetime, where the electric and magnetic fields can be modelled together as a single bivector. Extending it with a degenerate projective direction represents Euclidean geometry homogeneously, so rotation and translation can be modelled as one rigid motion and one inertia relates its rate to its momentum. Extending the algebra once more with a degenerate direction for entropy is a step of the same kind.

Each extension allows separate elements to be modelled as one, and laws that carry separate names to be written as one statement:

| The spatial algebra is extended with | Elements that can be modelled as one | Laws that can be written as one |
| --- | --- | --- |
| time | the electric and the magnetic field, as one bivector | Gauss, Faraday, Ampère and Maxwell, as one equation |
| a projective dimension | a rotation and a translation, as one motion | Newton, Euler and Steiner, as one equation of motion with one inertia |
| thermodynamic quantities | the electric field and the slopes of temperature, pressure and chemical potential, as one bivector | Ohm, Fourier, Fick and Darcy, with Seebeck, Peltier and the other effects between them, as one map |

In spacetime, the electromagnetic field (F) is a bivector, the fall of the potential (A), minus the gradient wedged with it, and it acts on charge. A moving charge is a current, its velocity joined with its charge, and the field does work on the current at the rate given by their pairing, the power that heats a resistor, as in moving charges [[notebook](../examples/electromagnetism/moving_charge/moving_charge.ipynb)] or an eddy brake [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)]:

```python
field = -gradient ^ potential   # [] Bivector+
current = velocity & charge     # [] Antibivector-
power = field & current         # [] Scalar+
```

Thermodynamics already pairs temperature with entropy as electromagnetism pairs the electric potential with charge. Adding entropy to a material takes heat in proportion to its temperature, just as adding charge takes work in proportion to the electric potential, and temperature is therefore called the potential conjugate to entropy. A model with a direction for entropy places the temperature in the potentials along that direction, beside the electromagnetic potential. The term ***drive*** here means the fall of these potentials, formed as the field above is: one element that holds both the electromagnetic field and the fall of temperature across space.

A thermocouple is a material in which the two parts of this drive act together. A temperature difference across the junction of two metals drives an electric current through it, and an electric current through the junction carries heat, because the electrons that carry the current hold entropy as well as charge.

The term ***carrier*** here means anything that moves through a material and carries something along with it, such as an electron in a metal or a small piece of a flowing fluid. The term ***parcel*** here means a carrier's contents, modelled as a single element of the algebra, here the sum of its charge and its entropy. Because the parcel holds everything at once, the carrier's velocity joined with its parcel is the flux of all of it together, charge and entropy alike, and the drive does work on that flux at the rate given by their pairing, as in a thermocouple [[notebook](../examples/thermodynamics/thermocouple/thermocouple.ipynb)] or magnetotransport [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)]:

```python
drive = -gradient ^ potentials   # [] Bivector+
flux = velocity & parcel         # [] Antibivector-
power = drive & flux             # [] Scalar+
```

The same kind of coupling occurs in equilibrium. A rubber band warms when it is stretched, and it pulls harder when it is warmed. In continuum mechanics, the forces on a material's points do work on their displacements. With entropy in the algebra, the band's temperature joins its forces in one element, its potentials, and a stretch together with a change of entropy is one change of its state. Their pairing is the work done on the band, heat included [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)]:

```python
work = potentials & change   # [] Scalar+
```

In both materials a change of one variable causes a response in another, and the coupling runs both ways: the thermocouple's temperature difference drives a current and its current carries heat, and the band's stretch warms it while its warmth makes it pull harder. In each pair, the sizes of the two effects are tied to each other, partly by the algebra and partly by what the material is.

## Equilibrium

A rubber band [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)] warms when stretched at fixed entropy and pulls harder when heated at fixed length. Both effects follow from the way the band stores energy.

The positions of the points of the band and its entropy together specify its state. The forces required to hold those points in place and the temperature are the conjugate potentials. The state is intrinsic [[chapter](orientation.md)] and the potentials extrinsic [[chapter](complementarity.md#claims)]. Their regressive pairing `potentials & change` [[chapter](regressive_product.md)] gives the change in energy without requiring a metric that compares entropy with length.

Differentiating the energy with respect to the state gives the potentials. A second derivative gives the change of potentials caused by a change of state. The term ***material map*** here means this linear response, which in mechanics alone is the stiffness.

Since the material map is the second derivative of a single smooth energy, exchanging the order of the two variations leaves the result unchanged. In the algebra the map equals its adjugate [[chapter](adjugate.md)].

```python
material == material.adjugate()   # [] Vector+ <- Antivector-
```

For a uniform band the change of pull and the change of temperature each have two contributions. Each column gives the response per unit change in one state variable with the other fixed.

| | a stretch | added entropy |
| --- | --- | --- |
| **change of pull** | Hooke's stiffness | pulls harder when warmed |
| **change of temperature** | warms when stretched | temperature over heat capacity |

The two off-diagonal entries are equal, so the change in pull per unit entropy at fixed length equals the change in temperature per unit length at fixed entropy. This equality is one of Maxwell's relations.

<p align="center"><a href="../examples/thermodynamics/rubber_band/rubber_band.ipynb"><img src="../plots/rubber_band_lamp_and_pull.gif" alt="Two hanging rubber bands side by side: the left band warms under a lamp, contracts and lifts its weight; the right band warms slightly when pulled down and cools when released" width="300" /></a></p>

*The two rubber bands [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)] are coloured by temperature. On the left a lamp heats the band, which contracts and lifts the weight. On the right a stretch at fixed entropy warms the unlit band. Releasing it cools the band again.*

The same symmetry applies when the state combines several grades. In a paramagnetic salt [[notebook](../examples/thermodynamics/paramagnetic_salt/paramagnetic_salt.ipynb)], magnetization is an intrinsic patch in a spin plane, while entropy is the dual of its basis vector. Their potentials are the magnetic field and the temperature.

Magnetizing the isolated salt warms it and removing the field cools it. Inverting the mixed-grade material map gives the changes in magnetization and entropy for prescribed changes in field and temperature.

## Transport

In a thermocouple [[notebook](../examples/thermodynamics/thermocouple/thermocouple.ipynb)] the two effects are linked through the motion of the carriers. An electric field acts on an electron's charge and a temperature gradient acts on its entropy. Whichever sets the electron in motion, both charge and entropy travel with it.

In fluid dynamics advection is the transport of a quantity by a moving fluid. The term ***advection*** here means the map from a carrier's velocity to its flux, formed by joining the velocity with the parcel. Its adjugate takes the drive back to the force on the carrier while preserving the power.

```python
# Spatial, the type of a velocity through space, is the identity map on such velocities.
advection = Spatial & parcel                      # [] Antibivector- <- Antivector-
force = advection.adjugate()(drive)               # [] Vector+
drive & advection(velocity) == force & velocity   # [] Scalar+
```

The equality of the two expressions for power uses no metric. The material's mobility maps force to velocity and introduces the spatial metric. Composing the three maps gives the response from drive to flux.

```python
response = advection(mobility(advection.adjugate()))   # [] Antibivector- <- Bivector+
flux = response(drive)                                 # [] Antibivector-
dissipation = drive & flux                             # [] Scalar+
```

Because the dissipation equals `force & mobility(force)`, a positive mobility guarantees nonnegative dissipation. Conversely, nonnegative dissipation across all drives constrains the mobility precisely on the forces those drives can exert on the carrier [[lean](../lean/Transport.lean)]. A drive whose electric and thermal forces cancel produces zero force and therefore no drift of that carrier.

Taking the adjugate of the response leaves advection and its adjugate in place, replacing only the mobility by its adjugate. For a symmetric mobility this gives `response == response.adjugate()`, equating the entropy flux per unit electric drive with the charge flux per unit thermal drive along the same direction. Symmetries of this kind are Onsager's reciprocal relations.

For a single kind of carrier in an open circuit, the electric force balances the thermal force. The voltage per unit temperature difference, the Seebeck coefficient, is then the entropy carried per unit charge.

Multiplying the transported entropy by the absolute temperature gives the heat carried by the current, whose ratio to charge is the Peltier coefficient. At zero magnetic field the Peltier coefficient equals the absolute temperature times the Seebeck coefficient, which is Kelvin's relation.

## Quantities and the joined algebra

### The quantity sector and parcels

An extensive variable such as mass, volume or the amount of a chemical species can be represented by its own basis vector of zero square. Its potential contributes to the drive, and each carrier's share of the variable contributes to the parcel.

The term ***quantities*** here means these added variables. The ***geometric sector*** contains the basis vectors of space, time and the projective dimension, whereas the ***quantity sector*** contains the basis vectors added for the quantities.

A planar model, for example, combines geometric basis vectors `x+ y+ t- w0` with quantity basis vectors `v0 m0 s0 n0` for volume, mass, entropy and a chemical species. The sign following each letter indicates the square of the basis vector. Charge already has a direction in the geometric sector, along time. The units of volume[^volume] and entropy are the duals of their basis vectors.

```python
time = -t.dual()        # [] Antivector-
volume = v.dual()       # [] Antivector-
entropy = s.dual()      # [] Antivector-
```

A parcel is a sum of these units weighted by the amounts carried. The regressive product [[chapter](regressive_product.md)] reads the component along `time` as readily as those along the null directions.[^current-worldsheet] For a piece of material represented by `place + parcel`, w reads the projective weight of the place. The entropy is `s & parcel` and the density is `(m & parcel) / (v & parcel)`.

Two distinct classifications coincide for the state variables and their potentials. Doubling a system doubles its extensive amounts and leaves its intensive potentials unchanged. Orientation [[chapter](orientation.md)] describes how each transforms under reflection. The amounts travel with the material as intrinsic elements, while the potentials measure the energy per unit amount as extrinsic elements.

Other quantities separate the two classifications. Doubling a system doubles the total power `drive & flux`, yet power is an extrinsic scalar unchanged by a mirror. The parcel of a single electron stays the same when the system doubles, yet it is intrinsic.

### Equilibrium state spaces and reactions

Within the quantity sector all basis vectors are null and mutually orthogonal. Their geometric product therefore reduces to the outer product. The resulting exterior algebra already describes equilibrium states in the absence of spatial geometry.

For example, the heat capacity of a gas depends on whether it is held at fixed volume or fixed pressure. In the entropy and volume plane `s0 v0`, either constraint [[notebook](../examples/thermodynamics/state_space/state_space.ipynb)] restricts the allowed changes of state by `constraint & step == 0`. At fixed volume the constraint reads the volume change, whereas at fixed pressure it reads the pressure change given by the equation of state.

A heat cycle [[notebook](../examples/thermodynamics/heat_cycles/heat_cycles.ipynb)] encloses an oriented patch in the same plane. The bivectors `temperature_slope ^ s` and `pressure_slope ^ v` measure the net heat absorbed and work done around its boundary. Temperature and minus pressure are derivatives of one internal energy, so the two bivectors coincide. The net heat absorbed equals the net work done by the gas.

Allowing the state and its potentials to vary independently gives a symplectic description [[chapter](complementarity.md#state-changes-and-conjugate-potentials)] of the same reciprocity. For two variations, each change of potential measures the other change of state. The difference of the readings, `(potential_b & state_a) - (potential_a & state_b)`, is the symplectic two-form.

On the equilibrium surface each change of potential follows from its change of state through the material map. The difference therefore vanishes precisely when `material == material.adjugate()`. The average of the two readings[^symmetric-affine] then gives `material(state_a) & state_b`.

Stability imposes a further condition, requiring a convex energy to give a nonnegative result when the same variation enters both arguments. In the entropy representation the negative entropy Hessian gives a fluctuation cost `metric(variation) & variation`. In a model of a liquid–gas transition [[notebook](../examples/thermodynamics/ruppeiner/ruppeiner.ipynb)] the scalar curvature of this metric diverges at the critical point.

Including internal energy as another coordinate gives the contact space `u0 s0 v0 t0 p0`. Along the equilibrium surface, the change in internal energy equals the heat absorbed less the work done. The contact plane `u - temperature * s + pressure * v` therefore reads zero on every tangent step.

A Legendre transformation [[notebook](../examples/thermodynamics/contact_geometry/contact_geometry.ipynb)] to Helmholtz free energy replaces internal energy by `energy - temperature * entropy` and exchanges the roles of entropy and temperature with a change of sign. The adjugate of the tangent map pulls the transformed contact plane back to the original one. In damping by friction [[notebook](../examples/thermodynamics/generic/generic.ipynb)] reversible motion and irreversible heating act on the same state.

A reaction converts some quantities into others. In the quantity sector the conversion specifies a direction, and a conserved quantity pairs to zero with that direction. For example, `energy & reaction == 0` expresses energy conservation in burning [[notebook](../examples/thermodynamics/flame/flame.ipynb)] and freezing [[notebook](../examples/thermodynamics/snowflake/snowflake.ipynb)].

<p align="center"><a href="../examples/thermodynamics/snowflake/snowflake.ipynb"><img src="../plots/snowflake.gif" alt="A seed of ice in undercooled water growing into a six-armed dendrite, its latent heat glowing into the cold water around it" width="300" /></a></p>

*A seed of ice grows in undercooled water [[notebook](../examples/thermodynamics/snowflake/snowflake.ipynb)]. The glow around the tips shows where freezing releases latent heat into the liquid.*

### Planes of the joined algebra

Joining the two sectors also creates planes with one direction in each. For two basis vectors a and b, the table pairs the plane `a ^ b` with its intrinsic complement `a.dual() & b.dual()`.

| A plane spanned by | The extrinsic plane can model | Its intrinsic complement can model |
| --- | --- | --- |
| two basis vectors of the geometry | a magnetic field, an electric drive (x∧t) or a rotation | a magnetic moment or a charge current |
| a direction of space and a quantity | the slope of that quantity's potential, a part of the drive | a flux of that quantity |
| two thermodynamic directions | a cycle or contact plane | an oriented patch of state changes |

The geometric sector already pairs a magnetic field with a magnetic moment. The quantity sector already pairs a heat or work bivector with the patch enclosed by a cycle. The mixed planes account for transport, where a temperature gradient pairs with an entropy flux just as an electric field pairs with a charge current.

## Coupled transport

In the carrier model a drive on one quantity can directly transport another when a carrier carries both. In electrokinetics [[notebook](../examples/fluids/electrokinetics/electrokinetics.ipynb)], for example, the fluid near a charged wall carries both charge and volume. Pressure pushes on its volume and an electric field pushes on its charge. The dissolved ions in this model carry charge and no volume, so pressure exerts no direct force on them.

In superfluid helium [[notebook](../examples/fluids/superfluid/superfluid.ipynb)] the two components differ in their entropy content. The normal component carries entropy and the superfluid component carries none. A temperature gradient therefore acts directly on the normal component. A relative motion of the two components carries a temperature wave known as second sound.

Each entry `row & response(column)` gives the flux of the quantity in the row per unit drive on the quantity in the column. The electric field drives charge. The falls in pressure, gravitational potential, temperature and chemical potential drive volume, mass, entropy and the amount of a species, respectively.

| | drive on charge | drive on volume | drive on mass | drive on entropy | drive on a species |
| --- | --- | --- | --- | --- | --- |
| **flux of charge** | Ohm, Hall | streaming current | sedimentation potential | Seebeck, Nernst | diffusion potential |
| **flux of volume** | electro-osmosis | Darcy, Poiseuille | Archimedes | thermo-osmosis | osmosis |
| **flux of mass** | electrophoresis | Archimedes | Stokes | thermophoresis | mass diffusion |
| **flux of entropy** | Peltier, Ettingshausen | mechanocaloric effect | heat carried by settling | Fourier, Righi–Leduc | Dufour |
| **flux of a species** | electromigration | reverse osmosis | sedimentation | Soret | Fick |

The diagonal gives each quantity's own response, while the entries mirrored across it [[appendix](#appendix-the-effects-of-coupled-transport)] describe a common coupling in opposite directions. For example, the Seebeck and Peltier effects couple charge and entropy, and both entries for Archimedes' principle couple volume and mass.

With symmetric mobility the two readings of a pair agree when the drive and measurement directions are interchanged. A magnetic field deflects moving charges and gives a transverse response, such as the Hall effect alongside Ohm's law. In this case the reciprocal reading requires reversing the magnetic field as well.

The names locate families of effects, since a measured coefficient generally depends on several entries and on the boundary conditions.

## A conductor in a magnetic field

In a planar conductor [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)] electrons and holes carry opposite charges and both carry entropy. An electric field pushes them in opposite directions, whereas a temperature gradient pushes both towards the cooler contact.

The electric drives lie in the planes x∧t and y∧t and the thermal drives in x∧s and y∧s. The response is linear in these drives at a given magnetic field. The field turns a moving carrier without doing work, so it enters the mobility.

The spatial metric turns the force `advection.adjugate()(drive)` into a push in the plane. For a carrier with a given parcel, charge and velocity a single commutator combines that push with the magnetic deflection.

```python
push_and_power = (magnetic + drive).commutator(parcel + valence * velocity)   # [] Antivector-
```

The spatial part gives the total push and the temporal part gives the electrical power. In steady drift the drag from collisions balances the push. In the plane the balance can be solved by inverting the sum of a scalar and a bivector.

Each carrier species transports its own parcel at its drift velocity. The response of the conductor [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)] sums their contributions weighted by density and adds conduction through the lattice.

```python
parcels = valences * (time + entropies_per_charge * entropy)                      # [kinds] Antivector-
push = Drive.commutator(parcels)                                                  # [kinds] Antivector- <- Bivector+
hall = 1 - valences * mobilities * magnetic                                       # [kinds] Even+
drifting = hall.inverse() * (mobilities * push)                                   # [kinds] Antivector- <- Bivector+
response = (densities * drifting.regressive(parcels)).sum(axis=-1) + conducting   # [] Antibivector- <- Bivector+
```

The inverse turns the zero-field drift through the Hall angle and reduces its magnitude by the cosine of that angle. Opposite charges turn in opposite directions. Each entry of the table gives `row & response(column)` for a specified pair of directions.

| | electric drive along x | electric drive along y | thermal drive along x | thermal drive along y |
| --- | --- | --- | --- | --- |
| **flux of charge along x** | Ohm | Hall | Seebeck | Nernst |
| **flux of charge along y** | Hall | Ohm | Nernst | Seebeck |
| **flux of entropy along x** | Peltier | Ettingshausen | Fourier | Righi–Leduc |
| **flux of entropy along y** | Ettingshausen | Peltier | Righi–Leduc | Fourier |

The upper left block gives the electrical response, the lower right block gives the thermal response, and the other two give the couplings between them. Within each block the diagonal records transport along the drive and the off-diagonal entries record transport across it.

Reversing the magnetic field takes each carrier's mobility to its adjugate and therefore takes the response to its adjugate, giving the Onsager–Casimir relations for this model [[reference](#ref-1)]. The odd part of the response is antisymmetric and dissipates no power, while the even part is symmetric and accounts for all of the power [[lean](../lean/Transport.lean)]. The sign of that power still depends on the material, because a negative scalar mobility obeys reciprocity while supplying power.

The boundary conditions determine which combinations of these entries a measurement probes. In a Hall bar the insulating sides allow a transverse voltage to build up until the net current through them vanishes. In a Corbino ring the current can circulate around the hole.

Far from the contacts of a long uniform bar, the transport coefficients [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport_one_place.ipynb)] follow from the response at one point. For equal electron and hole mobilities and equal entropy per carrier, the Hall resistance vanishes when their densities match. The transverse voltage per unit temperature gradient, the Nernst signal, peaks at that same balance.

<p align="center"><a href="../examples/thermodynamics/magnetotransport/magnetotransport.ipynb"><img src="../plots/magnetotransport.gif" alt="A bar and a Corbino ring warmed at one contact in a perpendicular magnetic field as their carrier balance sweeps from electrons only to holes only" width="375" /></a></p>

*A Hall bar and a Corbino ring [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)] are heated at one gold contact as the carrier balance shifts from electrons to holes. Colour shows temperature, dark lines follow the electrochemical equipotentials and white and black streaks show the two carrier drifts.*

## Conclusion

The rubber band and the thermocouple illustrate two physical origins of the same symmetry, in which a material map equals its adjugate.

For the rubber band, the pull and the temperature are derivatives of a single stored energy. Exchanging the order of differentiation relates the warming under stretch to the change of pull on heating.

For the thermocouple, a carrier moves charge and entropy together, so the same parcel determines both the force from a drive and the flux from a velocity. Because these two operations are adjugates, a symmetric mobility in ordinary space passes its symmetry directly on to the coupled response.

The regressive pairing [[chapter](complementarity.md#conclusion)] makes both constructions possible by giving material maps an adjugate even along the null directions of the quantities. The spatial metric enters the transport calculation only through the mobility.

The reciprocity also survives assembly over a whole body. In discrete differential geometric algebra [[chapter](ddga.md)] the negative simplex gradient wedged with the potentials gives the drive on each simplex. For this gradient map the pullback `gradient.adjugate()(response(gradient))` preserves symmetry and nonnegative dissipation. The thermocouple [[notebook](../examples/thermodynamics/thermocouple/thermocouple.ipynb)] therefore exhibits reciprocity between measurements made at its junction and at its terminals.

## Related work

Equilibrium state spaces have established exterior, symplectic and contact formulations. On the cotangent space of states and conjugate potentials, the canonical symplectic two-form vanishes on the half-dimensional graph of a one-form if and only if that one-form is closed, so potentials generated by an internal energy define a Lagrangian submanifold whose tangent symmetry is Maxwell's relation [[reference](#ref-2)]. Adjoining the thermodynamic potential itself gives an odd-dimensional contact manifold on which equilibrium states form Legendre submanifolds preserved by Legendre transformations [[reference](#ref-3)], while in extensive coordinates the negative entropy Hessian defines a Riemannian line element for equilibrium fluctuations [[reference](#ref-4)]. Here the exterior algebra of those null thermodynamic directions is embedded directly as a subalgebra alongside space and time, so the same regressive pairing and map adjugate act on state-space potentials and spatial transport alike.

In relativistic multi-constituent fluid theory, entropy enters as one constituent among others, carrying a current of its own and a conjugate momentum whose negative projection along a chosen observer velocity is the temperature. For a conserved constituent, the force density is its current contracted with the exterior derivative of its momentum, and the electromagnetic potential shifts that momentum, as in Carter's variational formalism reviewed by Andersson and Comer [[reference](#ref-5)]. The force `advection.adjugate()(drive)` defined in this document has that form. Those constituents are separate fields on spacetime, one current and one momentum for each, and the symmetry of the dissipative coefficients is taken there from microscopic reversibility.

In thermoelectricity it is standard to read the Seebeck coefficient as the entropy that the carriers take along for each unit of charge, with the Peltier coefficient at zero magnetic field equal to the temperature times it [[reference](#ref-6)], whose thermodynamic origin in Callen's formulation is reviewed by Behnia [[reference](#ref-7)]. A parcel extends that reading to everything that a carrier takes along.

Thermal vector-potential theory represents a rotationless thermal force by a vector potential coupled to the energy current alongside the electromagnetic potential as a separate field, following Luttinger in the formulation of Tatara [[reference](#ref-8)]. In semiclassical transport, the relaxation-time approximation to the Boltzmann equation derives the same magnetic conductivity inverse and antisymmetric Hall entries [[reference](#ref-9)].

Other frameworks lay a condition on the coefficients of dissipation. The GENERIC formalism requires its friction operator to be Onsager–Casimir symmetric and positive semidefinite [[reference](#ref-10)]. Port-Hamiltonian formulations pair flows with efforts, impose nonnegative dissipation, and model the thermodynamic state space through contact geometry [[reference](#ref-3)]. Differential-form formulations of dissipative fluids take the advected quantities as differential forms, pair their thermodynamic affinities with fluxes by the wedge product, and state reciprocity through the wedge-product adjoints of the operators that couple the variables [[reference](#ref-11)].

In this document the thermodynamic variables are directions in one algebra with space and time, so that the electric field and the slope of temperature are parts of one drive. For carriers, the reciprocal relations between two variables follow from the force and the flux being one map and its adjugate, and what is assumed is the symmetry of a mobility in space.

Spacetime formulations of particle mechanics and electromagnetism in geometric algebra are developed by Hestenes [[reference](#ref-12)], and the projective formulation of Euclidean geometry and rigid-body kinematics is outlined by Gunn [[reference](#ref-13)].

## Companion documents

- [Why orientation](orientation.md): why geometric constructions and positive physical energies require intrinsic and extrinsic orientation.
- [The regressive product](regressive_product.md): how the regressive product pairs orientations, joins points, contracts fields and builds linear maps and their adjugates.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, contrasted with the matrix transpose and metric adjoint.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
- [Complementarity](complementarity.md): how complementary pairings extend across geometry, mechanics, estimation and physics.
- [Discrete differential geometric algebra](ddga.md): calculus and physics on simplicial topologies built from the simplex gradient.

## Appendix: the effects of coupled transport

In the table of coupled transport [[section](#coupled-transport)], each diagonal cell is the response in which the drive on a variable moves that variable itself. For charge this is Ohm's law, for entropy Fourier's law of heat conduction, and for a species Fick's law of diffusion. For volume it is Darcy's law in a porous material and Poiseuille's law in a tube, and for mass it is the settling of a particle against Stokes' drag.

The off-diagonal couplings involving charge pair an electric drive with fluid flow, particle settling, heat or ion motion. Beside a charged wall a liquid carries a net charge, so an electric field drives fluid flow (electro-osmosis) while a slope of pressure moves that charge (the streaming current). A charged particle in a liquid moves in an electric field (electrophoresis), and when such particles settle under gravity their charge builds up a sedimentation potential. Charge and entropy give the thermocouple's Seebeck and Peltier effects, while charged ions move under an electric field (electromigration) and carry charge as they diffuse down a concentration slope (the diffusion potential).

Couplings among volume, mass, entropy and chemical species follow the same symmetry. For volume and mass, a pressure slope pushes a body's volume to move its mass while gravity pushes its mass to move its volume, and the two pushes balance at Archimedes' principle. For volume and entropy, a temperature slope across a membrane or fine channel drives fluid flow (thermo-osmosis, or the fountain effect in superfluid helium), while pressure-driven flow carries heat (the mechanocaloric effect). Across a semipermeable membrane, a solute concentration slope drives solvent flow (osmosis) while pressure reverses that flow (reverse osmosis). Small particles move down a temperature slope (thermophoresis), mirrored by the unnamed heat carried by settling matter. Gravity or rotation moves a massive species (sedimentation and centrifugation) while diffusing species carry their mass along, and in mixtures a temperature slope moves a species (the Soret effect) while a concentration slope carries heat (the Dufour effect).

A magnetic field turns the motion of a charged carrier, and each cell that charged carriers make gains a second reading for the flux across the drive beside the flux along it. In the table these are the Hall effect beside Ohm's law, the Nernst effect beside Seebeck, the Ettingshausen effect beside Peltier, and the Righi–Leduc effect beside Fourier, while the field also alters the longitudinal flux in magnetoresistance and its thermal counterpart. These four pairs are the blocks computed for a conductor in a magnetic field [[section](#a-conductor-in-a-magnetic-field)]. A magnetized conductor adds the anomalous Hall effect as a reading of the same kind, a conducting liquid in a magnetic field couples charge and volume in the electromagnetic pump and flowmeter, and in a turning frame the Coriolis effect turns the motion of a settling mass in the same way.

## References

1. <a id="ref-1"></a>[*Onsager Relations in Coupled Electric, Thermoelectric and Spin Transport: The Ten-Fold Way*](https://arxiv.org/pdf/1207.1629) (Philippe Jacquod, Robert S. Whitney, Jonathan Meair and Markus Büttiker, *Physical Review B*, 2012).
2. <a id="ref-2"></a>[*Lectures on Symplectic Geometry*](https://people.math.ethz.ch/~acannas/Papers/lsg.pdf) (Ana Cannas da Silva, Springer, 2001; corrected lecture notes, 2006).
3. <a id="ref-3"></a>[*Geometry of Thermodynamic Processes*](https://arxiv.org/pdf/1811.04227) (Arjan van der Schaft and Bernhard Maschke, *Entropy*, 2018).
4. <a id="ref-4"></a>[*Thermodynamic curvature and phase transitions in Kerr–Newman black holes*](https://arxiv.org/pdf/0802.1326) (George Ruppeiner, *Physical Review D*, 2008).
5. <a id="ref-5"></a>[*Relativistic fluid dynamics: physics for many different scales*](https://arxiv.org/pdf/2008.12069) (Nils Andersson and Gregory L. Comer, *Living Reviews in Relativity*, 2021).
6. <a id="ref-6"></a>[*Notes on Thermodynamics of Thermoelectricity*](https://www.college-de-france.fr/media/antoine-georges/UPL8893859127406534291_notes_27mars2013_AGeorges_Thermodynamics.pdf) (Antoine Georges, Collège de France lecture notes, 2013).
7. <a id="ref-7"></a>[*What is measured when measuring a thermoelectric coefficient?*](https://comptes-rendus.academie-sciences.fr/physique/item/10.5802/crphys.100.pdf) (Kamran Behnia, *Comptes Rendus Physique*, 2016).
8. <a id="ref-8"></a>[*Thermal vector potential theory of transport induced by temperature gradient*](https://arxiv.org/pdf/1502.00347) (Gen Tatara, *Physical Review Letters*, 2015).
9. <a id="ref-9"></a>[*Lectures 5, 6, 7: Boltzmann kinetic equation*](https://www.mit.edu/~levitov/8513/lec567.pdf) (Leonid Levitov, MIT 8.513 lecture slides, 2008).
10. <a id="ref-10"></a>[*GENERIC: Review of successful applications and a challenge for the future*](https://arxiv.org/pdf/1810.08470) (Hans Christian Öttinger, 2018).
11. <a id="ref-11"></a>[*Variational formulation of a general dissipative fluid system with differential forms*](https://arxiv.org/pdf/2604.03801) (B. Manach-Pérennou and F. Gay-Balmaz, 2026).
12. <a id="ref-12"></a>[*Spacetime Physics with Geometric Algebra*](https://davidhestenes.net/geocalc/pdf/SpacetimePhysics.pdf) (David Hestenes, *American Journal of Physics*, 2003).
13. <a id="ref-13"></a>[*Projective geometric algebra: A new framework for doing euclidean geometry*](https://arxiv.org/pdf/1901.05873) (Charles Gunn, 2019).

[^volume]: A model can treat a material's volume as a thermodynamic variable, with pressure as its potential, the way an equation of state does. That is a choice, and it does not always apply: the volume can also be taken from the geometry, as the space spanned by the material's points.
[^current-worldsheet]: Whereas relativistic electrodynamics ([article](regressive_product.md)) combines charge density and drift into a spacetime four-current (`Antivector-`), joining a spatial drift `velocity` (`Antivector-`) with rest-frame charge along `time` forms the spatial current worldsheet `velocity & charge` (`Antibivector-`), which pairs directly with `field` (`Bivector+`) into scalar heating power.
[^symmetric-affine]: Extending the symmetric average off the critical points onto a general curved state manifold requires a choice of connection to compare potentials at nearby states, whereas the canonical symplectic two-form is defined without a connection.
