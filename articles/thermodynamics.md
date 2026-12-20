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

In spacetime, the electromagnetic field (F) is a bivector, the fall of the potential (A), minus the gradient wedged with it, and it acts on charge. A moving charge forms a current worldsheet, its velocity joined with its charge, and the field does work on that current at the rate given by their pairing, the heating power dissipated in a conductor as in an eddy brake [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)]:[^current-worldsheet]

```python
field = -gradient ^ potential   # [] Bivector+
current = velocity & charge     # [] Antibivector-
power = field & current         # [] Scalar+
```

Thermodynamics already pairs temperature with entropy as electromagnetism pairs the electric potential with charge. Adding entropy to a material takes heat in proportion to its temperature, just as adding charge takes work in proportion to the electric potential, and temperature is therefore called the potential conjugate to entropy. A model with a direction for entropy places the temperature in the potentials along that direction, beside the electromagnetic potential. The term ***drive*** here means the fall of these potentials, formed as the field above is: one element that holds both the electromagnetic field and the fall of temperature across space.

A thermocouple is a device formed by joining two dissimilar conductors in which the two parts of this drive act together. A temperature difference between a junction and a reference produces an open-circuit voltage across the terminals and can drive an electric current in a closed circuit. Conversely, an electric current through the junction absorbs or releases heat there, because the electrons carrying the current hold different amounts of entropy per unit charge in the two metals.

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

In both systems a change of one variable causes a response in another, and the coupling runs both ways: in a thermocouple a temperature difference produces a voltage or drives a current while a current carries heat to or from the junction, and in a rubber band stretching warms it while warming makes it pull harder. In each pair, the sizes of the two effects are tied to each other, partly by the algebra and partly by what the material is.

## Equilibrium

A rubber band [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)] warms when stretched at fixed entropy and pulls harder when heated at fixed length. Both effects follow from the way the band stores energy.

<p align="center"><a href="../examples/thermodynamics/rubber_band/rubber_band.ipynb"><img src="../plots/rubber_band_lamp_and_pull.gif" alt="Two hanging rubber bands side by side: the left band warms under a lamp, contracts and lifts its weight; the right band warms slightly when pulled down and cools when released" width="300" /></a></p>

*Two hanging rubber bands [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)] are coloured by temperature. On the left a lamp heats a band supporting a constant weight, so the band contracts and lifts its load. On the right a stretch at fixed entropy warms the unlit band, and releasing it cools the band again.*

The hanging weight in the animation holds the load constant rather than the length. Because a warmed rubber band would pull harder at fixed length, keeping the load fixed makes it contract instead to lift the weight.

The positions of the band's points and its entropy together specify its state, while the forces holding those points in place and the temperature are the conjugate potentials. The state is intrinsic [[chapter](orientation.md)] and the potentials are extrinsic [[chapter](complementarity.md#claims)]. Their regressive pairing `potentials & change` [[chapter](regressive_product.md)] gives the change in stored energy without needing a metric that compares entropy with length.

Differentiating the stored energy with respect to the state gives the potentials. A second derivative gives the change of potentials caused by a small change of state. The term ***material map*** here means this linear response, which in mechanics alone is the elastic stiffness.

Because the material map is the second derivative of a single smooth energy, exchanging the order of the two variations leaves the result unchanged. In the algebra the map equals its adjugate [[chapter](adjugate.md)].

```python
material == material.adjugate()   # [] Vector+ <- Antivector-
```

For a uniform band, the change of pull and the change of temperature each have two contributions. Each column of the table records the fixed-length or fixed-entropy derivative directly, giving the response per unit change in one state variable while the other state variable is held fixed.

| | a stretch | added entropy |
| --- | --- | --- |
| **change of pull** | Hooke's stiffness | pulls harder when warmed |
| **change of temperature** | warms when stretched | temperature over heat capacity |

The two off-diagonal entries are equal, so the rise in pull per unit entropy at fixed length equals the rise in temperature per unit stretch at fixed entropy. Equalities of this kind are Maxwell's relations.

Equilibrium reciprocity can also be read in a doubled space where state changes and potential changes vary independently. On the equilibrium graph in that space, symmetry of the material map is equivalent to the vanishing of a canonical symplectic two-form [[appendix](#appendix-the-state-potential-graph)]. That symmetry is distinct from thermodynamic stability, which imposes the separate material condition that the energy be convex so `material(change) & change` stays nonnegative for every variation [[appendix](#appendix-stability-and-fluctuations)].

The same symmetry holds when a material's state combines several grades. In a paramagnetic salt [[notebook](../examples/thermodynamics/paramagnetic_salt/paramagnetic_salt.ipynb)], magnetization is an intrinsic patch in a spin plane while entropy is the dual of its basis vector. Their conjugate potentials are the magnetic field plane and the temperature. Magnetizing the isolated salt warms it while removing the field cools it. Inverting the symmetric mixed-grade material map gives the changes in magnetization and entropy for prescribed changes in field and temperature.

## Transport

In a thermocouple [[notebook](../examples/thermodynamics/thermocouple/thermocouple.ipynb)], electric and thermal transport are tied through the motion of mobile carriers. An electric field acts on an electron's charge and a temperature gradient acts on its entropy. Whichever sets the electron in motion, both charge and entropy travel with it.

In fluid dynamics, advection is the transport of a quantity by a moving fluid. The term ***advection*** here means the linear map from a carrier's velocity to its flux, formed by joining the velocity with the carrier's parcel. Its adjugate maps a drive back to the mechanical force on the carrier while preserving the power spent.

```python
# Spatial is the spatial subspace of Antivector-, acting as its identity map.
advection = Spatial & parcel                      # [] Antibivector- <- Antivector-
force = advection.adjugate()(drive)               # [] Vector+
drive & advection(velocity) == force & velocity   # [] Scalar+
```

This equality of power uses no metric. The material's spatial mobility maps the force on the carrier to its drift velocity, introducing the spatial metric. Composing advection, mobility and the adjugate of advection gives the response, the material map of transport from drive to flux.

```python
response = advection(mobility(advection.adjugate()))   # [] Antibivector- <- Bivector+
flux = response(drive)                                 # [] Antibivector-
dissipation = drive & flux                             # [] Scalar+
```

Because the dissipation equals `force & mobility(force)`, a positive mobility guarantees nonnegative dissipation. Conversely, requiring nonnegative dissipation across all drives constrains the mobility precisely on the forces that drives can exert on the carrier [[lean](../lean/Transport.lean)]. When electric and thermal parts of a drive produce opposing forces that cancel, the net force vanishes and that carrier does not drift.

Taking the adjugate of `advection(mobility(advection.adjugate()))` leaves advection and its adjugate in place, replacing only `mobility` by `mobility.adjugate()`. Whenever the spatial mobility is symmetric, the coupled response equals its own adjugate, `response == response.adjugate()`. That equality equates the entropy flux per unit electric drive with the charge flux per unit thermal drive along the same direction, giving Onsager's reciprocal relations.

The same adjugate rule carries field-reversed symmetry into coupled transport when an imposed magnetic field is present. A Lorentz force deflects a moving charge sideways without doing work, adding an antisymmetric part to the spatial mobility. Whenever reversing the magnetic field takes that spatial mobility to its adjugate, taking the adjugate of the composed response changes only the mobility. Reversing the field therefore takes the entire coupled response to its adjugate as well, giving the Onsager–Casimir relation for such materials [[reference](#ref-1)].

Splitting the response into parts even and odd under field reversal separates dissipation from deflection. The field-odd part is antisymmetric and contributes zero dissipation `drive & flux`, whereas the field-even part is symmetric and accounts for all of the power [[lean](../lean/Transport.lean)]. Just as equilibrium symmetry is distinct from stability, transport reciprocity is distinct from nonnegative dissipation, because a negative scalar mobility obeys `response == response.adjugate()` while supplying power instead of dissipating it [[lean](../lean/Transport.lean)].

Real conductors typically contain several carrier species alongside lattice heat conduction. Each species contributes its own term `advection(mobility(advection.adjugate()))` weighted by its density, and because the adjugate is linear, summing over species preserves both Onsager symmetry and its field-reversed extension. For a planar conductor with electrons and holes in a perpendicular magnetic field, Drude drift balance yields a direction-resolved 4×4 response table [[appendix](#appendix-magnetic-deflection-and-transverse-transport)]. The measurable voltages and currents then depend on boundary geometry, as illustrated by a Hall bar beside a Corbino ring [[appendix](#appendix-boundary-measurements-in-a-hall-bar-and-a-corbino-ring)].

In an open circuit, the thermoelectric coefficients connect directly to the parcel. For a single carrier species, zero net current means the electric force on the carrier balances the thermal force. The open-circuit voltage per unit temperature difference, the Seebeck coefficient, therefore equals the entropy carried per unit charge directly from the parcel. Multiplying that transported entropy by the absolute temperature gives the heat carried per unit charge, the Peltier coefficient, so it equals the absolute temperature times the Seebeck coefficient. When several carrier species and lattice conduction act together, Onsager symmetry of the summed response at zero magnetic field preserves that same temperature factor, which is Kelvin's relation.

## Quantities and the joined algebra

Any extensive variable, such as volume, mass or the amount of a chemical species, can be modelled by adding its own basis vector of zero square. Its conjugate potential then joins the drive, and each carrier's share of the variable joins the parcel.

The term ***quantities*** here means these added extensive variables. The ***geometric sector*** consists of the basis vectors of space, time and the projective dimension, whereas the ***quantity sector*** consists of the basis vectors added for the quantities.

A planar model, for instance, combines geometric basis vectors `x+ y+ t- w0` with quantity basis vectors `v0 m0 s0 n0` for volume, mass, entropy and a chemical species, where the sign after each letter gives the square of that basis vector. Charge already sits in the geometric sector along time, while the unit amounts of volume[^volume] and entropy are the duals of their null basis vectors.

```python
time = -t.dual()        # [] Antivector-
volume = v.dual()       # [] Antivector-
entropy = s.dual()      # [] Antivector-
```

A carrier's parcel sums these unit amounts weighted by the quantities carried, and the regressive product [[chapter](regressive_product.md)] reads the charge along `time` in the same way as the null amounts. For a piece of material represented by `place + parcel`, the projective basis vector `w` reads the homogeneous weight of the spatial place and stays strictly separate from every material amount. Pairing with the quantity basis vectors reads each amount directly: entropy is `s & parcel` and mass density is `(m & parcel) / (v & parcel)`.

Two classifications coincide for extensive state variables and their conjugate potentials. Doubling a system doubles its extensive amounts and leaves its intensive potentials unchanged. Orientation [[chapter](orientation.md)] records instead how each element transforms under reflection, with amounts moving with the material as intrinsic elements and potentials measuring energy per unit amount as extrinsic elements. Other objects separate the two classifications. Doubling a system doubles total power `drive & flux` even though power is an extrinsic scalar, whereas a single electron's parcel stays unchanged even though it is intrinsic.

Within the quantity sector, all basis vectors square to zero and are mutually orthogonal, so their geometric product reduces to the outer product. That null subalgebra is already the exterior algebra of equilibrium state spaces. In the entropy–volume plane `s0 v0`, for example, a closed heat cycle encloses an oriented patch whose heat and work bivectors coincide because temperature and minus pressure derive from one internal energy [[appendix](#appendix-constraints-and-heat-cycles)]. Chemical reactions and phase transitions such as burning and freezing also sit inside this sector, each specifying a fixed conversion direction whose regressive pairing with any conserved quantity vanishes [[appendix](#appendix-reactions-and-conservation)].

Joining the geometric and quantity sectors introduces mixed planes spanned by one direction from each sector. For any two basis vectors `a` and `b`, the table pairs the extrinsic plane `a ^ b` with its intrinsic complement `a.dual() & b.dual()`.

| A plane spanned by | The extrinsic plane can model | Its intrinsic complement can model |
| --- | --- | --- |
| two basis vectors of the geometry | a magnetic field, an electric drive (x∧t) or a rotation | a magnetic moment or a charge current |
| a direction of space and a quantity | the slope of that quantity's potential, a part of the drive | a flux of that quantity |
| two thermodynamic directions | a cycle or contact two-form | an oriented patch of state changes |

For a concrete mixed plane, wedging the spatial direction `x` with the entropy direction `s` gives the extrinsic plane `x ^ s`, which holds the component of the temperature fall along `x`. Its intrinsic complement `x.dual() & s.dual()` represents an entropy flux along `x`. Pairing the two gives the local thermal dissipation along `x`, in direct parallel with an electric drive on `x ^ t` pairing with a charge current on `x.dual() & (-t.dual())`.

## Coupled transport

When a mobile carrier holds two quantities, a drive on one quantity alone transports the other alongside it whenever the carrier is free to move. In electrokinetics [[notebook](../examples/fluids/electrokinetics/electrokinetics.ipynb)], for example, the liquid inside the double layer near a charged wall carries both volume and electric charge. A pressure gradient pushes on its volume to drive a streaming current, while an electric field pushes on its charge to drive electro-osmosis. Dissolved ions in the same model carry charge without volume, so pressure exerts no direct force on them.

In superfluid helium [[notebook](../examples/fluids/superfluid/superfluid.ipynb)] below the lambda point, two interpenetrating components carry different parcels. The normal component carries mass and entropy whereas the superfluid component carries mass without entropy. A temperature gradient therefore acts directly on the normal component, and counterflow of the two components propagates as a temperature wave called second sound.

For a material with several transported quantities, each cell `row & response(column)` of the table gives the local flux of the row's quantity per unit drive on the column's quantity. The electric field drives charge, with any imposed magnetic field entering the mobility as a fixed bias. The falls in pressure, gravitational potential, temperature and chemical potential drive volume, mass, entropy and the amount of a species, respectively.

| | drive on charge | drive on volume | drive on mass | drive on entropy | drive on a species |
| --- | --- | --- | --- | --- | --- |
| **flux of charge** | Ohm, Hall | streaming current | sedimentation current | Seebeck, Nernst | diffusion current |
| **flux of volume** | electro-osmosis | Darcy, Poiseuille | buoyancy | thermo-osmosis | osmosis |
| **flux of mass** | electrophoresis | buoyancy | Stokes | thermophoresis | mass diffusion |
| **flux of entropy** | Peltier, Ettingshausen | mechanocaloric effect | heat carried by settling | Fourier, Righi–Leduc | Dufour |
| **flux of a species** | electromigration | ultrafiltration, barodiffusion | sedimentation | Soret | Fick |

The diagonal entries give each quantity's direct response, while pairs mirrored across the diagonal describe one reciprocal coupling read in opposite directions [[appendix](#appendix-the-effects-of-coupled-transport)]. Electro-osmosis and the streaming current, for instance, mirror each other across the charge and volume entries because the same charged fluid near the wall responds to both drives.

With symmetric spatial mobility, mirrored readings match when drive and measurement directions are interchanged. Where a magnetic field turns charged carriers, affected entries acquire transverse counterparts (such as Hall beside Ohm) and reciprocal readings agree once the magnetic field is reversed. The table names families of local flux responses, whereas measured laboratory coefficients depend on boundary conditions that combine several entries. For example, the Seebeck, Nernst, sedimentation and diffusion potentials are measured at open circuit where an induced electric field cancels the net charge flux.

Reciprocity also survives assembly from local responses onto a whole body, as in the triangulated two-metal thermocouple hairpin [[notebook](../examples/thermodynamics/thermocouple/thermocouple.ipynb)]. Injecting entropy at a steady rate into the top junction warms both legs and builds an open-circuit voltage at the second foot. Drawing an electric current out of that foot cools the junction instead, while reversing the current warms it. At every instant from transient settling to steady state, the open-circuit terminal voltage per unit entropy injection rate equals the junction temperature drop per unit current drawn. Expressing the thermal input as heat power in watts introduces the reference temperature factor.

In discrete differential geometric algebra [[chapter](ddga.md)], pulling the area-weighted triangle responses back through minus the simplex gradient as `gradient.adjugate()((areas * responses)(gradient))` preserves both adjugate symmetry and nonnegative dissipation. Because the lumped dual-cell entropy storage is self-adjugate as well, that exact symmetry holds across the assembled hairpin.

## Conclusion

Equilibrium and transport exhibit the same adjugate symmetry, `material == material.adjugate()`, from two distinct physical origins. In equilibrium, a material's conjugate potentials derive from one smooth stored energy, so exchanging two variations forces symmetry. In transport, mobile carriers tie force and flux through advection and its adjugate, so the construction carries a symmetric spatial mobility directly into Onsager's reciprocal relations. Whether that spatial mobility is symmetric and positive remains a property of the material.

Joining geometry with thermodynamic quantities relies on writing every scalar measurement as an extrinsic element paired with an intrinsic one by the regressive product [[chapter](complementarity.md#conclusion)]. Just as a degenerate projective algebra requires that complementary form because its added basis vector squares to zero, the degenerate basis vectors of the quantities combine without friction through the same regressive product despite carrying incompatible units. The adjugate then supplies map reversals across both sectors without a common metric, leaving the spatial metric to enter transport solely through the mobility.

## Companion documents

- [Why orientation](orientation.md): intrinsic and extrinsic orientation in geometric constructions and positive physical energies.
- [The regressive product](regressive_product.md): how the regressive product pairs orientations, joins points, contracts fields and builds linear maps and their adjugates.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, contrasted with the matrix transpose and metric adjoint.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
- [Complementarity](complementarity.md): how complementary pairings extend across geometry, mechanics, estimation and physics.
- [Discrete differential geometric algebra](ddga.md): calculus and physics on simplicial topologies built from the simplex gradient.

## Appendix: constraints and heat cycles

Within the null exterior plane `s0 v0` of entropy and volume, a physical constraint is an extrinsic vector whose pairing with every allowed change of state vanishes, `constraint & step == 0`. For an ideal gas [[notebook](../examples/thermodynamics/state_space/state_space.ipynb)], holding volume fixed uses the basis vector `v` as the constraint, whereas holding pressure fixed uses the pressure slope given by the equation of state. Dividing the constraint by `(temperature_slope ^ constraint).dual()` produces the intrinsic state change per unit rise in temperature, and pairing it with `temperature * s` yields the heat capacity along each path directly.

Taking the gas around a closed cycle [[notebook](../examples/thermodynamics/heat_cycles/heat_cycles.ipynb)] encloses an oriented patch in the same `s0 v0` plane. The exterior bivectors `temperature_slope ^ s` and `pressure_slope ^ v` measure the net heat absorbed and the net mechanical work done around the cycle's boundary. Because temperature and minus pressure derive from one internal energy, their mixed slopes match and the two bivectors coincide. The net heat absorbed therefore equals the net work performed around any closed cycle.

## Appendix: the state-potential graph

Equilibrium reciprocity can be stated without holding the equation of state fixed first by letting state changes and potential changes vary independently in a doubled space [[chapter](complementarity.md#state-changes-and-conjugate-potentials)]. For any two variations `(state_a, potential_a)` and `(state_b, potential_b)`, each potential change pairs with the other state change through the regressive product, and their difference `(potential_b & state_a) - (potential_a & state_b)` defines the canonical symplectic two-form.

On the equilibrium surface, each potential change follows from its state change through the material map. Substituting `potential_a = material(state_a)` and `potential_b = material(state_b)` makes the symplectic two-form vanish for every pair of tangent variations precisely when `material == material.adjugate()`. The symmetric average of the two readings[^symmetric-affine] then reduces to `material(state_a) & state_b`. Adjoining internal energy to this doubled space of states and potentials produces an odd-dimensional contact space preserved by Legendre transformations [[appendix](#appendix-contact-geometry-and-legendre-transformations)].

## Appendix: stability and fluctuations

Adjugate symmetry of an equilibrium material map is a local integrability condition that holds whenever the potentials derive from a smooth energy. Holding everywhere makes the potential one-form closed and guarantees a single-valued energy on any simply connected region of states. It says nothing about whether an equilibrium state is stable. Thermodynamic stability adds the separate material requirement that the energy be convex, so that the quadratic reading `material(change) & change` stays nonnegative for every nonzero variation.

In the entropy representation, the negative Hessian of the entropy defines the Ruppeiner fluctuation metric, whose pairing `metric(variation) & variation` measures the thermodynamic cost of a spontaneous fluctuation. A standalone van der Waals fluid model [[notebook](../examples/thermodynamics/ruppeiner/ruppeiner.ipynb)] places temperature and volume on their own null plane `t0 v0`, distinct from spacetime's `t-`. On that plane, Maxwell's relation cancels the cross term between temperature and volume variations, leaving a thermal entry from the heat capacity and a mechanical entry from the isothermal volume slope of pressure. Approaching the critical point flattens the isotherms, sends the mechanical entry toward zero and causes the scalar curvature of the fluctuation metric to diverge.

## Appendix: contact geometry and Legendre transformations

Adjoining internal energy as an additional null direction alongside the doubled space of extensive states and independent potentials forms a five-dimensional contact space `u0 s0 v0 t0 p0` for a simple fluid [[notebook](../examples/thermodynamics/contact_geometry/contact_geometry.ipynb)]. Here null `t0` represents temperature, distinct from spacetime's `t-`. Along the two-dimensional equilibrium surface, every change in internal energy equals heat absorbed minus work done, so the grade-1 contact plane `u - temperature * s + pressure * v` pairs to zero with every tangent step. Its exterior derivative `pv - ts` supplies the nondegenerate contact two-form.

A Legendre transformation to the Helmholtz free energy replaces internal energy by `energy - temperature * entropy` and exchanges entropy and temperature with a sign change. Pulling the transformed contact plane back through the adjugate of the transformation's tangent map recovers the original contact plane identically, carrying equilibrium surfaces into equilibrium surfaces.

## Appendix: reactions and conservation

Chemical reactions and phase transitions convert one combination of extensive quantities into another at a single place. Inside the quantity sector, such a conversion specifies a fixed intrinsic direction `reaction`, and any quantity conserved by the process is an extrinsic plane whose regressive pairing with that direction vanishes.

In a premixed flame [[notebook](../examples/thermodynamics/flame/flame.ipynb)], the planar algebra `x+ y+ w0` joins with `v0 f0 h0` for volume, fuel and heat, and burning moves parcels along `reaction = heat - fuel`. The enthalpy plane `energy = h + f` satisfies `energy & reaction == 0`, so chemical energy converts into sensible heat without loss.

In crystal growth from undercooled water [[notebook](../examples/thermodynamics/snowflake/snowflake.ipynb)], `x+ y+ w0` joins with `v0 i0 h0` for volume, ice and heat, and freezing moves parcels along `freezing = ice + latent_heat * heat`. The conserved enthalpy plane `energy = h - latent_heat * i` satisfies `energy & freezing == 0`, while total entropy rises as latent heat warms the surrounding liquid.

<p align="center"><a href="../examples/thermodynamics/snowflake/snowflake.ipynb"><img src="../plots/snowflake.gif" alt="A seed of ice in undercooled water growing into a six-armed dendrite, its latent heat glowing into the cold water around it" width="300" /></a></p>

*A seed of ice grows in undercooled water [[notebook](../examples/thermodynamics/snowflake/snowflake.ipynb)]. The glow around the tips shows where freezing releases latent heat into the liquid.*

## Appendix: the effects of coupled transport

In the coupled-transport table [[section](#coupled-transport)], each diagonal cell records the direct flux produced by a quantity's own drive. Electric fields drive charge in Ohm's law, pressure gradients drive volume in Darcy's law through a porous medium and Poiseuille's law in a tube, and gravity moves mass against Stokes drag. Temperature gradients drive entropy in Fourier's law, while chemical potential gradients drive species in Fick's law.

Off-diagonal couplings involving electric charge link an electric drive to fluid volume, particle mass, entropy or ionic species. Near a charged wall, liquid inside the electric double layer carries net charge, so an electric field drives fluid volume (electro-osmosis) while a pressure gradient convects that charge (the streaming current). Suspended charged particles migrate under an electric field (electrophoresis) and carry a sedimentation current when settling under gravity, which at open circuit builds up a sedimentation potential (the Dorn effect). Conduction electrons carrying both charge and entropy produce the Peltier entropy flux under an electric drive and the Seebeck open-circuit voltage under a thermal drive. Charged ions drift under an electric field (electromigration) and carry a diffusion current down a concentration gradient, establishing a diffusion potential when no net current flows.

Off-diagonal couplings among volume, mass, entropy and chemical species follow the same reciprocity. For volume and mass, each single-drive entry records pressure-driven mass flow or gravity-driven volume displacement, while their two-drive zero-flow balance is Archimedes' principle. For volume and entropy, a temperature slope across a fine pore or membrane drives fluid flow (thermo-osmosis, whose zero-flux pressure reading in superfluid helium is the fountain effect), while pressure-driven flow carries entropy (the mechanocaloric effect).

For volume and a chemical species across a single selective membrane, the flux conjugate to the solute drive is the solute flux relative to the solvent. Osmosis, solvent volume driven by a solute chemical-potential gradient, pairs reciprocally with ultrafiltration, relative solute rejection driven by a pressure gradient. Applying hydraulic pressure above the osmotic pressure reverses the solvent flow itself in reverse osmosis. In a bulk fluid mixture without a membrane, a pressure gradient drives species separation (barodiffusion), mirrored by the volume flux carried by chemical diffusion.

For mass and entropy, suspended particles drift down a temperature gradient (thermophoresis), mirrored by the heat carried by settling matter. Gravity or centrifugation drives massive species (sedimentation), mirrored by the mass flux carried along by chemical diffusion (mass diffusion). In mixtures, a temperature gradient drives species separation (the Soret effect), while a concentration gradient drives an entropy flux (the Dufour effect).

When a magnetic field deflects charged carriers, each cell involving charge splits into longitudinal and transverse readings: Hall beside Ohm, Nernst beside Seebeck, Ettingshausen beside Peltier, and Righi–Leduc beside Fourier, alongside longitudinal magnetoresistance [[appendix](#appendix-magnetic-deflection-and-transverse-transport)]. A magnetized conductor adds the anomalous Hall effect through spin-dependent skew scattering, while a conducting liquid in a magnetic field couples charge and volume in electromagnetic pumps and flowmeters. In a rotating frame, the Coriolis force deflects settling mass in the same transverse way.

## Appendix: magnetic deflection and transverse transport

Transport of charge and heat through a conductor in a magnetic field is called magnetotransport. A planar magnetotransport example [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)] computes this response for electrons and holes carrying opposite charges and positive entropy through a two-dimensional conductor in a perpendicular magnetic field `magnetic`.

Electric drives lie in the planes `x∧t` and `y∧t`, while thermal drives lie in `x∧s` and `y∧s`. At fixed `magnetic`, the transport response is linear in these four drives; the magnetic field enters through the mobility because it turns moving carriers without doing work. For a carrier with a given `parcel`, `valence` and `velocity`, one commutator combines the electrostatic and thermal push from `drive` with magnetic deflection while placing the electrical power in its temporal part.

```python
push_and_power = (magnetic + drive).commutator(parcel + valence * velocity)   # [] Antivector-
```

In steady drift, collision drag balances this spatial push, and solving that balance in the plane inverts the scaled spatial rotor `1 - valences * mobilities * magnetic`. Summing the drift fluxes over carrier species weighted by `densities` and adding lattice heat conduction `conducting` produces the conductor's local response map [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)].

```python
# Drive is the subspace of Bivector+ pairing space with time and entropy.
parcels = valences * (time + entropies_per_charge * entropy)                      # [...] Antivector-
push = Drive.commutator(parcels)                                                  # [...] Antivector- <- Bivector+
hall = 1 - valences * mobilities * magnetic                                       # [...] Even+
drifting = hall.inverse() * (mobilities * push)                                   # [...] Antivector- <- Bivector+
response = (densities * drifting.regressive(parcels)).sum(axis=-1) + conducting   # [] Antibivector- <- Bivector+
```

Inverting `hall` rotates each species' zero-field drift through its Hall angle and scales its magnitude by the cosine of that angle, turning opposite charges in opposite directions. Each entry `row & response(column)` of the table resolves the resulting local response by spatial direction.

| | electric drive along x | electric drive along y | thermal drive along x | thermal drive along y |
| --- | --- | --- | --- | --- |
| **flux of charge along x** | Ohm | Hall | Seebeck | Nernst |
| **flux of charge along y** | Hall | Ohm | Nernst | Seebeck |
| **flux of entropy along x** | Peltier | Ettingshausen | Fourier | Righi–Leduc |
| **flux of entropy along y** | Ettingshausen | Peltier | Righi–Leduc | Fourier |

The upper-left block holds the electrical response, the lower-right block holds the thermal response, and the off-diagonal blocks hold the thermoelectric couplings. Within each block, diagonal entries measure transport along the drive and off-diagonal entries measure transverse transport across it. Reversing `magnetic` sends `hall` to its reverse and each species' spatial mobility to its adjugate, so `response` goes to `response.adjugate()`. That symmetry establishes the Onsager–Casimir relations for this model [[reference](#ref-1)] while keeping the field-odd part dissipationless [[lean](../lean/Transport.lean)].

## Appendix: boundary measurements in a Hall bar and a Corbino ring

Laboratory measurements probe combinations of the local response entries determined by the conductor's geometry and boundary conditions. Along an insulated Hall bar, zero net current across the side walls allows a transverse Hall voltage to build up until it cancels transverse charge drift. Around a Corbino ring, closed inner and outer rim contacts prevent transverse charge buildup, so carriers spiral around the annulus under either radial current or radial heating.

Far from the end contacts of a long uniform Hall bar, solving four local conditions on `response` at a single point requires no triangulation [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport_one_place.ipynb)]. Fixing the longitudinal charge flux, the longitudinal thermal drive and two vanishing transverse fluxes directly yields longitudinal resistance, Hall resistance, Seebeck, Nernst and Righi–Leduc. When electrons and holes share equal mobilities and equal entropy per carrier, their opposite transverse charge drifts cancel at matched densities so the Hall resistance vanishes. Under a thermal gradient at that same balance, the magnetic field deflects electrons and holes toward opposite edges, so the transverse Nernst signal peaks at compensation.

<p align="center"><a href="../examples/thermodynamics/magnetotransport/magnetotransport.ipynb"><img src="../plots/magnetotransport.gif" alt="A bar and a Corbino ring warmed at one contact in a perpendicular magnetic field as their carrier balance sweeps from electrons only to holes only" width="375" /></a></p>

*A Hall bar and a Corbino ring [[notebook](../examples/thermodynamics/magnetotransport/magnetotransport.ipynb)] are heated at one gold contact as the carrier balance shifts from electrons to holes. Colour shows temperature, dark lines follow the electrochemical equipotentials and white and black streaks show the two carrier drifts.*

## Related work

Equilibrium state spaces have established exterior, symplectic and contact formulations. On the cotangent space of states and conjugate potentials, the canonical symplectic two-form vanishes on the graph of a one-form precisely when that one-form is closed. Potentials derived from an internal energy therefore define a Lagrangian submanifold whose tangent symmetry is Maxwell's relation [[reference](#ref-2)]. Adjoining the thermodynamic potential itself gives an odd-dimensional contact manifold on which equilibrium states form Legendre submanifolds preserved by Legendre transformations [[reference](#ref-3)]. In extensive coordinates, the negative entropy Hessian defines a Riemannian line element for equilibrium fluctuations [[reference](#ref-4)]. In this document, the exterior algebra of those null thermodynamic directions is embedded directly as a subalgebra alongside space and time, so the same regressive pairing and map adjugate act on state-space potentials and spatial transport alike.

In relativistic multi-constituent fluid theory, entropy enters as one constituent among others, carrying a current of its own and a conjugate momentum whose negative projection along a chosen observer velocity is the temperature. For a conserved constituent, the force density is its current contracted with the exterior derivative of its momentum, and the electromagnetic potential shifts that momentum, as in Carter's variational formalism reviewed by Andersson and Comer [[reference](#ref-5)]. The force `advection.adjugate()(drive)` defined in this document has that form. Those constituents are separate fields on spacetime, one current and one momentum for each, and the symmetry of the dissipative coefficients is taken there from microscopic reversibility.

In thermoelectricity, reading the Seebeck coefficient as the entropy carried per unit charge, with the zero-field Peltier coefficient equal to the absolute temperature times it, is standard [[reference](#ref-6)]. The thermodynamic origin of this reading in Callen's formulation is reviewed by Behnia [[reference](#ref-7)]. A carrier's parcel extends that reading to every quantity carried along with it.

Thermal vector-potential theory represents a rotationless thermal force by a vector potential coupled to the energy current alongside the electromagnetic potential as a separate field, as in Tatara [[reference](#ref-8)]. In semiclassical transport, the relaxation-time approximation to the Boltzmann equation derives the same magnetic conductivity inverse and antisymmetric Hall entries, as set out by Levitov [[reference](#ref-9)].

Other frameworks impose reciprocity directly on dissipative operators. The GENERIC formalism requires its friction operator to be Onsager–Casimir symmetric and positive semidefinite, as Öttinger reviews [[reference](#ref-10)]. In a damped oscillator [[notebook](../examples/thermodynamics/generic/generic.ipynb)] on a null state space `q0 p0 s0` of position, momentum and reservoir entropy, a skew Poisson map drives reversible oscillation. A rank-one positive semidefinite friction map then converts momentum into reservoir entropy, conserving total energy and producing nonnegative entropy. Port-Hamiltonian formulations pair flows with efforts, impose nonnegative dissipation and model thermodynamic state space through contact geometry, as developed by van der Schaft and Maschke [[reference](#ref-3)]. Differential-form formulations of dissipative fluids take advected quantities as differential forms, pair their thermodynamic affinities with fluxes by the wedge product and state reciprocity through the wedge-product adjoints of the coupling operators, as in Manach-Pérennou and Gay-Balmaz [[reference](#ref-11)].

Spacetime formulations of particle mechanics and electromagnetism in geometric algebra are developed by Hestenes [[reference](#ref-12)]. The projective formulation of Euclidean geometry and rigid-body kinematics is outlined by Gunn [[reference](#ref-13)].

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
[^current-worldsheet]: Relativistic electrodynamics [[chapter](regressive_product.md)] combines charge density and drift into a spacetime four-current, as in moving charges [[notebook](../examples/electromagnetism/moving_charge/moving_charge.ipynb)]. Joining a spatial drift `velocity` with rest-frame charge along `time` forms the spatial current worldsheet `velocity & charge`, which pairs directly with `field` into scalar heating power.
[^symmetric-affine]: Extending the symmetric average off the critical points onto a general curved state manifold requires a choice of connection to compare potentials at nearby states, whereas the canonical symplectic two-form is defined without a connection.
