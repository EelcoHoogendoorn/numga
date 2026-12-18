# Discrete geometric waves

This document describes a staggered-grid method for stepping first-order wave equations in geometric algebra. Each component of a field occupies the cell of a cubical grid spanned by its basis blade. The same explicit time step then works for fields of any grade or combination of grades, in any number of dimensions.

Multiplying the field by a vector of discrete partial derivatives gives a symplectic leapfrog. The two halves of the field advance in turn, each using only its immediate neighbours. The step preserves a discrete quadratic invariant and admits a direct coupling to gauge fields through rotors on the edges of the grid.

<p align="center"><img src="https://media.numga.org/articles/molecular_orbitals_2p_gallery-f69f1f5d.webp" alt="Four three-dimensional relativistic bound states evolving in real time on a periodic cubical grid, coloured by their geometric components" width="322" /></p>

*Figure: four three-dimensional relativistic bound states evolving in real time on a periodic cubical grid, coloured by their geometric components [[notebook](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb)].*

## A cubical grid of spacetime

On a cubical grid of spacetime each basis blade specifies the dimension and orientation of a cell. In the spacetime plane `x+ t-`, for example, the scalar component of a field sits on vertices. The x and t components sit on horizontal and vertical edges, respectively, and the x∧t component sits on rectangular faces.

Each cell in the drawing takes its name from its blade and the coordinates of its lower left corner, with x first and time running upwards.

```text
 02==x02==12==x12==22
 ||       ||       ||
t01 xt01 t11 xt11 t21
 ||       ||       ||
 01==x01==11==x11==21
 ||       ||       ||
t00 xt00 t10 xt10 t20
 ||       ||       ||
 00==x00==10==x10==20
```

The edge `x00` joins vertices `00` and `10`. Over one time step it sweeps out the face `xt00`, whose upper edge is `x01`. In three spatial dimensions the same construction places the x∧y component on a spatial face and the x∧y∧t component on the volume it sweeps out.

A simulation can store both components on the same spatial face because they occur at different times. Components without t sit at whole time steps, while components containing t sit halfway between them.

## Multiplying by partial derivatives

The geometric derivative multiplies the field from the left by a vector of partial derivatives. On a cubical grid each partial derivative takes a difference along its own axis and divides by the cell width in that direction.

The t component on edge `t10` contributes to two faces and two vertices. Multiplication by x gives x∧t, so the difference along x contributes to faces. The value on `t10` enters with a plus sign on the face `xt00` to its left and a minus sign on `xt10` to its right. Multiplication by t gives `t * t == -1`, so the difference along time contributes with opposite signs at the two endpoints `10` and `11`.

A direction absent from a blade raises its grade by one. The resulting exterior difference compares values on opposite facets of a cell. A direction already present in the blade lowers its grade by one, so the interior difference compares values on the two cells that meet along a common facet. The geometric product supplies the orientation signs in both cases, including the sign of the squared direction in the interior product.

## Explicit leapfrog

For a free massless wave the geometric derivative vanishes on every cell. Each equation contains just one difference along time, so once the neighbouring values are known there is only one future value to determine.

When the field is known through the temporal row between `t = 1` and `t = 2`, face `xt01` already has its edges `x01`, `t01` and `t11`. The equation on that face therefore fixes the upper edge `x02`.

```text
 02==x02==12==x12==22

 ||       ||       ||
t01 xt01 t11 xt11 t21
 ||       ||       ||
 01==x01==11==x11==21
 ||       ||       ||
t00 xt00 t10 xt10 t20
 ||       ||       ||
 00==x00==10==x10==20
```

In the same row, the equation on `t11` uses the two faces `xt01` and `xt11` and the lower vertex `11` to determine the upper vertex `12`. All spatial edges and vertices at `t = 2` can be updated together.

The equations on this new spatial row now determine the next temporal row. At vertex `12` the only unknown edge is `t12` above it. At edge `x02` both endpoints and the face below are known, so the equation fixes the face `xt02` above it.

```text
 ||       ||       ||
t02 xt02 t12 xt12 t22
 ||       ||       ||

 02==x02==12==x12==22

 ||       ||       ||
t01 xt01 t11 xt11 t21
 ||       ||       ||
 01==x01==11==x11==21
 ||       ||       ||
t00 xt00 t10 xt10 t20
 ||       ||       ||
 00==x00==10==x10==20
```

In a periodic stencil [[notebook](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb)], `s` denotes the scalar component on vertices. The exterior difference `edx` looks forward along x, while the interior difference `idx` looks back. The corresponding time differences `edt` and `idt` appear on the left of each equation.

```python
# spatial cells updated from temporal cells
edt[s]  = -idx[xt]
edt[x]  = +edx[t]

# temporal cells updated from spatial cells
idt[xt] = -edx[s]
idt[t]  = +idx[x]
```

For example, `edt[x] = +edx[t]` updates `x01` to `x02` using the difference between `t11` and `t01`. The four lines run directly as Python in the notebook, where each assignment advances the component on the left at the rate on the right.

The equations on temporal cells update the spatial components, and the equations on spatial cells update the temporal components. This alternation gives an explicit leapfrog. Multiplication by t supplies an exterior time difference for every spatial blade and an interior time difference for every temporal blade. Both parts of the geometric product are needed to advance the whole field.

Because the two halves sit half a time step apart, the sum of their squared values can oscillate even in a lossless wave. Pairing each spatial value with its updated value and adding the squares of the temporal values gives a conserved quantity [[appendix](#appendix-conservation-stability-and-symmetry)]. Below the stability limit this sum bounds the wave amplitude.

## Grades, slices and the Yee scheme

Adding the y and z directions extends the four equations to sixteen. Each added direction contributes one spatial difference to every row, while each row still contains a single time difference.

A local term can enter the equation on a cell whenever its value there is already known. For a massive wave the geometric derivative equals the field on that cell multiplied by its mass. On a temporal edge, the equation updates the scalar at its upper vertex, so the term `mass * t` uses the value on that edge itself.

```python
# spatial cells updated from temporal cells
edt[s]    = -idx[xt]   - idy[yt]   - idz[zt]    + mass * t
edt[xy]   = -edx[yt]   + edy[xt]   - idz[xyzt]  + mass * xyt
edt[xz]   = -edx[zt]   + idy[xyzt] + edz[xt]    + mass * xzt
edt[yz]   = -idx[xyzt] - edy[zt]   + edz[yt]    + mass * yzt

edt[x]    = +edx[t]    - idy[xyt]  - idz[xzt]   - mass * xt
edt[y]    = +idx[xyt]  + edy[t]    - idz[yzt]   - mass * yt
edt[z]    = +idx[xzt]  + idy[yzt]  + edz[t]     - mass * zt
edt[xyz]  = +edx[yzt]  - edy[xzt]  + edz[xyt]   - mass * xyzt

# temporal cells updated from spatial cells
idt[xt]   = -edx[s]    + idy[xy]   + idz[xz]    + mass * x
idt[yt]   = -idx[xy]   - edy[s]    + idz[yz]    + mass * y
idt[zt]   = -idx[xz]   - idy[yz]   - edz[s]     + mass * z
idt[xyzt] = -edx[yz]   + edy[xz]   - edz[xy]    + mass * xyz

idt[t]    = +idx[x]    + idy[y]    + idz[z]     - mass * s
idt[xyt]  = +edx[y]    - edy[x]    + idz[xyz]   - mass * xy
idt[xzt]  = +edx[z]    - idy[xyz]  - edz[x]     - mass * xz
idt[yzt]  = +idx[xyz]  + edy[z]    - edz[y]     - mass * yz
```

Each spatial difference changes grade by one, just as the time difference does. At zero mass the even and odd grades therefore evolve independently. The first four rows of each half advance the even grades and the last four advance the odd grades. A nonzero mass couples the two groups.

The even grades comprise the scalar `s`, the six bivectors and the four-volume component `xyzt`. In the row for `idt[xt]`, an exterior difference of `s` and interior differences of `xy` and `xz` all contribute on the same x-edge. Both kinds of difference enter a single equation because the field spans several grades.

Restricting the massless field to bivectors sets `s` and `xyzt` to zero. In electromagnetism the spatial components `xy`, `xz` and `yz` represent the magnetic field. The components `xt`, `yt` and `zt` represent the electric field on the faces swept out by spatial edges. Their six updates are Faraday's law and the Ampère–Maxwell law in the Yee scheme [[notebook](../examples/electromagnetism/yee/yee.ipynb)].

```python
# magnetic faces updated from electric faces (Faraday)
edt[xy]   = -edx[yt]   + edy[xt]
edt[xz]   = -edx[zt]   + edz[xt]
edt[yz]   = -edy[zt]   + edz[yt]

# electric faces updated from magnetic faces (Ampère–Maxwell)
idt[xt]   = +idy[xy]   + idz[xz]
idt[yt]   = -idx[xy]   + idz[yz]
idt[zt]   = -idx[xz]   - idy[yz]
```

The other two equations still apply. The row that advanced `s` now requires the electric divergence to vanish, and the row that advanced `xyzt` requires the magnetic divergence to vanish. These are the two source-free Gauss laws.

The change in magnetic flux through the boundary of a cube is a sum of edge contributions from its six faces. Each edge occurs twice with opposite signs, so the sum vanishes. The same cancellation on the grid of neighbouring cell centres preserves the electric constraint. Both constraints therefore need only be imposed on the initial field.

<p align="center"><img src="https://media.numga.org/articles/yee-12baafa4.webp" alt="Two flat electromagnetic pulses crossing at right angles on a periodic cubical torus under the Yee scheme" width="192" /></p>

*Figure: two electromagnetic pulses crossing at right angles on a periodic cubical grid, stepped by the bivector slice of the leapfrog [[notebook](../examples/electromagnetism/yee/yee.ipynb)].*

## Compact directions

A partial derivative along an extra spatial direction can supply the mass term in the component equations. For example, the grid in x and t can be extended along a second spatial direction w. Joining the ends of that direction makes a loop that can be as short as two cells.

On a two-cell loop any field is a sum of two parts. One takes the same value on both cells and the other alternates in sign. The constant part has zero difference along w, so it propagates along x just as it did on the original grid.

For the alternating part, the next and previous values are both `-f` wherever the current value is `f`. The forward difference is therefore `-2 * f` and the backward difference is `+2 * f` before division by the cell width. With a width of `2 / m` the two derivatives become `-m * f` and `+m * f`.

The four rows for a massive wave on the original grid [[notebook](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb)] can now be compared directly with the four even components of a massless wave on the extended grid.

```python
# massive full algebra on x+ t-
edt[s]  = -idx[xt] + m * t
edt[x]  = +edx[t]  - m * xt
idt[xt] = -edx[s]  + m * x
idt[t]  = +idx[x]  - m * s

# massless even subalgebra on w+ x+ t- (two-cell compact w, weighted by m / 2)
edt[s]  = -idx[xt] - idw[wt]
edt[wx] = +edx[wt] - edw[xt]
idt[xt] = -edx[s]  - idw[wx]
idt[wt] = +idx[wx] - edw[s]
```

In the second block, setting `wt = -t` turns the first row's `-idw[wt]` into `+m * t`. Setting `wx = -x` gives the same correspondence for the other rows. The alternating part of a massless wave in two spatial dimensions thus obeys the massive wave equation in one spatial dimension.

Longer loops admit more ways for a wave to wind around them. On a loop of `n` cells of width `h`, the allowed winding numbers `k` run from zero to `n - 1`. Each winding contributes a mass of `2 * sin(pi * k / n) / h`. With frequency and wavenumber measured by the discrete differences, the squared frequency equals the squared wavenumber along x plus the squared mass. A staggered leapfrog example [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)] measures both contributions independently.

<p align="center"><img src="https://media.numga.org/articles/staggered_leapfrog_light_cone-1648f6d9.png" alt="Two spacetime x-t diagrams with space horizontal and time running upward: on the left, a green wave constant around a two-cell compact loop splits along 45-degree light-cone diagonals and wraps around the periodic ring; on the right, a winding massive wave alternates between its two leapfrog halves in red and blue while spreading slowly inside the light cone" width="611" /></p>

*Figure: spacetime diagrams with space horizontal and time upward on a periodic ring with a two-cell compact direction. A constant wave splits in green along 45-degree diagonals (left), while a winding massive wave alternates between its two leapfrog halves in red and blue inside that cone [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)].*

The equivalence holds even when the width of the compact cells varies along x. Widening the loop in one region lowers the local mass and makes a potential well for the alternating wave. A wave whose frequency lies between the two masses can propagate inside the well and decays outside it. The constant part crosses the same region undisturbed because its difference along w vanishes for every cell width.

<p align="center"><img src="https://media.numga.org/articles/staggered_leapfrog_compact_trap-eae81102.png" alt="Spacetime x-t diagram with space horizontal and time running upward over a central well of widened compact length marked by two vertical grey lines: a winding massive wave in red and blue stays trapped inside the well while a green constant massless wave crosses straight through along 45-degree diagonals" width="304" /></p>

*Figure: spacetime diagram over a central well of widened compact length marked by vertical grey lines, with space horizontal and time upward. The winding massive wave (red and blue) stays trapped inside the well, while the constant wave (green) crosses straight through along 45-degree diagonals unbent [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)].*

## Rotors on the edges

An electromagnetic potential enters the stencil through the differences between neighbouring values of a charged wave. Each vertex can have its own reference for measuring phase, so the two values must be expressed in a common frame before subtraction.

The horizontal edge `x00` of the spacetime grid [[section](#a-cubical-grid-of-spacetime)] runs from `00` to `10`. Its ordinary forward difference subtracts the near value at `00` from the far value at `10`. A rotor `link` on the edge first brings the far value into the frame at `00`, so `far - near` becomes `link * far - near`. Transport in the opposite direction uses the inverse rotor.

A change of the phase reference at `10` turns the far value and multiplies the link by the inverse turn at that end, so the two turns cancel. Changing the reference at `00` turns both terms together, so the difference transforms in the same way as the field at `00`.

A plane orthogonal to spacetime allows this rotation to take place on each cell. Its bivector commutes with every spacetime direction, so the rotation keeps the spatial and temporal halves separate. A scalar potential acts by the same principle on edges along time. The operators on the grid [[appendix](#appendix-operators-on-the-grid)] implement both kinds of transport for all grades.

Two paths between the same endpoints can accumulate different phase rotations. Following one path out and the other back gives a closed loop, and the product of its edge rotors determines the relative phase when the waves meet. The Aharonov–Bohm effect [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)] illustrates how a flux confined to the hole in a ring can change the interference on the ring itself.

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-a7ba5c67.webp" alt="Two panels of a wave packet splitting around a ring on a periodic cubical grid with the right panel mirrored so both meeting points face each other across the centre gap: a bright red constructive peak on the axis at zero enclosed flux on the left, shifting to a dark destructive null between red lobes at half a flux quantum on the right" width="528" /></p>

*Figure: edge-rotor transport around a ring enclosing zero flux (left) and half a flux quantum (right, mirrored so the two meeting points sit side by side across the centre gap). Every accessible face encloses zero flux, yet the loop product of edge rotors shifts the meeting point from a bright red constructive peak on the axis to a dark destructive null [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)].*

A model of the electron [[chapter](standard_model.md#an-electron)] uses two internal directions orthogonal to spacetime, where one supplies the mass direction and the two together span the plane of electromagnetic phase [[chapter](phase_and_rotation.md#an-internal-phase-plane)]. Both enter locally on each cell without changing the placement of the field components on the spacetime grid. Letting the charged wave source the edge potential in return yields a coupled two-way scheme on the same grid [[appendix](#appendix-two-way-field-coupling)].

## Conclusion

The spatial directions in each basis blade determine which neighbours contribute to the update. The presence of the time direction in the blade determines when its component is updated. In any number of spatial dimensions each equation still determines one future value, so the same explicit leapfrog advances fields of any grade or mixture of grades.

The choice of dimensions also determines which waves the grid can describe. A difference along a compact direction can appear as a mass in the remaining dimensions. A rotation in an internal plane can carry phase between neighbouring cells without changing the order in which they advance.

## Related work

The staggered electromagnetic time step was introduced by Yee [[reference](#ref-1)]. Formulating that step through discrete exterior calculus on a rectangular grid of spacetime shows it to be multisymplectic, with Gauss's law arising as the conserved momentum map of its gauge symmetry, as Stern, Tong, Desbrun and Marsden demonstrate [[reference](#ref-2)]. The outer part of the derivative and its adjugate through the duality map parallel the discrete exterior derivative and codifferential of discrete exterior calculus developed by Hirani [[reference](#ref-3)], whose Hodge star weighs a cell against its circumcentric dual cell.

A field with components on all the cells of a lattice is close to the staggered fermions of Kogut and Susskind [[reference](#ref-4)] and to lattice formulations of the Dirac–Kähler equation: discretizing that equation across all cell grades of a cubical lattice is developed by Becher and Joos [[reference](#ref-5)], while its relation to lattice fermion doubling through homology theory is analyzed by Rabin [[reference](#ref-6)]. Rotors on the edges parallel the link variables introduced in Wilson's lattice gauge theory [[reference](#ref-7)]. A real even element of spacetime as the value of a field parallels Hestenes's form of the Dirac equation [[reference](#ref-8)].

A waveguide provides a familiar parallel, since a mode that varies across the guide can propagate along it only above a cutoff frequency. In Kaluza–Klein theory, motion around a compact circle likewise appears as a mass in the remaining dimensions. In coframe gravity [[chapter](coframe_gravity.md#appendix-a-compact-fourth-spatial-dimension)], the wave can also change the circumference of the circle that sets its own cutoff frequency.

## Appendix: operators on the grid

The component stencil [[section](#grades-slices-and-the-yee-scheme)] and the operator implementation [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)] use the same neighbours. On an x-edge, for example, the massless equation for the x∧t component reads `idt[xt] = -edx[s] + idy[xy] + idz[xz]`. It takes one difference between vertices and two between faces.

The grid already records which vertices bound the edge and which faces share it. A single map, the coboundary `d`, takes the signed sum of the boundary values of each cell. On an edge it subtracts the value at the near vertex from the value at the far vertex. Reading the same incidences backwards collects the faces sharing the edge, with the sign each face assigns to the edge.

For comparison with the operator, writing the time factor first gives `tx = -xt`. The same row then reads `idt[tx] = edx[s] - idy[xy] - idz[xz]`. The first term is the coboundary on the edge. For the second, the edge bounds the face above it with a plus sign and the face below it with a minus sign. Subtracting their signed sum gives `-idy[xy]`. The two x∧z faces contribute `-idz[xz]` in exactly the same way.

### Values on spatial cells

When a field is stored on a spatial grid, each cell already specifies the spatial part of its blade. The remaining factors describe time and any internal directions. The algebra `t- s+ a+`, for instance, adds two internal directions beside time, where `s` denotes a basis direction rather than the scalar coefficient of the component stencil.

For a field of even total grade, the remaining factors have even grade on vertices and faces and odd grade on edges and cubes. Factoring out a t on every odd-dimensional spatial cell makes the stored value even on every cell. The molecular orbitals example [[notebook](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb)] uses this representation.

The interior differences depend on how the values on each cell are paired. In `t- s+ a+`, conjugating an even value by t reverses the signs of its components containing t. That sign flip compensates for the negative square of t, so each component contributes its square with a positive sign.

The resulting duality map [[chapter](complementarity.md)] converts the adjugate [[chapter](adjugate.md)] of the coboundary into a map back from cells to their facets. Subtracting this map, the codifferential, gives the two kinds of difference in the x-edge equation. For uniform cell width `spacing`, `Even` represents the identity on the even values and `N[k]` counts the spatial cells of dimension `k`.

```python
duality = (t >> Even).dual_inverse()                               # [] Even- <- Even+
coboundary = d * Even                                              # Even+[N[k + 1]] <- Even+[N[k]]
codifferential = duality.inverse()(duality(coboundary).adjugate()) # Even+[N[k - 1]] <- Even+[N[k]]
derivative = (coboundary - codifferential) / spacing               # Even+[N[k]] <- Even+[N[j]]
```

The derivative is a field map [[chapter](fields.md)]. Its block for cells of dimension `k` collects contributions from their facets and from the cells they bound. These have dimension `j = k - 1` and `j = k + 1`, respectively.

<p align="center"><img src="https://media.numga.org/articles/fine_structure_double_well_blocks_flux_2_bound_states_16-80c74cef.png" alt="Six bound states of a relativistic field in a double harmonic well, produced directly by the staggered grid operator" width="328" /></p>

*Figure: six bound states of a relativistic field in a double harmonic well, produced directly by the staggered grid operator [[notebook](../examples/standard_model/fine_structure/fine_structure.ipynb)].*

### The two halves of the leapfrog

The stored values still have to be separated into components at whole and half time steps. Conjugation by t distinguishes components with and without a time factor. On odd-dimensional cells the implicit t reverses that distinction, so the cell parity supplies a second sign. The product `split` is positive on the spatial half and negative on the temporal half.

The derivative maps each half into the other. A local mass term that exchanges the same halves can be included in the rate, as in a Zitterbewegung example [[notebook](../examples/standard_model/compactified_mass/zitterbewegung.ipynb)]. Here the spatial half advances first, and `step` is the duration of a time step.

```python
split = parity * (t * Even * t.inverse())                          # Even+[N[k]] <- Even+[N[k]]
spatial = 0.5 * (field + split(field))                             # Even+[N[k]]
temporal = 0.5 * (field - split(field))                            # Even+[N[k]]

# One leapfrog step: update spatial from temporal, then temporal from spatial.
spatial = spatial + step * rate(temporal)                          # Even+[N[k]]
temporal = temporal + step * rate(spatial)                         # Even+[N[k]]
```

### Transport across edges

For a charged wave each cell takes its phase reference from the vertex at its lower corner. While facets sharing that corner already sit in the cell's frame, each opposite facet connects to that corner through one edge. The gauged coboundary [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)] applies the rotor on that edge to the facet value before taking the signed sum.

In the plane `sa` the rotation acts by left multiplication. With one phase angle per edge, `links * Even` gives the corresponding collection of maps on the stored values. The adjugate then supplies the inverse transport in the return contribution to each facet.

```python
links = (angles * sa).exp()                                        # Rotor+[N[1]]
covariant = ChainMap.coboundary(cubical, links * Even)             # Even+[N[k + 1]] <- Even+[N[k]]
codifferential = duality.inverse()(duality(covariant).adjugate())  # Even+[N[k - 1]] <- Even+[N[k]]
derivative = (covariant - codifferential) / spacing                # Even+[N[k]] <- Even+[N[j]]
```

A scalar potential rotates the field along the time edges, where the update values for each half sit halfway between its old and new times. Applying half the rotation before adding the spatial contribution brings both terms to that intermediate time, and the remaining half carries their sum to the new time.

```python
half_turns = (sa * (-0.5 * step * potential)).exp()                      # Rotor+[N[k]]
spatial = half_turns * (half_turns * spatial + step * rate(temporal))    # Even+[N[k]]
temporal = half_turns * (half_turns * temporal + step * rate(spatial))   # Even+[N[k]]
```

## Appendix: conservation, stability and symmetry

The conservation laws of the leapfrog depend on the relation between the two updates. On a periodic grid the spatial derivative [[appendix](#appendix-operators-on-the-grid)] is the coboundary minus its adjoint in the positive pairing of cell values. Moving the derivative from one side of the pairing to the other therefore reverses its sign. The same holds with spatial link rotors because the return contribution uses the inverse rotation.

The argument assumes a fixed rate that reverses sign under this exchange and maps each half of the field into the other. The staggered leapfrog example [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)] checks both properties with spatially varying mass and magnetic links. The pairing of two fields `a` and `b` is the scalar part of `duality(a) & b` summed over all cells.

### The conserved quantity

The spatial and temporal components are sampled half a step apart. When the spatial half advances first, its old and new values straddle the time of the temporal half. Pairing these two spatial values and adding the squared norm of the temporal half therefore gives a quantity centred at that time.

In the component stencil [[notebook](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb)], this amounts to multiplying each spatial component by its updated value and squaring each temporal component. In operator notation, `u0` and `u1` denote the spatial half before and after its update, while `v0` and `v1` denote the temporal half. The same invariant can be centred at either half-step.

```python
u1 = u0 + step * rate(v0)                                      # Even+[N[k]]
v1 = v0 + step * rate(u1)                                      # Even+[N[k]]
before = ((duality(u0) & u1) + (duality(v0) & v0)).select[0]   # [] Scalar+
after  = ((duality(u1) & u1) + (duality(v0) & v1)).select[0]   # [] Scalar+
```

Because `duality` is symmetric on the scalar part, `after - before` equals the scalar part of `(duality(u1) & (u1 - u0)) + (duality(v0) & (v1 - v0))`. Substituting the two updates gives `step` times `(duality(u1) & rate(v0)) + (duality(v0) & rate(u1))`, which vanishes because moving `rate` across the pairing reverses its sign. Repeating the argument with the halves exchanged gives conservation over a full step.

With a fixed scalar potential, the rotations along time [[appendix](#transport-across-edges)] enter the two squared terms. For each half `a`, the pairing becomes `duality(a) & (half_turns * a)`, while the cross term between the halves stays the same.

### Symplectic pairing

The leapfrog with a fixed skew-adjoint rate also preserves an antisymmetric pairing between two solutions. The first term pairs the spatial part of one solution with the rate of the temporal part of the other. The second interchanges the solutions and enters with the opposite sign.

During the spatial update both terms gain the same pairing of the two temporal rates. During the temporal update the sign reversal gives the same cancellation between the two spatial rates. This antisymmetric pairing is nondegenerate on the oscillating modes, so the leapfrog is symplectic there.

### Stability

In the absence of temporal rotations, a mode of rate `w` has a positive definite conserved quantity when `w * step < 2`. The invariant degenerates at the limit and becomes indefinite beyond it, so it can remain constant while the wave grows.

On a uniform grid each axis contributes at most `4 / spacing ** 2` to the squared rate of a free wave. A wave alternating in sign from cell to cell along every axis attains this bound. In `n_dim` spatial dimensions this gives the Courant limit `spacing / sqrt(n_dim)` for a massless wave of unit speed. A uniform mass adds `mass ** 2` to the squared rate and shortens the maximum stable step.

### Gauss constraints and gauge covariance

The Yee updates [[section](#grades-slices-and-the-yee-scheme)] preserve both divergences because the boundary of a boundary vanishes. The coboundary applied twice gives zero, and its adjoint has the same property. This accounts for the two cancellations in the magnetic and electric updates.

For a charged wave the two paths around a face can transport a value by different rotations. Their difference measures the effect of the enclosed flux, so a gauged coboundary need not square to zero.

Gauge covariance follows instead from the two ends of each edge. If `tail` and `head` are the changes of phase reference at its near and far ends, the new link is `tail * link * head.reverse()`. The far turn cancels when the link acts on the changed field. The remaining turn acts on the whole difference and the inverse link gives the corresponding result in the other direction. Advancing the field with the transformed links therefore gives the transformed result of the original step.

### Numerical checks

The component and operator implementations admit independent checks on periodic grids. Each notebook below gives the setup and the measured quantities.

| Property | Verified behaviour | Example notebook |
| --- | --- | --- |
| Conserved norm | Shifted squared norm stays constant in one, two and three dimensions | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb), [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |
| Any grade | Even, odd and full fields stepped by the same lines | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb), [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |
| Scalar potential | Including the temporal rotations restores conservation in a potential well | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb) |
| Stability limit | Bounded below the step limit, growing above | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb) |
| Change of gauge and flux | Changing the gauge preserves the loop rotation and transforms the wave accordingly | [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) |
| Yee slice and Gauss's law | Yee update preserves the electric divergence | [Yee scheme](../examples/electromagnetism/yee/yee.ipynb) |
| Compact mass | Alternating mode on two cells reproduces the massive wave | [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |
| Two-way self-field coupling | Conserved norm, discrete Gauss's law and bounded closed-cavity energy under radiative feedback | [self-interacting electron](../examples/standard_model/self_field/self_field.ipynb) |

## Appendix: two-way field coupling

When a charged wave acts back on the electromagnetic field that transports it, the potential on every edge evolves together with the matter field. Both fields already occupy the same cubical grid. The matter wave lives across all cell grades, the vector potential `potential` and electric field `electric` live on edges, the magnetic field `magnetic = (d[1] * potential) / spacing` lives on faces, and the charge density `charge_density` lives on vertices.

The potential on an edge determines how the matter wave is transported across that edge. Conversely, varying the discrete matter energy with respect to the edge potential determines the electric current carried across it. The current therefore arises directly from the transport map and lands on the Yee edges where Maxwell's equations require it, without interpolating between separate grids.

### Exact variational edge current

In temporal gauge, scalar potentials on time edges are absorbed into the spatial edge potential. The discrete Hamiltonian combines the gauged spatial derivative with the local mass term and any external potential well. Varying this energy with respect to each edge potential produces the discrete Noether edge current through `ChainMap.coboundary_edge_pairing`, evaluated at the midpoint state `mid`.

```python
links = (charge * spacing * potential * sa).exp()                                                # Rotor+[N[1]]
edge_flux = ChainMap.coboundary_edge_pairing(cubical, duality(mid), mid, links * Even).select[0] # Scalar+[N[1]]
current = (2.0 * charge / (spacing ** n_dim)) * edge_flux                                        # Scalar+[N[1]]
```

Because each cell takes its phase reference from its lower corner [[appendix](#transport-across-edges)], summing the charge of all cells sharing a lower corner gives the vertex charge density `charge_density`. Since `current` is the exact discrete variation of the gauged Hamiltonian, `(d[0].adjugate() * current) / spacing` equals the time derivative of `charge_density` at every vertex. Applying the discrete divergence `-(d[0].adjugate() * ...) / spacing` to the Yee electric update cancels the magnetic curl because `d[0].adjugate() * d[1].adjugate() == 0`, leaving `+(d[0].adjugate() * current) / spacing`. Discrete Gauss's law `-(d[0].adjugate() * electric) / spacing == charge_density` therefore holds at every step after a single initial Poisson solve.

### Coupled midpoint and Yee step

To advance the coupled system reversibly, each step splits symmetrically around the midpoint edge potential. The potential first drifts by half a step under the electric field. At that midpoint potential, `advance_electron` steps the matter wave by a unitary implicit-midpoint update on the skew-adjoint generator and returns `current` evaluated at the midpoint state. The electric field then takes a full Yee kick from the midpoint magnetic curl and `current`, and the potential finishes its second half drift.

```python
potential_half = potential - 0.5 * step * electric                                          # Scalar+[N[1]]
next_electron, current = advance_electron(electron, potential_half)                         # Even+[N[k]], Scalar+[N[1]]
magnetic_half = (d[1] * potential_half) / spacing                                           # Scalar+[N[2]]
electric_step = electric + step * ((d[1].adjugate() * magnetic_half) / spacing - current)   # Scalar+[N[1]]
next_potential = potential_half - 0.5 * step * electric_step                                # Scalar+[N[1]]
```

In a closed periodic cavity with no damping, this composition is time-reversible, conserves electron norm, preserves discrete Gauss's law to floating-point round-off at every vertex and keeps total electron plus electromagnetic energy bounded in small oscillations without secular drift.

### Gauss-preserving absorbing boundary

Studying open-space radiation on a finite periodic grid requires absorbing outgoing waves near the rim without distorting the static longitudinal electric tail of a bound charge. A discrete Helmholtz projection `transverse_edges` splits `electric_step` into its divergence-free transverse part `e_trans` and its longitudinal part `electric_step - e_trans`, isolating radiating waves from the static Coulomb field.

Multiplying `e_trans` by a spatially varying damping factor `damp` destroys its divergence-free character wherever `damp` varies with position, which would inject spurious charge into the absorbing rim. Applying `transverse_edges` a second time removes that gradient component while leaving the longitudinal field untouched.

```python
e_trans = transverse_edges(cubical, spacing, electric_step)                                     # Scalar+[N[1]]
next_electric = (electric_step - e_trans) + transverse_edges(cubical, spacing, damp * e_trans)  # Scalar+[N[1]]
```

Using `next_electric` in place of `electric_step` for the final half drift preserves the vertex divergence of `electric_step` at every vertex, so discrete Gauss's law holds inside the absorbing rim while transverse radiation leaves the box monotonically. The planar self-interacting electron calculation [[notebook](../examples/standard_model/self_field/self_field.ipynb)] walks through the complete two-dimensional scheme, verifying norm conservation, bounded closed-cavity energy exchange, closed-cavity discrete Gauss's law, electrostatic swelling and radiative relaxation into an absorbing rim.

## Companion documents

- [Discrete differential geometric algebra](ddga.md): calculus and physics on simplicial topologies built from the simplex gradient.
- [Complementarity](complementarity.md): regressive pairings, duality maps and adjugates across geometry and physics.
- [Phase and rotation](phase_and_rotation.md): separating electromagnetic gauge phase from spacetime rotations and rest oscillation.
- [The Standard Model](standard_model.md): a fourteen-dimensional wave model of gauge fields and fermions where this method finds application.

## References

1. <a id="ref-1"></a>[*Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media*](https://doi.org/10.1109/TAP.1966.1138693) (Kane S. Yee, *IEEE Transactions on Antennas and Propagation* 14, 302–307, 1966).
2. <a id="ref-2"></a>[*Geometric Computational Electrodynamics with Variational Integrators and Discrete Differential Forms*](https://arxiv.org/pdf/0707.4470) (Ari Stern, Yiying Tong, Mathieu Desbrun and Jerrold E. Marsden, in *Geometry, Mechanics, and Dynamics*, Fields Institute Communications 73, 437–475, 2015; arXiv:0707.4470).
3. <a id="ref-3"></a>[*Discrete Exterior Calculus*](https://doi.org/10.7907/ZHY8-V329) (Anil N. Hirani, PhD thesis, California Institute of Technology, 2003).
4. <a id="ref-4"></a>[*Hamiltonian formulation of Wilson's lattice gauge theories*](https://doi.org/10.1103/PhysRevD.11.395) (John Kogut and Leonard Susskind, *Physical Review D* 11, 395–408, 1975) and [*Lattice fermions*](https://doi.org/10.1103/PhysRevD.16.3031) (Leonard Susskind, *Physical Review D* 16, 3031–3039, 1977).
5. <a id="ref-5"></a>[*The Dirac–Kähler equation and fermions on the lattice*](https://doi.org/10.1007/BF01614426) (P. Becher and H. Joos, *Zeitschrift für Physik C* 15, 343–365, 1982).
6. <a id="ref-6"></a>[*Homology theory of lattice fermion doubling*](https://doi.org/10.1016/0550-3213(82)90434-5) (Jeffrey M. Rabin, *Nuclear Physics B* 201, 315–332, 1982).
7. <a id="ref-7"></a>[*Confinement of quarks*](https://doi.org/10.1103/PhysRevD.10.2445) (Kenneth G. Wilson, *Physical Review D* 10, 2445–2459, 1974).
8. <a id="ref-8"></a>[*Real Spinor Fields*](https://davidhestenes.net/geocalc/pdf/RealSpinorFields.pdf) (David Hestenes, *Journal of Mathematical Physics* 8, 798–808, 1967).
