# Discrete geometric waves

This document describes a staggered-grid method for stepping first-order wave equations in geometric algebra. Each component of a field occupies the cell of a cubical grid spanned by its basis blade, so the same explicit time step advances fields of any grade or combination of grades in any number of dimensions.

Multiplying the field by a vector of discrete partial derivatives yields a symplectic leapfrog whose two halves advance in turn using only immediate neighbours. The step preserves a discrete quadratic invariant, admits gauge coupling through rotors on grid edges, and generalizes through incidence operators to non-cubical spatial topologies.

<p align="center"><img src="https://media.numga.org/articles/molecular_orbitals_2p_gallery-f69f1f5d.webp" alt="Four three-dimensional relativistic bound states evolving in real time on a periodic cubical grid, coloured by their geometric components" width="322" /></p>

*Figure: four three-dimensional relativistic bound states evolving in real time on a periodic cubical grid, coloured by their geometric components [[notebook](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb)].*

## A cubical grid of spacetime

On a cubical grid of spacetime, each basis blade specifies the dimension and orientation of a cell. In the spacetime plane `x+ t-`, for example, the scalar component of a field sits on vertices. The x and t components sit on horizontal and vertical edges, respectively, and the x∧t component sits on rectangular faces.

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

The geometric derivative multiplies the field from the left by a vector of partial derivatives. On a cubical grid, each partial derivative takes a finite difference along its own axis and divides by the cell width in that direction.

The t component on edge `t10` contributes to two faces and two vertices. Multiplication by x gives x∧t, so the difference along x contributes to faces. The value on `t10` enters with a plus sign on the face `xt00` to its left and a minus sign on `xt10` to its right. Along time, taking the difference gives opposite signs at the two endpoints `10` and `11`, while `t * t == -1` sets the overall sign of that contribution.

A direction absent from a blade raises its grade by one, and the resulting exterior difference compares values on opposite facets of a cell. A direction already present in the blade lowers its grade by one, so the interior difference compares values on the two cells that meet along a common facet. The geometric product supplies the orientation signs in both cases, including the sign of the squared direction in the interior product.

## Explicit leapfrog

For a free massless wave, the geometric derivative vanishes on every cell. Each equation contains just one difference along time, so once the neighbouring values are known there is only one future value to determine.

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

The equations on this new spatial row then determine the next temporal row. At vertex `12`, the only unknown edge is `t12` extending forward in time. At edge `x02`, both endpoints and the earlier face `xt01` are known, so the equation fixes the next face `xt02`.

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

In a periodic stencil [[notebook](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb)], `s` denotes the scalar component on vertices. Along space, the exterior difference `edx` looks forward along x while the interior difference `idx` looks back. Along time, both `edt` and `idt` step forward and sit on the left of each equation.

```python
# spatial cells updated from temporal cells
edt[s]  = -idx[xt]
edt[x]  = +edx[t]

# temporal cells updated from spatial cells
idt[xt] = -edx[s]
idt[t]  = +idx[x]
```

Both time differences advance their target component forward by one time step. On a temporal cell, `edt` updates the spatial slice across it from the previous slice to the next, whereas on a spatial cell, `idt` updates the temporal slice across it from the previous slice to the next. For example, `edt[x] = +edx[t]` updates `x01` to `x02` using the spatial difference between `t11` and `t01`. Setting mass to zero in the notebook's bracket stencil runs these four lines directly as Python, advancing the component on the left at the rate on the right.

The equations on temporal cells update the spatial components, and the equations on spatial cells update the temporal components. Multiplication by t supplies an exterior time difference for every spatial blade and an interior time difference for every temporal blade, so both parts of the geometric product are needed to advance the whole field in an explicit leapfrog.

Because the two halves sit half a time step apart, the plain sum of their squared values oscillates even in a lossless wave. Pairing each spatial value with its updated value and adding the squared temporal values forms a centred quadratic quantity for one solution that stays exactly constant at every step [[appendix](#appendix-the-conserved-quadratic-quantity)]. Below the stability limit, this invariant stays positive and bounds the wave amplitude [[appendix](#appendix-stability)].

The same leapfrog also preserves a separate antisymmetric pairing between any two distinct solutions [[appendix](#appendix-symplectic-pairing)]. That pairing combines one solution's spatial half with the spatial update driven by the other solution's temporal half, then subtracts the reversed pairing. Exchanging the two solutions flips its sign, so on every oscillating mode the update preserves signed phase-space area and is symplectic there.

## Grades, slices and the Yee scheme

Adding the y and z directions extends the four massless equations to sixteen. Every added spatial direction contributes one spatial difference to each row, while every row still contains a single time difference.

```python
# spatial cells updated from temporal cells
edt[s]    = -idx[xt]   - idy[yt]   - idz[zt]
edt[xy]   = -edx[yt]   + edy[xt]   - idz[xyzt]
edt[xz]   = -edx[zt]   + idy[xyzt] + edz[xt]
edt[yz]   = -idx[xyzt] - edy[zt]   + edz[yt]

edt[x]    = +edx[t]    - idy[xyt]  - idz[xzt]
edt[y]    = +idx[xyt]  + edy[t]    - idz[yzt]
edt[z]    = +idx[xzt]  + idy[yzt]  + edz[t]
edt[xyz]  = +edx[yzt]  - edy[xzt]  + edz[xyt]

# temporal cells updated from spatial cells
idt[xt]   = -edx[s]    + idy[xy]   + idz[xz]
idt[yt]   = -idx[xy]   - edy[s]    + idz[yz]
idt[zt]   = -idx[xz]   - idy[yz]   - edz[s]
idt[xyzt] = -edx[yz]   + edy[xz]   - edz[xy]

idt[t]    = +idx[x]    + idy[y]    + idz[z]
idt[xyt]  = +edx[y]    - edy[x]    + idz[xyz]
idt[xzt]  = +edx[z]    - idy[xyz]  - edz[x]
idt[yzt]  = +idx[xyz]  + edy[z]    - edz[y]
```

Viewed as a block, the sixteen rows make two independent structures visible at a glance. First, the presence or absence of t divides the rows into the upper spatial half (`edt`) and the lower temporal half (`idt`), setting the order of the leapfrog. Second, every spatial and temporal difference changes grade by one, so at zero mass the even grades (the first four rows of each half) and the odd grades (the last four rows of each half) never mix.

Tracing one representative row shows how the geometric product combines grades inside a single update. The even grades comprise the scalar `s`, the six bivectors and the four-volume component `xyzt`. In the row for `idt[xt]`, an exterior difference of `s` and interior differences of `xy` and `xz` all meet on the same x-edge because the field spans grades zero and two together [[appendix](#appendix-operators-on-the-grid)].

Restricting the massless even field to bivectors sets `s` and `xyzt` to zero. In electromagnetism, the spatial components `xy`, `xz` and `yz` represent the magnetic field, while the components `xt`, `yt` and `zt` represent the electric field on faces swept out by spatial edges. Their six surviving updates are Faraday's law and the Ampère–Maxwell law in the Yee scheme [[notebook](../examples/electromagnetism/yee/yee.ipynb)].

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

The other two even equations remain active as constraints. The row that updated `s` now requires the electric divergence to vanish, and the row that updated `xyzt` requires the magnetic divergence to vanish. These are the two source-free Gauss laws.

The change in magnetic flux through the boundary of a cube sums edge contributions from its six faces, and each edge enters twice with opposite signs so the total cancels. The same cancellation on the dual grid of neighbouring cell centres preserves the electric divergence [[appendix](#appendix-gauss-constraints-and-gauge-covariance)]. Both constraints therefore need only be satisfied by the initial field.

<p align="center"><img src="https://media.numga.org/articles/yee-12baafa4.webp" alt="Two flat electromagnetic pulses crossing at right angles on a periodic cubical torus under the Yee scheme" width="192" /></p>

*Figure: two electromagnetic pulses crossing at right angles on a periodic cubical grid, stepped by the bivector slice of the leapfrog [[notebook](../examples/electromagnetism/yee/yee.ipynb)].*

## Compact directions

A local mass term can enter any row of the stencil whenever the component it multiplies is already known at that cell's time. For a massive wave, the geometric derivative equals the field on that cell multiplied by its mass `m`, coupling even and odd grades while keeping each half explicit. On a temporal edge, for instance, updating the scalar at the upper vertex adds `+ m * t` using the value on that edge itself.

A partial derivative along an extra spatial direction supplies this exact mass term without adding any new kind of coupling. Extending the `x+ t-` grid along a second spatial direction w and joining the ends of w forms a compact loop that can be as short as two cells.

On a two-cell loop, any field splits into a constant part taking the same value on both cells and an alternating part flipping sign between them. The constant part has zero difference along w and propagates along x just as on the original grid.

For the alternating part, both the next and previous neighbours along w equal `-f` wherever the current value is `f`. Before dividing by cell width, the forward difference is therefore `-2 * f` and the backward difference is `+2 * f`. Choosing a cell width of `2 / m` turns those two differences into `-m * f` and `+m * f`.

Adding the direction w also changes how grades pair up. Multiplying the original odd blades x and t by w turns them into the even bivectors `wx` and `wt`. The four even components `s`, `wx`, `xt` and `wt` on `w+ x+ t-` therefore span the same four degrees of freedom as the full algebra `s`, `x`, `xt` and `t` on `x+ t-`. The four massive rows on `x+ t-` [[notebook](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb)] can then be compared term by term with the four massless even rows on `w+ x+ t-`.

```python
# massive full algebra on x+ t-
edt[s]  = -idx[xt] + m * t
edt[x]  = +edx[t]  - m * xt
idt[xt] = -edx[s]  + m * x
idt[t]  = +idx[x]  - m * s

# massless even subalgebra on w+ x+ t- (two-cell compact w, width 2 / m)
edt[s]  = -idx[xt] - idw[wt]
edt[wx] = +edx[wt] - edw[xt]
idt[xt] = -edx[s]  - idw[wx]
idt[wt] = +idx[wx] - edw[s]
```

In the alternating sector, `edw[f] = -m * f` and `idw[f] = +m * f`. Identifying `wt = -t` and `wx = -x` then matches every term across all four rows.

In the first and third rows, `-idw[wt]` becomes `+m * t` and `-idw[wx]` becomes `+m * x`. In the second and fourth rows, `-edw[xt]` becomes `+m * xt` and `-edw[s]` becomes `+m * s`, so negating both sides recovers `edt[x] = +edx[t] - m * xt` and `idt[t] = +idx[x] - m * s`. The alternating sector of a massless even wave in two spatial dimensions thus matches the complete massive wave equation in one spatial dimension term for term, as well as in its dispersion relation.

Longer compact loops admit higher winding modes. On a loop of `n` cells of width `h`, the allowed winding numbers `k` run from zero to `n - 1`, and each winding contributes a mass of `2 * sin(pi * k / n) / h`. With frequency and wavenumber measured by the discrete differences, the squared frequency equals the squared wavenumber along x plus the squared mass, as verified directly in a staggered leapfrog example [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)].

<p align="center"><img src="https://media.numga.org/articles/staggered_leapfrog_light_cone-1648f6d9.png" alt="Two spacetime x-t diagrams with space horizontal and time running upward: on the left, a green wave constant around a two-cell compact loop splits along 45-degree light-cone diagonals and wraps around the periodic ring; on the right, a winding massive wave alternates between its two leapfrog halves in red and blue while spreading slowly inside the light cone" width="611" /></p>

*Figure: spacetime diagrams with space horizontal and time upward on a periodic ring with a two-cell compact direction. A constant wave splits in green along 45-degree diagonals (left), while a winding massive wave alternates between its two leapfrog halves in red and blue inside that cone [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)].*

The equivalence holds even when the width of the compact cells varies along x. Widening the loop in one region lowers the local mass and creates a potential well for the alternating wave. A wave whose frequency lies between the inner and outer masses propagates inside the well and decays outside it, while the constant part crosses the same region undisturbed because its difference along w vanishes for every cell width.

<p align="center"><img src="https://media.numga.org/articles/staggered_leapfrog_compact_trap-eae81102.png" alt="Spacetime x-t diagram with space horizontal and time running upward over a central well of widened compact length marked by two vertical grey lines: a winding massive wave in red and blue stays trapped inside the well while a green constant massless wave crosses straight through along 45-degree diagonals" width="304" /></p>

*Figure: spacetime diagram over a central well of widened compact length marked by vertical grey lines, with space horizontal and time upward. The winding massive wave (red and blue) stays trapped inside the well, while the constant wave (green) crosses straight through along 45-degree diagonals unbent [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)].*

## Rotors on the edges

An electromagnetic potential enters the stencil through the differences between neighbouring values of a charged wave. Because each vertex can carry its own local reference for phase, two neighbouring values must be brought into a common frame before they are subtracted.

The horizontal edge `x00` of the spacetime grid [[section](#a-cubical-grid-of-spacetime)] runs from `00` to `10`. Its ordinary forward difference subtracts the near value at `00` from the far value at `10`. Placing a rotor `link` on that edge brings the far value into the frame at `00` first, turning `far - near` into `link * far - near`, while transport in the opposite direction applies the inverse rotor.

Changing the phase reference at `10` turns the far value and multiplies `link` by the inverse turn at that end, so the two turns cancel. Changing the reference at `00` turns both terms together, so the transported difference transforms with the field at `00`.

A plane orthogonal to spacetime lets this rotation act locally on every cell. Because its bivector commutes with every spacetime direction, the edge rotation preserves the separation between spatial and temporal halves. A scalar potential acts by the same principle on edges along time. Both spatial link rotors and temporal half-turns enter the grid operators [[appendix](#appendix-operators-on-the-grid)] across all grades [[appendix](#appendix-spatial-and-temporal-gauge-transport)].

Two paths between the same endpoints can accumulate different phase rotations. Following one path out and the other back forms a closed loop whose ordered product of edge rotors determines the relative phase when waves recombine. The Aharonov–Bohm effect [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)] illustrates how magnetic flux confined inside a ring's hole shifts interference on the ring itself even where every accessible face encloses zero flux.

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-a7ba5c67.webp" alt="Two panels of a wave packet splitting around a ring on a periodic cubical grid with the right panel mirrored so both meeting points face each other across the centre gap: a bright red constructive peak on the axis at zero enclosed flux on the left, shifting to a dark destructive null between red lobes at half a flux quantum on the right" width="528" /></p>

*Figure: edge-rotor transport around a ring enclosing zero flux (left) and half a flux quantum (right, mirrored so the two meeting points sit side by side across the centre gap). Every accessible face encloses zero flux, yet the loop product of edge rotors shifts the meeting point from a bright red constructive peak on the axis to a dark destructive null [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)].*

A model of the electron [[chapter](standard_model.md#an-electron)] uses two internal directions orthogonal to spacetime, where one supplies the mass direction and the two together span the plane of electromagnetic phase [[chapter](phase_and_rotation.md#an-internal-phase-plane)]. Both enter locally on each cell without changing how field components sit on the spacetime grid.

With prescribed edge rotors, the matter update remains an explicit leapfrog. When the charged wave sources the edge potentials in return, varying the matter energy supplies exact edge currents [[appendix](#appendix-two-way-field-coupling)]. The coupled system then advances by an implicit midpoint matter update paired with a Yee step on the same grid [[appendix](#appendix-coupled-midpoint-and-yee-step)].

## Beyond cubical grids

While the component stencil rows rely on Cartesian axes, the underlying operator construction does not require a cubical grid. The x-edge in `idt[xt]` illustrates why: its update combines one difference from its two endpoint vertices with two differences from its incident faces.

On any spatial cell topology, including the simplicial triangulations of discrete differential geometric algebra [[chapter](ddga.md)], an edge still connects two endpoints and bounds its incident faces. Combinatorial incidence still supplies those neighbours, while positive cell weights account for non-uniform cell geometry.

Subtracting the weighted adjugate of the coboundary produces a skew-adjoint discrete derivative that couples adjacent cell degrees (`V`, `E`, `F`, `T`) on arbitrary topologies. Whenever a field splits into two halves mapped into one another by that generator, whether by cell parity or by an internal phase plane, the same weighted skew-adjoint operator drives alternating explicit updates beyond cubical grids [[appendix](#appendix-extending-beyond-cubical-grids)].

## Conclusion

On a cubical grid of spacetime, the spatial directions in each basis blade determine which neighbouring cells couple, while the presence of the time direction determines which half of the leapfrog advances the component. Across arbitrary grades and dimensions, each equation isolates one future value, yielding an explicit staggered update that preserves both a centred quadratic invariant and a symplectic pairing.

Additional dimensions and internal planes extend the same geometric construction without altering the staggering order. A compact spatial direction reproduces the complete massive wave equation, and edge rotors in an internal plane supply gauge transport. Expressing that derivative through incidence coboundaries and their weighted adjugates carries the same alternating construction beyond cubical grids onto general spatial topologies.

## Companion documents

- [Discrete differential geometric algebra](ddga.md): calculus and physics on simplicial topologies built from the simplex gradient.
- [Complementarity](complementarity.md): regressive pairings, duality maps and adjugates across geometry and physics.
- [Phase and rotation](phase_and_rotation.md): separating electromagnetic gauge phase from spacetime rotations and rest oscillation.
- [The Standard Model](standard_model.md): a fourteen-dimensional wave model of gauge fields and fermions where this method finds application.
- [Fields and field maps](fields.md): coupled site axes, combinatorial topologies and the assembly of local maps into global operators.
- [The direction of mass](direction_of_mass.md): fermion binding from spatial variation of the internal mass direction at constant rest mass.

## Appendix: operators on the grid

The component stencil [[section](#grades-slices-and-the-yee-scheme)] and the operator implementation [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)] couple the same neighbours. On an x-edge, for example, the massless equation for the x∧t component reads `idt[xt] = -edx[s] + idy[xy] + idz[xz]`, combining one difference between vertices with two differences between faces.

The grid already records which vertices bound each edge and which faces share it. One combinatorial map, the coboundary `d`, takes the signed sum of the boundary values of each cell: on an edge it subtracts the near vertex value from the far vertex value. Reading the same incidences backwards collects the faces sharing an edge, weighted by the sign each face assigns to that edge.

Writing the time factor first gives `tx = -xt`, so the x-edge row reads `idt[tx] = edx[s] - idy[xy] - idz[xz]`. The first term is the coboundary `d` evaluated on the edge. For the second term, the edge bounds the face in the `+y` direction with a plus sign and the face in the `-y` direction with a minus sign, so subtracting their signed sum gives `-idy[xy]`. The two x∧z faces contribute `-idz[xz]` in the same way. Storing these cell values in one uniform internal algebra and separating the two leapfrog halves follows directly from this operator view [[appendix](#values-on-spatial-cells)].

<a id="values-on-spatial-cells"></a>

## Appendix: spatial-cell storage and the leapfrog split

When a field is stored on a spatial grid, each cell already specifies the spatial part of its blade, while the stored value holds time and any internal directions. The algebra `t- s+ a+`, for instance, adjoins two internal directions to time, where `s` denotes a basis direction rather than the scalar coefficient of the component stencil.

For a field of even total grade, the stored factors have even grade on vertices and faces and odd grade on edges and cubes. Factoring out one `t` on every odd-dimensional spatial cell makes the stored value an `Even` element on every cell, as in a molecular orbitals example [[notebook](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb)].

Two distinct actions of `t` on `Even` enter the operator assembly because `t * t == -1`. In `t- s+ a+`, the reverse products of `1` and `sa` are positive while those of `ts` and `ta` are negative. The sandwich reflection `t >> e == t * e * t` negates `1` and `sa` while keeping `ts` and `ta`, matching every blade's reverse-product sign up to an overall minus sign. Because the single negative direction `t` makes `b.dual().dual() == -b` in `t- s+ a+`, `.dual_inverse()` supplies that overall minus sign, making the scalar part of `duality(e) & e` the positive sum of squared components.

By contrast, conjugation `t * e * t.inverse()` preserves components without `t` (`+1`) and negates components containing `t` (`-1`). Because odd-dimensional spatial cells carry an implicit factor of `t`, multiplying by cell `parity` reverses the split on odd cells, leaving `split` equal to `+1` on the spatial half and `-1` on the temporal half.

Converting the adjugate [[chapter](adjugate.md)] of `coboundary` through `duality` [[chapter](complementarity.md)] yields the `codifferential`, which maps cells back to their facets. Subtracting `codifferential` from `coboundary` gives the skew-adjoint spatial `derivative` field map [[chapter](fields.md)], whose block for cells of dimension `k` collects contributions from adjacent dimensions `j = k - 1` and `j = k + 1`. Here `spacing` is the uniform cell width and `N[k]` counts spatial cells of dimension `k`.

```python
duality = (t >> Even).dual_inverse()                               # [] Odd- <- Even+
coboundary = d * Even                                              # Even+[N[k + 1]] <- Even+[N[k]]
codifferential = duality.inverse()(duality(coboundary).adjugate()) # Even+[N[k - 1]] <- Even+[N[k]]
derivative = (coboundary - codifferential) / spacing               # Even+[N[k]] <- Even+[N[j]]
```

A local diagonal mass operator `mass_term`, formed by multiplying each cell's mass with `parity * (t * Even * s)`, maps between the same two leapfrog halves as `derivative` [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)]. Defining the combined generator `rate = derivative - mass_term` lets the explicit leapfrog advance the spatial half from the temporal half and then the temporal half from the updated spatial half over one time `step`.

```python
split = parity * (t * Even * t.inverse())                          # Even+[N[k]] <- Even+[N[k]]
spatial = 0.5 * (field + split(field))                             # Even+[N[k]]
temporal = 0.5 * (field - split(field))                            # Even+[N[k]]
rate = derivative - mass_term                                      # Even+[N[k]] <- Even+[N[j]]

# One leapfrog step: update spatial from temporal, then temporal from spatial.
spatial = spatial + step * rate(temporal)                          # Even+[N[k]]
temporal = temporal + step * rate(spatial)                         # Even+[N[k]]
```

Assembling `rate` as a single field operator makes spectral problems available directly alongside time stepping. Lowering the local mass inside two Gaussian dips separated along x in a magnetic field of two flux quanta traps relativistic bound states whose standing modes come from the staggered grid operator. Across the six lowest tiles, the standing modes progress from smooth single-lobe profiles localized over the two wells to higher-energy patterns with additional nodes across and around each well.

<p align="center"><img src="https://media.numga.org/articles/fine_structure_double_well_blocks_flux_2_bound_states_16-80c74cef.png" alt="Six bound states of a relativistic field in two Gaussian mass dips in a two-flux-quantum magnetic field, showing increasing nodal patterns across the six tiles" width="328" /></p>

*Figure: six lowest standing modes of a relativistic field trapped by two Gaussian dips in mass under two flux quanta of magnetic field, showing increasing nodal structure across the tiles, produced directly by the staggered grid operator [[code](../examples/standard_model/fine_structure/double_well_scenarios.py#L781)].*

## Appendix: extending beyond cubical grids

The component stencil (`edt`, `idt`, `edx`, `idx`) belongs specifically to Cartesian grids, whereas the operator assembly `coboundary - codifferential` depends only on a cell topology's combinatorial coboundary `d` and positive cell `weights`. On a simplicial topology [[chapter](ddga.md)] such as a triangulated three-sphere, the coboundary still raises cell degree by one (`V -> E -> F -> T`) and its metric-weighted adjugate lowers cell degree by one.

Forming the weighted difference `skew = d - diag(1 / weights) * d.adjugate() * diag(weights)` yields a skew-adjoint discrete derivative with respect to `weights`, coupling adjacent simplicial degrees without requiring rectangular cells. An example on a triangulated three-sphere [[notebook](../examples/standard_model/toy_universe/atom_with_quark.ipynb)] uses this weighted skew-adjoint derivative across all four simplicial degrees. Separating two fermion field halves along an internal phase plane lets the operator advance them in alternating explicit updates. That coupled multi-field model adds separate gauge and mass-bag dynamics beyond the free-wave invariants of a fixed linear operator. The weighted incidence-operator mechanism itself carries directly from cubical grids to simplicial topologies.

<a id="transport-across-edges"></a>

## Appendix: spatial and temporal gauge transport

For a charged wave on a cubical grid, each cell takes its phase reference from the vertex at its lower corner. Facets sharing that corner already sit in the cell's frame, while each opposite facet connects to that corner through one grid edge. The gauged coboundary [[notebook](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)] applies the rotor on that edge to the facet value before taking the signed sum.

In the internal phase plane `sa`, the rotation acts by left multiplication. With one phase angle per edge, `links * Even` defines the transport map on stored values, and taking the adjugate through `duality` supplies the inverse rotation in the return contribution to each facet.

```python
links = (angles * sa).exp()                                        # Rotor+[N[1]]
covariant = ChainMap.coboundary(cubical, links * Even)             # Even+[N[k + 1]] <- Even+[N[k]]
codifferential = duality.inverse()(duality(covariant).adjugate())  # Even+[N[k - 1]] <- Even+[N[k]]
derivative = (covariant - codifferential) / spacing                # Even+[N[k]] <- Even+[N[j]]
```

A scalar potential rotates the field along edges in time, where the rate for each leapfrog half is evaluated halfway between its old and new times. Applying `half_turns` before adding the spatial contribution carries the old state to that midpoint time, and applying `half_turns` again carries the sum to the new time.

```python
half_turns = (sa * (-0.5 * step * potential)).exp()                      # Rotor+[N[k]]
spatial = half_turns * (half_turns * spatial + step * rate(temporal))    # Even+[N[k]]
temporal = half_turns * (half_turns * temporal + step * rate(spatial))   # Even+[N[k]]
```

## Appendix: the conserved quadratic quantity

Conservation rests on two properties of a fixed linear generator `rate`: it maps each leapfrog half into the other, and it is skew-adjoint under the scalar part of `duality(f) & g` summed over all cells. On a periodic grid, `coboundary - codifferential` reverses sign across that pairing, and spatial link rotors preserve skew-adjointness because the return contribution uses the inverse rotor. A staggered leapfrog example [[notebook](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)] checks both properties with spatially varying mass and magnetic links.

Because the spatial and temporal halves are sampled half a time step apart, advancing the spatial half first makes its old value `u0` and updated value `u1` straddle the time of the temporal half `v0`. Pairing `u0` with `u1` and adding the squared norm of `v0` forms a quadratic quantity centred at that time. In the component stencil [[notebook](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb)], this amounts to multiplying each spatial component by its updated value and squaring each temporal component.

```python
u1 = u0 + step * rate(v0)                                      # Even+[N[k]]
v1 = v0 + step * rate(u1)                                      # Even+[N[k]]
before = ((duality(u0) & u1) + (duality(v0) & v0)).select[0]   # [] Scalar+
after  = ((duality(u1) & u1) + (duality(v0) & v1)).select[0]   # [] Scalar+
```

Because `duality` is symmetric on the scalar part, `after - before` equals the scalar part of `(duality(u1) & (u1 - u0)) + (duality(v0) & (v1 - v0))`. Substituting the two updates yields `step` times `(duality(u1) & rate(v0)) + (duality(v0) & rate(u1))`, which vanishes identically by skew-adjointness of `rate`. Repeating with the two halves exchanged gives exact conservation over every full step [[lean](../lean/Leapfrog.lean)].

Substituting `u1 = u0 + step * rate(v0)` into `before` rewrites the same conserved quantity at a single step as the scalar part of `(duality(u0) & u0) + (duality(v0) & v0) + step * (duality(u0) & rate(v0))`.

When a fixed scalar potential enters through temporal `half_turns` [[appendix](#appendix-spatial-and-temporal-gauge-transport)], `half_turns` is orthogonal under `duality` and commutes with the parity split. In the straddling form, `before` pairs `half_turns * u0` with `u1` and adds `duality(v0) & (half_turns * v0)`. Matching that after the step, `after` pairs `u1` with `half_turns * u1` and adds `duality(half_turns * v0) & v1`.

Expanding `u1` in that straddling form puts `half_turns` into both squared terms `(duality(u0) & (half_turns * u0)) + (duality(v0) & (half_turns * v0))` while leaving the cross term `step * (duality(u0) & rate(v0))` unchanged.

## Appendix: symplectic pairing

The leapfrog with a fixed skew-adjoint `rate` also preserves an antisymmetric pairing between any two solutions `(u, v)` and `(u', v')`. Writing the spatial half first, the first term pairs `u` with `rate(v')` through `duality`, and the second subtracts the pairing of `u'` with `rate(v)`.

During the spatial update, both terms gain the same symmetric contribution pairing `rate(v)` with `rate(v')`, which cancels on subtraction. During the temporal update, skew-adjointness of `rate` produces the matching cancellation between the two spatial rates. Because this antisymmetric pairing is nondegenerate on all oscillating modes, the leapfrog map is symplectic there [[lean](../lean/Leapfrog.lean)].

## Appendix: stability

Without temporal rotations, a mode oscillating at angular rate `omega` has a positive-definite conserved quadratic quantity whenever `omega * step < 2`. At `omega * step == 2` the invariant degenerates, and beyond that limit it turns indefinite [[lean](../lean/Leapfrog.lean)], so it can stay constant while the wave grows without bound.

On a uniform grid, each spatial axis contributes at most `4 / spacing ** 2` to the squared rate of a free wave, attained by a mode alternating in sign from cell to cell along every axis. In `n_dim` spatial dimensions, this yields the Courant limit `spacing / sqrt(n_dim)` for a massless wave of unit speed. A uniform mass adds `mass ** 2` to the squared rate and tightens the maximum stable step accordingly.

## Appendix: Gauss constraints and gauge covariance

The Yee updates [[section](#grades-slices-and-the-yee-scheme)] preserve both electric and magnetic divergences because the boundary of a boundary vanishes: `d * d == 0`, and its adjugate shares the same property. That algebraic cancellation holds independently of the metric or time step and preserves both Gauss constraints automatically.

For a charged wave with edge rotors, two paths around a face can transport a value by different rotations whose mismatch measures the enclosed magnetic flux, so a gauged coboundary does not generally square to zero.

Gauge covariance follows instead from the two endpoints of each edge. If `tail` and `head` are the phase-reference changes at the near and far ends of an edge, replacing `link` with `tail * link * head.reverse()` cancels the far turn when `link` acts on the transformed field. The remaining `tail` turn then acts uniformly on the entire edge difference. The inverse link produces the matching covariance in the codifferential, so stepping the transformed field with the transformed links returns the transformed result of the original step.

<a id="appendix-two-way-field-coupling"></a>

## Appendix: variational edge current and discrete Gauss's law

When a charged wave acts back on the electromagnetic field that transports it, the edge potential evolves alongside the matter wave on the same cubical grid. The matter field spans all cell grades, while the vector `potential` and `electric` field live on edges. The `magnetic` field `(d[1] * potential) / spacing` lives on faces, and `charge_density` lives on vertices.

Because the edge potential determines how the matter wave is transported across each edge, varying the discrete matter energy with respect to that potential yields the electric current on the exact Yee edges where Maxwell's equations require it, without interpolating between separate grids. In temporal gauge, scalar potentials on time edges are absorbed into the spatial edge potential, and pairing the midpoint state `mid` with its dual across each gauged edge evaluates the discrete Noether edge current.

```python
links = (charge * spacing * potential * sa).exp()                                                # Rotor+[N[1]]
edge_flux = ChainMap.coboundary_edge_pairing(cubical, duality(mid), mid, links * Even).select[0] # Scalar+[N[1]]
current = (2.0 * charge / (spacing ** n_dim)) * edge_flux                                        # Scalar+[N[1]]
```

Because each cell takes its phase reference from its lower corner [[appendix](#appendix-spatial-and-temporal-gauge-transport)], summing the charge of all cells sharing a lower corner gives the vertex `charge_density`. Since `current` is the exact variation of the gauged Hamiltonian with respect to the edge potential, discrete continuity equates minus its vertex divergence, `+(d[0].adjugate() * current) / spacing`, to the time derivative of `charge_density` at every vertex.

Applying the discrete divergence `-(d[0].adjugate() * ...) / spacing` to the Yee electric update [[appendix](#appendix-coupled-midpoint-and-yee-step)] annihilates the magnetic curl because `d[0].adjugate() * d[1].adjugate() == 0`, leaving `+(d[0].adjugate() * current) / spacing`. On a periodic grid, the discrete divergence of any edge field sums to zero across all vertices. Discrete Gauss's law therefore holds against the neutralizing mean background, `-(d[0].adjugate() * electric) / spacing == charge_density - mean(charge_density)`, at every step after a single initial Poisson solve [[notebook](../examples/standard_model/self_field/self_field.ipynb)] [[lean](../lean/Gauss.lean)].

## Appendix: coupled midpoint and Yee step

To advance the coupled matter and electromagnetic fields reversibly, each step splits symmetrically around the midpoint edge potential. The potential drifts by half a step under `electric`, then `advance_electron` advances the matter wave by a unitary implicit-midpoint update on the skew-adjoint generator at `potential_half` and returns `current` evaluated at the midpoint state. The electric field then takes a full Yee kick from the midpoint magnetic curl and `current`, followed by the second half drift of the potential.

```python
potential_half = potential - 0.5 * step * electric                                          # Scalar+[N[1]]
next_electron, current = advance_electron(electron, potential_half)                         # Even+[N[k]], Scalar+[N[1]]
magnetic_half = (d[1] * potential_half) / spacing                                           # Scalar+[N[2]]
electric_step = electric + step * ((d[1].adjugate() * magnetic_half) / spacing - current)   # Scalar+[N[1]]
next_potential = potential_half - 0.5 * step * electric_step                                # Scalar+[N[1]]
```

In a closed periodic cavity with no damping, this symmetric composition is time-reversible, conserves electron norm and preserves discrete Gauss's law at every vertex, while total electron plus electromagnetic energy oscillates without secular drift. To absorb outgoing waves in open-space radiation studies without disturbing discrete Gauss's law, the electric kick is filtered before the final half drift [[appendix](#appendix-gauss-preserving-absorbing-boundary)].

## Appendix: Gauss-preserving absorbing boundary

Studying open-space radiation on a finite periodic grid requires absorbing outgoing waves near the rim without distorting the static longitudinal electric tail of a bound charge. A discrete Helmholtz projection `transverse_edges` splits `electric_step` into its divergence-free transverse part `e_trans` and its longitudinal part `electric_step - e_trans`, separating radiating waves from the static Coulomb field.

Multiplying `e_trans` by a spatially varying damping factor `damp` destroys its divergence-free character wherever `damp` varies, which would inject spurious charge into the absorbing rim. Applying `transverse_edges` a second time strips that spurious gradient component while leaving the longitudinal field untouched.

```python
e_trans = transverse_edges(cubical, spacing, electric_step)                                     # Scalar+[N[1]]
next_electric = (electric_step - e_trans) + transverse_edges(cubical, spacing, damp * e_trans)  # Scalar+[N[1]]
```

Substituting `next_electric` for `electric_step` in the final half drift [[appendix](#appendix-coupled-midpoint-and-yee-step)] preserves the vertex divergence of `electric_step` at every vertex, keeping discrete Gauss's law intact inside the absorbing rim. In the planar self-interacting electron calculation [[notebook](../examples/standard_model/self_field/self_field.ipynb)], transverse radiation leaves the box smoothly across the rim alongside numerical checks of norm conservation, periodic discrete Gauss's law, drift-free closed-cavity energy exchange and radiative decay.

## Numerical checks

Independent numerical checks on periodic grids cover the component stencil, the operator assembly and the coupled self-field scheme.

| Property | Verified behaviour | Example notebook |
| --- | --- | --- |
| Conserved norm | Shifted squared norm stays constant in one, two and three dimensions | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb), [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |
| Any grade | Even, odd and full fields stepped by the same lines | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb), [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |
| Scalar potential | Including temporal rotations restores conservation in a potential well | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb) |
| Stability limit | Bounded below the step limit, growing above | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb) |
| Change of gauge and flux | Changing the gauge preserves the loop rotation and transforms the wave accordingly; enclosed flux shifts interference fringes | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb), [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) |
| Yee slice and Gauss's law | Yee update preserves the electric divergence | [Yee scheme](../examples/electromagnetism/yee/yee.ipynb) |
| Compact mass | Alternating mode on two cells reproduces the massive wave | [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |
| Two-way self-field coupling | Conserved norm, periodic discrete Gauss's law and drift-free closed-cavity energy under radiative feedback | [self-interacting electron](../examples/standard_model/self_field/self_field.ipynb) |

## Related work

The staggered electromagnetic time step was introduced by Yee [[reference](#ref-1)]. Formulating that step through discrete exterior calculus on a rectangular grid of spacetime shows it to be multisymplectic, with Gauss's law arising as the conserved momentum map of its gauge symmetry, as Stern, Tong, Desbrun and Marsden demonstrate [[reference](#ref-2)]. The outer part of the derivative and its adjugate through the duality map parallel the discrete exterior derivative and codifferential of discrete exterior calculus developed by Hirani [[reference](#ref-3)], whose Hodge star weighs a cell against its circumcentric dual cell.

A field with components on all the cells of a lattice is close to the staggered fermions of Kogut and Susskind [[reference](#ref-4)] and to lattice formulations of the Dirac–Kähler equation. Discretizing that equation across all cell grades of a cubical lattice is developed by Becher and Joos [[reference](#ref-5)]. Its relation to lattice fermion doubling through homology theory is analyzed by Rabin [[reference](#ref-6)]. Rotors on the edges parallel the link variables introduced in Wilson's lattice gauge theory [[reference](#ref-7)]. A real even element of spacetime as the value of a field parallels Hestenes's form of the Dirac equation [[reference](#ref-8)].

A waveguide provides a familiar parallel for compact directions, since a mode that varies across the guide can propagate along it only above a cutoff frequency. In Kaluza–Klein theory, motion around a compact circle likewise appears as a mass in the remaining dimensions. In coframe gravity [[chapter](coframe_gravity.md#appendix-a-compact-fourth-spatial-dimension)], the wave can also change the circumference of the circle that sets its own cutoff frequency.

## References

1. <a id="ref-1"></a>[*Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media*](https://doi.org/10.1109/TAP.1966.1138693) (Kane S. Yee, *IEEE Transactions on Antennas and Propagation* 14, 302–307, 1966).
2. <a id="ref-2"></a>[*Geometric Computational Electrodynamics with Variational Integrators and Discrete Differential Forms*](https://arxiv.org/pdf/0707.4470) (Ari Stern, Yiying Tong, Mathieu Desbrun and Jerrold E. Marsden, in *Geometry, Mechanics, and Dynamics*, Fields Institute Communications 73, 437–475, 2015; arXiv:0707.4470).
3. <a id="ref-3"></a>[*Discrete Exterior Calculus*](https://doi.org/10.7907/ZHY8-V329) (Anil N. Hirani, PhD thesis, California Institute of Technology, 2003).
4. <a id="ref-4"></a>[*Hamiltonian formulation of Wilson's lattice gauge theories*](https://doi.org/10.1103/PhysRevD.11.395) (John Kogut and Leonard Susskind, *Physical Review D* 11, 395–408, 1975) and [*Lattice fermions*](https://doi.org/10.1103/PhysRevD.16.3031) (Leonard Susskind, *Physical Review D* 16, 3031–3039, 1977).
5. <a id="ref-5"></a>[*The Dirac–Kähler equation and fermions on the lattice*](https://doi.org/10.1007/BF01614426) (P. Becher and H. Joos, *Zeitschrift für Physik C* 15, 343–365, 1982).
6. <a id="ref-6"></a>[*Homology theory of lattice fermion doubling*](https://doi.org/10.1016/0550-3213(82)90434-5) (Jeffrey M. Rabin, *Nuclear Physics B* 201, 315–332, 1982).
7. <a id="ref-7"></a>[*Confinement of quarks*](https://doi.org/10.1103/PhysRevD.10.2445) (Kenneth G. Wilson, *Physical Review D* 10, 2445–2459, 1974).
8. <a id="ref-8"></a>[*Real Spinor Fields*](https://davidhestenes.net/geocalc/pdf/RealSpinorFields.pdf) (David Hestenes, *Journal of Mathematical Physics* 8, 798–808, 1967).
