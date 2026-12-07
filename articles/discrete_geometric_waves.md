# Discrete geometric waves

This document describes a staggered-grid method for stepping first-order wave equations in geometric algebra. Placing each component of a field on the cell of a cubical grid that its basis blade spans gives one explicit time-stepping construction for any grade or combination of grades, in any number of dimensions.

Multiplying a field on those cells by a vector of discrete partial derivatives separates into two alternating halves, yielding a local symplectic leapfrog. The step conserves a discrete quadratic invariant without damping or drift, keeps divergence constraints exact, and couples directly to gauge fields through rotors placed on the edges of the grid.

<p align="center"><img src="https://media.numga.org/articles/molecular_orbitals_2p_gallery-f69f1f5d.webp" alt="Four three-dimensional relativistic bound states evolving in real time on a periodic cubical grid, coloured by their geometric components" width="322" /></p>

*Figure: four three-dimensional relativistic bound states evolving in real time on a periodic cubical grid, coloured by their geometric components ([molecular orbitals](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb)).*

## A cubical grid of spacetime

A cubical grid of spacetime mirrors the blade structure of its geometric algebra. Every basis blade corresponds to a geometric cell of the same grade and orientation. In the spacetime plane `x+ t-`, the scalar basis element sits on the vertices, the vectors x and t sit on spatial and temporal edges, and the bivector x∧t sits on the rectangular faces. Naming each cell by its blade and the coordinates of its lower-left corner, x before t, lays out the full grid:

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

A field of any grade, or of several grades combined, finds one dedicated cell for each of its components. On this grid, the scalar component sits on vertices such as `10`, the x component on spatial edges such as `x01`, the t component on temporal edges such as `t10`, and the x∧t component on faces such as `xt00`. In more dimensions the same correspondence continues. In `x+ y+ z+ t-`, a bivector component along x∧y sits on spatial faces, a trivector component along x∧y∧t sits on the three-dimensional volume that a spatial face sweeps through one time step, and a four-volume component along x∧y∧z∧t sits on the four-dimensional hypercells.

Slicing spacetime into moments places the same cells on a spatial grid stepped in time. Each component sits on the spatial cell spanned by the spatial part of its blade. Spatial components without t live at whole time steps, and temporal components containing t live halfway between them.

## Multiplying by partial derivatives

On this grid, the geometric derivative multiplies the field by a vector of discrete partial derivatives along the grid's directions, each basis direction weighted by the difference of the field along it. On this spacetime grid, the edge `t10` shows both parts of that geometric product. Along x, `t10` sits on the positive-x boundary of the face `xt00` to its left and contributes positively with x∧t, while it sits on the negative-x boundary of the face `xt10` to its right and contributes with the opposite sign; along t, multiplying by t lowers its grade onto the vertices `11` and `10` at its two ends with opposite signs.

Collecting everything that lands on each cell divides the derivative into two local differences. Multiplying by a direction outside a cell's blade raises its grade by one, taking an exterior difference over the cell's boundary facets with the sign of the outer product of that direction with each facet's blade. Multiplying by a direction already inside the blade lowers its grade by one, taking an interior difference between the neighbouring higher cells on either side with the sign of the inner product, which includes the square of that direction. Every term of the geometric derivative is therefore a difference between immediate neighbours, an exterior difference climbing up one cell dimension and an interior difference stepping down one.

## Explicit leapfrog

Setting the spacetime geometric derivative of the field to zero on every cell, or balancing it against a local term on the same cell, produces a first-order wave equation whose time stepping falls directly out of the grid. Evaluated on any cell, the geometric derivative contains at most one difference across a time step, which leaves only a single future value unknown in each equation. Starting from a field known up to the temporal row between `t = 1` and `t = 2`, the equation on each face such as `xt01` connects three known boundary edges to one unknown spatial edge `x02` at its top, fixing `x02` explicitly. In the same pass, the equation on each temporal edge such as `t01` connects its neighbouring faces and lower vertex to the unknown vertex `02` at its top, completing the entire spatial row at `t = 2`:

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

Once that spatial row is known, the equations on its vertices and spatial edges fix the next temporal row in the same way. On vertex `02`, every meeting edge is known except `t02` above it, and on edge `x02`, its endpoints and the face below it fix the face `xt02` above it:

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

Writing `edx` and `idx` for the exterior and interior differences along x, `edt` and `idt` for the exterior and interior differences across a time step, and `s` for the scalar component on vertices, that entire cycle on `x+ t-` collapses to four lines:

```python
# spatial cells updated from temporal cells
edt[s]  = -idx[xt]
edt[x]  = +edx[t]

# temporal cells updated from spatial cells
idt[xt] = -edx[s]
idt[t]  = +idx[x]
```

Every equation on a temporal cell updates a spatial cell, and every equation on a spatial cell updates a temporal cell. That alternation is an explicit leapfrog, with no matrix inversion and no special case for any grade or dimension. Because multiplying by a grid direction shifts grade by one, the equations on odd cells couple only to even components of the field and vice versa, so the even and odd parts evolve side by side without mixing (`s` couples only to `xt`, and `x` couples only to `t`).

Both halves of the geometric product are required for this causal update rule to close across every grade and dimension. A spatial blade omits `t`, so multiplying it by `t` is an exterior product that lands one grade up on a temporal equation cell and supplies its time update `edt`; a temporal blade contains `t`, so multiplying it by `t` is an interior product that lands one grade down on a spatial equation cell and supplies its time update `idt`. Taking the exterior derivative alone drops every interior difference, leaving temporal components with no time update and cutting grade-lowering spatial couplings such as `idx[xt]`. Taking the interior derivative alone drops every exterior difference, leaving spatial components with no time update and cutting grade-raising spatial couplings such as `edx[s]`. Because the full geometric derivative combines both halves on equal footing, every spatial blade gets an exterior time update and every temporal blade gets an interior time update while spatial differences couple neighbouring grades in both directions, closing the explicit march forward in time for intermediate single grades, even or odd subalgebras, and full multivector fields alike in any dimension.

Written in this bracket syntax, the stencil lines are also literal executable Python on a periodic grid, as implemented in a [roll-stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) example.

## Grades, slices and the Yee scheme

Expanding the massive first-order wave equation onto the sixteen basis blades of `x+ y+ z+ t-` lays out the full leapfrog in three dimensions of space. Every sign follows directly from the geometric product of the grid's basis directions with each blade, counting the swaps that bring the factors into order together with the square of any contracted direction:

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

When `mass` is zero, even and odd grades decouple into two independent eight-equation blocks, visible as the upper and lower four-row groups inside each half of the system. Keeping only the even subalgebra leaves the scalar `s`, the six spacetime bivectors, and the four-volume `xyzt` stepping on their own. On a mixed-grade field such as that even subalgebra, exterior and interior differences no longer separate into two independent equations. On a massless row such as `edt[xy] = -edx[yt] + edy[xt] - idz[xyzt]`, exterior differences raised from the bivectors and an interior difference lowered from the four-volume meet on the same cell and add directly, just as `idt[xt] = -edx[s] + idy[xy] + idz[xz]` combines an exterior difference of the scalar with interior differences of the spatial bivectors, yet every row still isolates one explicit time update. A nonzero `mass` couples each even component to its odd partner across the two blocks while keeping every update strictly between spatial and temporal halves, so a spatially varying mass well traps waves under the same explicit leapfrog, as in the [roll-stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) example.

Restricting that massless even block further by setting `s` and `xyzt` to zero isolates a pure spacetime bivector field. In electromagnetism, the spatial bivectors `xy`, `xz`, `yz` model the magnetic field on spatial faces and the spacetime bivectors `xt`, `yt`, `zt` model the electric field on edges swept across time. Six of the eight equations then reduce directly to Faraday's law and the Ampère–Maxwell law, while the two dropped rows that stepped `s` and `xyzt` lose their time differences and become the electric and magnetic Gauss's laws. The full construction accommodates every grade, while selecting a subset of grades can turn dropped rows into constraints on the initial data:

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

Those six staggered updates are the Yee scheme of computational electromagnetism, emerging directly as the bivector slice of the full geometric leapfrog, as in a [Yee scheme](../examples/electromagnetism/yee/yee.ipynb) example. Setting `s` and `xyzt` to zero removes those cross-grade couplings, separating the remaining rows cleanly into purely exterior differences for Faraday's law and purely interior differences for the Ampère–Maxwell law. Because the boundary of a boundary vanishes, both Gauss's laws stay exact at every step. Lower-dimensional grids sit inside the same blocks by dropping unused spatial axes, and higher-dimensional grids extend them by multiplying with each added axis.

<p align="center"><img src="https://media.numga.org/articles/yee-12baafa4.webp" alt="Two flat electromagnetic pulses crossing at right angles on a periodic cubical torus under the Yee scheme" width="192" /></p>

*Figure: two electromagnetic pulses crossing at right angles on a periodic cubical grid, stepped by the bivector slice of the leapfrog ([Yee scheme](../examples/electromagnetism/yee/yee.ipynb)).*

## Operators on the grid

Writing out component equations makes the staggered block structure concrete, yet spelling out sixteen rows per dimension becomes unwieldy once the dimension changes, extra internal directions enter the algebra, or gauge fields sit on the edges. Moving from component equations to operators on the spatial grid expresses the same derivative and leapfrog in one form that works in any dimension.

On a spatial grid stepped in time, each spatial cell carries the part of the field belonging to directions off the spatial grid, namely time `t` and any orthogonal internal directions a model adds (such as two positive internal axes in `t- s+ a+`). Factoring an implicit factor of `t` out of odd-dimensional spatial cells lets every vertex, edge, face, and cube carry the same even subalgebra `Even` of `t- s+ a+`, instead of alternating between even and odd types from cell to cell.

All of the exterior spatial differences (`edx`, `edy`, `edz`) then assemble into a single coboundary `d` that lifts values on `k`-dimensional spatial cells up to `(k + 1)`-dimensional cells with the sign of the outer product, satisfying `d * d == 0` because the boundary of a boundary vanishes. The interior differences (`idx`, `idy`, `idz`) are that same operator read backwards. Because `t` squares to `-1` while the internal directions square to `+1`, reflecting a cell value by `t` (`t >> Even`) flips the negative sign on components containing `t` and turns `(t >> Even).dual_inverse()` into a [duality map](complementarity.md) whose pairing of any nonzero value with itself is positive. Reading the coboundary backwards across `duality` by its adjugate turns forward exterior differences into minus backward interior differences, so subtracting the two gives the spatial geometric derivative in any dimension, as in a [molecular orbitals](../examples/standard_model/molecular_orbitals/molecular_orbitals.ipynb) example:

```python
# `Even` stands as the identity map on even cell values; reflecting by `t` keeps self-pairings positive.
duality = (t >> Even).dual_inverse()                               # [] Even- <- Even+
coboundary = d * Even                                              # (Even+ <- Even+)[N[k + 1] <- N[k]]
codifferential = duality.inverse()(duality(coboundary).adjugate()) # (Even+ <- Even+)[N[k - 1] <- N[k]]
derivative = (coboundary - codifferential) / spacing               # (Even+ <- Even+)[N[k] <- N[j]]
```

Following one spatial edge along `x` connects this operator directly back to the component blocks. Factoring `t` out on the left of odd spatial cells stores `tx` (which equals `-xt`) on each `x`-edge, turning the massless stencil row `idt[xt] = -edx[s] + idy[xy] + idz[xz]` into `idt[tx] = +edx[s] - idy[xy] - idz[xz]`. In `coboundary - codifferential`, `coboundary` takes the difference of `s` at the edge's far and near vertices (`+edx[s]`). Each `xy` face carries `+1` on its lower `x`-edge and `-1` on its upper `x`-edge, so reading `d` backwards through `duality` and subtracting `codifferential` gives the lower `xy` face minus the upper `xy` face (`-idy[xy]`), and the neighbouring `xz` faces contribute `-idz[xz]`, matching the component stencil term for term.

<p align="center"><img src="https://media.numga.org/articles/fine_structure_double_well_blocks_flux_2_bound_states_16-80c74cef.png" alt="Six bound states of a relativistic field in a double harmonic well, produced directly by the staggered grid operator" width="328" /></p>

*Figure: six bound states of a relativistic field in a double harmonic well, produced directly by the staggered grid operator ([fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb)).*

The same split between spatial whole-step components and temporal half-step components sits inside this operator view. Multiplying an even cell value from both sides by `t` (`t * Even * t.inverse()`) flips the sign of components containing `t`, and combining that with cell `parity` (`+1` on even-dimensional cells and `-1` on odd-dimensional cells, accounting for the implicit factor of `t` on odd cells) gives an operator `split` that is `+1` on the `spatial` half of `field` and `-1` on the `temporal` half (for odd cell values those signs swap while separating the same two halves). Any evolution `rate` that maps each half into the other, such as `derivative` alone or combined with a local mass term exchanging the two halves on each cell, therefore advances the two halves explicitly in turn, as in a [Zitterbewegung](../examples/standard_model/compactified_mass/zitterbewegung.ipynb) example:

```python
# Separate spatial (whole-step) and temporal (half-step) halves of `field`.
split = parity * (t * Even * t.inverse())                          # (Even+ <- Even+)[N[k] <- N[k]]
spatial = 0.5 * (field + split(field))                             # Even+[N[k]]
temporal = 0.5 * (field - split(field))                            # Even+[N[k]]

# One leapfrog step: update spatial from temporal, then temporal from spatial.
spatial = spatial + step * rate(temporal)                          # Even+[N[k]]
temporal = temporal + step * rate(spatial)                         # Even+[N[k]]
```

## Rotors on the edges

Without a gauge field, every spatial difference compares values on neighbouring cells directly. When a field couples to a gauge field, values at different places are compared only after turning one across the edge between them with a rotor. In an algebra with two orthogonal internal directions `s` and `a` beside spacetime, a gauge field places a rotor in the plane `sa` on every spatial edge of the grid. Because `sa` commutes with `t` and with the spatial grid, turning a value as it crosses an edge keeps spatial values spatial and temporal values temporal, so the leapfrog alternation survives unchanged. Replacing the plain coboundary with a gauged coboundary `covariant`, which turns each cell's far facets across their edges by `links` before summing, and reading it backwards through the same `duality` map builds the gauged derivative, as in a [fine structure](../examples/standard_model/fine_structure/fine_structure.ipynb) example:

```python
# Edge rotors in `sa` carry far facets across each edge before summing (`covariant`).
links = (angles * sa).exp()                                        # Rotor+[N[1]]
codifferential = duality.inverse()(duality(covariant).adjugate())  # (Even+ <- Even+)[N[k - 1] <- N[k]]
derivative = (covariant - codifferential) / spacing                # (Even+ <- Even+)[N[k] <- N[j]]
```

A local change of gauge assigns one rotor to each vertex of the grid, turning every cell anchored at that vertex by its corner's rotor and adjusting each edge rotor by the rotors at its two ends. Because transport across each edge cancels those endpoint turns before any difference is taken, the gauged derivative commutes with the change of gauge. Around any closed loop of edges, the ordered product of edge rotors measures the gauge flux enclosed; for rotors in one plane, the product around every face stays unchanged under any change of gauge.

<p align="center"><img src="https://media.numga.org/articles/aharonov_bohm-a7ba5c67.webp" alt="Two panels of a wave packet splitting around a ring on a periodic cubical grid with the right panel mirrored so both meeting points face each other across the centre gap: a bright red constructive peak on the axis at zero enclosed flux on the left, shifting to a dark destructive null between red lobes at half a flux quantum on the right" width="528" /></p>

*Figure: edge-rotor transport around a ring enclosing zero flux (left) and half a flux quantum (right, mirrored so the two meeting points sit side by side across the centre gap). Every accessible face encloses zero flux, yet the loop product of edge rotors shifts the meeting point from a bright red constructive peak on the axis to a dark destructive null ([Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb)).*

A scalar potential enters on the edges along time in the same way. Each half of the leapfrog crosses one temporal edge during its update, so the values in that half are turned by half of the temporal rotor before the spatial update and by the other half after it, as in the fine structure example:

```python
# Split each temporal edge's rotor into matching half-turns around each half-step update.
half_turns = (sa * (-0.5 * step * potential)).exp()                      # Rotor+[N[k]]
spatial = half_turns * (half_turns * spatial + step * rate(temporal))    # Even+[N[k]]
temporal = half_turns * (half_turns * temporal + step * rate(spatial))   # Even+[N[k]]
```

## Conservation, stability and symmetry

Moving `derivative` from one side of the pairing `duality(a) & b` to the other flips its sign, because `codifferential` is `coboundary` read backwards through `duality`, and the same sign flip holds with rotors on the edges. A leapfrog that alternates `spatial` and `temporal` under such a rate preserves the antisymmetric pairing `duality(spatial_a) & rate(temporal_b) - duality(spatial_b) & rate(temporal_a)` between any two fields on the oscillating modes, which makes the step symplectic. On a single field, it also preserves a shifted squared norm over arbitrarily many steps, with no slow decay or upward drift. Because `spatial` and `temporal` sit half a time step apart, the plain squared norm `duality(spatial) & spatial + duality(temporal) & temporal` oscillates slightly as the field moves, while adding the half-step shift between the two halves removes that oscillation. The scalar part of `duality(spatial) & (spatial + step * rate(temporal)) + duality(temporal) & temporal` stays constant at every step, as verified in an [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) example. When a scalar potential puts rotors on the temporal edges, turning the right-hand `spatial` and `temporal` inside that same pairing by `half_turns` gives the shifted norm kept constant by that step.

The shifted squared norm is conserved algebraically for any step size, even past the stability limit; what the stability limit governs is whether that conserved quantity stays positive. While `w * step` stays below two for every oscillating wave of rate `w`, the shifted squared norm is strictly positive for every nonzero wave, so keeping it constant bounds the field forever. At `w * step == 2` the shifted norm becomes degenerate, and above two it can take both signs, allowing the fastest wave alternating in sign from cell to cell to grow at every step while still keeping the shifted norm unchanged. On a uniform grid of `n_dim` dimensions with cell size `spacing` and no mass term, that limit is the Courant bound `spacing / n_dim ** 0.5`, and adding a local mass term tightens it according to the mass's own oscillation rate.

Gauss's law and gauge symmetry rest on separate parts of the construction. For an ungauged field, applying the plain coboundary twice gives zero (`d * d == 0`), and reading it backwards gives zero twice as well, so on the bivector slice neither magnetic nor electric divergence can change during a step and initially satisfied source-free Gauss's laws stay exact. When edge rotors couple a charged field to a gauge field, going around a face by two paths disagrees by the enclosed flux, so the gauged coboundary `covariant` does not square to zero where flux is nonzero. Instead, both `covariant` and its adjugate commute with per-vertex gauge turns, so stepping a turned field with turned edge rotors gives the exact turned result of the original step. Nothing in the leapfrog, its symplectic conservation, its stability limit, or its gauge symmetry depends on the dimension of the grid or on the grade of the field, so all of those carry over unchanged from one-dimensional rings to two-dimensional, three-dimensional, and higher-dimensional grids, whether the field is even, odd, or of all grades together.

Each property is verified in runnable examples:

| Property | Verified behaviour | Example notebook |
| --- | --- | --- |
| Conserved norm | Shifted squared norm flat across 1D, 2D and 3D grids | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb), [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |
| Any grade | Even, odd and full fields stepped by the same lines | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb), [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |
| Scalar potential | Shifted norm with half-turns flat in a potential well | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb) |
| Stability limit | Bounded below the step limit, growing above | [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb) |
| Change of gauge and flux | Turned run matches turned result, loop rotor matches flux | [Aharonov–Bohm](../examples/standard_model/aharonov_bohm/aharonov_bohm.ipynb) |
| Yee slice and Gauss's law | Matches Yee update with electric divergence unchanged | [Yee scheme](../examples/electromagnetism/yee/yee.ipynb) |
| Compact mass | Two-cell compact even subalgebra matches full massive wave | [roll stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) |

## Compact directions

Because nothing in the method depends on the number of dimensions, adding one more spatial axis to the grid requires no change to the operators or the leapfrog. Making that extra direction periodic and compact, as short as two cells, closes it into a loop and splits the field into waves of two distinct kinds as seen from the remaining directions. A wave that is constant around the compact loop has no difference along it, so it evolves identically to a wave on the grid without that axis. A wave that winds around the compact loop carries a nonzero difference along it at every cell, adding a fixed squared mass that slows it below the constant wave. The term ***massive wave*** here means such a winding wave.

The mass of a massive wave is set directly by the circumference of the compact direction. Reading frequency and wavenumber through the discrete step and cell differences, every wave obeys squared frequency equal to squared mass plus squared wavenumber. On a compact loop of `n_compact` cells of width `spacing`, a wave that wraps `winding` times around the loop has mass `2 * sin(pi * winding / n_compact) / spacing`, verified in a [staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb) example. On the shortest loop of two cells, where a winding wave alternates in sign between the two cells, there is a single massive wave with mass `2 / spacing`.

On a two-cell periodic axis `w`, an alternating component has forward difference `-2 * f` and backward difference `+2 * f`, so weighting the `w` differences by `m / 2` yields `edw[f] == -m * f` and `idw[f] == +m * f`. On the alternating sector, the massless even subalgebra of `w+ x+ t-` therefore reproduces the massive full algebra on `x+ t-` after relabelling `wx = -x` and `wt = -t`, even when `m` varies in space, as verified in the [roll-stencil](../examples/standard_model/staggered_leapfrog/staggered_stencil.ipynb) example:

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

That equivalence also shows how narrowly the staggered stencil constrains zero-order terms. A direct scalar mass term `m * phi` evaluates on the same spacetime cell as the derivative equation itself, keeping both strict cell colocation and the alternation between spatial whole steps and temporal half steps, just as a difference along an orthogonal compact axis does. Multiplying the field by a spatial basis blade moves components across different cell grades and breaks colocation, forcing spatial averaging between neighbours; multiplying by a blade containing `t` couples spatial cells back to spatial cells and temporal cells back to temporal cells across the update, breaking the explicit leapfrog. A spacetime basis-blade mass term such as the `t * xy` factor in Hestenes's form of the Dirac equation [[8]](#references) hits both obstructions at once. Adding directions orthogonal to spacetime avoids both obstructions without leaving the bare staggered scheme. Every term stays colocated on its spacetime cell, the leapfrog remains explicit, and two orthogonal directions (`s+ a+`) supply both mass and a commuting gauge plane `sa` for edge rotors.

<p align="center"><img src="https://media.numga.org/articles/staggered_leapfrog_light_cone-1648f6d9.png" alt="Two spacetime x-t diagrams with space horizontal and time running upward: on the left, a green wave constant around a two-cell compact loop splits along 45-degree light-cone diagonals and wraps around the periodic ring; on the right, a winding massive wave alternates between its two leapfrog halves in red and blue while spreading slowly inside the light cone" width="611" /></p>

*Figure: spacetime diagrams with space horizontal and time upward on a periodic ring with a two-cell compact direction. A constant wave splits in green along 45-degree diagonals (left), while a winding massive wave alternates between its two leapfrog halves in red and blue inside that cone ([staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)).*

Letting the length of the compact direction vary from place to place turns geometry into a potential well. Scaling the compact direction's differences down across a region widens the effective compact loop there and lowers the local mass while leaving the rest of the grid unchanged. Massive waves whose frequency lies below the higher mass outside that region cannot escape and stay trapped inside it. Massless waves constant along the compact direction see zero difference along that axis and propagate identically to the unmodified grid, insensitive to the well, as seen in the staggered leapfrog example.

<p align="center"><img src="https://media.numga.org/articles/staggered_leapfrog_compact_trap-eae81102.png" alt="Spacetime x-t diagram with space horizontal and time running upward over a central well of widened compact length marked by two vertical grey lines: a winding massive wave in red and blue stays trapped inside the well while a green constant massless wave crosses straight through along 45-degree diagonals" width="304" /></p>

*Figure: spacetime diagram over a central well of widened compact length marked by vertical grey lines, with space horizontal and time upward. The winding massive wave (red and blue) stays trapped inside the well, while the constant wave (green) crosses straight through along 45-degree diagonals unbent ([staggered leapfrog](../examples/standard_model/staggered_leapfrog/staggered_leapfrog.ipynb)).*

## Conclusion

Placing each component of a multivector field on the cubical cell spanned by its basis blade and multiplying by a vector of discrete partial derivatives yields an explicit symplectic leapfrog directly. The same local alternation steps any grade or mixture of grades in any number of dimensions, conserving a shifted squared norm and recovering the Yee scheme with exact Gauss's laws when restricted to spacetime bivectors.

Written as a coboundary minus its adjugate through a duality map, the same operator works in any dimension, couples to gauge fields through edge rotors that respect local changes of gauge, and allows compact grid axes as short as two cells whose winding waves acquire a mass and stay trapped wherever the compact length widens.

## Related work

The staggered electromagnetic time step was introduced by Yee [[1]](#references). Stern, Tong, Desbrun and Marsden obtain it from discrete exterior calculus on a rectangular grid of spacetime and show that it is multisymplectic, with Gauss's law as the conserved momentum map of its gauge symmetry [[2]](#references). The outer part of the derivative and its adjugate through the duality map parallel the discrete exterior derivative and codifferential of discrete exterior calculus [[3]](#references), whose Hodge star weighs a cell against its circumcentric dual cell.

A field with components on all the cells of a lattice is close to staggered fermions [[4]](#references) and to the Dirac–Kähler equation on a lattice [[5]](#references), [[6]](#references). Rotors on the edges parallel the link variables of lattice gauge theory [[7]](#references). A real even element of spacetime as the value of a field parallels Hestenes's form of the Dirac equation [[8]](#references).

A compact direction of the grid parallels the compactification of an extra dimension in Kaluza–Klein theory, in which motion around the compact dimension appears as a mass in the others. The mass of the massive waves is also close to the cutoff frequency of a waveguide, below which a mode that varies across the guide does not travel along it.

## Companion documents

- [Discrete differential geometric algebra](ddga.md): calculus and physics on simplicial topologies built from the simplex gradient.
- [Complementarity](complementarity.md): regressive pairings, duality maps and adjugates across geometry and physics.
- [Phase and rotation](phase_and_rotation.md): separating electromagnetic gauge phase from spacetime rotations and rest oscillation.
- [The Standard Model](standard_model.md): a fourteen-dimensional wave model of gauge fields and fermions where this method finds application.

## References

1. *Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media* (Kane S. Yee, *IEEE Transactions on Antennas and Propagation* 14, 302–307, 1966).
2. [*Geometric Computational Electrodynamics with Variational Integrators and Discrete Differential Forms*](https://arxiv.org/pdf/0707.4470) (Ari Stern, Yiying Tong, Mathieu Desbrun and Jerrold E. Marsden, in *Geometry, Mechanics, and Dynamics*, Fields Institute Communications 73, 437–475, 2015; arXiv:0707.4470).
3. [*Discrete Exterior Calculus*](https://doi.org/10.7907/ZHY8-V329) (Anil N. Hirani, PhD thesis, California Institute of Technology, 2003).
4. *Hamiltonian formulation of Wilson's lattice gauge theories* (John Kogut and Leonard Susskind, *Physical Review D* 11, 395–408, 1975) and *Lattice fermions* (Leonard Susskind, *Physical Review D* 16, 3031–3039, 1977).
5. *The Dirac–Kähler equation and fermions on the lattice* (P. Becher and H. Joos, *Zeitschrift für Physik C* 15, 343–365, 1982).
6. *Homology theory of lattice fermion doubling* (Jeffrey M. Rabin, *Nuclear Physics B* 201, 315–332, 1982).
7. *Confinement of quarks* (Kenneth G. Wilson, *Physical Review D* 10, 2445–2459, 1974).
8. [*Real Spinor Fields*](https://davidhestenes.net/geocalc/pdf/RealSpinorFields.pdf) (David Hestenes, *Journal of Mathematical Physics* 8, 798–808, 1967).
