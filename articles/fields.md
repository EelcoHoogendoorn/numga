# Fields and field maps

This document examines how linear and multilinear maps in geometric algebra extend from individual objects to collections. Distinguishing axes that index independent copies from axes that couple sites lets a map between fields be represented as an array of extensors [[chapter](multiple_lenses.md)].

Summing contributions across sites relies on addition alone, so the geometric operation inside each entry stays independent of how sites connect. That separation lets algebra-free connectivity arrays promote directly into geometric operators of arbitrary arity. It also splits both composition and the adjugate [[chapter](adjugate.md)] along the same boundary between sites and local geometry.

## Summing arrays of multivectors

Physical models rarely stop at a single geometric object. In systems such as an articulated robot, a triangulated surface or a set of moving bodies, many parts contribute together to each output quantity, so geometric operations must sum contributions across collections.

An array of geometric elements can pair with an input array along a summed axis. Because that sum relies on addition alone, the same array can act through different products of the algebra. These include bilinear products such as the geometric, outer and regressive products, as well as the two-sided sandwich product.

In three-dimensional Euclidean space, the product of two unit planes gives a rotor representing two successive reflections. Pairing `m` input planes with `n` output planes produces an `[n, m]` array of rotors that can act on inputs in two different ways.

```python
rotors = out_planes[:, None] * in_planes[None, :]    # [n, m] Rotor+
```

Left multiplication composes each entry with an input rotor, and summing along each row produces an output even multivector.

```python
state = (rotors * input_rotors).sum(axis=1)          # [n] Even+
```

The same array acts on displacements through the two-sided sandwich product, with each row summing the rotated displacements from every column.

```python
net = (rotors >> directions).sum(axis=1)             # [n] Antivector-
```

The two actions behave differently under addition because left multiplication is linear in the entry, whereas the two-sided sandwich product is quadratic in it. Two entries `R` and `-R` in a row cancel on equal input rotors, yet on equal displacements both produce the same rotation and add to twice the rotated displacement.

Because that rotation is linear in the displacement, the action itself can live in each entry of the array. Applying the sandwich product to `Antivector`, the space of displacements, yields an array `turns` of linear maps.

```python
turns = rotors >> Antivector                         # [n, m] Antivector- <- Antivector-
net = turns(directions).sum(axis=1)                  # [n] Antivector-
```

Adding raw elements agrees with adding their induced linear maps for one-sided linear products, yet the two diverge whenever the action depends nonlinearly on the entry. Adding the linear maps for `R` and `-R` now gives twice the same map even though the rotors themselves sum to zero. An array of multivectors leaves the choice of product open until use, whereas an array of linear maps binds one chosen action into its entries.

In matrix notation, real and complex matrices fuse summation over an axis with a single fixed multiplication, so an array of numbers fixes one action by convention [[appendix](#appendix-matrix-representations)].

## Batches, fields and field maps

An array axis can carry two different physical meanings even when its length and entry type are fixed. Ten hinge speeds could describe ten joints of one humanoid or the same joint across ten independent humanoids.

In the first case, several joints contribute together to the motion of a single limb, as when the shoulder and elbow both move the forearm. In the second case, each humanoid moves independently of the other nine.

The term ***batch*** here means a collection of independent copies. A ***field*** is a collection of values that belong together as one object, with each value attached to a ***site***. The joints of one humanoid are the sites of a field of hinge speeds, so simulating several humanoids together gives a batch of fields.

The geometry of a value and its place in a collection can vary independently. Rotating the humanoid turns all its hinge axes, whereas renumbering the joints rearranges the entries without moving a single hinge.

The term ***field map*** here means an extensor acting on one or more fields. In a linear field map, each row corresponds to an output site and each column to an input site. The cell at their intersection maps the value at one site to its contribution at the other.

Recording the input and output site axes in the type makes summation over input sites part of applying the map, and that distinction stays attached when the map is passed onward to another calculation. The array of rotations `turns` then acts directly on a field of displacements.

```python
turn_map = turns.field(0, 1)                         # Antivector-[n] <- Antivector-[m]
net = turn_map(directions.field())                   # Antivector-[n]
```

On a batch of displacement fields, the sum runs over the columns independently for each member of the batch.

When two linear field maps compose, each intermediate site provides one path from an input site to an output site. The contribution along that path is the composition of two cell maps, so summing over intermediate sites adds linear maps. That sum over shared intermediate sites is how local kinematic maps and material laws couple different joints or vertices together.

## Extensor cells and arbitrary arity

Any linear map between the geometric objects at two sites can occupy a cell of a field map. Conversely, just as single-site extensors are reconstructed by isolating basis elements [[chapter](multiple_lenses.md#3-the-mathematical-lens)], a linear map on the whole field determines its cells through the response to one input site at a time.

In a model of an articulated humanoid [[notebook](../examples/mechanics/articulated/articulated.ipynb)], each hinge axis is a bivector in projective geometric algebra. At a given pose, multiplying that axis by a scalar hinge speed gives the joint's contribution to a link's spatial velocity.

With the torso held fixed, turning the right elbow alone moves the forearm, whereas turning the right shoulder moves both arm segments. The response of every link to one hinge fills a column of the field map `joint_rates`. Summing along a row gives the spatial velocity of one link due to all hinges.

```python
rates = joint_rates(speeds)                          # Bivector+[links]
```

Any field splits into a sum of fields supported at individual sites, and by linearity the response to the entire field is the sum of those single-site responses. A collection of cell maps between individual sites therefore suffices to describe any linear map between fields.

### Two input fields

The arity of a field map counts its arguments. In a bilinear field map, each contribution to an output site comes from a pair of sites, one from each input field. Each cell therefore takes two arguments, and the sum runs over both input axes independently rather than matching entries site by site.

This coupling appears directly in fluid motion over a surface [[notebook](../examples/fluids/eigen_fluids/eigen_fluids.ipynb)], where a flow is written as a superposition of modes. The stream function sets the fluid velocity and vorticity measures local rotation, so the flow from one stream-function mode transports vorticity in a second mode to excite a third.

Here the modes serve as sites, with one interaction coefficient for each triple of modes on the surface. Isolating a single stream-function mode and a single vorticity mode recovers the interaction cell for every output mode, mirroring the single-site reconstruction of the linear case. Each cell of the bilinear map `structure` multiplies its coefficient by the corresponding amplitudes, and summing over both input axes gives the advection rate of each output mode.

```python
structure = (coefficients * Scalar * Scalar).field(0, 1, 2)   # Scalar+[modes] <- (Scalar+[modes], Scalar+[modes])
advection = structure(stream, vorticity)                      # Scalar+[modes]
```

A sitewise product of two fields acts only at matching sites, whereas `structure` pairs every stream-function site with every vorticity site. Fixing the stream function leaves a linear map `structure(stream, Scalar)` on the vorticity. Because the stream function here depends linearly on the vorticity, advection is quadratic in the vorticity.

Each additional field argument introduces another input axis to sum over. The fields can have different sets of sites and their values can belong to different spaces in the algebra.

## From topology to geometric operators

A combinatorial topology carries pure connectivity with no geometry, no metric and no algebra attached. Topological operators such as incidence tables, tree paths and coboundaries are scalar arrays of plain numbers, typically `1`, `-1` and `0`. Multiplying them by geometric elements or local maps promotes those scalar couplings directly into multivector and extensor field maps.

On the humanoid, the links form a tree rooted at the torso so that each link receives a contribution from every hinge along its root-to-link path. The scalar array `paths` has one row per link and one column per hinge, holding `1` when a hinge lies on that link's path and `0` otherwise.

Multiplying each hinge axis by `Scalar` turns it into a map from hinge speed to spatial velocity. Placing those local maps along a diagonal converts each joint speed to a velocity before composition with `paths` sums the contributions along every joint-to-link path.

```python
joint_rates = paths * spdiag(axes * Scalar)          # Bivector+[links] <- Scalar+[joints]
```

Changing the humanoid's pose turns the hinge axes while leaving `paths` intact. Expressed in a common frame, a hinge contributes the same spatial velocity to every link downstream of it.

### Differences and derivatives

A scalar topological map acts directly on fields of any grade. On a simplicial topology, the coboundary from vertices to edges assigns opposite signs to each edge's two endpoints, leaving every other entry zero [[appendix](#appendix-sparse-storage)]. The same scalar array gives potential differences on vertex potentials and edge displacements on vertex positions.

```python
d = topology.d[0]                                    # Scalar+[edges <- vertices]
differences = d * potential                          # Scalar+[edges]
edges = d * positions                                # Antivector-[edges]
```

Promoting a scalar incidence array with geometric elements yields a multivector-celled operator that still leaves the choice of product open, just as the rotor array did at the start. On a triangulation, each triangle corner carries a simplex gradient plane [[chapter](ddga.md#the-gradient-of-a-simplex)], the slope of the linear function that is one at that corner and zero on the opposite edge. Placing each corner's plane in the row for its triangle and the column for its vertex builds an array `gradients`.

Multiplying each plane by its vertex potential and summing gives the potential gradient on each triangle. Pairing the same planes with vertex velocities by the regressive product gives the divergence, with both sums running over the same three vertices per triangle.

```python
slope = gradients * potential                        # Vector+[faces]
divergence = gradients & velocities                  # Scalar+[faces]
```

The same promotion extends to higher arities and multivector values, such as bilinear advection operators on triangulated velocity fields [[chapter](ddga.md#out-along-the-arity-axis)].

## The adjugate across sites and cells

Two fields of complementary quantities [[chapter](complementarity.md)] pair by taking the regressive product [[chapter](regressive_product.md)] at each site and summing the resulting scalars. Moving a linear field map across this pairing reverses the direction of every contribution.

On the humanoid, external loads on the links do work as the hinges turn. An intrinsic forque [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)] represents the combined force and torque on a link, so pairing a link's spatial velocity with its forque gives the power delivered to it.

A single hinge contributes its speed times the torque exerted on it by the load. The adjugate [[chapter](adjugate.md)] of the cell mapping hinge speed to link velocity therefore maps that link's forque to a torque at the hinge.

Total power can be summed by link or by hinge. The row for the forearm collects contributions from the shoulder and elbow to its motion. In reverse, the column for a shoulder hinge collects loads on both the upper arm and the forearm, each mapped through its own cell's adjugate.

```python
joint_torques = joint_rates.adjugate()(forques)                         # Antiscalar-[joints]
(rates & forques).sites.sum() == (speeds & joint_torques).sites.sum()   # [] Scalar+
```

Both sums give the same total power for every choice of hinge speeds and link loads, and that equality fixes the adjugate of the entire field map [[appendix](#appendix-the-pairing-over-sites)].

Taking the adjugate of a linear field map transposes its array of cells and takes the adjugate of each cell. A coboundary therefore becomes a boundary, and a map copying one value to every site becomes a sum over those sites. Algebraic operations such as reversion and grade selection instead act inside each cell and leave site indices in place.

### Coupled inertia

Two parts bolted together share one rate of motion, so their inertias add directly [[chapter](extensors_and_tensors.md#from-momentum-to-inertia)]. On a hinged robot, however, different links move at different rates determined by the joint speeds. Each link still keeps its own spatial inertia mapping its velocity to its momentum. Pulling those inertias back through `joint_rates` expresses them on the common space of joint speeds for a fixed torso.

```python
joint_inertia = joint_rates.adjugate()(inertias(joint_rates))   # Antiscalar-[joints] <- Scalar+[joints]
```

Composing `joint_rates.adjugate()` with `inertias(joint_rates)` sums over the links as intermediate sites. Each link has its own inertia, yet any link moved by two hinges contributes a cross-term between them, as the forearm couples the shoulder and elbow speeds. Two hinges on separate branches share no link and therefore have no such coupling.

### Operators on a triangulation

The same intermediate-site composition turns a local material law on triangles into a coupled operator on vertices. Binding `gradients` to `Scalar` forms the linear field map `gradient`. A material maps each triangle's gradient to an area-weighted flux, which the adjugate gathers back at the vertices.

```python
gradient = gradients * Scalar                                # Vector+[faces] <- Scalar+[vertices]
stiffness = gradient.adjugate()(material(gradient))          # Antiscalar-[vertices] <- Scalar+[vertices]
```

Each triangle shared by two vertices supplies one intermediate-site contribution to their stiffness, just as each link moved by two hinges contributes to their joint inertia. Shared connectivity alone, however, does not guarantee a nonzero coupling. For instance, when a square is divided into two right triangles, the endpoints of the shared diagonal belong to both triangles. For an isotropic material their stiffness coupling still vanishes, because the corresponding corner gradients are perpendicular in each triangle.

Taking the adjugate of the composed pullback reverses the order of the factors while leaving a symmetric `material` unchanged, so `stiffness` is automatically symmetric. Examples include the residual energy of a spin transformation [[appendix](#appendix-spin-transformations)] and coupled transport operators in thermodynamics [[chapter](thermodynamics.md)].

Passing a linear field map such as `joint_inertia` or `stiffness` to a numerical solver flattens its sites and cell blocks into a real matrix and returns the solved coefficients to the input field [[appendix](#appendix-block-layout-for-numerical-solvers)].

## Conclusion

Separating independent batch axes from coupled field sites makes every field map an extensor in its own right. Because a field splits into contributions at individual sites, any linear or multilinear map between fields is determined by its action on individual combinations of sites. An extensor acting on collections of geometric objects can therefore be represented by a collection of extensors acting on those objects.

Summation over sites relies on addition alone and stays independent of the geometric operation producing each contribution. Keeping raw multivectors in the entries allows different products on the same couplings, whereas storing linear maps fixes one action whose cells add linearly. That same separation lets algebra-free scalar topologies promote directly into geometric operators and splits both composition and the global adjugate into site structure and cell-wise geometry.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): single-site extensors as partial applications, geometric maps and multilinear operators.
- [Complementarity](complementarity.md): the metric-free regressive pairing and duality maps that extend here across sites.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, its algebraic properties and its comparison with other map reversals.
- [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions, singular values and traces across single-site maps and coupled fields.
- [Discrete differential geometric algebra](ddga.md): simplex gradients, material pullbacks and higher-grade, higher-arity operators assembled as field maps on a topology.
- [Geometry and quantities](thermodynamics.md): coupled thermodynamic storage and transport built from material maps pulled back through field adjugates.
- [Fields and field maps](../docs/fields.md): the library reference for dense and sparse field storage, constructors and solver dispatch.

## Appendix: the pairing over sites

A linear map and its adjugate [[chapter](adjugate.md#definition-and-algebraic-properties)] give equal scalar readings on opposite sides of the regressive pairing. When a linear field map `M` sends a field `x` of intrinsic elements to another intrinsic field, a complementary extrinsic field `co_field` measures its output with one scalar contribution per site.

```python
(M.adjugate()(co_field) & x).sites.sum() == (co_field & M(x)).sites.sum()   # [] Scalar+
```

The left sum runs over the input sites and the right sum over the output sites. In the sum on the right, the contribution from input site `j` to output site `i` depends on a single cell.

```python
cell.adjugate()(co_i) & x_j == co_i & cell(x_j)                  # [] Scalar+
```

The regressive product distributes over addition, so the contributions can be grouped by input site once each cell has crossed the pairing. Since the equality holds for all choices of the two fields, it fixes every cell of the adjugate.

For a map between extrinsic fields the extrinsic factor again comes first in each pairing. The power delivered by the joint torques and the link loads is an example of this order.

## Appendix: matrix representations

A linear operation on a geometric object can also be expressed as a matrix acting on its coefficients. In real matrix notation, for example, multiplication by a complex number $a+ib$ has the following representation.

$$
\begin{bmatrix} a & -b \\ b & a \end{bmatrix}.
$$

The block specifies the operation on the two real components of one input. The surrounding matrix specifies how the results add across inputs. Transposing the block changes the sign of $b$, so transposing the entire real matrix implements the complex conjugate transpose.

When the same local operation $B$ acts at every coupling of a scalar matrix $P$, the block matrix is the Kronecker product $P \otimes B$. In a humanoid the local operation varies from hinge to hinge, so the block matrix repeats each hinge's axis only down its own active column entries.

In matrix notation, the map $J$ from joint speeds to link velocities gives joint torques $J^{\mathsf T} f$ from link loads $f$ in paired bases. For a block-diagonal array $M$ of link inertias, the joint inertia reads $J^{\mathsf T} M J$. In the same notation, pulling a material $C$ back through a gradient matrix $A$ gives the finite element stiffness $A^{\mathsf T} C A$.

## Appendix: spin transformations

In a spin transformation [[notebook](../examples/surfaces/spin_transformations/spin_transformations.ipynb)] of a triangulated surface, each vertex carries a scaled rotor representing a turn and a change of scale. A shifted Dirac operator `residual` combines triangle-to-vertex connectivity with local left multiplication, measuring on each triangle how closely the vertex rotors realize a prescribed change of curvature.

The squared size of each residual contributes to the energy in proportion to the area of its triangle. The Euclidean dual supplies the local measurement of size, and the adjugate pulls that measurement back across the triangle-to-vertex couplings to the vertices.

```python
energy = residual.adjugate()(face_areas * residual.dual())    # Odd-[vertices] <- Even+[vertices]
```

Here the metric-free adjugate [[chapter](adjugate.md#other-map-reversals)] transposes the site couplings and reverses each cell across the regressive pairing, while the Euclidean metric enters separately through the dual.

In quaternionic matrix notation the corresponding energy operator reads $A^H M_F A$, where $A$ is the shifted Dirac operator and $M_F$ contains the face areas. The conjugate transpose there combines reversal of the triangle-to-vertex couplings with conjugation of the entries.

## Appendix: sparse storage

A field map is sparse when only a small fraction of its cells are nonzero. On a coboundary from vertices to edges, each row holds just two entries for the endpoints, and a diagonal operator such as `spdiag(axes * Scalar)` stores only one active cell per site. Storing only the nonzero entries and their site indices leaves every algebraic operation on the field unchanged.

The sparse implementation [[documentation](../docs/fields.md#sparse-storage-sparse-and-sparseextensor)] currently applies maps with one input field, while dense field maps support independently indexed inputs of arbitrary arity.

## Appendix: block layout for numerical solvers

Many numerical solvers take a matrix of real numbers. A field with `n` sites and `k` blade coefficients at each site supplies a flat vector of length `n * k`. Each cell of a linear field map supplies a block with one row per output blade and one column per input blade, placed at the cell's output and input site indices.

A linear solve [[chapter](geometric_linear_algebra.md)] operates on this assembled matrix in dense or sparse storage. The coefficients of the solution then return directly to the sites, grades and orientations [[chapter](orientation.md)] of the input field.
