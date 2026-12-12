# Fields and field maps

This document examines how linear and multilinear maps in geometric algebra extend from individual objects to collections. A linear map between two collections can itself be expressed as an array of [extensors](multiple_lenses.md).

Summing over an array axis requires only addition, so the geometric operation that produces each contribution can be chosen independently. The same separation applies to maps of any number of arguments. For linear maps it also determines how they compose and how their [adjugates](adjugate.md) act.

## Summing arrays of multivectors

In the product of a matrix and a vector, each row gives one output by summing over the columns. For a matrix of real numbers, ordinary multiplication determines the contribution of each column. For an array of multivectors, the same sum admits a choice of products.

For example, in three-dimensional Euclidean space the product of two unit planes gives a rotor representing two successive reflections. Pairing `m` input planes with `n` output planes gives an array of rotors with `n` rows and `m` columns.

```python
rotors = out_planes[:, None] * in_planes[None, :]    # [n, m] Rotor+
```

A rotor acts on a spinor by multiplication from the left. With one spinor per column, the sum along each row gives an output spinor.

```python
state = (rotors * spinors).sum(axis=1)              # [n] Even+
```

The same rotors act on displacements by the two-sided sandwich product. Each column supplies a displacement and each row gives the sum of the rotated displacements.

```python
net = (rotors >> directions).sum(axis=1)            # [n] Antivector-
```

Two entries `R` and `-R` in a row give contributions that cancel for equal input spinors. For equal displacements both entries produce the same rotation, so their contributions add to twice the rotated displacement.

Since the rotation is linear in the displacement, the operation itself can occupy an entry of the array. Supplying the space of displacements `Antivector` in the sandwich product gives an array `turns` of linear maps.

```python
turns = rotors >> Antivector                        # [n, m] Antivector- <- Antivector-
net = turns(directions).sum(axis=1)                 # [n] Antivector-
```

Adding the rotation maps for `R` and `-R` gives twice the same map, even though the rotors themselves sum to zero. An array of rotors leaves the choice of action open, while an array of linear maps includes that choice in its entries.

## Batches, fields and field maps

An array axis can have different physical meanings even when its length and the type of its entries are fixed. Ten hinge speeds could describe ten joints of one humanoid or the same joint on ten independent humanoids.

In the first case, several joints can contribute to the motion of a single limb. For example, the shoulder and elbow both contribute to the motion of the forearm. In the second case, each humanoid moves independently of the other nine.

The term ***batch*** here means a collection of independent copies. A ***field*** is a collection of values that belong together as one object, with each value attached to a ***site***. The joints of one humanoid are the sites of a field of hinge speeds, so simulating several humanoids together gives a batch of fields.

The geometry of a value and its place in a collection can change independently. Rotating the humanoid turns all its hinge axes, while renumbering the joints rearranges the entries without moving a single hinge.

The term ***field map*** here means an extensor acting on one or more fields. In a linear field map each row corresponds to an output site and each column to an input site. The cell at their intersection maps the value at one site to its contribution at the other.

Recording the input and output axes in the type makes summation over the input sites part of applying the map. For example, the array of rotations `turns` then acts directly on a field of displacements.

```python
turn_map = turns.field(0, 1)                        # Antivector-[n] <- Antivector-[m]
net = turn_map(directions.field())                  # Antivector-[n]
```

For a batch of displacement fields, the sum runs over the columns independently for each member of the batch.

When two linear field maps compose, each intermediate site gives one way for an input to contribute to an output. The contribution along that path is the composition of two cell maps, so the sum over intermediate sites adds linear maps.

## Extensor cells and arbitrary arity

Any linear map between the geometric objects at two sites can occupy a cell of a field map. Conversely, a linear map on the whole field determines its cells through the response to one input site at a time.

For example, a model of an [articulated humanoid](../examples/mechanics/articulated/articulated.ipynb) represents each hinge axis by a bivector in projective geometric algebra. At a given pose, multiplying this axis by the hinge speed gives the contribution of the joint to a link's spatial velocity.

With the torso held fixed, turning the right elbow alone moves the forearm, while turning the right shoulder moves both arm segments. The response of all the links to one hinge gives a column of the field map `joint_rates`. Summing along a row gives the spatial velocity of one link due to all the hinges.

```python
rates = joint_rates(speeds)                         # Bivector+[links]
```

Any field is a sum of fields supported at individual sites. By linearity, the responses to these fields add up to the response to the entire input. This is why a collection of linear maps between individual sites suffices to describe an arbitrary linear map between fields.

### Two input fields

The arity of a field map counts its arguments. For a bilinear map each contribution to an output comes from a pair of sites, one from each input field. Each cell therefore takes two arguments and the sum runs over both input axes.

For example, a [fluid flowing over a surface](../examples/fluids/eigen_fluids/eigen_fluids.ipynb) can be described by a superposition of modes. The stream function determines the velocity of the fluid, while the vorticity measures its local rotation. The flow due to one mode of the stream function can transport vorticity in a second mode and excite a third.

The modes serve as sites, with one [interaction coefficient](../docs/extensors.md#20-laplacian-eigenfunction-fluids) for each triple of modes on the surface. Each cell of the bilinear map `structure` multiplies its coefficient by the corresponding stream function and vorticity amplitudes. Summing over both input axes gives the contribution of advection to each output mode.

```python
structure = (coefficients * Scalar * Scalar).field(0, 1, 2)   # Scalar+[modes] <- (Scalar+[modes], Scalar+[modes])
advection = structure(stream, vorticity)                      # Scalar+[modes]
```

Fixing the stream function leaves a linear map `structure(stream, Scalar)` on the vorticity. In this example the stream function in turn depends linearly on the vorticity, so advection is quadratic in the vorticity.

Each additional field argument introduces another input axis to sum over. The fields can have different sets of sites and their values can belong to different spaces in the algebra.

## From topology to geometric operators

A topology can determine which cells contribute to a field map. For example, the links of the humanoid form a tree rooted at the torso. Each link receives a contribution from every hinge on its path from the torso.

The scalar array `paths` has a row for each link and a column for each hinge. An entry is one if the hinge lies on the path and zero otherwise. Each hinge axis defines a map from a scalar speed to a spatial velocity. Placing these maps along the diagonal converts the speeds to velocities before the path sum.

```python
joint_rates = paths * spdiag(axes * Scalar)         # (Bivector+ <- Scalar+)[links <- joints]
```

Changing the pose of the humanoid turns the hinge axes while leaving the paths intact. Expressed in a common frame, the contribution of a hinge is the same spatial velocity for every link downstream of it.

### Differences and derivatives

A topological map with scalar entries can act on fields of any grade. On a simplicial topology, for example, the coboundary from vertices to edges assigns opposite signs to the two endpoints of each edge. The same array gives differences of potential when applied to vertex potentials and edge displacements when applied to vertex positions.

```python
d = topology.d[0]                                  # Scalar+[edges <- vertices]
differences = d * potential                         # Scalar+[edges]
edges = d * positions                              # Antivector-[edges]
```

An array of geometric elements also leaves the choice of product open. For example, each corner of a triangle has a [simplex gradient](ddga.md#the-gradient-of-a-simplex) represented by a plane. Placing these planes in the rows for their triangles and the columns for their vertices gives an array `gradients`.

Multiplying each plane by the potential at its vertex and summing gives the gradient of the potential on each triangle. Pairing the same planes with vertex velocities by the regressive product and summing gives the divergence of the velocity. Both sums run over the same three vertices of each triangle.

```python
slope = gradients * potential                       # Vector+[faces]
divergence = gradients & velocities                 # Scalar+[faces]
```

The local operation can also take two arguments. In [fluid advection](ddga.md#out-along-the-arity-axis) the velocity of a moving parcel determines how quickly each corner's interpolation weight changes. Multiplying these rates by the velocities at the respective corners and summing gives the convective acceleration.

## The adjugate across sites and cells

Two fields of [complementary quantities](complementarity.md) pair by taking the [regressive product](regressive_product.md) at each site and summing the resulting scalars. Moving a linear field map across this pairing reverses the direction of every contribution.

For example, the loads on the links of the humanoid do work as the hinges turn. An intrinsic [forque](adjugate.md#pullbacks-symmetry-and-congruences) represents the combined force and torque on a link. Pairing the spatial velocity of the link with this forque gives the power delivered to it.

The contribution of a single hinge to that power is its speed times the torque exerted on it by the load. The [adjugate](adjugate.md) of the cell that maps hinge speed to link velocity therefore maps the link's forque to a torque at the hinge.

The power can be summed by link or by hinge. The row for the forearm collects the contributions of the shoulder and elbow to its motion. In reverse, the column for a shoulder hinge collects the loads on both the upper arm and the forearm. Each load contributes through the adjugate of its own cell.

```python
joint_torques = joint_rates.adjugate()(forques)     # Antiscalar-[joints]
(rates & forques).sites.sum() == (speeds & joint_torques).sites.sum()   # [] Scalar+
```

The two sums give the same total power for every choice of hinge speeds and link loads. This [equality of the two sums](#appendix-the-pairing-over-sites) determines the adjugate of the entire field map.

Taking the adjugate of a linear field map transposes the array of cells and takes the adjugate of each cell. For instance, the adjugate of a map that copies one value to every site sums the contributions from those sites. Operations such as reversion and grade selection act within each cell and leave the site indices in place.

### Coupled inertia

The inertia of each link maps its spatial velocity to its momentum. Pulling these inertias back through `joint_rates` gives the joint inertia, which maps hinge speeds to joint momenta for a fixed torso.

```python
joint_inertia = joint_rates.adjugate()(inertias(joint_rates))   # (Antiscalar- <- Scalar+)[joints <- joints]
```

Each link has its own inertia, yet the joint inertia couples different hinges. The motion of the forearm depends on both shoulder and elbow speeds, so its kinetic energy can contain a product of the two. Two hinges on separate branches have no link in common and therefore no such contribution.

### Operators on a triangulation

The same pullback turns a material law on individual triangles into a coupled operator on the vertices. With scalar potentials as inputs, the array of simplex gradients defines the linear field map `gradient`. A material maps the gradient on each triangle to an area-weighted flux, which the adjugate gathers at the vertices.

```python
gradient = gradients * Scalar                                # (Vector+ <- Scalar+)[faces <- vertices]
stiffness = gradient.adjugate()(material(gradient))            # (Antiscalar- <- Scalar+)[vertices <- vertices]
```

The triangles shared by two vertices determine their coupling just as the links shared by two hinges determine theirs. A symmetric material gives a symmetric stiffness because pulling a map back through the adjugate preserves its symmetry. The same construction applies to the [residual energy of a spin transformation](#spin-transformations) and to [coupled transport](thermodynamics.md).

## Conclusion

A field map is an extensor whose arguments are themselves collections of geometric objects. Multilinearity determines the response to entire fields from the response to each combination of sites, one from each input field.

The choice of geometric operation at each cell is independent of the sum over sites. Different products can therefore act across the same array of multivectors. Once the operation is chosen, the resulting maps can themselves be added and composed.

The adjugate of a linear field map follows from that same separation. Moving each contribution across the geometric pairing gives the adjugate of the cell. Summing those contributions at the original input sites transposes the couplings.

## Appendix: the pairing over sites

A [linear map and its adjugate](adjugate.md#definition-and-algebraic-properties) give equal scalar readings on opposite sides of the regressive pairing. For example, a linear field map `M` can take a field `x` of intrinsic elements to another intrinsic field. A complementary extrinsic field `co_field` then measures its output, with one scalar contribution per site.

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

In matrix notation, the map $J$ from joint speeds to link velocities gives joint torques $J^{\mathsf T} f$ from link loads $f$ in paired bases. The joint inertia is $J^{\mathsf T} M J$ for the block diagonal array $M$ of link inertias. In the same notation the pullback of a material $C$ through a gradient matrix $A$ gives the finite element stiffness $A^{\mathsf T} C A$.

In array notation, an index can range over a batch of independent problems or over the components of a single problem. The summation indices in an expression distinguish the two. A field map records the site axes as part of its type, so the same distinction persists when the map is passed on to another calculation.

For a uniform operation $B$ at every coupling of a scalar matrix $P$, the block matrix is the Kronecker product $P \otimes B$. In a humanoid the local operation varies from hinge to hinge. The block matrix for the motion of the links repeats the same hinge axis at every active entry in a column.

### Spin transformations

In a [spin transformation](../examples/surfaces/spin_transformations/spin_transformations.ipynb) of a triangulated surface, each vertex carries a scaled rotor representing a turn and a change of scale. A shifted Dirac operator `residual` measures on each triangle how closely the rotors realize a prescribed change of curvature. Each triangle receives a contribution from each of its corners by multiplication from the left.

The squared size of each residual contributes to the energy in proportion to the area of its triangle. The Euclidean dual supplies the local measurement of size, and the adjugate pulls that measurement back to the vertices.

```python
energy = residual.adjugate()(face_areas * residual.dual())    # (Odd- <- Even+)[vertices <- vertices]
```

In quaternionic matrix notation the corresponding energy operator reads $A^H M_F A$, where $A$ is the shifted Dirac operator and $M_F$ contains the face areas. The conjugate transpose combines reversal of the couplings with conjugation of the entries. In the geometric expression the [metric-free adjugate](adjugate.md#other-map-reversals) reverses the map across the regressive pairing, while the Euclidean metric enters through the dual.

## Appendix: sparsity and solver layout

A field map is sparse when only a small fraction of its cells contribute. For example, a row of the coboundary from vertices to edges has just two nonzero entries, one for each endpoint. Storing only those entries and their site indices leaves the operation on the field unchanged.

The [sparse implementation](../docs/fields.md#sparse-storage-sparse-and-sparseextensor) currently applies maps with one input field, while dense field maps support independently indexed inputs of arbitrary arity.

Many numerical solvers take a matrix of real numbers. A field with `n` sites and `k` blade coefficients at each site supplies a vector of length `n * k`. Each cell of a linear field map supplies a block with one row per output blade and one column per input blade.

A [linear solve](geometric_linear_algebra.md) uses the assembled matrix in dense or sparse storage. The coefficients of the solution return to the sites, grades and [orientations](orientation.md) of the input field.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): single-site extensors as partial applications, geometric maps and multilinear operators.
- [Complementarity](complementarity.md): the metric-free regressive pairing and duality maps that extend here across sites.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, its algebraic properties and its comparison with other map reversals.
- [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions, singular values and traces across single-site maps and coupled fields.
- [Discrete differential geometric algebra](ddga.md): simplex gradients, material pullbacks and higher-grade, higher-arity operators assembled as field maps on a topology.
- [Geometry and quantities](thermodynamics.md): coupled thermodynamic storage and transport built from material maps pulled back through field adjugates.
- [Fields and field maps](../docs/fields.md): the library reference for dense and sparse field storage, constructors and solver dispatch.
