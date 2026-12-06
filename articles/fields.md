# Fields and field maps

An array of [extensors](multiple_lenses.md) can always be summed over an axis. This document develops what follows when that summation is recorded in the type, separating axes of independent copies from axes over which elements interact and building linear and multilinear operators between collections of elements.

Because summing over an axis relies only on addition, no single multiplication is tied to the operator. Every product of geometric algebra acts across the same entries, each entry can itself be a linear or multilinear extensor, combinatorial topologies promote into geometric operators, and the metric-free [adjugate](complementarity.md) extends directly across the whole collection.

## Additive entries without a default product

Summing contributions from an array of input elements into an array of output elements requires only addition. For each pair of an output index and an input index, an entry carries an element of the algebra; a bilinear product pairs that entry with the matching input element, and all contributions sharing an output index are summed:

```python
# Two arrays of planes (`[n]` and `[m]`) form an `[n, m]` array of rotors.
rotors = out_planes[:, None] * in_planes[None, :]   # [n, m] Rotor+
state = (rotors * spinors).sum(axis=1)              # [n] Even+

turns = rotors >> Antivector                        # [n, m] Antivector- <- Antivector-
positions = turns(points).sum(axis=1)               # [n] Antivector-

# Recording the paired axes in the type makes application perform the sum.
turn_map = turns.field(0, 1)                        # Antivector-[n] <- Antivector-[m]
positions = turn_map(points.field())                # Antivector-[n]
```

Because summation relies only on addition, the array of entries carries no default multiplication. A geometric algebra provides several distinct bilinear products, including the geometric, outer, regressive and inner products, all of which distribute over addition. The same array of multivector entries therefore acts on an array of input elements through whichever product an equation writes. An array of planes can wedge planes into lines, pair regressively with points into scalars, or multiply rotors without building a separate operator for each product. Unary algebraic operations such as reversion, grade involution, dualization and grade selection likewise act on every entry independently of how the axes are summed.

In matrix notation, real and complex matrices fuse that summation over an axis with a single fixed multiplication, with a complex entry $a + i b$ expanding into a $2 \times 2$ real block $\begin{bmatrix} a & -b \\ b & a \end{bmatrix}$ under complex multiplication alone; they sit inside this construction as the special case where the entries carry only one product.

## Batches, fields and field maps

An array of ten hinge speeds can represent ten joints belonging to one articulated robot, or one joint evaluated across ten independent copies of that robot. Operations on the ten copies act independently without mixing one robot into another, whereas the ten joints of one robot combine to move its links. Separating those two roles in the type removes the need for manual index conventions.

The term ***batch*** here means an array of independent copies of an object, such as ten robots simulated in parallel, across which operations act element by element without mixing copies. The term ***field*** here means an array of elements that belong together as one object across distinct locations, or ***sites***, such as the joints or links of one robot, where summing across sites is part of acting on the object. The term ***field map*** here means an array of extensors indexed by output and input site axes, summed over each paired input site axis whenever it is applied to a field or composed with another field map. Applying a field map to an input field sums over the input sites automatically and returns a field on the output sites, while batch axes stay outside the sites and broadcast independently across parallel copies.

In untyped array libraries, both roles sit on plain array axes, with broadcasting and contraction conventions carried by index order or Einstein-summation strings. Recording site axes inside the type expresses the distinction directly, regardless of how the underlying entries are laid out in memory.

## Extensor cells and arbitrary arity

With multivector cells decoupled from a default product, each operation picks the product at the point of use. Placing [extensors](multiple_lenses.md) inside the cells takes the next step, binding a chosen product or a more general linear or multilinear action directly into each cell so the coupled operator acts by ordinary function application.

Two structural capabilities follow immediately. First, binding a product into a multivector-celled operator by naming the input space turns each cell into a linear map, and the same structure equally holds local linear maps that cannot be written as single-sided multiplication by a multivector. Turning an element by a rigid motion uses a two-sided sandwich `motor >> x`. An elastic stiffness, a rigid-body inertia or a conductivity is an anisotropic linear map between grades and orientations, and a projection or a [duality map](complementarity.md) maps one space onto another without reducing to multiplication from one side. Allowing each cell of a field map to hold a partially bound extensor means every coupling between an input site and an output site can carry any linear map of the algebra.

An [articulated robot dynamics](../examples/mechanics/articulated/articulated.ipynb) example illustrates this directly. Each hinge carries an extrinsic line of turn, and a scalar joint speed scales that line to add a spatial velocity to every link downstream in the kinematic tree. Placing each joint's speed-to-rate map along the root-to-link paths of the tree builds one field map `joint_rates` from scalar joint speeds to link velocities:

```python
rates = joint_rates(speeds)                  # Bivector+[links]
```

Every active cell of `joint_rates` is a linear map from a scalar speed to a rigid-body rate bivector. Applying `joint_rates` to the field of joint speeds sums all ancestor hinge contributions onto every link at once, while batching over multiple robots runs in parallel along a leading batch axis.

Second, extensor cells extend coupled operators to arbitrary arity. A single-input field map has arity one, taking one field in and returning one field out. Because an extensor can take any number of arguments, the cells of a field operator can be multilinear maps of any arity. On a triangulated fluid domain ([Discrete differential geometric algebra](ddga.md)), convective acceleration pairs a carried velocity with the rate at which a second velocity crosses each triangle's simplex gradient, assembling a bilinear field operator that takes two velocity fields to an acceleration field. Likewise, a quadratic energy defined over an entire field is a bilinear operator pairing two fields across all sites to return a scalar without flattening the site axis.

In matrix-based numerical libraries, these constructions commonly appear as separate mechanisms, such as Kronecker products $A \otimes B$ for uniform block actions, element-assembly loops scattering local blocks into a global matrix via index tables, and separate tensor contractions for bilinear operators or coupled Hessians. Treating all of them as arrays of extensors summed over site axes places them under one rule.

## From topology to geometric operators

This hierarchy connects directly to combinatorial topology. A simplicial complex, a cubical grid or a branching kinematic tree carries purely combinatorial structure with no geometry, no metric and no algebra attached to it. Its incidence tables, corner readings and coboundaries are scalar field maps whose nonzero entries are plain integers such as `+1` and `-1`.

Because scalar cells sit at the bottom of the extensor hierarchy, those algebra-free topological maps promote seamlessly as soon as they meet geometric values, moving up through grade and arity while keeping the exact coupling structure of the topology.

At the first step, a scalar topological map acts directly on a field of any grade. Applying the coboundary from vertices to edges on vertex scalars computes edge differences of a potential, applying the same operator to vertex positions computes intrinsic edge displacements, and applying it to a field of rotors or bivectors computes edge differences of those higher-grade elements with zero change to the map:

```python
d = topology.d[0]                            # Scalar+[edges <- vertices]
differences = d * potential                  # Scalar+[edges]
edges = d * positions                        # Antivector-[edges]
```

At the second step, multiplying a scalar incidence map by a geometric field defined on the output or input elements promotes the scalar map into a multivector-celled operator. Weighting triangle-vertex incidences by each triangle's simplex gradients builds a vector-celled gradient operator over faces and vertices, inheriting the exact couplings of the scalar incidence map while remaining decoupled from any default product, ready to act through `*`, `^`, `&` or `|`.

At the third step, multiplying by a space or composing with local maps promotes those couplings into linear and multilinear extensor maps. Multiplying the vector-celled gradient operator by the scalar space yields the linear gradient map `(Vector+ <- Scalar+)[faces <- vertices]`, and weighting the same face-vertex incidences by `Point * (gradients & Point)` promotes them into a bilinear advection operator taking two velocity fields to an acceleration field. Geometry and physics enter by multiplying or composing typed elements onto pure scalar topology maps, keeping topology and algebra cleanly factored across every grade and arity.

In discrete exterior calculus and finite element software, a combinatorial incidence matrix holds plain integers on scalar cochains, while vector-valued or tensor-valued systems replicate that coupling pattern across separate component blocks or assemble global element matrices through per-element index maps. Promoting scalar topological maps by multiplying with multivectors and extensors carries the combinatorial coupling structure directly into arbitrary grades and arities.

## The adjugate across sites and cells

For a single-site linear map, reading it backwards across the metric-free [regressive pairing](regressive_product.md) defines its [adjugate](complementarity.md), swapping its input and output spaces to their oppositely oriented complements with no inner product and no inverse. Extending that operation to a coupled field map requires no new convention, because it follows directly from the global pairing over sites.

Two fields over the same set of sites pair by taking the regressive product at every site, with the extrinsic element on the left, and summing the scalar results across all sites. For a field map `M` sending an input field `x` to an output field `M(x)`, the global adjugate `M.adjugate()` is defined by the exact same relation that defines it at a single site:

```python
(M.adjugate()(co_field) & x).sites.sum() == (co_field & M(x)).sites.sum()
```

Expanding the right-hand side fixes what `M.adjugate()` does to every cell. At each output site, `M(x)` is the sum of the contributions sent by every coupled input site through its cell map. Distributing the regressive product across that sum turns the right-hand side into a double sum over all pairs of an output site and an input site, where each term pairs the output site's element of `co_field` against that entry's cell map applied to the input site's element of `x`.

Inside each individual entry, the single-site adjugate moves the cell map across the regressive pairing:

```python
cell.adjugate()(co_i) & x_j == co_i & cell(x_j)
```

Regrouping the double sum by input site collects, at every input site `j`, the sum of `cell.adjugate()(co_i)` over all output sites `i`, paired against `x_j`. Comparing that sum with the left-hand side fixes every entry of `M.adjugate()` uniquely. The cell coupling site `i` back to site `j` is the single-site adjugate of the cell that originally coupled `j` to `i`.

The global adjugate therefore factors into two orthogonal actions that happen together. Across the sites, it swaps output and input indices, reversing every coupling from input sites to output sites. A gather becomes a scatter, a coboundary becomes a boundary, forward propagation along a tree becomes backward accumulation toward the root, and a map spreading one element across all sites becomes a sum from a field back to one element. Inside every cell, it takes that cell's own metric-free regressive adjugate, shifting grades and orientations to their complements with the exact parity signs required by the algebra's dimension.

Three worked examples show how much physical bookkeeping disappears once site transposition and cell adjugation act together. In an [articulated robot dynamics](../examples/mechanics/articulated/articulated.ipynb) example, `joint_rates` maps scalar joint speeds to link velocities down the tree. Its adjugate `joint_rates.adjugate()(forques)` both sums link forques back up every branch and pairs each link's intrinsic forque against each joint's extrinsic line of turn, computing all generalized joint torques by virtual work in one expression. Composing the two around the field of link inertias pulls every body's inertia back into the coupled joint inertia:

```python
joint_torques = joint_rates.adjugate()(forques)                 # Antiscalar-[joints]
joint_inertia = joint_rates.adjugate()(inertias(joint_rates))   # (Antiscalar- <- Scalar+)[joints <- joints]
```

In a [spin transformations](../examples/surfaces/spin_transformations/spin_transformations.ipynb) example, the shifted Dirac residual maps even vertex rotors to intrinsic even triangle spinors. Pulling the area-weighted face dual back through `residual.adjugate()` builds the symmetric vertex energy directly:

```python
energy = residual.adjugate()(face_areas * residual.dual())      # (Odd- <- Even+)[vertices <- vertices]
```

The same line governs calculus on a topology ([Discrete differential geometric algebra](ddga.md), [Geometry and quantities](thermodynamics.md)). A simplex `gradient` maps vertex potentials to slopes on each simplex, and its adjugate maps intrinsic fluxes on each simplex back to net divergences at the vertices. Pulling a symmetric local material map back through `gradient` constructs a globally symmetric operator across the entire topology:

```python
stiffness = gradient.adjugate()(material(gradient))             # (Antiscalar- <- Scalar+)[vertices <- vertices]
```

Because `gradient.adjugate()` uses no metric, that single congruence builds an isotropic Laplacian on a curved surface, an anisotropic elasticity stiffness, a Lorentzian wave operator and a reciprocal coupled thermodynamic transport operator without altering the topology or introducing a metric outside `material`.

In matrix notation, those pullbacks read as $J^{\mathsf T} f$, $A^H M_F A$ and $A^{\mathsf T} C A$, and transposing a complex $2 \times 2$ real block $\begin{bmatrix} a & -b \\ b & a \end{bmatrix}$ gives $\begin{bmatrix} a & b \\ -b & a \end{bmatrix}$, matching the conjugate transpose $A^\dagger$. With field maps, `.adjugate()` transposes sites onto complementary spaces without a metric (carrying the grade shift $k \leftrightarrow n - k$, the flip between [intrinsic and extrinsic orientation](orientation.md) and even-dimension parity signs, separate from the metric `.adjoint()`), while pairing it with the Euclidean dual in `residual.adjugate()(face_areas * residual.dual())` conjugates each rotor entry to give $A^H M_F A$.

## Conclusion

An array of extensors can always be summed over an axis. Recording which axes carry coupled sites inside the type turns that summation into fields and field maps, letting every product of geometric algebra, linear and multilinear extensor cells, and combinatorial topologies act across sites in one oriented algebra. Because the global adjugate factors into site transposition and cell-wise regressive adjugation, coupled operators compose and pull back just as single-site maps do, providing the coupled-operator layer that [Discrete differential geometric algebra](ddga.md) builds calculus and physics upon.

## Appendix: Sparsity and solver layout

A field map is sparse when each site interacts with only a small subset of sites, leaving the remaining entries zero. On a discrete topology, for instance, every edge has only two endpoints, so every other pair of sites carries zero. Storing only the nonzero cells with their output and input site indices is an implementation optimization that leaves every product, map application and adjugate identical to a dense array of cells.

Solving a linear system `stiffness(x) == load` or finding eigenfields of a coupled operator passes the entries to standard numerical linear algebra routines that expect a flat matrix of real numbers. Because every site has a fixed number of blade coefficients, a field of `n` sites with `k` blades per site reshapes into a vector of length `n * k`, and a coupled map packs into a block matrix of size `(n_out * k_out)` by `(n_in * k_in)`, stored either dense or sparse. The solver operates on that matrix of numbers, and the solution vector reshapes back into a field carrying its original site axis, grade and orientation.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): single-site extensors as partial applications, geometric maps and multilinear operators.
- [Complementarity](complementarity.md): the metric-free regressive pairing and single-site adjugate that extend here across sites.
- [Discrete differential geometric algebra](ddga.md): simplex gradients, material pullbacks and higher-grade, higher-arity operators assembled as field maps on a topology.
- [Geometry and quantities](thermodynamics.md): coupled thermodynamic storage and transport built from material maps pulled back through field adjugates.
- [Fields and field maps](../docs/fields.md): the library reference for dense and sparse field storage, constructors and solver dispatch.
