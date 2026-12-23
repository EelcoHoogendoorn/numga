# Discrete differential geometric algebra

A discrete statement of the fundamental theorem of geometric calculus defines the simplex gradient as an element of geometric algebra. Because that gradient lives inside the same algebra as the fields it acts on, the full family of geometric products and extensors [[chapter](multiple_lenses.md)] becomes available to discrete differential geometry.

Once the discrete gradient is an algebraic element rather than a separate scalar routine, a simplicial topology contributes only combinatorial incidence while geometric products and map reversals handle the rest. Fields of arbitrary grade, operators of arbitrary arity and fields whose values are themselves linear maps all follow the same discrete rules.

## The gradient of a simplex

A potential on a simplicial topology is given by scalar values at its vertices. The boundary of an oriented edge consists of its head and tail with opposite signs. The coboundary `simplex.d[0]` therefore computes the change in potential along each edge by subtracting the tail value from the head value [[reference](#ref-1)].

Applied to the vertex positions, the same coboundary gives the edge displacement along each edge. The term ***simplex gradient*** here means an element of the algebra whose regressive product [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)] with each edge displacement equals the corresponding change in potential.

```python
directions = simplex.d[0] * positions               # Antivector-[E]
gradient & directions == simplex.d[0] * potential   # Scalar+[E]
```

On a triangle, one simplex gradient satisfies all three edge relations simultaneously. The three edge displacements around a triangle sum to zero, and the three potential differences around the same loop also sum to zero. Any element matching the potential changes along two edges therefore matches the third edge automatically.

Along a chain of edges, each interior vertex enters the coboundary sum with opposite signs on arrival and departure, so all interior potential values cancel. Because the simplex gradient reproduces every edge's potential difference, summing its edge readings along a path equals the change in potential between the path's endpoints. That equality is the fundamental theorem of geometric calculus on a one-dimensional chain.

Each corner of a simplex has its own corner gradient, defined by the potential that equals one at that corner and zero at every other corner. Weighting each corner gradient by the potential value at its corner and summing over the simplex gives the simplex gradient of any vertex potential.

Along any edge, every corner gradient except those of its two endpoints reads zero because the edge connects two corners where that potential vanishes. Only the two endpoint gradients contribute along an edge, so two neighbouring triangles sharing an edge can have different simplex gradients while returning the same change in potential along their shared edge.

Explicit constructions for these corner gradients include spanning-edge solves and projective quotients [[appendix](#appendix-simplex-gradients-by-linear-solve-and-projective-quotient)], higher-degree subsimplex quotients [[appendix](#higher-degrees)], extensions to unread ambient directions and curved surfaces [[appendix](#appendix-unread-ambient-directions-and-embedded-surfaces)], and the planar opposite-side formula [[appendix](#appendix-a-triangle-in-the-euclidean-plane)]. Pairs of the same corner gradients also build an exact basis for symmetric bilinear forms whose coordinates are a simplex's squared edge lengths [[appendix](#appendix-the-metric-of-a-simplex)].

<a id="the-derivative-one-degree-up"></a>

## The fundamental theorem one degree up

One degree higher, the fundamental theorem relates a geometric quantity on a face to a field given on its boundary edges. Unlike differences of a vertex potential, which always sum to zero around a closed face, an edge field can be assigned independently on each edge.

In the plane, an extrinsic vector field can carry both a circulation along an edge and a flux across it. Taking the geometric product of each edge displacement with the field value on that edge combines both readings into a single even element `readings`. On a triangle with corners `a`, `b` and `c`, the coboundary `simplex.d[1]` sums these edge readings around the boundary, defining the face quantity `face_reading` through the triangle's signed `area`.

```python
area = ((b - a) & (c - a)) / 2                     # [] Scalar-
area * face_reading == -(simplex.d[1] * readings)  # [] Even-
```

The minus sign matches the sign convention of the corner gradients, where the two boundary edges meeting at a corner sum to minus the opposite side. Taking the bivector part of `face_reading` sums the edge circulations and recovers the discrete curl, whereas taking the scalar part sums the fluxes across the edges and recovers the discrete divergence. Through the geometric product, an extrinsic vector field [[chapter](orientation.md)] yields both parts together in one face element [[notebook](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb)].

Two consistently oriented triangles sharing an interior edge traverse that edge in opposite directions, so adding their boundary sums cancels the shared edge reading. Just as interior vertices cancelled along a path of edges, the sum of area-weighted face readings over a triangulated region depends only on the field along the region's boundary.

## The pullback of a material

Geometry alone determines how a potential varies across each simplex, whereas a physical material determines how the medium responds to that gradient. Two conducting sheets of identical shape, for instance, carry different currents under the same voltage distribution.

On a triangulated conducting sheet [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)], the corner gradients assemble into a linear field map `gradient` [[chapter](fields.md#from-topology-to-geometric-operators)] sending vertex potentials to triangle gradients. On each triangle, a material map `medium` combines conductivity and area to map that gradient to an area-weighted flux.

Assembling these local responses into an operator on vertex potentials is governed by power balance. At each vertex, electrical power is the voltage paired with the net current entering there. Across the triangulation, total power supplied at the vertices must equal total power dissipated across the triangles.

The adjugate [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)] extended over site axes [[chapter](fields.md#the-adjugate-across-sites-and-cells)] enforces that balance automatically. Applying `gradient.adjugate()` to `medium(gradient)` gathers the surrounding triangle fluxes back to each vertex while preserving the total power pairing [[appendix](#appendix-discrete-calculus-identities)].

```python
conductance = gradient.adjugate()(medium(gradient))  # (Antiscalar- <- Scalar+)[V <- V]
```

Here `conductance` maps vertex potentials to injected currents, so pairing a potential with `conductance(potential)` gives a positive dissipation rate. Physical area-weighted current flows down the voltage gradient with the opposite sign (`-medium(gradient(potential))`).

Because the defining edge relation of the simplex gradient uses no metric, the same `gradient` map works unchanged whenever the material changes its metric signature. Supplying a Euclidean metric on triangles builds a surface Laplacian [[notebook](../examples/fluids/eigen_fluids/eigen_fluids.ipynb)], recovering finite-element stiffness assembly and cotangent weights [[appendix](#appendix-finite-element-stiffness-and-cotangent-weights)]. Pulling the metric back over triangles also avoids the negative edge energies of circumcentric Hodge stars on obtuse triangles [[appendix](#appendix-circumcentric-hodge-stars-on-obtuse-triangles)]. Supplying a Lorentzian metric on spacetime simplices instead builds a wave operator [[notebook](../examples/relativity/moving_mirror/moving_mirror.ipynb)].

## Up the grade axis

Because each corner's simplex gradient pairs with a displacement to produce a scalar, the same scalar corner weights act on vertex fields of any grade or mixture of grades. Moving up the grade axis runs from scalars and vectors through bivectors to mixed-grade rotors and motors, keeping every geometric product available on each simplex.

A bivector field, for example, can represent a magnetic field on spatial triangles or an electromagnetic field in spacetime. Pairing that bivector with oriented faces or swept edges measures magnetic flux and electromotive force [[appendix](#appendix-physical-model-identities)], as in Beltrami fields [[notebook](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb)] and an eddy brake [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)]. Combining corner gradients with bivector values uses the same algebraic products as combining them with scalar potentials or vector fields.

Mixed-grade elements bring rotations and rigid motions onto the same footing. In a frame fields example [[notebook](../examples/surfaces/frame_fields/frame_fields.ipynb)], each triangle corner carries a rotor whose corner-weighted sum blends across the triangle. Multiplying each corner rotor by the scalar reading of its corner gradient against `Antivector`, the space of displacements, constructs the linear map sending any displacement to the change in that blend.

```python
rotor_change = (corner_rotors * (gradients & Antivector)).sum(axis=0)  # [] Even+ <- Antivector-
```

Along any edge, this map returns the difference between the endpoint rotors, just as the simplex gradient of a potential returned the voltage difference. Because a linear blend of rotors can change in magnitude as well as orientation, normalizing a nonvanishing blend of sign-aligned corner rotors in three dimensions recovers a unit frame at each interior point.

Comparing tangent directions across curved triangles also relies on rotors. A connection [[notebook](../examples/surfaces/connections/connections.ipynb)] transports a tangent direction from one end of an edge into the tangent plane at the other. Between two non-opposite unit surface patches `tails` and `heads`, the rotor for the shortest turn carrying one tangent plane onto the other is the square root of their geometric product.

```python
turns = (heads * tails).square_root()  # Even+[E]
```

Transporting a direction around a closed loop of edges can rotate it within its starting tangent plane, with the product of edge rotors giving the loop's holonomy. Taking edge differences after applying those transport rotors and pulling a metric material back through the resulting difference map builds a Laplacian on tangent fields.

Rotors also serve as the unknowns of a geometric deformation problem. The animation of a clamped bar [[notebook](../examples/surfaces/arap/arap.ipynb)] shows the free end bending upward through a right angle while every cross-section keeps its shape.

<p align="center"><a href="../examples/surfaces/arap/arap.ipynb"><img src="../plots/arap_bending.gif" alt="A triangulated bar clamped at one end and bent upward through a right angle while keeping its cross-section" width="400" /></a></p>

*A triangulated bar clamped at one end bends upward through a right angle at the other while keeping its cross-section intact [[notebook](../examples/surfaces/arap/arap.ipynb)].*

To preserve local shape across that large bend, each vertex carries a rotor aligning its incident rest edges with their deformed positions. Alternating local rotation fits with a global linear solve for vertex positions updates the bar. In three-dimensional Euclidean space, every unit even multivector represents a proper rotation. Solving a symmetric eigenproblem over even multivectors therefore returns proper rotations without reflection fixes [[chapter](geometric_linear_algebra.md#proper-rotations-on-a-rotor-subspace)], in contrast with singular-value fits and scalar transport angles [[appendix](#appendix-transport-angles-and-singular-value-rotation-fits)].

## Out along the arity axis

The arity [[chapter](fields.md#extensor-cells-and-arbitrary-arity)] of an operator counts its arguments and varies independently of the grades of the values it combines. Fluid advection illustrates a bilinear operator acting on two velocity inputs. Even in a steady flow, a fluid parcel accelerates around a bend because the velocity varies across space as it moves. Computing convective acceleration therefore distinguishes the carried velocity field at the simplex corners from the carrying velocity of the moving parcel.

On a triangle, each corner contributes a bilinear map taking that corner's carried velocity as its first `Antivector` argument and the parcel's carrying velocity as its second `Antivector` argument. Pairing the second velocity with `corner_gradient` reads the rate at which that corner's weight changes along the motion, scaling the carried velocity at that corner.

```python
corner_advection = Antivector * (corner_gradient & Antivector)  # [] Antivector- <- (Antivector-, Antivector-)
```

Binding either argument yields a unary map on the remaining velocity, just as binding corner rotors earlier gave a unary map on displacements. Binding each corner's own velocity to the first argument, binding the parcel velocity to the second, and summing over the triangle's corners gives the carried velocity's rate of change along the motion [[appendix](#appendix-vector-calculus-advection)]. Because the construction is linear in each velocity separately, supplying the same velocity field to both arguments produces quadratic self-advection, as in shift advection on a triangulated three-sphere [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)].

Higher-arity extensors extend the same assembly across distinct spaces and beyond two arguments. In a piezoelectric strip [[notebook](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb)], a single bilinear energy pairs voltage with mechanical displacement across each triangle, so applying a voltage bends the strip while bending induces charge through the adjugate [[appendix](#appendix-coupled-responses)].

In linear elasticity [[notebook](../examples/mechanics/seismic_waves/seismic_waves.ipynb)], the constitutive law `material` takes four arguments: two simplex gradients and two displacements. Binding the corner gradients `gradient_a` and `gradient_b` of any pair of corners on a triangle leaves a bilinear work map on their displacements.

```python
work = material(gradient_a, gradient_b, Antivector, Antivector)  # [] Scalar+ <- (Antivector-, Antivector-)
```

Assembling these corner-pair work maps across the triangulation yields the elastic stiffness operator of the body. Partial application thus moves between arities within one algebra [[appendix](#appendix-numga-examples-by-grade-and-arity)].

## Fields of maps

The values stored at the vertices of a simplicial topology do not have to be single multivector elements. A vertex value can itself be an extensor, a linear map between geometric spaces. Because simplex gradients are ordinary elements of the geometric algebra, they combine with map-valued vertex fields through the same products, contractions and map applications used for scalars, vectors and rotors.

In an active liquid-crystal film [[notebook](../examples/fluids/liquid_crystals/liquid_crystals.ipynb)], for example, each vertex carries a symmetric traceless alignment map from directions to directions. Applying each corner's alignment map to the dual of its corner simplex gradient and summing over a triangle gives the active stress divergence. Pairing the corner gradients with the flow velocity advects that alignment-map field across the triangles without separating its matrix entries.

A curved three-sphere tiled by six hundred tetrahedra [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)] illustrates how the same simplex-gradient algebra acts on a field of linear maps in three dimensions. The animation shows three spring-bound tetrahedral crystals inside the closed three-sphere responding to a nonlinear standing gravitational wave.

<p align="center"><a href="../examples/relativity/gravitational_waves/coframe_waves.ipynb"><img src="https://media.numga.org/articles/gravitational_waves_coframe_inside-2d60ece3.webp" alt="Interior view of a curved 600-cell three-sphere showing three spring-bound tetrahedral crystals responding to a nonlinear standing gravitational wave inside swaying Hopf guardrail rings" width="400" /></a></p>

*Inside a closed three-sphere of six hundred tetrahedra, three spring-bound tetrahedral crystals respond to a standing gravitational wave across swaying reference rings [[code](../examples/relativity/gravitational_waves/coframe_scenarios.py)].*

At each vertex, a linear coframe maps coordinate steps to local orthonormal steps, and its adjugate maps planes to planes. Because an algebraic product with an extensor acts on the extensor's output, wedging each corner's simplex gradient with its corner coframe's adjugate turns a plane-valued linear map into a bivector-valued linear map.

Summing those exterior products over a tetrahedron's four corners measures how the coframe varies relative to the local reference frame. Adding `background_curl` applied to the tetrahedron's average coframe adjugate accounts for the twisting of the reference frame itself on the round three-sphere.

```python
d_coframe = (frame_gradients ^ corner_coframes.adjugate()).sum(axis=0) + background_curl(tet_coframe.adjugate())  # [...] Bivector+ <- Vector+
```

The resulting bivector-valued linear map contributes to determining the spin connection on each tetrahedron, where the gravitational model continues [[chapter](coframe_gravity.md)]. The same simplex gradients introduced by reading potential differences along triangle edges thus combine seamlessly with fields of linear maps on a curved space.

## Conclusion

When the simplex gradient belongs to geometric algebra, edge readings, boundary cancellation, local material pullbacks and fields of maps all share one algebraic framework. The topology supplies only combinatorial incidence and coboundaries, the simplex gradients encode the cell geometry, and the adjugate transfers local constitutive laws to global vertex operators while preserving energy pairing.

Because corner gradients read displacements as scalars and extensors accept typed inputs from any combination of spaces, field representation and operator arity are independent choices. Both vary freely across the same discrete construction without requiring a separate formalism for each combination [[appendix](#appendix-numga-examples-by-grade-and-arity)].

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): how multilinear maps arise from partial products, transform under motions and assemble from dyads.
- [Why orientation](orientation.md): why geometric constructions and positive physical energies require intrinsic and extrinsic orientation.
- [The regressive product](regressive_product.md): how the regressive product pairs orientations, joins points, contracts fields and builds linear maps and their adjugates.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing and the pullback of a material.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
- [Complementarity](complementarity.md): how complementary pairings extend across geometry, mechanics, estimation and physics.
- [Fields and field maps](fields.md): coupled site axes, combinatorial topologies and the assembly of local maps into global operators.
- [Geometric linear algebra](geometric_linear_algebra.md): linear solving, spectral decompositions, explicit metrics and map equations in geometric algebra.
- [Discrete geometric waves](discrete_geometric_waves.md): explicit staggered symplectic wave schemes on cubical grids across grades and dimensions.
- [Geometry and quantities](thermodynamics.md): equilibrium and transport thermodynamics in algebras extended with null directions for extensive quantities.
- [Coframe gravity](coframe_gravity.md): general relativity from a linear coframe and spin connection, including nonlinear waves on the triangulated three-sphere.

## Appendix: simplex gradients by linear solve and projective quotient

The defining edge equation determines how a potential varies in every direction spanned by a simplex's edges. When those edge directions span the ambient space, all corner gradients can be solved at once. Forming the linear map `frame` that pairs `Vector`, the space of gradients, with each edge direction and sums the directions weighted by those readings sets up the linear solve.

```python
frame = (directions * (Vector & directions)).sites.sum()          # [] Antivector- <- Vector+
gradients = frame.solve(simplex.d[0].adjugate() * directions)     # Vector+[V]
```

In the projective plane, the corners of a triangle are points of unit homogeneous weight. Because differences between unit-weight points have zero weight, edge readings leave the homogeneous weight component of a gradient undetermined. Requiring each corner gradient to read the potential at the points themselves fixes that component.

The line `b & c` joining the side opposite corner `a`, for instance, pairs to zero with both `b` and `c`. Dividing by the join `a & b & c` of all three corners scales it to pair to one at `a`.

```python
gradient_a = (b & c) / (a & b & c)    # [] Vector+
```

Replacing `a` by any unit-weight point `p` gives a triangle whose oriented area is `gradient_a & p` times the original area. Adding a constant to all three vertex potentials shifts the reading at every point by that constant while leaving all edge differences unchanged.

The same regressive quotient [[chapter](regressive_product.md#simplex-gradients)] works in any dimension. Joining the corners of each opposite facet and dividing by that facet's join with the remaining corner produces all corner gradients together on every simplex, as on the tetrahedra of the three-sphere [[notebook](../examples/relativity/gravitational_waves/waves.ipynb)].

```python
corners = topology.incidence[-1, 0] * vertices                              # [...] Antivector-
facets = reduce(and_, corners[topology.corners[-1, -2]])                    # [...] Vector-
gradients = facets / (facets & corners)                                     # [...] Vector+
```

In finite element terminology, the corner gradients evaluated at a point give its barycentric coordinates. In matrix notation, placing the homogeneous coordinates of the corners as the columns of a matrix $A$ yields barycentric coordinates solving $A\lambda = x$. The gradients then form the rows of $A^{-1}$, and the ratio of oriented volumes expresses Cramer's rule, $\lambda_i = \det A_i(x)/\det A$.

<a id="higher-degrees"></a>

## Appendix: higher-degree subsimplex gradients

The projective quotient for corner gradients extends from vertices to oriented subsimplices of any degree, such as edges or faces [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)]. On a tetrahedron, joining the corners outside a subsimplex of degree `m` gives the numerator, and joining that complement with the subsimplex itself gives the denominator.

```python
complements = reduce(and_, topology.off[3, m] * vertices)   # [...] intrinsic blade of grade m + 1
spans = reduce(and_, topology.on[3, m] * vertices)          # [...] intrinsic blade of grade 3 - m
subsimplex_gradients = complements / (complements & spans)  # [...] extrinsic blade of grade m + 1
```

Because the complementary corners appear in the same order in numerator and denominator, their ordering cancels. Each resulting gradient pairs to one on the join of its own subsimplex and to zero on every other subsimplex of the same degree [[lean](../lean/DeterminantPairing.lean)]. Pairing it with a point `p` evaluates the local subsimplex field `subsimplex_gradients & p` at `p`.

In finite element exterior calculus [[reference](#ref-8)], these evaluations are called Whitney forms and are written as alternating combinations of barycentric coordinates and their differentials up to the normalization of the oriented element:

$$
\sum_j (-1)^j \lambda_{i_j}\thinspace\mathrm d\lambda_{i_0}\wedge\cdots\wedge\widehat{\mathrm d\lambda_{i_j}}\wedge\cdots\wedge\mathrm d\lambda_{i_m}.
$$

## Appendix: unread ambient directions and embedded surfaces

When a simplex occupies only a subspace of a larger ambient algebra, the edge relations alone do not constrain the gradient along directions outside the simplex. A model supplies those remaining conditions either by joining unread directions in a regressive quotient or by selecting a tangent representative through a metric.

A static potential on a triangle in spacetime, for example, is constant along the `time` direction. Joining two triangle sides with `time` gives `double_areas`. Joining each opposite side with `time` and dividing then yields a gradient that reads zero along time, as in an eddy brake [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)]. On the triangulated three-sphere in five-dimensional spacetime [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)], joining each opposite tetrahedral facet with the time direction serves the same role.

```python
double_areas = (sides[0] & sides[1]) & time   # Scalar-[F]
gradients = (time & sides) / double_areas     # [...] Vector+[F]
```

Models that extend space with null directions for extensive quantities work the same way without requiring a metric inverse. In a rubber band example [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)], joining each triangle side with the null `entropy` direction produces spatial gradients that read zero along entropy.

```python
double_areas = (sides[0] & sides[1]) & entropy  # Scalar-[F]
gradients = (entropy & sides) / double_areas    # [...] Vector+[F]
```

In a projective convection model [[notebook](../examples/fluids/convection/convection.ipynb)], the algebra carries `volume`, `mass` and `entropy` as null directions alongside unit-weight points. Joining each opposite side's projective line `facing_lines` with `unread = volume & mass & entropy` and normalizing at the corners constructs the spatial corner gradients without inverting the degenerate metric.

```python
unread = volume & mass & entropy                                               # [] Antitrivector-
gradients = (facing_lines & unread) / (facing_lines & unread & corners)        # [...] Vector+[F]
```

On a curved surface embedded in three-dimensional space, the tangent plane varies from face to face. In a minimal surface example [[notebook](../examples/surfaces/minimal_surfaces/minimal_surfaces.ipynb)], the Euclidean metric selects the gradient tangent to each face through the inner product with the inverse face patch.

```python
corner_gradients = (sides | patches.inverse()) / 2   # [...] Vector+[F]
```

## Appendix: a triangle in the Euclidean plane

In the Euclidean plane, vertex differences alone suffice to build each corner gradient. On a triangle with corners `a`, `b` and `c`, the opposite edge `c - b` pairs to zero with itself and to twice the oriented `area` with `a - b`. Dividing by twice the area therefore gives the corner gradient at `a`.

Multiplying each corner gradient by a vertex vector value and summing gives the face geometric-product relation used in a Dirac–Kähler example [[notebook](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb)]. Here `sides = simplex.boundary[2, 1] * directions` collects the three oriented sides of each face.

```python
area * gradient_a == (c - b) / 2                                  # [] Antivector-
area * (gradients * values).sum() == (sides * values).sum() / 2   # Even-[F]
```

## Appendix: the metric of a simplex

Simplex gradients also give a basis for symmetric bilinear forms on a simplex of any dimension. On a tetrahedron, for example, six squared edge lengths must determine a metric pairing arbitrary pairs of displacements across the cell.

Along the edge from corner `a` to corner `b`, the potential associated with `gradient_a` falls by one while that of `gradient_b` rises by one. On every other edge of the simplex, at least one of those two potentials stays constant. The negative product of the two edge readings therefore equals one on the edge joining `a` and `b` and zero on every other edge.

Symmetrizing that negative product extends the reading from edges to arbitrary pairs of displacements. The resulting linear map `edge_basis` sends one displacement to a plane, which then pairs with a second displacement to give a scalar.

```python
edge_basis = -(gradient_a * (gradient_b & Antivector) + gradient_b * (gradient_a & Antivector)) / 2  # [] Vector+ <- Antivector-
edge_basis(b - a) & (b - a) == 1                                                                      # [] Scalar+
```

Weighting each edge basis map by its prescribed squared edge length and summing over all edges constructs a symmetric bilinear form on the simplex that reproduces every prescribed edge value.

The converse holds on a simplex of any dimension, over any field of characteristic zero, including indefinite and degenerate forms [[lean](../lean/Simplex.lean)]. Two symmetric bilinear forms that agree on every edge of a simplex agree on every pair of displacements in its span. The squared edge lengths therefore serve as independent coordinates for the space of symmetric bilinear forms on a simplex.

In Regge calculus [[reference](#ref-7)], the edge lengths of a triangulation similarly determine the flat metric inside each simplex and the dihedral angles around shared hinges, concentrating curvature in the angle deficits around each hinge.

## Appendix: finite-element stiffness and cotangent weights

In finite-element notation [[reference](#ref-2)], the global stiffness matrix $A^{\mathsf T} C A$ is the pullback of the local constitutive matrix $C$ through the gradient matrix $A$. On a triangulated surface, pulling the Euclidean area metric back through the simplex gradient recovers the standard cotangent weights. Iterating harmonic solves with updated cotangent weights finds a minimal surface spanning a wire [[notebook](../examples/surfaces/minimal_surfaces/minimal_surfaces.ipynb)] [[reference](#ref-3)].

## Appendix: circumcentric Hodge stars on obtuse triangles

In discrete exterior calculus, a diagonal circumcentric Hodge star weights each edge by the ratio of its dual and primal lengths [[reference](#ref-4)]. When two obtuse triangles share their longest edge, the circumcentres cross and that signed ratio turns negative, so a field supported on that single edge acquires negative energy. Pulling the local metric back through the simplex gradients [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)] instead evaluates the reconstructed field's energy on each triangle, keeping the energy positive on the same obtuse pair.

## Appendix: transport angles and singular-value rotation fits

In discrete differential geometry, parallel transport on a curved surface is often encoded by scalar transport angles between local tangent frames [[reference](#ref-5)]. Surface deformation typically fits each local rotation by a singular value decomposition and flips the sign whenever the fit reflects [[reference](#ref-6)]. Working with unit even rotors in three-dimensional Euclidean space keeps transport intrinsic to the ambient algebra and restricts rotation fits to proper rotations automatically.

## Appendix: vector-calculus advection

In vector calculus, the two velocity roles of convective acceleration both appear in $(\mathbf{u}\cdot\nabla)\mathbf{u}$, where the first factor selects the direction along which the second factor varies. Separating the two inputs as a bilinear extensor keeps the carried field distinct from the carrying velocity before both are bound.

## Appendix: discrete calculus identities

The table summarizes verified identities on a triangle with corners `a`, `b` and `c` in the Euclidean plane, where `area` is the oriented area, `areas = area.norm()` is the unsigned area, and `gradient_a` belongs to the potential that is one at `a` and zero at the other two corners.

| identity | reads |
| --- | --- |
| `gradient & directions == simplex.d[0] * potential` | the gradient gives the potential difference along each edge |
| `simplex.d[1] * (gradient & directions) == 0` | the potential differences sum to zero around a face |
| `gradient_a & (a - b) == 1`, `gradient_a & (c - b) == 0` | rises by one along the edges toward `a` and not at all along the facing side |
| `gradient_a + gradient_b + gradient_c == 0` | a constant potential has no gradient |
| `(positions * (gradients & Antivector)).sites.sum() == Antivector` | the corner-gradient map of position is the identity on directions |
| `area * gradient_a == (c - b) / 2` | the oriented area times the gradient is half the facing side |
| `gradient_a & (areas * Vector.dual())(gradient_b) == -cotangent_c / 2` | the cotangent weight, with `cotangent_c` that of the angle at `c` |
| `curl_ab == 2 * (gradient_a ^ gradient_b)` | the exterior curl of the edge element between `a` and `b` |
| `area * face_reading == -(simplex.d[1] * readings)` | the geometric-product boundary relation on a face |
| `(gradients * positions).sites.sum() == 2 * antiscalar` | the geometric product of gradients and positions is twice the intrinsic unit volume `antiscalar`, with no curl |
| `simplex.d[1] * simplex.d[0] == 0` | the curl of a gradient vanishes (and similarly `simplex.d[2] * simplex.d[1] == 0` gives the divergence of a curl on volumes) |
| `inflow = gradient.adjugate()` | the map reversal of the gradient gathers simplex fluxes into each vertex (minus the divergence) |
| `conductance = gradient.adjugate()(medium(gradient))` | pulling the Euclidean area material back through the gradient gives the cotangent Laplacian |
| `(potential & conductance(potential)).sites.sum() == (gradient(potential) & medium(gradient(potential))).sites.sum()` | Green's identity equates the vertex and simplex expressions for total power |
| `(topology.d[0].adjugate() * fluxes).sites.sum() == 0` | what leaves one vertex along an edge enters the other, conserving total flow |
| `mean_curvature_normals = cotangent_laplacian * positions` | with the scalar cotangent Laplacian on an embedded surface, area-weighted mean curvature normals |

In the projective plane, `gradient_a = (b & c) / (a & b & c)` for corners of unit weight. The three projective corner gradients sum to `w`, which pairs to one with unit-weight points and to zero with their differences.

## Appendix: physical model identities

Higher-grade fields and higher-arity operators follow the same simplicial constructions across Euclidean space, spacetime and algebras extended with null directions for extensive quantities. In a Beltrami field [[notebook](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb)], for instance, a magnetic bivector pairs with an oriented triangle to measure magnetic flux. In an eddy brake [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)], the induced electric bivector pairs with a swept edge in spacetime to measure electromotive force [[chapter](complementarity.md#claims)].

Similar assemblies recur across surface fluid flow [[notebook](../examples/fluids/eigen_fluids/eigen_fluids.ipynb)], superconductivity [[notebook](../examples/electromagnetism/superconductor/superconductor.ipynb)] and coupled transport. The table collects representative identities across these algebras.

| identity | algebra and reading |
| --- | --- |
| `wave = gradient.adjugate()((volumes * vacuum)(gradient))` | spacetime: wave operator from the same pullback with Lorentzian signature in `vacuum` |
| `drive & response(drive) >= 0` | joined spacetime and quantities: positive dissipation, preserved by pullback |
| `stiffness = curl.adjugate()(vacuum(curl))` | spacetime: magnetic energy of an edge potential |
| `heating = areas * (electric & (current & time))` | spacetime: Joule heating, electric field paired with current swept along `time` |
| `emf = ((velocity & magnetic) ^ t) & (displacements & time)` | spacetime: electromotive force along moving edges cutting a magnetic plane |
| `mixed_blocks = -piezo_map.adjugate()(field_map)` | coupled mechanics and electricity: piezoelectric reciprocity through the adjugate |
| `drive & advection(velocity) == advection.adjugate()(drive) & velocity` | joined spacetime and quantities: power delivered to an advected flux equals force paired with velocity |

## Appendix: coupled responses

Two reciprocal responses can arise from a single coupling term in the energy of a system. In a piezoelectric strip [[notebook](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb)], applying a voltage lengthens one layer and contracts the other so the strip bends, whereas pushing on the free tip to bend the strip induces a charge on its electrodes.

<p align="center"><a href="../examples/electromagnetism/piezoelectric/piezoelectric.ipynb"><img src="../plots/piezoelectric.gif" alt="A clamped two-layer piezoelectric strip bent up and down at its free tip, strained near its root while a voltage builds along its floating electrode" width="525" /></a></p>

*Grey arrows mark the opposite poling of the two layers. Blue and copper show axial strain as the free end bends, and the outer electrodes are coloured by the induced voltage [[notebook](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb)].*

On each triangle, the simplex gradients determine the mechanical strain from vertex displacements and the electric field from vertex potentials. The material couples both in one energy term that is linear in each argument.

At a fixed voltage, this term measures the work of the induced forces through a displacement, whereas at a fixed displacement it pairs the induced charge with a voltage. Because both readings give the same scalar, the map from displacement to charge is the adjugate [[chapter](adjugate.md#definition-and-algebraic-properties)] of the map from voltage to force. The regressive pairing fixes how forces pair with displacements and charges with potentials, so map reversal supplies the second response from the first.

In electrokinetics [[notebook](../examples/fluids/electrokinetics/electrokinetics.ipynb)], a pressure drop pushes the ion cloud near a charged wall along a channel to produce a streaming current, while an electric field pulls on the same ions and drags the fluid with them. Saxén's relation equates those two cross-coefficients, and Onsager's relations equate reciprocal transport coefficients more generally once any time-reversal-breaking fields are reversed [[reference](#ref-9)].

In a finite-element assembly, the two cross-responses of the piezoelectric strip occupy two off-diagonal matrix blocks. Expressing strain in Voigt notation requires choosing a shear convention, and transposing a block requires matching the ordering and scaling of the degrees of freedom. Even the mechanical block depends on how symmetry is encoded. Voigt notation stores only independent components of symmetric stress, whereas mixed elasticity in finite-element exterior calculus retains off-diagonal stress components and enforces symmetry weakly [[reference](#ref-8)].

## Appendix: `numga` examples by grade and arity

The following count uses type declarations and type comments across `numga` example notebooks [[notebooks](../examples/README.md)] on 20 December 2026. Each notebook is classified by the highest grade or antigrade and the largest number of map arguments recognized in its source. Mixed even types, including motors, appear in the rotor row, and an arity of zero means no map inputs were recognized.

The first table covers the 101 notebooks in which operations on a topology were recognized.

| values | arity 0 | arity 1 | arity 2 | arity 3 | arity 4 | arity 5 | total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grade 1 | 2 | 8 | 2 |  |  |  | 12 |
| grade 2 | 3 | 28 | 8 |  | 3 |  | 42 |
| rotors | 2 | 37 | 6 | 2 |  |  | 47 |
| total | 7 | 73 | 16 | 2 | 3 | 0 | 101 |

The second table covers all 288 notebooks, including 26 in which no grade above zero was assigned.

| values | arity 0 | arity 1 | arity 2 | arity 3 | arity 4 | arity 5 | total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grade 1 | 9 | 28 | 14 |  |  | 1 | 52 |
| grade 2 | 9 | 56 | 14 | 3 | 3 | 1 | 86 |
| rotors | 13 | 80 | 25 | 4 | 2 |  | 124 |
| not read | 23 | 1 | 2 |  |  |  | 26 |
| total | 54 | 165 | 55 | 7 | 5 | 2 | 288 |

## References

1. <a id="ref-1"></a>[*Discrete Differential Geometry: An Applied Introduction*](https://www.cs.cmu.edu/~kmcrane/Projects/DDG/paper.pdf) (Keenan Crane, CMU lecture notes).
2. <a id="ref-2"></a>[*Introduction to Applied Mathematics*](https://math.mit.edu/~gs/iam/) (Gilbert Strang, Wellesley-Cambridge Press, 1986).
3. <a id="ref-3"></a>[*Computing Discrete Minimal Surfaces and Their Conjugates*](https://page.mi.fu-berlin.de/polthier/articles/diri/diri_jem.pdf) (Ulrich Pinkall and Konrad Polthier, *Experimental Mathematics*, 1993).
4. <a id="ref-4"></a>[*Discrete Exterior Calculus*](https://arxiv.org/pdf/math/0508341) (Mathieu Desbrun, Anil N. Hirani, Melvin Leok and Jerrold E. Marsden, 2005).
5. <a id="ref-5"></a>[*Trivial Connections on Discrete Surfaces*](https://www.cs.cmu.edu/~kmcrane/Projects/TrivialConnections/paper.pdf) (Keenan Crane, Mathieu Desbrun and Peter Schröder, *Computer Graphics Forum*, 2010).
6. <a id="ref-6"></a>[*As-Rigid-As-Possible Surface Modeling*](https://igl.ethz.ch/projects/ARAP/arap_web.pdf) (Olga Sorkine and Marc Alexa, *Symposium on Geometry Processing*, 2007).
7. <a id="ref-7"></a>[*Discrete structures in gravity*](https://arxiv.org/pdf/gr-qc/0012035) (Tullio Regge and Ruth M. Williams, *Journal of Mathematical Physics*, 2000).
8. <a id="ref-8"></a>[*Finite element exterior calculus: from Hodge theory to numerical stability*](https://arxiv.org/pdf/0906.4325) (Douglas N. Arnold, Richard S. Falk and Ragnar Winther, *Bulletin of the American Mathematical Society*, 2010).
9. <a id="ref-9"></a>[*Onsager Relations in Coupled Electric, Thermoelectric and Spin Transport: The Ten-Fold Way*](https://arxiv.org/pdf/1207.1629) (Philippe Jacquod, Robert S. Whitney, Jonathan Meair and Markus Büttiker, *Physical Review B*, 2012).
