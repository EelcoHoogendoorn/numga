# Discrete differential geometric algebra

This document describes how geometric algebra and extensors [[chapter](multiple_lenses.md)] extend discrete differential geometry to fields of every grade and operators of any arity.

A discrete statement of the fundamental theorem of geometric calculus relates the derivative of a field on a simplex to the field on its boundary. The gradient defined by this relation serves both to differentiate fields and to assemble local material laws into operators on the whole topology.

## The gradient of a simplex

A potential on a simplicial topology can be given by its values at the vertices. The boundary of an oriented edge consists of its head and tail with opposite signs. The coboundary `simplex.d[0]` therefore gives the change in potential along each edge by subtracting the tail value from the head value [[reference](#ref-1)].

Applied to the vertex positions, the same coboundary gives the displacement along each edge. The term ***simplex gradient*** here means an element of the algebra whose regressive product [[chapter](regressive_product.md#complementary-grades-and-the-unit-volume)] with each displacement gives the corresponding change in potential. On a triangle, one gradient satisfies all three edge relations.

```python
simplex = Simplicial(3, [[0, 1, 2]])                # one triangle with its vertices and edges
positions = mv.vector(coordinates).dual().field()   # Antivector-[vertices]
potential = mv.scalar(values).field()               # Scalar+[vertices]

directions = simplex.d[0] * positions               # Antivector-[edges]
gradient & directions == simplex.d[0] * potential   # Scalar+[edges]
```

Two triangles sharing an edge can have different gradients, yet both give the same change in potential along that edge. Only the values at its two ends enter that difference.

Along a path, the potential at each interior vertex enters with opposite signs on arrival and departure. The sum of the gradient readings therefore gives the difference in potential between the path's ends. That cancellation is the fundamental theorem of geometric calculus on a chain of edges.

Each corner of a simplex has a gradient given by the potential that is one there and zero at the other corners. Weighting these corner gradients by the vertex values and summing gives the gradient of any potential on the simplex. Several constructions yield identical readings along every edge [[appendix](#appendix-constructions-of-the-simplex-gradient)].

## The derivative one degree up

One degree higher, the fundamental theorem relates the derivative on a face to a field given on its boundary edges. That field can be specified independently on each edge, whereas differences of a vertex potential always sum to zero around a face.

In the plane, a vector field can have both a circulation along an edge and a flux across it. The geometric product of the edge displacement with the field value combines both in one reading. On a triangle with corners `a`, `b` and `c`, the coboundary `simplex.d[1]` sums these readings around the boundary.

```python
area = ((b - a) & (c - a)) / 2                     # [] Scalar-
area * derivative == -(simplex.d[1] * readings)    # readings Even-[edges], derivative Even+[faces]
```

The minus sign follows from the orientation of the boundary relative to the face. Summing the circulation alone recovers the familiar Stokes relation for the curl, whereas summing the flux recovers the divergence. Taken together, the geometric derivative [[notebook](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb)] of an extrinsic vector field [[chapter](orientation.md)] holds both parts, the divergence in its scalar part and the curl in its bivector part.

Two consistently oriented triangles sharing an edge traverse it in opposite directions, so adding their contributions cancels that shared edge reading. Just as an interior vertex cancelled along a path, the sum of area-weighted derivatives over a triangulated region depends only on the field along its boundary.

## The pullback of a material

A material law determines how a physical system responds to a gradient, so two conducting sheets of the same shape can carry different currents at the same voltage. On a triangulated sheet [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)], the fundamental theorem links each triangle's gradient to the edge potential differences, while conductivity fixes the resulting current.

The field map `gradient` [[chapter](fields.md#from-topology-to-geometric-operators)] takes vertex potentials to simplex gradients, while on each triangle `material` combines conductivity and area to produce the area-weighted flux. Applying the adjugate [[chapter](adjugate.md#pullbacks-symmetry-and-congruences)] of `gradient` gathers the surrounding simplex fluxes back at each vertex, yielding the pullback of the material through the gradient.

```python
laplacian = gradient.adjugate()(material(gradient))    # (Antiscalar- <- Scalar+)[vertices <- vertices]
```

The power supplied at a vertex is the voltage there times the current entering at that vertex. By the defining property of the adjugate [[chapter](fields.md#the-adjugate-across-sites-and-cells)], summing that power over all vertices equals the total power dissipated across the triangles [[appendix](#appendix-identities)].

Because the edge relation uses no metric, the same gradient works unchanged across different metric choices in the material. Supplying a Euclidean metric on the triangles yields a surface Laplacian [[notebook](../examples/fluids/eigen_fluids/eigen_fluids.ipynb)], whereas supplying a Lorentzian metric on spacetime simplices yields a wave operator [[notebook](../examples/relativity/moving_mirror/moving_mirror.ipynb)].

In finite element notation, the stiffness matrix $A^{\mathsf T} C A$ is the pullback of the material $C$ through the gradient matrix $A$ [[reference](#ref-2)]. On a triangulated surface, that Euclidean pullback yields the familiar cotangent weights, and iterating harmonic solves with updated weights finds a minimal surface [[notebook](../examples/surfaces/minimal_surfaces/minimal_surfaces.ipynb)] spanning a wire [[reference](#ref-3)].

In discrete exterior calculus, a diagonal circumcentric Hodge star weights an edge by the ratio of its dual and primal lengths [[reference](#ref-4)]. When two obtuse triangles share their longest edge, that signed weight turns negative, so an independent field supported on that edge alone acquires negative energy. A Whitney construction [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)] instead evaluates the energy of the reconstructed field over each triangle, keeping the energy positive on the same edge.

## Up the grade axis

Because each corner's simplex gradient reads a displacement as a scalar, the same scalar weights differentiate fields of any grade or mixed grade. Moving up the grade axis runs from scalars and vectors through bivectors to rotors and motors, with every product of the algebra acting on each simplex.

A bivector field, for instance, can represent a magnetic field on triangles in space or an electromagnetic field in spacetime. Pairing it with oriented faces or swept edges measures flux and electromotive force [[appendix](#appendix-identities)], as in Beltrami fields [[notebook](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb)] and an eddy brake [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)]. Differentiating a bivector field across a simplex uses the same corner gradients and algebraic products as differentiating a scalar potential or a vector field.

Moving further to mixed-grade elements brings rotations and rigid motions onto the same footing. In a frame fields example [[notebook](../examples/surfaces/frame_fields/frame_fields.ipynb)], each triangle corner carries a rotor whose linear blend gives an even multivector across the triangle. Its differential maps a displacement `Point` to the corresponding change in the blend.

```python
rotor_differential = (corner_rotors * (gradients & Point)).sum(axis=0)   # [] Even+ <- Antivector-
```

Along any edge this map returns the difference between the endpoint rotors, just as the gradient of a potential returned the voltage difference. Because the linear blend can change in both length and rotation, normalizing it to unit length recovers the frame at each point.

Comparing tangent directions across curved triangles requires a choice of transport. A connection [[notebook](../examples/surfaces/connections/connections.ipynb)] carries a tangent direction from one end of an edge into the tangent plane at the other. Between two nonopposite unit normals, the rotor for the shortest turn is the square root of their geometric product.

```python
turns = (heads * tails).square_root()    # Even+[edges], from the normals at each edge's two ends
```

Transporting a direction around a closed path can turn it within its starting tangent plane. The product of the edge rotors gives that net rotation, the holonomy of the path. Taking edge differences after transport and pulling a material back through the resulting difference map builds a Laplacian directly on tangent fields.

Rotations can also be the unknowns of a deformation problem. In as-rigid-as-possible deformation [[notebook](../examples/surfaces/arap/arap.ipynb)], each vertex carries the rotation that best aligns its rest edges with their deformed counterparts. At fixed vertex positions the best rotation is the leading eigenvector of a quadratic alignment map, while at fixed rotations a linear solve updates the positions.

<p align="center"><a href="../examples/surfaces/arap/arap.ipynb"><img src="../plots/arap_bending.gif" alt="A triangulated bar clamped at one end and bent upward through a right angle while keeping its cross-section" width="400" /></a></p>

*The bar is clamped at one end and bent through a right angle at the other. Alternating local rotation fits with a global solve for the vertex positions preserves the shape of its cross-section [[notebook](../examples/surfaces/arap/arap.ipynb)].*

In discrete differential geometry, a connection is often specified by transport angles between local tangent frames [[reference](#ref-5)]. Surface deformation typically fits each rotation by a singular value decomposition and flips the sign whenever the fit reflects [[reference](#ref-6)]. In three-dimensional Euclidean space, every unit rotor already represents a proper rotation.

## Out along the arity axis

The arity [[chapter](fields.md#extensor-cells-and-arbitrary-arity)] of an operator counts its arguments and varies independently of the grades of the values it acts on. The differential of a fixed rotor field takes a single displacement as input, whereas keeping both the field and the displacement open produces a bilinear map. More generally, an extensor assembled over a topology can hold any number of typed arguments drawn from the same space or from distinct spaces and grades.

Fluid advection illustrates a bilinear operator on a single velocity space. Even in a steady flow, a water parcel accelerates round a bend because velocity varies across space as the parcel moves. Computing that acceleration therefore takes two velocity inputs, the carried field and the carrying velocity.

On a triangle, each corner contributes a bilinear map of two velocities. The first `Point` supplies the carried velocity at that corner, while the second supplies the velocity of the parcel. Pairing that second velocity with the corner gradient gives the rate at which the corner's weight changes along the motion.

```python
advection = Point * (gradients & Point)    # [corners] (Antivector- <- (Antivector-, Antivector-))[faces]
```

Summing the three corner contributions gives the carried velocity's rate of change along the motion, linear in either argument with the other fixed. In self-advection the same velocity field supplies both arguments, making the convective acceleration [[notebook](../examples/electromagnetism/dynamo/dynamo.ipynb)] quadratic in that field.

In vector calculus, both roles of velocity appear in $(\mathbf{u}\cdot\nabla)\mathbf{u}$, where one sets the differentiation direction and the other gives the differentiated field.

Higher-arity extensors extend the same assembly across distinct spaces and beyond two arguments. In a piezoelectric coupling [[appendix](#appendix-coupled-responses)], a single bilinear energy pairs voltage with mechanical displacement, so voltage bends the strip while bending induces charge. Map reversal through the adjugate relates those two cross-responses directly.

In elasticity, the material takes four arguments, two simplex gradients and two displacements, as in `work = material(gradients, gradients, Point, Point)` [[appendix](#appendix-identities)]. Supplying the gradients of a pair of corners leaves a bilinear work map on their displacements, and assembling those maps over the topology gives the stiffness of the body. Partial application thus moves directly between arities within one algebra [[appendix](#appendix-numga-examples-by-grade-and-arity)].

## Waves of the three-sphere's geometry

The geometry of a simplicial topology can also evolve in time, as when a gravitational wave alters distances between freely falling masses. In a closed-universe model [[notebook](../examples/relativity/gravitational_waves/waves.ipynb)], the tetrahedra of the 600-cell tile a three-sphere whose changing geometry is recorded in the squared lengths of its edges.

<p align="center"><a href="../examples/relativity/gravitational_waves/waves.ipynb"><img src="../plots/gravitational_waves_quadrupole.gif" alt="The three-sphere projected along its Hopf circles onto a sphere: a quadrupole gravitational wave travels around it, deforming triangles of spring-coupled test masses and deflecting a fan of light rays" width="300" /></a></p>

*The projection follows the Hopf circles of the three-sphere onto a sphere. A quadrupole gravitational wave deforms triangles of spring-coupled masses and deflects a fan of light rays as it travels around the three-sphere [[notebook](../examples/relativity/gravitational_waves/waves.ipynb)].*

On each tetrahedron, the metric must reproduce six prescribed squared edge lengths, and the same simplex gradients isolate each edge's contribution. Along the edge from `a` to `b`, the potential of corner `a` falls by one while that of corner `b` rises by one. On every other edge, at least one of those two potentials stays constant. The negative product of the two changes therefore singles out precisely the edge joining `a` and `b`.

Symmetrizing that negative product extends the reading to any pair of displacements. The map `edge_basis` sends one displacement to a plane, which then pairs with a second displacement to give a scalar.

```python
edge_basis = -(gradient_a * (gradient_b & Point) + gradient_b * (gradient_a & Point)) / 2   # [] Vector+ <- Antivector-
edge_basis(b - a) & (b - a) == 1                                                          # [] Scalar+
```

Weighting each of the six edge basis maps by its squared edge length and summing yields a metric inside the tetrahedron that reproduces all six prescribed values.

The converse holds on a simplex of any dimension, including indefinite and degenerate forms [[lean](../lean/Simplex.lean)]. The values of a symmetric bilinear form along the edges uniquely determine how it pairs any two displacements. The six squared edge lengths therefore act as independent coordinates for the metric on the tetrahedron, and the gravitational field equations determine how they evolve in time.

In Regge calculus, the edge lengths also fix the dihedral angles between neighbouring faces of each simplex [[reference](#ref-7)]. Around each edge of a three-dimensional triangulation, the deficit below a full turn measures the curvature concentrated there. The wave model evolves the linearized dynamics about the round three-sphere.

As the wave passes, perturbations of the metric produce a field of linear strain maps. Once those strains and the corner gradients share a common local frame, averaging strains at vertices lets the same corner gradients differentiate them across each tetrahedron.

Wedging each corner gradient with its corner strain map and summing over the tetrahedron's four corners forms the spatial curl of the strain.

```python
turning = (corner_gradients ^ corner_strains).sum(axis=0) / 2   # (Bivector+ <- Antivector-)[tets]
```

Half this curl maps a displacement across the tetrahedron to a bivector recording how the strain turns the local frame. One outer product thus combines higher-grade values with a field of linear maps.

## Conclusion

Grounding discrete calculus in a single statement of the fundamental theorem of geometric calculus brings differentiation, boundary cancellation and operator assembly inside one algebra. No continuum limit justifies these operators, and no separate machinery is needed for different field types, such as potentials, vector fields, rotations or coupled blocks.

That formulation separates geometric and physical responsibilities cleanly. The topology contributes only its combinatorial coboundaries, while the material carries the physical response and metric signature. On an embedded curved surface, the ambient metric enters a simplex gradient only to select a tangent representative. Map reversal through the adjugate transfers local constitutive laws to global vertex operators while preserving energy and reciprocity without circumcentric duals or manual index wiring.

Corner gradients read displacements as scalars, and extensors accept typed inputs from any combination of spaces. The geometric representation of a field and the number of arguments of an operator are therefore independent decisions. The same discrete calculus accommodates both without requiring a new formulation for each combination [[appendix](#appendix-numga-examples-by-grade-and-arity)].

## Companion documents

* [Extensors through multiple lenses](multiple_lenses.md): how multilinear maps arise from partial products, transform under motions and assemble from dyads.
* [Why orientation](orientation.md): why geometric constructions and positive physical energies require intrinsic and extrinsic orientation.
* [The regressive product](regressive_product.md): how the regressive product pairs orientations, joins points, contracts fields and builds linear maps and their adjugates.
* [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss.
* [Complementarity](complementarity.md): how complementary pairings extend across geometry, mechanics, estimation and physics.
* [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing and the pullback of a material.
* [Fields and field maps](fields.md): coupled site axes, combinatorial topologies and the assembly of local maps into global operators.
* [Geometry and quantities](thermodynamics.md): equilibrium and transport thermodynamics in algebras extended with null directions for extensive quantities.

## Appendix: constructions of the simplex gradient

The edges of a simplex determine how the potential varies in every direction they span. When they span the whole space the defining equation can be solved for all the corner gradients at once. The map `frame` pairs a gradient with each edge direction and sums the directions weighted by those readings.

```python
frame = (directions * (Plane & directions)).sites.sum()          # [] Antivector- <- Vector+
gradients = frame.solve(simplex.d[0].adjugate() * directions)    # Vector+[vertices]
```

### Projective points

In the projective plane the corners of a triangle are points of weight one. Their differences have weight zero, so the edge readings leave the `w` component of the gradient undetermined. Requiring the gradient to read the potential at the points themselves fixes this component.

For example, the line `b & c` through the side opposite `a` reads zero at both `b` and `c`. Dividing by the join of all three corners makes it read one at `a`, as in a rubber band example [[notebook](../examples/thermodynamics/rubber_band/rubber_band.ipynb)].

```python
gradient_a = (b & c) / (a & b & c)    # [] Vector+
```

Replacing `a` by a point `p` of weight one gives a triangle whose oriented area is `gradient_a & p` times the original area. Adding a constant to all three potential values shifts the result at every point by that constant, while all edge readings stay the same.

The same regressive quotient [[chapter](regressive_product.md#simplex-gradients)] works in any dimension. Joining the corners of each opposite facet and dividing by its join with the remaining corner gives all the gradients together, as on the tetrahedra of the three-sphere [[notebook](../examples/relativity/gravitational_waves/waves.ipynb)].

```python
corners = topology.incidence[-1, 0] * vertices                              # [corners] Antivector-[simplices]
facets = reduce(and_, corners[topology.corners[-1, -2]])                    # [corners] Vector-[simplices]
gradients = facets / (facets & corners)                                     # [corners] Vector+[simplices]
```

In finite element terminology, the three corner gradients evaluated at a point give its barycentric coordinates. In matrix notation the homogeneous coordinates of the corners form the columns of a matrix $A$, so the barycentric coordinates of a point $x$ solve $A\lambda=x$ and the gradients are the rows of $A^{-1}$. The ratio of oriented volumes is Cramer's rule, $\lambda_i=\det A_i(x)/\det A$, where $A_i(x)$ replaces column $i$ by $x$.

### Higher degrees

A Whitney form [[notebook](../examples/surfaces/whitney_forms/whitney_forms.ipynb)] assigns a weight to an oriented subsimplex, such as an edge or a face. For each subsimplex of degree `m` in a tetrahedron, the numerator of the corresponding gradient is the join of the corners outside it. Joining this with the subsimplex itself gives the denominator.

```python
complements = reduce(and_, topology.off[3, m] * vertices)                   # [k] (m + 1)-vector-[tets]
spans = reduce(and_, topology.on[3, m] * vertices)                          # [k] (3 - m)-vector-[tets]
subsimplex_gradients = complements / (complements & spans)                  # [k] (m + 1)-vector+[tets]
```

The complementary corners occur in the same order in the numerator and denominator, so their ordering cancels. Each gradient reads one on the join of its own subsimplex and zero on the others of the same degree. Pairing it with a point `p` gives the form `subsimplex_gradients & p` at that point.

Finite element exterior calculus expresses the same alternating combination in terms of the barycentric coordinates and their differentials, up to the normalization of the oriented element.

$$
\sum_j (-1)^j \lambda_{i_j}\thinspace\mathrm d\lambda_{i_0}\wedge\cdots\wedge\widehat{\mathrm d\lambda_{i_j}}\wedge\cdots\wedge\mathrm d\lambda_{i_m}
$$

### Directions outside the simplex

When the simplex occupies only part of the ambient space, a model can specify directions along which the potential is constant. For example, a static potential on a triangle in spacetime is constant along time. Joining the opposite side with the time direction gives a gradient with precisely that property, as in an eddy brake [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)].

```python
gradients = (time & sides) / double_areas                              # [corners] Vector+[faces]
```

A convection model [[notebook](../examples/fluids/convection/convection.ipynb)] extends the algebra with null directions for extensive quantities, along which a spatial potential is also constant. Because those directions square to zero, the metric on the resulting prism has no inverse, yet the regressive quotient still gives the gradient.

```python
gradients = (volume & mass & entropy & sides) / double_areas           # [corners] Vector+[faces]
```

On a curved surface embedded in three-space the tangent plane varies from face to face. In a minimal surface example [[notebook](../examples/surfaces/minimal_surfaces/minimal_surfaces.ipynb)], the Euclidean metric selects the gradient tangent to each face.

```python
corner_gradients = (sides | patches.inverse()) / 2                     # [corners] Vector+[faces]
```

### A triangle in the Euclidean plane

In the Euclidean plane, vertex differences suffice because the side `c - b` pairs to zero with itself and to twice the oriented area with `a - b`, so dividing by twice the area gives the gradient at `a`. The familiar construction in discrete differential geometry instead turns the opposite side through a quarter turn to express the gradient as a Euclidean vector.

```python
area * gradient_a == (c - b) / 2                                  # [] Antivector-
area * (gradients * values).sum() == (sides * values).sum() / 2   # Even+[faces], for values Vector+[vertices]
```

The second identity follows by multiplying each corner gradient by the field value at that corner and summing. A Dirac–Kähler example [[notebook](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb)] obtains the three opposite sides from `sides = simplex.boundary[2, 1] * directions`.

## Appendix: identities

The triangle below has corners `a`, `b` and `c` in the Euclidean plane. Its oriented area is `area` and its unsigned area is `areas = area.norm()`. The potential associated with `gradient_a` is one at `a` and zero at the other two corners.

| identity | reads |
| --- | --- |
| `gradient & directions == simplex.d[0] * potential` | the gradient gives the potential difference along each edge |
| `simplex.d[1] * (gradient & directions) == 0` | the potential differences sum to zero around a face |
| `gradient_a & (a - b) == 1`, `gradient_a & (c - b) == 0` | rises by one along the edges toward `a` and not at all along the facing side |
| `gradient_a + gradient_b + gradient_c == 0` | a constant potential has no gradient |
| `(positions * (gradients & Point)).sites.sum() == Point` | the gradient of position is the identity on directions |
| `area * gradient_a == (c - b) / 2` | the oriented area times the gradient is half the facing side |
| `gradient_a & (areas * Plane.dual())(gradient_b) == -cotangent_c / 2` | the cotangent weight, with `cotangent_c` that of the angle at `c` |
| `curl_ab == 2 * (gradient_a ^ gradient_b)` | the curl of the edge gradient between `a` and `b` |
| `area * derivative == -(simplex.d[1] * readings)` | the geometric-product derivative on a face |
| `(gradients * positions).sites.sum() == 2 * mv.scalar().dual()` | the geometric derivative of position is twice the intrinsic unit volume, with no curl |
| `simplex.d[1] * simplex.d[0] == 0` | the curl of a gradient vanishes, and on volumes the divergence of a curl |
| `divergence = gradient.adjugate()` | the divergence is the map reversal of the gradient, gathering simplex fluxes into the vertices |
| `laplacian = gradient.adjugate()(medium(gradient))` | pulling the Euclidean area material back through the gradient gives the cotangent Laplacian |
| `(potential & laplacian(potential)).sites.sum() == (gradient(potential) & medium(gradient(potential))).sites.sum()` | Green's identity equates the vertex and simplex expressions for the energy |
| `(topology.d[0].adjugate() * fluxes).sites.sum() == 0` | what leaves one vertex along an edge enters the other, conserving total flow |
| `mean_curvature_normals = cotangent_laplacian * positions` | with the scalar cotangent Laplacian on an embedded surface, area-weighted mean curvature normals |

In the projective plane `gradient_a = (b & c) / (a & b & c)` for corners of weight one. The three projective gradients sum to `w`, which reads one on these points and zero on their differences.

A field of higher grade can measure a geometric quantity directly. For example, the magnetic bivector in a Beltrami field [[notebook](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb)] measures magnetic flux through a triangle. In an eddy brake [[notebook](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb)], the electric bivector induced by the motion of the disc measures the electromotive force along an edge swept through time. In both cases the bivector pairs with a complementary surface element [[chapter](complementarity.md#claims)].

The same operations occur in models of physical systems, for example in fluid flow on a surface [[notebook](../examples/fluids/eigen_fluids/eigen_fluids.ipynb)] and superconductivity [[notebook](../examples/electromagnetism/superconductor/superconductor.ipynb)]. The following identities include Euclidean space, spacetime and algebras extended with directions for physical quantities.

| identity | algebra and reading |
| --- | --- |
| `conductance = gradient.adjugate()((areas * conductivity)(gradient))` | Euclidean: a conductivity, isotropic or anisotropic, pulled back into the vertices |
| `wave = gradient.adjugate()((volumes * vacuum)(gradient))` | spacetime: the wave operator, the same pullback with Lorentzian signature in `vacuum` |
| `drive & response(drive) >= 0` | joined spacetime and quantities: positive dissipation, preserved by pullback |
| `stiffness = curl.adjugate()(vacuum(curl))` | spacetime: magnetic energy of an edge potential |
| `heating = areas * (electric & (current & time))` | spacetime: Joule heating, the electric field paired with current swept along `time` |
| `emf = ((velocity & magnetic) ^ t) & (displacements & time)` | spacetime: electromotive force along moving edges cutting a magnetic plane |
| `advection = Point * (gradients & Point)` | Euclidean: one corner's contribution to convective acceleration |
| `work = material(gradients, gradients, Point, Point)` | Euclidean: four-argument elastic material bound to corner gradients, leaving a bilinear work map on displacements |
| `mixed = movement.adjugate()(coupling(voltage))` | coupled mechanics and electricity: piezoelectric reciprocity by construction |
| `drive & advection(velocity) == advection.adjugate()(drive) & velocity` | joined spacetime and quantities: power delivered to an advected flux equals force paired with velocity |
| `edge_basis(b - a) & (b - a) == 1` | Regge geometry: edge-metric basis `-(gradient_a * (gradient_b & Point) + gradient_b * (gradient_a & Point)) / 2` |

## Appendix: coupled responses

Two reciprocal responses can arise from a single coupling term in the energy of a system. Applying a voltage across a piezoelectric strip [[notebook](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb)] lengthens one layer and contracts the other so the strip bends. Conversely, pushing on the free tip to bend the strip induces a charge on its electrodes.

<p align="center"><a href="../examples/electromagnetism/piezoelectric/piezoelectric.ipynb"><img src="../plots/piezoelectric.gif" alt="A clamped two-layer piezoelectric strip bent up and down at its free tip, strained near its root while a voltage builds along its floating electrode" width="525" /></a></p>

*The grey arrows indicate the opposite poling of the two layers. Blue and copper show the axial strain as the free end bends, and the outer electrodes are coloured by the induced voltage [[notebook](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb)].*

On each triangle, the simplex gradients give the strain from vertex displacements and the electric field from vertex potentials. The material couples both in one energy term that is linear in each argument.

At a fixed voltage this term measures the work of the induced forces through a displacement, whereas at a fixed displacement it pairs the induced charge with a voltage. Because both readings give the same number, the map from displacement to charge is the adjugate [[chapter](adjugate.md#definition-and-algebraic-properties)] of the map from voltage to force.

In a finite element assembly, these maps occupy two off-diagonal blocks of a matrix. Expressing strain in Voigt notation requires a shear convention, and transposing a block requires matching the order and scaling of the degrees of freedom. In the algebra, the regressive pairing specifies how forces pair with displacements and charges with potentials, so map reversal supplies the second block directly from the first.

Even the mechanical block depends on how symmetry is represented, with Voigt notation keeping only independent components of the symmetric stress. In a mixed formulation of elasticity in finite element exterior calculus, by contrast, the stress can retain independent off-diagonal components while symmetry is imposed weakly [[reference](#ref-8)].

In electrokinetics [[notebook](../examples/fluids/electrokinetics/electrokinetics.ipynb)], a pressure drop pushes the ion cloud near a charged wall along a channel to produce a streaming current. An electric field pulls on the same ions and drags the fluid along with them. Saxén's relation identifies those two cross-coefficients, while the more general Onsager relations equate reciprocal transport coefficients once any time-reversal-breaking fields are reversed [[reference](#ref-9)].

## Appendix: `numga` examples by grade and arity

The following count uses the type declarations and type comments in the example notebooks [[notebooks](../examples/README.md)] on 12 December 2026. Each notebook is classified by the highest grade or antigrade and the largest number of map arguments recognizable in the source. Mixed even types, including motors, appear in the rotor row. An arity of zero means that the count recognized no map inputs.

The first table covers the 98 notebooks in which the count recognized operations on a topology.

| values | arity 0 | arity 1 | arity 2 | arity 3 | arity 4 | arity 5 | total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grade 1 | 2 | 8 | 2 |  |  |  | 12 |
| grade 2 | 3 | 28 | 8 |  | 3 |  | 42 |
| rotors | 2 | 34 | 6 | 2 |  |  | 44 |
| total | 7 | 70 | 16 | 2 | 3 | 0 | 98 |

The second table covers all 252 notebooks. In eight of them the count could assign no grade above zero.

| values | arity 0 | arity 1 | arity 2 | arity 3 | arity 4 | arity 5 | total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grade 1 | 9 | 25 | 7 |  |  | 1 | 42 |
| grade 2 | 9 | 52 | 14 | 3 | 3 | 1 | 82 |
| rotors | 13 | 76 | 25 | 4 | 2 |  | 120 |
| not read | 7 |  | 1 |  |  |  | 8 |
| total | 38 | 153 | 47 | 7 | 5 | 2 | 252 |

## References

1. <a id="ref-1"></a>[*Discrete Differential Geometry: An Applied Introduction*](https://www.cs.cmu.edu/~kmcrane/Projects/DDG/paper.pdf) (Keenan Crane, CMU lecture notes).
2. <a id="ref-2"></a>[*Introduction to Applied Mathematics*](https://math.mit.edu/~gs/iam/) (Gilbert Strang, Wellesley-Cambridge Press, 1986).
3. <a id="ref-3"></a>[*Computing Discrete Minimal Surfaces and Their Conjugates*](https://page.mi.fu-berlin.de/polthier/articles/diri/diri_jem.pdf) (Ulrich Pinkall and Konrad Polthier, *Experimental Mathematics*, 1993).
4. <a id="ref-4"></a>[*Discrete Exterior Calculus*](https://arxiv.org/pdf/math/0508341) (Mathieu Desbrun, Anil N. Hirani, Melvin Leok and Jerrold E. Marsden, 2005).
5. <a id="ref-5"></a>[*Trivial Connections on Discrete Surfaces*](https://www.cs.cmu.edu/~kmcrane/Projects/TrivialConnections/paper.pdf) (Keenan Crane, Mathieu Desbrun and Peter Schröder, *Computer Graphics Forum*, 2010).
6. <a id="ref-6"></a>[*As-Rigid-As-Possible Surface Modeling*](https://igl.ethz.ch/projects/ARAP/arap_web.pdf) (Olga Sorkine and Marc Alexa, *Symposium on Geometry Processing*, 2007).
7. <a id="ref-7"></a>[*Discrete structures in gravity*](https://arxiv.org/pdf/gr-qc/0012035) (Ruth M. Williams and Philip A. Tuckey, *Classical and Quantum Gravity*, 1992; arXiv, 2000).
8. <a id="ref-8"></a>[*Finite element exterior calculus: from Hodge theory to numerical stability*](https://arxiv.org/pdf/0906.4325) (Douglas N. Arnold, Richard S. Falk and Ragnar Winther, *Bulletin of the American Mathematical Society*, 2010).
9. <a id="ref-9"></a>[*Onsager Relations in Coupled Electric, Thermoelectric and Spin Transport: The Ten-Fold Way*](https://arxiv.org/pdf/1207.1629) (Philippe Jacquod, Robert S. Whitney, Jonathan Meair and Markus Büttiker, *Physical Review B*, 2012).
