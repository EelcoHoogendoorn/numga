# Discrete differential geometric algebra

This document describes how geometric algebra and [extensors](multiple_lenses.md) extend discrete differential geometry to fields of every grade and operators of any arity.

A discrete statement of the fundamental theorem of geometric calculus relates the derivative of a field on a simplex to the field on its boundary. The gradient defined by this relation serves both to differentiate fields and to assemble local material laws into operators on the whole topology.

## The gradient of a simplex

A potential on a simplicial topology can be given by its values at the vertices. Because the boundary of an oriented edge consists of its head and tail with opposite signs, the coboundary `simplex.d[0]` gives the change in potential along each edge by subtracting the value at the tail from the value at the head [[1]](#references).

Applied to the vertex positions, the same coboundary gives the displacement along each edge. The term ***simplex gradient*** here means an element of the algebra whose [regressive product](regressive_product.md#complementary-grades-and-the-unit-volume) with each displacement gives the corresponding change in potential, so on a triangle a single gradient satisfies all three edge relations.

```python
simplex = Simplicial(3, [[0, 1, 2]])                # one triangle with its vertices and edges
positions = mv.vector(coordinates).dual().field()   # Antivector-[vertices]
potential = mv.scalar(values).field()               # Scalar+[vertices]

directions = simplex.d[0] * positions               # Antivector-[edges]
gradient & directions == simplex.d[0] * potential   # Scalar+[edges]
```

Two triangles sharing an edge can have different gradients, yet both give the same change in potential along their common edge because only the values at its two ends enter that difference.

Along a path, the potential at each interior vertex enters with opposite signs on arrival and departure, so the sum of the gradient readings gives the difference in potential between the ends of the path. That cancellation is the fundamental theorem of geometric calculus on a chain of edges.

Each corner of a simplex has a gradient given by the potential that is one there and zero at the other corners. Weighting these corner gradients by the vertex values and summing gives the gradient of any potential on the simplex, and [several constructions](#appendix-constructions-of-the-simplex-gradient) yield identical readings along every edge.

## The derivative one degree up

One degree higher, the fundamental theorem relates the derivative on a face to a field given on its boundary edges. That field can be specified independently on each edge, whereas differences of a vertex potential always sum to zero around a face.

In the plane, a vector field can have both a circulation along an edge and a flux across it, and the geometric product of the edge displacement with the field value combines both in a single reading. On a triangle with corners `a`, `b` and `c`, the coboundary `simplex.d[1]` sums these readings around the boundary.

```python
area = ((b - a) & (c - a)) / 2                     # [] Scalar-
area * derivative == -(simplex.d[1] * readings)    # readings Even-[edges], derivative Even+[faces]
```

The minus sign follows from the orientation of the boundary relative to the face. Summing the circulation alone recovers the familiar Stokes relation for the curl, whereas summing the flux recovers the divergence. Taken together, the [geometric derivative](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb) of an [extrinsic](orientation.md) vector field holds both parts, the divergence in its scalar part and the curl in its bivector part.

Two consistently oriented triangles sharing an edge traverse it in opposite directions, so adding their contributions cancels the reading on that edge just as an interior vertex cancelled along a path. The sum of the area-weighted derivatives over a triangulated region therefore depends only on the field along its outer boundary.

## The pullback of a material

A material law determines how a physical system responds to a gradient, which is why two conducting sheets of the same shape can carry very different currents at the same applied voltage. On a [triangulated sheet](../examples/surfaces/whitney_forms/whitney_forms.ipynb), the fundamental theorem relates the gradient on each triangle to the potential differences along its edges, and the conductivity determines the current that flows in response.

The [field map](fields.md#from-topology-to-geometric-operators) `gradient` takes vertex potentials to simplex gradients, while on each triangle `material` combines conductivity and area to produce the area-weighted flux. Applying the [adjugate](adjugate.md#pullbacks-symmetry-and-congruences) of `gradient` gathers the surrounding simplex fluxes back at each vertex, yielding the pullback of the material through the gradient.

```python
laplacian = gradient.adjugate()(material(gradient))    # (Antiscalar- <- Scalar+)[vertices <- vertices]
```

The power supplied at a vertex is the voltage there times the current entering at that vertex. By the [defining property of the adjugate](fields.md#the-adjugate-across-sites-and-cells), summing that power over all vertices [equals the total power dissipated](#appendix-identities) across the triangles.

Because the edge relation uses no metric, the same gradient works unchanged across different metric choices in the material. Supplying a Euclidean metric on the triangles yields a [surface Laplacian](../examples/fluids/eigen_fluids/eigen_fluids.ipynb), whereas supplying a Lorentzian metric on spacetime simplices yields a [wave operator](../examples/relativity/moving_mirror/moving_mirror.ipynb).

In finite element notation, the stiffness matrix $A^{\mathsf T} C A$ is the pullback of the material $C$ through the gradient matrix $A$ [[2]](#references). On a triangulated surface, that Euclidean pullback yields the familiar cotangent weights, and iterating harmonic solves with updated weights finds a [minimal surface](../examples/surfaces/minimal_surfaces/minimal_surfaces.ipynb) spanning a wire [[3]](#references).

In discrete exterior calculus, a diagonal circumcentric Hodge star weights an edge by the ratio of its dual and primal lengths [[4]](#references). When two obtuse triangles share their longest edge, that signed weight turns negative, so an independent field supported on that edge alone acquires negative energy. A [Whitney construction](../examples/surfaces/whitney_forms/whitney_forms.ipynb) instead evaluates the energy of the reconstructed field over each triangle, keeping the energy positive on the same edge.

## Up the grade axis

Because each corner's simplex gradient reads a displacement as a scalar, the same scalar weights differentiate fields of any grade or mixed grade in the algebra. Moving up the grade axis runs smoothly from scalars and vectors through bivectors to rotors and motors, with all of the algebra's products acting directly on every simplex.

A bivector field, for instance, can represent a magnetic field on triangles in space or an electromagnetic field in spacetime, pairing directly with oriented faces or swept edges to measure flux and electromotive force in [Beltrami fields](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb) and [eddy brake](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb) examples ([identities](#appendix-identities)). Differentiating a bivector field across a simplex uses the same corner gradients and algebraic products as differentiating a scalar potential or a vector field.

Moving further to mixed-grade elements brings rotations and rigid motions onto the same footing. In a [frame fields](../examples/surfaces/frame_fields/frame_fields.ipynb) example, each corner of a triangle carries a rotor, and linearly blending those rotors gives an even multivector at every point of the triangle. Its differential maps a displacement `Point` to the corresponding change in the blend.

```python
rotor_differential = (corner_rotors * (gradients & Point)).sum(axis=0)   # [] Even+ <- Antivector-
```

Along any edge this map returns the difference between the endpoint rotors, just as the gradient of a potential returned the voltage difference. Because the linear blend can change in both length and rotation, normalizing it to unit length recovers the frame at each point.

Comparing tangent directions across curved triangles requires a choice of transport, so a [connection](../examples/surfaces/connections/connections.ipynb) carries a tangent direction from one end of an edge into the tangent plane at the other. Between two nonopposite unit normals, the rotor for the shortest turn is the square root of their geometric product.

```python
turns = (heads * tails).square_root()    # Even+[edges], from the normals at each edge's two ends
```

Transporting a direction around a closed path can turn it within its starting tangent plane, and the product of the edge rotors gives that net rotation, the holonomy of the path. Taking edge differences after transport and pulling a material back through the resulting difference map builds a Laplacian directly on tangent fields.

Rotations can also be the unknowns of a deformation problem. In [as-rigid-as-possible deformation](../examples/surfaces/arap/arap.ipynb), each vertex carries the rotation that best aligns its rest edges with their deformed counterparts. At fixed vertex positions the best rotation is the leading eigenvector of a quadratic alignment map, while at fixed rotations a linear solve updates the positions.

<p align="center"><a href="../docs/extensors.md#13-as-rigid-as-possible"><img src="../plots/arap_bending.gif" alt="A triangulated bar clamped at one end and bent upward through a right angle while keeping its cross-section" width="400" /></a></p>

*The bar is clamped at one end and bent through a right angle at the other. Alternating local rotation fits with a global solve for the vertex positions preserves the shape of its cross-section ([extensor gallery](../docs/extensors.md#13-as-rigid-as-possible), [notebook](../examples/surfaces/arap/arap.ipynb)).*

In discrete differential geometry, a connection is often specified by transport angles between local tangent frames [[5]](#references), and surface deformation typically fits each rotation by a singular value decomposition with a sign correction whenever the fit reflects [[6]](#references). In three-dimensional Euclidean space, every unit rotor already represents a proper rotation.

## Out along the arity axis

The [arity](fields.md#extensor-cells-and-arbitrary-arity) of an operator counts its arguments and varies independently of the grades of the values it acts on. The differential of a fixed rotor field takes a single displacement as input, whereas keeping both the field and the displacement open produces a bilinear map. More generally, an extensor assembled over a topology can hold any number of typed arguments drawn from the same space or from distinct spaces and grades.

Fluid advection illustrates a bilinear operator on a single velocity space. Even in a steady flow, a parcel of water accelerates as it rounds a bend because the velocity varies across space while the parcel moves through that variation. Computing that acceleration therefore takes two velocity inputs, the field being carried and the velocity carrying it.

On a triangle, each corner contributes a bilinear map in which the first `Point` supplies the carried velocity at that corner and the second supplies the velocity of the parcel. Pairing the second velocity with the corner gradient gives the rate at which that corner's weight changes along the motion.

```python
advection = Point * (gradients & Point)    # [corners] (Antivector- <- (Antivector-, Antivector-))[faces]
```

Summing the three corner contributions gives the rate of change of the carried velocity along the parcel's motion, linear in either argument when the other is held fixed. In self-advection the same velocity field supplies both arguments, making the [convective acceleration](../examples/electromagnetism/dynamo/dynamo.ipynb) quadratic in that field.

In vector calculus, the two roles of the velocity in self-advection appear in $(\mathbf{u}\cdot\nabla)\mathbf{u}$, where one occurrence sets the direction of differentiation and the other supplies the field being differentiated.

Higher-arity extensors extend the same assembly across distinct physical spaces and beyond two arguments. In a [piezoelectric coupling](#appendix-coupled-responses), a single bilinear energy pairs an applied voltage with a mechanical displacement, so voltage bends the strip while bending induces charge. Map reversal through the adjugate relates those two cross-responses directly. On an elastic simplex, binding a fourth-order constitutive map to corner gradients yields a four-argument work operator (`work = material(gradients, gradients, Point, Point)` in [identities](#appendix-identities)), and higher-arity operators across coupled fields assemble over the topology in the same way ([example count](#appendix-numga-examples-by-grade-and-arity)).

## Waves of the three-sphere's geometry

The geometry of a simplicial topology can also evolve in time, as when a [gravitational wave](../examples/relativity/gravitational_waves/waves.ipynb) alters distances between freely falling masses. In a [closed-universe model](https://numga.org/#gravitational-waves), the tetrahedra of the 600-cell tile a three-sphere whose changing geometry is recorded in the squared lengths of its edges.

<p align="center"><a href="https://numga.org/#gravitational-waves"><img src="../plots/gravitational_waves_quadrupole.gif" alt="The three-sphere projected along its Hopf circles onto a sphere: a quadrupole gravitational wave travels around it, deforming triangles of spring-coupled test masses and deflecting a fan of light rays" width="300" /></a></p>

*The projection follows the Hopf circles of the three-sphere onto a sphere. A quadrupole gravitational wave deforms triangles of spring-coupled masses and deflects a fan of light rays as it travels around the three-sphere ([gallery](https://numga.org/#gravitational-waves), [notebook](../examples/relativity/gravitational_waves/waves.ipynb)).*

On each tetrahedron, the metric must reproduce six prescribed squared edge lengths, and the same simplex gradients that read potential differences along edges isolate each edge's contribution. Along the edge from `a` to `b`, the potential of corner `a` falls by one while that of corner `b` rises by one, whereas on every other edge at least one of those two potentials stays constant. The negative product of the two changes therefore singles out precisely the edge joining `a` and `b`.

Symmetrizing that negative product extends the reading to any pair of displacements through a map `edge_basis` that sends one displacement to a plane, which then pairs with a second displacement to give a scalar.

```python
edge_basis = -(gradient_a * (gradient_b & Point) + gradient_b * (gradient_a & Point)) / 2   # [] Vector+ <- Antivector-
edge_basis(b - a) & (b - a) == 1                                                          # [] Scalar+
```

Weighting each of the six edge basis maps by its squared edge length and summing yields the metric on displacements inside the tetrahedron, so pairing any edge with itself through this metric returns its prescribed squared length. The gravitational field equations then determine how those edge lengths evolve in time.

In Regge calculus, the edge lengths also fix the dihedral angles between neighbouring faces of each simplex [[7]](#references), and around each edge of a three-dimensional triangulation the deficit below a full turn measures the curvature concentrated there. The wave model evolves the linearized dynamics about the round three-sphere.

As the wave passes, perturbations of the metric produce a field of linear strain maps. Once those strains and the corner simplex gradients are expressed in a common local frame, the strains can be averaged at the vertices and differentiated across each tetrahedron by the same corner gradients used for scalar and rotor fields.

Wedging each corner gradient with its corner strain map and summing over the tetrahedron's four corners forms the spatial curl of the strain.

```python
turning = (corner_gradients ^ corner_strains).sum(axis=0) / 2   # (Bivector+ <- Antivector-)[tets]
```

Half this curl is itself a linear map that takes a displacement across the tetrahedron to a bivector describing how the strain contributes to the turn of the local frame, combining higher-grade values and linear-map fields in one outer product.

## Conclusion

Grounding discrete calculus in a single statement of the fundamental theorem of geometric calculus brings differentiation, boundary cancellation and operator assembly inside one algebra. No continuum limit is invoked to justify the discrete operators, and no separate machinery is needed for different field types, such as scalar potentials, vector fields, surface rotations or coupled blocks.

That formulation separates geometric and physical responsibilities cleanly. The topology contributes only its combinatorial coboundaries, while the material carries the physical response and metric signature. On an embedded curved surface, the ambient metric enters a simplex gradient only to select a tangent representative. Map reversal through the adjugate transfers local constitutive laws to global vertex operators while preserving energy and reciprocity without circumcentric duals or manual index wiring.

Because corner gradients read displacements as scalars and extensors accept typed inputs from any combination of spaces, field grade and operator arity extend independently across the same operations. Conventional discrete frameworks each cover one slice of that space, such as scalar or vector cochains, linear stiffness matrices or angle-based surface connections, whereas combining geometric algebra with extensors opens the full range of grades and arities from one construction ([example count](#appendix-numga-examples-by-grade-and-arity)).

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

For example, the line `b & c` through the side opposite `a` reads zero at both `b` and `c`. Dividing by the join of all three corners makes it read one at `a`, as in a [rubber band](https://numga.org/#rubber-band) example.

```python
gradient_a = (b & c) / (a & b & c)    # [] Vector+
```

Replacing `a` by a point `p` of weight one gives a triangle whose oriented area is `gradient_a & p` times the original area. Adding a constant to all three potential values shifts the result at every point by that constant, while all edge readings stay the same.

The same [regressive quotient](regressive_product.md#simplex-gradients) works in any dimension. Joining the corners of each opposite facet and dividing by its join with the remaining corner gives all the gradients together, as on the tetrahedra of the [three-sphere](../examples/relativity/gravitational_waves/waves.ipynb).

```python
corners = topology.incidence[-1, 0] * vertices                              # [corners] Antivector-[simplices]
facets = reduce(and_, corners[topology.corners[-1, -2]])                    # [corners] Vector-[simplices]
gradients = facets / (facets & corners)                                     # [corners] Vector+[simplices]
```

In finite element terminology, the three corner gradients evaluated at a point give its barycentric coordinates. In matrix notation the homogeneous coordinates of the corners form the columns of a matrix $A$, so the barycentric coordinates of a point $x$ solve $A\lambda=x$ and the gradients are the rows of $A^{-1}$. The ratio of oriented volumes is Cramer's rule, $\lambda_i=\det A_i(x)/\det A$, where $A_i(x)$ replaces column $i$ by $x$.

### Higher degrees

A [Whitney form](../examples/surfaces/whitney_forms/whitney_forms.ipynb) assigns a weight to an oriented subsimplex, such as an edge or a face. For each subsimplex of degree `m` in a tetrahedron, the numerator of the corresponding gradient is the join of the corners outside it. Joining this with the subsimplex itself gives the denominator.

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

When the simplex occupies only part of the ambient space, a model can specify directions along which the potential is constant. For example, a static potential on a triangle in spacetime is constant along time. Joining the opposite side with the time direction gives a gradient with precisely that property, as in an [eddy brake](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb).

```python
gradients = (time & sides) / double_areas                              # [corners] Vector+[faces]
```

A [convection model](../examples/fluids/convection/convection.ipynb) extends the algebra with null directions for extensive quantities, along which a spatial potential is also constant. Because those directions square to zero, the metric on the resulting prism has no inverse, yet the regressive quotient still gives the gradient.

```python
gradients = (volume & mass & entropy & sides) / double_areas           # [corners] Vector+[faces]
```

On a curved surface embedded in three-space the tangent plane varies from face to face. In a [minimal surface](../examples/surfaces/minimal_surfaces/minimal_surfaces.ipynb) example the Euclidean metric selects the gradient tangent to each face.

```python
corner_gradients = (sides | patches.inverse()) / 2                     # [corners] Vector+[faces]
```

### A triangle in the Euclidean plane

In the Euclidean plane, vertex differences suffice because the side `c - b` pairs to zero with itself and to twice the oriented area with `a - b`, so dividing by twice the area gives the gradient at `a`. The familiar construction in discrete differential geometry instead turns the opposite side through a quarter turn to express the gradient as a Euclidean vector.

```python
area * gradient_a == (c - b) / 2                                  # [] Antivector-
area * (gradients * values).sum() == (sides * values).sum() / 2   # Even+[faces], for values Vector+[vertices]
```

The second identity follows by multiplying each corner gradient by the field value at that corner and summing. A [Dirac–Kähler example](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb) obtains the three opposite sides from `sides = simplex.boundary[2, 1] * directions`.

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

A field of higher grade can measure a geometric quantity directly. For example, the magnetic bivector in a [Beltrami field](../examples/electromagnetism/beltrami_fields/beltrami_fields.ipynb) measures magnetic flux through a triangle. In an [eddy brake](../examples/electromagnetism/eddy_brake/eddy_brake.ipynb) the electric bivector induced by the motion of the disc measures the electromotive force along an edge swept through time. In both cases the bivector pairs with a [complementary surface element](complementarity.md#claims).

The same operations occur in models of physical systems, for example in [fluid flow on a surface](https://numga.org/#eigen-fluids) and [superconductivity](https://numga.org/#superconductor). The following identities include Euclidean space, spacetime and algebras extended with directions for physical quantities.

| identity | algebra and reading |
| --- | --- |
| `conductance = gradient.adjugate()((areas * conductivity)(gradient))` | Euclidean: a conductivity, isotropic or anisotropic, pulled back into the vertices |
| `wave = gradient.adjugate()((volumes * vacuum)(gradient))` | spacetime: the wave operator, the same pullback with Lorentzian signature in `vacuum` |
| `drive & response(drive) >= 0` | joined spacetime and quantities: positive dissipation, preserved by pullback |
| `stiffness = curl.adjugate()(vacuum(curl))` | spacetime: magnetic energy of an edge potential |
| `heating = areas * (electric & (current & time))` | spacetime: Joule heating, the electric field paired with current swept along `time` |
| `emf = ((velocity & magnetic) ^ t) & (displacements & time)` | spacetime: electromotive force along moving edges cutting a magnetic plane |
| `advection = Point * (gradients & Point)` | Euclidean: one corner's contribution to convective acceleration |
| `work = material(gradients, gradients, Point, Point)` | Euclidean: elastic work, a four-argument map bound on each simplex to its corners' gradients |
| `mixed = movement.adjugate()(coupling(voltage))` | coupled mechanics and electricity: piezoelectric reciprocity by construction |
| `drive & advection(velocity) == advection.adjugate()(drive) & velocity` | joined spacetime and quantities: power delivered to an advected flux equals force paired with velocity |
| `edge_basis(b - a) & (b - a) == 1` | Regge geometry: edge-metric basis `-(gradient_a * (gradient_b & Point) + gradient_b * (gradient_a & Point)) / 2` |

## Appendix: coupled responses

Two reciprocal responses can arise from a single coupling term in the energy of a system. Applying a voltage across a [piezoelectric strip](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb) makes one layer lengthen and the other contract so the strip bends, whereas bending the same strip by pushing on its tip induces a charge on its electrodes.

<p align="center"><a href="../docs/extensors.md#25-piezoelectric-bimorph"><img src="../plots/piezoelectric.gif" alt="A clamped two-layer piezoelectric strip bent up and down at its free tip, strained near its root while a voltage builds along its floating electrode" width="525" /></a></p>

*The grey arrows indicate the opposite poling of the two layers. Blue and copper show the axial strain as the free end bends, and the outer electrodes are coloured by the induced voltage ([extensor gallery](../docs/extensors.md#25-piezoelectric-bimorph), [notebook](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb)).*

On each triangle, the simplex gradients give the strain due to the vertex displacements and the electric field due to the vertex potentials, and the material couples them in one energy term that is linear in each argument.

At a fixed voltage this term measures the work of the induced forces through a displacement, whereas at a fixed displacement it pairs the induced charge with a voltage. Because both readings give the same number, the map from displacement to charge is the [adjugate](adjugate.md#definition-and-algebraic-properties) of the map from voltage to force.

In a finite element assembly, these maps occupy the two off-diagonal blocks of a matrix, where expressing strain in Voigt notation requires a shear convention and transposing a block requires matching the order and scaling of the degrees of freedom. In the algebra, the regressive pairing specifies how forces pair with displacements and charges with potentials, so map reversal supplies the second block directly from the first.

Even the mechanical block depends on how symmetry is represented, with Voigt notation keeping only independent components of the symmetric stress. In a mixed formulation of elasticity in finite element exterior calculus, by contrast, the stress can retain independent off-diagonal components while symmetry is imposed weakly [[8, §7]](#references).

In [electrokinetics](../examples/fluids/electrokinetics/electrokinetics.ipynb), a pressure drop pushes the cloud of ions near a charged wall along a channel to produce a streaming current, while an electric field pulls on the same ions and drags the fluid along with them. Saxén's relation identifies those two cross-coefficients, and the more general Onsager relations equate reciprocal transport coefficients once any time-reversal-breaking fields are reversed [[9, §I]](#references).

## Appendix: `numga` examples by grade and arity

The following count uses the type declarations and type comments in the [example notebooks](../examples/README.md) on 12 December 2026. Each notebook is classified by the highest grade or antigrade and the largest number of map arguments recognizable in the source. Mixed even types, including motors, appear in the rotor row. An arity of zero means that the count recognized no map inputs.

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

1. [*Discrete Differential Geometry: An Applied Introduction*](https://www.cs.cmu.edu/~kmcrane/Projects/DDG/paper.pdf) (Keenan Crane, CMU lecture notes).
2. [*Introduction to Applied Mathematics*](https://math.mit.edu/~gs/iam/) (Gilbert Strang, Wellesley-Cambridge Press, 1986).
3. [*Computing Discrete Minimal Surfaces and Their Conjugates*](https://page.mi.fu-berlin.de/polthier/articles/diri/diri_jem.pdf) (Ulrich Pinkall and Konrad Polthier, *Experimental Mathematics*, 1993).
4. [*Discrete Exterior Calculus*](https://arxiv.org/pdf/math/0508341) (Mathieu Desbrun, Anil N. Hirani, Melvin Leok and Jerrold E. Marsden, 2005).
5. [*Trivial Connections on Discrete Surfaces*](https://www.cs.cmu.edu/~kmcrane/Projects/TrivialConnections/paper.pdf) (Keenan Crane, Mathieu Desbrun and Peter Schröder, *Computer Graphics Forum*, 2010).
6. [*As-Rigid-As-Possible Surface Modeling*](https://igl.ethz.ch/projects/ARAP/arap_web.pdf) (Olga Sorkine and Marc Alexa, *Symposium on Geometry Processing*, 2007).
7. [*Discrete structures in gravity*](https://arxiv.org/pdf/gr-qc/0012035) (Ruth M. Williams and Philip A. Tuckey, *Classical and Quantum Gravity*, 1992; arXiv, 2000).
8. [*Finite element exterior calculus: from Hodge theory to numerical stability*](https://arxiv.org/pdf/0906.4325) (Douglas N. Arnold, Richard S. Falk and Ragnar Winther, *Bulletin of the American Mathematical Society*, 2010).
9. [*Onsager Relations in Coupled Electric, Thermoelectric and Spin Transport: The Ten-Fold Way*](https://arxiv.org/pdf/1207.1629) (Philippe Jacquod, Robert S. Whitney, Jonathan Meair and Markus Büttiker, *Physical Review B*, 2012).
