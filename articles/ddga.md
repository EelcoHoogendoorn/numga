# Discrete differential geometric algebra

This document describes how geometric algebra and [extensors](multiple_lenses.md) extend discrete differential geometry to fields of every grade and operators of any arity.

A discrete statement of the fundamental theorem of geometric calculus relates the derivative of a field on a simplex to the field on its boundary. The gradient defined by this relation serves both to differentiate fields and to assemble local material laws into operators on the whole topology.

## The gradient of a simplex

A potential on a simplicial topology can be given by its values at the vertices. The boundary of an oriented edge consists of its head and tail, taken with opposite signs. The coboundary `simplex.d[0]` therefore gives the change in potential along each edge by subtracting the value at the tail from the value at the head [[1]](#references).

Applied to the positions of the vertices, the same coboundary gives the displacement along each edge. The term ***simplex gradient*** here means an element of the algebra whose [regressive product](regressive_product.md#complementary-grades-and-the-unit-volume) with each displacement gives the corresponding change in potential. For example, on a triangle a single gradient satisfies all three edge relations.

```python
simplex = Simplicial(3, [[0, 1, 2]])                # one triangle with its vertices and edges
positions = mv.vector(coordinates).dual().field()   # Antivector-[vertices]
potential = mv.scalar(values).field()               # Scalar+[vertices]

directions = simplex.d[0] * positions               # Antivector-[edges]
gradient & directions == simplex.d[0] * potential   # Scalar+[edges]
```

Two triangles sharing an edge can have different gradients, yet both give the same change in potential along their common edge. Only the values at its two ends enter that difference.

Along a path the potential at each interior vertex enters with opposite signs on arrival and departure. The sum of the gradient readings therefore gives the difference in potential between the ends of the path. This is the fundamental theorem of geometric calculus on a chain of edges.

Each corner of a simplex has a gradient given by the potential that is one there and zero at the other corners. Weighting these gradients by the respective corner values and adding them gives the gradient of any potential on the simplex. [Several constructions](#appendix-constructions-of-the-simplex-gradient) give identical readings along every edge.

## The derivative one degree up

One degree higher, the fundamental theorem relates the derivative on a face to a field given on its boundary edges. The field can be specified independently on each edge, whereas differences of a vertex potential always sum to zero around a face.

For example, a vector field in the plane can have both a circulation along an edge and a flux across it. The geometric product of the edge displacement with the field value combines both in a single reading. On a triangle with corners `a`, `b` and `c`, the coboundary `simplex.d[1]` sums these readings around the boundary.

```python
area = ((b - a) & (c - a)) / 2                     # [] Scalar-
area * derivative == -(simplex.d[1] * readings)    # readings Even-[edges], derivative Even+[faces]
```

The minus sign follows from the orientation of the boundary relative to the face. Summing the circulation alone gives the familiar Stokes relation for the curl, while summing the flux gives the divergence. The [geometric derivative](../examples/surfaces/dirac_kahler/dirac_kahler.ipynb) of an [extrinsic](orientation.md) vector field contains both, the divergence in its scalar part and the curl in its bivector part.

Two consistently oriented triangles sharing an edge traverse it in opposite directions. Adding their contributions cancels the reading on that edge, just as the value at an interior vertex cancelled along a path. The sum of the area-weighted derivatives over a triangulated region therefore depends only on the field on its boundary.

## The pullback of a material

A material law determines how a physical system responds to a gradient. For example, two conducting sheets of the same shape can carry very different currents at the same applied voltage. On a [triangulated sheet](../examples/surfaces/whitney_forms/whitney_forms.ipynb) the fundamental theorem relates the gradient on each triangle to the potential differences along its edges. The conductivity determines the current in response to that gradient.

The [field map](fields.md#from-topology-to-geometric-operators) `gradient` takes vertex potentials to simplex gradients. On each triangle the map `material` combines the conductivity and area to give the area-weighted flux. The [adjugate](adjugate.md#pullbacks-symmetry-and-congruences) of the gradient gathers the flux contributions of the surrounding simplices at each vertex. The resulting operator is the pullback of the material through the gradient.

```python
laplacian = gradient.adjugate()(material(gradient))    # (Antiscalar- <- Scalar+)[vertices <- vertices]
```

The power supplied at a vertex is the voltage there times the current supplied at that vertex. By the [defining property of the adjugate](fields.md#the-adjugate-across-sites-and-cells), the sum over the vertices [equals the total power dissipated](#appendix-identities) in the triangles.

The edge relation uses no metric, so the same gradient can serve with different choices of metric in the material. A Euclidean metric on the triangles gives a [surface Laplacian](../examples/fluids/eigen_fluids/eigen_fluids.ipynb). With a Lorentzian metric on spacetime simplices the same pullback gives a [wave operator](../examples/relativity/moving_mirror/moving_mirror.ipynb).

In finite element notation the stiffness matrix $A^{\mathsf T} C A$ is the pullback of the material $C$ through the gradient matrix $A$ [[2]](#references). On a triangulated surface the Euclidean pullback gives the familiar cotangent weights. Repeated harmonic solves with updated weights give a [minimal surface](../examples/surfaces/minimal_surfaces/minimal_surfaces.ipynb) spanning a wire [[3]](#references).

In discrete exterior calculus a diagonal circumcentric Hodge star weights an edge by the ratio of its dual and primal lengths [[4]](#references). When two obtuse triangles share their longest edge its signed weight is negative. An independent field supported on that edge alone then has negative energy. A [Whitney construction](../examples/surfaces/whitney_forms/whitney_forms.ipynb) evaluates the energy of the reconstructed field over each triangle, giving positive energy to the same field.

## Up the grade axis

The simplex gradient of each corner reads a displacement as a scalar. These scalars can weight the values of a temperature field or a field of rotations equally well.

For example, a [field of frames](../examples/surfaces/frame_fields/frame_fields.ipynb) assigns a rotor to each corner of a triangle. A linear blend of these rotors gives an even multivector at every point of the triangle. Its differential maps a displacement to the corresponding change in the blend. Here `Point` denotes the space of displacements.

```python
rotor_differential = (corner_rotors * (gradients & Point)).sum(axis=0)   # [] Even+ <- Antivector-
```

Along an edge this map gives the difference between the endpoint rotors, just as the gradient of a potential gave the voltage difference. The blend can change in both length and orientation, so the frame at each point is given by its normalization to unit length.

Comparing directions in different tangent planes requires a choice of transport. A [connection](../examples/surfaces/connections/connections.ipynb) transports a tangent direction from one end of an edge into the tangent plane at the other. For example, the rotor for the shortest turn between two nonopposite unit normals is the square root of their geometric product.

```python
turns = (heads * tails).square_root()    # Even+[edges], from the normals at each edge's two ends
```

Transport around a closed path can rotate a direction in its original tangent plane. The product of the edge rotors gives this net rotation, the holonomy of the path. Taking differences after transport and pulling a material back through this difference map gives a Laplacian on tangent fields.

The rotations can themselves be the unknowns in a deformation problem. In [as-rigid-as-possible deformation](../examples/surfaces/arap/arap.ipynb), each vertex carries the rotation that best aligns its original edges with their deformed counterparts. For given vertex positions the best rotation is the leading eigenvector of a quadratic form measuring the alignment. For given rotations a linear solve gives the positions.

<p align="center"><a href="../docs/extensors.md#13-as-rigid-as-possible"><img src="../plots/arap_bending.gif" alt="A triangulated bar clamped at one end and bent upward through a right angle while keeping its cross-section" width="400" /></a></p>

*The bar is clamped at one end and bent through a right angle at the other. Alternating the local rotation fits with a global solve for the vertex positions preserves the shape of its cross-section. ([extensor gallery](../docs/extensors.md#13-as-rigid-as-possible), [notebook](../examples/surfaces/arap/arap.ipynb))*

In discrete differential geometry a connection can be given by angles between local tangent frames [[5]](#references). A common formulation of surface deformation fits each rotation by a singular value decomposition and corrects the sign when the fit gives a reflection [[6]](#references). In three-dimensional Euclidean space every unit rotor already represents a proper rotation.

## Out along the arity axis

The [arity](fields.md#extensor-cells-and-arbitrary-arity) of an operator counts its arguments and is independent of the grades of the values it acts on. For a given field of rotors the differential takes one argument, a displacement. Keeping both the field and the displacement as variables gives a bilinear map.

For example, even in a steady flow a parcel of water accelerates as it rounds a bend. The velocity varies from place to place, and the parcel moves through that variation. The calculation takes two inputs, the velocity field being carried and the velocity carrying it.

On a triangle each corner contributes a bilinear map. The first `Point` supplies the carried velocity at that corner and the second supplies the velocity of the parcel. Pairing the second velocity with the corner gradient gives the rate at which the interpolation weight of that corner changes.

```python
advection = Point * (gradients & Point)    # [corners] (Antivector- <- (Antivector-, Antivector-))[faces]
```

Summing the three contributions gives the rate of change of the carried velocity along the motion of the parcel. The result is linear in either argument when the other is held fixed. In self-advection the same velocity field supplies both arguments, so the [convective acceleration](../examples/electromagnetism/dynamo/dynamo.ipynb) is quadratic in that field.

In vector calculus the two roles of the velocity in self-advection are visible in $(\mathbf{u}\cdot\nabla)\mathbf{u}$. One occurrence specifies the direction of differentiation and the other gives the field being differentiated.

The arguments of an extensor can also belong to different spaces. For example, the [work of a piezoelectric coupling](#appendix-coupled-responses) depends on both an electrical potential and a mechanical displacement. Fixing either argument gives a linear measurement on the other.

## Waves of the three-sphere's geometry

The geometry of a simplicial topology can itself vary in time. For example, a [gravitational wave](../examples/relativity/gravitational_waves/waves.ipynb) changes the distances between freely falling masses. In a [model of a closed universe](https://numga.org/#gravitational-waves) the tetrahedra of the 600-cell tile a three-sphere. The squared lengths of their edges describe its changing geometry.

<p align="center"><a href="https://numga.org/#gravitational-waves"><img src="../plots/gravitational_waves_quadrupole.gif" alt="The three-sphere projected along its Hopf circles onto a sphere: a quadrupole gravitational wave travels around it, deforming triangles of spring-coupled test masses and deflecting a fan of light rays" width="300" /></a></p>

*The projection follows the Hopf circles of the three-sphere onto a sphere. A quadrupole gravitational wave deforms triangles of spring-coupled masses and deflects a fan of light rays as it travels around the three-sphere. ([gallery](https://numga.org/#gravitational-waves), [notebook](../examples/relativity/gravitational_waves/waves.ipynb))*

The metric of each tetrahedron must reproduce six squared edge lengths. The simplex gradients that give potential differences along edges also isolate the contribution of each edge to the metric.

Along the edge from `a` to `b` the potential of corner `a` falls by one and that of corner `b` rises by one. On every other edge at least one of these two potentials is constant. The negative product of the two changes therefore picks out precisely the edge joining `a` and `b`.

Symmetrizing the negative product of the two gradients extends this measurement to a pair of different displacements. The map `edge_basis` takes one displacement to a plane, which pairs with a second displacement to give a scalar.

```python
edge_basis = -(gradient_a * (gradient_b & Point) + gradient_b * (gradient_a & Point)) / 2   # [] Vector+ <- Antivector-
edge_basis(b - a) & (b - a) == 1                                                          # [] Scalar+
```

Weighting each of the six maps by its squared edge length and adding them gives the metric on displacements within the tetrahedron. Pairing an edge with itself through this metric returns its prescribed squared length. The gravitational field equations determine how those lengths evolve.

In Regge calculus the edge lengths also determine the angles between neighbouring faces of each simplex [[7]](#references). Around an edge of a three-dimensional triangulation the amount by which these angles fall short of a full turn measures the curvature concentrated there. The wave model uses the linearized dynamics about the round three-sphere.

As the wave passes, changes in the metric give a field of strain maps. Once the strains are expressed in a common frame they can be averaged at the vertices. The same simplex gradients that differentiated a field of rotors on a triangle can differentiate these linear maps on a tetrahedron.

The spatial curl of the strain is a sum of outer products. In the common frame each corner contributes its simplex gradient wedged with the corresponding strain map.

```python
turning = (corner_planes ^ corner_strains).sum(axis=0) / 2   # (Bivector+ <- Antivector-)[T]
```

Half this curl is itself a linear map. It takes a displacement across the tetrahedron to a bivector describing the contribution of the strain to the turn of the local frame.

## Conclusion

A discrete statement of the fundamental theorem of geometric calculus determines the derivative on a simplex from the field on its boundary. Since the contributions on shared boundaries cancel, the same statement holds over a whole region of simplices.

The simplex gradient expresses the derivative along edges as a product in the algebra. The choice of material determines how a physical system responds to that gradient. Pulling the response back through the adjugate preserves the pairing between the fields, so the work computed at the vertices equals the sum over the simplices.

Since each corner gradient reads a displacement as a scalar, the same gradients differentiate fields of any grade and even fields of maps. Extensors assemble products of these fields into operators of [any arity](#appendix-numga-examples-by-grade-and-arity). The number of fields entering an operator can therefore vary independently of the grades of their values.

## Companion documents

* [Extensors through multiple lenses](multiple_lenses.md) builds multilinear maps from partial products and dyads.
* [Why orientation](orientation.md) distinguishes intrinsic and extrinsic orientations in geometric constructions and physical energies.
* [The regressive product](regressive_product.md) shows how the same product joins points and pairs complementary elements.
* [The adjugate](adjugate.md) develops map reversal across the regressive pairing and the pullback of a material.
* [Fields and field maps](fields.md) describes the assembly of local maps into operators on a topology.
* [Complementarity](complementarity.md) examines complementary pairings across mathematical physics.
* [Representations](representations.md) examines how the choice of ambient space, grade and orientation affects the information retained about a physical quantity.
* [Geometry and quantities](thermodynamics.md) extends the algebra with null directions for extensive quantities in thermodynamics.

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

In finite element terminology the three corner gradients evaluated at a point give its barycentric coordinates. In matrix notation the homogeneous coordinates of the corners are the columns of a matrix $A$. The barycentric coordinates of a point $x$ solve $A\lambda=x$, so the gradients are the rows of $A^{-1}$. The ratio of oriented volumes is Cramer's rule, $\lambda_i=\det A_i(x)/\det A$, where $A_i(x)$ replaces column $i$ by $x$.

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

A [convection model](../examples/fluids/convection/convection.ipynb) extends the algebra with directions for extensive quantities. A spatial potential is constant along those directions too. They square to zero, so the metric on the resulting prism has no inverse. The regressive quotient still gives the gradient.

```python
gradients = (volume & mass & entropy & sides) / double_areas           # [corners] Vector+[faces]
```

On a curved surface embedded in three-space the tangent plane varies from face to face. In a [minimal surface](../examples/surfaces/minimal_surfaces/minimal_surfaces.ipynb) example the Euclidean metric selects the gradient tangent to each face.

```python
corner_gradients = (sides | patches.inverse()) / 2                     # [corners] Vector+[faces]
```

### A triangle in the Euclidean plane

In the plane the vertex differences suffice. The side `c - b` pairs to zero with itself and to twice the oriented area with `a - b`. Dividing by twice the area therefore gives the gradient at `a`. The familiar construction in discrete differential geometry turns the opposite side through a quarter turn to express the gradient as a Euclidean vector.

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

Two responses can arise from a single coupling in the energy of a system. For example, applying a voltage across a [piezoelectric strip](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb) makes one layer lengthen and the other contract, bending the strip. Bending the same strip by pushing on its tip induces a charge on the electrodes.

<p align="center"><a href="../docs/extensors.md#25-piezoelectric-bimorph"><img src="../plots/piezoelectric.gif" alt="A clamped two-layer piezoelectric strip bent up and down at its free tip, strained near its root while a voltage builds along its floating electrode" width="525" /></a></p>

*The grey arrows indicate the opposite poling of the two layers. Blue and copper show the axial strain as the free end bends, and the outer electrodes are coloured by the induced voltage. ([extensor gallery](../docs/extensors.md#25-piezoelectric-bimorph), [notebook](../examples/electromagnetism/piezoelectric/piezoelectric.ipynb))*

On each triangle the simplex gradients give the strain due to the displacements of the vertices and the electric field due to their potentials. The material couples the strain to the electric field in a single term of the energy, linear in each argument.

At a fixed voltage this term measures the work of the induced forces through a displacement. At a fixed displacement it pairs the induced charge with a voltage. Since the two readings give the same number, the map from displacement to charge is the [adjugate](adjugate.md#definition-and-algebraic-properties) of the map from voltage to force.

In a finite element assembly these maps occupy the two off-diagonal blocks of a matrix. Expressing strain in Voigt notation requires a convention for the shear components, and transposing a block requires matching the order and scaling of the degrees of freedom. In the algebra the regressive pairing specifies how forces pair with displacements and charges with potentials. Map reversal then supplies the second block from the first.

Even the mechanical block depends on how symmetry is represented. Voigt notation keeps only independent components of the symmetric stress. In a mixed formulation of elasticity in finite element exterior calculus the stress can have independent off-diagonal components, with symmetry imposed weakly [[8, §7]](#references).

In [electrokinetics](../examples/fluids/electrokinetics/electrokinetics.ipynb) a pressure drop pushes the cloud of ions near a charged wall along a channel, producing a streaming current. An electric field pulls on the same ions and drags the fluid along with them. Saxén's relation identifies the two cross coefficients. The more general Onsager relations compare reciprocal transport coefficients with any time-reversal-breaking fields reversed [[9, §I]](#references).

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
