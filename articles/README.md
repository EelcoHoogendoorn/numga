# Articles

These articles explore how much of mathematics and physics can be expressed in a common language of geometric algebra and extensors. An extensor is a multilinear map between multivector spaces.

## Mathematics

The sequence opens with [On mathematical language](language.md) and concludes with [Algebraic unification](frameworks.md). The technical articles assume basic geometric algebra. The [physics articles](#physics) offer a separate route through the applications.

0. [On mathematical language](language.md): the linguistic philosophy behind this collection, illustrating how shared algebraic primitives, cross-domain consistency and executable code shape a mathematical language.
1. [Extensors through multiple lenses](multiple_lenses.md): extensors viewed as partial applications of products, as geometric objects that transform with their parts, and as multilinear maps.
2. [Why orientation](orientation.md): intrinsic and extrinsic orientation in geometric algebra, motivated by what a mirror does to geometric constructions and to physical observables such as kinetic energy.
3. [The regressive product](regressive_product.md): the regressive product from its metric-free volume definition across orientations to geometric joins, partial contractions, physical observables and linear maps (assumes [1](multiple_lenses.md), [2](orientation.md)).
4. [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, its algebraic properties, pullbacks and congruences, contrasted with the matrix transpose, metric adjoint and Hermitian dagger (assumes [1](multiple_lenses.md), [2](orientation.md), [3](regressive_product.md)).
5. [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from irreversible loss under model extensions (assumes [1](multiple_lenses.md), [2](orientation.md), [3](regressive_product.md), [4](adjugate.md); pairs with [6](complementarity.md)).
6. [Complementarity](complementarity.md): one metric-free regressive pairing for quantities that move with a space and quantities that measure or act on them, across dimensions, mirrors and linear maps (assumes [1](multiple_lenses.md), [2](orientation.md), [3](regressive_product.md), [4](adjugate.md); pairs with [5](representations.md)).
7. [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors, worked out on rigid-body inertia and a mechanical hinge (assumes [1](multiple_lenses.md), [2](orientation.md), [3](regressive_product.md), [4](adjugate.md)).
8. [Fields and field maps](fields.md): arrays of additive extensors summed over site axes, separating batches from coupled fields, promoting combinatorial topologies into geometric operators, and extending the metric-free adjugate across sites (assumes [1](multiple_lenses.md), [2](orientation.md), [3](regressive_product.md), [4](adjugate.md), [6](complementarity.md)).
9. [Geometric linear algebra](geometric_linear_algebra.md): geometric interpretations of linear solving, spectral decompositions, explicit metrics, traces, map equations and coupled block elimination (assumes [1](multiple_lenses.md), [2](orientation.md), [3](regressive_product.md), [4](adjugate.md), [6](complementarity.md), [8](fields.md)).
10. [Discrete differential geometric algebra](ddga.md): calculus and physics on a simplicial topology from the simplex gradient, with values of every grade and operators of any arity (assumes [1](multiple_lenses.md), [3](regressive_product.md), [4](adjugate.md), [6](complementarity.md), [8](fields.md)).
11. [Extensors and common practice](common_practice.md): worked applied problems in estimation, robotics, graphics, mechanics and electromagnetism compared with their extensor counterparts (assumes [6](complementarity.md), [7](extensors_and_tensors.md), [9](geometric_linear_algebra.md)).
12. [Algebraic unification](frameworks.md): how extending geometric algebra with multilinear maps broadens the range of mathematical systems that share a common language (assumes [1](multiple_lenses.md), [4](adjugate.md), [6](complementarity.md), [9](geometric_linear_algebra.md)).

## Physics

These articles put the same mathematics to work in physical models. Each can be read on its own with the background indicated.

| Article | Subject | Background |
| --- | --- | --- |
| [Discrete geometric waves](discrete_geometric_waves.md) | Staggered symplectic leapfrog for massless, massive and gauge-coupled waves across grades and dimensions | [6](complementarity.md), [10](ddga.md) |
| [Geometry and quantities](thermodynamics.md) | Unified geometric treatment of equilibrium reciprocity and coupled transport through the adjugate | [4](adjugate.md), [6](complementarity.md), [10](ddga.md) |
| [Phase and rotation](phase_and_rotation.md) | Electromagnetic gauge phase separated from spin, rest oscillation and optical duality in a real algebra | [1](multiple_lenses.md), [2](orientation.md), [6](complementarity.md) |
| [The direction of mass](direction_of_mass.md) | Fermion binding from spatial variation of the internal mass direction at constant rest mass | [1](multiple_lenses.md), [Waves](discrete_geometric_waves.md), [Phase](phase_and_rotation.md) |
| [The Standard Model](standard_model.md) | Numerical verification of particle interactions in a fourteen-dimensional geometric algebra | [6](complementarity.md), [10](ddga.md), [Waves](discrete_geometric_waves.md), [Phase](phase_and_rotation.md) |
| [Coframe gravity](coframe_gravity.md) | General relativity via a linear coframe and Cartan connection, from black-hole optics to dynamical waves | [1](multiple_lenses.md), [6](complementarity.md), [10](ddga.md) |

## Examples and proofs

The [video gallery at numga.org](https://numga.org/) pairs simulations with their code. Further examples appear in [illustrated extensor examples](../docs/extensors.md) and across [example notebooks](../examples/README.md). Selected results have [formal proofs in Lean](../lean/README.md).
