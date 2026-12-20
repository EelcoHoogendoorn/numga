# On mathematical language

> *"What I cannot create, I do not understand."* — Richard Feynman

This document sets out the linguistic philosophy behind this collection of documents [[chapters](README.md)] and its companion examples [[notebooks](../examples/README.md)]. This work strives toward a unified mathematical language for geometry and physics, reframing familiar subjects within a single shared foundation.

Mathematical truths are structural relations between objects, independent of particular notations, while the choice of language governs what stays visible, how directly ideas transfer between fields, and whether an expression is computable. Across these documents, those linguistic choices are shaped and tested together over a wide range of domains and runnable models.

<p align="center">
  <a href="../examples/estimation/multiview/multiview_reconstruction.ipynb"><img src="../plots/multiview_convergence.gif" alt="Three cameras with coloured sight cones converging on six landmarks" height="220" /></a>
  &nbsp;&nbsp;
  <a href="../examples/relativity/gravitational_waves/coframe_waves.ipynb"><img src="https://media.numga.org/articles/gravitational_waves_coframe_inside-2d60ece3.webp" alt="Three spring-bound tetrahedral crystals inside a closed curved three-sphere responding to a nonlinear standing gravitational wave" height="220" /></a>
</p>

*Left: three planar cameras aligning their coloured sight cones onto six landmarks [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)]. Right: three spring-bound tetrahedral crystals responding to a nonlinear standing gravitational wave inside a closed three-sphere [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)].*

## Map and territory

A calculation written with coordinate matrices and an equivalent calculation written in a graded algebra establish the same results whenever the two representations are isomorphic. Changing an identifier from a single letter to a descriptive name, or changing an operator symbol, leaves every underlying relation intact in the same way.

Isomorphism in principle does not make two representations equivalent in use. A language decides which names collide, which distinctions stay visible, which symmetries hold without manual bookkeeping, and how much translation stands between understanding a relation and running it. This work aims for a language that holds up across domains, and it gives that goal priority over earlier designs.

## Notation and structure

Carrying out derivations by hand requires extensive writing, which favors terse single-letter symbols inside a single subject. Where algebra is automated and mathematical text runs directly as code across multiple domains, readability outweighs writability and single letters such as `E` or `I` quickly collide. Descriptive identifiers such as `kinetic_energy` and `inertia` avoid those collisions and close the gap between an equation and the program that evaluates it, letting a reader vary a dimension or reflect an input and test immediately whether a claimed relationship survives. Compact, self-describing expression likewise gives bounded-context readers, human and machine alike, direct leverage over complex problems.

Choosing identifiers is only the surface of mathematical language. Deeper choices involve distinct frameworks, each with its own vocabulary and internal logic, covering overlapping mathematical ground. A familiar example is geometric algebra itself, long advocated by Hestenes as a unified language for mathematics and physics. Where conventional treatments combine separate tools for three-dimensional cross products, complex numbers, quaternions and spatial reflections, a graded geometric algebra places directions, planes, volumes and rotations inside one algebraic family under a single product structure.

Including multilinear maps in the algebra extends this programme of unification [[chapter](frameworks.md)] to subjects such as tensor algebra and the calculus of differential forms.

In principle, any finite calculation written in a graded algebra can be recast into coordinate arrays, matrices and separate special-purpose rules. In practice, moving from disconnected tools into one graded algebra changes how short a formulation is, whether expressions generalize across dimensions, and whether reflections stay free of manual sign rules.

## Examples of language design

Beyond geometric algebra, this work explores a variety of aspects of language design, spanning both algebraic primitives and the idioms adopted within them. A few examples illustrate how such design choices take shape.

Linear and multilinear maps can be built by partial application of geometric-algebra products over multivectors of any grade. These maps, or extensors [[chapter](multiple_lenses.md)], belong to the same algebra as the objects they act on. The same algebraic pullback, for example, carries pixel uncertainty into the scene in planar multi-view camera alignment [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)] and constructs the curved spacetime metric in nonlinear gravitational waves [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)].

Distinctions made independently in different subjects can often be traced back to the geometry they share. Quantities that move with a space, for instance, pair with quantities that measure or act on them. This complementarity [[chapter](complementarity.md)] recurs across settings such as surface normals [[notebook](../examples/orientation/normals/normals.ipynb)], premetric electromagnetism [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)] and symplectic state spaces [[chapter](thermodynamics.md)]. The algebra distinguishes intrinsic and extrinsic orientation [[chapter](orientation.md)] on the elements themselves, so one regressive product [[chapter](regressive_product.md)] pairs complementary quantities in any dimension while preserving the reading under reflection.

Physical laws can be formulated in directly computable algebraic terms, giving finite realizations equal standing alongside continuum models. Examples in this collection include discrete differential geometric algebra [[chapter](ddga.md)] and discrete geometric waves [[chapter](discrete_geometric_waves.md)], where exact conservation laws and discrete invariants hold directly inside the finite model. A few lines of the same algebraic language then express a complete, structure-preserving, runnable physical model end to end.

## Seeing the whole

Wigner's phrase "the unreasonable effectiveness of mathematics" frames the fit between mathematics and the physical world as a surprise. From a Quinean perspective, that effectiveness is a design goal rather than an accident. Algebraic primitives, geometric structure, physical laws and empirical observations sit inside one connected web rather than behind separate boundaries. A mathematical language serves to compress, organize and help navigate that web with a compact shared vocabulary, so choices of representation and the models they express constrain one another as one interlocking whole.

In this work, that stance means holding a wide range of applications in view at the same time. One shared set of primitives is tested across domains ordinarily served by unrelated formalisms and software stacks, including three-dimensional graphics, rigid-body mechanics, general relativity and quantum mechanics. Changing one core convention affects both the rest of the language and the models built on it, so conventions are shaped with the full picture in view rather than adjusted one symbol or one specialty at a time.

That feedback runs between layers as well as across domains. Considered as pure algebra alone, an unoriented geometric algebra is already self-consistent and gives little reason to distinguish intrinsic from extrinsic orientation [[chapter](orientation.md)]. That distinction surfaces only once geometry and physics enter, through what a mirror does to a line and why a reflected spinning body keeps positive kinetic energy.

Many basic conventions in geometric algebra also have several viable definitions when viewed in isolation, including the regressive product [[chapter](regressive_product.md)] and duality. Inside three-dimensional Euclidean or projective geometry alone, several combinations work well, and choosing among them often comes down to local arguments, taste or historical precedent. Requiring the same set of conventions to work uniformly across Euclidean, projective and spacetime algebras simultaneously narrows that leeway sharply, because a choice that fits smoothly in one algebra introduces quirks, special cases or extra sign rules in another. The wide span of runnable examples across these documents is therefore intended to shape and test the language, using how cleanly the full combination plays out across domains and applications as the main yardstick.

## Conclusion

This work treats the language of mathematical physics as an active design problem shaped across domains and kept inseparable from executable code. The specific constructs developed here are one concrete realization along these directions; even if particular technical choices or implementations are later improved or replaced, that aim stays the same.

To test whether these choices hold together on their own, the documents and examples in this collection are written in this language throughout, allowing inherited conventions to give way where they conflict with cross-domain consistency. Established formulations from other fields, such as linear algebra, tensor calculus, exterior forms and classical mechanics, appear in brief closing parallels or in dedicated comparisons of frameworks [[chapter](frameworks.md)], extensors and tensors [[chapter](extensors_and_tensors.md)] and common practice [[chapter](common_practice.md)], connecting the results back to other dialects without mixing incompatible conventions inside the main text. Whether they hold up is left to the examples [[notebooks](../examples/README.md)], the simulations and the technical documents that test them.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): multilinear maps between multivector spaces as partial products, geometric objects and linear algebra inside the algebra.
- [Why orientation](orientation.md): intrinsic and extrinsic orientation motivated by reflections and physical observables.
- [The regressive product](regressive_product.md): the metric-free regressive product across orientations, covering geometric joins, scalar evaluations, partial contractions and linear maps.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing, contrasted with the matrix transpose, metric adjoint and Hermitian adjoint.
- [Representations](representations.md): choosing the ambient space, grade and orientation of a physical quantity, and distinguishing recoverable encodings from permanent loss under model extensions.
- [Complementarity](complementarity.md): one metric-free regressive pairing across dimensions, mirrors, linear maps and physical domains.
- [Extensors and tensors](extensors_and_tensors.md): how extensors and tensors organize multilinear algebra differently in finite dimensions, worked out on rigid-body inertia and a mechanical hinge.
- [Fields and field maps](fields.md): arrays of additive extensors summed over site axes, promoting combinatorial topologies into geometric operators.
- [Geometric linear algebra](geometric_linear_algebra.md): typed solving, least squares, spectral decompositions, singular values and traces across grades, orientations and coupled site axes.
- [Discrete differential geometric algebra](ddga.md): discrete calculus and physics on simplicial topologies built from the simplex gradient across grades and arities.
- [Discrete geometric waves](discrete_geometric_waves.md): explicit staggered symplectic leapfrog stepping for first-order wave equations of any grade and dimension, with edge rotors and compact mass directions.
- [Extensors and common practice](common_practice.md): recurring practical differences between conventional applied formulations and their extensor counterparts, grouped by domain.
- [Algebraic unification](frameworks.md): how extending geometric algebra with multilinear maps unifies general mathematical frameworks and specialized languages.
- [Examples index](../examples/README.md): runnable notebooks and simulations paired directly with the code that computes them.
