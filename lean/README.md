# Lean proofs

This collection gives formal proofs of selected results in geometric algebra and mathematical physics. Each file opens with a short explanation of the mathematics.

| Proof file | Selected results | Related reading |
| --- | --- | --- |
| [Products of vectors](VectorProducts.lean) | [Prescribed squares](VectorProducts.lean#L85-L99), [the two orders](VectorProducts.lean#L117-L136), [the extra assumption of symmetry](VectorProducts.lean#L138-L148), [strict inclusion](VectorProducts.lean#L190-L212) | [The geometric product of vectors](../tutorial/geometric-algebra/02-the-geometric-product.md), [recovering the scalar product](../tutorial/geometric-algebra/03-the-scalar-product-within-the-geometric-product.md) |
| [Extensor completeness](Completeness.lean) | [Coefficient extraction](Completeness.lean#L173-L177), [reconstruction](Completeness.lean#L229-L259) | [Extensors through multiple lenses](../articles/multiple_lenses.md#3-the-mathematical-lens) |
| [Mixed grades](MixedGrades.lean) | [Scalar projection](MixedGrades.lean#L108-L138) | [Extensors and tensors](../articles/extensors_and_tensors.md#appendix-mixed-grade-coefficient-extraction) |
| [Model equivalence](Models.lean) | [Blade equivalence](Models.lean#L369-L387), [associativity of meet](Models.lean#L558-L573), [grade law](Models.lean#L637-L678), [volume pairing](Models.lean#L743-L749) | [The regressive product](../articles/regressive_product.md#the-outer-and-regressive-products) |
| [Orientation](Orientation.lean) | [Determinant factor](Orientation.lean#L201-L209), [reflection](Orientation.lean#L346-L358) | [Why orientation](../articles/orientation.md#the-unoriented-sandwich), [The regressive product](../articles/regressive_product.md#appendix-linear-transformations-and-the-determinant) |
| [Propagation uniqueness](Propagation.lean) | [Single-map uniqueness](Propagation.lean#L101-L124), [table uniqueness](Propagation.lean#L126-L157), [addition rules](Propagation.lean#L165-L192) | [Why orientation](../articles/orientation.md#orientation-across-products) |
| [Grade-involution sandwich](Sandwich.lean) | [Mirror sandwich](Sandwich.lean#L128-L154), [determinant](Sandwich.lean#L156-L186), [oriented reflection](Sandwich.lean#L218-L268) | [Why orientation](../articles/orientation.md#the-unoriented-sandwich) |
| [Equivariance](Equivariance.lean) | [Orientation propagation](Equivariance.lean#L112-L134), [thin lens](Equivariance.lean#L215-L223) | [Extensors through multiple lenses](../articles/multiple_lenses.md#2-the-geometric-lens) |
| [Determinant pairing](DeterminantPairing.lean) | [Partial pairing](DeterminantPairing.lean#L416-L426), [determinant](DeterminantPairing.lean#L428-L442), [subsimplex selection](DeterminantPairing.lean#L446-L468), [normalized facets](DeterminantPairing.lean#L508-L519) | [The regressive product](../articles/regressive_product.md#partial-pairing-and-the-determinant), [edge measurements](../articles/regressive_product.md#edge-measurements), [higher-degree subsimplex gradients](../articles/ddga.md#higher-degrees) |
| [Adjugates](Adjugate.lean) | [Uniqueness](Adjugate.lean#L98-L103), [composition](Adjugate.lean#L105-L113), [involution](Adjugate.lean#L126-L132) | [The adjugate](../articles/adjugate.md#definition-and-algebraic-properties) |
| [Cofactor and coordinate matrices](Cofactor.lean) | [Matrix transpose](Cofactor.lean#L101-L109), [outermorphism Cramer](Cofactor.lean#L155-L164), [classical adjugate](Cofactor.lean#L228-L259) | [The adjugate](../articles/adjugate.md#coordinate-matrices) |
| [Tensor outputs](TensorOutputs.lean) | [Naturality](TensorOutputs.lean#L131-L135), [output transfer](TensorOutputs.lean#L186-L204), [scalar and iterated forms](TensorOutputs.lean#L206-L239) | [Extensors and tensors](../articles/extensors_and_tensors.md#appendix-single-output-maps-and-finite-dimensional-duality) |
| [Simplex geometry](Simplex.lean) | [Metric from edge lengths](Simplex.lean#L216-L230) | [Discrete differential geometric algebra](../articles/ddga.md#appendix-the-metric-of-a-simplex) |
| [Transport](Transport.lean) | [Reciprocity](Transport.lean#L105-L127), [power](Transport.lean#L150-L160), [dissipation](Transport.lean#L172-L195), [counterexample](Transport.lean#L206-L217) | [Geometry and quantities](../articles/thermodynamics.md#transport) |
| [Leapfrog invariants](Leapfrog.lean) | [Conserved invariant](Leapfrog.lean#L177-L190), [presymplectic pairing](Leapfrog.lean#L228-L256), [sign on oscillating modes](Leapfrog.lean#L286-L362), [subspace nondegeneracy](Leapfrog.lean#L374-L400) | [Discrete geometric waves](../articles/discrete_geometric_waves.md#appendix-the-conserved-quadratic-quantity), [symplectic pairing](../articles/discrete_geometric_waves.md#appendix-symplectic-pairing), [stability](../articles/discrete_geometric_waves.md#appendix-stability) |
| [Discrete Gauss's law](Gauss.lean) | [Transpose zero inflow](Gauss.lean#L155-L165), [continuity and charge](Gauss.lean#L249-L273), [coupled Gauss](Gauss.lean#L299-L345), [neutralizing background](Gauss.lean#L384-L391) | [Discrete geometric waves](../articles/discrete_geometric_waves.md#appendix-variational-edge-current-and-discrete-gausss-law), [Matter waves and gauge fields](../articles/matter_waves_and_gauge_fields.md#preserving-conservation-in-discrete-evolution) |

Some proofs use blade coordinates and others use Mathlib’s exterior algebra. [Model equivalence](Models.lean) establishes the linear isomorphism between the two representations and shows that it preserves the outer product, the regressive product, and the volume pairing.

## Checking the proofs

The [toolchain](lean-toolchain) and [Lake project](lakefile.toml) specify Lean and Mathlib 4.19.0, pinned by [lake-manifest.json](lake-manifest.json). From this directory, run

```sh
lake exe cache get
lake build
```

The build checks all the files in the table, treats warnings as errors, and verifies through `#guard_msgs in #print axioms` that the main results depend only on standard Lean axioms.
