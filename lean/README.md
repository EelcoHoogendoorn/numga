# Lean proofs

This collection gives formal proofs of selected results in geometric algebra and mathematical physics. Each file opens with a short explanation of the mathematics.

| Proof file | Selected results | Related reading |
| --- | --- | --- |
| [Products of vectors](VectorProducts.lean) | [Prescribed squares](VectorProducts.lean#L85-L99), [the two orders](VectorProducts.lean#L117-L136), [the extra assumption of symmetry](VectorProducts.lean#L138-L148), [strict inclusion](VectorProducts.lean#L190-L212) | [The geometric product of vectors](../tutorial/geometric-algebra/02-the-geometric-product.md), [recovering the scalar product](../tutorial/geometric-algebra/03-the-scalar-product-within-the-geometric-product.md) |
| [Extensor completeness](Completeness.lean) | [Coefficient extraction](Completeness.lean#L173-L177), [reconstruction](Completeness.lean#L229-L259) | [Extensors through multiple lenses](../articles/multiple_lenses.md#3-the-mathematical-lens) |
| [Mixed grades](MixedGrades.lean) | [Scalar projection](MixedGrades.lean#L108-L138) | [Extensors and tensors](../articles/extensors_and_tensors.md#appendix-mixed-grade-coefficient-extraction) |
| [Orientation](Orientation.lean) | [Determinant factor](Orientation.lean#L201-L209), [reflection](Orientation.lean#L346-L358) | [Why orientation](../articles/orientation.md#the-unoriented-sandwich), [The regressive product](../articles/regressive_product.md#appendix-linear-transformations-and-the-determinant) |
| [Equivariance](Equivariance.lean) | [Orientation propagation](Equivariance.lean#L112-L134), [thin lens](Equivariance.lean#L215-L223) | [Extensors through multiple lenses](../articles/multiple_lenses.md#2-the-geometric-lens) |
| [Adjugates](Adjugate.lean) | [Uniqueness](Adjugate.lean#L95-L100), [composition](Adjugate.lean#L102-L110), [involution](Adjugate.lean#L123-L129) | [The adjugate](../articles/adjugate.md#definition-and-algebraic-properties) |
| [Simplex geometry](Simplex.lean) | [Metric from edge lengths](Simplex.lean#L216-L230) | [Discrete differential geometric algebra](../articles/ddga.md#appendix-the-metric-of-a-simplex) |
| [Transport](Transport.lean) | [Reciprocity](Transport.lean#L105-L127), [power](Transport.lean#L150-L160), [dissipation](Transport.lean#L172-L195), [counterexample](Transport.lean#L206-L217) | [Geometry and quantities](../articles/thermodynamics.md#transport) |

Some proofs use blade coordinates and others use Mathlib’s exterior algebra. The equivalence of these two representations remains to be formalized.

## Checking the proofs

The [toolchain](lean-toolchain) and [Lake project](lakefile.toml) specify Lean and Mathlib 4.19.0, pinned by [lake-manifest.json](lake-manifest.json). From this directory, run

```sh
lake exe cache get
lake build
```

The build checks all the files in the table, treats warnings as errors, and verifies through `#guard_msgs in #print axioms` that the main results depend only on standard Lean axioms.
