# Lean proofs

This collection gives formal proofs of selected results in geometric algebra and mathematical physics. Each file opens with a short explanation of the mathematics.

| Proof file | Selected results | Related reading |
| --- | --- | --- |
| [Products of vectors](VectorProducts.lean) | [The two orders](VectorProducts.lean#L41-L58), [the extra assumption of symmetry](VectorProducts.lean#L60-L68), [strict inclusion](VectorProducts.lean#L94-L111) | [The geometric product of vectors](../docs/tutorial/geometric-algebra/02-the-geometric-product.md), [recovering the scalar product](../docs/tutorial/geometric-algebra/03-the-scalar-product-within-the-geometric-product.md) |
| [Extensor completeness](Completeness.lean) | [Coefficient extraction](Completeness.lean#L121-L123), [reconstruction](Completeness.lean#L163-L189) | [Extensors through multiple lenses](../articles/multiple_lenses.md#3-the-mathematical-lens) |
| [Mixed grades](MixedGrades.lean) | [Scalar projection](MixedGrades.lean#L74-L95) | [Extensors and tensors](../articles/extensors_and_tensors.md#rewriting-between-extensors-and-tensors) |
| [Orientation](Orientation.lean) | [Determinant factor](Orientation.lean#L138-L143), [reflection](Orientation.lean#L220-L231) | [Why orientation](../articles/orientation.md#the-unoriented-sandwich), [The regressive product](../articles/regressive_product.md#complementary-grades-and-the-unit-volume) |
| [Equivariance](Equivariance.lean) | [Orientation bit](Equivariance.lean#L59-L86), [thin lens](Equivariance.lean#L142-L147) | [Extensors through multiple lenses](../articles/multiple_lenses.md#2-the-geometric-lens) |
| [Adjugates](Adjugate.lean) | [Uniqueness](Adjugate.lean#L52-L55), [composition](Adjugate.lean#L57-L63), [involution](Adjugate.lean#L71-L76) | [The adjugate](../articles/adjugate.md#definition-and-algebraic-properties) |
| [Simplex geometry](Simplex.lean) | [Metric from edge lengths](Simplex.lean#L140-L150) | [Discrete differential geometric algebra](../articles/ddga.md#waves-of-the-three-spheres-geometry) |
| [Transport](Transport.lean) | [Reciprocity](Transport.lean#L59-L65), [power](Transport.lean#L83-L90), [dissipation](Transport.lean#L96-L105), [counterexample](Transport.lean#L123-L132) | [Geometry and quantities](../articles/thermodynamics.md#transport) |

Some proofs use blade coordinates and others use Mathlib’s exterior algebra. The equivalence of these two representations remains to be formalized.

## Checking the proofs

The [toolchain](lean-toolchain) and [Lake project](lakefile.toml) specify Lean and Mathlib 4.19.0. From this directory, run

```sh
lake update
lake exe cache get
lake build
```

The build checks all the files in the table and treats warnings as errors. Each file prints the axioms used by its main results.
