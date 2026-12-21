# 10. The adjugate

The inner product is not the only way to pair two elements into a scalar. In three dimensions, an antivector is an intrinsically oriented grade-two element spanned by `yz`, `zx` and `xy`, representing a direction along a line or a complement of a plane. The regressive product `c & p` of an extrinsic vector `c` with an antivector `p` returns a scalar measuring how `p` crosses the plane `c`, vanishing precisely when `p` lies in `c`.

The regressive product of Vectors with Antivectors pairs `x`, `y` and `z` directly with their complementary blades `yz`, `zx` and `xy`, without using the inner product.

```python
pairing = Vector & Antivector
pairing
```

```text
1  yz  zx  xy
x   1   0   0
y   0   1   0
z   0   0   1
```

Now suppose a linear map `A` sends input antivectors to output antivectors, and ask which inputs `v` land in a chosen output plane `c`. Those inputs satisfy `c & A(v) == 0`. More generally, `c & A` is a scalar-valued linear measurement on the input space, pairing each mapped output against `c`.

For example, the rank-one map `A = p * (b & Antivector)` collapses all of space onto the single line `p = a.dual()`, scaling `p` by `b & v`. Measuring its output against a plane `c` multiplies that scalar measurement by `c & p`:

```python
a = 1 * x + 2 * y + 3 * z
b = 4 * x + 5 * y + 6 * z
c = 7 * x + 8 * y + 10 * z
p = a.dual()
A = p * (b & Antivector)
c & A
```

```text
    yz   zx   xy
1  212  265  318
```

Because `pairing` associates each vector uniquely with its scalar measurement on antivectors, solving `pairing` against `c & A` finds the single input plane `input_vector` that gives the exact same scalar pairing on every input `v`. Here `c & p` is `53`, so `input_vector` is `53 * b`:

```python
input_vector = pairing.solve(c & A)
input_vector - (c & p) * b
```

```text
  x  y  z
  0  0  0
```

Solving against `Vector & A` carries out this pullback for every output plane at once, producing the adjugate of `A`:

```python
adjugate = pairing.solve(Vector & A)
adjugate
```

```text
   x   y   z
x  4   8  12
y  5  10  15
z  6  12  18
```

```python
adjugate - A.adjugate()
```

```text
   x  y  z
x  0  0  0
y  0  0  0
z  0  0  0
```

The construction gives `adjugate(c) & v == c & A(v)` for every input antivector `v` and every output plane `c`. In particular, `c & A(v) == 0` holds if and only if `adjugate(c) & v == 0`: an incidence condition on outputs pulls straight back to an incidence condition on inputs.

Compare this with [the adjoint](09-the-adjoint.md). Both constructions solve through a scalar pairing rather than inverting `A`, so singularity of `A` obstructs neither: here `A` has rank one yet its adjugate exists everywhere. The two constructions differ in their dependence on a metric. A degenerate metric makes `Vector | Vector` non-invertible, breaking both the existence and the uniqueness of the adjoint. By contrast, `Vector & Antivector` pairs every basis blade with its complement independently of the metric, so it stays invertible even when basis vectors square to zero.

For any input and output grades, the adjugate runs from complements of outputs to complements of inputs, with each pairing read extrinsic first, as `c & v` is.

In the notation of projective geometric algebra, which writes the regressive product as $\vee$, the identity reads as $\operatorname{adj} A(c) \vee v = c \vee A(v)$.

In matrix notation, with antivectors in the basis $yz$, $zx$, $xy$ and vectors in the paired basis $x$, $y$, $z$, the coefficients of `A.adjugate()` read as the transpose $A^T$. This complementary-pairing adjugate is distinct from the classical matrix adjugate, the transpose of the cofactor matrix equal to $\det(A)\,A^{-1}$ when $A$ is invertible. For the rank-one map `A` of this example, every $2 \times 2$ minor vanishes so the classical matrix adjugate is zero, whereas `A.adjugate()` is the nonzero transpose $A^T$. The relation between `A.adjugate()`, the cofactor matrix and the determinant appears in [outermorphisms and the determinant](outermorphisms-and-the-determinant.md).

Examples: [multi-view reconstruction](../../examples/estimation/multiview/multiview_reconstruction.ipynb), where a camera's adjugate carries a pixel's disc of uncertainty back into a cone of sight; and [crystal diffraction](../../examples/optics/crystal_diffraction/crystal_diffraction.ipynb), where solving through a deformation's adjugate carries wavevectors forward while preserving their phases on the moving atoms.

---

Previous: [9. The adjoint](09-the-adjoint.md) · [Contents](00-introduction.md) · Next: [11. Eigenvalues and singular values](11-eigenvalues-and-singular-values.md)
