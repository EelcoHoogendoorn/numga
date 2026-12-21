# 9. The adjoint

The inner product of `b` with Vectors gives a scalar measurement. The dyad `a * (b | Vector)` scales a fixed vector `a` by that measurement.

Taking the inner product of `c` with the output multiplies that measurement by `c | a`. By linearity, taking the inner product of `(c | a) * b` with the input gives the same scalar.

```python
a = 1 * x + 2 * y + 3 * z
b = 4 * x + 5 * y + 6 * z
c = 7 * x + 8 * y + 10 * z
A = a * (b | Vector)
input_vector = (c | a) * b
(input_vector | Vector) - (c | A)
```

```text
   x  y  z
1  0  0  0
```

The two scalar-valued maps agree for every input. Each vector `c` on the output side has a corresponding vector on the input side that gives the same inner products. Adding dyads adds those corresponding vectors, so the construction extends to every linear map on vectors.

The inner product on pairs of vectors associates each vector with its scalar measurement. Solving `Vector | Vector` against `c | A` recovers the vector that gives this measurement on the input.

```python
(Vector | Vector).solve(c | A) - input_vector
```

```text
  x  y  z
  0  0  0
```

The adjoint of `A` maps each vector in its output space to the corresponding vector in its input space:

```python
adjoint = (Vector | Vector).solve(Vector | A)
adjoint - A.adjoint()
```

```text
   x  y  z
x  0  0  0
y  0  0  0
z  0  0  0
```

The construction gives `adjoint(c) | v == c | A(v)` for every input vector `v` and every vector `c` in the output space.

The dyad `A` collapses all of space onto a single line, yet its adjoint exists because the solve uses the inner product. A rotation keeps inner products unchanged, so the adjoint of a rotation is its inverse.

In spacetime a nonzero vector can have zero inner product with itself and still be determined by its inner products with other vectors. The solve fails if a nonzero vector has zero inner product with *every* vector. Some measurements then have no solution at all, and adding any multiple of that null vector to an existing solution leaves all inner products unchanged. Such a metric is *degenerate*. The [adjugate](10-the-adjugate.md) works even in that case.

In the notation of Hestenes and Sobczyk, which writes the adjoint with an overbar, the identity reads as $\bar{A}(c) \cdot v = c \cdot A(v)$.

In matrix notation, in orthonormal Euclidean coordinates, the adjoint has coefficients $A^T$, and the identity reads as $(A^T c) \cdot v = c \cdot (A v)$.

Example: [light past a rotating black hole](../../examples/relativity/kerr/kerr.ipynb), where `screen.adjoint()` pulls a ray's polarization axis back onto the observer's screen using the screen's metric.

---

Previous: [8. Moving maps](08-moving-maps.md) · [Contents](00-introduction.md) · Next: [10. The adjugate](10-the-adjugate.md)
