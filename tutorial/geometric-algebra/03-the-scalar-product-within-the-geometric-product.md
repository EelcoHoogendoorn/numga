# 3. The scalar product within the geometric product

The scalar product of two vectors is the scalar part of their geometric product. Selecting it works much like taking the real part of a complex number.

For example, the geometric product of two vectors in numga has the following four coefficients.

```python
a = 1 * x + 2 * y + 3 * z
b = 4 * x + 5 * y + 6 * z
a * b
```

```text
32 - 3 xy - 6 xz - 3 yz
```

The scalar product is the $32$ in this result. Each of the remaining three coefficients multiplies a product of two basis vectors.

The number of basis vectors in a basis element is its *grade*. A scalar has grade 0, a vector grade 1 and a bivector grade 2.

Selecting grade 0 and computing the scalar product directly give the same number.

```python
(a * b).select_grade(0)
```

```text
32
```

```python
a.scalar_product(b)
```

```text
32
```

Selecting grade 2 gives the remaining part of the product.

```python
(a * b).select_grade(2)
```

```text
-3 xy - 6 xz - 3 yz
```

Each bivector coefficient is a signed area projected onto its coordinate plane. For instance, the $xy$ coefficient $1 \times 5 - 2 \times 4 = -3$ is the signed area of the parallelogram spanned by the projections of $a$ and $b$ onto the $xy$ plane, and reversing the order of the two edges flips its sign.

Exchanging $a$ and $b$ leaves the scalar part unchanged and reverses the sign of the bivector part. Averaging the two orders therefore recovers the scalar product in any basis ([Lean proof](../../lean/VectorProducts.lean)).

$$a \cdot b = \frac{ab + ba}{2}$$

Every calculation that uses the scalar product of vectors is still available in geometric algebra.

---

Previous: [2. The geometric product of vectors](02-the-geometric-product.md) · [Contents](00-introduction.md) · Next: [4. Products of bivectors](04-products-of-bivectors.md)
