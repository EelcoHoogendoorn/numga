# 1. The scalar product of vectors

The scalar product of a vector with a unit vector gives its component along that direction. Vectors that differ by any amount perpendicular to that direction give the same answer, so the perpendicular part is lost and the product cannot be undone.

In three dimensions, three mutually perpendicular unit vectors $x$, $y$ and $z$ form a basis. A vector $a$ has one coefficient along each of these directions.

$$a = a_1 x + a_2 y + a_3 z$$

Multiplication distributes over addition, and the numerical coefficients can be taken outside each product. Multiplying two vectors term by term therefore gives nine terms, one for each pair of basis vectors.

|           | $b_1 x$           | $b_2 y$           | $b_3 z$           |
| --------- | ----------------- | ----------------- | ----------------- |
| $a_1 x$   | $a_1 b_1\, x x$   | $a_1 b_2\, x y$   | $a_1 b_3\, x z$   |
| $a_2 y$   | $a_2 b_1\, y x$   | $a_2 b_2\, y y$   | $a_2 b_3\, y z$   |
| $a_3 z$   | $a_3 b_1\, z x$   | $a_3 b_2\, z y$   | $a_3 b_3\, z z$   |

The scalar product keeps only the diagonal of the grid.

$$a \cdot b = a_1 b_1 + a_2 b_2 + a_3 b_3$$

A vector multiplied by itself gives its squared length by Pythagoras, so each unit basis vector squares to one. For two perpendicular basis vectors the scalar product is zero.

$$e_i e_i = 1, \qquad e_i e_j = e_j e_i = 0 \quad \text{for } i \neq j$$

These rules give the multiplication table for the scalar product.

|       | $x$ | $y$ | $z$ |
| ----- | --- | --- | --- |
| $x$   | 1   | 0   | 0   |
| $y$   | 0   | 1   | 0   |
| $z$   | 0   | 0   | 1   |

For example, numga computes the scalar product of two vectors from their coefficients.

```python
a = 1 * x + 2 * y + 3 * z
b = 4 * x + 5 * y + 6 * z
a.scalar_product(b)
```

```text
32
```

---

Previous: [0. Introduction](00-introduction.md) · Next: [2. The geometric product of vectors](02-the-geometric-product.md)
