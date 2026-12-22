# 2. The geometric product of vectors

The scalar product and the geometric product agree on the square of a vector. Both give its squared length, so every unit vector squares to one.

For two perpendicular unit vectors $x$ and $y$, the sum $x+y$ points halfway between them and has length $\sqrt{2}$ by Pythagoras. Rotating the axes through $45^\circ$ in their plane takes $x$ to the unit vector

$$u = \frac{x+y}{\sqrt{2}}$$

The choice of axes is arbitrary, so $u$ must square to one just as $x$ and $y$ do. Expanding its square gives

$$1 = u^2 = \frac{x^2 + xy + yx + y^2}{2} = 1 + \frac{xy + yx}{2}$$

It follows that $xy + yx = 0$, or equivalently $yx = -xy$. The argument works for any pair of perpendicular unit vectors. Exchanging them reverses the sign of their product, a property called *anticommutativity*.

The scalar product makes one further assumption. Exchanging the vectors leaves their product unchanged. For perpendicular vectors, $xy$ and $yx$ must then be both equal and opposite, so each is zero.

The geometric product requires only that the two orders cancel for perpendicular vectors. For distinct basis vectors $e_i$ and $e_j$ the difference between the rules is

$$\begin{aligned} \text{scalar product:} \quad & e_i e_i = 1, \qquad & e_i e_j &= e_j e_i = 0 \\ \text{geometric product:} \quad & e_i e_i = 1, \qquad & e_i e_j &+ e_j e_i = 0 \end{aligned}$$

Geometric multiplication is associative, so $x(xy) = (xx)y = y$. Multiplying by $x$ again undoes the first product and recovers $y$, which in particular means $xy$ cannot be zero. Because every vector squares to a scalar, repeated directions simplify instead of piling up endlessly. With associativity and each vector squaring to its squared length, the geometric product imposes no further rule. The scalar product keeps only a symmetric pairing on two vectors and drops the off-diagonal terms.

In three dimensions, multiplying two vectors term by term gives nine terms. The three on the diagonal give the scalar product.

$$a = a_1 x + a_2 y + a_3 z, \qquad b = b_1 x + b_2 y + b_3 z$$

|           | $b_1 x$           | $b_2 y$           | $b_3 z$           |
| --------- | ----------------- | ----------------- | ----------------- |
| $a_1 x$   | $a_1 b_1$         | $a_1 b_2\, x y$   | $a_1 b_3\, x z$   |
| $a_2 y$   | $a_2 b_1\, y x$   | $a_2 b_2$         | $a_2 b_3\, y z$   |
| $a_3 z$   | $a_3 b_1\, z x$   | $a_3 b_2\, z y$   | $a_3 b_3$         |

The multiplication table for the geometric product retains the products of different basis vectors in both orders.

|       | $x$    | $y$    | $z$    |
| ----- | ------ | ------ | ------ |
| $x$   | 1      | $xy$   | $xz$   |
| $y$   | $yx$   | 1      | $yz$   |
| $z$   | $zx$   | $zy$   | 1      |

Each product off the diagonal is the negative of its mirror across the diagonal. For example, $yx = -xy$, so $a_1 b_2\,xy$ and $a_2 b_1\,yx$ combine into $(a_1 b_2 - a_2 b_1)\,xy$. The six terms pair up into three.

$$a b = (a_1 b_1 + a_2 b_2 + a_3 b_3) + (a_1 b_2 - a_2 b_1)\, xy + (a_1 b_3 - a_3 b_1)\, xz + (a_2 b_3 - a_3 b_2)\, yz$$

The products $xy$, $xz$ and $yz$ are neither numbers nor vectors; they are the basis *bivectors*. The geometric product of two vectors in three dimensions has four numerical coefficients, one for the scalar and one for each basis bivector.

For example, numga uses the multiplication table to compute the four coefficients from the coordinates of two vectors.

$$a = x + 2 y + 3 z, \qquad b = 4 x + 5 y + 6 z$$

```python
a = 1 * x + 2 * y + 3 * z
b = 4 * x + 5 * y + 6 * z
a * b
```

```text
32 - 3 xy - 6 xz - 3 yz
```

Example: [two mirrors](../../examples/math/reflections/kaleidoscope.ipynb), where the product of two mirror vectors is a rotor that turns by twice the angle between the mirrors.

---

Previous: [1. The scalar product of vectors](01-the-scalar-product.md) · [Contents](00-introduction.md) · Next: [3. The scalar product within the geometric product](03-the-scalar-product-within-the-geometric-product.md)
