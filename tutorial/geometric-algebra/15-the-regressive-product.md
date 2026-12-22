# 15. The regressive product

Two elements of complementary grades can span the volume together, and their regressive product reads how much of the unit volume they fill. In numga it is written `&`:

```python
direction = x.dual()
x & direction
```

```text
1
```

```python
x & y.dual()
```

```text
0
```

Because the grades add to the algebra's dimension, the result is a scalar: an extrinsic vector defines a linear measurement on intrinsic antivectors. That scalar is zero whenever the two elements fail to span the volume together, as when the direction `y.dual()` (`zx`) lies in the plane `x` and shares the factor `x`.

For general grades, the regressive product takes the outer product of the [right volume complements](14-duality.md) $C$ and applies the inverse complement to the result:

$$A \vee B = C^{-1}\big(C(A) \wedge C(B)\big)$$

In the positive Euclidean signature of this tutorial, `.dual()` agrees with that complement. For $xy$ and $yz$:

```python
((x ^ y).dual() ^ (y ^ z).dual()).dual_inverse()
```

```text
y
```

The same product written directly:

```python
(x ^ y) & (y ^ z)
```

```text
y
```

The regressive product of $xy$ and $yz$ gives $y$, the basis vector the two planes share (with intrinsic orientation). For the bivectors $a \wedge b$ and $b \wedge d$:

```python
a = 1 * x + 2 * y + 3 * z
b = 4 * x + 5 * y + 6 * z
d = 7 * x + 8 * y + 10 * z
(a ^ b) & (b ^ d)
```

```text
-12 x - 15 y - 18 z
```

The result is $-3 b$, scaling the shared direction $b$ by the same signed volume $-3$ found in $a \wedge b \wedge d = -3\, xyz$ in [the outer product](10-the-outer-product.md). On the unit basis triple $x, y, z$, whose signed volume is $1$, $(x \wedge y) \vee (y \wedge z)$ gives $1\, y$. In general, $(a \wedge b) \vee (b \wedge d)$ scales the shared direction $b$ by the signed volume of $a \wedge b \wedge d$, so it vanishes when $a$, $b$ and $d$ are coplanar.

Because the volume complement uses neither lengths nor an inverse metric, `&` keeps the same definition in spacetime and projective algebras alike. A metric dual can differ from the volume complement by signs, so the formula using `.dual()` above relies on the positive Euclidean signature.

Example: [a pose from a point, a line and a plane](../../examples/geometry/three_point_pose/three_point_pose.ipynb), where the joins of three marker points into a line and a plane recover a rigid motion.

---

Previous: [14. Duality](14-duality.md) · [Contents](00-introduction.md) · Next: [16. Reflections and rotations](16-reflections-and-rotations.md)
