# 16. Reflections and rotations

Two surface normals that point the same way can point in opposite directions after a reflection, whereas a rotation keeps them together.

<p align="center"><a href="../../../examples/orientation/normals/normals.ipynb"><img src="../../../plots/normal_orientation.png" alt="A vertical mirror preserves the upper side of a horizontal triangle and reverses the winding of its corners as seen from above" width="603" /></a></p>

The teal normal marks the upper side of a horizontal plane, and the orange normal records the order of the corners of a triangle in that plane by a right-hand rule. In a vertical mirror the upper side stays uppermost, whereas the winding of the triangle reverses as seen from above.

Choosing a side orients a plane [extrinsically](../../../articles/orientation.md#orientation), while choosing a winding orients it intrinsically. For a triangle with edges $x$ and $y$ issuing from one corner, taking the [dual](14-duality.md) of the bivector $x \wedge y$ gives the normal for that winding and flips its orientation to intrinsic. Both normals therefore point along $z$, with opposite orientations recorded in their types.

```python
side = z
winding = (x ^ y).dual()
```

## Reflection in a plane

A reflection in a mirror through the origin with unit normal $m$ is determined by two extreme positions. In the vertical mirror in the picture, $m = x$ is perpendicular to the triangle's normal $z$, so the upper side stays fixed while the winding reverses. In a horizontal mirror lying in the plane of the triangle itself, $m = z$ fixes every corner and keeps the winding unchanged. The two sides of the mirror exchange places, so the normal marking the upper side points down.

The geometric product supplies both behaviours through the *sandwich product* $m a m$. When $a$ coincides with $m$, $m m m = m$ because $m^2 = 1$. When $a$ is perpendicular to $m$, the two vectors [anticommute](02-the-geometric-product.md), so $m a m = -a m m = -a$.

Every vector splits into a component along $m$ and a component in the mirror plane. Because $m a m$ preserves the first component and reverses the second, it gives the reflection of the winding normal in every direction. Negating it to $-m a m$ reverses only the component perpendicular to the mirror, giving the reflection of a chosen side or an edge vector.

| Mirror | Chosen side $-m a m$ | Winding $m a m$ |
| --- | --- | --- |
| Horizontal, $m = z$ | $-z$ | $z$ |
| Vertical, $m = x$ | $z$ | $-z$ |

In numga, `m >> a` applies the appropriate sign from the orientation of `a`, reflecting `a` in the mirror with unit normal `m`. For example, a horizontal mirror sends the two normals in opposite directions.

```python
z >> side
```

```text
-z
```

```python
z >> winding
```

```text
z
```

Reflecting the edges of the triangle and then computing the winding normal must agree with reflecting the winding normal directly. In the vertical mirror with normal $x$, the formula $-m a m$ reverses the edge $x$ and leaves $y$ fixed. Their outer product therefore becomes $-x \wedge y$, whose dual is $-z$, matching the picture.

The same sign rule extends to higher grades when vectors are multiplied. Multiplying two reflected extrinsic vectors gives

$$(-m a m)(-m b m) = m a m^2 b m = m (a b) m$$

The two minus signs and the two adjacent copies of $m$ both cancel, and the same cancellation holds for the bivector part $a \wedge b$. More generally, each extrinsic vector in an outer product contributes one minus sign, so only odd grades carry a minus sign. Intrinsic orientation contributes one additional minus sign, which for an intrinsic vector cancels the sign from grade one and recovers $m a m$ ([the reflection rules](../../../articles/orientation.md#reflections-in-geometric-algebra)).

## Rotation about a line

Two successive reflections apply the signs for grade and orientation twice, so both signs cancel. Reflecting first in a mirror with unit normal $m$ and then in one with unit normal $n$ therefore gives the same sandwich for either orientation.

$$n(m a m)n = (n m)\,a\,(m n)$$

The product $R = n m$ is a *rotor*. Since both unit normals square to one, its [reverse](12-the-reverse.md) $m n$ is also its [inverse](13-inverses.md), so the rotation of $a$ is $R a R^{-1}$.

For example, normalizing $z + x$ gives the unit normal of a second mirror meeting the horizontal mirror $z$ at $45^\circ$.

```python
tilted = (z + x).normalized()
rotor = tilted * z
rotor >> side
```

```text
x
```

```python
rotor >> winding
```

```text
x
```

Both normals turn together from $z$ to $x$ through $90^\circ$. More generally, [two intersecting mirrors](../../../examples/math/reflections/kaleidoscope.ipynb) produce a rotation through twice the angle between them. Every point on their intersection stays fixed under both reflections, so that line is the axis of rotation.

---

Previous: [15. The regressive product](15-the-regressive-product.md) · [Contents](00-introduction.md) · Next: [17. Signature](17-signature.md)
