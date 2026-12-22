# 16. Reflections and rotations

Two surface normals that point the same way can point in opposite directions after a reflection, whereas a rotation keeps them together.

<p align="center"><a href="../../examples/orientation/normals/normals.ipynb"><img src="../../plots/normal_orientation.png" alt="A vertical mirror preserves the upper side of a horizontal triangle and reverses the winding of its corners as seen from above" width="603" /></a></p>

The teal arrow marks the upper side of a horizontal triangle. When the fingers of a right hand curl around the triangle in the order of its corners, the thumb points along the orange arrow. In a vertical mirror the upper side stays uppermost, while the order of the corners reverses as seen from above.

A choice of side orients a plane [extrinsically](../../articles/orientation.md#orientation), while a winding around a triangle in the plane orients it intrinsically. In this algebra the basis vectors `x` and `y` are extrinsic, so the outer product $x \wedge y$ of two edges drawn from the same corner is an extrinsic bivector recording their order. Taking its [dual](14-duality.md) replaces that bivector with the orange normal along $z$ and flips its orientation to intrinsic, so the normal carries the orientation of the winding rather than the chosen side.

```python
side = z
winding = (x ^ y).dual()
```

## Reflection in a plane

A reflection exchanges the two sides of a mirror and fixes every point on it. In the vertical mirror in the picture, the winding reverses while the upper side stays uppermost. In a horizontal mirror lying in the plane of the triangle, all three corners stay in place. The winding then stays the same, while the normal marking the upper side points down.

For a mirror through the origin with unit normal $m$, multiplying a vector $a$ on both sides by $m$ gives the *sandwich product* $m a m$. In the horizontal mirror $m = z$, the sandwich gives $z z z = z$ because $z^2 = 1$. This preserves the winding, while exchanging the sides requires the opposite sign, $-z z z = -z$.

The vertical mirror has unit normal $m = x$. Since $x$ and $z$ are perpendicular they [anticommute](02-the-geometric-product.md), giving $x z x = -z x x = -z$. In both mirrors the sandwich gives the reflected winding normal and its negative gives the normal marking the reflected side.

| Mirror | Chosen side $-m a m$ | Winding $m a m$ |
| --- | --- | --- |
| Horizontal, $m = z$ | $-z$ | $z$ |
| Vertical, $m = x$ | $z$ | $-z$ |

For any mirror, its unit normal $m$ and two perpendicular unit vectors in the mirror form a basis. The first calculation uses only $m^2 = 1$, and the second applies to either of the other two basis vectors. Since both formulas are linear in $a$, they hold for any vector at any angle to the mirror.

In numga, `side` and `winding` have the same coefficients, so the bare product `z * a * z` treats them identically. Their types record their different orientations, so `m >> a` applies the sign each orientation needs (`-m * a * m` for extrinsic vectors, `m * a * m` for intrinsic normals). For example, the horizontal mirror reverses only the normal marking the chosen side.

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

A direct check comes from reflecting the triangle first and reconstructing its winding. The vertical mirror reverses the edge $x$ and leaves $y$ fixed. Their outer product is $(-x) \wedge y$, whose dual is $-z$. Reflecting the winding normal directly gives the same result.

The reflection of a bivector follows from the product of two reflected edge vectors $a$ and $b$.

$$(-m a m)(-m b m) = m a m^2 b m = m (a b) m$$

The two minus signs cancel and the adjacent copies of $m$ multiply to one. Taking the bivector part gives $m (a \wedge b) m$ for the reflected bivector.

Each further vector in an outer product contributes one more minus sign. For an extrinsic element the sandwich therefore takes a minus sign at odd grades. An [intrinsic element](../../articles/orientation.md#an-orientation-aware-reflection) contributes one additional minus sign. For the winding normal that sign cancels the grade-one sign, giving $m a m$.

## Rotation about a line

A second reflection brings the two normals back together. Each sign due to grade or orientation occurs twice and cancels. For an extrinsic normal, reflecting first in a mirror with unit normal $m$ and then in one with unit normal $n$ gives $-n(-m a m)n = n(m a m)n$, matching the intrinsic winding normal directly.

$$n(m a m)n = (n m)\,a\,(m n)$$

The product $R = n m$ is a *rotor*, a scalar plus a bivector in the [algebra of scalars and bivectors](05-the-algebra-of-scalars-and-bivectors.md). Since both unit normals square to one, its [reverse](12-the-reverse.md) $m n$ is also its [inverse](13-inverses.md), so the rotation of $a$ is $R a R^{-1}$.

For example, normalizing $z + x$ gives the unit normal of a second mirror meeting the horizontal mirror at $45^\circ$. After the first reflection the side normal points along $-z$ and the winding normal along $z$. The second reflection sends both to $x$.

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

Together the two reflections turn both normals through $90^\circ$ from the first mirror normal `z` toward the second mirror normal `tilted`. More generally, reflecting first in $m$ and then in $n$ builds the rotor $R = n m$, which turns from $m$ toward $n$ through twice the angle between the two mirrors ([two mirrors](../../examples/math/reflections/kaleidoscope.ipynb)). Every point on their intersection stays fixed under both reflections, so that line is the axis of rotation.

---

Previous: [15. The regressive product](15-the-regressive-product.md) · [Contents](00-introduction.md) · Next: [17. Signature](17-signature.md)
