# 16. Reflections and rotations

Two surface normals that point the same way can point in opposite directions after a reflection. A rotation keeps them together.

<p align="center"><a href="../../../examples/orientation/normals/normals.ipynb"><img src="../../../plots/normal_orientation.png" alt="A vertical mirror preserves the upper side of a horizontal triangle and reverses the winding of its corners as seen from above" width="603" /></a></p>

The teal normal marks the upper side of a horizontal plane. The orange normal records the order of the corners of a triangle in that plane by a right-hand rule. In a vertical mirror the upper side stays uppermost, while the winding of the triangle reverses as seen from above.

Choosing a side orients a plane [extrinsically](../../../articles/orientation.md#orientation). Choosing a winding orients it intrinsically. For a triangle with edges $x$ and $y$ issuing from one corner, the [dual](14-duality.md) of $x \wedge y$ gives the normal for that order of the edges. Both normals point along $z$, with different orientations recorded in their types.

```python
side = z                         # [] Vector+
winding = (x ^ y).dual()         # [] Vector-
```

## Reflection in a plane

A mirror lying in the plane of the triangle fixes every corner, so the winding stays the same. Reflection exchanges the two sides of the mirror, so the normal marking the upper side now points down.

For a mirror through the origin with unit normal $m$, multiplying a vector $a$ on both sides by $m$ gives the *sandwich product* $m a m$. For the mirror's own normal, $m m m=m$ because $m^2=1$. The sandwich therefore preserves the winding, while exchanging the two sides requires $-m a m$.

In the vertical mirror in the picture, $m$ is perpendicular to $a$. Perpendicular vectors [anticommute](02-the-geometric-product.md), so $m a m=-a m m=-a$. The sandwich reverses the winding and its negative preserves the upper side.

| Mirror | Chosen side $-m a m$ | Winding $m a m$ |
| --- | --- | --- |
| Horizontal, $m=z$ | $-z$ | $z$ |
| Vertical, $m=x$ | $z$ | $-z$ |

Every vector splits into a component along the mirror normal and a component in the mirror plane. The sandwich preserves the first and reverses the second. For an extrinsic vector the minus sign in $-m a m$ therefore gives exactly the desired reflection, reversing only the component perpendicular to the mirror.

In numga, `m >> a` reflects `a` in the mirror with unit normal `m`. A horizontal mirror sends the two normals in opposite directions.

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

Reflecting the edges of a triangle and then computing the winding normal must give the same result as reflecting the winding normal directly. In the vertical mirror with normal $x$, the edge $x$ reverses and $y$ stays fixed. Their outer product becomes $-x \wedge y$, whose dual is $-z$, just as in the picture.

Each extrinsic vector in an outer product contributes a minus sign to the reflection formula, so the signs cancel in pairs. More generally, [the sign of a reflection](../../../articles/orientation.md#reflections-in-geometric-algebra) depends on both grade and orientation. Odd grades contribute a minus sign and intrinsic orientation contributes another. For an intrinsic vector the signs cancel.

## Rotation about a line

Two successive reflections apply the signs for grade and orientation twice, so both signs cancel. Reflecting first in a mirror with unit normal $m$ and then in one with unit normal $n$ gives the same sandwich for either orientation.

$$n(m a m)n = (n m)\,a\,(m n)$$

The product $R=n m$ is a *rotor*. Since both unit normals square to one, its [reverse](12-the-reverse.md) $m n$ is also its [inverse](13-inverses.md). The rotation of $a$ is therefore $R a R^{-1}$.

For example, a mirror with normal $z$ and a second mirror with its normal halfway between $z$ and $x$ meet at $45^\circ$.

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

Both normals turn from $z$ to $x$ through $90^\circ$. More generally, [two intersecting mirrors](../../../examples/math/reflections/kaleidoscope.ipynb) give a rotation through twice the angle between them. Every point on their intersection stays fixed under both reflections, so that line is the axis of rotation.

---

Previous: [15. The regressive product](15-the-regressive-product.md) · [Contents](00-introduction.md) · Next: [17. Signature](17-signature.md)
