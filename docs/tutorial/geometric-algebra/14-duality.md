# 14. Duality

Each basis blade has a complementary blade, built from the basis vectors it lacks to fill the whole space. In three dimensions, a vector's complement is a bivector and a bivector's complement is a vector. In numga, `.dual()` maps an element into that complementary space:

```python
x.dual()
```

```text
yz
```

The sign of a complement is fixed by the unit volume. In the Euclidean algebra of this tutorial, each unit basis blade followed by its dual in the outer product gives the positive unit volume $xyz$:

```python
y.dual()
```

```text
zx
```

```python
y ^ y.dual()
```

```text
xyz
```

In the order $yz$, $zx$, $xy$, the complements line up with the axes $x$, $y$, $z$. A vector and its dual then have the same three coefficients. In the [multiplication table](08-the-multiplication-table-of-three-dimensional-space.md) the bivectors appear in the order $xy$, $xz$, $yz$, so the complement of $y$ reads $-xz$. The expression `y.dual()` gives the same result with either convention.

Duality acts linearly on sums and sends grade $k$ to grade $n - k$ in $n$ dimensions. For $xy$, the complementary blade is $z$.

```python
(x ^ y).dual()
```

```text
z
```

Taking the dual also flips [orientation](../../../articles/orientation.md#orientation). An extrinsic vector such as `x` has an intrinsic antivector as its dual. In numga the signs in `Vector+` and `Antivector-` record these two orientations, which behave differently under [reflection](16-reflections-and-rotations.md).

The inverse dual returns to the starting element:

```python
direction = x.dual()
direction.dual_inverse() - x
```

```text
0
```

In a nondegenerate algebra, `.dual()` is the metric dual, carrying the metric's signs together with the blade complement. In the positive Euclidean signature used here, it agrees with the volume complement; in projective algebras with a degenerate metric, `.dual()` remains invertible as a blade complement without inverting the metric.

Example: [crystal diffraction](../../../examples/optics/crystal_diffraction/crystal_diffraction.ipynb), where a wavevector is an extrinsic vector, the position of an atom in spacetime is an intrinsic antivector, and their [regressive product](15-the-regressive-product.md) gives the phase of the wave at the atom.

---

Previous: [13. Inverses](13-inverses.md) · [Contents](00-introduction.md) · Next: [15. The regressive product](15-the-regressive-product.md)
