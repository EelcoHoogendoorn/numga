# 4. Products of bivectors

The square of $xy$ follows from the multiplication rules of the geometric product. Exchanging the two middle basis vectors flips the sign, and each basis vector then squares to one:

$$(xy)(xy) = x\, y\, x\, y = -x\, x\, y\, y = -1$$

Each of the three basis bivectors $xy$, $xz$ and $yz$ squares to $-1$. Any two distinct members of this basis share one axis. Compare the middle two factors in $(xy)(xy)$ and $(xy)(yz)$. In the second product the two copies of $y$ are already adjacent.

$$(xy)(yz) = x\, y\, y\, z = x z$$

Cancelling the common axis leaves the third basis bivector up to sign. Interchanging the two factors reverses that sign.

In numga, `*` denotes the geometric product. Both expressions use the basis vectors directly.

```python
(x * y) * (x * y)
```

```text
-1
```

```python
(x * y) * (y * z)
```

```text
xz
```

Example: [fractals of the even subalgebra](../../../examples/math/fractals/fractals.ipynb), where a scalar plus a multiple of $xy$ multiplies as a complex number, since $xy$ squares to $-1$, and squaring it over and over draws the Mandelbrot set.

---

Previous: [3. The scalar product within the geometric product](03-the-scalar-product-within-the-geometric-product.md) · [Contents](00-introduction.md) · Next: [5. The algebra of scalars and bivectors](05-the-algebra-of-scalars-and-bivectors.md)
