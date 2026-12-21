# 3. Operating on extensors

Algebraic operations on an extensor act on its output. For example, the outer product of `a` with Vectors gives oriented areas. In three dimensions taking the dual of each area gives a normal to its plane. The resulting map takes the same inputs and returns intrinsically oriented vectors.

```python
a = 1 * x + 2 * y + 3 * z
(a ^ Vector).dual()
```

```text
    x   y   z
x   0  -3   2
y   3   0  -1
z  -2   1   0
```

A further outer product with a vector `b` takes the area to a volume. The resulting map still takes a vector as its input.

```python
b = 4 * x + 5 * y + 6 * z
(a ^ Vector) ^ b
```

```text
     x   y  z
xyz  3  -6  3
```

For an input `c`, the three vectors occur in the order `a`, `c`, `b`.

```python
c = 7 * x + 8 * y + 10 * z
((a ^ Vector) ^ b)(c)
```

```text
3 xyz
```

```python
a ^ c ^ b
```

```text
3 xyz
```

Multiplying two maps gives each its own arguments and multiplies their outputs. Even the product of `a ^ Vector` with itself takes two vector arguments. Supplying `c` for both gives the geometric square of the Euclidean bivector `a ^ c`, a negative scalar equal to minus its squared area.

```python
((a ^ Vector) * (a ^ Vector))(c, c)
```

```text
-173
```

```python
(a ^ c) * (a ^ c)
```

```text
-173
```

In matrix notation, a linear operation $D$ on the output of a map $A$ reads as the product $D A$, taking $v$ to $D(A v)$.

Example: [light's wave surface in a crystal](../../examples/electromagnetism/fresnel/fresnel.ipynb), where `k ^ material(k ^ Vector)` is the wave map from the potential to the current.

---

Previous: [2. Binding](02-binding.md) · [Contents](00-introduction.md) · Next: [4. Sums of extensors](04-sums-of-extensors.md)
