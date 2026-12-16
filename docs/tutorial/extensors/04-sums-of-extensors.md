# 4. Sums of extensors

A sum of maps adds their outputs for a common input. For example, the oriented areas `a ^ v` and `b ^ v` add up to `(a + b) ^ v` for every vector `v`.

```python
a = 1 * x + 2 * y + 3 * z
b = 4 * x + 5 * y + 6 * z
(a ^ Vector) + (b ^ Vector) - ((a + b) ^ Vector)
```

```text
    x  y  z
yz  0  0  0
zx  0  0  0
xy  0  0  0
```

For a linear map `A`, the sum `A + A` takes one argument `v` and gives twice `A(v)`. The product `A * A` takes two arguments `u` and `v` and gives `A(u) * A(v)`.

For example, several springs in parallel undergo the same displacement. Adding their stiffness maps gives the total force as a function of that displacement.

In a sum of maps on vectors, `Vector` acts as the identity. Adding it to a map adds the input vector to the result.

```python
Vector + (Vector | (x ^ y))
```

```text
   x   y  z
x  1  -1  0
y  1   1  0
z  0   0  1
```

Maps with outputs of different grades add just as multivectors do. On pairs of vectors the sum of the inner and outer products gives the geometric product `Vector * Vector`.

```python
(Vector | Vector) + (Vector ^ Vector)
```

```text
first input x:
    x  y   z
1   1  0   0
yz  0  0   0
zx  0  0  -1
xy  0  1   0

first input y:
     x  y  z
1    0  1  0
yz   0  0  1
zx   0  0  0
xy  -1  0  0

first input z:
    x   y  z
1   0   0  1
yz  0  -1  0
zx  1   0  0
xy  0   0  0
```

In matrix notation, the sum reads as $A + B$, with $(A + B) v = A v + B v$.

Example: [Loop subdivision of weighted points](../../../examples/surfaces/projective_loop/projective_loop.ipynb), where a perspective is the identity map plus one more term, `Point + centre * (axis & Point) * strength`.

---

Previous: [3. Operating on extensors](03-operating-on-extensors.md) · [Contents](00-introduction.md) · Next: [5. Dyads](05-dyads.md)
