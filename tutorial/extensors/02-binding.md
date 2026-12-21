# 2. Binding

A linear map is determined by its values on the basis vectors. Binding a vector to the map combines those values with the coefficients of the vector. In a multilinear map the same rule applies to each argument separately.

For example, `Vector | Vector` constructs the inner product on pairs of vectors. Binding `a` to its first argument combines the rows of the [inner product table](01-products-as-maps.md) with the coefficients of `a` as weights.

```python
inner = Vector | Vector
a = 1 * x + 2 * y + 3 * z
measurement = inner(a)
measurement
```

```text
   x  y  z
1  1  2  3
```

The resulting linear map is `a | Vector`. Binding a second vector `b` weights the entries of this row by the coefficients of `b`, giving the scalar

$$4 \times 1 + 5 \times 2 + 6 \times 3 = 32$$

```python
b = 4 * x + 5 * y + 6 * z
measurement(b)
```

```text
32
```

Binding both vectors at once gives the same scalar.

```python
inner(a, b)
```

```text
32
```

Even for `a | b`, numga constructs the multiplication table for `Vector | Vector` and binds the coefficients of both vectors to it. Only the product and the types of its factors determine the table, so numga can reuse it as the coefficients of `a` and `b` vary.

Either argument of a bilinear map can be bound independently. For example, `b ^ Vector` takes the outer product of `b` with Vectors, while `Vector ^ b` takes the outer product of Vectors with `b`. Reversing the order reverses the sign. When `b` is bound to the second argument of `Vector ^ Vector`, `Vector` acts directly as the identity map on the first argument, passing each input vector through unchanged.

```python
(Vector ^ Vector)(Vector, b)
```

```text
     x   y   z
yz   0   6  -5
zx  -6   0   4
xy   5  -4   0
```

Bilinear maps, linear maps and multivectors are extensors taking two, one and zero arguments respectively.

Example: [stress in an elastic cube](../../examples/mechanics/stress/stress.ipynb), where binding a face's normal into the stress map gives the traction on that face.

---

Previous: [1. Products as maps](01-products-as-maps.md) · [Contents](00-introduction.md) · Next: [3. Operating on extensors](03-operating-on-extensors.md)
