# 12. Trace and contraction

The trace pairs the output of a map with one of its inputs. It needs no metric: an output and an input of the same type pair through the complement.

A contraction pairs two inputs through the inner product on their common space, the metric, so it is a separate operation from the trace.

For example, the trace of the second moment of three vectors is the sum of its eigenvalues:

```python
a = 1 * x + 2 * y + 3 * z
b = 4 * x + 5 * y + 6 * z
c = 7 * x + 8 * y + 10 * z
moment = a * (a | Vector) + b * (b | Vector) + c * (c | Vector)
moment.trace()
```

```text
304
```

For a map with several arguments, calling `.trace()` with no arguments binds the unique matching pair. When more than one pairing is valid, positional arguments keep each remaining input's type in place and mark the paired input with `...` (or two inputs with `...` to pair them against each other). Pairing the output of `Vector * (Vector | Vector)` with its first input gives three times the inner product of the other two; pairing it with its second input gives the inner product of the first and the third:

```python
(Vector * (Vector | Vector)).trace(..., Vector, Vector)(a, b)
```

```text
96
```

```python
(Vector * (Vector | Vector)).trace(Vector, ..., Vector)(a, b)
```

```text
32
```

The form `Vector | moment` takes two vectors, and its contraction pairs them through the inner product:

```python
(Vector | moment).contract()
```

```text
304
```

In index notation, the trace reads as an index repeated between an upper and a lower position, $M^i{}_i$, and the contraction of two lower indices as one through the metric, $g^{ij} F_{ij}$.

Example: [vortices in a plane of fluid](../../../examples/fluids/vortices/vortices.ipynb), where the trace and the contraction of the flow's derivative read off how it spreads and how it turns.

---

Previous: [11. Eigenvalues and singular values](11-eigenvalues-and-singular-values.md) · [Contents](00-introduction.md) · Next: [13. Higher-order extensors](13-higher-order-extensors.md)
