# 1. Products as maps

An inner product assigns a scalar to every pair of vectors. Since it is linear in each argument, its values on pairs of basis vectors determine it on the whole space.

In numga, `Vector` names the type representing the space of vectors. The capital V is a naming convention. The expression `Vector | Vector` gives the inner product on pairs of vectors.

```python
Vector | Vector
```

```text
1  x  y  z
x  1  0  0
y  0  1  0
z  0  0  1
```

The `1` in the upper left identifies the scalar output. For each pair of basis vectors the first selects the row and the second selects the column. For example, the `y` row gives `y | x`, `y | y` and `y | z`. Together the nine coefficients describe a bilinear map from pairs of vectors to scalars.

Choosing a particular vector `a` as the first argument of `Vector | Vector` gives the linear map `a | Vector`. This map sends each vector `b` to the scalar `a | b`.

In this tutorial a capitalized plural names a whole space. For example, “the inner product of `a` with Vectors” is short for “the inner product of `a` with the space of vectors”.

```python
a = 1 * x + 2 * y + 3 * z
a | Vector
```

```text
   x  y  z
1  1  2  3
```

The three entries `a | x`, `a | y` and `a | z` determine the inner product of `a` with any vector. For example, a vector `b` with coefficients 4, 5 and 6 gives 32.

```python
b = 4 * x + 5 * y + 6 * z
a | b
```

```text
32
```

Taking the outer product of `a` with Vectors gives a linear map to bivectors. Each input `b` now gives the oriented area `a ^ b`.

```python
a ^ Vector
```

```text
     x   y   z
yz   0  -3   2
zx   3   0  -1
xy  -2   1   0
```

Read down the `x` column, for example. Its three entries are the coefficients of `a ^ x`. The rows follow the order `yz, zx, xy` of the [duals of the three axes](../geometric-algebra/14-duality.md). Choosing `xz` instead of `zx` would change the 3 in that column to −3. The map and the expression `a ^ Vector` stay the same.

On pairs of vectors the outer product is `Vector ^ Vector`. Such multilinear maps in geometric algebra are extensors.

In index notation, with each bivector named by the basis vector it lacks, the inner product reads as $a_i b_i$, the linear form `a | Vector` as $a_i$, and the bilinear form `Vector | Vector` as $\delta_{ij}$. The outer product reads as $\epsilon_{ijk} a_j b_k$, the map `a ^ Vector` as $\epsilon_{ijk} a_j$, and the bilinear map `Vector ^ Vector` as $\epsilon_{ijk}$.

Example: [as-rigid-as-possible surface deformation](../../examples/surfaces/arap/arap.ipynb), where `rotors >> Point` maps each vertex's edges to their rotated directions.

---

Previous: [0. Introduction](00-introduction.md) · Next: [2. Binding](02-binding.md)
