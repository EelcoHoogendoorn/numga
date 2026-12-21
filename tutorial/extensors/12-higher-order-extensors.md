# 12. Higher-order extensors

A multilinear map may take any number of arguments. Binding some of them gives a map of the remaining arguments, to which the same algebraic operations and spectral decompositions apply.

In an elastic solid or crystal, for example, a wave's propagation direction `k` enters twice: once in the displacement gradient that determines strain and once in the divergence of stress. The material's elastic stiffness is therefore a map of three vectors. Binding the same propagation direction `k` into its first and third arguments produces a linear map `T(k, Vector, k)` from a wave's polarization vector to its restoring force. For a unit heading `k` at unit density, the eigenvalues of this map are the squared wave speeds for that direction.

For an isotropic elastic solid with dilation and shear terms built directly from products on Vectors:

```python
T = 2 * Vector * (Vector | Vector) + 2 * (Vector | Vector) * Vector - (Vector | (Vector ^ Vector))
```

For a wave travelling along `z`, binding `z` to the first and third arguments gives a linear map on polarizations:

```python
T(z, Vector, z)
```

```text
   x  y  z
x  1  0  0
y  0  1  0
z  0  0  4
```

A longitudinal polarization along `z` experiences four times the restoring stiffness of a transverse polarization along `x` or `y`.

Binding the diagonal direction `x + y` to the same two arguments gives the corresponding map for a wave along `x + y`:

```python
T(x + y, Vector, x + y)
```

```text
   x  y  z
x  5  3  0
y  3  5  0
z  0  0  2
```

Because `x + y` has squared length two and enters twice, all three eigenvalues double relative to a unit heading. The map stays symmetric, and its eigenvalues recover the two transverse modes (`2`) and the longitudinal mode (`8`) along `x + y`:

```python
T(x + y, Vector, x + y).eigh()[0]
```

```text
[2  2  8]
```

Dividing by the squared length `2` of `x + y` gives `[1, 1, 4]` again, confirming that this isotropic solid has the same longitudinal and transverse wave speeds in every direction.

The arguments do not need to match. Binding two different directions `x` and `y` to the first two arguments gives the linear map `T(x, y, Vector)`, which takes `v` to `T(x, y, v)` and need not be symmetric:

```python
T(x, y, Vector)
```

```text
   x  y  z
x  0  2  0
y  1  0  0
z  0  0  0
```

Here `x` maps to `y`, `y` maps to `2 * x`, and `z` maps to zero.

In index notation, a map taking three vector arguments reads as a tensor with four indices, $T^i{}_{jkl}$, and binding a vector reads as contracting it with the corresponding index.

Examples: [elastic waves in crystals](../../examples/mechanics/crystal_waves/crystal_waves.ipynb), where binding a heading to the stiffness gives the map whose eigenvalues determine wave speeds; [gravitational wave curvature](../../examples/relativity/curvature/curvature.ipynb), where binding an observer's velocity to spacetime curvature gives the tidal stretching of a ring of beads; and [bending of a composite strip](../../examples/mechanics/composite_strip/composite_strip.ipynb), where the laminate's strain is a function of its state.

---

Previous: [11. Eigenvalues and singular values](11-eigenvalues-and-singular-values.md) · [Contents](00-introduction.md) · Next: [13. Further reading](13-further-reading.md)
