# Conventions

This document collects the identities that define numga's operations. Throughout this page, `==` denotes a mathematical identity on values or maps rather than Python's `Extensor` equality operator. The [geometric algebra](../tutorial/geometric-algebra/00-introduction.md) and [extensor](../tutorial/extensors/00-introduction.md) tutorials motivate these rules, while [Orientation in numga](orientation.md) and [Extensor syntax and methods](extensor_syntax.md) cover typing, syntax and method lookup.

## Orientation

Every type is `intrinsic` or `extrinsic`. Writing `sign(x)` for `1` on an extrinsic `x` and `-1` on an intrinsic one, the geometric product and the reflection of `x` by a unit vector `n` (`n * n == 1`) satisfy

```python
sign(a * b) == sign(a) * sign(b)
reflection(x) == sign(x) * n * x.involute() * n
```

## Scalars

The unit elements of grades `0` and `n`, one of each orientation, are named

| Grade | `extrinsic` | `intrinsic` |
| --- | --- | --- |
| 0 | `scalar` | `antipseudoscalar` |
| n | `pseudoscalar` | `antiscalar` |

```python
antipseudoscalar * antipseudoscalar == scalar
antiscalar == antipseudoscalar * pseudoscalar
```

## Products

**Regressive product.** Writing `C` for the metric-free right volume complement defined on each basis blade `e` by `e ^ C(e) == antiscalar` (distinguished from `.dual()` whenever negative metric signs enter), the regressive product is the associative operation

```python
a & b == C_inv(C(a) ^ C(b))
a ^ b == (a & b) * antiscalar    # a, b of complementary grades
```

**Dual.** `.dual()` flips orientation and complements blade support, with `.dual_inverse()` inverting it in every signature. In a nondegenerate algebra, `.dual()` is the right-Hodge metric dual:

```python
b.dual() == b.reverse() * antiscalar
```

On an orthogonal basis, matching blades satisfy `e ^ (~e * antiscalar) == (e * ~e).select[0] * antiscalar` while distinct blades of the same grade share a factor with the complement and wedge to zero. By `a ^ b == (a & b) * antiscalar`, this gives `a & b.dual() == a.dot(b)` for all extrinsic `a` and `b` of one grade in a nondegenerate algebra.

In a degenerate algebra, multiplying by `antiscalar` annihilates any blade containing a null direction `w`. `.dual()` instead keeps every non-null blade's metric sign and assigns `+1` to each null direction so `.dual()` stays invertible:

| Blade kind | `blade.reverse() * antiscalar` | `blade & blade.dual()` |
| --- | --- | --- |
| Non-null blade `e` | `e.dual()` | `e.dot(e)` |
| Mixed null blade `y ^ w` | `0` (differs from `.dual()`) | `y.dot(y)` |
| Pure null blade `w` | `0` (differs from `.dual()`) | `1` |

In a nondegenerate algebra, `.dual()` commutes with every normalized versor. In a degenerate algebra such as `PGA3D`, `.dual()` still flips orientation yet fails to commute with translations even on non-null blades, because a translation mixes null components into a plane before dualizing. Multiplying directly by a fixed volume element (`a * pseudoscalar`, which preserves orientation, or `a * antiscalar`, which flips orientation) follows `*` rather than `.dual()` and transforms as a scene element.

**Scalar product, inner product and dot.** Three metric contractions extract scalar or lower-grade parts from the geometric product:

```python
a.scalar_product(b) == (a * b).select[0]           # un-reversed grade-0 part
a | b == (a * b).select[abs(r - s)]                # grade |r - s| part (grades r, s)
a.dot(b) == a.scalar_product(b.reverse())          # a, b extrinsic
a.dot(b) == a.dual().dot(b.dual())                 # a, b intrinsic
```

On a unit Euclidean bivector `xy`, `(xy).scalar_product(xy) == -1` whereas `(xy).dot(xy) == 1`. `.dot()` requires two operands of one orientation and evaluates intrinsic values through their duals so a spatial direction's dot with itself is its squared length in space, spacetime and projective algebras alike. An extrinsic value and an intrinsic one have no dot; they pair by `&`.

**Commutator.** `a.commutator(b) == (a * b - b * a) / 2` and `a.anticommutator(b) == (a * b + b * a) / 2`.

**Sandwich.** For a unit vector `n` (`n * n == 1`), extended to every versor by multiplication, with `V << x` equal to `~V >> x`,

```python
n >> x == sign(x) * n * x.involute() * n
```

## Norms

**Norm and antinorm.** `x.norm()` and `x.normalized()` follow the reverse product, while `x.antinorm()` follows `.dot()`:

```python
x.norm() * x.norm() == x * ~x
x.normalized() == x.norm().inverse() * x
x.antinorm() * x.antinorm() == x.dot(x)
```

On an intrinsic value, these measure two distinct sizes. For a projective point, `.norm()` is its weight, so `.normalized()` sets weight one, while `.antinorm()` is its bulk, the weight times its distance from the origin. For a direction, `.antinorm()` is its length in every algebra, so `(p - q).antinorm()` is the distance between two points of weight one.

Each returns `NaN` where the squared measure under its root is negative, such as the norm of a spatial direction in spacetime or the antinorm of a timelike one.

## Maps

**Adjugate.** For a linear map `T` of type `Output <- Input`, `T.adjugate()` swaps, complements and flips the orientation of both axes, giving `D(Input) <- D(Output)`. It is defined by the two regressive pairings it carries, each read with its extrinsic factor first:

```python
T.adjugate()(c) & x == c & T(x)    # intrinsic <- intrinsic
x & T.adjugate()(c) == T(x) & c    # extrinsic <- extrinsic
T.adjugate()(c) & x == T(x) & c    # extrinsic <- intrinsic
x & T.adjugate()(c) == c & T(x)    # intrinsic <- extrinsic
```

Factor order matters in even dimensions. Swapping a complementary-grade pairing costs the sign of moving one factor across the pseudoscalar: nothing in an odd dimension, and the grade involute in an even one, where the complement of an odd grade is odd:

```python
b & a == a & b                  # n odd
b & a == a.involute() & b       # n even
```

Read extrinsic first, `.adjugate()` satisfies four invariants in every dimension:

* It is its own inverse: `T.adjugate().adjugate() == T`.
* It reverses composition: `T(S).adjugate() == S.adjugate()(T.adjugate())`.
* A form symmetric under the reading is its own adjugate, such as `Vector.dual()`.
* A positive form pulls back to a positive one, such as `G.adjugate()(Vector.dual()(G))` for a gradient `G` of type `Vector+ <- Scalar+`.

A single-formula left-complement operator `L(c) & x == c & T(x)` reads the extrinsic factor first only when both spaces of `T` are intrinsic. In general, `T.adjugate()` equals `L` composed with the grade involute on every extrinsic side of `T`. That applies the grade involute to the output of `L` when `T`'s input is extrinsic, and to the input of `L` when `T`'s output is extrinsic. In even dimensions, the two therefore differ by a sign whenever `T` has an odd number of odd-grade extrinsic sides. For a planar gradient `G` of type `Vector+ <- Scalar+`, this gives `L == -G.adjugate()`, making `Vector.dual()` minus its own `L` and pulling back a positive form to a negative one ([The adjugate](../articles/adjugate.md#appendix-factor-order-and-signs)).

For a normalized versor `V`, the sandwich action is covariant under `&`, `(V >> a) & (V >> b) == V >> (a & b)`. On complementary grades of opposite orientation, where `a & b` is an extrinsic scalar, this reduces to scalar invariance `(V >> a) & (V >> b) == a & b`. The adjugate of `V >> Space` is therefore the reverse sandwich `V << Space.derive.dual`.

**Adjoint.** `T.adjoint()` (`Input <- Output`, keeping both axes' orientations) is defined by the scalar product, which commutes in every grade and needs no side convention, and requires an invertible scalar-product pairing on the input space:

```python
T.adjoint()(b).scalar_product(a) == b.scalar_product(T(a))
```

**Trace.** Pairing output with an input of the same space gives the basis-independent matrix trace, with scalar orientation `sign(output) * sign(input)`. Pairing two inputs `x` and `y` from complementary spaces gives the trace of the map `M` defined by `T(x, y) == M(x) & y`, or `y & M(x)` when only `y` is extrinsic. This multiplies the output's orientation by `-sign(x) * sign(y)`, so a form traces to the same value in either input order. See [Extensor syntax and methods](extensor_syntax.md#multilinear-maps) for zero-argument inference and positional `...` syntax.

**Contraction.** Pairing output with a matching input agrees with `.trace()`. Pairing two inputs `x` and `y` from one space sums `T(e_k, e^k)` over basis blades and their metric reciprocals under `Space.scalar_product(Space.reverse())`, which equals `Space.dot(Space)` on extrinsic spaces. This requires an invertible metric on that space and multiplies the output's orientation by `sign(x) * sign(y)`.

**Outermorphism.** `T.outermorphism(Grade)` extends a map between vectors and antivectors to the input exterior grade `Grade`:

```python
T.outermorphism(Bivector)(a ^ b) == T(a) ^ T(b)        # vectors to vectors
T.outermorphism(Antibivector)(p & q) == T(p) & T(q)    # antivectors to antivectors
T.outermorphism(Bivector)(a ^ b) == T(a) & T(b)        # vectors to antivectors
T.outermorphism(Antibivector)(p & q) == T(p) ^ T(q)    # antivectors to vectors
```

**Solving and least squares.** For an invertible linear map `T`, `T.solve(T(Y)) == Y` holds for both multivectors and maps `Y`, preserving any inputs on `Y` (with `T.solve(Output) == T.inverse()`). For a bilinear form `F`, `F.solve(rhs)` solves `F(x, y) == rhs(..., y)` across all test inputs `y` (`F.solve(F(x)) == x`). Supplying a positive-definite `metric` form to `F.lstsq(rhs, metric, rcond=...)` diagonalizes `F` against `metric`, truncates modes whose generalized eigenvalue ratio falls at or below `rcond`, and returns the solution minimizing `metric(x, x)`.

**Endomorphism spectra and singular values.** On an endomorphism `A` (`Space <- Space`), `A.det()`, `A.eig()` and `A.eigh()` align output blade order and signs to `Space` (`A.cast(A.axes[1])`) and satisfy `A(v) == eigenvalue * v`. On any linear map `A`, `A.svd()` returns `(left_vectors, singular_values, right_vectors)` in the output and input spaces satisfying `A(v_i) == singular_value_i * u_i`.

**Spectra of forms.** For symmetric forms `F` and `G`, `F.eigh(G)` solves `F(v) == eigenvalue * G(v)`. Without a partner, `G` defaults to `Space`'s canonical metric `Space.scalar_product(Space.reverse())`. When an exact partner `G` is positive-semidefinite with zero-weight null blades and `F_nn` is invertible on that null subspace, blades partition into measured (`m`) and null (`n`) blocks. Eliminating the unmeasured subspace by stationarity then yields a reduced positive-definite pencil with one finite mode per measured blade:

```python
F_nm @ v_m + F_nn @ v_n == 0                                      # stationarity along null blades
(F_mm - F_mn @ F_nn_inv @ F_nm) @ v_m == eigenvalue * G_mm @ v_m  # reduced pencil on measured blades
```

Indefinite and other non-PSD singular exact partners raise `GATypeError`.
