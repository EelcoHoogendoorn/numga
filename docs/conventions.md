# Conventions

This document collects the identities that define numga's operations. The [geometric algebra](tutorial/geometric-algebra/00-introduction.md) and [extensor](tutorial/extensors/00-introduction.md) tutorials motivate them, while [Orientation in numga](orientation.md) and [Extensor syntax and methods](extensor_syntax.md) give the full rules and interface.

## Operators

Each operator on an `Extensor` or `GAType` corresponds to one algebraic operation.

| Operator | Method | Operation |
| --- | --- | --- |
| `a * b` | | geometric product |
| `a ^ b` | `a.wedge(b)` | outer product |
| `a & b` | `a.regressive(b)` | [regressive product](#products) |
| `a \| b` | `a.inner(b)` | [inner product](#products) |
| `a / b` | `a.divide(b)` | right quotient, `a * b.inverse()` |
| `~a` | `a.reverse()` | [reverse](#grade-transforms) |
| `V >> x` | `V.transform(x)` | [forward sandwich](#sandwich) |
| `V << x` | `V.reverse_transform(x)` | [reverse sandwich](#sandwich) |

## Grade transforms

Reversal (`~a`, `a.reverse()`) reverses vector factors (`~(a * b) == ~b * ~a`), grade involution (`a.involute()`) negates them (`(a * b).involute() == a.involute() * b.involute()`), and Clifford conjugation (`a.clifford_conjugate()`) composes both (`a.reverse().involute()`). All three preserve orientation; signs repeat with period four for reverse and Clifford conjugate and period two for grade involution.

| Transform | Method | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reverse (`~a`) | `a.reverse()` | `+` | `+` | `-` | `-` | `+` | `+` |
| grade involution | `a.involute()` | `+` | `-` | `+` | `-` | `+` | `-` |
| Clifford conjugate | `a.clifford_conjugate()` | `+` | `-` | `-` | `+` | `+` | `-` |

## Orientation

Every type is `intrinsic` or `extrinsic`. Writing `sign(x)` for `1` on an extrinsic `x` and `-1` on an intrinsic one, the geometric product and reflection by a non-null vector `n` satisfy

```python
sign(a * b) == sign(a) * sign(b)
reflection(x) == sign(x) * n * x.involute() * n.inverse()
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

**Regressive product.** The regressive product is the associative product that satisfies, for every `a` and `b` of complementary grades,

```python
a ^ b == (a & b) * antiscalar
```

**Dual.** The dual flips orientation and complements blade support. In a nondegenerate algebra it multiplies by the unit volume,

```python
b.dual() == b.reverse() * antiscalar
```

so that `a & b.dual() == a.dot(b)` for extrinsic `a` and `b` of one grade.

In a degenerate algebra, the product with `antiscalar` gives the dual of every non-null blade and sends any blade containing a null direction to zero. A null-containing blade instead pairs with its dual to the square of its non-null directions, as `w & w.dual() == 1` and `(y ^ w) & (y ^ w).dual() == y.dot(y)`. `a.dual_inverse()` inverts `.dual()`.

**Dot.** `a.dot(b)` takes two values of one orientation. For two extrinsic values it is the scalar part of `a * ~b`; two intrinsic values are measured through their duals,

```python
a.dot(b) == a.dual().dot(b.dual())    # a, b intrinsic
```

so that a direction's dot with itself is its squared length in space, spacetime and projective algebras alike. An extrinsic value and an intrinsic one have no dot; they pair by `&`.

**Inner product.** For `a` of grade `r` and `b` of grade `s`,

```python
a | b == (a * b).select[abs(r - s)]
```

**Commutator.** `a.commutator(b) == (a * b - b * a) / 2` and `a.anticommutator(b) == (a * b + b * a) / 2`.

## Sandwich

The forward sandwich `V >> x` (`V.transform(x)`) and reverse sandwich `V << x` (`V.reverse_transform(x)`) take a definite-parity versor `V` on the left and the transformed element or type `x` on the right, preserving `x`'s orientation. For a vector `n` and versors `V`, `V1`, `V2`,

```python
n >> x == sign(x) * n * x.involute() * n
(V1 * V2) >> x == V1 >> (V2 >> x)
V << x == ~V >> x
```

Because `>>` and `<<` use `~V` rather than `V.inverse()`, they scale the normalized transformation by `V * ~V`, so `V <<` inverts `V >>` whenever `V * ~V == 1` (and `(t >> x) / (t * ~t)` normalizes a negative-square mirror `t * t == -1`). With a type or map on the right, `V >> Space` is the unary map `Space <- Space`, `V >> T` acts on `T`'s output, and `V >> T(V << In)` transports `T`.

## Norms

**Norm and antinorm.** `x.norm()` and `x.normalized()` follow the reverse product, while `x.antinorm()` follows `.dot()`:

```python
x.norm() * x.norm() == x * ~x
x.normalized() == x.norm().inverse() * x
x.antinorm() * x.antinorm() == x.dot(x)
```

On an intrinsic value, these measure two distinct sizes. For a projective point, `.norm()` is its weight, so `.normalized()` sets weight one, while `.antinorm()` is its bulk, the weight times its distance from the origin. For a direction, `.antinorm()` is its length in every algebra, so `(p - q).antinorm()` is the distance between two points of weight one.

Each returns NaN where the squared measure under its root is negative, such as the norm of a spatial direction in spacetime or the antinorm of a timelike one.

## Maps

**Adjugate.** `T.adjugate()` is the map on complementary spaces whose regressive pairing matches `T`'s when each pairing puts its extrinsic factor first (`T.adjugate()(c) & x == c & T(x)` on intrinsic spaces, reversing either pairing whose right factor is extrinsic). Because swapping a complementary pairing gives `b & a == a.involute() & b` in even dimensions (`b & a == a & b` in odd), this ordering keeps `T.adjugate().adjugate() == T`, `T(S).adjugate() == S.adjugate()(T.adjugate())`, symmetric forms self-adjugate, and `(V >> Space).adjugate()(c) == V << c` in every dimension.

**Adjoint.** `T.adjoint()` is defined by the scalar product, which commutes in every grade and needs no side convention:

```python
T.adjoint()(b).scalar_product(a) == b.scalar_product(T(a))
```

**Trace.** For inputs `x` and `y` from complementary spaces, `T.trace(1, 2)` is the trace of the map `M` defined by `T(x, y) == M(x) & y`, or `T(x, y) == y & M(x)` when only `y` is extrinsic, so a form traces to the same value with its inputs in either order. Paired between the output and an input of the same space, it is the trace of the map.

**Contraction.** For inputs `x` and `y` from one space, `T.contract(1, 2)` is the trace of the map `M` defined by `T(x, y) == M(x).scalar_product(y.reverse())`, the metric that `.norm()` follows, which equals `M(x).dot(y)` on an extrinsic space. Paired between the output and an input of the same space, it is the trace of the map.

**Outermorphism.** `T.outermorphism(Grade)` extends a map between vectors and antivectors to `Grade` by

```python
T.outermorphism(Bivector)(a ^ b) == T(a) ^ T(b)        # vectors to vectors
T.outermorphism(Antibivector)(p & q) == T(p) & T(q)    # antivectors to antivectors
T.outermorphism(Antibivector)(a ^ b) == T(a) & T(b)    # vectors to antivectors
```

**Spectra of forms.** For symmetric forms `F` and `G`, `F.eigh(G)` solves `F(v) == eigenvalue * G(v)`. Without a partner, `G` defaults to the metric `.norm()` follows on `F`'s space, `Space.scalar_product(Space.reverse())`, which equals its dot form where the space is extrinsic.
