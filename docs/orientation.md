# Orientation in numga

This document describes how intrinsic and extrinsic orientation are typed, propagated and checked in numga. [Why orientation](../articles/orientation.md) motivates the two orientations from geometric and physical requirements, and [Conventions](conventions.md) states the defining identities.

Every algebraic type carries an extrinsic (`+`) or intrinsic (`-`) orientation on its output and on each input. Operations propagate and check orientation statically, raising `GATypeError` before any kernel runs on a mismatch, and reflections apply the sign each orientation requires:

```python
from numga import NumpyContext
from numga.algebras import PGA3D

ga = PGA3D
mv = NumpyContext(ga).multivector

Plane = ga.gatype.vector()                                     # Vector+
Point = ga.gatype.antivector()                                 # Antivector-

mirror = mv.x                                                  # [] Vector+
red, blue = mv.x + mv.y, mv.y - mv.x                           # [] Vector+, [] Vector+
ends = mv.point([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]])           # [2] Antivector-

# Swapping the two planes negates their extrinsic meet; leaving the two points in the mirror preserves their intrinsic join.
meet = red ^ blue                                              # [] Bivector+
join = ends[0] & ends[1]                                       # [] Antibivector-
reflected_meet = mirror >> meet                                # [] Bivector+ (equals -meet)
reflected_join = mirror >> join                                # [] Antibivector- (equals +join)
# Complementary orientations pair to an extrinsic scalar.
red & ends[0]                                                  # [] Scalar+
```

## Constructing and deriving types

Named constructors set both grade and orientation. Plain names and basis blades select grade `k` with extrinsic (`+`) orientation, whereas `anti` constructors select the complementary grade `n - k` with intrinsic (`-`) orientation. In particular, `antiscalar` is grade `n` with `-` and `antipseudoscalar` is grade `0` with `-`:

| Construction | Orientation |
| --- | --- |
| `scalar`, `vector`, `bivector`, `trivector`, `pseudoscalar`, `even`, `odd`, `rotor`, `motor`, `multivector` | extrinsic (`+`) |
| basis blades (`mv.x`, `mv.xy`, `mv.blade(mask)`) and plain numbers | extrinsic (`+`) |
| `antiscalar`, `antivector`, `antibivector`, `antitrivector`, `antiquadvector`, `antipseudoscalar` | intrinsic (`-`) |
| `mv.point(...)`, `mv.direction(...)` in `PGA2D` / `PGA3D`, and `point` in `Spherical3D` | intrinsic (`-`) |
| `mv(gatype, values)` and `ga.gatype(expression)` | inherited from `gatype` or `expression` |

Map types built with `ga.gatype((Output, Input))` inherit their axis orientations and refuse `orientation=`. Constructing from a raw `SubSpace` requires an explicit `orientation=` (omitting it raises `TypeError`). Subtypes and orientation variants are derived via `.derive`, where subalgebra filters match generator names and squares against the parent algebra:

| Derivation | Result |
| --- | --- |
| `.derive.within(part)` | keeps blades built only from generators in `part`, orientation unchanged |
| `.derive.touching(*parts)` | keeps blades containing at least one generator from each supplied part, orientation unchanged |
| `.derive.without(part)` | keeps blades using no generators from `part`, orientation unchanged |
| `.derive.degenerate`, `.derive.nondegenerate` | selects null-containing or non-null blades, orientation unchanged |
| `.derive.flipped_orientation` | keeps the same blades and flips orientation (output only on a map) |
| `.derive.dual` | selects complementary blades and flips orientation |

```python
from numga import Algebra, Orientation

Bivector = ga.gatype.bivector()                                # Bivector+
Antibivector = ga.gatype.antibivector()                        # Antibivector-

Surface = Plane.derive.flipped_orientation                     # Antitrivector-
Line = ga.gatype(Point & Point)                                # Antibivector-
Strain = Bivector.derive.touching(Algebra("z+"))               # Bivector+
Resultant = Strain.derive.dual                                 # Antibivector-
Inertia = ga.gatype((Antibivector, Bivector))                  # Antibivector- <- Bivector+
Spatial = ga.gatype(ga.subspace("x y z"), orientation=Orientation.extrinsic)  # Vector+
```

Constructing a `GAType` from a bare `SubSpace` without specifying `orientation=` fails immediately:

```python
ga.gatype(ga.subspace.vector())                                # TypeError: a subspace has no orientation
```

## Propagation and static checks

Writing `+` for `extrinsic` and `-` for `intrinsic`, operations propagate and restrict orientation as follows:

| Operation | Result orientation |
| --- | --- |
| `a * b`, `a ^ b`, `a \| b`, `a.scalar_product(b)`, `a.commutator(b)`, `a.anticommutator(b)` | product of the signs |
| `a & b` | minus the product of the signs |
| `a.dual()`, `a.dual_inverse()` | flipped |
| `a + b`, `a - b`, `stack`, `concatenate` | equal orientations required; that orientation |
| `~a`, `a.involute()`, `-a`, `a.inverse()`, `a.normalized()`, `s * a` with `s` extrinsic | unchanged |
| `versor >> x`, `versor << x` | `x`'s orientation |
| `a.dot(b)`, `a.antinorm()` | equal orientations required; extrinsic output |
| `a.norm()`, Study norms, `cos`, `cosh` | extrinsic output |
| `sin`, `tan`, `sinh`, `tanh`, `arcsin`, `arctan`, `arcsinh`, `arctanh` | unchanged |
| `exp`, `log` and variants, square roots, `arccos`, `arccosh` | extrinsic input required |

Sums, differences, stacks and concatenations require matching orientations on every axis. Binding checks each input's orientation, and `solve` checks the right-hand side against the map's output.

Power-series functions such as `exp` require extrinsic input because an intrinsic element's even powers are extrinsic while its odd powers are intrinsic. Odd scalar functions such as `sin` preserve the mirror sign on an intrinsic grade-zero scalar (`Antipseudoscalar-`), whereas even ones such as `cos` remove it. Any mismatch raises `GATypeError`, a subclass of `TypeError`, before any kernel runs.

```python
inertia = ends.regressive(ends.commutator(Bivector)).sum(axis=0)  # [] Antibivector- <- Bivector+
rate = mv.xy                                                       # [] Bivector+
momentum = inertia(rate)                                           # [] Antibivector-
```

Each invalid combination below raises `GATypeError` statically:

```python
rate + momentum                  # GATypeError: orientations differ
inertia(momentum)                # GATypeError: input requires extrinsic orientation
inertia.solve(rate)              # GATypeError: right-hand side requires intrinsic orientation
momentum.exp()                   # GATypeError: exp requires extrinsic orientation
rate.dot(momentum)               # GATypeError: dot takes operands of one orientation
inertia.eigh()                   # GATypeError: requires an endomorphism or a square form
```

## Reflections, pairings and sizes

**Versor transformations.** `versor >> x` (or `versor.transform(x)`) uses the versor's reverse and assumes unit normalization (`versor * ~versor == +1`); `versor << x` (or `versor.reverse_transform(x)`) applies the reverse action. For a unit mirror `m`, an extrinsic `x` maps to `m * x.involute() * m.inverse()` and an intrinsic `x` maps to `-m * x.involute() * m.inverse()`.

Across `k` vector factors, the grade involution and the intrinsic sign each enter `k` times, so an even versor acts as `v * x * v.inverse()` on both orientations. Normalized versor transformations commute with `*`, `^`, `|`, `&`, `commutator` and `anticommutator`; extrinsic scalars stay invariant under reflection while intrinsic scalars (`Antipseudoscalar-`) negate.

**Pairings and sizes.** Complementary elements pair by the regressive product, extrinsic first (`rate & momentum`), giving `Scalar+`. By contrast, `.dot()` takes two elements of one orientation, evaluating intrinsic values through their duals (`a.dot(b) == a.dual().dot(b.dual())`) so spatial lengths stay positive across signatures. Intrinsic values therefore distinguish `.norm()` (from `x * ~x`, a projective point's weight) from `.antinorm()` (from `x.dot(x)`, a direction's length or a point's bulk; [Conventions](conventions.md#norms)):

```python
far, near = mv.point([[3, 4, 0], [0, 0, 0]])                   # [] Antivector-, [] Antivector-
step = far - near                                              # [] Antivector-
# Squared length 25, Euclidean length 5, unit weight 1, and bulk 5.
step.dot(step)                                                 # [] Scalar+
step.antinorm(), far.norm(), far.antinorm()                    # [] Scalar+, [] Scalar+, [] Scalar+
```

**Duals and fixed pseudoscalars.** `.dual()` complements blade support and flips orientation, and `.dual_inverse()` reverses it ([Conventions](conventions.md#products)). In `PGA3D`, `(Point.dual() ^ Point.dual()).dual_inverse()` equals `Point & Point`, its three orientation flips leaving one net flip. Multiplying by a fixed volume element (`a * mv.pseudoscalar([1])` or `a * mv.antiscalar([1])`) follows `*` instead and transforms as a scene element; a blade complement is written with `.dual()`.

## Maps and forms

Each axis of a map carries its own orientation, printed output first (`intrinsic bivector <- extrinsic bivector`). In `PGA3D`, `inertia` above maps `Bivector+` to `Antibivector-`, a duality map between the two orientations of the grade-two space, so its unary trace is `Antipseudoscalar-`. Swapping, complementing and flipping both axes leaves `inertia.adjugate()` with the same type `Antibivector- <- Bivector+`.

| Property | Meaning |
| --- | --- |
| `gatype.orientation` | the output's orientation |
| `gatype.orientations` | the orientations of all axes, output first |
| `gatype.maps_equal_dimensions` | output and input have the same dimension |
| `gatype.is_endomorphism` | output and input have the same blades and the same orientation |
| `gatype.is_correlation` | output and input have complementary blades and opposite orientations (a duality map) |

| Operation | Orientations |
| --- | --- |
| `f.inverse()`, `f.adjoint()` | axes swapped, each keeping its orientation |
| `f.adjugate()` | axes swapped and complemented, each orientation flipped |
| `f.trace()`, `f.contract()` pairing output with an input | matching input and output blade support required; scalar orientation is the product of their signs |
| `f.trace(..., ...)` pairing two inputs | complementary spaces required; output orientation multiplied by minus the product of the two input signs |
| `f.contract(..., ...)` pairing two inputs | one space with an invertible metric required; output orientation multiplied by the product of the two input signs |
| `f.outermorphism(Type)` | `Type` matches products of the map's inputs; products of its outputs determine the result |

Both `adjugate` and two-input `trace` read their pairings extrinsic first ([Conventions](conventions.md#maps)), so `f.adjugate().adjugate() == f` and positive forms pull back to positive forms in every dimension.

`det`, `eig`, `eigh` and `cholesky` accept endomorphisms or square scalar-valued forms. Pairing a duality map's output with a second input builds a bilinear form, which is symmetric whenever the duality map is self-adjugate (`inertia.adjugate() == inertia`):

```python
kinetic = Bivector & inertia(Bivector)                         # [] Scalar+ <- (Bivector+, Bivector+)
energy = kinetic(rate, rate) / 2                               # [] Scalar+
```

For a generalized eigenproblem `potential.eigh(kinetic)`, both duality maps are paired into symmetric forms and `kinetic` must be positive definite. That requires nonzero inertia about every axis, such as non-collinear masses rather than the two masses along `z` above whose inertia vanishes about `z`.

## Examples

* [Surface normals](../examples/orientation/normals/normals.ipynb): a plane's side and a triangle's winding under a mirror.
* [Mechanical work](../examples/orientation/mechanical_work/mechanical_work.ipynb): a mirrored crank receives the same positive power.
* [Energy in a mirror](../examples/orientation/mirror_energy/mirror_energy.ipynb): a spinning body and its mirror image have the same kinetic energy.
* [A circle constructed twice](../examples/orientation/conformal_circle/conformal_circle.ipynb): the same circle through ordered points and as a cut of two surfaces, with opposite orientations.
