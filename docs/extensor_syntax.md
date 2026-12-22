# Extensor syntax and methods

This document is the reference for building, inspecting, calling and solving extensors in numga. Multivectors, linear maps and multilinear maps share a single representation, distinguished by how many input spaces they take:

* **Arity 0**: multivectors and scalars (`Output`).
* **Arity 1**: unary linear maps (`Output <- Input`).
* **Arity n**: multilinear maps and forms (`Output <- (Input1, ..., Inputn)`).

Every algebraic operation acts on an extensor's output and keeps its inputs, so maps are built with the same products as multivectors. Capitalized names such as `Point` and `Plane` are types acting as identity maps on their spaces, while lowercase names are concrete values. [Conventions](conventions.md) states the defining identities, and [Orientation in numga](orientation.md) covers `+` and `-` orientation propagation. [Fields and field maps](fields.md) covers coupled site axes and sparse operators, [Internals](internals.md) covers execution and backends, and [Geometric linear algebra](../articles/geometric_linear_algebra.md) develops the conceptual model.

## Setup, contexts and inspection

An algebra (`Algebra("x+y+z+")` or a stock algebra from `numga.algebras` such as `VGA3D`, `STA`, `PGA2D` or `PGA3D`) defines the basis blades and their metric squares. A backend context (`NumpyContext`, `JaxContext` or `TorchContext`; [Internals](internals.md#backends-and-execution)) allocates numerical multivectors through `.multivector` and wraps raw arrays through `.extensor(...)`:

```python
import numpy as np
from numga import NumpyContext
from numga.algebras import PGA3D

ga = PGA3D
ctx = NumpyContext(ga)
mv = ctx.multivector

Plane = ga.gatype.vector()                                   # Vector+
Point = ga.gatype.antivector()                               # Antivector-

light = mv.point([0.0, 0.0, 4.0])                            # [] Antivector-
ground = mv.z                                                # [] Vector+
# Sending each point along its ray from the light to the ground plane builds a projection map.
shadow = (light & Point) ^ ground                            # [] Antivector- <- Antivector-
vertex = mv.point([1.0, 0.0, 2.0])                           # [] Antivector-
projected = shadow(vertex)                                   # [] Antivector-
```

Types and batch shapes can be inspected directly on any extensor:

| Expression | Meaning |
| --- | --- |
| `expr.gatype` | full structural signature across output and all inputs (`Antivector- <- Antivector-`) |
| `ga.gatype(expr)` | output `GAType` alone (`Antivector-`) |
| `expr.shape` | leading batch shape only, excluding blade and site axes |
| `expr.pretty()`, `expr.formula()` | blade-labelled coefficient table or symbolic polynomial expression |

## Maps from products and GATypes

### Products as maps

Any nullary `GAType` (`Vector`, `Plane`, `Point`, `Bivector`) acts as the identity map on its space ([Products as maps](../tutorial/extensors/01-products-as-maps.md)). Products combine independent inputs in order, whereas addition shares matching inputs. Multiplying an existing map by a bare `GAType` therefore applies the product to the map's output and appends the new input, raising arity by one:

```python
ray = light & Point                                          # [] Antibivector- <- Antivector-
# Regressive product with a second Point keeps ray's input first and appends the new Point input (arity 1 -> 2).
plane_from_two = ray & Point                                 # [] Antitrivector- <- (Antivector-, Antivector-)
join_map = Point & Point                                     # [] Antibivector- <- (Antivector-, Antivector-)
```

### Identity maps and dyads

Because a bare `GAType` is the identity map on its space, projectors and their complements are written as arithmetic on types, and `Bivector.reverse()` is the reversion map on bivectors. Derived subtypes live under `.derive` ([Orientation in numga](orientation.md#constructing-and-deriving-types)):

```python
from numga.algebras import STA

sta_mv = NumpyContext(STA).multivector
Bivector = STA.gatype.bivector()                             # Bivector+
t = sta_mv.t                                                 # [] Vector+
# Spacetime observer split of bivectors into electric and magnetic parts (t^2 == -1).
electric = t.commutator(Bivector) ^ t                        # [] Bivector+ <- Bivector+
magnetic = Bivector - electric                               # [] Bivector+ <- Bivector+
```

Multiplying a multivector by a scalar-valued linear form builds a rank-one dyad ([Dyads](../tutorial/extensors/05-dyads.md)). Sums of dyads build stiffness, inertia, constitutive media and quadric error metrics:

```python
# In PGA3D, each line-of-action dyad maps a bivector rate to an intrinsic moment.
lines = mv.point([[1, 0, 0], [0, 1, 0]]) & mv.point([[1, 0, 1], [0, 1, 1]])  # [2] Antibivector-
spring_constants = np.array([2.0, 5.0])
Rate = ga.gatype.bivector()                                  # Bivector+
stiffness = (lines * (Rate & lines) * spring_constants).sum(axis=0)  # [] Antibivector- <- Bivector+
```

### Subspace alignment, casting and numerical construction

When binding an argument into a map, three lossless alignments happen implicitly: identical blade layout, identical blades in another order or sign convention, and embedding a subset of blades with structural zeros. Dropping blades or changing orientation is never implicit:

| Operation | Behaviour |
| --- | --- |
| `x.cast(target)` | projects or zero-fills output blades to match `target` (`SubSpace` or `GAType` of the same orientation) without copying traits |
| `x.select[k]`, `x.select.<name>()` | projects onto grade `k`, a named subspace (`x.select.bivector()`), or a blade layout (`x.select.yz_zx_xy`), zero-filling missing blades |
| `x.restrict[k]`, `x.restrict.<name>()` | intersects existing output blades with grade `k`, a named subspace, or a blade layout without zero-filling |
| `ctx.extensor(gatype, array)` | wraps a raw backend coefficient array in a typed extensor |

Structural axes follow output-first order after any leading batch axes:

```text
Arity 0 (multivector):       [batch..., Output]
Arity 1 (unary map):         [batch..., Output, Input]
Arity 2 (bilinear map/form): [batch..., Output, Input1, Input2]
```

For a unary map, the trailing kernel axes match the output and input blade counts `kernel[..., out, in]`:

```python
PointMap = ga.gatype((Point, Point))                         # Antivector- <- Antivector-
scale = ctx.extensor(PointMap, np.diag([2.0, 3.0, 4.0, 1.0]))  # [] Antivector- <- Antivector-
```

## Binding, composition, batches and frames

### Calling and partial binding

Calling an extensor on multivectors binds its inputs in order ([Binding](../tutorial/extensors/02-binding.md)). Supplying fewer arguments than the arity binds the leading inputs and returns a map on the remaining inputs, while passing a `GAType` keeps that argument as an identity map or narrows its input domain to a subtype:

```python
origin = mv.point([0.0, 0.0, 0.0])                           # [] Antivector-
target = mv.point([1.0, 2.0, 3.0])                           # [] Antivector-

line = join_map(origin, target)                              # [] Antibivector-
ray_from_origin = join_map(origin)                           # [] Antibivector- <- Antivector-
# Passing Point as the first argument binds only the second input.
ray_to_target = join_map(Point, target)                      # [] Antibivector- <- Antivector-
# Passing a subtype restricts the map's input domain.
Ideal = Point.derive.degenerate                              # Antivector-
ideal_shadow = shadow(Ideal)                                 # [] Antivector- <- Antivector-
```

### Composition

Calling a map `M` (`C <- B`) on another map `T` (`B <- A`) composes them into `M(T)` (`C <- A`), feeding `T`'s output into `M`'s input and substituting `T`'s inputs into that position ([Composition](../tutorial/extensors/06-composition.md)):

```python
scaled_shadow = shadow(scale)                                # [] Antivector- <- Antivector-
# Composing a unary map into the first input of join_map keeps both inputs in order.
projected_join = join_map(shadow)                            # [] Antibivector- <- (Antivector-, Antivector-)
```

In matrix notation, unary composition reads as the product $P = M T$, feeding the output of $T$ into the input of $M$.

### Batching and broadcasting

Batch axes lead the structural axes and index independent copies of an expression. `stack` creates a batch axis, `.sum(axis)` reduces one, indexing follows NumPy, and calling a batched map on a batched argument broadcasts their batch shapes:

```python
from numga import stack

angles = np.linspace(0.0, np.pi / 2, 4)
turns = (mv.xy * (angles / 2)).exp()                         # [4] Rotor+
turn_maps = turns >> Point                                   # [4] Antivector- <- Antivector-
pair = stack((origin, target), axis=0)                       # [2] Antivector-
orbit = turn_maps[:, None](pair[None, :])                    # [4, 2] Antivector-
```

When sites are coupled rather than independent, such as surface vertices or chain links, a field axis `Type[sites]` (toggled by `.field()` and `.batch()`) puts site connectivity inside the type. Dense or sparse field maps `Out[rows] <- In[cols]` then sum over paired sites when called or solved ([Fields and field maps](fields.md)).

### Frame transport

Because algebraic operations act on an extensor's output, `motor >> T` transforms only the output space, while `T(motor << Point)` pulls back the input space ([Moving maps](../tutorial/extensors/08-moving-maps.md)):

```python
motor = (0.3 * mv.xy + 0.5 * mv.wx).exp()                    # [] Motor+
moved_shadow = motor >> shadow(motor << Point)               # [] Antivector- <- Antivector-

# A quadric polarity map transforms on both output and input; a bilinear form transforms on both inputs.
unit_sphere = mv.x * (mv.x & Point) + mv.y * (mv.y & Point) + mv.z * (mv.z & Point) - mv.w * (mv.w & Point)  # [] Vector+ <- Antivector-
moved_sphere = motor >> unit_sphere(motor << Point)          # [] Vector+ <- Antivector-
sphere_form = unit_sphere & Point                            # [] Scalar+ <- (Antivector-, Antivector-)
moved_form = sphere_form(motor << Point, motor << Point)     # [] Scalar+ <- (Antivector-, Antivector-)
```

An extensor built from transformed elements equals the extensor built in the reference frame and transported by `motor >> T(motor << In)`.

## Extension methods

### Multivectors and scalars

* **Elementwise scalar math and predicates**: `.abs()`, `.clip()`, `.square_root()`, `.inverse_square_root()`, `.exp()`, `.log()`, trigonometric and hyperbolic functions (`.sin()`, `.cos()`, `.tan()`, `.arcsin()`, `.arccos()`, `.arctan()`, `.sinh()`, `.cosh()`, `.tanh()`, `.arcsinh()`, `.arccosh()`, `.arctanh()`), and predicates (`.isnan()`, `.isfinite()`, `.isinf()`) chain directly on `Scalar` extensors. Predicates and comparisons (`<`, `<=`, `>`, `>=`) return backend boolean arrays directly.
* **Scalar reductions and array readout**: `.min()`, `.max()`, `.argmin()`, `.argmax()`, `.argsort()` and `.to_array()` operate on `Scalar` extensors, with index reductions returning backend integer arrays directly:
  ```python
  values = mv.scalar([[4.0], [1.0], [9.0]])                  # [3] Scalar+
  roots = values.clip(0, np.inf).square_root()               # [3] Scalar+
  smallest = values.argmin()                                 # [] int
  raw_array = roots.to_array()                               # [3] ndarray
  ```
* **`.real()`**: takes the real part of every coefficient in a real context, on an extensor of any arity, for results of `.eig()` known to be real.
* **Bivectors, rotors and motors**:
  * `bivector.exp()` / `motor.log()`: exponential and logarithm between generators and versors, with low-order approximations `.exp_linear()`, `.exp_linear_normalized()`, `.exp_quadratic()` / `.exp_cayley()`, `.log_linear()`, `.log_linear_normalized()`, `.log_quadratic()` and `.log_pade()`.
  * `bivector.exp_derivative()`: right-trivialized derivative of `exp` at `bivector`, a map `Bivector+ <- Bivector+` satisfying `(b + db * h).exp() == b.exp() * (1 + b.exp_derivative()(db) * h)` to first order in `h`; calling `.solve()` on it differentiates `log`.
  * `rotor.square_root()` / `rotor.geometric_mean(other)`: principal rotor or Study square root, and normalized bisector `(rotor + other).normalized()`.
  * `bivector.decompose_polar()` / `bivector.decompose_invariant()`: factors `b == direction * scale` with Study `scale`, and splits a bivector whose square is a Study number into commuting simple bivectors `(b_plus, b_minus)`.
  * `motor.motor_translator()`, `motor.motor_rotor()`, `motor.motor_split(origin)`: splits a motor into translation and rotation about the canonical origin, or about a supplied `origin` antivector (`translator, rotor = motor.motor_split(origin)`).
* **`.dot(other)`**: symmetric metric pairing between two operands of the same orientation (`Scalar+`), using the signature on extrinsic values and dualizing intrinsic values (`a.dual().dot(b.dual())`). On types it builds the metric form `Point.dot(Point)` (`Scalar+ <- (Antivector-, Antivector-)`).
* **`.norm()`, `.normalized()`, `.antinorm()`, `.study_norm()`**: `.norm()` takes the root of `x * ~x` and `.normalized()` divides by it (giving unit weight on a projective point or unit versor normalization `v * ~v == 1`). `.antinorm()` takes the root of `x.dot(x)` (giving a direction's length or a point's bulk), and `.study_norm()` computes a Study number's norm ([Conventions](conventions.md#norms)):
  ```python
  length = (target - origin).antinorm()                      # [] Scalar+
  ```
* **`.inverse()` and `.power(n)`**: geometric-product inverse (`x * x.inverse() == 1`, with explicit formulas `.inverse_shirokov()` and `.inverse_hitzer()`, plus the scalarizing cofactor `.inverse_factor()`) and integer power `x ** n`.

### Unary maps

This section gives the method signatures, type guards and conventions for unary linear maps (`Output <- Input`); see [Solving](../tutorial/extensors/07-solving.md) and [Eigenvalues and singular values](../tutorial/extensors/11-eigenvalues-and-singular-values.md) for worked derivations. For `.trace()`, `.contract()` and multi-argument `.lstsq()`, see [Multilinear maps](#multilinear-maps).

**Solvers and inverses:**

| Method | Action | Type guards & notes |
| --- | --- | --- |
| `T.solve(rhs)` | solves `T(x) == rhs` for square invertible `T` | checks output orientation and subspace (`GATypeError`); preserves `rhs` inputs (`T.solve(T(Y)) == Y`) |
| `T.lstsq(rhs, rcond=1e-15)` | minimum-coefficient-norm least-squares solve in blade coordinates | metric-independent; checks output orientation on unary maps; preserves `rhs` inputs |
| `T.inverse()` | composition inverse `Input <- Output` for square `T` | `T.inverse()(T)` is the identity on `Input` |
| `T.pinv(rcond=1e-15)` | Moore–Penrose pseudoinverse `Input <- Output` | discards singular values `<= rcond * sigma_max`; handles rectangular or rank-deficient maps |

On a batched multivector `basis`, `basis.lstsq(rhs)` fits scalar weights along the trailing batch axis so `(c * basis).sum(axis=-1)` matches `rhs`, whereas `basis.inverse()` takes each element's geometric-product inverse rather than a reciprocal frame.

```python
# Exact solve on a square map and pseudoinverse on a singular stiffness map.
restored = scale.solve(scale(target))                        # [] Antivector-
compliance = stiffness.pinv()                                # [] Bivector+ <- Antibivector-
```

* **`.adjugate()`**: the map on complementary spaces carried over by the regressive product, with both pairings read extrinsic first (`T.adjugate()(c) & x == c & T(x)` between intrinsic spaces; [The adjugate](../tutorial/extensors/10-the-adjugate.md), [Conventions](conventions.md#maps)). Needs no metric and exists for singular maps:
  ```python
  # From Antibivector- <- Antivector- to Vector+ <- Bivector+ in PGA3D.
  pullback = ray.adjugate()                                  # [] Vector+ <- Bivector+
  ```
* **`.adjoint()`**: the metric adjoint of Hestenes and Sobczyk (`Input <- Output`), satisfying `T.adjoint()(b).scalar_product(a) == b.scalar_product(T(a))` ([The adjoint](../tutorial/extensors/09-the-adjoint.md)). Requires an invertible scalar-product pairing on the input space:
  ```python
  from numga.algebras import VGA3D

  vga_mv = NumpyContext(VGA3D).multivector
  Vector = VGA3D.gatype.vector()                             # Vector+
  rotor = (0.4 * vga_mv.xy).exp()                            # [] Rotor+
  undo = (rotor >> Vector).adjoint()                         # [] Vector+ <- Vector+
  ```
* **`.outermorphism(Type)`**: extends a map between vectors or antivectors to wedge or regressive products of input grade `Type` ([Outermorphisms and the determinant](../tutorial/extensors/outermorphisms-and-the-determinant.md), [Conventions](conventions.md#maps)):
  ```python
  Bivector3 = VGA3D.gatype.bivector()                        # Bivector+
  area_map = (rotor >> Vector).outermorphism(Bivector3)      # [] Bivector+ <- Bivector+
  ```
* **`.det()`**: basis-independent determinant of an endomorphism (`Space <- Space`), aligning the output blade layout and signs to the input subspace first and refusing cross-space maps.
* **`.svd()` / `.svdvals()`**: reduced singular value decomposition `(left_vectors, singular_values, right_vectors)` in blade coordinates in descending order, or singular values `[..., k] Scalar+` alone. `left_vectors` lie in the output space and `right_vectors` lie in the input space (`V`, not `Vh`, satisfying `A(v_i) == s_i * u_i`):
  ```python
  # Rectangular map from 4D PGA3D points to 6D lines.
  left, singular_values, right = ray.svd()                   # [4] Antibivector-, [4] Scalar+, [4] Antivector-
  ```
* **`.eig()` / `.eigvals()`** and **`.eigh()` / `.eigvalsh()`**: general or coefficient-Hermitian spectrum of a site-free endomorphism (`Space <- Space`), aligning output blade layout and signs to the input subspace (`T.cast(T.axes[1])`). Site-free cross-space maps such as duality maps (`Antibivector- <- Bivector+`) are refused, whereas coupled field duality maps can call `.eigh(metric)` directly ([Fields and field maps](fields.md#dense-field-maps-and-linear-algebra)). `.eig()` and `.eigh()` return `(values, eigenvectors)` pairs with modes on the trailing batch axis `[..., n]`, while `.eigvals()` and `.eigvalsh()` return eigenvalues alone (which may be complex for `.eig()` / `.eigvals()`):
  ```python
  values, modes = (rotor >> Vector).eig()                    # [3] Scalar+, [3] Vector+
  eigenvalues = (rotor >> Vector).eigvals()                  # [3] Scalar+
  ```
* **`.cholesky()`**: lower-triangular Cholesky factor of a coefficient-Hermitian positive-definite endomorphism or square form.

### Bilinear and quadratic forms

A square form `Scalar+ <- (Space, Space)` takes two inputs from one space, so its spectrum, determinant and contraction are defined relative to a partner metric form on `Space`. Omitting the partner supplies `Space`'s canonical metric `Space.scalar_product(Space.reverse())` (which equals `Space.dot(Space)` on extrinsic spaces and measures projective weight or rotor norm on intrinsic and motor spaces). Symmetric forms support `.eigh()`, `.eigvalsh()` and `.cholesky()`; general square forms support `.eig()`, `.eigvals()`, `.det()`, `.solve()`, `.lstsq()` and `.contract()`.

* **`.eigh()` / `.eigvalsh()`**: symmetric eigensolve against `Space`'s canonical metric, returning one mode per blade when that metric is positive-definite. When the exact canonical metric is positive-semidefinite, as on `PGA3D` motors whose metric measures only the four Euclidean rotor blades, `.eigh()` eliminates the zero-weight null blades by a Schur complement provided the form's null-blade block is invertible. It then returns one finite mode per measured blade ([Conventions](conventions.md#maps)). Indefinite and other non-PSD singular exact partners raise `GATypeError`:
  ```python
  Motor = ga.gatype.motor()                                  # Motor+
  source = mv.point([[0, 0, 0], [1, 0, 0], [0, 1, 0]])       # [3] Antivector-
  dest = mv.point([[1, 2, 0], [1, 3, 0], [0, 2, 0]])         # [3] Antivector-
  residual = dest * Motor - Motor * source                   # [3] Odd- <- Even+
  misfit = (residual.scalar_norm_squared() + residual.dual().scalar_norm_squared()).sum(axis=0)  # [] Scalar+ <- (Even+, Even+)
  values, motors = misfit.eigh()                             # [4] Scalar+, [4] Even+
  best_motor = motors[values.argmin()].normalized()          # [] Even+
  ```
* **`.eigh(metric)` / `.eigvalsh(metric)`**: generalized symmetric eigensolve of one symmetric form against a positive-definite `metric` form, without inverting `metric`:
  ```python
  # Pair duality maps (Antibivector- <- Bivector+) into symmetric forms on Bivector+.
  inertia = source.regressive(source.commutator(Rate)).sum(axis=0)  # [] Antibivector- <- Bivector+
  elastic = Rate & stiffness                                 # [] Scalar+ <- (Bivector+, Bivector+)
  kinetic = Rate & inertia                                   # [] Scalar+ <- (Bivector+, Bivector+)
  values, modes = elastic.eigh(kinetic)                      # [6] Scalar+, [6] Bivector+
  ```

  In matrix notation this reads as $K v = \lambda M v$, solved without forming $M^{-1} K$.
* **`.eig()` / `.eigvals()`** and **`.eig(metric)` / `.eigvals(metric)`**: general eigensolve against `Space`'s metric or a supplied `metric` form; directions unmeasured by a singular metric go to infinity.
* **`.det()` / `.det(metric)`**: determinant of the form relative to `Space`'s metric or an invertible `metric` ($\det(G^{-1} A)$ in matrix notation).
* **`.contract()` and `.trace()`**: `.contract()` pairs two inputs on `Space` through its invertible metric; `.trace()` pairs two inputs on complementary spaces through `&`. A form has no singular values because its coefficient matrix depends on basis scaling; evaluate `form(a, b)` to test whether it vanishes.
* **`.solve(linear)` / `.lstsq(linear, rcond=1e-15)` / `.lstsq(linear, metric, rcond=1e-15)`**: solves `form(x, ·) == linear(..., ·)` for `x` in the form's first input (`form.solve(form(x)) == x`), preserving any leading inputs on `linear`. Supplying a positive-definite `metric` form diagonalizes `form` against `metric`, drops modes with curvature ratio at most `rcond`, and returns the minimum-metric solution:
  ```python
  # Shift the sphere's weight term positive and solve for its unit-weight centre.
  point_form = sphere_form + 2 * (mv.w & Point) * (mv.w & Point)  # [] Scalar+ <- (Antivector-, Antivector-)
  centre = point_form.solve(mv.w & Point)                    # [] Antivector-
  ```
* **Normal forms without a metric**: pairing a polarity map `cones` (`Vector+ <- Antivector-`) with a motion Jacobian `motion` builds curvature `cones(motion) & motion` directly. Squaring a scalar residual's Jacobian form `j` (`Scalar+ <- Space`) likewise builds `(j * j).sum(axis=0)`.

### Multilinear maps

Multilinear maps (`Output <- (In1, ..., Inn)`) allow any output type, bind leading inputs on partial calls, restrict input domains when passed subtypes and broadcast batch dimensions ([Higher-order extensors](../tutorial/extensors/12-higher-order-extensors.md)):

```python
# Elastic stiffness on VGA3D vectors: binding a heading along z twice produces the acoustic map on polarizations.
T = 2 * Vector * (Vector | Vector) + 2 * (Vector | Vector) * Vector - (Vector | (Vector ^ Vector))  # [] Vector+ <- (Vector+, Vector+, Vector+)
acoustic = T(vga_mv.z, Vector, vga_mv.z)                     # [] Vector+ <- Vector+
```

* **`.trace()` and positional `.trace(Type1, ..., ...)`**: pairs two axes through the metric-free regressive product `&` (extrinsic factor first) and drops both ([Trace and contraction](../tutorial/extensors/trace-and-contraction.md), [Conventions](conventions.md#maps)). Calling `.trace()` with no arguments selects the unique type- and orientation-matched pair, falling back to the sole valid pair when none preserves orientation, and raises `TypeError` when zero or multiple pairs qualify. When several pairings are valid, pass one argument per input, using `...` for each paired input and the matching `GAType` for each remaining input. One `...` pairs the non-scalar output against that input, whereas two `...` pair those two inputs against each other:
  ```python
  # On a unary map Space <- Space, .trace() equals the basis-independent matrix trace.
  total = acoustic.trace()                                   # [] Scalar+
  from_form = (acoustic & VGA3D.gatype.antivector()).trace()  # [] Scalar+
  # On a three-vector map, pair the output against the second input while keeping the first and third.
  reduced = T.trace(Vector, ..., Vector)                     # [] Scalar+ <- (Vector+, Vector+)
  ```
* **`.contract()` and positional `.contract(Type1, ..., ...)`**: uses the same zero-argument inference and positional `GAType` / `...` syntax as `.trace()`. Pairing the output against a matching input gives the same basis-independent matrix trace as `.trace()` even on spaces with null blades. Pairing two inputs on one space sums through `Space.scalar_product(Space.reverse())` and requires an invertible metric on that space:
  ```python
  divergence = (Vector | acoustic(Vector)).contract()        # [] Scalar+
  curl = (Vector ^ acoustic(Vector)).contract()              # [] Bivector+
  contracted = (Vector | T).contract(..., Vector, ..., Vector)  # [] Scalar+ <- (Vector+, Vector+)
  ```
* **Multi-argument `.lstsq(rhs, rcond=1e-15)`**: on a map of arity greater than one, matches `rhs`'s inputs to a unique ordered subsequence of the map's inputs without projection and solves linearly over the tensor product of the remaining inputs:
  ```python
  # Recovers Antivector- <- Vector+ from a construction of type Antibivector- <- (Antivector-, Vector+, Bivector+).
  moment_op = Point.regressive(Plane.dual().commutator(Rate))  # [] Antibivector- <- (Antivector-, Vector+, Bivector+)
  fitted = moment_op.lstsq(stiffness)                        # [] Antivector- <- Vector+
  ```
